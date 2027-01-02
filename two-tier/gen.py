"""Greedy generation with a compressed KV cache, in the protocol of KVTC (arXiv 2511.01815, section 4).

The prompt is prefilled with the exact cache and the first token comes from it; then the cache is compressed, except
the first SINK tokens and an exact tail of W_MIN..W_MIN+C_EVERY-1 tokens; during generation, every C_EVERY tokens the
oldest C_EVERY tokens of the tail are compressed in turn ("compress/decompress every c=16 tokens, leaving the window
in the 112-128 token range"). Compression is simulated: the cache holds the reconstruction in fp16.

Methods (`parse_method`):
  vanilla             the exact cache;
  kvtc:<b>            KVTC with the shared basis of another domain at b nominal bits per element before Deflate
                      (b = 1.0, 0.5, 0.25 are kvtc16x, kvtc32x, kvtc64x of the paper);
  tt:<b>:<eps>:<S>    the two-tier cache (two_tier.py) with the base at b: the prompt tokens get the base and the
                      refinement of the fraction S of the pages; at every decode step and layer the query selects the
                      fraction F_SEL of the prompt pages of each kv head, and a selected stored page is replaced by its
                      refinement until it is deselected. The tokens compressed during generation get the base only.
                      The per-sequence vectors cost 4m/n bits per element, so their number is m = min(64, n // 128).

Sizes, per request: `bits` = sinks in fp16 + the codes after Deflate with their side data (+ for tt: the vectors of
the sequence, the stored pages after Deflate, sigma_c, a bit per page); `elems` = K and V elements of the sinks and
of the compressed tokens; the exact tail is counted in neither, as in the paper. `gpu_bits` excludes the stored pages.

Hybrid models (Qwen3.5): only the full-attention layers have a KV cache, so L, p = L * H * D and every loop over the
layers of the cache go over those (`kvc.kv_layers`); the fixed-size states of the linear-attention layers stay exact
and are counted in neither `bits` nor `elems`. The reconstruction is written in the dtype of the cache (fp16 for
Llama, bf16 for Qwen3.5).
"""
import math
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from transformers import DynamicCache

import kvc
from two_tier import PAGE, page_bytes

C_EVERY, W_MIN = 16, 112
RESIDENT_MAX = 6144     # tokens of a request up to which the KVTC bases stay on the GPU
F_SEL = 0.05
PREFILL_CHUNK = 4096
SEL_FP16 = True          # the page selection in fp16 with bmm per kv head; False: fp32 (LITM, RULER-VT, GSM8K, QASPER up to 2026-12-29)
STATE = {}
DEFLATE_POOL = ThreadPoolExecutor(16)   # zlib releases the GIL: the pages of a layer in parallel


def _deflate9(buf):
    co = zlib.compressobj(9, zlib.DEFLATED, -15)
    return len(co.compress(buf) + co.flush())


def parse_method(m):
    f = m.split(':')
    if f[0] == 'vanilla':
        return dict(kind='vanilla')
    if f[0] == 'kvtc':
        return dict(kind='kvtc', budget=float(f[1]))
    if f[0] in ('tt', 'kvtc2'):
        # tt: the two-tier cache (the base on the GPU, the refinements in host memory, swapped in per decode step);
        # kvtc2: the same encoding with everything on the GPU (the stored pages refined in the cache once)
        # optional, kvtc2 only: snap<w>.<k> (the pages ranked by the attention of the last w prefill queries over the
        # exact keys, max-pooled over k tokens, as SnapKV) and p<tokens> (the page size)
        d = dict(kind='tt', budget=float(f[1]), eps=float(f[2]), S=float(f[3]), gpu_only=f[0] == 'kvtc2')
        for x in f[4:]:
            if x.startswith('snap'):
                d['snap'] = tuple(int(v) for v in x[4:].split('.'))
            elif x.startswith('p'):
                d['page'] = int(x[1:])
            else:
                raise ValueError(m)
        if ('snap' in d or 'page' in d) and not d['gpu_only']:
            raise ValueError(f'{m}: the SnapKV ranking and the page size are of kvtc2 only')
        assert d.get('snap', (0, 0))[0] <= 128, 'the hook captures the last 128 queries'
        return d
    raise ValueError(m)


def install_query_hook(model):
    """Every attention layer stores its queries after RoPE in STATE['q']; during a prefill with STATE['capture'] a
    list, the last 128 of each layer are appended to it. The function patched is the apply_rotary_pos_emb of the
    modeling module of the model's class, which only the layers with a KV cache call (not the linear-attention layers
    of Qwen3.5, nor its vision tower, which has its own); the queries are those after the output gate is split off."""
    mod = sys.modules[type(model).__module__]
    if getattr(mod, '_kv_hooked', False):
        return
    orig = mod.apply_rotary_pos_emb

    def patched(q, k, cos, sin, *a, **kw):
        qo, ko = orig(q, k, cos, sin, *a, **kw)
        if STATE.get('capture') is not None:
            # fp16 (Llama): the view, as before (.half() was the identity); otherwise a copy, which frees the queries of
            # the whole chunk
            STATE['capture'].append(qo[0, :, -128:] if qo.dtype == torch.float16 else qo[0, :, -128:].clone())
        STATE['q'] = qo
        return qo, ko
    mod.apply_rotary_pos_emb = patched
    mod._kv_hooked = True


def host_basis(z):
    """A shared basis in host memory (the dynamic programming of the bit allocation still runs on the GPU)."""
    b = kvc.Basis.__new__(kvc.Basis)
    b.mu = z['mu'].float()
    b.Vt = z['Vt'].float().pin_memory() if torch.cuda.is_available() else z['Vt'].float()
    b.err = z['err']
    b.U = b.Vt.shape[0] // 16
    return b


def gpu_basis(hb):
    b = kvc.Basis.__new__(kvc.Basis)
    b.mu = hb.mu.to(kvc.DEV)
    b.Vt = hb.Vt.to(kvc.DEV, non_blocking=True)
    b.err, b.U = hb.err, hb.U
    return b


class SelCache(DynamicCache):
    """A DynamicCache whose prompt pages are swapped in place between the base and the refinement by the query of
    each decode step (the two-tier cache); inert unless `eng.sel` is set."""

    def update(self, k, v, layer_idx, *a, **kw):
        fk, fv = super().update(k, v, layer_idx, *a, **kw)
        e = getattr(self, 'eng', None)
        if e is None or not e.sel:
            return fk, fv
        e.select(layer_idx, fk, fv)
        return fk, fv


class Engine:
    def __init__(self, model, tok, method, Z=None, ng=None):
        """ng: the shared components of the two-tier base (kvc.NG if None)."""
        self.model, self.tok = model, tok
        self.m = parse_method(method) if isinstance(method, str) else method
        cfg = model.config
        self.layers = kvc.kv_layers(cfg)              # the layers with a KV cache, in order
        self.lidx = {g: i for i, g in enumerate(self.layers)}
        self.L = len(self.layers)
        self.dt = model.dtype
        self.ng = ng or kvc.NG
        self.H = cfg.num_key_value_heads
        self.D = getattr(cfg, 'head_dim', None) or cfg.hidden_size // cfg.num_attention_heads
        self.p = self.L * self.H * self.D
        self.sel = False
        self.resident = None
        install_query_hook(model)
        k = self.m['kind']
        if k == 'kvtc':
            # the shared bases stay in host memory and go to the GPU one at a time (1.3 GiB each for Llama)
            self.B = {nm: host_basis(Z[nm]) for nm in ('k', 'v')}
            self.G = {nm: self.B[nm].allocate(self.m['budget'] * self.p / 16) for nm in ('k', 'v')}
        elif k == 'tt':
            self.Zg = {nm: kvc.Basis.saved(Z[nm], self.ng) for nm in ('k', 'v')}
        eos = tok.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        ge = getattr(model, 'generation_config', None)
        if ge is not None and ge.eos_token_id is not None:
            self.eos |= set(ge.eos_token_id if isinstance(ge.eos_token_id, list) else [ge.eos_token_id])

    # -------------------------------------------------------------- compression

    def _rows(self, cache, a, b):
        """K without RoPE and V of the positions [a, b) of all layers with a KV cache as [b - a, p] fp32 rows in pinned
        host memory, built layer by layer."""
        n = b - a
        X = {nm: torch.empty(n, self.L, self.H * self.D).pin_memory() for nm in ('k', 'v')}
        for l, g in enumerate(self.layers):
            k = kvc.unrope(cache.layers[g].keys[0, :, a:b].float(), self.c[a:b], self.s[a:b])
            X['k'][:, l] = k.permute(1, 0, 2).reshape(n, -1).cpu()
            X['v'][:, l] = cache.layers[g].values[0, :, a:b].float().permute(1, 0, 2).reshape(n, -1).cpu()
            del k
        return {nm: x.view(n, self.p) for nm, x in X.items()}

    def _encode_write(self, cache, a, X, bases, groups):
        """Encodes the rows X {'k', 'v'} [n, p] of the positions a.. and writes the reconstruction to the cache in row
        chunks. Returns the bits of the codes after Deflate and their side data."""
        L, H, D = self.L, self.H, self.D
        bits = 0
        for nm in ('k', 'v'):
            B = bases[nm]
            if B.Vt.device.type != torch.device(kvc.DEV).type:
                B = self.resident[nm] if self.resident else gpu_basis(B)

            def emit(i, R, nm=nm):
                m = R.shape[0]
                R = kvc.unflat(R, (L, H, m, D))
                for l, g in enumerate(self.layers):
                    if nm == 'k':
                        cache.layers[g].keys[0, :, a + i:a + i + m] = kvc.rope(
                            R[l], self.c[a + i:a + i + m], self.s[a + i:a + i + m]).to(self.dt)
                    else:
                        cache.layers[g].values[0, :, a + i:a + i + m] = R[l].to(self.dt)
            _, streams, side = B.encode(X[nm], groups[nm], emit)
            bits += (kvc.deflate_bytes(kvc.packed_codes(streams)) + side) * 8
            del streams, B
        return bits

    def _compress(self, cache, a, b):
        X = self._rows(cache, a, b)
        bits = self._encode_write(cache, a, X, self.cur_B, self.cur_G)
        self.st['bits'] += bits
        self.st['gpu_bits'] += bits
        self.st['elems'] += 2 * (b - a) * self.p

    def _page_ranks(self, CL, a, b, Q, ps, w, k):
        """[L][H, npg] page ranks: the attention of the last w captured queries over the keys in the cache now, summed
        over the queries and the query heads of a kv head, max-pooled over k tokens (k = 1: none) and summed per page
        of ps tokens (the last page may be partial)."""
        L, H, D = self.L, self.H, self.D
        n = b - a
        npg = -(-n // ps)
        P = CL[0].keys.shape[2]
        rep = Q.shape[1] // H
        qpos = torch.arange(P - w, P, device=kvc.DEV)
        causal = torch.arange(P, device=kvc.DEV)[None, :] <= qpos[:, None]
        out = []
        for l in range(L):
            q = Q[l][:, -w:].float()                                        # [Hq, w, D]
            sc = torch.bmm(q.reshape(H, rep * w, D) / math.sqrt(D), CL[l].keys[0].float().transpose(1, 2))
            pr = torch.softmax(sc.view(H * rep, w, P).masked_fill(~causal[None], float('-inf')), -1)
            s = pr[..., a:b].sum(1).view(H, rep, n).sum(1)                 # [H, n]
            if k > 1:
                s = torch.nn.functional.max_pool1d(s[:, None], k, 1, k // 2)[:, 0]
            out.append(torch.nn.functional.pad(s, (0, npg * ps - n)).view(H, npg, ps).sum(-1))
            del q, sc, pr, s
        return out

    def _compress_prompt_kvtc2(self, cache, a, b, Q):
        """kvtc2 with a page size of m['page'] tokens and, with m['snap'] = (w, k), the pages ranked as SnapKV (the
        last w prefill queries over the exact keys, pooled over k tokens); otherwise ranked as _compress_prompt_tt
        (the last 128 queries over the keys of the base). Everything on the GPU: the stored pages are refined in the
        cache once."""
        L, H, D, p = self.L, self.H, self.D, self.p
        ps = self.m.get('page', PAGE)
        n = b - a
        npg = -(-n // ps)
        CL = [cache.layers[g] for g in self.layers]
        snap = self.m.get('snap')
        ranks = self._page_ranks(CL, a, b, Q, ps, *snap) if snap else None
        X = self._rows(cache, a, b)
        m = min(64, n // 128)
        A, basis_bits = {}, 0
        for nm in ('k', 'v'):
            bg = self.Zg[nm]
            Ua = kvc.residual_svd(bg, X[nm], m, self.ng) if m else None
            A[nm], bb = kvc.adapted(bg, X[nm], m, Ua, self.ng)
            basis_bits += bb
            del Ua
            torch.cuda.empty_cache()
        G = {nm: A[nm].allocate(self.m['budget'] * p / 16) for nm in ('k', 'v')}
        exact = [(CL[l].keys[0, :, a:b].to('cpu', copy=True), CL[l].values[0, :, a:b].to('cpu', copy=True))
                 for l in range(L)]
        bits = self._encode_write(cache, a, X, A, G)
        del X
        self.cur_B, self.cur_G = A, G
        if ranks is None:
            ranks = self._page_ranks(CL, a, b, Q, ps, Q.shape[2], 1)
        kS = max(1, int(round(self.m['S'] * npg)))
        eps = self.m['eps']
        unit = 0
        for l in range(L):
            idx = ranks[l].topk(kS, 1).indices                              # [H, kS]
            mask = torch.zeros(H, npg, dtype=torch.bool, device=kvc.DEV)
            mask.scatter_(1, idx, True)
            tm = mask.repeat_interleave(ps, 1)[:, :n, None]                 # [H, n, 1]
            qs = {}
            for nm, E, Cl in (('k', exact[l][0], CL[l].keys), ('v', exact[l][1], CL[l].values)):
                base = Cl[0, :, a:b].float()
                Rr = E.to(kvc.DEV).float() - base
                sig = Rr.std(1, keepdim=True).clamp_min(1e-6).half().float()
                q = torch.round(Rr / (2 * eps * sig)).clamp(-32767, 32767)
                Cl[0, :, a:b] = torch.where(tm, base + q * 2 * eps * sig, base).to(self.dt)
                qs[nm] = page_bytes(q, npg, ps)
                del Rr, q, base
            bufs = [qs['k'][h][g].tobytes() + qs['v'][h][g].tobytes() for h, row in enumerate(idx.tolist()) for g in row]
            unit += sum(DEFLATE_POOL.map(_deflate9, bufs, chunksize=64))
            del qs, bufs
        del exact, ranks
        st_bits = unit * 8 + 2 * p * 16 + L * H * npg
        self.st['bits'] += bits + basis_bits + st_bits
        self.st['gpu_bits'] += bits + basis_bits + st_bits
        self.st['elems'] += 2 * n * p

    def _compress_prompt_tt(self, cache, a, b, Q):
        """The two-tier cache of the prompt positions [a, b): the per-sequence basis, the base, the page ranks by the
        captured queries Q [L, Hq, nq, D], the refinement and its sizes, the stored pages. Only the stored pages keep
        a copy of their base and of their refinement on the GPU."""
        if self.m.get('snap') or self.m.get('page'):
            return self._compress_prompt_kvtc2(cache, a, b, Q)
        L, H, D, p = self.L, self.H, self.D, self.p
        X = self._rows(cache, a, b)
        n = b - a
        m = min(64, n // 128)
        A, basis_bits = {}, 0
        for nm in ('k', 'v'):
            bg = self.Zg[nm]
            Ua = kvc.residual_svd(bg, X[nm], m, self.ng) if m else None
            A[nm], bb = kvc.adapted(bg, X[nm], m, Ua, self.ng)
            basis_bits += bb
            del Ua
            torch.cuda.empty_cache()
        G = {nm: A[nm].allocate(self.m['budget'] * p / 16) for nm in ('k', 'v')}
        CL = [cache.layers[g] for g in self.layers]
        exact = [(CL[l].keys[0, :, a:b].to('cpu', copy=True), CL[l].values[0, :, a:b].to('cpu', copy=True))
                 for l in range(L)]
        bits = self._encode_write(cache, a, X, A, G)
        del X
        self.cur_B, self.cur_G = A, G

        npg = n // PAGE
        kS = max(1, int(round(self.m['S'] * npg)))
        P = CL[0].keys.shape[2]
        nq = Q.shape[2]
        rep = Q.shape[1] // H
        gpu_only = self.m.get('gpu_only', False)
        qpos = torch.arange(P - nq, P, device=kvc.DEV)
        causal = torch.arange(P, device=kvc.DEV)[None, :] <= qpos[:, None]
        eps = self.m['eps']
        hidx = torch.arange(H, device=kvc.DEV)[:, None, None]
        layers = []
        unit = np.zeros((L, H, npg), dtype=np.int64)
        for l in range(L):
            keys = CL[l].keys[0].float()
            sc = (Q[l].float() @ keys.repeat_interleave(rep, 0).transpose(-1, -2)) / math.sqrt(D)
            pr = torch.softmax(sc.masked_fill(~causal, float('-inf')), -1).sum(1).view(H, rep, P).sum(1)[:, a:b]
            rank = pr.view(H, npg, PAGE).sum(-1)
            del sc, pr, keys
            idx = rank.topk(kS, 1).indices.sort(1).values                 # [H, kS] stored pages
            mask = torch.zeros(H, npg, dtype=torch.bool, device=kvc.DEV)
            mask.scatter_(1, idx, True)
            pos = (idx[..., None] * PAGE + torch.arange(PAGE, device=kvc.DEV))   # [H, kS, PAGE], from a
            rec = dict(idx=idx, mask=mask, pos=pos + a, cur=torch.zeros(H, kS, dtype=torch.bool, device=kvc.DEV))
            qs = {}
            for nm, E, Cl in (('k', exact[l][0], CL[l].keys), ('v', exact[l][1], CL[l].values)):
                base = Cl[0, :, a:b].float()
                Rr = E.to(kvc.DEV).float() - base
                sig = Rr.std(1, keepdim=True).clamp_min(1e-6).half().float()
                q = torch.round(Rr / (2 * eps * sig)).clamp(-32767, 32767)
                if gpu_only:
                    # the refined stored pages go to the cache for good
                    Cl[0][hidx, pos + a] = (base + q * 2 * eps * sig)[hidx, pos].to(self.dt)
                else:
                    rec[nm + 'b'] = base[hidx, pos].to(self.dt)
                    rec[nm + 'r'] = (base + q * 2 * eps * sig)[hidx, pos].to(self.dt)
                qs[nm] = page_bytes(q, npg)
                del Rr, q, base
            for h in range(H):
                for g in idx[h].tolist():
                    co = zlib.compressobj(9, zlib.DEFLATED, -15)
                    unit[l, h, g] = len(co.compress(qs['k'][h][g].tobytes() + qs['v'][h][g].tobytes()) + co.flush())
            del qs
            layers.append(None if gpu_only else rec)
        del exact
        st_bits = int(unit.sum()) * 8 + 2 * p * 16 + L * H * npg
        self.st['bits'] += bits + basis_bits + st_bits
        self.st['gpu_bits'] += bits + basis_bits + (st_bits if gpu_only else 0)
        self.st['elems'] += 2 * n * p
        if gpu_only:
            return
        self.tt = dict(a=a, b=b, npg=npg, layers=layers, hidx=hidx,
                       unit=torch.from_numpy(unit).to(kvc.DEV).double(), prev={},
                       gst=torch.zeros(3, dtype=torch.float64, device=kvc.DEV))
        self.sel = True

    def select(self, layer_idx, fk, fv):
        """The page selection of one decode step at the model layer layer_idx, and the swap of the stored pages that
        change."""
        l = self.lidx[layer_idx]
        t = self.tt
        rec = t['layers'][l]
        a, b, npg = t['a'], t['b'], t['npg']
        q = STATE['q']                                                  # [1, Hq, s, D] after RoPE
        H, D = self.H, self.D
        Hq, nq = q.shape[1], q.shape[2]
        rep = Hq // H
        if SEL_FP16:
            # the scores in fp16 straight from the cache (the query scaled first), the softmax in fp32
            # [H, rep * nq, D] @ [H, D, P]: a batch per kv head, without broadcasting (which copies the keys rep times)
            sc = torch.bmm(q[0].reshape(H, rep * nq, D) * (1 / math.sqrt(D)), fk[0].transpose(-1, -2))
            pr = torch.softmax(sc, -1, dtype=torch.float32)[..., a:b].sum(1).view(H, npg, PAGE).sum(-1)
        else:
            sc = (q[0].float().view(H, rep, nq, D) @ fk[0].float().transpose(-1, -2).unsqueeze(1)) / math.sqrt(D)
            pr = torch.softmax(sc, -1)[..., a:b].sum((1, 2)).view(H, npg, PAGE).sum(-1)
        pm = torch.zeros(H, npg, dtype=torch.bool, device=kvc.DEV)
        pm.scatter_(1, pr.topk(max(1, int(F_SEL * npg)), 1).indices, True)
        stored = rec['mask']
        prev = t['prev'].get(l)
        new = pm & stored if prev is None else pm & stored & ~prev
        # the counters stay on the GPU (read once per request in _stats): no wait for the GPU in a decode step
        g = t['gst']
        g[0] += (t['unit'][l] * new).sum()
        g[1] += pm.sum()
        g[2] += (pm & stored).sum()
        t['prev'][l] = pm
        # the swap of the stored pages, unconditionally (comparing with the previous selection is a wait for the GPU)
        cur = pm.gather(1, rec['idx'])                                  # [H, kS]: the stored pages selected now
        rec['cur'] = cur
        c4 = cur[..., None, None]
        fk[0][t['hidx'], rec['pos']] = torch.where(c4, rec['kr'], rec['kb']).to(fk.dtype)
        fv[0][t['hidx'], rec['pos']] = torch.where(c4, rec['vr'], rec['vb']).to(fv.dtype)

    def _release(self):
        self.sel = False
        if getattr(self, 'tt', None) is not None:
            fb, sp, hp = self.tt['gst'].tolist()
            self.st['fetched_bytes'] += fb
            self.st['sel_pages'] += int(sp)
            self.st['hit_pages'] += int(hp)
        self.tt = None
        self.cur_B = self.cur_G = None

    # -------------------------------------------------------------- generation

    def _start(self, ids, extra):
        """Prefill of the prompt with the exact cache; then the compression of the prompt. Returns the cache and the
        hidden state of the last prompt token."""
        P = ids.numel()
        self.c, self.s = kvc.rotary(self.model, P + extra + 1)
        self.st = dict(bits=0, gpu_bits=0, elems=0, fetched_bytes=0.0, sel_pages=0, hit_pages=0, steps=0,
                       prompt_tokens=P)
        cache = SelCache(config=self.model.config)
        cache.eng = self
        kind = self.m['kind']
        # the prefill goes in chunks of PREFILL_CHUNK tokens (the activations of a 16K prompt do not fit otherwise);
        # the last chunk has at least 128 tokens, and only its queries are captured
        cuts = list(range(0, P, PREFILL_CHUNK)) + [P]
        if len(cuts) > 2 and P - cuts[-2] < 128:
            del cuts[-2]
        dev_ids = ids[None].to(kvc.DEV)
        with torch.no_grad():
            for j in range(len(cuts) - 1):
                last = j + 2 == len(cuts)
                STATE['capture'] = [] if kind == 'tt' and last else None
                a_, b_ = cuts[j], cuts[j + 1]
                h = self.model.model(input_ids=dev_ids[:, a_:b_], cache=cache, use_cache=True,
                                     position_ids=torch.arange(a_, b_, device=kvc.DEV)[None]).last_hidden_state[0, -1]
                Q = torch.stack(STATE['capture']) if kind == 'tt' and last else None
        STATE['capture'] = None
        self.end = kvc.SINK
        self.cur_B = self.cur_G = None
        if kind == 'kvtc':
            # the shared bases stay on the GPU while the requests are short, and are loaded per use for long ones
            if P + extra <= RESIDENT_MAX and not self.resident:
                self.resident = {nm: gpu_basis(self.B[nm]) for nm in ('k', 'v')}
            elif P + extra > RESIDENT_MAX and self.resident:
                self.resident = None
                torch.cuda.empty_cache()
        if kind != 'vanilla':
            self.st['bits'] += 2 * kvc.SINK * self.p * 16
            self.st['gpu_bits'] += 2 * kvc.SINK * self.p * 16
            self.st['elems'] += 2 * kvc.SINK * self.p
            nch = (P - kvc.SINK - W_MIN) // C_EVERY
            if kind == 'kvtc':
                self.cur_B, self.cur_G = self.B, self.G
            if nch > 0:
                b = kvc.SINK + nch * C_EVERY
                with torch.no_grad():
                    if kind == 'kvtc':
                        self._compress(cache, kvc.SINK, b)
                    else:
                        self._compress_prompt_tt(cache, kvc.SINK, b, Q)
                self.end = b
        del Q
        return cache, h

    def _step(self, cache, tok_id, pos):
        """Compression of the oldest C_EVERY tokens of the tail when it has reached W_MIN + C_EVERY, then one token."""
        if self.m['kind'] != 'vanilla' and pos - self.end >= W_MIN + C_EVERY and self.cur_B is not None:
            with torch.no_grad():
                self._compress(cache, self.end, self.end + C_EVERY)
            self.end += C_EVERY
        if self.m['kind'] == 'tt' and self.cur_B is None and pos - self.end >= W_MIN + C_EVERY:
            # a prompt too short for the two-tier cache: the shared basis compresses the generated tokens
            self.cur_B = self.Zg
            self.cur_G = {nm: self.Zg[nm].allocate(self.m['budget'] * self.p / 16) for nm in ('k', 'v')}
            return self._step(cache, tok_id, pos)
        with torch.no_grad():
            h = self.model.model(input_ids=torch.tensor([[tok_id]], device=kvc.DEV), cache=cache,
                                 position_ids=torch.tensor([[pos]], device=kvc.DEV), use_cache=True).last_hidden_state[0, -1]
        self.st['steps'] += 1
        return h

    def _logits(self, h):
        return self.model.lm_head(h[None]).float()[0]

    def generate(self, ids, max_new, until=(), stop_after_text_newline=False):
        """Greedy continuation of ids (1-D LongTensor) up to max_new tokens, cut at the first string of `until`.
        Returns the text and the size statistics."""
        cache, h = self._start(ids, max_new)
        out = []
        pos = ids.numel()
        text = ''
        try:
            for i in range(max_new):
                nxt = int(self._logits(h).argmax())
                if nxt in self.eos:
                    break
                out.append(nxt)
                text = self.tok.decode(out, skip_special_tokens=True)
                cut = [text.index(u) for u in until if u and u in text]
                if cut:
                    text = text[:min(cut)]
                    break
                if stop_after_text_newline and '\n' in text.lstrip():
                    break
                if i + 1 == max_new:
                    break
                h = self._step(cache, nxt, pos)
                pos += 1
        finally:
            self._release()
            del cache
        return text, self._stats()

    def loglikelihood(self, ids, cont):
        """Sum of the log-probabilities of the tokens cont after ids, and whether each is the greedy one; the first
        comes from the exact prefill, the others are fed one at a time with the compressed cache."""
        cache, h = self._start(ids, len(cont))
        pos = ids.numel()
        ll, greedy = 0.0, True
        try:
            for i, t_ in enumerate(cont):
                lp = torch.log_softmax(self._logits(h), -1)
                ll += float(lp[t_])
                greedy &= int(lp.argmax()) == t_
                if i + 1 < len(cont):
                    h = self._step(cache, t_, pos)
                    pos += 1
        finally:
            self._release()
            del cache
        return ll, greedy, self._stats()

    def _stats(self):
        st = dict(self.st)
        st['compressed_tokens'] = max(0, self.end - kvc.SINK) if self.m['kind'] != 'vanilla' else 0
        return st
