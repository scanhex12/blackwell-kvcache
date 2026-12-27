"""The two-tier KV cache against KVTC: results/<model>.jsonl, a line per sequence and method.

    python two_tier.py --model llama3.1-8b

Two-tier cache (a64.md, section 10):
  base, on the GPU: A64 at a small budget (0.25 or 0.35 nominal bits per element);
  refinement, in host memory: the residual r = x - x_base of K (after RoPE) and V, quantized with the step
    2 * eps * sigma_c, sigma_c the standard deviation of the residual of the channel (layer, kv head, channel) over the
    sequence, so that |error| <= eps * sigma_c; stored only for the fraction S of pages (layer x kv head x PAGE tokens,
    K and V together) with the largest attention mass of the last 128 prefill queries on the base keys. Each page is
    an independent Deflate chunk; inside it the codes of a channel are packed several per byte in base B = 2*max|q|+1
    of that channel (5, 3, 2 or 1 codes per byte, int16 above 127).
  decoding, in blocks of BLK tokens: at every layer the queries of the block select the fraction F of the prefix pages
    of each kv head with the largest attention mass on the cached keys; a selected page that is stored gets its
    refinement (a hit), the others stay at the base.
  storage = base (codes after Deflate, shift and scale, the vectors and the mean of the sequence) + the stored pages
    after Deflate + sigma_c in fp16 + a bit per page of whether it is stored. On the GPU: the base.
References on the same sequences: KVTC at 0.35, 0.5, 0.75 and each base without refinement.
Quality: dNLL of the C continuation tokens against the exact cache, as in kvc.tok_nll; the two-tier cache decodes in
blocks of BLK tokens with the page selection, the others in one pass with their cache.
"""
import argparse
import importlib
import json
import math
import os
import time
import zlib

import numpy as np
import torch
from transformers import DynamicCache

import kvc
import texts

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE, BLK, F_SEL = 16, 8, 0.05
KVTC_BUDGETS = (0.35, 0.5, 0.75)
# (base budget, eps, S)
GRID = [(0.25, 1.0, 0.10), (0.25, 1.0, 0.20),
        (0.35, 1.5, 0.05), (0.35, 1.5, 0.10), (0.35, 1.0, 0.10), (0.35, 1.0, 0.20)]
STATE = {}


class SelCache(DynamicCache):
    """The prefix as the base, with the selected pages that are stored replaced by their refinement."""

    def update(self, k, v, layer_idx, *a, **kw):
        fk, fv = super().update(k, v, layer_idx, *a, **kw)
        S = STATE
        if not S.get('on'):
            return fk, fv
        q = S['q']                                                      # [1, Hq, B, D], after RoPE
        Hq, Bq, D = q.shape[1:]
        H = fk.shape[1]
        rep = Hq // H
        mid, n, npg = S['mid'], S['n'], S['npg']
        sc = (q[0].float().view(H, rep, Bq, D) @ fk[0].float().transpose(-1, -2).unsqueeze(1)) / math.sqrt(D)
        pr = torch.softmax(sc, -1)[..., mid].sum((1, 2))                # [H, n]
        pr = torch.nn.functional.pad(pr, (0, npg * PAGE - n)).view(H, npg, PAGE).sum(-1)
        pm = torch.zeros(H, npg, dtype=torch.bool, device=kvc.DEV)
        pm.scatter_(1, pr.topk(max(1, int(S['f'] * npg)), 1).indices, True)
        stored = S['stored'][layer_idx]
        prev = S['prev'].get(layer_idx)
        new = pm & stored if prev is None else pm & stored & ~prev
        S['new_bytes'] += float((S['unit'][layer_idx] * new).sum())
        S['sel_pages'] += int(pm.sum())
        S['hit_pages'] += int((pm & stored).sum())
        S['prev'][layer_idx] = pm
        tm = (pm & stored).repeat_interleave(PAGE, 1)[:, :n][..., None]  # [H, n, 1]
        ok, ov = fk.clone(), fv.clone()
        ok[0, :, mid] = torch.where(tm, S['kr'][layer_idx], fk[0, :, mid])
        ov[0, :, mid] = torch.where(tm, S['vr'][layer_idx], fv[0, :, mid])
        return ok, ov


def blockwise_nll(model, ids, Kb, Vb, T):
    c = SelCache(config=model.config)
    STATE['on'] = False
    for l in range(Kb.shape[0]):
        c.update(Kb[l][None], Vb[l][None], l)
    STATE['on'] = True
    cont = ids[T:].to(kvc.DEV)
    out = []
    with torch.no_grad():
        for s0 in range(0, cont.numel() - 1, BLK):
            e0 = min(s0 + BLK, cont.numel() - 1)
            pos = torch.arange(T + s0, T + e0, device=kvc.DEV)[None]
            h = model.model(input_ids=cont[s0:e0][None], cache=c, position_ids=pos).last_hidden_state[0]
            lp = torch.log_softmax(model.lm_head(h).float(), -1)
            out.append(-lp.gather(1, cont[s0 + 1:e0 + 1, None])[:, 0])
    STATE['on'] = False
    del c
    return torch.cat(out)


def per_byte(B):
    return torch.where(B <= 3, 5, torch.where(B <= 6, 3, torch.where(B <= 15, 2, torch.where(B <= 255, 1, 0))))


def page_bytes(q, npg):
    """q [H, n, D] integer codes of one layer (K or V) -> per head, per page the packed bytes: [H][npg] uint8 arrays."""
    H, n, D = q.shape
    qp = torch.nn.functional.pad(q, (0, 0, 0, npg * PAGE - n)).view(H, npg, PAGE, D).long()
    out = []
    for h in range(H):
        m = q[h].abs().amax(0).long()
        B = 2 * m + 1
        ks = per_byte(B)
        parts = []
        for k in (5, 3, 2, 1, 0):
            cols = (ks == k).nonzero()[:, 0]
            if cols.numel() == 0:
                continue
            z = qp[h][:, :, cols].transpose(1, 2)                       # [npg, c, PAGE]
            if k == 0:
                parts.append(z.to(torch.int16).contiguous().view(torch.uint8).view(npg, -1))
                continue
            if k == 1:
                parts.append(z.to(torch.int8).contiguous().view(torch.uint8).view(npg, -1))
                continue
            u = z + m[cols][None, :, None]
            g = (PAGE + k - 1) // k
            u = torch.nn.functional.pad(u, (0, g * k - PAGE)).view(npg, cols.numel(), g, k)
            Bc = B[cols][None, :, None]
            b = torch.zeros(u.shape[:3], dtype=torch.long, device=u.device)
            for i in reversed(range(k)):
                b = b * Bc + u[..., i]
            parts.append(b.to(torch.uint8).view(npg, -1))
        out.append(torch.cat(parts, 1).cpu().numpy())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=sorted(texts.MODELS))
    ap.add_argument('--limit', type=int, default=0, help='only the first N sequences of each domain')
    args = ap.parse_args()
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    path = os.path.join(HERE, 'results', f'{args.model}.jsonl')
    done = set()
    if os.path.exists(path):
        done = {(r['domain'], r['sample']) for r in map(json.loads, open(path))}
    out = open(path, 'a')

    tok, model = texts.load_model(args.model)
    T, C = texts.T, texts.C
    c, s = kvc.rotary(model, T)
    mid = slice(kvc.SINK, T - kvc.WIN)

    # The queries after RoPE: the last 128 of the prefill rank the pages; during decoding they select them.
    mt = model.config.model_type
    mod = importlib.import_module(f'transformers.models.{mt}.modeling_{mt}')
    orig = mod.apply_rotary_pos_emb

    def patched(q, k, cos, sin, *a, **kw):
        qo, ko = orig(q, k, cos, sin, *a, **kw)
        if STATE.get('capture') is not None:
            STATE['capture'].append(qo[0, :, -128:].half())
        STATE['q'] = qo
        return qo, ko
    mod.apply_rotary_pos_emb = patched

    shared = {}
    for dom, si, ids in texts.sequences(tok):
        if (args.limit and si >= args.limit) or (dom, si) in done:
            continue
        cal = texts.CAL_FOR[dom]
        if cal not in shared:
            shared[cal] = torch.load(os.path.join(HERE, 'bases', args.model, f'{cal}.pt'))
        Z = shared[cal]
        t_seq = time.time()
        torch.cuda.reset_peak_memory_stats()
        rows = []

        STATE['capture'] = []
        K, V = kvc.prefill(model, ids[:T])
        Q = torch.stack(STATE['capture'])                               # [L, Hq, 128, D]
        STATE['capture'] = None
        L, H, _, D = K.shape
        p = L * H * D
        n0 = kvc.tok_nll(model, ids, K, V, T)
        dep = kvc.tok_nll_noprefix(model, ids, T) - n0
        order = dep.argsort(descending=True)
        masks = {'all': torch.ones_like(dep, dtype=torch.bool)}
        for frac in (0.10, 0.25):
            mk = torch.zeros_like(dep, dtype=torch.bool)
            mk[order[:int(frac * dep.numel())]] = True
            masks[f'top{int(frac * 100)}'] = mk
        X = {'k': kvc.flat(kvc.unrope(K.float(), c, s)[:, :, mid]).cpu().pin_memory(),
             'v': kvc.flat(V[:, :, mid].float()).cpu().pin_memory()}
        n = X['k'].shape[0]
        Nel = 2 * n * p
        npg = (n + PAGE - 1) // PAGE

        def emit(method, params, nt, **extra):
            dn = {k: float((nt - n0)[m_].mean()) for k, m_ in masks.items()}
            r = dict(model=args.model, domain=dom, sample=si, method=method, params=params, dnll=dn, **extra)
            rows.append(r)
            print(f"{args.model} {dom} {si} {method:<8} {params} dNLL all={dn['all']:+.4f} top10={dn['top10']:+.4f} "
                  + ' '.join(f'{k}={v:.3f}' for k, v in extra.items()), flush=True)

        for b in KVTC_BUDGETS:
            kh, vh, bits = kvc.encode_cache(lambda nm: kvc.Basis.saved(Z[nm]), b, X, K, V, c, s, mid)
            emit('kvtc', dict(budget=b), kvc.tok_nll(model, ids, kh, vh, T), store_bpe=bits / Nel, gpu_bpe=bits / Nel)
            del kh, vh
            torch.cuda.empty_cache()

        torch.cuda.synchronize()
        t0 = time.time()
        A, basis_bits = {}, 0
        for nm in ('k', 'v'):
            bg = kvc.Basis.saved(Z[nm], kvc.NG)
            Xg = X[nm].to(kvc.DEV)
            A[nm], bb = kvc.adapted(bg, Xg, 64, kvc.residual_svd(bg, Xg, 64))
            basis_bits += bb
            del bg, Xg
            torch.cuda.empty_cache()
        torch.cuda.synchronize()
        t_basis = time.time() - t0

        rep = Q.shape[1] // H
        causal = torch.arange(T, device=kvc.DEV)[None, :] <= torch.arange(T - 128, T, device=kvc.DEV)[:, None]
        for bud in sorted({g[0] for g in GRID}):
            kb, vb, bits = kvc.encode_cache(lambda nm: A[nm], bud, X, K, V, c, s, mid)
            bits_b = bits + basis_bits
            emit('base', dict(budget=bud), kvc.tok_nll(model, ids, kb, vb, T),
                 store_bpe=bits_b / Nel, gpu_bpe=bits_b / Nel, t_base_basis=t_basis)
            grid = [g for g in GRID if g[0] == bud]
            rank = {}
            for l in range(L):
                sc_ = (Q[l].float() @ kb[l].float().repeat_interleave(rep, 0).transpose(-1, -2)) / math.sqrt(D)
                pr = torch.softmax(sc_.masked_fill(~causal, float('-inf')), -1).sum(1).view(H, rep, T).sum(1)[:, mid]
                rank[l] = torch.nn.functional.pad(pr, (0, npg * PAGE - n)).view(H, npg, PAGE).sum(-1)
                del sc_, pr
            for eps in sorted({g[1] for g in grid}):
                kr, vr = {}, {}
                usize = np.zeros((L, H, npg), dtype=np.int64)
                for l in range(L):
                    qs = {}
                    for nm, E, Bs, dst in (('k', K, kb, kr), ('v', V, vb, vr)):
                        Rr = E[l, :, mid].float() - Bs[l, :, mid].float()
                        sig = Rr.std(1, keepdim=True).clamp_min(1e-6).half().float()
                        q = torch.round(Rr / (2 * eps * sig)).clamp(-32767, 32767)
                        dst[l] = (Bs[l, :, mid].float() + q * 2 * eps * sig).half()
                        qs[nm] = page_bytes(q, npg)
                        del Rr, q
                    for h in range(H):
                        for g in range(npg):
                            co = zlib.compressobj(9, zlib.DEFLATED, -15)
                            usize[l, h, g] = len(co.compress(qs['k'][h][g].tobytes() + qs['v'][h][g].tobytes()) + co.flush())
                    del qs
                unit = torch.from_numpy(usize).to(kvc.DEV).float()
                for S in sorted({g[2] for g in grid if g[1] == eps}):
                    stored = {}
                    for l in range(L):
                        pm = torch.zeros(H, npg, dtype=torch.bool, device=kvc.DEV)
                        pm.scatter_(1, rank[l].topk(max(1, int(round(S * npg))), 1).indices, True)
                        stored[l] = pm
                    st_bits = float(sum((unit[l] * stored[l]).sum() for l in range(L))) * 8 + 2 * p * 16 + L * H * npg
                    STATE.update(mid=mid, n=n, npg=npg, f=F_SEL, prev={}, new_bytes=0.0, sel_pages=0, hit_pages=0,
                                 stored=stored, unit={l: unit[l] for l in range(L)}, kr=kr, vr=vr)
                    nt = blockwise_nll(model, ids, kb, vb, T)
                    nblk = math.ceil((C - 1) / BLK)
                    emit('two_tier', dict(base=bud, eps=eps, S=S), nt,
                         store_bpe=(bits_b + st_bits) / Nel, gpu_bpe=bits_b / Nel, refine_bpe=st_bits / Nel,
                         hit=STATE['hit_pages'] / max(1, STATE['sel_pages']),
                         new_kb_per_block=STATE['new_bytes'] / nblk / 1024)
                for k_ in ('kr', 'vr', 'stored', 'unit', 'prev'):
                    STATE.pop(k_, None)
                del kr, vr, unit
                torch.cuda.empty_cache()
            del kb, vb, rank
            torch.cuda.empty_cache()

        for r in rows:
            out.write(json.dumps(r) + '\n')
        out.flush()
        del K, V, Q, X, A
        torch.cuda.empty_cache()
        print(f'{args.model} {dom} {si} done in {time.time() - t_seq:.1f} s, '
              f'peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB', flush=True)


if __name__ == '__main__':
    main()
