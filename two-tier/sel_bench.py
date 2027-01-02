"""A fast bench for the choice of the refined pages of KVTC-2 (and a check of the proxy on KVTC and KVTC-2 points of
known task accuracy).

For each prompt (the first requests of results/tasks/<model>/<task>/prompts.jsonl) the greedy answer of the exact
cache is computed once (results/selbench/<model>/answers.json). Then, once per prompt:
  - the exact prefill in chunks, with the queries of its last 128 positions captured;
  - the answer fed with the exact cache (teacher forcing): the exact log-probabilities and the decode queries, which
    only the oracle selectors use;
  - the base of KVTC-2 (the same code as gen.Engine: the per-sequence basis, the dynamic programming, the codes after
    Deflate), the refinement of every page (the residual with the step 2 eps sigma per channel) and the Deflate-9
    size of every page for every page size;
  - the scores of every selector.
Then each variant (selector x page size x S) only puts the refinement of its pages into the cache and feeds the answer
again: about a fifth of a second. Metrics per prompt: the mean over the answer positions (the first token comes from
the exact prefill, as in the protocol) of KL(exact || compressed), the NLL increase of the exact answer, and the share
of positions whose greedy token is the exact one. Bits as in gen.Engine: sinks, base codes and side data, the
per-sequence basis, the stored refinements, sigma and the page bitmap; CR = 16 / bits per element. The tokens of the
answer stay exact (no compression of the window while the answer is fed).

  python sel_bench.py --tasks litm:10 ruler_vt:10 qasper:10 --base 0.15:1.5 --S 0.03 \\
      --selectors attn_gen attn attn2 out oracle_out random none all --pages 16 64 128 --name phase1
  python sel_bench.py --tasks litm:30 --kvtc 1.0 0.5 0.25 --base 0.15:1.5 --S 0.03 --selectors attn_gen --pages 16 \\
      --name proxy
"""
import argparse
import json
import math
import os
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from transformers import DynamicCache

import gen
import kvc
import texts
from two_tier import per_byte

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_PROMPT = 8192           # QASPER prompts up to 8K tokens: the copies of the exact, base and refined cache fit in 22 GB
MAX_ANSWER = 32
NQ_SNAP = 32                # the observation window of the SnapKV selector and its pooling kernel
SNAP_KERNEL = 7
# also snap:<window>:<kernel> (SnapKV: the attention of the last window prefill queries, max-pooled over kernel tokens)
SELECTORS = ('h2o', 'h2on', 'attn_gen', 'attn', 'attn2', 'attnmax', 'snapkv', 'err', 'out', 'oracle_attn', 'oracle_out', 'random',
             'none', 'all')
THREADS = ThreadPoolExecutor(16)


# ------------------------------------------------------------------ prompts and exact answers

def litm_qfirst(tok, n):
    """The LITM prompts of run_tasks.litm_examples with the key before the JSON data: the end of the prompt no longer
    names the key, so the last prefill queries do not point at the needle."""
    import run_tasks
    head = 'Extract the value corresponding to the specified key in the JSON object below.\n\n'
    rows = []
    for prompt, value, pos in run_tasks.litm_examples(n):
        i, j = prompt.index('\n\nKey: '), prompt.index('\nCorresponding value:')
        new = head + prompt[i + 2:j] + '\n\n' + prompt[len(head):i] + '\n\nCorresponding value:'
        import hashlib
        rows.append(dict(key='qfirst-' + hashlib.sha1(new.encode()).hexdigest(), kind='gen',
                         ids=tok(new).input_ids))
    return rows


def load_prompts(model_key, task, n, tok=None):
    if task == 'litm_qfirst':
        return litm_qfirst(tok, n)
    rows, seen = [], set()
    for line in open(os.path.join(HERE, 'results', 'tasks', model_key, task, 'prompts.jsonl')):
        r = json.loads(line)
        if r['kind'] != 'gen' or r['key'] in seen or len(r['ids']) > MAX_PROMPT:
            continue
        seen.add(r['key'])
        rows.append(r)
        if len(rows) == n:
            break
    return rows


def install_full_capture(model):
    """A second wrapper of the query hook of gen: with STATE['capture_all'] a list, the queries of every position of
    every layer are appended to it (in pinned host memory)."""
    import sys
    mod = sys.modules[type(model).__module__]
    if getattr(mod, '_kv_full_hooked', False):
        return
    inner = mod.apply_rotary_pos_emb

    def patched(q, k, cos, sin, *a, **kw):
        qo, ko = inner(q, k, cos, sin, *a, **kw)
        if gen.STATE.get('capture_all') is not None:
            gen.STATE['capture_all'].append(qo[0].to('cpu', copy=True))
        return qo, ko
    mod.apply_rotary_pos_emb = patched
    mod._kv_full_hooked = True


def prefill(model, ids, capture, capture_all=False):
    """The exact prefill in chunks of gen.PREFILL_CHUNK tokens; with capture, the queries of the last 128 positions
    [L, Hq, 128, D]. Returns the cache, the hidden state of the last position and the queries."""
    P = ids.numel()
    cuts = list(range(0, P, gen.PREFILL_CHUNK)) + [P]
    if len(cuts) > 2 and P - cuts[-2] < 128:
        del cuts[-2]
    cache = DynamicCache(config=model.config)
    dev_ids = ids[None].to(kvc.DEV)
    Q = None
    gen.STATE['capture_all'] = [] if capture_all else None
    with torch.no_grad():
        for j in range(len(cuts) - 1):
            last = j + 2 == len(cuts)
            gen.STATE['capture'] = [] if capture and last else None
            a_, b_ = cuts[j], cuts[j + 1]
            h = model.model(input_ids=dev_ids[:, a_:b_], cache=cache, use_cache=True,
                            position_ids=torch.arange(a_, b_, device=kvc.DEV)[None]).last_hidden_state[0, -1]
            if capture and last:
                Q = torch.stack(gen.STATE['capture'])
    gen.STATE['capture'] = None
    Qall = None
    if capture_all:
        caps = gen.STATE['capture_all']
        nl = len(caps) // (len(cuts) - 1)
        Qall = [torch.cat(caps[l::nl], 1) for l in range(nl)]                 # per layer [Hq, P, D] on the host
    gen.STATE['capture_all'] = None
    return cache, h, Q, Qall


def greedy_answer(model, tok, ids, eos):
    cache, h, _, _ = prefill(model, ids, False)
    out, pos = [], ids.numel()
    with torch.no_grad():
        for _ in range(MAX_ANSWER):
            nxt = int(model.lm_head(h[None]).float()[0].argmax())
            if nxt in eos:
                break
            out.append(nxt)
            if '\n' in tok.decode(out, skip_special_tokens=True).lstrip():
                break
            h = model.model(input_ids=torch.tensor([[nxt]], device=kvc.DEV), cache=cache, use_cache=True,
                            position_ids=torch.tensor([[pos]], device=kvc.DEV)).last_hidden_state[0, -1]
            pos += 1
    del cache
    return out


def feed_answer(model, cache, y, P):
    """Log-probabilities [k-1, V] of the answer tokens y[1:] fed after the prompt of P tokens; the cache is cropped back
    to the prompt."""
    inp = torch.tensor([y[:-1]], device=kvc.DEV)
    # the linear-attention layers of hybrid models (Qwen3.5) keep a recurrent state that crop does not roll back:
    # save their states and put them back
    saved = [(ly, {i: t.clone() for i, t in ly.conv_states.items() if t is not None},
              {i: t.clone() for i, t in ly.recurrent_states.items() if t is not None})
             for ly in cache.layers if hasattr(ly, 'recurrent_states')]
    with torch.no_grad():
        lg = model(input_ids=inp, cache=cache, use_cache=True,
                   position_ids=torch.arange(P, P + len(y) - 1, device=kvc.DEV)[None]).logits[0].float()
    for ly in cache.layers:
        if not hasattr(ly, 'recurrent_states'):
            ly.crop(-(len(y) - 1))
    for ly, conv, rec in saved:
        for i, t in conv.items():
            ly.conv_states[i] = t
        for i, t in rec.items():
            ly.recurrent_states[i] = t
    return torch.log_softmax(lg, -1)


def metrics(lp, lp_ex, y):
    tgt = torch.tensor(y[1:], device=kvc.DEV)
    kl = (lp_ex.exp() * (lp_ex - lp)).sum(-1).mean()
    dnll = (lp_ex.gather(1, tgt[:, None]) - lp.gather(1, tgt[:, None])).mean()
    top1 = (lp.argmax(-1) == tgt).float().mean()
    return dict(kl=float(kl), dnll=float(dnll), top1=float(top1))


# ------------------------------------------------------------------ the refinement and its sizes

def page_bytes_p(q, npg, ps):
    """two_tier.page_bytes with a page of ps tokens: q [H, n, D] integer codes -> per head [npg, bytes] uint8."""
    H, n, D = q.shape
    qp = torch.nn.functional.pad(q, (0, 0, 0, npg * ps - n)).view(H, npg, ps, D).long()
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
            z = qp[h][:, :, cols].transpose(1, 2)
            if k == 0:
                parts.append(z.to(torch.int16).contiguous().view(torch.uint8).view(npg, -1))
                continue
            if k == 1:
                parts.append(z.to(torch.int8).contiguous().view(torch.uint8).view(npg, -1))
                continue
            u = z + m[cols][None, :, None]
            g = (ps + k - 1) // k
            u = torch.nn.functional.pad(u, (0, g * k - ps)).view(npg, cols.numel(), g, k)
            Bc = B[cols][None, :, None]
            b = torch.zeros(u.shape[:3], dtype=torch.long, device=u.device)
            for i in reversed(range(k)):
                b = b * Bc + u[..., i]
            parts.append(b.to(torch.uint8).view(npg, -1))
        out.append(torch.cat(parts, 1).cpu().numpy())
    return out


def _deflate9(buf):
    co = zlib.compressobj(9, zlib.DEFLATED, -15)
    return len(co.compress(buf) + co.flush())


def page_units(qk, qv, npg, ps):
    """Deflate-9 bytes of every page of one layer: [H, npg] (K and V of a page in one stream, as gen.Engine)."""
    bk, bv = page_bytes_p(qk, npg, ps), page_bytes_p(qv, npg, ps)
    bufs = [bk[h][g].tobytes() + bv[h][g].tobytes() for h in range(len(bk)) for g in range(npg)]
    return np.array(list(THREADS.map(_deflate9, bufs, chunksize=256)), dtype=np.int64).reshape(len(bk), npg)


def page_sum(s, ps):
    """[H, n] token scores -> [H, npg] page scores (the last page may be partial)."""
    H, n = s.shape
    npg = -(-n // ps)
    return torch.nn.functional.pad(s, (0, npg * ps - n)).view(H, npg, ps).sum(-1)


# ------------------------------------------------------------------ the scores of the selectors

def attention(Qh, K, qpos, scale):
    """Softmax probabilities [Hq, nq, T] of the queries Qh [Hq, nq, D] at positions qpos over K [H, T, D] (GQA)."""
    Hq, nq, D = Qh.shape
    H, T, _ = K.shape
    rep = Hq // H
    sc = torch.bmm(Qh.float().reshape(H, rep * nq, D) * scale, K.float().transpose(1, 2)).view(Hq, nq, T)
    causal = torch.arange(T, device=kvc.DEV)[None, :] <= qpos[:, None]
    return torch.softmax(sc.masked_fill(~causal[None], float('-inf')), -1)


def out_score(A, Qh, dK, dV, Vfull, a, b, scale):
    """The first-order contribution of each token of [a, b) to the error of the attention output, summed over the
    queries: sum_q a^2 (|dv|^2 + dl^2 |v - o_q|^2), dl = q.dk / sqrt(D). A [Hq, nq, T]; returns [H, n]."""
    Hq, nq, T = A.shape
    H, n, D = dK.shape
    rep = Hq // H
    Vf = Vfull.float()
    o = torch.bmm(A.view(H, rep * nq, T), Vf).view(Hq, nq, D)                          # exact outputs
    Vr = Vf[:, a:b]
    vo = torch.bmm(o.view(H, rep * nq, D), Vr.transpose(1, 2)).view(Hq, nq, n)
    dist = (Vr * Vr).sum(-1).repeat_interleave(rep, 0)[:, None, :] - 2 * vo + (o * o).sum(-1)[..., None]
    dl = torch.bmm(Qh.float().reshape(H, rep * nq, D) * scale, dK.float().transpose(1, 2)).view(Hq, nq, n)
    dv2 = (dV.float() ** 2).sum(-1).repeat_interleave(rep, 0)[:, None, :]
    Ar = A[..., a:b]
    s = (Ar * Ar * (dv2 + dl * dl * dist.clamp_min(0))).sum(1)                            # [Hq, n]
    return s.view(H, rep, n).sum(1)


def h2o_scores(Qa, K, a, b, scale, block=512):
    """The attention of every prefill query summed per token of [a, b) (H2O), and the same divided by the number of
    queries that see the token. Qa [Hq, P, D] on the host, K [H, P, D]. Returns two [H, n]."""
    Hq, P, D = Qa.shape
    H = K.shape[0]
    rep = Hq // H
    acc = torch.zeros(Hq, P, device=kvc.DEV)
    kf = K.half()
    pos = torch.arange(P, device=kvc.DEV)
    for i in range(0, P, block):
        q = Qa[:, i:i + block].to(kvc.DEV).half()
        m = q.shape[1]
        sc = torch.bmm((q * scale).reshape(H, rep * m, D), kf.transpose(1, 2)).view(Hq, m, P).float()
        causal = pos[None, :] <= (i + torch.arange(m, device=kvc.DEV))[:, None]
        acc += torch.softmax(sc.masked_fill(~causal[None], float('-inf')), -1).sum(1)
        del q, sc
    s = acc[:, a:b].view(H, rep, b - a).sum(1)
    return s, s / (P - pos[a:b]).float()[None]


def layer_scores(sel, Q, Qd, Kex, Vex, Kbase, dK, dV, a, b, P, scale, gen_rng, Qa=None):
    """Token scores [H, n] of every selector of sel for one layer."""
    out = {}
    n = b - a
    H = dK.shape[0]
    nq = Q.shape[1]
    qpos = torch.arange(P - nq, P, device=kvc.DEV)
    rep = Q.shape[0] // H
    if 'attn_gen' in sel:
        # gen.Engine: the probabilities over the keys after the base was written
        A = attention(Q, Kbase, qpos, scale)
        out['attn_gen'] = A[..., a:b].sum(1).view(H, rep, n).sum(1)
        del A
    snaps = [s for s in sel if s.startswith('snap:')]
    if sel & {'attn', 'attn2', 'attnmax', 'snapkv', 'out'} or snaps:
        A = attention(Q, Kex, qpos, scale)
        Ar = A[..., a:b]
        if 'attn' in sel:
            out['attn'] = Ar.sum(1).view(H, rep, n).sum(1)
        if 'attn2' in sel:
            out['attn2'] = (Ar * Ar).sum(1).view(H, rep, n).sum(1)
        if 'attnmax' in sel:
            out['attnmax'] = Ar.amax(1).view(H, rep, n).amax(1)
        if 'snapkv' in sel:
            s = Ar[:, -NQ_SNAP:].sum(1).view(H, rep, n).sum(1)
            out['snapkv'] = torch.nn.functional.max_pool1d(s[:, None], SNAP_KERNEL, 1, SNAP_KERNEL // 2)[:, 0]
        for s_ in snaps:
            w, k = (int(x) for x in s_.split(':')[1:])
            s = Ar[:, -w:].sum(1).view(H, rep, n).sum(1)
            out[s_] = s if k == 1 else torch.nn.functional.max_pool1d(s[:, None], k, 1, k // 2)[:, 0]
        if 'out' in sel:
            out['out'] = out_score(A, Q, dK, dV, Vex, a, b, scale)
        del A, Ar
    if sel & {'h2o', 'h2on'}:
        out['h2o'], out['h2on'] = h2o_scores(Qa, Kex, a, b, scale)
    if sel & {'oracle_attn', 'oracle_out'}:
        qd = torch.full((Qd.shape[1],), P, device=kvc.DEV)             # the answer sees the whole prompt
        A = attention(Qd, Kex, qd, scale)
        if 'oracle_attn' in sel:
            out['oracle_attn'] = A[..., a:b].sum(1).view(H, rep, n).sum(1)
        if 'oracle_out' in sel:
            out['oracle_out'] = out_score(A, Qd, dK, dV, Vex, a, b, scale)
        del A
    if 'err' in sel:
        out['err'] = (dK.float() ** 2).sum(-1) + (dV.float() ** 2).sum(-1)
    if 'random' in sel:
        out['random'] = torch.rand(H, n, device=kvc.DEV, generator=gen_rng)
    return out


# ------------------------------------------------------------------ idea 6: the rate-distortion choice of the levels

def _refine(ex, bs, e):
    """The refinement of one tensor [H, n, D] with the step 2 e sigma; returns the refined tensor and the codes."""
    Rr = ex.float() - bs.float()
    sig = Rr.std(1, keepdim=True).clamp_min(1e-6).half().float()
    q = torch.round(Rr / (2 * e * sig)).clamp(-32767, 32767)
    return bs.float() + q * 2 * e * sig, q


@torch.no_grad()
def wf_layer(ex, bs, tok_w, levels, ps, n):
    """The per-page weights, distortions and Deflate-9 bytes of every level of one layer."""
    npg = -(-n // ps)
    err = lambda r: page_sum(sum(((ex[j].float() - r[j].float()) ** 2).sum(-1) for j in (0, 1)), ps)
    d = dict(w={'a': page_sum(tok_w, ps), 'a2': page_sum(tok_w * tok_w, ps)}, Db=err(bs), D={}, R={})
    for e in levels:
        (rk, qk), (rv, qv) = _refine(ex[0], bs[0], e), _refine(ex[1], bs[1], e)
        d['D'][e] = err((rk, rv))
        d['R'][e] = torch.from_numpy(page_units(qk, qv, npg, ps)).to(kvc.DEV).float()
        del rk, rv, qk, qv
    return d


@torch.no_grad()
def wf_variants(wfd, args, eps, fixed, base, exact, CL, a, b, n, L, H, dt, emit, bud):
    """Every page takes the level of the least w D + lam 8 R (or the base only); lam at the quantiles of the gain per
    bit of the level eps that refine the fractions args.wf_f of the pages."""
    ps = args.wf_page
    for spec in args.wf:
        lv = [float(x) for x in spec.split(',')]
        sel_bits = max(1, math.ceil(math.log2(len(lv) + 1)))
        for wt in args.wf_w:
            e_ref = eps if eps in lv else lv[len(lv) // 2]
            ratio = torch.cat([(d['w'][wt] * (d['Db'] - d['D'][e_ref]) / (8 * d['R'][e_ref]).clamp_min(1)).flatten()
                               for d in wfd])
            for f in args.wf_f:
                lam = float(torch.quantile(ratio.float(), 1 - f)) if ratio.numel() < 2 ** 24 else \
                    float(ratio.float().sort(descending=True).values[int(f * ratio.numel())])
                st_bytes, counts = 0.0, [0] * (len(lv) + 1)
                for l, d in enumerate(wfd):
                    cost = [d['w'][wt] * d['Db']] + [d['w'][wt] * d['D'][e] + lam * 8 * d['R'][e] for e in lv]
                    choice = torch.stack(cost).argmin(0)                       # [H, npg], 0: the base only
                    ex = [t.to(kvc.DEV, non_blocking=True) for t in exact[l]]
                    outk, outv = base[l][0].clone(), base[l][1].clone()
                    for i, e in enumerate(lv, 1):
                        m = choice == i
                        counts[i] += int(m.sum())
                        if not m.any():
                            continue
                        st_bytes += float(d['R'][e][m].sum())
                        tm = m.repeat_interleave(ps, 1)[:, :n, None]
                        outk = torch.where(tm, _refine(ex[0], base[l][0], e)[0].to(dt), outk)
                        outv = torch.where(tm, _refine(ex[1], base[l][1], e)[0].to(dt), outv)
                    counts[0] += int((choice == 0).sum())
                    CL[l].keys[0, :, a:b], CL[l].values[0, :, a:b] = outk, outv
                    del ex, outk, outv
                bits = fixed + st_bytes * 8 + L * H * (-(-n // ps)) * sel_bits
                tot = sum(counts)
                emit(f'wf:{bud}:{spec}:{wt}:{f}|{args.wf_sel}|p{ps}', bits,
                     dict(base=bud, eps=eps, selector='wf', page=ps, wf=spec, wf_w=wt, wf_f=f,
                          level_share=[c / tot for c in counts]))


@torch.no_grad()
def tier_variants(wfd, args, eps, fixed, base, exact, CL, a, b, n, L, H, dt, emit, bud, scores):
    """Idea 6 by rank (no division by the bytes): the top S of the pages by the score of args.wf_sel get the step eps
    (the coverage of the binary choice), the top u of those the finer step f (spec f<f>x<u>), and optionally the next
    r S pages the coarser step c (spec +c<c>x<r>)."""
    ps = args.wf_page
    for spec in args.tiers:
        parts = {}
        for t in spec.split('+'):
            step, frac = t[1:].split('x')
            parts[t[0]] = (float(step), float(frac))
        for S in args.S:
            st_bytes, sel_bits = 0.0, 2
            for l, d in enumerate(wfd):
                sc = scores[l]                                                 # [H, npg]
                npg = sc.shape[1]
                order = sc.argsort(1, descending=True)
                rank = torch.empty_like(order)
                rank.scatter_(1, order, torch.arange(npg, device=kvc.DEV).expand(H, npg))
                kS = max(1, int(round(S * npg)))
                choice = {eps: rank < kS}
                if 'f' in parts:
                    f, u = parts['f']
                    fine = rank < max(1, int(round(u * kS)))
                    choice[eps] = choice[eps] & ~fine
                    choice[f] = fine
                if 'c' in parts:
                    c, r = parts['c']
                    choice[c] = (rank >= kS) & (rank < kS + int(round(r * kS)))
                ex = [t.to(kvc.DEV, non_blocking=True) for t in exact[l]]
                outk, outv = base[l][0].clone(), base[l][1].clone()
                for e, m in choice.items():
                    if not m.any():
                        continue
                    st_bytes += float(d['R'][e][m].sum())
                    tm = m.repeat_interleave(ps, 1)[:, :n, None]
                    outk = torch.where(tm, _refine(ex[0], base[l][0], e)[0].to(dt), outk)
                    outv = torch.where(tm, _refine(ex[1], base[l][1], e)[0].to(dt), outv)
                CL[l].keys[0, :, a:b], CL[l].values[0, :, a:b] = outk, outv
                del ex, outk, outv
            bits = fixed + st_bytes * 8 + L * H * (-(-n // ps)) * sel_bits
            emit(f'tier:{bud}:{spec}:{S}|{args.wf_sel}|p{ps}', bits,
                 dict(base=bud, eps=eps, selector='tier', page=ps, tier=spec, S=S))


# ------------------------------------------------------------------ one prompt

def run_prompt(model, tok, r, y, engines, args, out_f, task):
    ids = torch.tensor(r['ids'])
    P = ids.numel()
    t0 = time.time()
    e0 = next(iter(engines['kvtc2'].values())) if engines['kvtc2'] else next(iter(engines['kvtc'].values()))
    L, H, D, p = e0.L, e0.H, e0.D, e0.p
    layers = e0.layers
    scale = 1 / math.sqrt(D)
    need_all = any(s in ('h2o', 'h2on') for s in args.selectors)
    cache, _, Q, Qall = prefill(model, ids, True, need_all)
    gen.STATE['capture'] = []
    lp_ex = feed_answer(model, cache, y, P)
    Qd = torch.stack(gen.STATE['capture'])
    gen.STATE['capture'] = None
    a = kvc.SINK
    nch = (P - kvc.SINK - gen.W_MIN) // gen.C_EVERY
    b = kvc.SINK + nch * gen.C_EVERY
    n = b - a
    CL = [cache.layers[g] for g in layers]
    # the exact prompt region in pinned host memory (the GPU holds the base and the refinement instead)
    exact = [tuple(t[0, :, a:b].to('cpu', copy=True).pin_memory() for t in (CL[l].keys, CL[l].values))
             for l in range(L)]
    elems = 2 * (kvc.SINK + n) * p
    sink_bits = 2 * kvc.SINK * p * 16
    rows = []

    def restore():
        for l in range(L):
            CL[l].keys[0, :, a:b] = exact[l][0].to(kvc.DEV)
            CL[l].values[0, :, a:b] = exact[l][1].to(kvc.DEV)

    def emit(variant, bits, extra=None):
        m = metrics(feed_answer(model, cache, y, P), lp_ex, y)
        row = dict(task=task, key=r['key'], variant=variant, prompt_tokens=P, answer_tokens=len(y), bits=bits,
                   elems=elems, cr=16 * elems / bits, **m, **(extra or {}))
        rows.append(row)
        out_f.write(json.dumps(row) + '\n')

    # KVTC points (the check of the proxy)
    for bud, e in engines['kvtc'].items():
        torch.manual_seed(0)
        e.c, e.s = kvc.rotary(model, P + 1)
        e.st = dict(bits=0, gpu_bits=0, elems=0)
        e.cur_B, e.cur_G = e.B, e.G
        with torch.no_grad():
            e._compress(cache, a, b)
        emit(f'kvtc:{bud}', sink_bits + e.st['bits'])
        restore()

    for (bud, eps), e in engines['kvtc2'].items():
        torch.manual_seed(0)
        e.c, e.s = kvc.rotary(model, P + 1)
        with torch.no_grad():
            X = e._rows(cache, a, b)
            m = min(64, n // 128)
            A, basis_bits = {}, 0
            for nm in ('k', 'v'):
                Ua = kvc.residual_svd(e.Zg[nm], X[nm], m, e.ng) if m else None
                A[nm], bb = kvc.adapted(e.Zg[nm], X[nm], m, Ua, e.ng)
                basis_bits += bb
                del Ua
            G = {nm: A[nm].allocate(bud * p / 16) for nm in ('k', 'v')}
            base_bits = e._encode_write(cache, a, X, A, G)
            del X, A
            torch.cuda.empty_cache()
            fixed = sink_bits + base_bits + basis_bits + 2 * p * 16        # + sigma of every channel
            base = [(CL[l].keys[0, :, a:b].clone(), CL[l].values[0, :, a:b].clone()) for l in range(L)]
            ref, units, scores = [], {ps: [] for ps in args.pages}, {ps: {s: [] for s in args.selectors}
                                                                         for ps in args.pages}
            sel = set(args.selectors) - {'none', 'all'}
            wf_levels = sorted({float(x) for spec in args.wf for x in spec.split(',')} |
                               ({eps} | {float(t[1:].split('x')[0]) for spec in args.tiers for t in spec.split('+')}
                                if args.tiers else set()))
            if wf_levels:
                sel.add(args.wf_sel)
            wfd = []
            rng = torch.Generator(device=kvc.DEV)
            rng.manual_seed(0)
            for l in range(L):
                rl, q = [], {}
                ex = [t.to(kvc.DEV, non_blocking=True) for t in exact[l]]
                for j, nm in enumerate(('k', 'v')):
                    Rr = ex[j].float() - base[l][j].float()
                    sig = Rr.std(1, keepdim=True).clamp_min(1e-6).half().float()
                    q[nm] = torch.round(Rr / (2 * eps * sig)).clamp(-32767, 32767)
                    rl.append((base[l][j].float() + q[nm] * 2 * eps * sig).to(e.dt))
                    del Rr
                ref.append(rl)
                for ps in args.pages:
                    units[ps].append(page_units(q['k'], q['v'], -(-n // ps), ps))
                del q
                Kex, Vex = CL[l].keys[0].clone(), CL[l].values[0].clone()
                Kex[:, a:b], Vex[:, a:b] = ex[0], ex[1]
                dK = ex[0].float() - base[l][0].float()
                dV = ex[1].float() - base[l][1].float()
                sc = layer_scores(sel, Q[l], Qd[l], Kex, Vex, CL[l].keys[0], dK, dV, a, b, P, scale, rng,
                                  Qall[l] if Qall is not None else None)
                for ps in args.pages:
                    for s in sel:
                        scores[ps][s].append(page_sum(sc[s], ps))
                if wf_levels:
                    wfd.append(wf_layer(ex, base[l], sc[args.wf_sel], wf_levels, args.wf_page, n))
                del Kex, Vex, dK, dV, sc, ex
        t_prep = time.time() - t0
        for ps in args.pages:
            U = np.stack(units[ps])                                       # [L, H, npg]
            npg = U.shape[2]
            bitmap = L * H * npg
            for S in args.S:
                kS = max(1, int(round(S * npg)))
                for s in args.selectors:
                    if s == 'none' and (S != args.S[0]):
                        continue
                    if s == 'all' and (S != args.S[0]):
                        continue
                    masks = []
                    for l in range(L):
                        if s == 'none':
                            pm = torch.zeros(H, npg, dtype=torch.bool, device=kvc.DEV)
                        elif s == 'all':
                            pm = torch.ones(H, npg, dtype=torch.bool, device=kvc.DEV)
                        else:
                            pm = torch.zeros(H, npg, dtype=torch.bool, device=kvc.DEV)
                            pm.scatter_(1, scores[ps][s][l].topk(kS, 1).indices, True)
                        masks.append(pm)
                    M = torch.stack(masks).cpu().numpy()
                    st_bits = int((U * M).sum()) * 8 + (bitmap if s not in ('none',) else 0)
                    bits = fixed + st_bits - (2 * p * 16 if s == 'none' else 0)
                    for l in range(L):
                        tm = masks[l].repeat_interleave(ps, 1)[:, :n, None]
                        CL[l].keys[0, :, a:b] = torch.where(tm, ref[l][0], base[l][0])
                        CL[l].values[0, :, a:b] = torch.where(tm, ref[l][1], base[l][1])
                    Sv = 0.0 if s == 'none' else (1.0 if s == 'all' else S)
                    emit(f'kvtc2:{bud}:{eps}:{Sv}|{s}|p{ps}', bits, dict(base=bud, eps=eps, S=Sv, selector=s, page=ps))
        if args.wf:
            wf_variants(wfd, args, eps, fixed, base, exact, CL, a, b, n, L, H, e.dt, emit, bud)
        if args.tiers:
            tier_variants(wfd, args, eps, fixed, base, exact, CL, a, b, n, L, H, e.dt, emit, bud,
                          scores[args.wf_page][args.wf_sel])
        restore()
        del base, ref, units, scores
        torch.cuda.empty_cache()
    del cache, exact, Q, Qd, Qall
    torch.cuda.empty_cache()
    print(f'{task} {r["key"][:8]} P={P} answer={len(y)}: {len(rows)} variants, {time.time() - t0:.1f} s', flush=True)
    return rows


# ------------------------------------------------------------------ summary

def summarize(rows, ref):
    by = {}
    for r in rows:
        by.setdefault(r['variant'], {})[(r['task'], r['key'])] = r
    keys = sorted(set(k for v in by.values() for k in v))
    tasks = sorted(set(k[0] for k in keys))
    rng = np.random.default_rng(0)
    lines = []
    head = f"{'variant':44} {'CR':>6} " + ' '.join(f'{t[:6] + " KL":>10} {"top1":>5}' for t in tasks) + \
        f" {'KL all':>8} {'dKL vs ' + (ref or '-'):>26}"
    lines.append(head)
    refd = by.get(ref, {})
    for v in sorted(by, key=lambda v: -np.mean([r['cr'] for r in by[v].values()])):
        d = by[v]
        cr = np.mean([r['cr'] for r in d.values()])
        cells = []
        for t in tasks:
            rs = [r for k, r in d.items() if k[0] == t]
            cells.append(f"{np.mean([r['kl'] for r in rs]):10.4f} {np.mean([r['top1'] for r in rs]):5.3f}")
        kl = np.mean([r['kl'] for r in d.values()])
        ci = ''
        common = [k for k in d if k in refd]
        if ref and common and v != ref:
            diff = np.array([d[k]['kl'] - refd[k]['kl'] for k in common])
            bs = [rng.choice(diff, len(diff)).mean() for _ in range(2000)]
            ci = f'{diff.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]'
        lines.append(f'{v:44} {cr:6.1f} ' + ' '.join(cells) + f' {kl:8.4f} {ci:>26}')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='llama3.1-8b-base', choices=sorted(texts.MODELS))
    ap.add_argument('--tasks', nargs='+', default=['litm:10', 'ruler_vt:10', 'qasper:10'])
    ap.add_argument('--kvtc', nargs='*', type=float, default=[])
    ap.add_argument('--base', nargs='*', default=['0.15:1.5'], help='<budget>:<eps> of the KVTC-2 base')
    ap.add_argument('--S', nargs='+', type=float, default=[0.03])
    ap.add_argument('--selectors', nargs='+', default=['attn_gen', 'attn2', 'out', 'oracle_out', 'random', 'none'],
                    help=f'{SELECTORS} or snap:<window>:<kernel>')
    ap.add_argument('--pages', nargs='+', type=int, default=[16])
    ap.add_argument('--ref', default=None, help='the variant of the paired comparison (default: the first one)')
    ap.add_argument('--name', required=True)
    ap.add_argument('--cal', default='wiki')
    ap.add_argument('--wf', nargs='*', default=[], help='idea 6: the sets of refinement steps, e.g. 1.5 0.75,1.5,3')
    ap.add_argument('--wf-sel', default='snap:8:7', help='the token weights of idea 6')
    ap.add_argument('--wf-w', nargs='+', default=['a', 'a2'], help='a: the weight of a page is its attention, a2: '
                    'the sum of the squares of the token attention')
    ap.add_argument('--wf-f', nargs='+', type=float, default=[0.02, 0.03, 0.05, 0.1],
                    help='lam at the gain per bit of the top fractions of the pages')
    ap.add_argument('--wf-page', type=int, default=32)
    ap.add_argument('--tiers', nargs='*', default=[], help='idea 6 by rank: f<step>x<u> (the top u of the top S pages '
                    'at the finer step), +c<step>x<r> (the next r S pages at the coarser step), e.g. f0.5x0.3+c3x1')
    args = ap.parse_args()
    if (args.wf or args.tiers) and args.wf_sel not in args.selectors:
        args.selectors.append(args.wf_sel)
    for ps in args.pages:
        assert ps % gen.C_EVERY == 0 or ps in (1, 2, 4, 8), ps

    tok, model = texts.load_model(args.model)
    Z = torch.load(os.path.join(HERE, 'bases', args.model, f'{args.cal}.pt'))
    ng = texts.NG.get(args.model)
    engines = dict(kvtc={}, kvtc2={})
    for bud in args.kvtc:
        engines['kvtc'][bud] = gen.Engine(model, tok, f'kvtc:{bud}', Z, ng)
    for spec in args.base:
        bud, eps = (float(x) for x in spec.split(':'))
        engines['kvtc2'][(bud, eps)] = gen.Engine(model, tok, f'kvtc2:{bud}:{eps}:0.0', Z, ng)
    del Z
    gen.install_query_hook(model)
    install_full_capture(model)
    eos = {tok.eos_token_id} if not isinstance(tok.eos_token_id, list) else set(tok.eos_token_id)

    d = os.path.join(HERE, 'results', 'selbench', args.model)
    os.makedirs(d, exist_ok=True)
    ans_path = os.path.join(d, 'answers.json')
    answers = json.load(open(ans_path)) if os.path.exists(ans_path) else {}
    out_path = os.path.join(d, f'{args.name}.jsonl')
    rows = []
    t0 = time.time()
    with open(out_path, 'w') as out_f:
        for spec in args.tasks:
            task, cnt = spec.split(':')
            for r in load_prompts(args.model, task, int(cnt), tok):
                if r['key'] not in answers:
                    answers[r['key']] = greedy_answer(model, tok, torch.tensor(r['ids']), eos)
                    json.dump(answers, open(ans_path, 'w'))
                y = answers[r['key']]
                if len(y) < 2:
                    print(f'{task} {r["key"][:8]}: answer of {len(y)} tokens, skipped')
                    continue
                rows += run_prompt(model, tok, r, y, engines, args, out_f, task)
                out_f.flush()
    ref = args.ref or (rows[0]['variant'] if rows else None)
    text = summarize(rows, ref)
    print(text)
    with open(os.path.join(d, f'{args.name}.txt'), 'w') as f:
        f.write(' '.join(sys.argv[1:]) + f'\n{time.time() - t0:.0f} s\n\n' + text + '\n')


if __name__ == '__main__':
    main()
