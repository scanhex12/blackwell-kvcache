"""Microbenchmarks of decompressing the two-tier cache, each part in its own process.
  pages:<codec>   real page chunks of one sample: latency and throughput of one batch of P random pages,
                  P = 1 .. all, for every engine (DE from host NUMA memory / from GPU memory, nvCOMP hardware backend,
                  nvCOMP on the SMs from GPU memory / host memory / after a gather and copy)
  token:<codec>   one decode step of the lag1 pattern: 28 calls (one per layer) of P pages each, P = 25, 100, 175/28*..
  resume:<codec>  the packed base codes of a sample in 64 KiB chunks (what a resumed sequence loads), decompressed
                  in one batch; with the copies and the GEMM of the reconstruction for scale
  contention      a decode-like workload on the main stream while d MB of page chunks per step are decompressed on a
                  side stream: what decompressing on the SMs costs the decode step, and what the DE saves
  copy            host-to-device copy bandwidth from pinned memory (the transfer without compression)
  python bench_de.py --part pages:deflate_raw
"""
import os, sys, json, argparse, time, math
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C


def fmt_and_de():
    pj = C.preflight()
    fmt = C.de_format(pj) or 'deflate_raw'
    return fmt, bool(pj.get('de_ok')), pj


def parts():
    fmt, de, pj = fmt_and_de()
    codecs = [fmt] + [c for c in ('snappy', 'lz4') if c != fmt]
    return [f'pages:{c}' for c in codecs] + [f'token:{fmt}'] + [f'resume:{c}' for c in codecs] + ['contention', 'copy']


def engines_for(codec, de, pj):
    e = C.working_engines(pj, codec)
    if codec != 'deflate_zlib':
        e += ['nvcomp_sm_h2d', 'nvpy_sm_dev']
    return e


def make_engine(name, store, dst, act, stream):
    if name.startswith('de_'):
        return C.DEEngine(store, name[3:], dst, act)
    lib, backend, kind = name.split('_', 2)
    return (C.NvpyEngine if lib == 'nvpy' else C.NvcompEngine)(store, backend, kind, dst, stream)


def page_store(codec):
    smp = C.load_sample(C.samples()[0], kv=False)
    ch = C.page_chunks(smp)
    t = time.time()
    st = C.Store(codec, C.compress_all(codec, ch), [len(x) for x in ch])
    return smp, st, time.time() - t


def bench_pages(res, codec):
    fmt, de, pj = fmt_and_de()
    smp, st, cs = page_store(codec)
    SLOT = C.slot_bytes(smp)
    N = len(st.sizes)
    res.put(f'pages:{codec}/store', dict(chunks=N, raw_mb=st.raw.sum() / 1e6, comp_mb=st.sizes.sum() / 1e6, compress_s=cs))
    dst = C.dev_alloc(N * SLOT); act = C.dev_alloc(4 * N)
    stream = torch.cuda.Stream()
    rng = np.random.default_rng(0)
    sizes = [1, 8, 32, 100, 175, 400, 1000, 2800, 10000, N]
    for en in engines_for(codec, de, pj):
        def one():
            e = make_engine(en, st, dst, act, stream.cuda_stream)
            out = {}
            for P in sizes:
                if en.endswith('h2d') and P > 10000:
                    continue
                ids = np.sort(rng.choice(N, P, replace=False)) if P < N else np.arange(N)
                offs = np.arange(P) * SLOT
                f = lambda: e.run(ids, offs, stream.cuda_stream)
                tm = C.cuda_time(f, n=20 if P <= 2800 else 5)
                out[str(P)] = dict(ms=tm * 1e3, comp_gbs=st.sizes[ids].sum() / tm / 1e9, raw_gbs=st.raw[ids].sum() / tm / 1e9,
                                   comp_kb=st.sizes[ids].sum() / 1024)
            # correctness of a batch of the first 64 chunks
            e.run(np.arange(64), np.arange(64) * SLOT, stream.cuda_stream)
            torch.cuda.synchronize()
            got = dst.download(64 * SLOT)
            ok = all(got[j * SLOT:j * SLOT + st.raw[i]].tobytes() ==
                     C.decompress_bytes(codec, st.host[st.offs[i]:st.offs[i] + st.sizes[i]].tobytes(), int(st.raw[i]))
                     for j, i in enumerate(np.arange(64)))
            out['correct'] = ok
            return out
        res.guard(f'pages:{codec}/{en}', one)
    st.free(); dst.free(); act.free()


def bench_token(res, codec):
    """lag1 pattern: per step, 28 layer calls of P pages each on one stream."""
    fmt, de, pj = fmt_and_de()
    smp, st, _ = page_store(codec)
    m = smp['meta']; L, H, npg = m['L'], m['H'], m['npg']
    SLOT = C.slot_bytes(smp)
    PMAX = 200
    dst = C.dev_alloc(L * PMAX * SLOT); act = C.dev_alloc(4 * L * PMAX)
    stream = torch.cuda.Stream()
    rng = np.random.default_rng(1)
    for en in engines_for(codec, de, pj):
        def one():
            e = make_engine(en, st, dst, act, stream.cuda_stream)
            out = {}
            for P in (6, 25, 100, 200):
                plan = []
                for l in range(L):
                    ids = (l * H) * npg + rng.choice(H * npg, P, replace=False)
                    plan.append((ids, (l * PMAX + np.arange(P)) * SLOT, l * PMAX + np.arange(P)))

                def f():
                    for ids, offs, sl in plan:
                        e.run(ids, offs, stream.cuda_stream, act_slots=sl)
                tm = C.cuda_time(f, n=20)
                # host time to submit (without waiting)
                torch.cuda.synchronize(); t0 = time.perf_counter(); f(); submit = time.perf_counter() - t0; torch.cuda.synchronize()
                comp = sum(st.sizes[x[0]].sum() for x in plan)
                out[str(P)] = dict(ms=tm * 1e3, submit_ms=submit * 1e3, comp_kb=comp / 1024, pages=P * L)
            return out
        res.guard(f'token:{codec}/{en}', one)
    st.free(); dst.free(); act.free()


def bench_resume(res, codec):
    fmt, de, pj = fmt_and_de()
    name = C.samples()[0]
    d = os.path.join(C.DATA, name)
    raw = np.concatenate([np.load(os.path.join(d, 'base_codes_k.npy')), np.load(os.path.join(d, 'base_codes_v.npy'))])
    big = 65536 if not C.de_max_len() else min(65536, C.de_max_len())
    ch = [raw[i:i + big].tobytes() for i in range(0, raw.size, big)]
    st = C.Store(codec, C.compress_all(codec, ch), [len(x) for x in ch])
    res.put(f'resume:{codec}/store', dict(chunks=len(ch), chunk=big, raw_mb=st.raw.sum() / 1e6, comp_mb=st.sizes.sum() / 1e6))
    SLOT = (big + 15) // 16 * 16
    dst = C.dev_alloc(len(ch) * SLOT); act = C.dev_alloc(4 * len(ch))
    stream = torch.cuda.Stream()
    ids = np.arange(len(ch)); offs = ids * SLOT
    for en in engines_for(codec, de, pj):
        def one():
            e = make_engine(en, st, dst, act, stream.cuda_stream)
            tm = C.cuda_time(lambda: e.run(ids, offs, stream.cuda_stream), n=20)
            return dict(ms=tm * 1e3, comp_gbs=st.sizes.sum() / tm / 1e9, raw_gbs=st.raw.sum() / tm / 1e9)
        res.guard(f'resume:{codec}/{en}', one)
    if codec == fmt:
        def gemm():
            m = json.load(open(os.path.join(d, 'meta.json')))
            n, p = m['n'], m['L'] * m['H'] * m['D']
            Y = torch.randn(n, 2112, device=C.DEV, dtype=torch.half); Vt = torch.randn(2112, p, device=C.DEV, dtype=torch.half)
            mu = torch.randn(p, device=C.DEV, dtype=torch.half)
            tm = C.cuda_time(lambda: [torch.addmm(mu, Y, Vt) for _ in range(2)], n=10)
            return dict(ms_k_and_v=tm * 1e3, shape=[n, 2112, p])
        res.guard('resume/gemm_reconstruct', gemm)
    st.free(); dst.free(); act.free()


def bench_copy(res):
    out = {}
    for mb in (0.1, 1, 8.4, 64, 470):
        nb = int(mb * 1e6)
        h = torch.empty(nb, dtype=torch.uint8, pin_memory=True); dv = torch.empty(nb, dtype=torch.uint8, device=C.DEV)
        tm = C.cuda_time(lambda: dv.copy_(h, non_blocking=True), n=10)
        out[str(mb)] = dict(ms=tm * 1e3, gbs=nb / tm / 1e9)
        del h, dv
    res.put('copy/h2d_pinned', out)


def bench_contention(res):
    fmt, de, pj = fmt_and_de()
    smp, st, _ = page_store(fmt)
    SLOT = C.slot_bytes(smp)
    N = len(st.sizes)
    h, inter, B, T, Hq, Hk, D = 3584, 18944, 8, 8192, 28, 4, 128
    g = torch.Generator(device=C.DEV).manual_seed(0)
    W = [dict(q=torch.randn(h, h, device=C.DEV, dtype=torch.half, generator=g) * 0.01, k=torch.randn(h, Hk * D, device=C.DEV, dtype=torch.half, generator=g) * 0.01,
              v=torch.randn(h, Hk * D, device=C.DEV, dtype=torch.half, generator=g) * 0.01, o=torch.randn(h, h, device=C.DEV, dtype=torch.half, generator=g) * 0.01,
              g=torch.randn(h, inter, device=C.DEV, dtype=torch.half, generator=g) * 0.01, u=torch.randn(h, inter, device=C.DEV, dtype=torch.half, generator=g) * 0.01,
              d=torch.randn(inter, h, device=C.DEV, dtype=torch.half, generator=g) * 0.01) for _ in range(4)]
    KV = [(torch.randn(B, Hk, T, D, device=C.DEV, dtype=torch.half, generator=g), torch.randn(B, Hk, T, D, device=C.DEV, dtype=torch.half, generator=g)) for _ in range(4)]
    x0 = torch.randn(B, h, device=C.DEV, dtype=torch.half, generator=g)
    main_s, side_s = torch.cuda.Stream(), torch.cuda.Stream()

    def step():
        with torch.cuda.stream(main_s):
            x = x0
            for _ in range(7):
                for w, (kc, vc) in zip(W, KV):
                    q = (x @ w['q']).view(B, Hq, 1, D)
                    _ = x @ w['k']; _ = x @ w['v']
                    a = F.scaled_dot_product_attention(q, kc, vc, enable_gqa=True).reshape(B, h)
                    x = x + a @ w['o']
                    x = x + (F.silu(x @ w['g']) * (x @ w['u'])) @ w['d']
                    x = x * 0.5
            return x
    t_step = C.cuda_time(step, n=20)
    res.put('contention/step', dict(ms=t_step * 1e3, batch=B, ctx=T))
    per_page = st.sizes.mean()
    dst = C.dev_alloc(N * SLOT); act = C.dev_alloc(4 * N)
    rng = np.random.default_rng(2)
    engs = C.working_engines(pj, fmt)
    for en in engs:
        def one():
            e = make_engine(en, st, dst, act, side_s.cuda_stream)
            out = {}
            for dmb in (0.25, 1.0, 2.5, 5.0, 10.0):
                npl = max(1, int(dmb * 1e6 / 28 / per_page))
                if npl * 28 > N:
                    continue
                perm = rng.permutation(N)[:npl * 28]
                plan = [(perm[l * npl:(l + 1) * npl], (l * npl + np.arange(npl)) * SLOT, l * npl + np.arange(npl)) for l in range(28)]

                def dec():
                    for ids, offs, sl in plan:
                        e.run(ids, offs, side_s.cuda_stream, act_slots=sl)

                def both():
                    dec(); step()
                t_dec = C.cuda_time(dec, n=10); t_both = C.cuda_time(both, n=10)
                out[str(dmb)] = dict(comp_mb=float(st.sizes[perm].sum() / 1e6), dec_ms=t_dec * 1e3, both_ms=t_both * 1e3,
                                     slowdown=t_both / t_step, ideal_ms=max(t_step, t_dec) * 1e3)
            return out
        res.guard(f'contention/{en}', one)
    st.free(); dst.free(); act.free()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='')
    ap.add_argument('--list', action='store_true')
    a = ap.parse_args()
    C.init()
    if a.list:
        print(' '.join(parts())); return
    res = C.Results('bench')
    kind, _, codec = a.part.partition(':')
    if kind == 'pages':
        bench_pages(res, codec)
    elif kind == 'token':
        bench_token(res, codec)
    elif kind == 'resume':
        bench_resume(res, codec)
    elif kind == 'contention':
        bench_contention(res)
    elif kind == 'copy':
        bench_copy(res)
    else:
        raise SystemExit(f'unknown part {a.part}')


if __name__ == '__main__':
    main()
