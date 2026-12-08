"""Checks before the measurements, each part in its own process (a CUDA fault in one part cannot spoil the others):
  info     device, driver, DE attributes, which allocations are HW-decompress capable
  de_dev   DE on real page chunks and base-code chunks resident in GPU memory, for every algorithm the DE reports and
           both Deflate framings (raw RFC 1951 and zlib); bytes and reported sizes compared with the CPU
  de_host  the same with the chunks in host NUMA memory created with CU_MEM_CREATE_USAGE_HW_DECOMPRESS
  nvcomp   nvCOMP RAW batches with the hardware and the CUDA backends
  kernel   DE (or nvCOMP on the SMs without a DE) + the unpack kernel on the reference pages of checks.npz, exact match
  decide   de_ok and the Deflate framing for the other scripts
  python preflight.py --part info
"""
import os, sys, json, argparse, shutil
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C

PARTS = ['info', 'de_dev', 'de_host', 'nvcomp', 'kernel', 'decide']


def test_chunks(smp, n_pages=400, n_big=16):
    """Real chunks: n_pages random page chunks and n_big 64 KiB chunks of the packed base codes."""
    ch = C.page_chunks(smp)
    rng = np.random.default_rng(0)
    out = [ch[i] for i in rng.choice(len(ch), n_pages, replace=False)]
    out += [ch[-1], ch[0]]
    codes = np.load(os.path.join(C.DATA, smp['meta']['domain'] + str(smp['meta']['sample']), 'base_codes_k.npy'))
    big = min(65536, C.de_max_len() or 65536)
    out += [codes[i * big:(i + 1) * big].tobytes() for i in range(n_big)]
    return out


def verify(store, dst, ids, offs, act=None):
    torch.cuda.synchronize()
    span = int(offs.max() + store.raw[ids].max())
    got = dst.download(span)
    bad = 0
    for j, (i, o) in enumerate(zip(ids, offs)):
        want = C.decompress_bytes(store.codec, store.host[store.offs[i]:store.offs[i] + store.sizes[i]].tobytes(), int(store.raw[i]))
        if got[o:o + len(want)].tobytes() != want:
            bad += 1
    out = dict(chunks=len(ids), bad=bad)
    if act is not None:
        a = act.download(4 * len(ids)).view(np.uint32)
        out['act_bytes_bad'] = int((a != store.raw[ids]).sum())
    return out


def de_part(res, kind):
    algos = C.de_algos()
    res.put(f'{kind}/algos', algos)
    if not algos:
        return
    smp = C.load_sample(C.samples()[0], kv=False)
    chunks = test_chunks(smp)
    codecs = (['deflate_raw', 'deflate_zlib'] if 'deflate' in algos else []) + [c for c in ('snappy', 'lz4') if c in algos]
    for codec in codecs:
        def one():
            st = C.Store(codec, [C.compress_bytes(codec, x) for x in chunks], [len(x) for x in chunks])
            slot = int((st.raw.max() + 15) // 16 * 16)
            dst = C.dev_alloc(slot * len(chunks)); act = C.dev_alloc(4 * len(chunks))
            dst.upload(np.zeros(dst.nbytes, np.uint8))
            e = C.DEEngine(st, kind, dst, act)
            ids = np.arange(len(chunks)); offs = ids * slot
            s = torch.cuda.Stream()
            e.run(ids, offs, s.cuda_stream)
            r = verify(st, dst, ids, offs, act)
            r['capable'] = dict(src=C.hw_capable(e.src.ptr), dst=C.hw_capable(dst.ptr), act=C.hw_capable(act.ptr))
            r['ok'] = r['bad'] == 0 and r['act_bytes_bad'] == 0
            st.free(); dst.free(); act.free()
            return r
        res.guard(f'{kind}/{codec}', one)


def nvcomp_part(res):
    smp = C.load_sample(C.samples()[0], kv=False)
    chunks = test_chunks(smp)
    for backend in (['hw'] if C.de_algos() else []) + ['sm']:
        for codec in ('deflate_raw', 'snappy', 'lz4'):
            for kind in ('dev', 'host_hw'):
                def one():
                    st = C.Store(codec, [C.compress_bytes(codec, x) for x in chunks], [len(x) for x in chunks])
                    slot = int((st.raw.max() + 15) // 16 * 16)
                    dst = C.dev_alloc(slot * len(chunks))
                    dst.upload(np.zeros(dst.nbytes, np.uint8))
                    s = torch.cuda.Stream()
                    e = C.NvcompEngine(st, backend, kind, dst, s.cuda_stream)
                    ids = np.arange(len(chunks)); offs = ids * slot
                    e.run(ids, offs, s.cuda_stream)
                    r = verify(st, dst, ids, offs)
                    r['ok'] = r['bad'] == 0
                    st.free(); dst.free()
                    return r
                res.guard(f'nvcomp_{backend}/{codec}/{kind}', one)


def kernel_part(res, fmt, de_kind):
    for name in C.samples():
        def one():
            smp = C.load_sample(name)
            m = smp['meta']; L, H, npg, PAGE = m['L'], m['H'], m['npg'], m['PAGE']
            SLOT = C.slot_bytes(smp)
            lhg = smp['checks']['lhg']
            ch = C.page_chunks(smp)
            ids_all = (lhg[:, 0] * H + lhg[:, 1]) * npg + lhg[:, 2]
            sub = [ch[i] for i in ids_all]
            st = C.Store(fmt, [C.compress_bytes(fmt, x) for x in sub], [len(x) for x in sub])
            dst = C.dev_alloc(SLOT * len(sub)); act = C.dev_alloc(4 * len(sub)); stage = dst.tensor()
            s = torch.cuda.Stream()
            eng = C.DEEngine(st, de_kind, dst, act) if de_kind else C.NvcompEngine(st, 'sm', 'dev', dst, s.cuda_stream)
            tabs = C.Tables(smp['tables'])
            bad, tot = 0, 0
            for l in range(L):
                sel = np.nonzero(lhg[:, 0] == l)[0]
                if sel.size == 0:
                    continue
                eng.run(sel, sel * SLOT, s.cuda_stream, act_slots=sel)
                torch.cuda.synchronize()
                K = torch.from_numpy(np.asarray(smp['kb'][l])).to(C.DEV)[None].clone()
                V = torch.from_numpy(np.asarray(smp['vb'][l])).to(C.DEV)[None].clone()
                meta = torch.from_numpy(np.concatenate([sel, lhg[sel, 1], lhg[sel, 2]]).astype(np.int32)).to(C.DEV)
                C.apply_pages(stage, meta, len(sel), tabs, l, K, V, m['SINK'], m['n'], SLOT, PAGE)
                torch.cuda.synchronize()
                for i in sel:
                    h, g = lhg[i, 1], lhg[i, 2]
                    a, b = m['SINK'] + g * PAGE, m['SINK'] + min(m['n'], (g + 1) * PAGE)
                    tot += 1
                    if not (np.array_equal(K[0, h, a:b].cpu().numpy(), smp['checks']['k'][i][:b - a]) and
                            np.array_equal(V[0, h, a:b].cpu().numpy(), smp['checks']['v'][i][:b - a])):
                        bad += 1
            st.free(); dst.free(); act.free()
            return dict(engine=eng.name, codec=fmt, pages=tot, bad=bad, ok=bad == 0)
        res.guard(f'kernel/{name}', one)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='')
    ap.add_argument('--list', action='store_true')
    a = ap.parse_args()
    if a.list:
        print(' '.join(PARTS)); return
    C.init()
    res = C.Results('preflight')
    p = a.part
    if p == 'info':
        def info():
            d = C.device_info()
            d['de_algos'] = C.de_algos(); d['de_max_len'] = C.de_max_len()
            d['libcuda_has_cuMemBatchDecompressAsync'] = C._de_fn is not None
            d['cc_compiler'] = shutil.which('cc') or shutil.which('gcc')
            t = torch.empty(1 << 20, dtype=torch.uint8, device=C.DEV)
            d['capable_torch_alloc'] = C.hw_capable(t.data_ptr())
            b = C.dev_alloc(1 << 20); d['capable_cuMemAlloc'] = C.hw_capable(b.ptr); b.free()
            for hw in (True, False):
                try:
                    b = C.host_numa_alloc(1 << 20, hw=hw); d[f'capable_host_numa_hw{int(hw)}'] = C.hw_capable(b.ptr); b.free()
                except Exception as e:
                    d[f'capable_host_numa_hw{int(hw)}'] = f'error: {e}'
            d['samples'] = C.samples()
            return d
        res.guard('info', info)
    elif p == 'de_dev':
        de_part(res, 'dev')
    elif p == 'de_host':
        de_part(res, 'host_hw')
    elif p == 'nvcomp':
        nvcomp_part(res)
    elif p == 'kernel':
        pj = res.d
        fmt = C.de_format(pj)
        kind = 'host_hw' if fmt and C.pf_ok(pj, f'host_hw/{fmt}') else ('dev' if fmt else None)
        kernel_part(res, fmt or 'deflate_raw', kind)
    elif p == 'decide':
        pj = res.d
        fmt = C.de_format(pj)
        kern = all(C.pf_ok(pj, f'kernel/{n}') for n in C.samples())
        res.put('de_deflate_format', fmt)
        res.put('de_host_ok', bool(fmt) and C.pf_ok(pj, f'host_hw/{fmt}'))
        res.put('de_dev_ok', bool(fmt) and C.pf_ok(pj, f'dev/{fmt}'))
        res.put('kernel_ok', kern)
        res.put('de_ok', bool(fmt) and kern)
    else:
        raise SystemExit(f'unknown part {p}')


if __name__ == '__main__':
    main()
