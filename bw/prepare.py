# Prepares the data of the Blackwell run on the current GPU (not shipped to the Blackwell machine as code: it needs
# the experiment modules of tmp/kvde, the generic bases and the local text sources).
#   For each sample: token ids (8192 prefix + 512 continuation), the base cache (A64 at budget 0.25 on 2048 generic +
#   64 sequence components, sinks and window exact, fp16), the step 2*eps*sigma of the refinement (eps 1.0), raw bytes
#   of the refinement of every page (layer, kv head, 16 tokens; K then V, packed as in exp34.page_bytes), the tables
#   that say where every channel lives inside a page (for the GPU unpack kernel), the page ranks (attention mass of
#   the last 128 prefill queries on the base keys), the packed base codes (for the resume benchmark), and refined
#   values of a few random pages (to check DE + unpack on the Blackwell machine).
#   Texts and bases come from public sources only: wiki0 = WikiText-103 validation (base on the generic C++ basis,
#   kvtc_basis_cxx.pt from the PyTorch headers, cxx_calib.py), code0 = the libstdc++ headers bits/*.h (base on the
#   generic wiki basis from WikiText-103 train).
#   cd tmp/kvde; HF_HOME=$PWD/hf HF_HUB_OFFLINE=1 venv/bin/python bw/prepare.py
import os, sys, json, math
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import exp
import exp28
from exp17 import Basis, flat, unflat, SINK, WIN
from exp16 import cos_sin, unrope, rope
from exp28 import residual_svd
from exp30 import adapted
from exp33 import per_byte
from exp34 import page_bytes
import transformers.models.qwen2.modeling_qwen2 as mq
from concurrent.futures import ProcessPoolExecutor

DEV = 'cuda'
T, C, PAGE, EPS, BUD = 8192, 512, 16, 1.0, 0.25
SAMPLES = [('wiki', 0), ('code', 0)]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')


def packed_codes(streams):
    """The byte layout of exp28.de_packed (codes of one coordinate, k per byte), before Deflate."""
    parts = []
    for q, b in streams:
        z = q.long().T.contiguous()
        k = max(1, 8 // b)
        z = torch.nn.functional.pad(z, (0, (-z.shape[1]) % k)).view(z.shape[0], -1, k)
        parts.append(sum(z[:, :, i] << (b * i) for i in range(k)).to(torch.uint8).cpu().numpy().reshape(-1))
    return np.concatenate(parts)


def channel_tables(q, page):
    """q [H, n, D] codes of one layer (K or V). Returns per head and channel: codes per byte k, byte offset of the
    channel inside the page part, radix B, shift m; and the bytes per page. Mirrors exp34.page_bytes."""
    H, n, D = q.shape
    kc = np.zeros((H, D), np.int32); bo = np.zeros((H, D), np.int32); Bt = np.ones((H, D), np.int32); mt = np.zeros((H, D), np.int32)
    lens = []
    for h in range(H):
        m = q[h].abs().amax(0).long()
        B = 2 * m + 1; ks = per_byte(B)
        off = 0
        for k in (5, 3, 2, 1, 0):
            cols = (ks == k).nonzero()[:, 0].cpu().numpy()
            if cols.size == 0:
                continue
            row = (page + k - 1) // k if k >= 2 else (page if k == 1 else 2 * page)
            for j, c in enumerate(cols):
                kc[h, c] = k; bo[h, c] = off + j * row; Bt[h, c] = int(B[c]); mt[h, c] = int(m[c])
            off += cols.size * row
        lens.append(off)
    return kc, bo, Bt, mt, np.array(lens, np.int64)


def ref_unpack(raw, kc, bo, Bt, mt, page, D):
    """Python reference of the GPU kernel: raw bytes of one page part -> codes [page, D]."""
    out = np.zeros((page, D), np.int64)
    for c in range(D):
        k = kc[c]
        for t in range(page):
            if k >= 2:
                b = int(raw[bo[c] + t // k]); out[t, c] = (b // Bt[c] ** (t % k)) % Bt[c] - mt[c]
            elif k == 1:
                b = int(raw[bo[c] + t]); out[t, c] = b - 256 if b >= 128 else b
            else:
                v = int(raw[bo[c] + 2 * t]) + 256 * int(raw[bo[c] + 2 * t + 1]); out[t, c] = v - 65536 if v >= 32768 else v
    return out


def texts(tok):
    import glob, pyarrow.parquet as pq
    f = glob.glob('hf/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/validation-00000-of-00001.parquet')[0]
    ids = tok(''.join(pq.read_table(f).column('text').to_pylist()), return_tensors='pt').input_ids[0]
    out = [('wiki', 0, ids[:T + C])]
    files = sorted(glob.glob('/usr/include/c++/*/bits/*.h'))
    ids = tok(''.join(open(x, errors='replace').read() for x in files), return_tensors='pt').input_ids[0]
    s0 = 20000                                                           # past the first license headers
    assert ids.numel() >= s0 + T + C, ids.numel()
    out.append(('code', 0, ids[s0:s0 + T + C]))
    return out


def main():
    exp.POOL = ProcessPoolExecutor(30)
    exp28.T, exp28.C = T, C
    from transformers import AutoModelForCausalLM, AutoTokenizer
    name = 'Qwen/Qwen2.5-7B-Instruct'
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16, device_map='cuda', attn_implementation='sdpa').eval()
    c, s = cos_sin(T)
    mid = slice(SINK, T - WIN)
    n = T - SINK - WIN; npg = (n + PAGE - 1) // PAGE
    orig = mq.apply_rotary_pos_emb
    cap = {}

    def patched(q, k, cos, sin, *a, **kw):
        qo, ko = orig(q, k, cos, sin, *a, **kw)
        if cap.get('on'):
            cap['q'].append(qo[0, :, -128:].half())
        return qo, ko
    mq.apply_rotary_pos_emb = patched
    rng = np.random.default_rng(0)
    for dom, si, ids in texts(tok):
        if (dom, si) not in SAMPLES:
            continue
        d = os.path.join(OUT, f'{dom}{si}')
        os.makedirs(d, exist_ok=True)
        cal = 'cxx' if dom == 'wiki' else 'wiki'
        bz = torch.load(f'kvtc_basis_{cal}.pt')
        G = {}
        for nm in ('k', 'v'):
            bz[nm]['Vt'] = bz[nm]['Vt'][:4096]; G[nm] = Basis.saved(bz[nm])
        del bz
        cap.update(on=True, q=[])
        with torch.no_grad():
            o = model.model(input_ids=ids[:T][None].to(DEV), use_cache=True)
        cap['on'] = False
        Q = torch.stack(cap['q']); cap['q'] = []                         # [L, Hq, 128, D]
        cache = o.cache; del o
        K = torch.stack([cache.layers[i].keys[0] for i in range(len(cache.layers))])
        V = torch.stack([cache.layers[i].values[0] for i in range(len(cache.layers))])
        del cache; torch.cuda.empty_cache()
        L, H, _, D = K.shape; p = L * H * D; rep = Q.shape[1] // H
        kb, vb = K.clone(), V.clone(); bits_b = 0; packed = {}
        for nm, E, full in (('k', K, kb), ('v', V, vb)):
            Xf = torch.empty(L, H, n, D, device=DEV)
            for l in range(L):
                Xf[l] = unrope(E[l].float(), c, s)[:, mid] if nm == 'k' else E[l, :, mid].float()
            Xn = flat(Xf); del Xf
            A, bb = adapted(G[nm], Xn, 64, residual_svd(G[nm], Xn, 64), 2048)
            groups, _ = A.allocate(BUD * p / 16)
            Xh, streams, side = A.encode(Xn, groups)
            del Xn, A; torch.cuda.empty_cache()
            packed[nm] = packed_codes(streams)
            bits_b += (exp28.de_packed(streams) + side) * 8 + bb
            R = unflat(Xh, (L, H, n, D))
            for l in range(L):
                full[l, :, mid] = (rope(R[l], c[mid], s[mid]) if nm == 'k' else R[l]).half()
            del Xh, R, streams; torch.cuda.empty_cache()
        del G
        sig = {}
        for nm, E, Bs in (('k', K, kb), ('v', V, vb)):
            sig[nm] = torch.stack([(E[l, :, mid].float() - Bs[l, :, mid].float()).std(1, keepdim=True) for l in range(L)]).clamp_min(1e-6).half().float()
        step = np.stack([(2 * EPS * sig[nm][:, :, 0]).cpu().numpy() for nm in ('k', 'v')]).astype(np.float32)   # [2, L, H, D]
        # page ranks: last 128 prefill queries on the base keys (exp34 'last128')
        am = torch.arange(T, device=DEV)[None, :] <= torch.arange(T - 128, T, device=DEV)[:, None]
        rank = np.zeros((L, H, npg), np.float32)
        for l in range(L):
            sc_ = (Q[l].float() @ kb[l].float().repeat_interleave(rep, 0).transpose(-1, -2)) / math.sqrt(D)
            pr = torch.softmax(sc_.masked_fill(~am, float('-inf')), -1).sum(1).view(H, rep, T).sum(1)[:, mid]
            rank[l] = torch.nn.functional.pad(pr, (0, npg * PAGE - n)).view(H, npg, PAGE).sum(-1).cpu().numpy()
        del Q
        # refinement codes, page bytes and channel tables
        kc = np.zeros((2, L, H, D), np.int32); bo = np.zeros_like(kc); Bt = np.ones_like(kc); mt = np.zeros_like(kc)
        LK = np.zeros((L, H), np.int64); LP = np.zeros((L, H), np.int64); blk_off = np.zeros((L, H), np.int64)
        blocks = []; off = 0
        checks = []                                                      # (l, h, g, refined K [PAGE, D], refined V)
        pick = set(map(tuple, np.stack([rng.integers(0, L, 48), rng.integers(0, H, 48), rng.integers(0, npg, 48)], 1).tolist()))
        pick.add((0, 0, npg - 1)); pick.add((L - 1, H - 1, npg - 1))     # the last, partial page
        for l in range(L):
            qs, tabs = {}, {}
            for i, (nm, E, Bs) in enumerate((('k', K, kb), ('v', V, vb))):
                q_ = torch.round((E[l, :, mid].float() - Bs[l, :, mid].float()) / (2 * EPS * sig[nm][l])).clamp(-32767, 32767)
                qs[nm] = (q_, page_bytes(q_, npg, PAGE))
                tabs[nm] = channel_tables(q_, PAGE)
                kc[i, l], bo[i, l], Bt[i, l], mt[i, l] = tabs[nm][:4]
            lk, lv = tabs['k'][4], tabs['v'][4]
            bo[1, l] += lk[:, None].astype(np.int32)
            for h in range(H):
                assert all(x.size == lk[h] for x in qs['k'][1][h]) and all(x.size == lv[h] for x in qs['v'][1][h])
                blk = np.concatenate([np.stack(qs['k'][1][h]), np.stack(qs['v'][1][h])], 1)   # [npg, LP]
                LK[l, h] = lk[h]; LP[l, h] = blk.shape[1]; blk_off[l, h] = off
                blocks.append(blk.reshape(-1)); off += blk.size
                for g in range(npg):
                    if (l, h, g) in pick:
                        rows = slice(g * PAGE, min(n, (g + 1) * PAGE))
                        rk = (kb[l, h, mid][rows].float() + qs['k'][0][h, rows] * 2 * EPS * sig['k'][l, h]).half().cpu().numpy()
                        rv = (vb[l, h, mid][rows].float() + qs['v'][0][h, rows] * 2 * EPS * sig['v'][l, h]).half().cpu().numpy()
                        checks.append((l, h, g, rk, rv))
                        # the reference unpacker must give back the codes
                        for i, nm in enumerate(('k', 'v')):
                            got = ref_unpack(blk[g], kc[i, l, h], bo[i, l, h], Bt[i, l, h], mt[i, l, h], PAGE, D)
                            want = qs[nm][0][h, rows].long().cpu().numpy()
                            assert (got[:want.shape[0]] == want).all(), (dom, si, l, h, g, nm)
            del qs
        pages = np.concatenate(blocks); del blocks
        np.save(os.path.join(d, 'ids.npy'), ids.numpy().astype(np.int32))
        np.save(os.path.join(d, 'kb.npy'), kb.cpu().numpy()); np.save(os.path.join(d, 'vb.npy'), vb.cpu().numpy())
        np.save(os.path.join(d, 'pages.npy'), pages)
        np.save(os.path.join(d, 'base_codes_k.npy'), packed['k']); np.save(os.path.join(d, 'base_codes_v.npy'), packed['v'])
        np.savez(os.path.join(d, 'tables.npz'), kc=kc, bo=bo, B=Bt, m=mt, step=step, LK=LK, LP=LP, blk_off=blk_off, rank=rank)
        np.savez(os.path.join(d, 'checks.npz'), lhg=np.array([x[:3] for x in checks], np.int64),
                 k=np.stack([np.pad(x[3], ((0, PAGE - x[3].shape[0]), (0, 0))) for x in checks]),
                 v=np.stack([np.pad(x[4], ((0, PAGE - x[4].shape[0]), (0, 0))) for x in checks]))
        meta = dict(domain=dom, sample=si, T=T, C=C, SINK=SINK, WIN=WIN, PAGE=PAGE, eps=EPS, budget=BUD, L=L, H=H, D=D,
                    Hq=rep * H, n=n, npg=npg, base_bpe=bits_b / (2 * n * p), pages_raw_mb=pages.size / 1e6,
                    base_codes_raw_mb=(packed['k'].size + packed['v'].size) / 1e6)
        json.dump(meta, open(os.path.join(d, 'meta.json'), 'w'), indent=1)
        print(meta, flush=True)
        del K, V, kb, vb, pages; torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
