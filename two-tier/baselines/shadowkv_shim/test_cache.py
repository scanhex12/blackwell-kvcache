"""A check of ShadowKV's CUDA kernels as built here (sm_86, CUDA 13, torch 2.11) on small tensors (< 0.5 GB of GPU
memory, no model): ShadowKVCache_CPU, which runs the kernels (batch_gemm_softmax, reorder_keys_and_compute_offsets,
gather_copy_with_offsets from pinned host memory, gather_copy_d2d_with_offsets, batch_gather_gemm + RoPE), against
ShadowKVCache, the authors' torch implementation of the same method, through the call sequence of
models/base.py `layer_compute` (prefill, then decode steps), with random rank-100 pre-RoPE keys (so that the rank-160
reconstruction is exact up to bf16) and the same prompt split in both classes (n = 5024: 624 context chunks, already
a multiple of 8). Checked per decode step and layer, for both classes (CPU/GPU in the output): the selected chunks
against fp32 landmark scores (the scores are bf16 in both, so chunks at the boundary differ between the two), the
values and keys in the buffer against the exact values and RoPE'd keys of those chunks, and the attention output
against fp32 attention over the same keys with the exact K and V. With
max_length > n, as in shadowkv_run.py, ShadowKVCache_CPU needs fit_host_values (see there); the check also shows the
wrong values without it.
    baselines/venv-shadowkv/bin/python baselines/shadowkv_shim/test_cache.py"""
import os
import sys
from types import SimpleNamespace

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get('SHADOWKV_DIR', os.path.join(HERE, '..', 'ShadowKV')))
sys.path.append(HERE)

from flash_attn import flash_attn_with_kvcache   # noqa: E402
from models.kv_cache import ShadowKVCache, ShadowKVCache_CPU   # noqa: E402
from models.tensor_op import apply_rotary_pos_emb_cuda   # noqa: E402
sys.path.insert(0, os.path.join(HERE, '..'))
from shadowkv_run import fit_host_values   # noqa: E402

torch.manual_seed(0)
dev, bf = 'cuda:0', torch.bfloat16
L, Hq, H, D, n, steps = 2, 32, 8, 128, 5024, 4
cfg = SimpleNamespace(num_hidden_layers=L, num_attention_heads=Hq, num_key_value_heads=H, hidden_size=Hq * D)

inv = 1.0 / (500000 ** (torch.arange(0, D, 2, device=dev).float() / D))
fr = torch.outer(torch.arange(n + 1024, device=dev).float(), inv)
cos_sin = torch.cat((fr.cos(), fr.sin()), -1).to(bf)        # [cos | sin] of the first half, as models/llama.py


def rope(x, pos):
    """NeoX RoPE of x [b, h, s, D] at token positions pos [s] or [b, h, s], in fp32."""
    c, s = cos_sin[pos, :D // 2].float(), cos_sin[pos, D // 2:].float()
    if pos.dim() == 1:
        c, s = c[None, None], s[None, None]
    c, s = torch.cat((c, c), -1), torch.cat((s, s), -1)
    xf = x.float()
    rh = torch.cat((-xf[..., D // 2:], xf[..., :D // 2]), -1)
    return (xf * c + rh * s).to(bf)


kpre = [((torch.randn(n, 100, device=dev) @ torch.randn(100, H * D, device=dev)) / 10).to(bf)
        .view(1, n, H, D).transpose(1, 2).contiguous() for _ in range(L)]
v = [torch.randn(1, H, n, D, device=dev, dtype=bf) for _ in range(L)]
q_last = [rope(torch.randn(1, Hq, 1, D, device=dev, dtype=bf), torch.tensor([n - 1], device=dev)) for _ in range(L)]
dec = [[(torch.randn(1, Hq, 1, D, device=dev, dtype=bf), torch.randn(1, H, 1, D, device=dev, dtype=bf),
         torch.randn(1, H, 1, D, device=dev, dtype=bf)) for _ in range(L)] for _ in range(steps)]


def run(cls, fit=True, grow=0):
    kv = cls(cfg, batch_size=1, max_length=n + 64, device=dev, dtype=bf, sparse_budget=2048, chunk_size=8, rank=160)
    if cls is ShadowKVCache_CPU and fit:
        fit_host_values(kv, n, kv.v_cache_cpu.view(-1))
    if grow:    # larger GPU buffers, as shadowkv_run.py allocates for longer generations
        shape = kv.k_cache_buffer.shape[:-2] + (kv.k_cache_buffer.shape[-2] + grow, D)
        kv.k_cache_buffer, kv.v_cache_buffer = torch.zeros(shape, device=dev, dtype=bf), torch.zeros(shape, device=dev, dtype=bf)
    for l in range(L):
        kv.get_svd(kpre[l], layer_idx=l)
        kv.prefill_kv_cache(v[l], l, rope(kpre[l], torch.arange(n, device=dev)), q_last[l])
    kv.H2D()
    out = []
    for t in range(steps):
        p = torch.tensor([n + t], device=dev)
        for l in range(L):
            q, k, vv = dec[t][l]
            q, k = rope(q, p), rope(k, p)
            kv.update_kv_cache(k, vv, l)
            pos = kv.get_retrieval_position_ids(layer_idx=l, query_states=q)
            vc = kv.get_value_cache(l, pos)
            kc = kv.get_key_cache(layer_idx=l, position_ids=pos,
                                  rope_func=lambda x, pi: apply_rotary_pos_emb_cuda(x, cos_sin, pi), cos_sin_cache=cos_sin)
            torch.cuda.synchronize()
            # the selected chunks of the buffer: CPU class, chunk ids [1, H, 256]; GPU class, token ids [1, H, 2048]
            chunks = pos if pos.shape[-1] == 256 else pos[..., ::8] // 8
            tokens = (chunks[..., None] * 8 + torch.arange(8, device=dev)).flatten(-2)
            idx = tokens[..., None].expand(-1, -1, -1, D)
            sl = slice(kv.sparse_start, kv.sparse_end)
            dv = (vc[:, :, sl].float() - v[l].gather(2, idx).float()).abs().max().item()
            kref = rope(kpre[l], torch.arange(n, device=dev)).gather(2, idx)
            dk = (kc[:, :, sl].float() - kref.float()).abs().max().item() / kref.float().abs().max().item()
            o = flash_attn_with_kvcache(q=q.transpose(1, 2), k_cache=kc.transpose(1, 2), v_cache=vc.transpose(1, 2),
                                        causal=True)
            # the attention over the same keys with the exact K and V of the selected chunks, in fp32
            kx = torch.cat((kc[:, :, :sl.start], kref, kc[:, :, sl.stop:]), 2).float().repeat_interleave(Hq // H, 1)
            vx = torch.cat((vc[:, :, :sl.start], v[l].gather(2, idx), vc[:, :, sl.stop:]), 2).float().repeat_interleave(Hq // H, 1)
            ref = ((q.float() @ kx.transpose(-1, -2)) / D ** 0.5).softmax(-1) @ vx
            do = (o.transpose(1, 2).float() - ref).abs().max().item() / ref.abs().max().item()
            # the selection against fp32 landmark scores (max over the query heads of a kv head of the softmax over
            # landmarks): every selected chunk scores at least the 256th score, up to the bf16 rounding of the scores
            lm, lid = kv.k_landmark[l].to(dev).float(), kv.k_landmark_idx[l].to(dev)
            sc = ((q.float().view(1, H, Hq // H, D) @ lm.transpose(-1, -2)) / D ** 0.5).softmax(-1).amax(2)
            full = torch.full((1, H, int(lid.max()) + 1), -1.0, device=dev).scatter(2, lid, sc)
            kth = sc.topk(256, -1).values[..., -1:]
            valid = bool((full.gather(2, chunks) >= kth * (1 - 2 ** -6)).all())
            hit = int(kv.cnts.sum()) if hasattr(kv, 'cnts') else -1
            out.append((t, l, chunks[0].sort(-1).values, dv, dk, do, valid, hit, kc.shape[2]))
    return out


b = run(ShadowKVCache)
ok = True
for a in (run(ShadowKVCache_CPU), run(ShadowKVCache_CPU, grow=200)):
    for (t, l, sa, dva, dka, doa, va, hit, na), (_, _, sb, dvb, dkb, dob, vb, _, nb) in zip(a, b):
        common = sum(len(set(x.tolist()) & set(y.tolist())) for x, y in zip(sa, sb)) / sa.numel()
        good = (va and vb and common > 0.9 and dva == 0 and dvb == 0 and dka < 2e-2 and dkb < 2e-2 and doa < 2e-2
                and dob < 2e-2 and na == nb)
        ok &= good
        print(f'{"ok  " if good else "FAIL"} step {t} layer {l}: selection valid {va}/{vb}, common chunks {common:.1%}, '
              f'hits {hit}/2048, V err {dva:.2g}/{dvb:.2g}, K rel err {dka:.2g}/{dkb:.2g}, '
              f'attention rel err {doa:.2g}/{dob:.2g}, keys {na}/{nb}')
print('ShadowKVCache_CPU kernels agree with ShadowKVCache' if ok else 'MISMATCH')
# without fit_host_values (max_length > prompt length), the values of kv heads > 0 are wrong
bad = run(ShadowKVCache_CPU, fit=False)
print('without fit_host_values: V err', max(x[3] for x in bad), '(expected > 0: the stride bug)')
ok &= max(x[3] for x in bad) > 0
sys.exit(0 if ok else 1)
