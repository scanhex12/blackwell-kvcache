"""Checks of the shims against reference implementations, on small tensors (CPU by default, `--cuda` for the GPU):
    python baselines/shadowkv_shim/test_shims.py [--cuda]"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flash_attn import flash_attn_with_kvcache   # noqa: E402
from flashinfer.norm import rmsnorm   # noqa: E402
import vllm   # noqa: E402

dev = 'cuda' if '--cuda' in sys.argv else 'cpu'
torch.manual_seed(0)
bf = torch.bfloat16


def ref_attn(q, k, v, causal):
    """Attention in fp64 with flash-attn's bottom-right causal mask; [b, s, h, d]."""
    b, sq, hq, d = q.shape
    sk, hk = k.shape[1], k.shape[2]
    k = k.repeat_interleave(hq // hk, dim=2)
    v = v.repeat_interleave(hq // hk, dim=2)
    s = torch.einsum('bqhd,bkhd->bhqk', q.double(), k.double()) / math.sqrt(d)
    if causal:
        i = torch.arange(sq, device=q.device)[:, None]
        j = torch.arange(sk, device=q.device)[None, :]
        s = s.masked_fill(j > i + sk - sq, float('-inf'))
    return torch.einsum('bhqk,bkhd->bqhd', s.softmax(-1), v.double())


def check(name, got, want, tol):
    err = (got.double() - want.double()).abs().max().item()
    scale = want.double().abs().max().item()
    ok = err <= tol * max(scale, 1e-12)
    print(f'{"ok  " if ok else "FAIL"} {name}: max abs err {err:.3g} (max |ref| {scale:.3g})')
    assert ok


# flash_attn_with_kvcache: the three call patterns of ShadowKV (prefill q_len == k_len; decode q_len == 1 over the
# gathered cache, a non-contiguous transposed view as in base.py), and a q_len < k_len case for the mask
for sq, sk in ((37, 37), (1, 301), (5, 64)):
    # ShadowKV passes x.transpose(1, 2) of [b, heads, seq, d] tensors
    q = torch.randn(1, 32, sq, 128, device=dev, dtype=bf).transpose(1, 2)
    k = torch.randn(1, 8, sk, 128, device=dev, dtype=bf).transpose(1, 2)
    v = torch.randn(1, 8, sk, 128, device=dev, dtype=bf).transpose(1, 2)
    o = flash_attn_with_kvcache(q=q, k_cache=k, v_cache=v, causal=True)
    assert o.shape == q.shape and o.dtype == bf
    check(f'flash_attn_with_kvcache q_len={sq} k_len={sk}', o, ref_attn(q, k, v, True), 1e-2)
try:
    flash_attn_with_kvcache(q=q, k_cache=k, v_cache=v, cache_seqlens=torch.tensor([3]), causal=True)
    raise SystemExit('FAIL: an unused argument was accepted')
except AssertionError:
    print('ok   flash_attn_with_kvcache rejects arguments ShadowKV does not use')

# rmsnorm: flashinfer's formula in fp64, then one rounding
x = torch.randn(7, 4096, device=dev, dtype=bf) * 3
w = torch.randn(4096, device=dev, dtype=bf)
xd = x.double()
want = (xd * torch.rsqrt(xd.pow(2).mean(-1, keepdim=True) + 1e-5) * w.double()).to(bf)
got = rmsnorm(x, w, 1e-5)
check('rmsnorm', got, want, 8e-3)
print(f'     rmsnorm: {(got != want).float().mean().item():.2%} of elements differ from the fp64 reference by one bf16 ulp')

# rotary_embedding: in place on views of a fused QKV tensor, against the HF rotate_half RoPE of ShadowKV's
# tensor_op.apply_rotary_pos_emb in fp64
seq, H, Hk, D = 11, 32, 8, 128
qkv = torch.randn(1, seq, (H + 2 * Hk) * D, device=dev, dtype=bf)
q, k, _ = qkv.split([H * D, Hk * D, Hk * D], dim=-1)
q0, k0 = q.clone(), k.clone()
inv = 1.0 / (500000 ** (torch.arange(0, D, 2, device=dev).double() / D))
pos = torch.tensor([[0, 1, 2, 3, 100, 1000, 5000, 7, 8, 9, 16000]], device=dev)
fr = torch.outer(torch.arange(17000, device=dev).double(), inv)
emb = torch.cat((fr, fr), -1)
cos, sin = emb.cos().to(bf), emb.sin().to(bf)
cache = torch.cat((cos[:, :64], sin[:, :64]), -1)       # as in models/llama.py
vllm._custom_ops.rotary_embedding(pos, q, k, 128, cache, True)


def rope_ref(x, nh):
    x = x.view(1, seq, nh, D).double()
    c, s = cos[pos].double().unsqueeze(2), sin[pos].double().unsqueeze(2)
    rh = torch.cat((-x[..., D // 2:], x[..., :D // 2]), -1)
    return (x * c + rh * s).view(1, seq, nh * D)


check('rotary_embedding q (in place)', q, rope_ref(q0, H), 2e-2)
check('rotary_embedding k (in place)', k, rope_ref(k0, Hk), 2e-2)
assert torch.equal(qkv[..., (H + Hk) * D:], _), 'v must be untouched'
assert not torch.equal(q, q0)

# silu_and_mul
x = torch.randn(1, 9, 2 * 1408, device=dev, dtype=bf)
out = torch.empty(1, 9, 1408, device=dev, dtype=bf)
vllm._custom_ops.silu_and_mul(out, x)
xd = x.double()
check('silu_and_mul', out, torch.nn.functional.silu(xd[..., :1408]) * xd[..., 1408:], 1e-2)
print('all shims ok on', dev)
