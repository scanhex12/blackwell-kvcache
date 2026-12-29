"""vLLM 0.5.3's `rotary_embedding` and `silu_and_mul` (csrc/pos_encoding_kernels.cu, csrc/activation_kernels.cu) in
torch, with the same rounding: the CUDA kernels compute in the dtype of the tensors (c10::BFloat16 arithmetic rounds
after every operation), as torch's elementwise ops on bf16 tensors do."""
import torch
import torch.nn.functional as F


def rotary_embedding(positions, query, key, head_size, cos_sin_cache, is_neox):
    """In place on query [..., heads * head_size] and key [..., kv_heads * head_size] (views of the fused QKV
    projection are fine); positions [...] index the rows of cos_sin_cache [max_pos, rot_dim] = [cos | sin]. Only the
    NeoX layout (rotate halves) with rot_dim == head_size, which ShadowKV's Llama uses."""
    assert is_neox, 'only the NeoX layout is used by ShadowKV Llama'
    rot = cos_sin_cache.shape[-1]
    assert rot == head_size, 'partial rotary is not used by ShadowKV Llama'
    half = rot // 2
    cs = cos_sin_cache[positions.long()].to(query.dtype).unsqueeze(-2)   # [..., 1, rot]
    cos, sin = cs[..., :half], cs[..., half:]
    for t in (query, key):
        x = t.view(*t.shape[:-1], -1, head_size)
        x1, x2 = x[..., :half], x[..., half:rot]
        o1 = x1 * cos - x2 * sin
        o2 = x2 * cos + x1 * sin
        x1.copy_(o1)
        x2.copy_(o2)


def silu_and_mul(out, x):
    """out = silu(x[..., :d]) * x[..., d:], d = x.shape[-1] // 2."""
    d = x.shape[-1] // 2
    assert out.shape == x.shape[:-1] + (d,)
    out.copy_(F.silu(x[..., :d]) * x[..., d:])
