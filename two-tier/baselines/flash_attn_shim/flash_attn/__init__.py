"""A stand-in for `flash_attn` for the official KIVI code, which calls it only for the exact attention of the prefill
(`LlamaFlashAttention_KIVI._flash_attention_forward`); the quantization and the decode are KIVI's own kernels.
The flash-attn package has no wheel for the torch of this environment, so the same attention is computed with
`torch.nn.functional.scaled_dot_product_attention`. Layout as in flash-attn: [batch, seq, heads, head_dim]."""
import torch
import torch.nn.functional as F

__version__ = '2.5.8+sdpa'


def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, **kw):
    assert dropout_p == 0.0
    assert q.shape[1] == k.shape[1] or not causal, 'causal attention with a different key length is not used by KIVI'
    o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=causal,
                                       scale=softmax_scale, enable_gqa=q.shape[2] != k.shape[2])
    return o.transpose(1, 2)


def flash_attn_varlen_func(*a, **kw):
    raise NotImplementedError('padded batches are not used: the runner sends one request at a time')
