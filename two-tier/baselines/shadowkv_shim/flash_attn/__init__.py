"""A stand-in for `flash_attn` for the official ShadowKV code (models/base.py, `LLM.layer_compute`), which calls only
`flash_attn_with_kvcache(q=..., k_cache=..., v_cache=..., causal=True)`: no new keys or values (so no in-place update
of the cache), no `cache_seqlens`, no rotary, no paging, no window. The caches are already the whole keys and values
the query attends to: the prompt at prefill (q_len == k_len) and, at decode, the gathered sparse budget, the outlier
and local chunks and the generated tokens (q_len == 1). The flash-attn package has no wheel for the torch of this
environment, so the same attention is computed with `torch.nn.functional.scaled_dot_product_attention`.

Layout as in flash-attn: [batch, seq, heads, head_dim], GQA when k has fewer heads. `causal` is flash-attn's: aligned
to the bottom right corner of the attention matrix (query i attends to keys j <= i + k_len - q_len), which for
q_len == k_len is the usual causal mask and for q_len == 1 no mask."""
import torch
import torch.nn.functional as F

__version__ = '2.6.3+sdpa'


def flash_attn_with_kvcache(q, k_cache, v_cache, k=None, v=None, rotary_cos=None, rotary_sin=None,
                            cache_seqlens=None, cache_batch_idx=None, cache_leftpad=None, block_table=None,
                            softmax_scale=None, causal=False, window_size=(-1, -1), softcap=0.0,
                            rotary_interleaved=True, alibi_slopes=None, num_splits=0, return_softmax_lse=False):
    unused = dict(k=k, v=v, rotary_cos=rotary_cos, rotary_sin=rotary_sin, cache_seqlens=cache_seqlens,
                  cache_batch_idx=cache_batch_idx, cache_leftpad=cache_leftpad, block_table=block_table,
                  alibi_slopes=alibi_slopes)
    assert all(x is None for x in unused.values()), f'not used by ShadowKV: {[n for n, x in unused.items() if x is not None]}'
    assert tuple(window_size) == (-1, -1) and softcap == 0.0 and not return_softmax_lse
    b, sq, hq, d = q.shape
    sk, hk = k_cache.shape[1], k_cache.shape[2]
    assert k_cache.shape == v_cache.shape and k_cache.shape[0] == b and k_cache.shape[3] == d and hq % hk == 0
    qt, kt, vt = q.transpose(1, 2), k_cache.transpose(1, 2), v_cache.transpose(1, 2)
    gqa = hq != hk
    if not causal or sq == 1:
        o = F.scaled_dot_product_attention(qt, kt, vt, scale=softmax_scale, enable_gqa=gqa)
    elif sq == sk:
        o = F.scaled_dot_product_attention(qt, kt, vt, is_causal=True, scale=softmax_scale, enable_gqa=gqa)
    else:
        assert sq < sk, 'flash-attn with q_len > k_len masks whole rows; not used by ShadowKV'
        i = torch.arange(sq, device=q.device)[:, None]
        j = torch.arange(sk, device=q.device)[None, :]
        o = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=j <= i + (sk - sq), scale=softmax_scale,
                                           enable_gqa=gqa)
    return o.transpose(1, 2)
