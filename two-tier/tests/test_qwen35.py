"""CPU tests of the Qwen3.5 port on a tiny random model (8 layers, 3 linear : 1 full, head_dim 256, partial RoPE 0.25,
interleaved mrope): loading, the hybrid cache, the query hook, RoPE removal, chunked prefill, vanilla vs HF generate.

    python tests/test_qwen35.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

gen, kvc = common.setup()
import torch  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402
from transformers.cache_utils import DynamicLayer, LinearAttentionLayer  # noqa: E402
from transformers.models.qwen3_5 import modeling_qwen3_5 as mq  # noqa: E402

torch.set_num_threads(8)
FAILS = []


def check(name, ok, detail=''):
    print(f'{"PASS" if ok else "FAIL"} {name} {detail}', flush=True)
    if not ok:
        FAILS.append(name)


ORIG_APPLY = mq.apply_rotary_pos_emb


def test_load_text_only():
    """AutoModelForCausalLM on a Qwen3_5ForConditionalGeneration checkpoint (as Qwen/Qwen3.5-9B-Base is): the text
    model only, with the language-model weights."""
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
    tcfg = common.tiny_config('qwen35')
    tcfg.vocab_size = 1024
    cfg = Qwen3_5Config(text_config=tcfg.to_dict(), vision_config=dict(depth=1, hidden_size=32, intermediate_size=64,
                        num_heads=2, out_hidden_size=64, patch_size=16, spatial_merge_size=2, temporal_patch_size=2))
    torch.manual_seed(0)
    full = Qwen3_5ForConditionalGeneration(cfg)
    with tempfile.TemporaryDirectory(dir=common.WORK) as d:
        full.save_pretrained(d)
        m = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32)
    sd = m.state_dict()
    ref = full.state_dict()
    same = all(torch.equal(v, ref['model.language_model.' + k[len('model.'):]] if k.startswith('model.') else ref[k])
               for k, v in sd.items())
    check('load: AutoModelForCausalLM -> text model', type(m).__name__ == 'Qwen3_5ForCausalLM'
          and m.config.model_type == 'qwen3_5_text' and not any('visual' in k for k in sd) and same,
          f'{type(m).__name__}, {m.config.model_type}, {len(sd)} tensors, weights equal: {same}')


def test_cache_and_layers(model):
    li = kvc.kv_layers(model.config)
    c = gen.SelCache(config=model.config)
    types = [type(x).__name__ for x in c.layers]
    ok = li == [3, 7] and all(isinstance(c.layers[i], DynamicLayer) for i in li) and \
        all(isinstance(c.layers[i], LinearAttentionLayer) for i in range(8) if i not in li)
    check('hybrid cache: SelCache(config) layers', ok, f'kv_layers {li}, {types}')
    e = gen.Engine(model, common.RecTok(tok), 'vanilla')
    check('Engine sizes', (e.L, e.H, e.D, e.p) == (2, 4, 256, 2048), f'L={e.L} H={e.H} D={e.D} p={e.p}')


def test_rope(model):
    """unrope(key in the cache) == the key before RoPE that the model computed (k_norm output, captured by a hook);
    rope(unrope(k)) == k; kvc.rope == the model's apply_rotary_pos_emb on the same cos, sin."""
    ids = common.random_ids(tok, 300, 7)
    pre = {}
    hooks = [model.model.layers[i].self_attn.k_norm.register_forward_hook(
        lambda m, a, o, i=i: pre.__setitem__(i, o.transpose(1, 2)[0].detach().clone())) for i in kvc.kv_layers(model.config)]
    K, V = kvc.prefill(model, ids)
    for h in hooks:
        h.remove()
    c, s = kvc.rotary(model, ids.numel())
    check('rotary: partial dims', c.shape == (300, 64), f'cos {tuple(c.shape)} (head_dim 256, factor 0.25)')
    errs, rt, pas = [], [], []
    for l, g in enumerate(kvc.kv_layers(model.config)):
        u = kvc.unrope(K[l].float(), c, s)
        errs.append(float((u - pre[g]).abs().max() / pre[g].abs().max()))
        r = kvc.rope(u, c, s)
        rt.append(float((r - K[l]).abs().max() / K[l].abs().max()))
        pas.append(torch.equal(u[..., 64:], K[l][..., 64:].float()))
    check('unrope == pre-RoPE key (fp32)', max(errs) < 1e-5, f'max rel err {max(errs):.2e}')
    check('rope(unrope(k)) == k (fp32)', max(rt) < 1e-6 and all(pas), f'max rel err {max(rt):.2e}, '
          f'non-rotated dims bitwise equal: {all(pas)}')
    x = torch.randn(1, 4, 300, 256)
    cm, sm = model.model.rotary_emb(x, torch.arange(300)[None])
    _, km = ORIG_APPLY(x, x, cm, sm)
    check('kvc.rope == model apply_rotary_pos_emb', torch.equal(kvc.rope(x, cm[0], sm[0]), km),
          f'max diff {float((kvc.rope(x, cm[0], sm[0]) - km).abs().max()):.1e}')


def test_query_hook(model):
    """STATE['capture'] during a prefill: one entry per full-attention layer, the post-RoPE queries [Hq, 128, D] of
    that layer (computed again from the layer input: q_proj, gate split off, q_norm, RoPE)."""
    gen.install_query_hook(model)
    ids = common.random_ids(tok, 300, 8)
    inp = {}
    li = kvc.kv_layers(model.config)
    hooks = [model.model.layers[i].self_attn.register_forward_pre_hook(
        lambda m, a, kw, i=i: inp.__setitem__(i, kw['hidden_states'].detach().clone()), with_kwargs=True) for i in li]
    gen.STATE['capture'] = []
    with torch.no_grad():
        model.model(input_ids=ids[None], use_cache=True)
    cap = gen.STATE['capture']
    gen.STATE['capture'] = None
    for h in hooks:
        h.remove()
    errs = []
    cm, sm = model.model.rotary_emb(inp[li[0]], torch.arange(300)[None])
    for l, g in enumerate(li):
        at = model.model.layers[g].self_attn
        hs = inp[g]
        q, _ = torch.chunk(at.q_proj(hs).view(1, 300, -1, 512), 2, dim=-1)
        q = at.q_norm(q).transpose(1, 2)
        q, _ = ORIG_APPLY(q, q, cm, sm)
        errs.append(float((q[0, :, -128:] - cap[l]).abs().max()))
    check('query hook', len(cap) == 2 and tuple(cap[0].shape) == (8, 128, 256) and max(errs) < 1e-5,
          f'{len(cap)} entries of {tuple(cap[0].shape)}, max diff {max(errs):.1e}; STATE q {tuple(gen.STATE["q"].shape)}')


def test_chunked_prefill(model):
    """The cache with the linear-attention states carried over chunks: chunked == one-shot."""
    ids = common.random_ids(tok, 600, 9)
    with torch.no_grad():
        ref = model.model(input_ids=ids[None], use_cache=True)
        h1 = ref.last_hidden_state[0]
        c = gen.SelCache(config=model.config)
        hs = []
        for a, b in ((0, 128), (128, 384), (384, 600)):
            hs.append(model.model(input_ids=ids[None, a:b], cache=c, use_cache=True,
                                  position_ids=torch.arange(a, b)[None]).last_hidden_state[0])
        h2 = torch.cat(hs)
    d = float((h1 - h2).abs().max() / h1.abs().max())
    l1, l2 = model.lm_head(h1[-1]), model.lm_head(h2[-1])
    kd = max(float((ref.cache.layers[g].keys - c.layers[g].keys).abs().max()) for g in kvc.kv_layers(model.config))
    rs = float((ref.cache.layers[0].recurrent_states[0] - c.layers[0].recurrent_states[0]).abs().max())
    check('chunked prefill == one-shot', d < 1e-4 and int(l1.argmax()) == int(l2.argmax()),
          f'hidden max rel diff {d:.1e}, keys diff {kd:.1e}, recurrent state diff {rs:.1e}')


def test_vanilla_vs_hf(model):
    rt = common.RecTok(tok)
    eng = gen.Engine(model, rt, 'vanilla')
    for n, seed in ((600, 1), (300, 2)):
        ids = common.random_ids(tok, n, seed)
        with torch.no_grad():
            hf = model.generate(ids[None], max_new_tokens=64, do_sample=False, pad_token_id=tok.eos_token_id)[0, n:].tolist()
        hf = hf[:hf.index(tok.eos_token_id)] if tok.eos_token_id in hf else hf
        for ch in (4096, 128):
            gen.PREFILL_CHUNK = ch
            eng.generate(ids, 64)
            check(f'vanilla == HF generate (P={n}, PREFILL_CHUNK={ch})', rt.last == hf,
                  f'{len(hf)} tokens, first {hf[:6]}')
    gen.PREFILL_CHUNK = 4096


tok, model = common.tiny_model('qwen35')
test_load_text_only()
test_cache_and_layers(model)
test_rope(model)
test_query_hook(model)
test_chunked_prefill(model)
test_vanilla_vs_hf(model)
print('ALL PASS' if not FAILS else f'FAILED: {FAILS}')
sys.exit(1 if FAILS else 0)
