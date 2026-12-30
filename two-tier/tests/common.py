"""Helpers of the CPU tests: tiny random models built from the configs of the real ones, the engine of a given tree
(this one or another checkout, e.g. the original code for the Llama regression), random token ids.

The tests never touch the GPU: CUDA_VISIBLE_DEVICES is emptied before torch is imported, kvc.DEV is 'cpu' and
pin_memory is the identity.
"""
import os
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('HF_HUB_OFFLINE', '1')

import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.dirname(HERE)
WORK = os.environ.get('QWEN35_PORT_TMP', '/data/ClickHouse-gpu-aggregation-text/tmp/qwen35-port')
VOCAB = 1024
REPOS = {'qwen35': 'Qwen/Qwen3.5-9B-Base', 'llama': 'unsloth/Meta-Llama-3.1-8B'}


def setup(tree=TREE):
    """Imports gen and kvc of `tree` for the CPU."""
    assert not torch.cuda.is_available()
    torch.Tensor.pin_memory = lambda self, *a, **kw: self
    sys.path.insert(0, tree)
    import kvc
    import gen
    assert os.path.dirname(os.path.abspath(gen.__file__)) == os.path.abspath(tree), gen.__file__
    kvc.DEV = 'cpu'
    return gen, kvc


def tiny_config(kind):
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(REPOS[kind])
    if kind == 'qwen35':
        cfg = cfg.get_text_config()
        # 8 layers in the same 3:1 pattern (2 full-attention layers), the real head_dim 256 and RoPE (partial 0.25,
        # interleaved mrope [11, 11, 10]): p = 2 * 4 * 256 = 2048
        cfg.num_hidden_layers = 8
        cfg.layer_types = cfg.layer_types[:8]
        cfg.hidden_size, cfg.intermediate_size = 64, 128
        cfg.num_attention_heads, cfg.num_key_value_heads = 8, 4
        cfg.linear_num_key_heads, cfg.linear_num_value_heads = 4, 8
        cfg.linear_key_head_dim = cfg.linear_value_head_dim = 32
        cfg.mtp_num_hidden_layers = 0
    else:
        # 4 layers, 2 kv heads of 128, the llama3 RoPE scaling: p = 4 * 2 * 128 = 1024
        cfg.num_hidden_layers = 4
        cfg.hidden_size, cfg.intermediate_size = 64, 128
        cfg.num_attention_heads, cfg.num_key_value_heads = 4, 2
        cfg.head_dim = 128
    # peaked logits over a small vocabulary: the greedy tokens of a random model are rarely near ties (with the real
    # vocabularies, the top two of 10^5 random logits are so close that any change of the cache flips them)
    cfg.initializer_range = 0.2
    cfg.vocab_size = VOCAB
    cfg.pad_token_id = None
    return cfg


def tiny_model(kind, dtype=torch.float32):
    """The tiny random model of `kind`, saved once under WORK/models/<kind> (so every process and tree loads the same
    weights), loaded with AutoModelForCausalLM as texts.load_model does."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    d = os.path.join(WORK, 'models', kind)
    if not os.path.exists(os.path.join(d, 'config.json')):
        torch.manual_seed(0)
        cfg = tiny_config(kind)
        m = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
        with torch.no_grad():
            for n, p in m.named_parameters():
                if 'norm' in n and kind == 'qwen35':
                    p.normal_(0, 0.1)       # (1 + w) RMSNorms: not all zero
        m.save_pretrained(d)
        AutoTokenizer.from_pretrained(REPOS[kind]).save_pretrained(d)
    tok = AutoTokenizer.from_pretrained(d)
    model = AutoModelForCausalLM.from_pretrained(d, dtype=dtype, attn_implementation='sdpa').eval()
    return tok, model


def random_ids(tok, n, seed):
    """Random ids below VOCAB; for a tokenizer with a BOS (Llama), id 1 stands in for it at the start."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(2, VOCAB, (n,), generator=g)
    if tok.bos_token_id is not None:
        ids[0] = 1
    return ids


class RecTok:
    """The tokenizer, recording the token ids of the last decode (the greedy tokens of Engine.generate)."""

    def __init__(self, tok):
        self.t = tok
        self.eos_token_id = tok.eos_token_id
        self.last = []

    def decode(self, ids, **kw):
        self.last = list(ids)
        return self.t.decode(ids, **kw)
