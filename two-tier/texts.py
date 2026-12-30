"""Models and texts, all public.

Evaluation sequences (T prefix tokens + C continuation tokens each):
  wiki: WikiText-103 validation, NSEQ chunks evenly spaced;
  code: the C++ headers of PyTorch under torch/include/torch/csrc, NSEQ chunks evenly spaced.
Calibration texts of the shared basis, of another domain than the sequences they are used for:
  wiki: WikiText-103 train (for the code sequences);
  cxx:  the C++ headers of PyTorch under torch/include/ATen and torch/include/c10 (for the wiki sequences).
The headers are those of the installed torch, so their version is pinned by requirements.txt.
"""
import glob
import os

import torch

MODELS = {
    'qwen2.5-7b': 'Qwen/Qwen2.5-7B-Instruct',
    # The same weights as meta-llama/Llama-3.1-8B-Instruct, without the gate; LLAMA_REPO overrides it.
    'llama3.1-8b': os.environ.get('LLAMA_REPO', 'unsloth/Meta-Llama-3.1-8B-Instruct'),
    # The base model, as in the Llama 3.1 8B rows of table 2 of KVTC (the task evaluations, tasks.py).
    'llama3.1-8b-base': os.environ.get('LLAMA_BASE_REPO', 'unsloth/Meta-Llama-3.1-8B'),
    # A hybrid model: 24 Gated DeltaNet layers and 8 full-attention layers, so p = 8 * 4 * 256 = 8192; no BOS.
    # The checkpoint is Qwen3_5ForConditionalGeneration: AutoModelForCausalLM loads Qwen3_5ForCausalLM with its text
    # config and the language-model weights only (the vision tower and the MTP head are not loaded).
    'qwen3.5-9b-base': 'Qwen/Qwen3.5-9B-Base',
}
# The dtype of the weights and of the cache: fp16 unless the model is trained in bf16 and fp16 may overflow.
DTYPES = {'qwen3.5-9b-base': torch.bfloat16}
# The shared components of the two-tier base (kvc.NG for the others): 2048 of p = 8192 for Qwen3.5-9B, as for Llama
# (2048 of 32768); the base budgets of the grid (at most 1.0 bit, i.e. at most p / 16 units of 16 bits) use far fewer.
NG = {'qwen3.5-9b-base': 2048}

T, C = 8192, 512
NSEQ = 8
CAL_FOR = {'wiki': 'cxx', 'code': 'wiki'}     # the calibration domain of the basis that encodes each domain


def load_model(key):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    name = MODELS[key]
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=DTYPES.get(key, torch.float16), device_map='cuda',
                                                 attn_implementation='sdpa').eval()
    return tok, model


def _wikitext(split):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    f = hf_hub_download('Salesforce/wikitext', f'wikitext-103-raw-v1/{split}', repo_type='dataset')
    return pq.read_table(f).column('text').to_pylist()


def _headers(*subdirs):
    inc = os.path.join(os.path.dirname(torch.__file__), 'include')
    files = sorted(f for d in subdirs for f in glob.glob(os.path.join(inc, d, '**', '*.h'), recursive=True))
    assert files, subdirs
    return ''.join(open(f, errors='replace').read() for f in files)


def _chunk(tok, ids, start, n):
    """n tokens from start; with the tokenizer's BOS first where the model has one, as every sequence of it starts."""
    if tok.bos_token_id is not None:
        return torch.cat([torch.tensor([tok.bos_token_id]), ids[start:start + n - 1]])
    return ids[start:start + n]


def sequences(tok):
    out = []
    for dom, text in (('wiki', lambda: ''.join(_wikitext('validation-00000-of-00001.parquet'))),
                      ('code', lambda: _headers('torch/csrc'))):
        ids = tok(text(), return_tensors='pt', add_special_tokens=False).input_ids[0]
        step = (ids.numel() - T - C) // NSEQ
        assert step > 0, (dom, ids.numel())
        out += [(dom, i, _chunk(tok, ids, i * step, T + C)) for i in range(NSEQ)]
    return out


def calibration_chunks(tok, cal, n_chunks, length):
    if cal == 'wiki':
        text = ''.join(_wikitext('train-00000-of-00002.parquet')[:200000])
    else:
        text = _headers('ATen', 'c10')
    ids = tok(text, return_tensors='pt', add_special_tokens=False).input_ids[0]
    assert ids.numel() >= n_chunks * length, (cal, ids.numel())
    return [_chunk(tok, ids, i * length, length) for i in range(n_chunks)]
