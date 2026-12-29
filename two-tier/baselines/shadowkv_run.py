"""ShadowKV (Sun et al., ICML 2025) with the authors' code (github.com/ByteDance-Seed/ShadowKV, setup.sh pins the
commit) on the requests that `run_tasks.py --method dump` wrote: the generations go to <task dir>/shadowkv.jsonl in the
format of run_tasks.py, which then scores them with `--method replay:shadowkv`.

    python baselines/shadowkv_run.py --model llama3.1-8b-base --task litm

The model is ShadowKV's own `models.Llama` (bf16, its kernels are bf16 only) with `ShadowKVCache_CPU`, the class with
the values offloaded to host memory that their e2e.py measures (`--impl gpu`: `ShadowKVCache`, the GPU-only class of
their accuracy runs, test/eval_acc.py `--method shadowkv`; written to shadowkv_gpu.jsonl). The configuration is their
default for Llama-3.1-8B: sparse budget 2048 tokens, rank 160, chunks of 8 tokens (README "Run Evaluations",
test/eval_acc.py argument defaults, models/llama.py `Llama.__init__` defaults, the 122k row of test/e2e.py); the 4
local chunks and the (2048 // 1024) * 24 = 48 outlier chunks are fixed in models/kv_cache.py
(`ShadowKVCache_CPU.__init__`; `ShadowKVCache` has outlier_chunk = 48). The prefill is exact (no MInference).
Greedy decoding with the same stop rules as xkv_run.py.

What ShadowKV does with a prompt of n tokens (models/base.py `layer_compute`, models/kv_cache.py `prefill_kv_cache`):
the pre-RoPE keys of the whole prompt get a rank-160 SVD (U [n, 160] and SV per kv head); the last `prefill_local`
tokens (4 chunks plus the remainder; in the CPU class the context is also rounded down to a multiple of 8 chunks, so
32..95 tokens) stay exact on the GPU; the other `ctx` = n - prefill_local tokens form chunks: the 48 chunks per kv
head whose keys are least similar to their mean (outliers) stay exact on the GPU, the means of the other chunks are
the landmarks; the values of the prompt go to host memory. At every decode step and layer the query selects the
2048 / 8 = 256 chunks of each kv head with the largest landmark scores, their keys are rebuilt from U and SV, and
their values are fetched from the host (the CPU class keeps the chunks of the previous step on the GPU and fetches
only the new ones). Generated tokens stay exact on the GPU, uncompressed (as in xKV).

Prompts of at most 4096 tokens: ShadowKV's code compresses only in a prefill of more than 4*1024 tokens
(base.py `if q_len > 4*1024: # prefill`); a shorter prompt goes to its decode branch, which needs a compressed
prompt and fails. Such prompts (all of GSM8K and MMLU) are run with the exact cache of the same code
(`attn_mode='full'`, `KV_Cache`) and recorded as uncompressed: `shadowkv: false`, CR 1.

Size, per request, in the protocol of gen.py (sinks and compressed tokens counted, the exact tail not):
  elems        = 2 * ctx * L * H * D: the K and V elements of the chunked tokens; the exact local window of
                 prefill_local tokens is the tail and is counted in neither elems nor bits; ShadowKV has no sinks;
  gpu_bits     = L * (n * R * 16                  U, bf16, for every prompt token (it is stored for the window too)
                      + H * D * R * 16            SV, bf16
                      + H * m * (D * 16 + 64)     m = ctx / 8 - 48 landmarks, bf16, and their chunk ids, int64
                      + H * 48 * 8 * D * 2 * 16)  outlier chunks, exact K and V, bf16
  bits         = gpu_bits + L * H * D * 16 * nv:  the values in host memory, bf16 (nv = n rounded down to chunks in
                 the CPU class, n in the GPU class; it includes the values of the window and of the outliers)
  gpu_buffer_bits = L * H * D * 2 * 16 * 2048:    the GPU buffer of the selected chunks (rebuilt keys and fetched
                 values), not in gpu_bits: it is a working set, like the selected refinements of tt;
  fetched_bytes = sum over decode steps, layers and kv heads of the chunks fetched from the host * 8 * D * 2 (bf16
                 values; the keys are rebuilt on the GPU), steps = the decode steps (tokens fed after the prefill);
  sel_chunks, hit_chunks = selected chunks and those already on the GPU from the previous step (CPU class).
ShadowKVCache_CPU fetches the values with the per-head stride of the prompt from a host tensor allocated for
max_length tokens, which agree only if max_length is the prompt length (fit_host_values): here the host tensor is
re-viewed at the prompt's size before every prefill. The buffers of ShadowKVCache_CPU have room for 128 generated tokens past the largest window (sparse_budget + 128 +
(outlier + local) * chunk); for longer generations (QASPER: 128 tokens) they are allocated larger here, which
changes nothing else (the kernels take the stride from the buffer).
"""
import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SKV_DIR = os.environ.get('SHADOWKV_DIR', os.path.join(HERE, 'ShadowKV'))
sys.path.insert(0, SKV_DIR)     # ShadowKV's `models` and `kernels` (kernels/shadowkv*.so, built by setup.sh)
# flash_attn, flashinfer, vllm, minference: the stand-ins of shadowkv_shim for what is not installed (see their
# docstrings); appended, so an installed package is used instead
sys.path.append(os.path.join(HERE, 'shadowkv_shim'))

from legacy_tok import legacy_tokenizer   # noqa: E402
import models.llama as skv_llama   # noqa: E402
from models import Llama   # noqa: E402
from models.kv_cache import KV_Cache, ShadowKVCache, ShadowKVCache_CPU   # noqa: E402
from transformers import GenerationConfig   # noqa: E402

REPOS = {'llama3.1-8b-base': 'unsloth/Meta-Llama-3.1-8B', 'llama3.1-8b': 'unsloth/Meta-Llama-3.1-8B-Instruct'}
PREFILL_MIN = 4 * 1024 + 1      # base.py LLM.layer_compute: `if q_len > 4*1024: # prefill`


class LegacyAutoTokenizer:
    """models/llama.py loads the tokenizer with AutoTokenizer.from_pretrained(model_name, ...), which tokenizers 0.19
    cannot read (legacy_tok.py)."""
    @staticmethod
    def from_pretrained(name, **kw):
        return legacy_tokenizer(name)


def stop_text(tok, new, until, newline_stop):
    """The StoppingCriteria of xkv_run.py on the generated ids."""
    text = tok.decode(new, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    if any(u and u in text for u in until):
        return True
    return newline_stop and '\n' in text.lstrip()


def fed_tokens(r):
    """Tokens fed one at a time after the prefill: all generated tokens but the last, or the continuation but its
    last token."""
    return r['max_gen'] - 1 if r['kind'] == 'gen' else len(r['cont']) - 1


class Counter:
    """The chunks selected and fetched at each decode step and layer, summed on the GPU (no wait in a step)."""
    def __init__(self, kv, cpu):
        self.kv, self.cpu = kv, cpu
        self.acc = torch.zeros(2, dtype=torch.int64, device=kv.device)    # selected, hit
        orig = kv.get_retrieval_position_ids

        def counted(layer_idx, query_states):
            pos = orig(layer_idx=layer_idx, query_states=query_states)
            self.acc[0] += kv.select_sets * kv.batch_size * kv.num_key_value_heads
            if cpu:     # cnts: the selected chunks already in the buffer, per (batch, kv head)
                self.acc[1] += kv.cnts.sum()
            return pos
        kv.get_retrieval_position_ids = counted

    def take(self):
        sel, hit = self.acc.tolist()
        self.acc.zero_()
        return sel, hit


def fit_host_values(kv, n, pool):
    """ShadowKVCache_CPU allocates the host values for max_length tokens, [L, B, H, max_length // chunk, chunk * D],
    but passes gather_copy_with_offsets the per-head stride of the prompt, max_ctx_chunks_len * D: the two agree only
    if max_length is the prompt length rounded down to chunks (as in their e2e.py, max_length = min_prompt_len);
    with a longer max_length the values of the kv heads after the first come from wrong addresses. So before every
    prefill the host values become a tensor of the prompt's size, a view of the pinned pool (models/kv_cache.py is not
    changed)."""
    L, B, H, _, w = kv.v_cache_cpu.shape
    c = n // kv.chunk_size
    kv.v_cache_cpu = pool[:L * B * H * c * w].view(L, B, H, c, w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='llama3.1-8b-base', choices=sorted(REPOS))
    ap.add_argument('--task', required=True)
    ap.add_argument('--limit', type=int, default=0, help='only the first N requests (a quick check)')
    ap.add_argument('--impl', choices=('cpu', 'gpu'), default='cpu',
                    help='cpu: ShadowKVCache_CPU (values offloaded); gpu: ShadowKVCache (written to shadowkv_gpu.jsonl)')
    ap.add_argument('--sparse_budget', type=int, default=2048)
    ap.add_argument('--rank', type=int, default=160)
    ap.add_argument('--chunk_size', type=int, default=8)
    args = ap.parse_args()
    d = os.path.join(HERE, '..', 'results', 'tasks', args.model, args.task)
    out_path = os.path.join(d, 'shadowkv.jsonl' if args.impl == 'cpu' else 'shadowkv_gpu.jsonl')
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(l)['key'] for l in open(out_path)}
    reqs = [json.loads(l) for l in open(os.path.join(d, 'prompts.jsonl'))]
    seen = set()
    reqs = [r for r in reqs if r['key'] not in done and not (r['key'] in seen or seen.add(r['key']))]
    reqs = reqs[:args.limit] if args.limit else reqs
    if not reqs:
        print('done: nothing to run')
        return
    long_ = [r for r in reqs if len(r['ids']) >= PREFILL_MIN]
    short = [r for r in reqs if len(r['ids']) < PREFILL_MIN]

    repo = REPOS[args.model]
    skv_llama.AutoTokenizer = LegacyAutoTokenizer
    max_len = max(len(r['ids']) + fed_tokens(r) + 1 for r in reqs)
    llm = Llama(model_name=repo, batch_size=1, max_length=max_len, device='cuda:0', dtype=torch.bfloat16,
                attn_mode='shadowkv_cpu' if args.impl == 'cpu' else 'shadowkv', sparse_budget=args.sparse_budget,
                rank=args.rank, chunk_size=args.chunk_size)
    skv = llm.kv_cache
    assert isinstance(skv, ShadowKVCache_CPU if args.impl == 'cpu' else ShadowKVCache)
    full = None
    if short:
        full = KV_Cache(llm.config, max_length=max(len(r['ids']) + fed_tokens(r) + 1 for r in short),
                        device=llm.device, dtype=llm.dtype, batch_size=1)
    if long_:
        # room for the generated tokens: the largest window (local chunks + 7 chunks of rounding + 7 tokens), the
        # outliers, the sparse budget and the tokens fed after the prefill
        need = (skv.sparse_budget + (skv.outlier_chunk + skv.local_chunk) * skv.chunk_size + 8 * skv.chunk_size - 1
                + max(fed_tokens(r) for r in long_))
        have = skv.k_cache_buffer.shape[-2]
        if need > have:
            assert args.impl == 'cpu'
            shape = skv.k_cache_buffer.shape[:-2] + (need, skv.k_cache_buffer.shape[-1])
            skv.k_cache_buffer = torch.zeros(shape, device=llm.device, dtype=llm.dtype)
            skv.v_cache_buffer = torch.zeros(shape, device=llm.device, dtype=llm.dtype)
            print(f'ShadowKV buffers: {have} -> {need} tokens', flush=True)
    pool = None
    if args.impl == 'cpu':
        pool = skv.v_cache_cpu.view(-1)     # pinned, for max_len tokens
    counter = Counter(skv, args.impl == 'cpu')
    llm.print_kv_stats()
    tok = llm.tokenizer
    eos = GenerationConfig.from_pretrained(repo).eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    cfg = llm.config
    L, H, D, R = cfg.num_hidden_layers, cfg.num_key_value_heads, llm.head_dim, args.rank
    p = L * H * D
    print(f'{len(long_)} requests with ShadowKV, {len(short)} of at most {PREFILL_MIN - 1} tokens with the exact '
          f'cache', flush=True)

    f = open(out_path, 'a')
    t_all = time.time()
    for i, r in enumerate(reqs):
        t0 = time.time()
        ids = torch.tensor([r['ids']], device=llm.device)
        n0 = ids.shape[1]
        active = n0 >= PREFILL_MIN
        llm.kv_cache = skv if active else full
        steps = 0
        if active and pool is not None:
            fit_host_values(skv, n0, pool)

        def step(t_):
            nonlocal steps
            steps += 1
            x = torch.tensor([[t_]], device=llm.device)
            return llm.inference(input_ids=x, position_ids=llm.get_ctx(x))[0, -1]

        logits = llm.prefill(ids)[0, -1]
        if active:
            # the context split of this prompt, as prefill_kv_cache set it
            ctx = skv.chunks * skv.chunk_size
            assert ctx + skv.prefill_local == n0
            n_land = skv.k_landmark.shape[-2]
            nv = skv.max_ctx_chunks_len if args.impl == 'cpu' else n0
        llm.kv_cache.H2D()
        counter.take()
        if r['kind'] == 'gen':
            new = []
            t_ = int(logits.argmax())
            while True:
                new.append(t_)
                if len(new) >= r['max_gen'] or t_ in eos or stop_text(tok, new, r['until'], r['newline_stop']):
                    break
                t_ = int(step(t_).argmax())
            while new and new[-1] in eos:
                new.pop()
            text = tok.decode(new, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            cut = [text.index(u) for u in r['until'] if u and u in text]
            if cut:
                text = text[:min(cut)]
            rec = dict(key=r['key'], text=text)
        else:
            cont = r['cont']
            lps = [torch.log_softmax(logits.float(), -1)]
            for t_ in cont[:-1]:
                lps.append(torch.log_softmax(step(t_).float(), -1))
            ll = sum(float(lp[t_]) for lp, t_ in zip(lps, cont))
            greedy = all(int(lp.argmax()) == t_ for lp, t_ in zip(lps, cont))
            rec = dict(key=r['key'], ll=ll, greedy=greedy)
        sel, hit = counter.take()
        if active:
            if args.impl == 'gpu':
                hit = 0     # ShadowKVCache gathers all selected values at every step
            gpu_bits = L * (n0 * R * 16 + H * D * R * 16 + H * n_land * (D * 16 + 64)
                            + H * skv.outlier_chunk * skv.chunk_size * D * 2 * 16)
            st = dict(bits=gpu_bits + p * 16 * nv, gpu_bits=gpu_bits, elems=2 * ctx * p, prompt_tokens=n0,
                      compressed_tokens=ctx, fetched_bytes=(sel - hit) * skv.chunk_size * D * 2, steps=steps,
                      sel_chunks=sel, hit_chunks=hit, local_tokens=n0 - ctx, gpu_buffer_bits=p * 2 * 16 * skv.sparse_budget,
                      shadowkv=True)
        else:
            assert sel == 0
            st = dict(bits=16 * 2 * n0 * p, gpu_bits=16 * 2 * n0 * p, elems=2 * n0 * p, prompt_tokens=n0,
                      compressed_tokens=0, steps=steps, shadowkv=False)
        st['seconds'] = time.time() - t0
        rec['stats'] = st
        f.write(json.dumps(rec) + '\n')
        f.flush()
        if (i + 1) % 10 == 0:
            print(f'{i + 1}/{len(reqs)} requests, {time.time() - t_all:.0f} s', flush=True)
    print(f'done: {len(reqs)} requests in {time.time() - t_all:.0f} s')


if __name__ == '__main__':
    main()
