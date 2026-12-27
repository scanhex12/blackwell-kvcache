"""KIVI (Liu et al., ICML 2024) with the authors' code (github.com/jy-yuan/KIVI, setup.sh pins the commit) on the
requests that `run_tasks.py --method dump` wrote: the generations go to <task dir>/kivi<k>.jsonl in the format of
run_tasks.py, which then scores them with `--method replay:kivi<k>`.

    python baselines/kivi_run.py --model llama3.1-8b-base --task litm

The configuration of KVTC's appendix A.2: 2-bit keys and values, group size 32, residual length 128. Greedy decoding
with the same stop rules as gen.Engine.generate. Size: 2-bit codes plus an fp16 scale and minimum per group of 32,
3 bits per element (5.33x), over the tokens outside the fp16 residual.
"""
import argparse
import json
import os
import shutil
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get('KIVI_DIR', os.path.join(HERE, 'KIVI')))
sys.path.insert(0, os.path.join(os.environ.get('KIVI_DIR', os.path.join(HERE, 'KIVI')), 'quant'))
# KIVI runs only with use_flash (its other attention class asserts it), and calls flash-attn only for the exact
# attention of the prefill; flash_attn_shim computes the same attention with torch SDPA (see its docstring).
try:
    import flash_attn  # noqa: F401
except ImportError:
    sys.path.insert(0, os.path.join(HERE, 'flash_attn_shim'))

from models.llama_kivi import LlamaForCausalLM_KIVI   # noqa: E402
from transformers import AutoTokenizer, LlamaConfig, StoppingCriteria   # noqa: E402

REPOS = {'llama3.1-8b-base': 'unsloth/Meta-Llama-3.1-8B', 'llama3.1-8b': 'unsloth/Meta-Llama-3.1-8B-Instruct'}


class Stop(StoppingCriteria):
    def __init__(self, tok, n0, until, newline_stop):
        self.tok, self.n0, self.until, self.newline_stop = tok, n0, until, newline_stop

    def __call__(self, input_ids, scores, **kw):
        text = self.tok.decode(input_ids[0, self.n0:], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if any(u and u in text for u in self.until):
            return True
        return self.newline_stop and '\n' in text.lstrip()


class LastPosition(torch.nn.Module):
    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, h):
        return self.head(h[:, -1:])


def legacy_tokenizer(repo):
    """The tokenizer of repo for tokenizers 0.19 (pinned by transformers 4.43.1), which cannot read the merges of a
    tokenizer.json written by tokenizers >= 0.20 as pairs: a copy with the merges as "a b" strings, the format of
    0.19, in tok-legacy/. The same ids and text as in the main environment (checked on the prompts of all tasks)."""
    from huggingface_hub import hf_hub_download
    d = os.path.join(HERE, 'tok-legacy', repo.replace('/', '--'))
    if not os.path.exists(os.path.join(d, 'tokenizer.json')):
        os.makedirs(d, exist_ok=True)
        for f in ('tokenizer_config.json', 'special_tokens_map.json', 'config.json'):
            shutil.copy(hf_hub_download(repo, f), os.path.join(d, f))
        t = json.load(open(hf_hub_download(repo, 'tokenizer.json')))
        m = t['model']['merges']
        if m and isinstance(m[0], list):
            assert all(' ' not in a and ' ' not in b for a, b in m)
            t['model']['merges'] = [f'{a} {b}' for a, b in m]
        t['model'].pop('ignore_merges', None)
        json.dump(t, open(os.path.join(d, 'tokenizer.json.tmp'), 'w'), ensure_ascii=False)
        os.replace(os.path.join(d, 'tokenizer.json.tmp'), os.path.join(d, 'tokenizer.json'))
    return AutoTokenizer.from_pretrained(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='llama3.1-8b-base', choices=sorted(REPOS))
    ap.add_argument('--task', required=True)
    ap.add_argument('--limit', type=int, default=0, help='only the first N requests (a quick check)')
    ap.add_argument('--bits', type=int, default=2)
    ap.add_argument('--group', type=int, default=32)
    ap.add_argument('--residual', type=int, default=128)
    args = ap.parse_args()
    d = os.path.join(HERE, '..', 'results', 'tasks', args.model, args.task)
    out_path = os.path.join(d, f'kivi{args.bits}.jsonl')
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(l)['key'] for l in open(out_path)}
    reqs = [json.loads(l) for l in open(os.path.join(d, 'prompts.jsonl'))]
    reqs = [r for r in reqs if r['key'] not in done]
    seen = set()
    reqs = [r for r in reqs if not (r['key'] in seen or seen.add(r['key']))]
    reqs = reqs[:args.limit] if args.limit else reqs

    repo = REPOS[args.model]
    config = LlamaConfig.from_pretrained(repo)
    config.k_bits = config.v_bits = args.bits
    config.group_size = args.group
    config.residual_length = args.residual
    config.use_flash = True
    model = LlamaForCausalLM_KIVI.from_pretrained(repo, config=config, low_cpu_mem_usage=True,
                                                  torch_dtype=torch.float16).cuda().eval()
    # only the logits of the last position are used (generation, and the loglikelihood path feeds one token at a
    # time after the prefill); the model of KIVI's transformers 4.43 computes them for every position of the prompt,
    # 5 GiB in fp32 at 16K tokens
    head = model.lm_head
    model.lm_head = LastPosition(head)
    tok = legacy_tokenizer(repo)
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    p = config.num_hidden_layers * config.num_key_value_heads * (config.hidden_size // config.num_attention_heads)
    bpe = args.bits + 2 * 16 / args.group

    f = open(out_path, 'a')
    t_all = time.time()
    for i, r in enumerate(reqs):
        t0 = time.time()
        ids = torch.tensor([r['ids']], device='cuda')
        n0 = ids.shape[1]
        with torch.no_grad():
            if r['kind'] == 'gen':
                o = model.generate(ids, max_new_tokens=r['max_gen'], do_sample=False, num_beams=1,
                                   stopping_criteria=[Stop(tok, n0, r['until'], r['newline_stop'])],
                                   pad_token_id=next(iter(eos)), eos_token_id=list(eos))
                new = [t for t in o[0, n0:].tolist()]
                while new and new[-1] in eos:
                    new.pop()
                text = tok.decode(new, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                cut = [text.index(u) for u in r['until'] if u and u in text]
                if cut:
                    text = text[:min(cut)]
                total = n0 + len(new)
                rec = dict(key=r['key'], text=text)
            else:
                cont = r['cont']
                full = torch.tensor([r['ids'] + cont[:-1]], device='cuda')
                out = model(input_ids=full[:, :n0], use_cache=True)
                lps = [torch.log_softmax(out.logits[0, -1].float(), -1)]
                past = out.past_key_values
                for j, t_ in enumerate(cont[:-1]):
                    out = model(input_ids=torch.tensor([[t_]], device='cuda'), past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    lps.append(torch.log_softmax(out.logits[0, -1].float(), -1))
                ll = sum(float(lp[t_]) for lp, t_ in zip(lps, cont))
                greedy = all(int(lp.argmax()) == t_ for lp, t_ in zip(lps, cont))
                total = n0 + len(cont) - 1
                rec = dict(key=r['key'], ll=ll, greedy=greedy)
        q_tokens = max(0, total - args.residual)
        rec['stats'] = dict(bits=bpe * 2 * q_tokens * p, gpu_bits=bpe * 2 * q_tokens * p, elems=2 * q_tokens * p,
                            prompt_tokens=n0, compressed_tokens=q_tokens, seconds=time.time() - t0)
        f.write(json.dumps(rec) + '\n')
        f.flush()
        if (i + 1) % 10 == 0:
            print(f'{i + 1}/{len(reqs)} requests, {time.time() - t_all:.0f} s', flush=True)
    print(f'done: {len(reqs)} requests in {time.time() - t_all:.0f} s')


if __name__ == '__main__':
    main()
