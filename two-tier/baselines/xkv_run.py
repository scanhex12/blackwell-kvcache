"""xKV (Chang et al., ICML 2026) with the authors' code (github.com/abdelfattah-lab/xKV, setup.sh pins the commit) on
the requests that `run_tasks.py --method dump` wrote: the generations go to <task dir>/xkv.jsonl in the format of
run_tasks.py, which then scores them with `--method replay:xkv`.

    python baselines/xkv_run.py --model llama3.1-8b-base --task litm

The configuration of KVTC's appendix A.2 for Llama 3.1 8B: groups of 4 consecutive layers, pre-RoPE key rank 512 and
value rank 768, no quantization. As in xKV, only the prompt is compressed (the decoded tokens stay in fp16), and the
first token comes from the prefill. Size: per group and prompt token (rank_k + rank_v) fp16 coefficients, plus the
fp16 bases of the group, over the K and V elements of the prompt.
"""
import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get('XKV_DIR', os.path.join(HERE, 'xKV')))

from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria   # noqa: E402
from xKV.configurations import generate_consecutive_xKV_config   # noqa: E402
from xKV.customized_cache import FakeLayerMergingCache   # noqa: E402
from xKV.patch import KVCompress   # noqa: E402
import xKV.customized_cache.fake_layer_merge_dynamic_cache as _flm   # noqa: E402

_authors_fake_svd = _flm.fake_svd
GRAM_CHUNK = 2048


def gram_fake_svd(tensor, rank, apply_hadamard_transform=False, quantizer=None):
    """The same rank-`rank` truncation as xKV's `fake_svd` (U_r S_r V_r^T = X V_r V_r^T), with V_r from the
    eigendecomposition of the Gram matrix X^T X [heads * head_dim, ...] instead of a full SVD of X [seq, ...]:
    4x faster at 5K tokens (the full SVD takes 85 s of a LITM request), the same reconstruction error.
    Only for the configuration used here: no Hadamard transform, no quantization (kv_bits=16)."""
    assert not apply_hadamard_transform and quantizer is None
    bs, nh, sl, hd = tensor.shape
    X = tensor.transpose(1, 2).reshape(bs, sl, nh * hd)
    # in chunks of tokens: at 16K tokens (QASPER) the whole-sequence temporaries do not fit next to the model
    G = torch.zeros(bs, nh * hd, nh * hd, dtype=torch.float64, device=X.device)
    for a in range(0, sl, GRAM_CHUNK):
        x = X[:, a:a + GRAM_CHUNK]
        G += (x.transpose(1, 2).float() @ x.float()).double()
    # on the CPU: at 16K tokens (QASPER) the cuSOLVER workspace of a 4096 x 4096 fp64 eigh does not fit next to the model
    _, V = torch.linalg.eigh(G.cpu())
    V = V.to(X.device)
    del G
    V = V.flip(-1)[:, :, :rank].to(X.dtype)
    out = torch.empty_like(X)
    for a in range(0, sl, GRAM_CHUNK):
        out[:, a:a + GRAM_CHUNK] = (X[:, a:a + GRAM_CHUNK] @ V) @ V.transpose(1, 2)
    return out.view(bs, sl, nh, hd).transpose(1, 2)

REPOS = {'llama3.1-8b-base': 'unsloth/Meta-Llama-3.1-8B', 'llama3.1-8b': 'unsloth/Meta-Llama-3.1-8B-Instruct'}


class Stop(StoppingCriteria):
    def __init__(self, tok, n0, until, newline_stop):
        self.tok, self.n0, self.until, self.newline_stop = tok, n0, until, newline_stop

    def __call__(self, input_ids, scores, **kw):
        text = self.tok.decode(input_ids[0, self.n0:], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if any(u and u in text for u in self.until):
            return True
        return self.newline_stop and '\n' in text.lstrip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='llama3.1-8b-base', choices=sorted(REPOS))
    ap.add_argument('--task', required=True)
    ap.add_argument('--limit', type=int, default=0, help='only the first N requests (a quick check)')
    ap.add_argument('--group', type=int, default=4)
    ap.add_argument('--rank_k', type=int, default=512)
    ap.add_argument('--rank_v', type=int, default=768)
    ap.add_argument('--svd', choices=('gram', 'full'), default='gram',
                    help="gram: gram_fake_svd; full: the authors' full SVD (written to xkv_fullsvd.jsonl)")
    args = ap.parse_args()
    if args.svd == 'gram':
        _flm.fake_svd = gram_fake_svd
    d = os.path.join(HERE, '..', 'results', 'tasks', args.model, args.task)
    out_path = os.path.join(d, 'xkv.jsonl' if args.svd == 'gram' else 'xkv_fullsvd.jsonl')
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(l)['key'] for l in open(out_path)}
    reqs = [json.loads(l) for l in open(os.path.join(d, 'prompts.jsonl'))]
    seen = set()
    reqs = [r for r in reqs if r['key'] not in done and not (r['key'] in seen or seen.add(r['key']))]
    reqs = reqs[:args.limit] if args.limit else reqs

    repo = REPOS[args.model]
    tok = AutoTokenizer.from_pretrained(repo)
    model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.float16, device_map='cuda',
                                                 attn_implementation='sdpa').eval()
    cfg = model.config
    L = cfg.num_hidden_layers
    xcfg = generate_consecutive_xKV_config(num_layers=L, start_layer=0, end_layer=L - 1, group_size=args.group,
                                           rank_k=args.rank_k, rank_v=args.rank_v, merge_key=True, merge_value=True,
                                           kv_bits=16, hadamard=False)
    model = KVCompress(xKV_config=xcfg)(model)
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    H = cfg.num_key_value_heads
    D = getattr(cfg, 'head_dim', None) or cfg.hidden_size // cfg.num_attention_heads
    p = L * H * D
    ngroups = L // args.group
    width = args.group * H * D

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
                new = o[0, n0:].tolist()
                while new and new[-1] in eos:
                    new.pop()
                text = tok.decode(new, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                cut = [text.index(u) for u in r['until'] if u and u in text]
                if cut:
                    text = text[:min(cut)]
                rec = dict(key=r['key'], text=text)
            else:
                cont = r['cont']
                cache = FakeLayerMergingCache(model.kv_compress_config)
                out = model(input_ids=ids, past_key_values=cache, use_cache=True)
                lps = [torch.log_softmax(out.logits[0, -1].float(), -1)]
                for t_ in cont[:-1]:
                    out = model(input_ids=torch.tensor([[t_]], device='cuda'), past_key_values=cache, use_cache=True)
                    lps.append(torch.log_softmax(out.logits[0, -1].float(), -1))
                ll = sum(float(lp[t_]) for lp, t_ in zip(lps, cont))
                greedy = all(int(lp.argmax()) == t_ for lp, t_ in zip(lps, cont))
                rec = dict(key=r['key'], ll=ll, greedy=greedy)
        bits = ngroups * (n0 * (args.rank_k + args.rank_v) * 16 + (args.rank_k + args.rank_v) * width * 16)
        rec['stats'] = dict(bits=bits, gpu_bits=bits, elems=2 * n0 * p, prompt_tokens=n0, compressed_tokens=n0,
                            seconds=time.time() - t0)
        f.write(json.dumps(rec) + '\n')
        f.flush()
        if (i + 1) % 10 == 0:
            print(f'{i + 1}/{len(reqs)} requests, {time.time() - t_all:.0f} s', flush=True)
    print(f'done: {len(reqs)} requests in {time.time() - t_all:.0f} s')


if __name__ == '__main__':
    main()
