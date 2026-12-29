"""A quick timing of the engine of gen.py: the prefill, the compression of the prompt, and a decode step, for a few
prompts of the task dumps and a few methods. Fixed number of decode steps (the end of sequence is ignored).

  python bench_speed.py --methods vanilla kvtc:0.25 tt:0.2:1.5:0.05 --prompts litm:2 qasper:1 --steps 128

Compression is simulated as in gen.py (the cache holds the fp16 reconstruction, Deflate on the CPU), so the numbers
are of this research implementation, not of a fused kernel. A decode step of the two-tier cache includes its page
selection on the GPU; the transfer of the selected refinements from the host is not performed, it is estimated from
the measured bytes per step at --pcie GB/s.
"""
import argparse
import json
import os
import time

import torch

import gen
import kvc
import texts

HERE = os.path.dirname(os.path.abspath(__file__))


def sync():
    torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='llama3.1-8b-base')
    ap.add_argument('--methods', nargs='+', default=['vanilla', 'kvtc:0.25', 'tt:0.2:1.5:0.05'])
    ap.add_argument('--prompts', nargs='+', default=['litm:2', 'qasper:1'], help='<task>:<count> of prompts.jsonl')
    ap.add_argument('--steps', type=int, default=128)
    ap.add_argument('--pcie', type=float, default=25.0, help='host-to-GPU GB/s for the estimate of the fetch time')
    ap.add_argument('--sel-fp32', action='store_true', help='the page selection in fp32 (gen.SEL_FP16 = False)')
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'speed.json'))
    args = ap.parse_args()

    gen.SEL_FP16 = not args.sel_fp32
    gen.RESIDENT_MAX = 1 << 30      # the KVTC bases stay on the GPU: no per-window reload of 1.3 GiB from the host
    tok, model = texts.load_model(args.model)
    Z = torch.load(os.path.join(HERE, 'bases', args.model, 'wiki.pt'))
    prompts = []
    for spec in args.prompts:
        task, cnt = spec.split(':')
        rows = [json.loads(l) for l in open(os.path.join(HERE, 'results', 'tasks', args.model, task, 'prompts.jsonl'))]
        rows = sorted({r['key']: r for r in rows}.values(), key=lambda r: r['key'])[:int(cnt)]
        prompts += [(task, torch.tensor(r['ids'])) for r in rows]

    res = []
    for method in args.methods:
        eng = gen.Engine(model, tok, method, None if method == 'vanilla' else Z)
        for task, ids in prompts:
            P = ids.numel()
            torch.cuda.empty_cache()
            sync()
            t0 = time.perf_counter()
            cache, h = eng._start(ids, args.steps)
            sync()
            t_start = time.perf_counter() - t0
            nxt = int(eng._logits(h).argmax())
            times, comp = [], []
            pos = P
            for i in range(args.steps):
                will = method != 'vanilla' and pos - eng.end >= gen.W_MIN + gen.C_EVERY
                sync()
                t0 = time.perf_counter()
                h = eng._step(cache, nxt, pos)
                nxt = int(eng._logits(h).argmax())
                sync()
                (comp if will else times).append(time.perf_counter() - t0)
                pos += 1
            eng._release()
            st = eng._stats()
            del cache
            fetched = st['fetched_bytes'] / max(1, st['steps'])
            r = dict(method=method, task=task, prompt_tokens=P, start_s=t_start,
                     step_ms=1e3 * sum(times) / len(times),
                     step_with_window_compression_ms=1e3 * sum(comp) / len(comp) if comp else None,
                     mean_step_ms=1e3 * (sum(times) + sum(comp)) / args.steps,
                     fetched_kb_per_step=fetched / 1e3,
                     fetch_ms_at_pcie=1e3 * fetched / (args.pcie * 1e9))
            print(json.dumps(r), flush=True)
            res.append(r)
        del eng
        torch.cuda.empty_cache()
    json.dump(dict(steps=args.steps, pcie_gbps=args.pcie, results=res),
              open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
