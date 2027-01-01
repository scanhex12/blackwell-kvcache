"""How well the metrics of sel_bench.py rank the configurations by their measured LITM accuracy (500 requests,
results/tasks/llama3.1-8b-base/litm/*.json): Spearman correlation over the configurations present in both.

  python proxy_check.py results/selbench/llama3.1-8b-base/proxy.jsonl
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# variant of sel_bench.py -> the result file of the task run with the same method (tt: the two-tier run, selection per
# decode step; the nearest measured point for 0.12:2.0:0.02)
KNOWN = {
    'kvtc:1.0': 'kvtc_1.0', 'kvtc:0.5': 'kvtc_0.5', 'kvtc:0.35': 'kvtc_0.35', 'kvtc:0.283': 'kvtc_0.283',
    'kvtc:0.25': 'kvtc_0.25', 'kvtc:0.22': 'kvtc_0.22',
    'kvtc2:0.5:1.0:0.3|attn_gen|p16': 'kvtc2_0.5_1.0_0.3', 'kvtc2:0.25:1.0:0.1|attn_gen|p16': 'kvtc2_0.25_1.0_0.1',
    'kvtc2:0.2:1.5:0.05|attn_gen|p16': 'kvtc2_0.2_1.5_0.05', 'kvtc2:0.15:1.5:0.03|attn_gen|p16': 'kvtc2_0.15_1.5_0.03',
    'kvtc2:0.12:2.0:0.02|attn_gen|p16': 'tt_0.12_2.0_0.02',
}


def rank(x):
    r = np.empty(len(x))
    r[np.argsort(x)] = np.arange(len(x))
    return r


def main():
    rows = [json.loads(l) for l in open(sys.argv[1])]
    by = {}
    for r in rows:
        by.setdefault(r['variant'], []).append(r)
    pts = []
    for v, f in KNOWN.items():
        path = os.path.join(HERE, 'results', 'tasks', 'llama3.1-8b-base', 'litm', f + '.json')
        if v not in by or not os.path.exists(path):
            continue
        d = json.load(open(path))
        rs = by[v]
        pts.append((v, d['metrics']['exact_match'], d['size']['cr'], np.mean([r['cr'] for r in rs]),
                    np.mean([r['kl'] for r in rs]), np.mean([r['dnll'] for r in rs]), np.mean([r['top1'] for r in rs]),
                    np.mean([r['top1'] < 1 for r in rs])))
    print(f"{'variant':36} {'LITM':>6} {'CR task':>7} {'CR here':>7} {'KL':>8} {'dNLL':>8} {'top1':>6} {'miss':>5}")
    for p in sorted(pts, key=lambda p: -p[1]):
        print(f'{p[0]:36} {p[1]:6.1f} {p[2]:7.1f} {p[3]:7.1f} {p[4]:8.4f} {p[5]:8.4f} {p[6]:6.3f} {p[7]:5.2f}')
    acc = np.array([p[1] for p in pts])
    for name, i, sign in (('KL', 4, -1), ('dNLL', 5, -1), ('top1', 6, 1), ('share of prompts with a miss', 7, -1)):
        x = sign * np.array([p[i] for p in pts])
        rho = np.corrcoef(rank(acc), rank(x))[0, 1]
        print(f'Spearman(LITM accuracy, {name}): {rho:+.2f} over {len(pts)} configurations')


if __name__ == '__main__':
    main()
