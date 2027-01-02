"""Idea 6 against the binary choice at the same compression: the curves KL(CR) of sel_bench.py --wf and --tiers.

python wf_compare.py results/selbench/<model>/wf1.jsonl [--geo]

Every curve is the mean over the tasks (every task of the same weight) of the mean over its prompts. A point of a
level set is compared with the binary curve (the refinement of the top S of the pages by the same selector, one step)
interpolated in log-log: the ratio of KL at the same CR and the ratio of CR at the same KL. The intervals: a bootstrap
of the prompts within every task."""
import json
import sys
from collections import defaultdict

import numpy as np

GEO = '--geo' in sys.argv      # the geometric mean of KL over the prompts (robust to single prompts)


def curves(rows):
    """{curve: [(x, task, key, cr, kl)]} with x the fraction of the curve point."""
    out = defaultdict(list)
    for r in rows:
        v = r['variant']
        if v.startswith('wf:'):
            _, bud, spec, wt, f = v.split('|')[0].split(':')
            out[f'wf {spec} {wt}'].append((float(f), r['task'], r['key'], r['cr'], r['kl']))
        elif v.startswith('tier:'):
            out[f'tier {r["tier"]}'].append((r['S'], r['task'], r['key'], r['cr'], r['kl']))
        elif r.get('selector') not in ('none', 'all') and v.startswith('kvtc2:'):
            out['binary'].append((r['S'], r['task'], r['key'], r['cr'], r['kl']))
    return out


def mean_curve(pts, pick):
    """[(x, mean cr, mean kl)] over the prompts of pick {task: [keys]} (with repetitions)."""
    by = defaultdict(dict)
    for x, t, k, cr, kl in pts:
        by[x][(t, k)] = (cr, kl)
    res = []
    for x in sorted(by):
        crs, kls = [], []
        for t, keys in pick.items():
            v = [by[x][(t, k)] for k in keys if (t, k) in by[x]]
            crs.append(np.mean([a for a, _ in v]))
            kls.append(np.exp(np.mean([np.log(max(b, 1e-6)) for _, b in v])) if GEO else np.mean([b for _, b in v]))
        res.append((x, np.mean(crs), np.mean(kls)))
    return res


def interp(xs, ys, x):
    """log-log interpolation (linear extrapolation at the ends); xs increasing."""
    lx, ly = np.log(xs), np.log(np.maximum(ys, 1e-9))
    i = int(np.clip(np.searchsorted(lx, np.log(x)) - 1, 0, len(lx) - 2))
    t = (np.log(x) - lx[i]) / (lx[i + 1] - lx[i])
    return float(np.exp(ly[i] + t * (ly[i + 1] - ly[i])))


def compare(cv, pick):
    b = sorted(mean_curve(cv['binary'], pick), key=lambda p: p[1])
    bcr, bkl = [p[1] for p in b], [p[2] for p in b]
    # KL falls with 1/CR: as functions of CR increasing, KL increasing
    out = {}
    for name, pts in cv.items():
        if name == 'binary':
            continue
        for x, cr, kl in mean_curve(pts, pick):
            kl_b = interp(bcr, bkl, cr)
            # the CR of the binary curve at this KL: invert (KL increasing in CR)
            bk = sorted(zip(bkl, bcr))
            cr_b = interp([k for k, _ in bk], [c for _, c in bk], max(kl, 1e-9))
            out[(name, x)] = (cr, kl, kl / kl_b, cr / cr_b)
    return b, out


def main():
    rows = [json.loads(l) for l in open(sys.argv[1])]
    print('KL: ' + ('the geometric mean over the prompts' if GEO else 'the mean over the prompts'))
    cv = curves(rows)
    tasks = defaultdict(list)
    for r in rows:
        if r['key'] not in tasks[r['task']]:
            tasks[r['task']].append(r['key'])
    b, res = compare(cv, tasks)
    rng = np.random.default_rng(0)
    boot = defaultdict(list)
    for _ in range(300):
        pick = {t: list(rng.choice(k, len(k))) for t, k in tasks.items()}
        _, o = compare(cv, pick)
        for key, v in o.items():
            boot[key].append(v[2:])
    print('tasks: ' + ', '.join(f'{t} {len(k)}' for t, k in sorted(tasks.items())))
    print('\nbinary (the top S of the pages, one step):')
    for x, cr, kl in b:
        print(f'  S={x:<5} CR {cr:6.1f}  KL {kl:.5f}')
    print(f'\n{"curve":28s} {"f":>5} {"CR":>6} {"KL":>8}  {"KL / binary at same CR":>26}  {"CR / binary at same KL":>26}')
    for (name, x), (cr, kl, rk, rc) in sorted(res.items()):
        bb = np.array(boot[(name, x)])
        lo, hi = np.percentile(bb, [2.5, 97.5], axis=0)
        print(f'{name:28s} {x:5} {cr:6.1f} {kl:8.5f}  {rk:6.2f} [{lo[0]:5.2f}, {hi[0]:5.2f}]        '
              f'{rc:6.2f} [{lo[1]:5.2f}, {hi[1]:5.2f}]')


if __name__ == '__main__':
    main()
