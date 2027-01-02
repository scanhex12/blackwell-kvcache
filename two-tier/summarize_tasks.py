"""results/tasks/summary.md: a table per model of the task scores of every method next to its compression ratio.

CR (as in KVTC): 16 bits over the measured bits per element of the sinks and the compressed tokens (the exact tail of
112..127 tokens is counted in neither); for the two-tier cache CR is of all it stores, and "GPU CR" of what stays on
the GPU. The scores of KVTC's table 2 (Llama 3.1 8B) are listed for reference where they exist.
"""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = ['litm', 'ruler_vt', 'ruler_vt_32k', 'gsm8k_cot', 'qasper', 'mmlu_cot']
NAMES = {'litm': 'LITM', 'ruler_vt': 'RULER-VT 8K', 'ruler_vt_32k': 'RULER-VT 32K', 'gsm8k_cot': 'GSM8K', 'qasper': 'QASPER', 'mmlu_cot': 'MMLU'}
# KVTC (arXiv 2511.01815), table 2, Llama 3.1 8B: GSM8K, MMLU, QASPER, LITM, RULER-VT
PAPER = {
    'vanilla': dict(gsm8k_cot=56.8, mmlu_cot=60.5, qasper=40.4, litm=99.4, ruler_vt=99.8),
    'kvtc16x': dict(gsm8k_cot=56.9, mmlu_cot=60.1, qasper=40.7, litm=99.3, ruler_vt=99.1),
    'kvtc64x': dict(gsm8k_cot=57.2, mmlu_cot=60.7, qasper=37.8, litm=90.2, ruler_vt=95.9),
}


def score(task, m):
    """The main score of a task in percent."""
    def first(*keys):
        for k in keys:
            if k in m and isinstance(m[k], (int, float)):
                return m[k]
        return None
    if task == 'litm':
        v = m.get('exact_match')
        return v
    if task in ('ruler_vt', 'ruler_vt_32k'):
        n = '32768' if task == 'ruler_vt_32k' else '8192'
        v = first(n + ',none', n)
        return None if v is None else 100 * v
    if task == 'gsm8k_cot':
        v = first('exact_match,strict-match', 'exact_match,flexible-extract')
        return None if v is None else 100 * v
    if task == 'qasper':
        v = first('f1,none', 'f1')
        return None if v is None else (v if v > 1 else 100 * v)
    if task == 'mmlu_cot':
        v = first('exact_match,get-answer', 'exact_match,strict-match', 'exact_match,none')
        if v is None:
            vals = [x for k, x in m.items() if k.startswith('exact_match') and isinstance(x, (int, float))]
            v = vals[0] if vals else None
        return None if v is None else 100 * v
    return None


def label(method):
    if method == 'vanilla':
        return 'vanilla (fp16)'
    f = method.split(':')
    if f[0] == 'kvtc':
        return f'KVTC {f[1]} (ours, reimpl.)'
    if f[0] == 'tt':
        return f'two-tier base {f[1]}, eps {f[2]}, S {float(f[3]):.0%}'
    if f[0] == 'kvtc2':
        extra = ''.join(', SnapKV ' + x[4:].replace('.', '/') if x.startswith('snap') else f', page {x[1:]}'
                        for x in f[4:])
        return f'KVTC-2 (all on GPU) base {f[1]}, eps {f[2]}, S {float(f[3]):.0%}{extra}'
    if method == 'replay:kivi2':
        return 'KIVI 2-bit (official code)'
    if method == 'replay:xkv':
        return 'xKV-4, ranks 512/768 (official code)'
    if method == 'replay:shadowkv':
        return 'ShadowKV (official code)'
    if method == 'replay:shadowkv_gpu':
        return 'ShadowKV, GPU-only class (official code)'
    return method


def main():
    out = ['# Task results {#task-results}', '', __doc__.strip(), '']
    for mdir in sorted(glob.glob(os.path.join(HERE, 'results', 'tasks', '*'))):
        if not os.path.isdir(mdir):
            continue
        model = os.path.basename(mdir)
        rows = {}
        for f in glob.glob(os.path.join(mdir, '*', '*.json')):
            if os.path.basename(f) == 'docs.json':
                continue
            r = json.load(open(f))
            rows.setdefault(r['method'], {})[r['task']] = r
        if not rows:
            continue
        anchor = model.replace('.', '').replace('_', '-')
        out += [f'## {model} {{#{anchor}}}', '']
        head = ['Method'] + [f'{NAMES[t]}' for t in TASKS] + ['CR', 'GPU CR', 'Hit', 'Fetched, KB per token']
        out += ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]

        def key(m):
            order = {'vanilla': 0, 'kvtc': 1, 'kvtc2': 2, 'tt': 3, 'replay': 4}
            return order.get(m.split(':')[0], 9), m
        for method in sorted(rows, key=key):
            rs = rows[method]
            cells = [label(method)]
            crs, gcrs, hits, fet = [], [], [], []
            for t in TASKS:
                r = rs.get(t)
                if r is None:
                    cells.append('')
                    continue
                v = score(t, r['metrics'])
                cells.append('' if v is None else f'{v:.1f} (n={r["requests"]})')
                sz = r.get('size', {})
                if 'cr' in sz:
                    crs.append(f"{sz['cr']:.1f}")
                    gcrs.append(f"{sz['gpu_cr']:.1f}")
                if 'hit' in sz:
                    hits.append(f"{sz['hit']:.0%}")
                if 'fetched_kb_per_step' in sz:
                    fet.append(f"{sz['fetched_kb_per_step']:.0f}")
            cells += ['/'.join(crs), '/'.join(gcrs) if gcrs != crs else '', '/'.join(hits), '/'.join(fet)]
            out.append('| ' + ' | '.join(cells) + ' |')
        out += ['', 'Several numbers in a cell: per task, in the order of the columns. KVTC, table 2, Llama 3.1 8B:', '',
                '| | ' + ' | '.join(NAMES[t] for t in TASKS) + ' |', '|' + '---|' * (len(TASKS) + 1)]
        for k, v in PAPER.items():
            out.append(f'| {k} | ' + ' | '.join(str(v.get(t, '')) for t in TASKS) + ' |')
        out.append('')
    path = os.path.join(HERE, 'results', 'tasks', 'summary.md')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, 'w').write('\n'.join(out) + '\n')
    print(path)


if __name__ == '__main__':
    main()
