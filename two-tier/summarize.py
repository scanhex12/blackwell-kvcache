"""results/*.jsonl -> results/summary.md: per model and method the mean over sequences of the bits per element (stored,
on the GPU), dNLL, and for the two-tier cache the hit rate and the bytes fetched per block of decoding."""
import collections
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def label(r):
    p = r['params']
    if r['method'] == 'kvtc':
        return f"KVTC {p['budget']}"
    if r['method'] == 'base':
        return f"base {p['budget']} only"
    return f"base {p['base']}, eps {p['eps']}, S {int(round(p['S'] * 100))}%"


def mean(xs):
    return sum(xs) / len(xs)


def main():
    lines = ['# Results {#results}', '',
             'Mean over sequences. Stored and on the GPU: measured bits per element, with the side data. dNLL: mean NLL of '
             'the 512 continuation tokens with the compressed prefix cache minus with the exact one; top10: over the 10% '
             'of tokens that depend on the prefix the most. Hit: the share of the selected pages that are stored. Fetched: '
             'new compressed refinement bytes per block of 8 tokens, K and V of all layers.', '']
    for path in sorted(glob.glob(os.path.join(HERE, 'results', '*.jsonl'))):
        rows = [json.loads(l) for l in open(path)]
        if not rows:
            continue
        model = rows[0]['model']
        by = collections.defaultdict(list)
        for r in rows:
            by[label(r)].append(r)
        seqs = sorted({(r['domain'], r['sample']) for r in rows})
        doms = collections.Counter(d for d, _ in seqs)
        lines += [f'## {model} {{#{model.replace(".", "")}}}', '',
                  'Sequences: ' + ', '.join(f'{d} {k}' for d, k in sorted(doms.items())), '',
                  '| Method | Stored, bits/elem | On the GPU, bits/elem | dNLL all | dNLL top10 | Hit | Fetched, KB per block |',
                  '|---|---|---|---|---|---|---|']
        for name, rs in sorted(by.items(), key=lambda kv: mean([r['store_bpe'] for r in kv[1]])):
            two = rs[0]['method'] == 'two_tier'
            lines.append(f"| {name} | {mean([r['store_bpe'] for r in rs]):.3f} | "
                         f"{'—' if rs[0]['method'] == 'kvtc' else format(mean([r['gpu_bpe'] for r in rs]), '.3f')} | "
                         f"{mean([r['dnll']['all'] for r in rs]):+.4f} | {mean([r['dnll']['top10'] for r in rs]):.3f} | "
                         f"{format(mean([r['hit'] for r in rs]), '.0%') if two else '—'} | "
                         f"{format(mean([r['new_kb_per_block'] for r in rs]), '.0f') if two else '—'} |")
        lines.append('')
    open(os.path.join(HERE, 'results', 'summary.md'), 'w').write('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
