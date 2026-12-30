"""Checks of the output of run_engine.py: the size statistics are consistent, and a near-lossless budget (kvtc:10,
tt:10:0.01:1.0@fsel1 with ng = p) gives the tokens of vanilla: the 40 vanilla tokens are all greedy with the compressed
cache (teacher forcing), their log-likelihood is within LL_TOL, and the first FREE generated tokens are the same. (A
random model is chaotic: once a single token differs, after a hundred tokens or so, the continuations part.)

    python tests/check_stats.py OUT.json [--lossless kvtc:10 tt:10:0.01:1.0]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SINK, W_MIN, C_EVERY, F_SEL, PAGE = 4, 112, 16, 0.05, 16
LL_TOL, FREE = 0.02, 64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--lossless', nargs='*', default=[])
    args = ap.parse_args()
    R = json.load(open(args.out))
    fails = []

    def check(name, ok, detail=''):
        print(f'{"PASS" if ok else "FAIL"} {name} {detail}')
        if not ok:
            fails.append(name)

    van = R['vanilla']['res']
    for meth, r in R.items():
        p, L, H = r['p'], r['L'], r['H']
        assert p == L * H * r['D']
        for x, v in zip(r['res'], van):
            n = x['n']
            for st, kind in ((x['stats'], 'gen'), (x['stats_ll'], 'll')):
                tag = f'{meth} P={n} {kind}'
                if meth == 'vanilla':
                    check(tag, st['bits'] == st['elems'] == 0 and st['compressed_tokens'] == 0)
                    continue
                ct = st['compressed_tokens']
                ok = st['elems'] == 2 * (SINK + ct) * p and st['bits'] > 2 * SINK * p * 16 * (ct > 0) \
                    and 0 < st['gpu_bits'] <= st['bits'] and ct % C_EVERY == 0
                # the exact tail after the last step: W_MIN + 1 .. W_MIN + C_EVERY tokens (fewer before the first
                # compression)
                tail = n + st['steps'] - SINK - ct
                ok &= (W_MIN < tail <= W_MIN + C_EVERY) or (ct == 0 and tail <= W_MIN + C_EVERY)
                d = f'bits={st["bits"]} elems={st["elems"]} cr={16 * st["elems"] / st["bits"]:.2f} compressed={ct}'
                if meth.startswith('tt'):
                    np_ = (n - SINK - W_MIN) // C_EVERY * C_EVERY // PAGE
                    if np_ and (n - SINK - W_MIN) // C_EVERY > 0:
                        k = np_ if meth.endswith('@fsel1') else max(1, int(F_SEL * np_))
                        ok &= st['sel_pages'] == st['steps'] * L * H * k and 0 <= st['hit_pages'] <= st['sel_pages']
                        ok &= st['fetched_bytes'] >= 0 and (st['bits'] > st['gpu_bits'])
                        if meth.split('@')[0].split(':')[3] == '1.0':
                            ok &= st['hit_pages'] == st['sel_pages']      # every page stored
                    d += f' sel={st["sel_pages"]} hit={st["hit_pages"]} fetched={st["fetched_bytes"]:.0f} steps={st["steps"]}'
                check(tag, ok, d)
            if meth in args.lossless:
                free = x['tokens'][:FREE] == v['tokens'][:FREE]
                check(f'{meth} P={n} near-lossless', x['greedy'] and abs(x['ll'] - v['ll']) < LL_TOL and free,
                      f'first {FREE} tokens equal: {free}; {sum(a == b for a, b in zip(x["tokens"], v["tokens"]))}/{len(v["tokens"])} equal; '
                      f'll {x["ll"]:.4f} vs {v["ll"]:.4f}, greedy {x["greedy"]}')
            elif meth != 'vanilla':
                same = sum(a == b for a, b in zip(x['tokens'], v['tokens']))
                print(f'     {meth} P={n}: {same}/{len(v["tokens"])} tokens as vanilla, ll {x["ll"]:.3f} vs {v["ll"]:.3f}')
    print('ALL PASS' if not fails else f'FAILED: {fails}')
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
