"""The shared basis of a tiny model from random token chunks: WORK/bases/<kind>.pt.

    python tests/make_basis.py <kind> [--tree TREE] [--out PATH]

With this tree, the collection is calibrate.collect; with another tree (the original code, which has no collect),
the loop of its calibrate.main, copied here verbatim.
"""
import argparse
import inspect
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kind')
    ap.add_argument('--tree', default=common.TREE)
    ap.add_argument('--out')
    ap.add_argument('--chunks', type=int, default=8)
    ap.add_argument('--length', type=int, default=512)
    args = ap.parse_args()
    gen, kvc = common.setup(args.tree)
    import torch
    import calibrate
    tok, model = common.tiny_model(args.kind)
    chunks = [common.random_ids(tok, args.length, 1000 + i) for i in range(args.chunks)]
    if hasattr(calibrate, 'collect'):
        kept = calibrate.collect(model, chunks)
    else:
        assert 'kvc.rotary(model, LENGTH)' in inspect.getsource(calibrate.main)
        c, s = kvc.rotary(model, args.length)
        kept = {'k': [], 'v': []}
        for ids in chunks:
            K, V = kvc.prefill(model, ids)
            kept['k'].append(kvc.flat(kvc.unrope(K.float(), c, s)[:, :, kvc.SINK:]).half().cpu())
            kept['v'].append(kvc.flat(V[:, :, kvc.SINK:].float()).half().cpu())
    kvc.NKEEP = 2
    res, info = {}, {}
    for nm in ('k', 'v'):
        res[nm], info[nm] = kvc.calibrate(kept[nm])
    out = args.out or os.path.join(common.WORK, 'bases', f'{args.kind}.pt')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(res, out)
    print(dict(out=out, p=int(res['k']['Vt'].shape[1]), rows=int(res['k']['Vt'].shape[0]), energy=info))


if __name__ == '__main__':
    main()
