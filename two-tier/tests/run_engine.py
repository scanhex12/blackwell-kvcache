"""Greedy generations and log-likelihoods of gen.Engine of a tree on a tiny model, for every method, as JSON:

    python tests/run_engine.py <kind> --tree TREE --dtype fp32|fp16|bf16 --basis PATH --out OUT.json

The output (tokens, texts, size statistics) of two trees on the same model and basis must be identical when they
behave the same (the Llama regression).
"""
import argparse
import inspect
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

# <method>@fsel1: with gen.F_SEL = 1 (every page selected at every step: with eps 0.01 the prompt is near exact)
METHODS = ['vanilla', 'kvtc:1.0', 'kvtc:0.25', 'kvtc:10', 'tt:0.5:1.0:0.3', 'tt:0.25:1.0:0.1', 'tt:0.2:1.5:0.05',
           'tt:10:0.01:1.0', 'tt:10:0.01:1.0@fsel1']
PROMPTS = [(600, 1), (300, 2), (100, 3)]     # (tokens, seed): two-tier prompt; short (m = 1); too short for the prompt
MAX_NEW = 160


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kind')
    ap.add_argument('--tree', default=common.TREE)
    ap.add_argument('--dtype', default='fp32')
    ap.add_argument('--basis', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--chunk', type=int, default=256, help='gen.PREFILL_CHUNK')
    ap.add_argument('--methods', nargs='+', default=METHODS)
    ap.add_argument('--ng', type=int, default=0, help='Engine(ng=...) where the tree supports it')
    ap.add_argument('--write-fp16', action='store_true',
                    help='the reconstruction written to the cache through fp16, as the original code did for any dtype')
    args = ap.parse_args()
    gen, kvc = common.setup(args.tree)
    import torch
    torch.set_num_threads(8)
    dt = dict(fp32=torch.float32, fp16=torch.float16, bf16=torch.bfloat16)[args.dtype]
    tok, model = common.tiny_model(args.kind, dt)
    gen.PREFILL_CHUNK = args.chunk
    Z = torch.load(args.basis)
    rt = common.RecTok(tok)
    out = {}
    assert args.methods[0] == 'vanilla'
    van = {}
    f_sel = gen.F_SEL
    for name in args.methods:
        meth, _, opt = name.partition('@')
        gen.F_SEL = 1.0 if opt == 'fsel1' else f_sel
        kw = {}
        if args.ng and 'ng' in inspect.signature(gen.Engine.__init__).parameters:
            kw['ng'] = args.ng
        eng = gen.Engine(model, rt, meth, None if meth == 'vanilla' else Z, **kw)
        if args.write_fp16:
            eng.dt = torch.float16
        res = []
        for n, seed in PROMPTS:
            ids = common.random_ids(tok, n, seed)
            torch.manual_seed(0)
            text, st = eng.generate(ids, MAX_NEW)
            toks = rt.last
            van.setdefault(n, toks)
            torch.manual_seed(0)
            cont = van[n][:40]      # the log-likelihood of the vanilla continuation
            ll, greedy, st_ll = eng.loglikelihood(ids, cont)
            res.append(dict(n=n, tokens=toks, text=text, stats=st, ll=ll, greedy=greedy, stats_ll=st_ll))
        out[name] = dict(p=eng.p, L=eng.L, H=eng.H, D=eng.D, res=res)
        print(name, [len(r['tokens']) for r in res], [r['stats']['bits'] for r in res], flush=True)
    json.dump(out, open(args.out, 'w'), indent=0)


if __name__ == '__main__':
    main()
