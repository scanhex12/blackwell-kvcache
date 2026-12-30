"""The shared cross-layer bases of KVTC for one model, from the calibration texts of texts.py: bases/<model>/<cal>.pt.

    python calibrate.py --model llama3.1-8b
    python calibrate.py --model qwen3.5-9b-base --cal wiki

For a hybrid model (Qwen3.5) only the full-attention layers have a KV cache, and only they are collected (kvc.prefill).

The keys and values of NCHUNK chunks of 8192 tokens of each calibration domain are kept on the host (RoPE removed
from the keys, the first SINK tokens left out), then the model is freed and each basis is computed on the GPU.
"""
import argparse
import json
import os
import time

import torch

import kvc
import texts

HERE = os.path.dirname(os.path.abspath(__file__))
LENGTH = 8192


def collect(model, chunks, log=None):
    """The rows of the chunks of token ids: {'k': [...], 'v': [...]} of [n, p] fp16 CPU tensors, RoPE removed from the
    keys, the first SINK tokens of each chunk left out."""
    kept = {'k': [], 'v': []}
    c = s = None
    for i, ids in enumerate(chunks):
        if c is None or c.shape[0] < ids.numel():
            c, s = kvc.rotary(model, max(LENGTH, ids.numel()))
        K, V = kvc.prefill(model, ids)
        T = ids.numel()
        kept['k'].append(kvc.flat(kvc.unrope(K.float(), c[:T], s[:T])[:, :, kvc.SINK:]).half().cpu())
        kept['v'].append(kvc.flat(V[:, :, kvc.SINK:].float()).half().cpu())
        del K, V
        torch.cuda.empty_cache()
        if log:
            log(i)
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=sorted(texts.MODELS))
    ap.add_argument('--cal', nargs='+', default=['wiki', 'cxx'], choices=['wiki', 'cxx'])
    args = ap.parse_args()
    out_dir = os.path.join(HERE, 'bases', args.model)
    os.makedirs(out_dir, exist_ok=True)
    todo = [cal for cal in args.cal if not os.path.exists(os.path.join(out_dir, f'{cal}.pt'))]
    if not todo:
        print('bases exist', out_dir)
        return

    t0 = time.time()
    tok, model = texts.load_model(args.model)
    kept = {}
    for cal in todo:
        kept[cal] = collect(model, texts.calibration_chunks(tok, cal, kvc.NCHUNK, LENGTH),
                            lambda i, cal=cal: print(f'{args.model} {cal} chunk {i}', flush=True))
    del model
    torch.cuda.empty_cache()
    t_prefill = time.time() - t0

    for cal in todo:
        res = {}
        info = {}
        for nm in ('k', 'v'):
            t1 = time.time()
            res[nm], energy = kvc.calibrate(kept[cal][nm])
            kept[cal][nm] = None
            torch.cuda.empty_cache()
            info[nm] = dict(energy_kept=energy, rows=int(res[nm]['Vt'].shape[0]), p=int(res[nm]['Vt'].shape[1]), seconds=time.time() - t1)
            print(f'{args.model} {cal} {nm}: {info[nm]}', flush=True)
        torch.save(res, os.path.join(out_dir, f'{cal}.pt'))
        info['prefill_seconds_all_domains'] = t_prefill
        json.dump(info, open(os.path.join(out_dir, f'{cal}.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
