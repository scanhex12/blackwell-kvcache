"""Per-token decode time recovered from the per-request times of the task runs: a least-squares fit of
seconds = a + b * prompt_tokens + c * steps per (task, method); c is the decode time per token. Requests whose
number of steps barely varies (std < 3) give no estimate. Usage: python decode_from_logs.py results/tasks/llama3.1-8b-base"""
import json, os, sys, glob
import numpy as np
from transformers import AutoTokenizer
R = sys.argv[1]
tok = AutoTokenizer.from_pretrained('unsloth/Meta-Llama-3.1-8B')
rows = []
for task in ('litm', 'ruler_vt', 'gsm8k_cot', 'qasper', 'mmlu_cot'):
    for f in sorted(glob.glob(f'{R}/{task}/*.jsonl')):
        m = os.path.basename(f)[:-6]
        if m in ('prompts', 'xkv_fullsvd'): continue
        S, P, T = [], [], []
        for l in open(f):
            d = json.loads(l); st = d['stats']
            if 'text' not in d: continue
            steps = st.get('steps')
            if steps is None:
                steps = len(tok(d['text'], add_special_tokens=False)['input_ids'])
            S.append(steps); P.append(st['prompt_tokens']); T.append(st['seconds'])
        S, P, T = map(np.array, (S, P, T))
        if len(S) < 20 or S.std() < 3: 
            rows.append((task, m, len(S), None, None, float(np.median(S)), float(np.median(T)))); continue
        X = np.stack([np.ones_like(S), P, S], 1).astype(float)
        coef, *_ = np.linalg.lstsq(X, T, rcond=None)
        rows.append((task, m, len(S), 1e3 * coef[2], coef[0] + coef[1] * np.median(P), float(np.median(S)), float(np.median(T))))
for r in rows:
    print(f'{r[0]:10s} {r[1]:22s} n={r[2]:4d} decode={("%.1f ms/tok" % r[3]) if r[3] is not None else "  n/a":>12s} fixed={("%.1f s" % r[4]) if r[4] is not None else "n/a":>8s} med_steps={r[5]:.0f} med_s={r[6]:.1f}')
