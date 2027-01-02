"""Task accuracy with a compressed KV cache, in the protocol of table 2 of KVTC (arXiv 2511.01815, section 4 and
appendix A): results/tasks/<model>/<task>/<method>.json, and the generations of every request in <method>.jsonl, from
which an interrupted run resumes.

    python run_tasks.py --model llama3.1-8b-base --task litm --method kvtc:1.0 [--limit N]

Tasks (as in appendix A of the paper; the base model, no chat template, BOS prepended where the tokenizer adds one:
Llama does, Qwen3.5 has no BOS):
  litm       Lost in the Middle key-value retrieval, 0-shot, 100 keys: the data and the prompt of Liu et al. 2024
             (github.com/nelson-liu/lost-in-the-middle, make_kv_retrieval_data.py and kv_retrieval.prompt), 500
             examples with a fixed seed; up to 64 tokens, cut after the first non-empty line; correct when the gold
             UUID is in the answer, as in their evaluate_kv_responses.py;
  ruler_vt   RULER variable tracking at 8K (the LM Evaluation Harness task `ruler_vt`, 1-shot, 500 samples, 30 tokens);
  ruler_vt_32k  the same at 32K (needs an 80 GB GPU);
  gsm8k_cot  `gsm8k_cot`, 8-shot CoT, up to 1024 tokens;
  qasper     `scrolls_qasper`, 2-shot, up to 128 tokens, F1 (yes/no questions by log-likelihood, as the task does);
  mmlu_cot   `mmlu_flan_cot_fewshot`, 4-shot CoT, up to 256 tokens; --limit is per subject.
Methods: gen.py. The bases: bases/<model>/wiki.pt (WikiText-103 train), the same for every task.
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time
import types
import uuid

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gen      # noqa: E402
import texts    # noqa: E402

TASKS = {
    'litm': dict(kind='litm', max_gen=64),
    'ruler_vt': dict(kind='lm_eval', name='ruler_vt', fewshot=None, max_gen=None, metadata={'max_seq_lengths': [8192]}),
    # long context (an 80 GB GPU): the same task at 32K
    'ruler_vt_32k': dict(kind='lm_eval', name='ruler_vt', fewshot=None, max_gen=None, metadata={'max_seq_lengths': [32768]}),
    'gsm8k_cot': dict(kind='lm_eval', name='gsm8k_cot', fewshot=None, max_gen=1024),
    # The 2-shot prompts of QASPER run to 50K tokens; on a 24 GB GPU the first 200 questions whose prompt has at most
    # MAX_TOKENS tokens (the same set for every method: docs.json, made by `--method dump` without --limit).
    'qasper': dict(kind='lm_eval', name='scrolls_qasper', fewshot=2, max_gen=128, max_tokens=16384, n=200),
    'mmlu_cot': dict(kind='lm_eval', name='mmlu_flan_cot_fewshot', fewshot=None, max_gen=256),
}
SUMS = ('bits', 'gpu_bits', 'elems', 'fetched_bytes', 'sel_pages', 'hit_pages', 'steps', 'prompt_tokens',
        'compressed_tokens', 'seconds')


def squad_shim():
    """`scrolls_qasper` imports transformers.data.metrics.squad_metrics, which transformers 5 no longer has; it uses
    only normalize_answer, the SQuAD normalization."""
    import re
    import string
    m = types.ModuleType('transformers.data.metrics.squad_metrics')

    def normalize_answer(s):
        s = s.lower()
        s = ''.join(ch for ch in s if ch not in set(string.punctuation))
        s = re.sub(r'\b(a|an|the)\b', ' ', s)
        return ' '.join(s.split())
    m.normalize_answer = normalize_answer
    pkg = types.ModuleType('transformers.data.metrics')
    pkg.squad_metrics = m
    sys.modules.setdefault('transformers.data.metrics', pkg)
    sys.modules.setdefault('transformers.data.metrics.squad_metrics', m)


class Runner:
    def __init__(self, eng, tok, path, max_gen, dump=None):
        self.eng, self.tok, self.max_gen = eng, tok, max_gen
        self.path = path
        self.dump = dump
        self.done = {}
        if os.path.exists(path):
            for line in open(path):
                r = json.loads(line)
                self.done[r['key']] = r
        self.f = open(path, 'a')
        self.n = 0
        self.t0 = time.time()

    @staticmethod
    def key(*parts):
        return hashlib.sha1(json.dumps(parts).encode()).hexdigest()

    def encode(self, text):
        return torch.tensor(self.tok(text).input_ids)

    def _put(self, rec):
        self.done[rec['key']] = rec
        self.f.write(json.dumps(rec) + '\n')
        self.f.flush()
        self.n += 1
        if self.n % 10 == 0:
            print(f'{self.n} requests, {time.time() - self.t0:.0f} s', flush=True)

    def generate(self, ctx, until, max_gen, newline_stop=False, doc=None):
        k = self.key('gen', ctx, until, max_gen, newline_stop)
        if self.eng is None:
            if self.dump is not None:
                self.dump.write(json.dumps(dict(key=k, kind='gen', doc=doc, ids=self.encode(ctx).tolist(), until=until,
                                                max_gen=max_gen, newline_stop=newline_stop)) + '\n')
                return ''
            if k not in self.done:
                raise KeyError(f'no generation for request {k} in {self.path}')
        if k not in self.done:
            t0 = time.time()
            text, st = self.eng.generate(self.encode(ctx), max_gen, until, newline_stop)
            st['seconds'] = time.time() - t0
            self._put(dict(key=k, text=text, stats=st))
        return self.done[k]['text']

    def loglikelihood(self, ctx, cont, doc=None):
        k = self.key('ll', ctx, cont)
        if self.eng is None:
            if self.dump is not None:
                self.dump.write(json.dumps(dict(key=k, kind='ll', doc=doc, ids=self.encode(ctx).tolist(),
                                                cont=self.tok(cont, add_special_tokens=False).input_ids)) + '\n')
                return 0.0, False
            if k not in self.done:
                raise KeyError(f'no log-likelihood for request {k} in {self.path}')
        if k not in self.done:
            t0 = time.time()
            cids = self.tok(cont, add_special_tokens=False).input_ids
            ll, greedy, st = self.eng.loglikelihood(self.encode(ctx), cids)
            st['seconds'] = time.time() - t0
            self._put(dict(key=k, ll=ll, greedy=greedy, stats=st))
        r = self.done[k]
        return r['ll'], r['greedy']

    def totals(self, keys):
        tot = {s: 0.0 for s in SUMS}
        for k in keys:
            for s in SUMS:
                tot[s] += self.done[k]['stats'].get(s, 0)
        return tot


def litm_examples(n, num_keys=100, seed=0):
    """make_kv_retrieval_data.py of Liu et al. with a seeded generator, and their kv_retrieval.prompt."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        kv = {}
        while len(kv) != num_keys:
            kv[str(uuid.UUID(int=rng.getrandbits(128), version=4))] = str(uuid.UUID(int=rng.getrandbits(128), version=4))
        items = list(kv.items())
        key, value = rng.choice(items)
        rec = ''
        for i, (a, b) in enumerate(items):
            rec += ('{' if i == 0 else ' ') + f'"{a}": "{b}"' + (',\n' if i != len(items) - 1 else '}')
        prompt = ('Extract the value corresponding to the specified key in the JSON object below.\n\n'
                  f'JSON data:\n{rec}\n\nKey: "{key}"\nCorresponding value:')
        out.append((prompt, value, items.index((key, value))))
    return out


def run_litm(runner, limit):
    ex = litm_examples(500)[:limit or None]
    keys, correct = [], 0
    by_pos = {}
    for prompt, value, pos in ex:
        text = runner.generate(prompt, [], TASKS['litm']['max_gen'], newline_stop=True)
        keys.append(Runner.key('gen', prompt, [], TASKS['litm']['max_gen'], True))
        ok = value.lower() in text.lower()
        correct += ok
        b = pos * 5 // 100
        by_pos.setdefault(b, []).append(ok)
    metrics = {'exact_match': 100.0 * correct / len(ex),
               'by_gold_position_quintile': {str(b): 100.0 * sum(v) / len(v) for b, v in sorted(by_pos.items())}}
    return metrics, keys


def run_lm_eval(runner, spec, limit, model_name):
    squad_shim()
    from lm_eval import simple_evaluate
    from lm_eval.api.model import LM
    from lm_eval.tasks import TaskManager, get_task_dict

    keys = []

    class Wrapped(LM):
        def generate_until(self, requests, disable_tqdm=False):
            res = []
            for r in requests:
                ctx, gk = r.args
                until = gk.get('until', [])
                until = [until] if isinstance(until, str) else list(until)
                mx = spec['max_gen'] or gk.get('max_gen_toks', 256)
                res.append(runner.generate(ctx, until, mx, doc=r.doc_id))
                keys.append(Runner.key('gen', ctx, until, mx, False))
            return res

        def loglikelihood(self, requests, disable_tqdm=False):
            res = []
            for r in requests:
                ctx, cont = r.args
                res.append(runner.loglikelihood(ctx, cont, doc=r.doc_id))
                keys.append(Runner.key('ll', ctx, cont))
            return res

        def loglikelihood_rolling(self, requests, disable_tqdm=False):
            raise NotImplementedError

    md = dict(spec.get('metadata', {}))
    md['tokenizer'] = texts.MODELS[model_name]
    tm = TaskManager(metadata=md)
    tasks = get_task_dict([spec['name']], tm)
    if spec['name'].startswith('scrolls_'):
        # lm-eval 0.4.13 formats the few-shot examples with doc_to_text(doc, template) and doc_to_target(doc, template),
        # which the SCROLLS tasks define with the document only; their templates are None there.
        # The few-shot examples of a question are drawn with a generator seeded by its id, so that they do not depend
        # on which other questions are evaluated (lm-eval draws them from one generator in the order of evaluation).
        import zlib as _z
        for t in tasks.values():
            for name in ('doc_to_text', 'doc_to_target'):
                f = getattr(t, name)
                setattr(t, name, lambda doc, *a, _f=f: _f(doc))
            fc = t.fewshot_context

            def seeded(doc, *a, _fc=fc, _t=t, **kw):
                _t.sampler.rnd.seed(1234 + _z.crc32(str(doc['id']).encode()))
                return _fc(doc, *a, **kw)
            t.fewshot_context = seeded
    samples = None
    docs_path = os.path.join(os.path.dirname(runner.path), 'docs.json')
    have_docs = spec.get('max_tokens') and os.path.exists(docs_path)
    if have_docs:
        docs = json.load(open(docs_path))
        samples = {spec['name']: docs[:limit] if limit else docs}
        limit = 0
    # a group (MMLU) goes by its name: the task manager takes Task objects but not the dict of a group
    task_arg = list(tasks.values()) if spec['name'].startswith('scrolls_') else [spec['name']]
    out = simple_evaluate(model=Wrapped(), tasks=task_arg, num_fewshot=spec['fewshot'],
                          limit=limit or None, samples=samples, task_manager=tm, log_samples=False, bootstrap_iters=0,
                          metadata=md)
    if spec.get('max_tokens') and not have_docs:
        assert runner.dump is not None, f'make {docs_path} first: --method dump without --limit'
        runner.dump.flush()
        longest = {}
        for line in open(runner.dump.name):
            r = json.loads(line)
            longest[r['doc']] = max(longest.get(r['doc'], 0), len(r['ids']))
        docs = [d for d in sorted(longest) if longest[d] <= spec['max_tokens']][:spec['n']]
        json.dump(docs, open(docs_path, 'w'))
        print(f'{len(docs)} of {len(longest)} documents with at most {spec["max_tokens"]} tokens: {docs_path}; '
              'dump again for their requests')
    res = out['results']
    metrics = res.get(spec['name']) or res
    return json.loads(json.dumps(metrics, default=str)), keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='llama3.1-8b-base', choices=sorted(texts.MODELS))
    ap.add_argument('--task', required=True, choices=sorted(TASKS))
    ap.add_argument('--method', required=True, help='vanilla | kvtc:<b> | kvtc2:<b>:<eps>:<S>[:snap<w>.<k>][:p<page>] (all on the GPU) | tt:<b>:<eps>:<S> (refinements in host memory)')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--cal', default='wiki')
    args = ap.parse_args()
    spec = TASKS[args.task]
    d = os.path.join(HERE, 'results', 'tasks', args.model, args.task)
    os.makedirs(d, exist_ok=True)
    tag = args.method.replace(':', '_')

    if args.method == 'dump' or args.method.startswith('replay:'):
        # dump: the requests of the task to prompts.jsonl, for the baselines that run in their own environments
        # (baselines/); replay:<name>: score the generations of <name>.jsonl that such a baseline wrote.
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(texts.MODELS[args.model])
        m = dict(kind=args.method)
        dump = open(os.path.join(d, 'prompts.jsonl'), 'w') if args.method == 'dump' else None
        name = 'dump' if dump else args.method.split(':', 1)[1]
        tag = name
        runner = Runner(None, tok, os.path.join(d, f'{name}.jsonl'), spec.get('max_gen'), dump)
    else:
        tok, model = texts.load_model(args.model)
        m = gen.parse_method(args.method)
        Z = None if m['kind'] == 'vanilla' else torch.load(os.path.join(HERE, 'bases', args.model, f'{args.cal}.pt'))
        eng = gen.Engine(model, tok, m, Z, ng=texts.NG.get(args.model))
        del Z
        runner = Runner(eng, tok, os.path.join(d, f'{tag}.jsonl'), spec.get('max_gen'))
    t0 = time.time()
    if spec['kind'] == 'litm':
        metrics, keys = run_litm(runner, args.limit)
    else:
        metrics, keys = run_lm_eval(runner, spec, args.limit, args.model)
    if args.method == 'dump':
        runner.dump.close()
        os.remove(runner.path) if os.path.exists(runner.path) and not os.path.getsize(runner.path) else None
        print(f'{len(set(keys))} requests in {os.path.join(d, "prompts.jsonl")}')
        return
    tot = runner.totals(set(keys))
    size = {}
    if tot['elems']:
        size = dict(bpe=tot['bits'] / tot['elems'], gpu_bpe=tot['gpu_bits'] / tot['elems'],
                    cr=16 * tot['elems'] / tot['bits'], gpu_cr=16 * tot['elems'] / tot['gpu_bits'])
    if tot['sel_pages']:
        size.update(hit=tot['hit_pages'] / tot['sel_pages'])
    if tot['sel_pages'] or tot['fetched_bytes']:
        # the two-tier cache, and baselines that fetch from host memory (ShadowKV)
        size.update(fetched_kb_per_step=tot['fetched_bytes'] / tot['steps'] / 1024)
    res = dict(model=args.model, repo=texts.MODELS[args.model], task=args.task, method=args.method, params=m,
               limit=args.limit, requests=len(set(keys)), metrics=metrics, size=size, totals=tot,
               seconds=time.time() - t0, protocol=dict(sink=4, window='112..127', every=gen.C_EVERY, f_sel=gen.F_SEL,
                                                         calibration=args.cal))
    json.dump(res, open(os.path.join(d, f'{tag}.json'), 'w'), indent=1)
    print(json.dumps(dict(task=args.task, method=args.method, metrics=metrics, size=size)), flush=True)


if __name__ == '__main__':
    main()
