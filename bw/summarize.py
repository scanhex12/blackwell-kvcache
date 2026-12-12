"""results/*.json -> results/summary.md"""
import os, sys, json

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')


def load(name, base=RES):
    p = os.path.join(base, f'{name}.json')
    return json.load(open(p)) if os.path.exists(p) else {}


def f(x, nd=3):
    if isinstance(x, bool) or x is None:
        return str(x)
    if isinstance(x, float):
        return f'{x:.{nd}f}'
    return str(x)


def table(head, rows):
    out = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    out += ['| ' + ' | '.join(f(c) for c in r) + ' |' for r in rows]
    return '\n'.join(out) + '\n'


def parse(run):
    """mode[:engine[:S[:F]]] -> (mode, S, F)"""
    p = run.split(':')
    return p[0], (float(p[2]) if len(p) > 2 else None), (float(p[3]) if len(p) > 3 else 0.05)


def ref_of(ref, s, run):
    """The local reference of a run: the same key, else the same mode, S and F with another engine (the quality does
    not depend on the engine)."""
    if f'{s}/{run}' in ref:
        return ref[f'{s}/{run}']
    m, S, F = parse(run)
    for k, v in ref.items():
        if k.startswith(s + '/') and isinstance(v, dict) and parse(k.split('/', 1)[1]) == (m, S, F):
            return v
    return {}


def main():
    pf, bn, e2 = load('preflight'), load('bench'), load('e2e')
    ref = load('local_ref', os.path.join(HERE, 'data'))
    L = ['# Blackwell run\n']
    errors = []
    for nm, d in (('preflight', pf), ('bench', bn), ('e2e', e2)):
        for k, v in d.items():
            if isinstance(v, dict) and 'error' in v:
                errors.append((nm, k, v['error']))

    info = pf.get('info', {})
    L.append('## Device {#device}\n')
    for k in ('name', 'cc', 'sms', 'mem_gb', 'driver', 'torch', 'de_algos', 'de_max_len', 'host_numa_id',
              'capable_torch_alloc', 'capable_cuMemAlloc', 'capable_host_numa_hw1', 'capable_host_numa_hw0',
              'libcuda_has_cuMemBatchDecompressAsync', 'cc_compiler'):
        if k in info:
            L.append(f'- {k}: {info[k]}')
    L.append('')
    L.append('## Checks {#checks}\n')
    rows = []
    for k, v in pf.items():
        if isinstance(v, dict) and ('ok' in v or 'error' in v):
            rows.append([k, v.get('ok', False), v.get('bad', ''), v.get('act_bytes_bad', ''), v.get('error', '')[:120]])
    L.append(table(['check', 'ok', 'bad chunks', 'bad sizes', 'error'], rows))
    for k in ('de_ok', 'de_dev_ok', 'de_deflate_format', 'kernel_ok'):
        L.append(f'- {k}: {pf.get(k)}')
    L.append('')

    L.append('## Page batches: latency of one batch of P random page chunks {#pages}\n')
    for key in sorted({k.split('/')[0] for k in bn if k.startswith('pages:')}):
        st = bn.get(f'{key}/store', {})
        L.append(f'### {key} {{#{key.replace(":", "-").replace("_", "-")}}}\n')
        if st:
            L.append(f"{st.get('chunks')} chunks, raw {f(st.get('raw_mb'), 1)} MB, compressed {f(st.get('comp_mb'), 1)} MB\n")
        Ps = ['1', '8', '32', '100', '175', '400', '1000', '2800', '10000', str(st.get('chunks', ''))]
        rows = []
        for k, v in bn.items():
            if k.startswith(key + '/') and k != f'{key}/store' and isinstance(v, dict) and 'error' not in v:
                rows.append([k.split('/')[1], v.get('correct')] + [v[P]['ms'] if P in v else '' for P in Ps] +
                            [v[Ps[-1]]['comp_gbs'] if Ps[-1] in v else ''])
        L.append(table(['engine', 'correct'] + [f'P={P} ms' for P in Ps] + ['all: GB/s compressed'], rows))

    L.append('## One decode step, lag1 pattern: 28 calls of P pages {#token}\n')
    rows = []
    for k, v in bn.items():
        if k.startswith('token:') and isinstance(v, dict) and 'error' not in v:
            for P, r in v.items():
                rows.append([k.split('/')[1], P, r['pages'], r['comp_kb'], r['ms'], r['submit_ms']])
    L.append(table(['engine', 'P per layer', 'pages', 'compressed KB', 'ms (until done)', 'host submit ms'], rows))

    L.append('## Resume: packed base codes of one sequence in 64 KiB chunks {#resume}\n')
    rows = []
    for k, v in bn.items():
        if k.startswith('resume:') and not k.endswith('/store') and isinstance(v, dict) and 'error' not in v and 'ms' in v:
            st = bn.get(k.split('/')[0] + '/store', {})
            rows.append([k, st.get('comp_mb', ''), v['ms'], v.get('comp_gbs', ''), v.get('raw_gbs', '')])
    L.append(table(['codec/engine', 'compressed MB', 'ms', 'GB/s compressed', 'GB/s raw'], rows))
    if 'resume/gemm_reconstruct' in bn and 'ms_k_and_v' in bn['resume/gemm_reconstruct']:
        L.append(f"- reconstruction GEMM (K and V): {f(bn['resume/gemm_reconstruct']['ms_k_and_v'])} ms\n")
    cp = bn.get('copy/h2d_pinned', {})
    if cp:
        L.append('- host to device copy from pinned memory: ' + ', '.join(f"{k} MB {f(v['ms'])} ms ({f(v['gbs'], 1)} GB/s)" for k, v in cp.items()) + '\n')

    L.append('## Contention: decode-like step with d MB of chunks decompressed per step on a side stream {#contention}\n')
    stp = bn.get('contention/step', {})
    if stp:
        L.append(f"step alone: {f(stp.get('ms'))} ms (batch {stp.get('batch')}, context {stp.get('ctx')})\n")
    rows = []
    for k, v in bn.items():
        if k.startswith('contention/') and k != 'contention/step' and isinstance(v, dict) and 'error' not in v:
            for d, r in v.items():
                rows.append([k.split('/')[1], d, r['comp_mb'], r['dec_ms'], r['both_ms'], r['slowdown']])
    L.append(table(['engine', 'd MB', 'compressed MB', 'decompress alone ms', 'together ms', 'step slowdown'], rows))

    L.append('## End-to-end decode, Qwen2.5-7B-Instruct, 8K prefix, 511 teacher-forced tokens {#e2e}\n')
    L.append('Bits per element over the K and V elements of the middle tokens: `gpu` the base resident on the GPU, '
             '`host` the stored refinement pages (compressed), `total` both, `gpu end` the base plus the unpacked codes '
             'of the pages applied by the end of the run. S: stored fraction of the pages, F: fetched fraction per '
             'kv head, layer and step.\n')
    rows = []
    samples = sorted({k.split('/')[0] for k in e2 if '/' in k and not k.startswith('config')})
    for s in samples:
        base = e2.get(f'{s}/base', {}).get('step_ms_median')
        for k, v in e2.items():
            if not k.startswith(s + '/') or k.endswith('/store') or not isinstance(v, dict) or 'error' in v:
                continue
            run = k.split('/', 1)[1]
            rows.append([s, run, v.get('S', ''), v.get('F', ''), v.get('dnll', ''), ref_of(ref, s, run).get('dnll', ''),
                         v.get('step_ms_median'), (v['step_ms_median'] - base) if base and 'step_ms_median' in v else '',
                         v.get('bpe_gpu', ''), v.get('bpe_host', ''), v.get('bpe_total', ''), v.get('bpe_gpu_end', ''),
                         v.get('hit', ''), v.get('fetched_pages_per_token', ''), v.get('fetched_comp_kb_per_token', '')])
    L.append(table(['sample', 'run', 'S', 'F', 'dNLL', 'dNLL local reference', 'step ms (median)', 'vs base ms',
                    'bpe gpu', 'bpe host', 'bpe total', 'bpe gpu end', 'hit', 'pages fetched / token',
                    'compressed KB / token'], rows))

    L.append('## Curve: bits per element, dNLL and step time {#curve}\n')
    L.append('Per sample, sorted by the total bits per element. `base_only:<budget>` is the base alone at a larger '
             'budget, measured on the preparing machine (`dNLL` from the local reference; its decode step is the one '
             'of `base`). The two-tier points are this run, every engine.\n')
    csv = ['sample,kind,run,S,F,bpe_gpu,bpe_host,bpe_total,bpe_gpu_end,dnll,step_ms_median,source']
    for s in samples:
        base = e2.get(f'{s}/base', {}).get('step_ms_median')
        pts = []
        for k, v in e2.items():
            if k.startswith(s + '/') and isinstance(v, dict) and 'bpe_total' in v and 'error' not in v:
                run = k.split('/', 1)[1]
                if run.split(':')[0] in ('exact', 'base', 'tok', 'lag1'):
                    kind = run.split(':')[0] if ':' in run else run
                    pts.append((v['bpe_total'], kind, run, v, 'this run'))
        for k, v in ref.items():
            if k.startswith(s + '/base_only:') and isinstance(v, dict):
                pts.append((v['bpe_total'], 'base_only', k.split('/', 1)[1], dict(v, step_ms_median=base), 'local'))
        pts.sort(key=lambda x: (x[0], x[2]))
        rows = []
        for bt, kind, run, v, src in pts:
            rows.append([run, src, v.get('bpe_gpu', ''), v.get('bpe_host', ''), bt, v.get('bpe_gpu_end', ''), v.get('dnll', ''),
                         v.get('step_ms_median', ''), (v['step_ms_median'] - base) if base and v.get('step_ms_median') else ''])
            csv.append(','.join(str(x) for x in [s, kind, run, v.get('S', ''), v.get('F', ''), v.get('bpe_gpu', ''),
                                                 v.get('bpe_host', ''), bt, v.get('bpe_gpu_end', ''), v.get('dnll', ''),
                                                 v.get('step_ms_median', ''), src]))
        L.append(f'### {s} {{#curve-{s}}}\n')
        L.append(table(['run', 'source', 'bpe gpu', 'bpe host', 'bpe total', 'bpe gpu end', 'dNLL', 'step ms', 'vs base ms'], rows))
    open(os.path.join(RES, 'curve.csv'), 'w').write('\n'.join(csv) + '\n')

    L.append('## Errors {#errors}\n')
    if errors:
        L.append(table(['script', 'key', 'error'], [[a, b, c[:200]] for a, b, c in errors]))
    else:
        L.append('none\n')
    open(os.path.join(RES, 'summary.md'), 'w').write('\n'.join(L))
    print('\n'.join(L))


if __name__ == '__main__':
    main()
