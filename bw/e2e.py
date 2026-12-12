"""End-to-end decode of Qwen2.5-7B-Instruct with the two-tier KV cache.

The prefix (8192 tokens) starts as the base cache of data/<sample> (A64 at 0.25 bits per element, sinks and window
exact). The refinement of the stored pages (top S of the pages by the attention mass of the last 128 prefill queries)
sits compressed in host memory, one independent chunk per page (layer, kv head, 16 tokens; K and V). Every decode
step, at every layer, the query of the token scores the pages on the current keys and takes the top 5% per kv head;
the stored pages among them that were not fetched before are decompressed, unpacked on the GPU and added to the cache
in place (a page, once refined, stays refined). The 512 continuation tokens are teacher-forced one at a time.

Modes:
  exact  the exact cache of the prefill (reference quality and speed)
  base   the base cache, no refinement
  sel    the selection of 'tok' and its host synchronization, nothing fetched (cost of the selection alone)
  selasync  the selection of 'lag1' kept on the GPU, nothing fetched (cost of the selection without a synchronization)
  tok    the token selects its pages at each layer and waits for them (fetch on the critical path)
  lag1   the pages selected at step t are fetched during step t+1 (DE on a side stream, overlapped with the layers
         before; the token of step t+1 uses them from its own layer on); one host synchronization per step
Engines (how a batch of page chunks is decompressed into the GPU staging buffer):
  de_host_hw        the Decompression Engine reads the chunks in place from host NUMA memory (cuMemBatchDecompressAsync)
  de_dev            the Decompression Engine, chunks resident in GPU memory
  nvcomp_hw_host_hw nvCOMP with its hardware backend, chunks in host NUMA memory
  nvcomp_sm_host    nvCOMP CUDA kernels on the SMs reading the chunks from host memory (zero copy)
  nvcomp_sm_dev     nvCOMP CUDA kernels on the SMs, chunks resident in GPU memory

Run spec: mode[:engine[:S[:F]]]; S the fraction of the pages stored in host memory (top S by the prefill rank),
F the fraction of the pages each kv head selects per layer and step (default 0.05).
Bits per element (over the K and V elements of the middle tokens; sinks and window are exact fp16 in every run):
  bpe_gpu      the base resident on the GPU (packed and Deflate-compressed codes of A64, as measured by prepare.py)
  bpe_host     the stored refinement pages, compressed, in host memory
  bpe_total    bpe_gpu + bpe_host
  bpe_gpu_end  the base plus the unpacked refinement codes of the pages applied by the end of the run (what a GPU
               holding codes, not fp16, would keep resident)
  python e2e.py [--samples wiki0,code0] [--runs exact,base,sel,tok:de_host_hw:0.2,...] [--out e2e]
"""
import os, sys, json, math, time, argparse
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C

F_DYN = 0.05
S_CURVE = (0.05, 0.1, 0.2, 0.35, 0.5, 1.0)
F_CURVE = (0.02, 0.05, 0.1)
WARM = 16                                                               # steps excluded from the timing statistics
ST = {}


def default_runs(pj):
    fmt = C.de_format(pj) or 'deflate_raw'
    eng = C.working_engines(pj, fmt) if pj.get('kernel_ok') else []
    r = ['exact', 'base', 'sel', 'selasync']
    for mode in ('tok', 'lag1'):
        r += [f'{mode}:{e}:0.2' for e in eng]
    best = eng[0] if eng else 'nvcomp_sm_host'
    # the curve of the best engine: the stored fraction S, then the fetched fraction F at S = 0.2
    for mode in ('lag1', 'tok'):
        r += [f'{mode}:{best}:{S}' for S in S_CURVE if f'{mode}:{best}:{S}' not in r]
    r += [f'lag1:{best}:0.2:{f}' for f in F_CURVE if f != F_DYN]
    return r


class Run:
    def __init__(self, mode, engine_name, S, smp, ctx, Fd=F_DYN):
        self.mode, self.S = mode, S
        m = smp['meta']
        self.L, self.H, self.npg, self.PAGE, self.n, self.SINK = m['L'], m['H'], m['npg'], m['PAGE'], m['n'], m['SINK']
        self.mid = slice(self.SINK, self.SINK + self.n)
        self.kf = max(1, int(Fd * self.npg))
        self.MAXP = ctx.get('MAXP', self.H * self.kf)
        self.ctx = ctx
        self.stats = dict(sel_pages=0, hit_pages=0, fetched_pages=0, fetched_comp_bytes=0, fetched_raw_bytes=0)
        self.q = None
        if mode in ('tok', 'lag1', 'sel', 'selasync'):
            rank = smp['tables']['rank']                                 # [L, H, npg]
            k = max(1, int(round(S * self.npg)))
            top = np.argsort(-rank, axis=2)[:, :, :k]
            self.stored = np.zeros((self.L, self.H, self.npg), bool)
            np.put_along_axis(self.stored, top, True, axis=2)
            self.applied = np.zeros_like(self.stored)
        if mode in ('tok', 'lag1'):
            self.stream = ctx['side'] if mode == 'lag1' else ctx['main']
            self.engine = ctx['engine'](engine_name, self.stream.cuda_stream)
            self.store = ctx['store']
            self.meta_h = torch.zeros(self.L, 3 * self.MAXP, dtype=torch.int32, pin_memory=True)
            self.meta_d = torch.zeros(self.L, 3 * self.MAXP, dtype=torch.int32, device=C.DEV)
            self.pending = [0] * self.L
            self.events = [torch.cuda.Event() for _ in range(self.L)]
        if mode in ('lag1', 'selasync'):
            self.selbuf = torch.zeros(self.L, self.H, self.kf, dtype=torch.int64, device=C.DEV)
            self.have_sel = False

    def select(self, l, fk):
        q = self.q                                                       # [1, Hq, 1, D]
        H = fk.shape[1]; Hq, D = q.shape[1], q.shape[3]; rep = Hq // H
        sc = torch.bmm(q[0].reshape(H, rep, D), fk[0].transpose(1, 2)).float() / math.sqrt(D)   # [H, rep, T], fp16 product
        pr = torch.softmax(sc, -1)[..., self.mid].sum(1)                   # [H, n]
        pr = F.pad(pr, (0, self.npg * self.PAGE - self.n)).view(H, self.npg, self.PAGE).sum(-1)
        return pr.topk(self.kf, 1).indices

    def plan(self, l, idx):
        """idx [H, kf] numpy -> chunk ids, heads, pages of the stored pages not fetched before; marks them fetched."""
        H, kf = idx.shape
        hh = np.repeat(np.arange(H), kf); gg = idx.reshape(-1)
        st = self.stored[l, hh, gg]
        f = st & ~self.applied[l, hh, gg]
        self.stats['sel_pages'] += hh.size; self.stats['hit_pages'] += int(st.sum())
        hh, gg = hh[f], gg[f]
        self.applied[l, hh, gg] = True
        ids = (l * H + hh) * self.npg + gg
        self.stats['fetched_pages'] += ids.size
        self.stats['fetched_comp_bytes'] += int(self.store.sizes[ids].sum())
        self.stats['fetched_raw_bytes'] += int(self.store.raw[ids].sum())
        return ids, hh, gg

    def fetch(self, l, ids, hh, gg):
        """Enqueues on self.stream: decompression of the chunks into the staging region of layer l and the upload of
        the page table of layer l."""
        P = ids.size
        slots = l * self.MAXP + np.arange(P)
        self.engine.run(ids, slots * self.ctx['SLOT'], self.stream.cuda_stream, act_slots=slots)
        mh = self.meta_h[l].numpy()
        mh[:P] = slots; mh[P:2 * P] = hh; mh[2 * P:3 * P] = gg
        with torch.cuda.stream(self.stream):
            self.meta_d[l, :3 * P].copy_(self.meta_h[l, :3 * P], non_blocking=True)
        self.pending[l] = P

    def apply(self, l, fk, fv):
        P = self.pending[l]
        if P:
            C.apply_pages(self.ctx['stage_t'], self.meta_d[l, :3 * P], P, self.ctx['tabs'], l, fk, fv, self.SINK, self.n,
                          self.ctx['SLOT'], self.PAGE)
            self.pending[l] = 0

    def layer(self, l, fk, fv):
        if self.mode in ('exact', 'base'):
            return fk, fv
        if self.mode == 'sel':
            idx = self.select(l, fk).cpu().numpy()
            self.plan_sel_only(l, idx)
            return fk, fv
        if self.mode == 'selasync':
            self.selbuf[l].copy_(self.select(l, fk))
            return fk, fv
        if self.mode == 'tok':
            idx = self.select(l, fk).cpu().numpy()
            ids, hh, gg = self.plan(l, idx)
            if ids.size:
                self.fetch(l, ids, hh, gg)
                self.apply(l, fk, fv)
            return fk, fv
        # lag1: the pages chosen at the previous step, then this step's choice for the next one
        if self.pending[l]:
            torch.cuda.current_stream().wait_event(self.events[l])
            self.apply(l, fk, fv)
        self.selbuf[l].copy_(self.select(l, fk))
        return fk, fv

    def plan_sel_only(self, l, idx):
        H, kf = idx.shape
        hh = np.repeat(np.arange(H), kf); gg = idx.reshape(-1)
        st = self.stored[l, hh, gg]
        self.stats['sel_pages'] += hh.size; self.stats['hit_pages'] += int(st.sum())

    def end_step(self, step_done):
        """Host side, after the forward of a step was enqueued; step_done: an event recorded on the main stream."""
        if self.mode != 'lag1':
            return
        sel = self.selbuf.cpu().numpy()                                  # synchronizes the main stream
        self.stream.wait_event(step_done)
        for l in range(self.L):
            ids, hh, gg = self.plan(l, sel[l])
            if ids.size:
                self.fetch(l, ids, hh, gg)
                self.events[l].record(self.stream)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--samples', default='')
    ap.add_argument('--runs', default='')
    ap.add_argument('--steps', type=int, default=0)
    ap.add_argument('--out', default='e2e')
    ap.add_argument('--list', action='store_true', help='print the default runs')
    a = ap.parse_args()
    C.init()
    pj = C.preflight()
    fmt = C.de_format(pj) or 'deflate_raw'
    if a.list:
        print(' '.join(default_runs(pj))); return
    runs = a.runs.split(',') if a.runs else default_runs(pj)
    FMAX = max([F_DYN] + [float(r.split(':')[3]) for r in runs if len(r.split(':')) > 3])
    res = C.Results(a.out)
    res.put('config/' + '+'.join(runs), dict(deflate_format=fmt, de_ok=pj.get('de_ok'), device=C.device_info()))
    from transformers import AutoModelForCausalLM, DynamicCache
    import transformers.models.qwen2.modeling_qwen2 as mq
    name = 'Qwen/Qwen2.5-7B-Instruct'
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16, device_map='cuda', attn_implementation='sdpa').eval()
    orig = mq.apply_rotary_pos_emb

    def patched(q, k, cos, sin, *args, **kw):
        qo, ko = orig(q, k, cos, sin, *args, **kw)
        r = ST.get('run')
        if r is not None:
            r.q = qo
        return qo, ko
    mq.apply_rotary_pos_emb = patched

    class Cache(DynamicCache):
        def update(self, k, v, layer_idx, *args, **kw):
            fk, fv = super().update(k, v, layer_idx, *args, **kw)
            r = ST.get('run')
            return (fk, fv) if r is None else r.layer(layer_idx, fk, fv)

    main_s, side_s = torch.cuda.Stream(), torch.cuda.Stream()
    for sname in (a.samples.split(',') if a.samples else C.samples()):
        smp = C.load_sample(sname)
        m = smp['meta']; T = m['T']
        ids = torch.from_numpy(smp['ids'].astype(np.int64)).to(C.DEV)
        nsteps = min(a.steps or (ids.numel() - T - 1), ids.numel() - T - 1)
        with torch.no_grad(), torch.cuda.stream(main_s):
            o = model.model(input_ids=ids[:T][None], use_cache=True)
            ex = [(o.cache.layers[i].keys.clone(), o.cache.layers[i].values.clone()) for i in range(len(o.cache.layers))]
            del o
        torch.cuda.synchronize()
        kb = torch.from_numpy(np.asarray(smp['kb'])).to(C.DEV); vb = torch.from_numpy(np.asarray(smp['vb'])).to(C.DEV)
        ctx = dict(main=main_s, side=side_s, tabs=C.Tables(smp['tables']), SLOT=C.slot_bytes(smp))
        need_store = any(r.split(':')[0] in ('tok', 'lag1') for r in runs)
        if need_store:
            ch = C.page_chunks(smp)
            t0 = time.time()
            ctx['store'] = C.Store(fmt, C.compress_all(fmt, ch), [len(x) for x in ch])
            res.put(f'{sname}/store', dict(codec=fmt, chunks=len(ch), raw_mb=float(ctx['store'].raw.sum() / 1e6),
                                           comp_mb=float(ctx['store'].sizes.sum() / 1e6), compress_s=time.time() - t0))
            del ch
            L, H, npg = m['L'], m['H'], m['npg']
            MAXP = H * max(1, int(FMAX * npg)); ctx['MAXP'] = MAXP
            ctx['stage'] = C.dev_alloc(L * MAXP * ctx['SLOT']); ctx['stage_t'] = ctx['stage'].tensor()
            ctx['act'] = C.dev_alloc(4 * L * MAXP)
            cache_eng = {}

            def engine(ename, stream):
                key = (ename, stream)
                if key not in cache_eng:
                    st = ctx['store']
                    if ename.startswith('de_'):
                        cache_eng[key] = C.DEEngine(st, ename[3:], ctx['stage'], ctx['act'])
                    else:
                        _, backend, kind = ename.split('_', 2)
                        cache_eng[key] = C.NvcompEngine(st, backend, kind, ctx['stage'], stream)
                return cache_eng[key]
            ctx['engine'] = engine
        ex_path = os.path.join(C.RES, f'{a.out}_exact_nll_{sname}.npy')
        nll_exact = torch.from_numpy(np.load(ex_path)).to(C.DEV) if os.path.exists(ex_path) else None
        for spec in runs:
            parts = spec.split(':')
            mode = parts[0]; ename = parts[1] if len(parts) > 1 else ''; S = float(parts[2]) if len(parts) > 2 else 0.2
            Fd = float(parts[3]) if len(parts) > 3 else F_DYN

            def one():
                nonlocal nll_exact
                torch.cuda.synchronize()
                c = Cache(config=model.config)
                ST['run'] = None
                with torch.cuda.stream(main_s):
                    for l in range(m['L']):
                        if mode == 'exact':
                            c.update(ex[l][0], ex[l][1], l)
                        else:
                            c.update(kb[l][None], vb[l][None], l)
                torch.cuda.synchronize()
                r = Run(mode, ename, S, smp, ctx, Fd)
                ST['run'] = r
                nll, times = [], []
                try:
                    with torch.no_grad(), torch.cuda.stream(main_s):
                        for i in range(nsteps):
                            t0 = time.perf_counter()
                            pos = torch.tensor([[T + i]], device=C.DEV)
                            h = model.model(input_ids=ids[T + i:T + i + 1][None], cache=c, position_ids=pos).last_hidden_state[0, -1]
                            lp = torch.log_softmax(model.lm_head(h).float(), -1)
                            nll.append(-lp[ids[T + i + 1]])
                            ev = torch.cuda.Event(); ev.record(main_s)
                            r.end_step(ev)
                            main_s.synchronize()
                            times.append(time.perf_counter() - t0)
                    torch.cuda.synchronize()
                finally:
                    ST['run'] = None
                nl = torch.stack(nll).float()
                tm = np.array(times[WARM:]) * 1e3
                out = dict(mode=mode, engine=ename, steps=nsteps, nll=float(nl.mean()),
                           step_ms_median=float(np.median(tm)), step_ms_mean=float(tm.mean()), step_ms_p90=float(np.percentile(tm, 90)))
                if mode == 'exact':
                    nll_exact = nl
                    np.save(ex_path, nl.cpu().numpy())
                if nll_exact is not None:
                    out['dnll'] = float((nl - nll_exact).mean())
                if mode not in ('exact', 'base'):
                    out.update(S=S, F=Fd)
                E = 2 * m['L'] * m['H'] * m['n'] * m['D']
                if mode == 'exact':
                    out.update(bpe_gpu=16.0, bpe_host=0.0, bpe_total=16.0, bpe_gpu_end=16.0)
                else:
                    out.update(bpe_gpu=m['base_bpe'], bpe_host=0.0, bpe_total=m['base_bpe'], bpe_gpu_end=m['base_bpe'])
                    if mode in ('tok', 'lag1'):
                        gid = lambda mask: np.nonzero(mask.reshape(-1))[0]                 # (l*H + h)*npg + g
                        out['bpe_host'] = 8 * float(ctx['store'].sizes[gid(r.stored)].sum()) / E
                        out['bpe_total'] = m['base_bpe'] + out['bpe_host']
                        out['bpe_gpu_end'] = m['base_bpe'] + 8 * float(ctx['store'].raw[gid(r.applied)].sum()) / E
                        out['applied_frac'] = float(r.applied.mean())
                st = r.stats
                if st['sel_pages']:
                    out['hit'] = st['hit_pages'] / st['sel_pages']
                    out['fetched_pages_per_token'] = st['fetched_pages'] / nsteps
                    out['fetched_comp_kb_per_token'] = st['fetched_comp_bytes'] / nsteps / 1024
                    out['fetched_raw_kb_per_token'] = st['fetched_raw_bytes'] / nsteps / 1024
                del c
                torch.cuda.empty_cache()
                return out
            res.guard(f'{sname}/{spec}', one)
        if 'store' in ctx:
            ctx['store'].free(); ctx['stage'].free(); ctx['act'].free()
        del kb, vb, ex, ctx
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
