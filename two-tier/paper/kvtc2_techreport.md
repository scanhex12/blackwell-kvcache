# KVTC-2: technical report {#kvtc-2-techreport}

*Draft, 2026-12-30. The companion of `kvtc2_draft.md`: everything needed to reproduce and audit the numbers, in more
detail than a paper allows. Code references are to this directory. `<TODO: ...>` marks what is missing.*

## 1. Overview {#overview}

KVTC-2 stores the KV cache of a prompt in two tiers:

| Tier | Where | What | Size (Llama-3.1-8B, typical) |
|---|---|---|---|
| Base | GPU | transform code: shared PCA basis + per-sequence directions, DP bit allocation, min–max groups, Deflate | 0.12–0.5 nominal bits per element (CR 29–86× on the GPU) |
| Refinement | host memory | residual of the base, quantized with step 2εσ_c, for a fraction S of pages, one Deflate chunk per page | +0.06–0.7 bits per element |

During decoding each layer selects F_SEL = 5% of the prompt pages per kv head by attention, and a selected stored page
is swapped for base + refinement.

Code map:

| File | Content |
|---|---|
| `kvc.py` | bases, DP allocation (`Basis.allocate`), min–max coding, Deflate accounting, sequence adaptation (`residual_svd`, `adapted`), RoPE helpers |
| `calibrate.py` | the shared basis per model (`bases/<model>/<domain>.pt`) |
| `two_tier.py` | the ΔNLL experiment (prefix 8192, continuation 512), page packing (`page_bytes`) |
| `gen.py` | the generation engine in KVTC's protocol for tasks: vanilla, `kvtc:<b>`, `tt:<b>:<eps>:<S>` (KVTC-2) |
| `run_tasks.py`, `run_tasks.sh` | lm-eval tasks, the job queue, replay of baseline generations |
| `baselines/` | KIVI, xKV, ShadowKV wrappers around the authors' code |
| `bench_speed.py`, `decode_from_logs.py` | decoding speed |
| `summarize.py`, `summarize_tasks.py` | the tables |

## 2. Shared basis (KVTC) {#shared-basis}

- **Input vectors.** For each token, the keys of all layers and kv heads, with RoPE removed (`kvc.unrope`), flattened
  to p = L·H·D = 32·8·128 = 32768 values; the values likewise, with a separate basis. `flat`/`unflat` fix the order
  (layer, head, dimension).
- **Calibration** (`calibrate.py`, `kvc.calibrate`). NCHUNK = 20 chunks of 8192 tokens (~160K tokens, as in KVTC) from
  a domain different from the evaluation domain (`--cal wiki` for the tasks; for ΔNLL the other of wiki/code). The mean
  μ and the top R_MAX = 10240 eigenvectors of the covariance (`top_eigh`: block power iteration with 512 oversampling,
  6 iterations, a seeded Gaussian start). The error table of the DP is measured on NKEEP = 2 held-out chunks.
- **Error table.** For each group size s ∈ {1, 4, 16, 64} units (a unit is 16 consecutive coefficients) and bit width
  b ∈ {0..8}: the mean squared error per token of min–max quantizing that group (`Basis.__init__`).
- **DP allocation** (`Basis.allocate`). Over unit positions i = 1..U (U = r/16), choose for each run of s units a width
  b; cost per token in units of 16 bits is b·s + 2 for b > 0 (the codes plus an fp16 shift and an fp16 scale), 0 for
  b = 0; budget = b_nominal · p / 16 units per token. Minimizes the summed calibrated error. O(U·B·|SIZES|·9).
- **Coding** (`Basis.encode`, `minmax_group`). Y = (X − μ)Vᵀ; each group per token: shift = min, scale =
  (max − min)/(2^b − 1), both rounded to fp16; codes uint8. Reconstruction (YhatV + μ), RoPE reapplied to keys.
- **Entropy coding** (`packed_codes`, `deflate_bytes`). The codes of one coefficient over consecutive tokens are packed
  ⌊8/b⌋ per byte (so b = 3 and b = 5..7 waste bits before Deflate), coefficient after coefficient; the streams are
  concatenated and raw Deflate (zlib level 6) is applied in independent 64 KiB chunks, each charged at
  min(raw, compressed). Size = that + 4 bytes per token per coded group (fp16 shift and scale).
  `<TODO: a tighter packing or an entropy coder over the codes (rANS) — free gain for KVTC and KVTC-2 alike.>`

## 3. Base of KVTC-2: sequence adaptation {#adapted-base}

`kvc.residual_svd`, `kvc.adapted`, `gen.Engine._compress_prompt_tt`.

1. Truncate the shared basis to N_G = 2048 components V_G.
2. Residual of the prompt rows: R = (X − μ) − (X − μ)V_GᵀV_G, centred.
3. Its top m = min(64, ⌊n/128⌋) right singular vectors by `torch.svd_lowrank(R, q=m+32, niter=4)`.
   **Note:** randomized with the global RNG; runs are reproducible only with a fixed seed (`<TODO: seed per request in
   gen.py>`).
4. The vectors are stored in int8 with an fp16 scale per vector; the mean is shifted by the residual mean (fp16).
   Charged: m·p·8 + 16m + 16p bits, for K and for V.
5. The rows V_G ∪ U are sorted by the variance of the prompt's coefficients, padded to a multiple of 1024, and the DP
   allocation is rerun with the error table measured on the prompt itself, at the budget b.
6. The prompt (positions 4..4+16k, see the protocol) is coded and the reconstruction written to the cache.

The same adapted basis codes the tokens compressed later during generation (every 16 tokens).

## 4. Refinement {#refinement}

`gen.Engine._compress_prompt_tt`, `two_tier.page_bytes`.

- **Residual.** r = x − x̂ with x the exact key after RoPE or value, x̂ the base reconstruction, per layer.
- **Per-channel scale.** σ_c = std of r over the compressed prompt tokens, per (layer, kv head, dimension) and separately
  for K and V; stored in fp16 (2·p·16 bits).
- **Quantization.** q = round(r / (2εσ_c)), clamped to ±32767; reconstruction x̂ + 2εσ_c·q; error ≤ εσ_c per element.
- **Page ranking.** Page = (layer, kv head, 16 tokens). Score = attention mass of the last 128 prefill queries
  (captured during the last prefill chunk; all query heads of the group summed) on the base keys, causal mask. The top
  kS = round(S · n_pages) pages per (layer, kv head) are stored.
- **Packing.** Per page, per channel: base B_c = 2·max|q_c| + 1 over the prompt; codes of a channel are packed k per
  byte with k ∈ {5, 3, 2, 1} by B_c (`per_byte`), int16 if B_c > 255; each page (K and V) is one raw-Deflate chunk
  (level 9).
- **Charged:** Σ chunk bytes · 8 + σ_c (2·p·16) + 1 bit per page.

## 5. Decoding {#decoding}

`gen.Engine.select`, `gen.SelCache`.

- Every attention layer stores its post-RoPE queries (`install_query_hook`).
- In `SelCache.update` (after the new token's K/V are appended): scores of the current query against all keys of the
  layer, softmax over the whole sequence, mass on the prompt pages summed over the 4 query heads of each kv head, top
  max(1, ⌊F_SEL · n_pages⌋) per kv head.
- Stored and selected pages get base + refinement; stored and not selected get the base (both copies kept on the GPU
  for the stored pages in the simulation).
- Accounting per step: bytes of the refinements of pages selected now and not at the previous step (`fetched_bytes`);
  `sel_pages`, `hit_pages` (selected and stored).
- Implementation of the selection (2026-12-29): counters on the GPU (no synchronization per layer), unconditional swap,
  scores in fp16 with `bmm` per kv head (`SEL_FP16 = True`); the fp32 path gives identical tokens and statistics to the
  original code under a fixed seed, the fp16 path identical tokens and hit counts within 0.005% (2 QASPER prompts, 96
  steps). LITM, RULER-VT, GSM8K, QASPER runs of KVTC-2 used fp32; MMLU and later runs fp16.

`<TODO: selection by per-page summaries; one-layer-ahead prediction for prefetch.>`

## 6. Protocols {#protocols}

### 6.1 Tasks (KVTC section 4) {#protocol-tasks}

- Exact prefill (in chunks of 4096 tokens, the last chunk ≥ 128 tokens; the 128 captured queries are from it). The first
  generated token comes from the exact prefill.
- Then compression of positions [4, 4 + 16·⌊(n − 4 − 112)/16⌋); sinks (4) and the tail (112–127) stay exact.
- Every 16 generated tokens, when the tail reaches 128, its oldest 16 tokens are compressed (base only for KVTC-2).
- Short prompts in KVTC-2 (no full 16-token chunk to compress): the shared basis compresses the generated tokens.
- CR = 16 / (bits / elems); elems = K and V elements of the sinks and the compressed tokens; bits include the sinks in
  fp16. The tail is in neither. GPU CR excludes the stored refinements.
- Greedy decoding; stop strings and `max_gen` as in lm-eval; decoded with `clean_up_tokenization_spaces=False`.

### 6.2 ΔNLL {#protocol-nll}

`two_tier.py`. 8 WikiText-103 validation and 8 PyTorch C++ header segments of 8192 + 512 tokens, BOS prepended for
Llama. The prefix cache (except the first 4 and last 128 tokens) is compressed; the 512 continuation tokens are scored
with it in blocks of 8 tokens (page selection per block of 8 in this pipeline). ΔNLL = mean NLL compressed − exact;
`top10`/`top25`: over the 10%/25% of continuation tokens whose NLL without the prefix rises most.

## 7. Task setup {#task-setup}

| Task | lm-eval task | Shots | Max new tokens | Metric | n | Prompt tokens |
|---|---|---|---|---|---|---|
| LITM | custom (100 KV pairs of UUIDs) | 0 | 64 | exact match | 500 | ~5K |
| RULER-VT 8K | `ruler_vt` | 0 | as lm-eval | match | 500 | ~8.2K |
| GSM8K | `gsm8k_cot` | 8 | 1024 | exact match | 500 | ~720 |
| QASPER | `scrolls_qasper` | 2 | 128 | F1 | 221 | up to ~16K |
| MMLU | `mmlu_flan_cot_fewshot` | 4 | 256 | exact match | 513 (9 per subject) | ~0.7–1.5K |

Fixes to lm-eval usage (`run_tasks.py`): tasks other than SCROLLS passed by name so lm-eval seeds them (RULER-VT is
otherwise nondeterministic: two dumps shared 0 of 500 keys); SCROLLS gets a per-instance `doc_to_text` fix and
per-document seeded few-shot.

## 8. Baselines {#baselines}

| Method | Code | Configuration | Bits charged |
|---|---|---|---|
| KVTC | ours (`gen.py`, `kind='kvtc'`), no official code | budgets 1.0 / 0.5 / 0.35 / 0.25, shared basis 10240 | as §2, sinks in fp16 |
| KIVI | authors' (`baselines/kivi_run.py`) | 2-bit K and V, group 32, residual 128 (KVTC appendix A.2) | 2 + 2·16/32 = 3 bits per element outside the fp16 residual (5.33×) |
| xKV | authors' (`baselines/xkv_run.py`) | group 4 layers, rank_k 512, rank_v 768, no Hadamard, kv_bits 16 | per group: n·(r_k + r_v)·16 + (r_k + r_v)·width·16, width = 4·H·D |
| ShadowKV | authors' (`baselines/shadowkv_run.py`) | rank 160, chunk 8, budget 2048, 4 local chunks, 48 outlier chunks; prompts > 4096 tokens only | GPU: U for all tokens, SV, landmarks, outliers (bf16); total: + values on the host in bf16 |

Changes in the wrappers (the authors' files untouched):

- **KIVI.** SDPA stand-in for `flash_attn_func`; `use_flash = True` (the other path asserts); a legacy tokenizer file
  for tokenizers 0.19 (identical token ids); last-position logits only (`LastPosition`) to avoid 5 GB logits on QASPER.
- **xKV.** `fake_svd` replaced by `gram_fake_svd`: the same rank-r truncation X·V_r·V_rᵀ with V_r from the
  eigendecomposition of XᵀX (fp32 Gram in chunks of 2048 tokens, `eigh` in fp64 on the CPU); 4× faster, same
  reconstruction error (0.0053 vs 0.0053 on a LITM request); answers identical to the full SVD on checked prompts
  (`--svd full` reproduces the authors' path). 39 QASPER prompts (9–15.5K tokens) run out of memory on 22 GB in the
  authors' prefill. `<TODO: xKV QASPER on the 182-prompt subset with all methods on the same subset.>`
- **ShadowKV.** Kernels built for sm_86 against torch 2.11 (no source change). Stand-ins: `flash_attn_with_kvcache`
  (only the `(q, k_cache, v_cache, causal=True)` form ShadowKV uses; SDPA with a bottom-right causal mask),
  `flashinfer.norm.rmsnorm`, vLLM `rotary_embedding` and `silu_and_mul`, an import stub for `minference` (exact prefill).
  **Bug fix:** `ShadowKVCache_CPU` allocates host values for `max_length` tokens but gathers with a per-head stride of the
  prompt length; kv heads 1–7 read wrong values unless `max_length` equals the prompt length (as in their `e2e.py`). The
  wrapper re-views the host tensor at the prompt size. The GPU buffer is enlarged for QASPER's 128 generated tokens.
  bf16 (their kernels are bf16-only); the others run in fp16.
- All: decoding with `clean_up_tokenization_spaces=False`; generations replayed into the same lm-eval scoring
  (`replay:<name>`).

`<TODO: ShadowKV at a 2–5% budget; KIVI 4-bit; xKV at other ranks.>`

## 9. Results {#results}

### 9.1 KVTC reproduction {#kvtc-repro}

| | LITM | RULER-VT 8K | GSM8K | QASPER | MMLU |
|---|---|---|---|---|---|
| vanilla, paper / ours | 99.4 / 99.4 | 99.8 / 99.9 | 56.8 / 56.6 | 40.4 / 45.7 | 60.5 / 59.6 |
| kvtc16x, paper / ours | 99.3 / 99.4 | 99.1 / 99.8 | 56.9 / 57.6 | 40.7 / 44.9 | 60.1 / 60.6 |
| kvtc64x, paper / ours | 90.2 / 86.6 | 95.9 / 99.2 | 57.2 / 54.4 | 37.8 / 41.7 | 60.7 / 59.8 |

Measured CR of our "kvtc16x / 32x / 64x" budgets (1.0 / 0.5 / 0.25): LITM 18.8 / 37.0 / 71.9; RULER 26.5 / 53.5 / 106;
GSM8K 16.4 / 29.8 / 50.9; QASPER 18.2 / 36.1 / 71.4; MMLU 16.6 / 30.8 / 54.1. The nominal budget maps to different CR
per task because Deflate gains differ and the sinks weigh more in short prompts.

LITM by fifth of the context where the answer is (KVTC 0.25): 95.4 / 83.5 / 82.4 / 82.1 / 89.1; KVTC-2 0.2 / 1.5 / 5%:
99.1 / 98.9 / 97.1 / 99.1 / 100.

### 9.2 ΔNLL {#nll}

`results/summary.md` (both models, every grid point). Main pairs:

| Model | KVTC (bits → ΔNLL) | KVTC-2 (stored / GPU bits → ΔNLL) | Reduction |
|---|---|---|---|
| Llama-3.1-8B-Instruct | 0.440 → 0.0515 | 0.474 / 0.410 → 0.0131 | 75% |
| | 0.440 → 0.0515 | 0.479 / 0.293 → 0.0065 | 87% |
| | 0.657 → 0.0326 | 0.667 / 0.293 → 0.0025 | 92% |
| Qwen2.5-7B-Instruct | 0.443 → 0.0607 | 0.440 / 0.375 → 0.0101 | 83% |
| | 0.661 → 0.0396 | 0.662 / 0.289 → 0.0088 | 78% |
| Base only, Llama | 0.305 → 0.0737 | 0.293 / 0.293 → 0.0251 | 66% |
| Base only, Qwen | 0.314 → 0.0799 | 0.289 / 0.289 → 0.0302 | 62% |

### 9.3 Tasks {#tasks}

Full table: `results/tasks/summary.md`. Hit rate (selected pages that are stored) and fetched KB per generated token
for KVTC-2, per task (LITM / RULER / GSM8K / QASPER / MMLU):

| Config | Hit | Fetched, KB per token |
|---|---|---|
| 0.5 / 1.0 / 30% | 76 / 93 / 74 / 90 / 65% | 955 / 1444 / 79 / 2755 / 103 |
| 0.25 / 1.0 / 10% | 46 / 73 / 48 / 56 / 30% | 496 / 1000 / 47 / 1499 / 42 |
| 0.2 / 1.5 / 5% | 30 / 51 / 31 / 36 / 17% | 201 / 423 / 18 / 576 / 14 |
| ShadowKV (LITM / RULER / QASPER) | — | 21119 / 29190 / 31981 |

`<TODO: the 0.15 / 1.5 / 3% and 0.12 / 2.0 / 2% configurations (running, LITM and QASPER).>`

### 9.4 Decoding speed {#speed}

Clean measurement (`bench_speed.py`; 128 fixed steps; same engine; compression simulated):

| Selection variant | step, 5K | step, 10.7K |
|---|---|---|
| original | 76 ms | 108 ms |
| counters on the GPU, no `torch.equal` | 64 ms | 98 ms |
| + fp16 scores | 59 ms | 79 ms |
| + `bmm` per kv head | 48 ms | 54 ms |
| vanilla | 41 ms | 46 ms |
| KVTC 0.25 | 43 ms | 48 ms (every 16th step +33 ms: window compression) |

From the task logs (`decode_from_logs.py`: least squares of the request time on prompt length and generated tokens),
ms per generated token:

| | GSM8K (~720 tok) | MMLU (~1K) | QASPER (10–16K) |
|---|---|---|---|
| vanilla | 38 | — | 47 |
| KVTC | 40–42 | 39–41 | 62–64 (bases reloaded from the host per window for prompts > 6K: a simulation artifact) |
| KVTC-2, fp32 selection | 60 | — | 119 |
| KVTC-2, fp16 selection | — | 48–50 | `<TODO: from the running QASPER configurations>` |
| KIVI | 61 | 60 | 59 |
| xKV | 42 | — | 83 |
| ShadowKV | n/a | n/a | 46 |

Different implementations (transformers 4.43 / 4.51 / 5.24, different attention kernels): only comparisons within our
engine are like for like. `<TODO: final clean measurement at 5K / 8K / 10.7K for all configurations (queued).>`

## 10. Known issues and caveats {#caveats}

- Compression is simulated (fp16 reconstruction in the cache); no decompression kernel; refinements are not actually
  transferred (bytes are counted).
- The randomized SVD makes KVTC-2 runs nondeterministic without a fixed seed (small effect on hit counts and rare token
  differences).
- KVTC is our reimplementation; QASPER vanilla is +5 F1 over KVTC's reported number (`<TODO: explain>`).
- ShadowKV's default budget (2048 tokens) is 13–41% of our prompts, against ~1.6% at 128K in its paper.
- Contexts ≤ 16K; one model on tasks.

## 11. Reproduction {#reproduction}

```bash
git clone https://github.com/scanhex12/blackwell-kvcache
cd blackwell-kvcache/two-tier
bash run.sh llama3.1-8b                      # ΔNLL: calibration, two_tier.py, summary
./run_tasks.sh                               # tasks: the default queue (all methods, all tasks)
bash baselines/setup.sh                      # baseline venvs and builds (KIVI, xKV, ShadowKV)
python bench_speed.py                        # decoding speed
python decode_from_logs.py results/tasks/llama3.1-8b-base
```

Requirements: a GPU with ≥ 22 GB, ~70 GB host memory for calibration, ~40 GB disk. `<TODO: wall-clock per stage.>`
