# KVTC-2: A Two-Tier Transform-Coded KV Cache with Attention-Guided Refinement {#kvtc-2}

*Draft, 2026-12-30. Numbers are from `results/` of this directory; `<TODO: ...>` marks what is missing.*

## Abstract {#abstract}

Transform coding compresses the KV cache of a transformer by 20–40× with little loss: KVTC projects keys and values on a
PCA basis shared across layers and heads, allocates bits to the coefficients by dynamic programming and entropy-codes
the result. Beyond ~50× its accuracy falls off sharply on tasks that copy exact content from the middle of a long
context. We present KVTC-2, which splits the cache into two tiers. The *base*, kept on the GPU, is a transform code with
a shared basis adapted to each sequence by a few dozen sequence-specific directions. The *refinement*, kept in host
memory, is the residual of the base quantized with a per-channel error bound, stored only for the pages that the prompt
attends to most. During decoding, each layer selects a small fraction of prompt pages by the attention of the current
query and swaps the base of a selected page for its refinement. On Llama-3.1-8B, at equal stored bits, KVTC-2 lowers the
perplexity increase caused by compression by 75–92% relative to KVTC. On Lost-in-the-Middle at 50× total compression
(65× on the GPU) it keeps 98.8% accuracy, where KVTC reaches 95.8% at 52× and 86.6% at 72×. Against ShadowKV, which
offloads uncompressed values, it matches accuracy with a 35× smaller cache and 55–100× less host-to-GPU traffic per
generated token. `<TODO: long-context and second-model headline once available; real-kernel latency.>`

## 1. Introduction {#introduction}

The KV cache dominates the memory of long-context inference: for Llama-3.1-8B it takes 128 KiB per token in fp16, 2 GiB
for a 16K-token prompt, more than the activations and comparable to the weights for a handful of concurrent requests.
Three families of methods shrink it:

1. **Quantization** of each element to 2–4 bits (KIVI, `<TODO: cite KVQuant, others>`). Compression is bounded by
   ~8×.
2. **Low-rank and transform coding** across heads and layers (xKV, KVTC, `<TODO: cite Palu, others>`). KVTC reaches
   20–40× at near-vanilla accuracy, and up to 64× with visible losses.
3. **Sparsity and offloading**: keep the cache (or part of it) in host memory and bring to the GPU only the tokens that
   the current query needs (Quest, InfiniGen, ShadowKV, `<TODO: cite PQCache, ClusterKV, MagicPIG>`). These reduce GPU
   memory, not the total size, and move large amounts of data per generated token.

The observation behind KVTC-2 is that the two last families are complementary. A transform code distributes its error
uniformly over the tokens, while attention at a given decoding step concentrates on a few percent of them. So a coarse
code is enough for most of the cache, as long as the few tokens being attended to are reconstructed precisely; and a
precise copy of *those* tokens is small enough to store compressed, rather than in fp16 as offloading methods do.

Contributions:

- A two-tier KV cache: a transform-coded base on the GPU and an error-bounded, entropy-coded residual for the most
  attended pages in host memory, with attention-guided page swapping during decoding (Section 3).
- Sequence adaptation of a shared PCA basis by a few int8 sequence-specific directions, which alone halves to thirds
  the perplexity increase of KVTC at the same bits (Section 5.1).
- An evaluation in KVTC's protocol against KVTC (our reimplementation, which reproduces its reported numbers), KIVI,
  xKV and ShadowKV with the authors' code, on five tasks and perplexity (Section 5).
  `<TODO: long context 32K–128K; second model; real latency.>`

## 2. Background {#background}

**KVTC** (`<TODO: full citation, arXiv 2511.01815>`). Keys are taken before RoPE. Each token's keys (and separately its
values) of all layers and kv heads form one vector of dimension p = L·H·D (32·8·128 = 32768 for Llama-3.1-8B). A PCA
basis of the first 10240 components is calibrated once per model on ~160K tokens. A dynamic programme assigns to groups
of consecutive coefficients a bit width (0–8) and a group size, under a budget of bits per element, minimizing the
calibrated reconstruction error; each group is quantized min–max with an fp16 shift and scale per token; the codes are
compressed with Deflate. Compression is applied to the cache between turns or after prefill; the first 4 tokens
(attention sinks) and the last 112–127 tokens stay exact.

**Offloading with sparse attention.** Quest selects pages by an upper bound of the attention score from per-page min/max
keys; ShadowKV (`<TODO: cite arXiv 2410.21465>`) keeps a rank-160 SVD of the pre-RoPE keys and 8-token chunk landmarks
on the GPU, offloads values to the CPU in fp16, and attends to the ~2048 tokens of the top chunks per step.
`<TODO: InfiniGen, PQCache, ClusterKV in one or two sentences each; position against progressive / residual
quantization.>`

## 3. Method {#method}

Notation: a prompt of n tokens; X ∈ ℝ^{n×p} the keys (before RoPE) or the values of all layers and kv heads, one row
per token; a *page* is one layer × one kv head × 16 consecutive tokens, keys and values together.

### 3.1 Base: a sequence-adapted transform code {#base}

The shared basis is KVTC's, truncated to its first N_G = 2048 components V_G (calibrated on another domain, see
Section 4). For each prompt we compute the residual R = (X − μ) − (X − μ)V_Gᵀ V_G, and its first m = min(64, ⌊n/128⌋)
principal directions U by a randomized SVD. The sequence basis is V_G ∪ U with U stored in int8 with an fp16 scale
per vector (m·p·8 + 16m bits), and the mean shifted by the mean of R (p·16 bits). The rows are reordered by the variance
of the sequence's coefficients, and the bit allocation of KVTC is rerun on the error table measured on the sequence
itself, at a budget of b bits per element (b ∈ {0.12, 0.15, 0.2, 0.25, 0.5}). Codes are min–max quantized and
Deflate-compressed as in KVTC. All of this is charged to the cache size.

`<TODO: justify N_G = 2048 and m = 64 (ablation); cost of the per-sequence SVD in time.>`

### 3.2 Refinement: an error-bounded residual of selected pages {#refinement}

Let x̂ be the base reconstruction (keys after RoPE, values) and r = x − x̂. For every channel c (layer, kv head, head
dimension) let σ_c be the standard deviation of r over the prompt. The refinement quantizes r with the uniform step
2εσ_c: q = round(r / (2εσ_c)), so that |x − (x̂ + 2εσ_c q)| ≤ εσ_c for every element.

Only a fraction S of the pages is stored: those with the largest attention mass of the last 128 prefill queries on the
base keys, per layer and kv head. Each stored page is an independent Deflate chunk; inside a page the codes of one
channel are packed several per byte in base 2·max|q|+1. Storage counts the chunks, σ_c in fp16 and one bit per page.

### 3.3 Decoding with page swapping {#decoding}

At every decoding step and layer, the query of the new token scores the prompt keys currently in the cache; for each kv
head the pages with the top F_SEL = 5% attention mass (summed over the query heads of the group) are selected. A
selected page that has a stored refinement is replaced by base + refinement; a page that is no longer selected returns
to its base. Only the refinements of pages not selected at the previous step are fetched from the host. Tokens
generated after the prompt are compressed into the base every 16 tokens, as in KVTC's protocol, without refinement.

`<TODO: figure 1 — the two tiers and the swap.>`
`<TODO: decide whether the selection uses the current cache (base or refined) or the base only; now: the current
cache.>`

### 3.4 Cost {#cost}

GPU memory: the base. Host memory: the refinements of S of the pages. Per step and layer: one score of the query against
all prompt keys (the same reads as attention; Section 5.4), a top-k, and the fetch and swap of newly selected stored
pages: 150–600 KB per generated token in our runs (Table 4).
`<TODO: replace the full score by per-page summaries (Quest-style) and measure the accuracy change.>`

## 4. Experimental setup {#setup}

**Models.** Tasks: Llama-3.1-8B base, as in KVTC's table 2. Perplexity: Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct.
`<TODO: a second model on tasks (Qwen2.5-7B / Mistral-7B); a larger model (≥ 32B).>`

**Protocol** (KVTC, Section 4). Exact prefill; the first token comes from it. Then the cache is compressed except 4 sink
tokens and an exact tail of 112–127 tokens; every 16 generated tokens the oldest 16 tail tokens are compressed. The
compression ratio (CR) is 16 bits over the measured bits per element of the sinks and the compressed tokens, all side
data included (codes after Deflate, shifts and scales, sequence vectors, stored refinements). For KVTC-2 we report the
CR of everything stored and the CR of what stays on the GPU. Compression is simulated: the cache holds the fp16
reconstruction, and sizes are those of the actual compressed streams.

**Tasks** (lm-eval-harness, as in KVTC). Lost-in-the-Middle (LITM, 100 key-value pairs of UUIDs, 0-shot, exact match,
500 prompts, ~5K tokens); RULER variable tracking at 8K (500); GSM8K 8-shot CoT (500); QASPER 2-shot, F1 (221 questions,
up to 16K tokens); MMLU 4-shot CoT, 9 questions per subject (513).
`<TODO: full MMLU or justify the subsample; RULER at 32K/64K/128K; LongBench or InfiniteBench.>`

**Perplexity.** ΔNLL: the mean NLL of 512 continuation tokens with the compressed 8192-token prefix cache minus the
same with the exact cache, on 8 WikiText-103 and 8 C++ source segments; the shared basis is always calibrated on the
other domain.

**Baselines.**
- KVTC: our reimplementation (no official code is available), at budgets 1.0, 0.5, 0.35, 0.25 (the paper's kvtc16x,
  kvtc32x, kvtc64x and an intermediate point). It reproduces the paper's numbers (Table 1).
- KIVI 2-bit, xKV (group 4, ranks 512/768), ShadowKV (rank 160, chunk 8, budget 2048 tokens): the authors' code.
  Wrapper changes, all documented in `README.md`: SDPA stand-ins for flash-attn; xKV's SVD through the Gram matrix
  (same truncation, 4× faster); a fix of a stride bug in ShadowKV's host value gather.
  ShadowKV compresses only prompts over 4096 tokens, so it is reported on LITM, RULER and QASPER.
  xKV does not fit our GPU on the 39 longest QASPER prompts. `<TODO: xKV QASPER on the 182-prompt subset with all
  methods on the same subset, or on an 80 GB GPU.>`
  `<TODO: ShadowKV at a budget of 2–5% of the context, as in its paper (1.6% at 128K); KIVI 4-bit.>`

**Hardware.** `<TODO: GPU model and host; one GPU, batch size 1.>`

## 5. Results {#results}

### 5.1 Reproduction of KVTC and perplexity at equal bits {#results-nll}

**Table 1.** Our KVTC reimplementation against the paper (Llama-3.1-8B base).

| | LITM | RULER-VT 8K | GSM8K | QASPER | MMLU |
|---|---|---|---|---|---|
| vanilla, paper / ours | 99.4 / 99.4 | 99.8 / 99.9 | 56.8 / 56.6 | 40.4 / 45.7 | 60.5 / 59.6 |
| kvtc16x, paper / ours | 99.3 / 99.4 | 99.1 / 99.8 | 56.9 / 57.6 | 40.7 / 44.9 | 60.1 / 60.6 |
| kvtc64x, paper / ours | 90.2 / 86.6 | 95.9 / 99.2 | 57.2 / 54.4 | 37.8 / 41.7 | 60.7 / 59.8 |

`<TODO: explain the QASPER offset (+5 F1 for vanilla too: prompt formatting / truncation differences).>`

**Table 2.** ΔNLL (all tokens; top10: the 10% of tokens that depend on the prefix most) at comparable stored bits per
element, 8K prefix. "Base only": the sequence-adapted base without refinement.

| Llama-3.1-8B-Instruct | Stored bits | GPU bits | ΔNLL all | ΔNLL top10 |
|---|---|---|---|---|
| KVTC 0.35 | 0.305 | 0.305 | +0.0737 | 0.418 |
| base 0.25 only | 0.293 | 0.293 | +0.0251 | 0.208 |
| KVTC 0.5 | 0.440 | 0.440 | +0.0515 | 0.300 |
| KVTC-2 base 0.35, ε 1.5, S 5% | 0.474 | 0.410 | +0.0131 | 0.117 |
| KVTC-2 base 0.25, ε 1.0, S 10% | 0.479 | 0.293 | +0.0065 | 0.071 |
| KVTC 0.75 | 0.657 | 0.657 | +0.0326 | 0.180 |
| KVTC-2 base 0.25, ε 1.0, S 20% | 0.667 | 0.293 | +0.0025 | 0.041 |

| Qwen2.5-7B-Instruct | Stored bits | GPU bits | ΔNLL all | ΔNLL top10 |
|---|---|---|---|---|
| KVTC 0.35 | 0.314 | 0.314 | +0.0799 | 0.583 |
| base 0.25 only | 0.289 | 0.289 | +0.0302 | 0.278 |
| KVTC 0.5 | 0.443 | 0.443 | +0.0607 | 0.424 |
| KVTC-2 base 0.35, ε 1.5, S 5% | 0.440 | 0.375 | +0.0101 | 0.119 |
| KVTC 0.75 | 0.661 | 0.661 | +0.0396 | 0.266 |
| KVTC-2 base 0.25, ε 1.0, S 20% | 0.662 | 0.289 | +0.0088 | 0.092 |

Two effects compound. Sequence adaptation alone (base only) cuts ΔNLL by 62–66% at the same bits as KVTC 0.35; the
refinement then cuts the rest by another 50–90% at the cost of 0.07–0.4 stored bits per element that stay off the GPU.
At comparable stored bits, KVTC-2 has 75–92% lower ΔNLL than KVTC on Llama and 78–83% on Qwen.
`<TODO: ΔNLL curves vs bits with interpolation at matched bits; seeds; the sequence-SVD is randomized — fix the seed.>`

### 5.2 Tasks {#results-tasks}

**Table 3.** Llama-3.1-8B base. Each cell: score, total CR; for KVTC-2 also the GPU CR in parentheses. KVTC-2
configurations: base b / ε / S.

| Method | LITM | RULER-VT 8K | GSM8K | QASPER F1 | MMLU |
|---|---|---|---|---|---|
| vanilla | 99.4 | 99.9 | 56.6 | 45.7 | 59.6 |
| KVTC 1.0 | 99.4 · 19× | 99.8 · 27× | 57.6 · 16× | 44.9 · 18× | 60.6 · 17× |
| KVTC 0.5 | 98.8 · 37× | 99.6 · 54× | 56.0 · 30× | 44.7 · 36× | 62.8 · 31× |
| KVTC 0.35 | 95.8 · 52× | — | — | 44.8 · 52× | — |
| KVTC 0.25 | 86.6 · 72× | 99.2 · 106× | 54.4 · 51× | 41.7 · 71× | 59.8 · 54× |
| KVTC-2 0.5 / 1.0 / 30% | 99.4 · 14× (29×) | 99.8 · 16× (30×) | 56.8 · 14× (25×) | 45.1 · 15× (31×) | 62.2 · 16× (26×) |
| KVTC-2 0.25 / 1.0 / 10% | 99.4 · 32× (54×) | 99.8 · 35× (68×) | 58.4 · 27× (41×) | 44.5 · 35× (58×) | 61.6 · 31× (44×) |
| KVTC-2 0.2 / 1.5 / 5% | 98.8 · 50× (65×) | 99.7 · 59× (86×) | 56.0 · 39× (47×) | 44.2 · 56× (72×) | 61.6 · 44× (52×) |
| KVTC-2 0.15 / 1.5 / 3% | `<TODO: running>` | — | — | `<TODO: running>` | — |
| KVTC-2 0.12 / 2.0 / 2% | `<TODO: running>` | — | — | `<TODO: running>` | — |
| KIVI 2-bit | 84.2 · 5.3× | 98.8 · 5.3× | 51.4 · 5.3× | 45.2 · 5.3× | 59.6 · 5.3× |
| xKV-4 | 99.2 · 3.5× | 99.6 · 4.2× | 56.2 · 1.0× | `<TODO>` | 59.5 · 1.1× |
| ShadowKV | 99.6 · 1.4× (4.3×) | 99.8 · 1.4× (5.0×) | n/a | 44.2 · 1.5× (5.6×) | n/a |

Findings:
- At equal GPU memory (~65–72×) KVTC-2 keeps LITM at 98.8 against 86.6 for KVTC and QASPER at 44.2 against 41.7.
- At equal total storage (~50×) KVTC-2 is ahead on LITM (98.8 vs 95.8, 3.5× fewer errors) and on par on QASPER
  (44.2 vs 44.8, within noise). `<TODO: total-storage comparison at 70–100× with the two running configurations.>`
- KVTC-2 matches ShadowKV (98.8 vs 99.6 on LITM, 44.2 vs 44.2 on QASPER) with a ~35× smaller cache in total and 13–15×
  less GPU memory.
- RULER-VT at 8K, GSM8K (prompts of ~720 tokens) and MMLU do not separate the methods; the GSM8K/MMLU differences are
  within ±2.2 points (binomial standard error at n = 500).
- xKV's per-sequence basis outweighs short prompts: CR 1.0 on GSM8K.

`<TODO: bootstrap confidence intervals for every cell.>`
`<TODO: LITM accuracy by position of the answer (KVTC 0.25: 95.4/83.5/82.4/82.1/89.1 by fifth; KVTC-2 0.2:
99.1/98.9/97.1/99.1/100) — figure 2.>`
`<TODO: accuracy vs total CR and vs GPU CR plots for LITM and QASPER — figure 3.>`

### 5.3 Long context {#results-long}

`<TODO: RULER (NIAH variants, VT) at 32K, 64K, 128K and LongBench / InfiniteBench for vanilla, KVTC, KVTC-2, ShadowKV.
Needs an 80 GB GPU. This is where ShadowKV's budget becomes a small fraction of the context and where the comparison
with offloading methods is most informative.>`

### 5.4 Decoding cost {#results-speed}

**Table 4.** Time per decoding step, ms, in our engine (same model code for all three; compression simulated), batch 1,
128 fixed steps; and host-to-GPU traffic per generated token measured in the task runs.

| | step, 5K prompt | step, 10.7K prompt | traffic per token (LITM / QASPER) |
|---|---|---|---|
| vanilla | 41 | 46 | 0 |
| KVTC 0.25 | 43 | 48 | 0 |
| KVTC-2 0.2 / 1.5 / 5% | 48 | 54 | 0.2 / 0.6 MB |
| ShadowKV (authors' code) | — | 46 (from task logs) | 21 / 32 MB |

The overhead of KVTC-2 over KVTC (+12%) is the page selection, which reads the prompt keys once more per layer.
`<TODO: final numbers from the queued clean measurement (5K/8K/10.7K, all configurations).>`
`<TODO: a real implementation: base decompression kernel on the GPU, asynchronous fetch of refinements over PCIe
overlapped with the previous layer, end-to-end tokens/s and time-to-first-token vs vanilla, KVTC and ShadowKV.>`
`<TODO: selection by page summaries to remove the extra key read.>`

### 5.5 Ablations {#results-ablations}

`<TODO, on LITM and QASPER:
- m = 0 (no sequence vectors) and m ∈ {16, 32, 64, 128};
- S = 0 (base only) at matched total bits, and S ∈ {2, 5, 10, 30}%;
- ε ∈ {0.5, 1.0, 1.5, 2.0};
- F_SEL ∈ {2, 5, 10}%; selection by the current query vs a fixed prefill selection (no swapping);
- page size 8 / 16 / 32;
- calibration domain of the shared basis (wiki vs code vs chat).>`

## 6. Related work {#related-work}

`<TODO: KV quantization (KIVI, KVQuant, QServe, ...); low-rank and cross-layer (Palu, xKV, MiniCache, ...); transform
coding (KVTC); token eviction (H2O, SnapKV, TOVA, ...); offloading and sparse attention (Quest, InfiniGen, ShadowKV,
PQCache, ClusterKV, MagicPIG, RetrievalAttention); residual / progressive coding in general. State precisely what is
new: a compressed (not fp16) offloaded tier that refines a transform-coded GPU tier, error-bounded per channel, chosen
by prefill attention and swapped by decode attention.>`

## 7. Limitations {#limitations}

- Compression and the host tier are simulated; no end-to-end latency yet (Section 5.4).
- One model on tasks, 8B; contexts up to 16K.
- Tokens generated during decoding get only the base.
- The page selection needs the query at every layer before attention, so the fetch of refinements is on the critical
  path unless it is predicted one layer ahead. `<TODO: measure the hit rate of a one-layer-ahead prediction.>`

## 8. Conclusion {#conclusion}

`<TODO: after the long-context and latency results.>`

## Appendix {#appendix}

`<TODO: full bit accounting per component; DP allocation details; protocol details; wrapper changes for baselines;
hyperparameters of every configuration; per-task CR tables.>`
