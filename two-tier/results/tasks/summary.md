# Task results {#task-results}

results/tasks/summary.md: a table per model of the task scores of every method next to its compression ratio.

CR (as in KVTC): 16 bits over the measured bits per element of the sinks and the compressed tokens (the exact tail of
112..127 tokens is counted in neither); for the two-tier cache CR is of all it stores, and "GPU CR" of what stays on
the GPU. The scores of KVTC's table 2 (Llama 3.1 8B) are listed for reference where they exist.

## llama3.1-8b-base {#llama31-8b-base}

| Method | LITM | RULER-VT 8K | RULER-VT 32K | GSM8K | QASPER | MMLU | CR | GPU CR | Hit | Fetched, KB per token |
|---|---|---|---|---|---|---|---|---|---|---|
| vanilla (fp16) | 99.4 (n=500) | 99.9 (n=500) | 99.7 (n=200) | 56.6 (n=500) | 45.7 (n=221) | 59.6 (n=513) |  |  |  |  |
| KVTC 0.17 (ours, reimpl.) |  | 98.4 (n=200) |  |  |  |  | 149.2 |  |  |  |
| KVTC 0.178 (ours, reimpl.) |  |  |  | 55.2 (n=500) |  |  | 64.1 |  |  |  |
| KVTC 0.198 (ours, reimpl.) |  |  |  |  |  | 58.7 (n=513) | 64.7 |  |  |  |
| KVTC 0.22 (ours, reimpl.) | 79.4 (n=500) |  |  |  |  |  | 81.4 |  |  |  |
| KVTC 0.25 (ours, reimpl.) | 86.6 (n=500) | 99.2 (n=500) | 94.7 (n=200) | 54.4 (n=500) | 41.7 (n=221) | 59.8 (n=513) | 71.9/106.0/179.7/50.9/71.4/54.1 |  |  |  |
| KVTC 0.279 (ours, reimpl.) |  |  |  |  | 42.7 (n=221) |  | 64.5 |  |  |  |
| KVTC 0.283 (ours, reimpl.) | 92.0 (n=500) |  |  |  |  |  | 64.9 |  |  |  |
| KVTC 0.35 (ours, reimpl.) | 95.8 (n=500) |  |  |  | 44.8 (n=221) |  | 52.4/51.5 |  |  |  |
| KVTC 0.416 (ours, reimpl.) |  | 99.6 (n=500) |  |  |  |  | 63.7 |  |  |  |
| KVTC 0.5 (ours, reimpl.) | 98.8 (n=500) | 99.6 (n=500) |  | 56.0 (n=500) | 44.7 (n=221) | 62.8 (n=513) | 37.0/53.5/29.8/36.1/30.8 |  |  |  |
| KVTC 1.0 (ours, reimpl.) | 99.4 (n=500) | 99.8 (n=500) |  | 57.6 (n=500) | 44.9 (n=221) | 60.6 (n=513) | 18.8/26.5/16.4/18.2/16.6 |  |  |  |
| KVTC 1.03 (ours, reimpl.) |  |  |  | 59.0 (n=500) |  |  | 15.8 |  |  |  |
| KVTC 1.04 (ours, reimpl.) |  |  |  |  |  | 61.6 (n=513) | 15.9 |  |  |  |
| KVTC 1.14 (ours, reimpl.) |  |  |  |  | 47.0 (n=221) |  | 15.6 |  |  |  |
| KVTC 1.175 (ours, reimpl.) | 99.4 (n=500) |  |  |  |  |  | 15.4 |  |  |  |
| KVTC 1.37 (ours, reimpl.) |  | 99.9 (n=500) |  |  |  |  | 15.9 |  |  |  |
| KVTC 1.66 (ours, reimpl.) |  | 99.9 (n=500) |  |  |  |  | 11.6 |  |  |  |
| KVTC-2 (all on GPU) base 0.15, eps 1.5, S 3% | 95.6 (n=500) | 99.1 (n=500) |  | 55.4 (n=500) |  |  | 64.0/75.6/46.6 |  |  |  |
| KVTC-2 (all on GPU) base 0.15, eps 1.5, S 3%, SnapKV 8/7, page 32 | 99.4 (n=500) | 99.5 (n=500) |  |  |  |  | 63.2/77.3 |  |  |  |
| KVTC-2 (all on GPU) base 0.25, eps 1.0, S 10% | 99.6 (n=500) | 99.8 (n=500) |  | 57.6 (n=500) | 45.6 (n=221) | 61.0 (n=513) | 31.9/35.1/27.3/34.6/31.3 |  |  |  |
| KVTC-2 (all on GPU) base 0.2, eps 1.5, S 5% | 98.6 (n=500) | 99.7 (n=500) |  | 55.4 (n=500) | 44.0 (n=221) | 61.4 (n=513) | 50.4/59.2/38.5/56.0/43.5 |  |  |  |
| KVTC-2 (all on GPU) base 0.5, eps 1.0, S 30% | 99.4 (n=500) | 99.8 (n=500) |  | 54.0 (n=500) | 44.8 (n=221) | 60.0 (n=513) | 14.1/15.9/14.2/14.8/15.7 |  |  |  |
| two-tier base 0.12, eps 2.0, S 2% | 86.0 (n=500) |  |  |  | 41.6 (n=221) |  | 80.7/97.0 | 90.7/106.1 | 16%/18% | 59/124 |
| two-tier base 0.15, eps 1.5, S 3% | 95.4 (n=500) |  |  |  | 43.8 (n=221) |  | 64.0/74.0 | 78.8/90.2 | 21%/24% | 132/343 |
| two-tier base 0.25, eps 1.0, S 10% | 99.4 (n=500) | 99.8 (n=500) |  | 58.4 (n=500) | 44.5 (n=221) | 61.6 (n=513) | 31.9/35.1/27.4/34.6/31.2 | 53.6/67.8/40.7/58.3/44.0 | 46%/73%/48%/56%/30% | 496/1000/47/1499/42 |
| two-tier base 0.2, eps 1.5, S 5% | 98.8 (n=500) | 99.7 (n=500) |  | 56.0 (n=500) | 44.2 (n=221) | 61.6 (n=513) | 50.4/59.2/38.5/56.0/43.5 | 65.0/86.3/46.9/72.0/51.8 | 30%/51%/31%/36%/17% | 201/423/18/576/14 |
| two-tier base 0.5, eps 1.0, S 30% | 99.4 (n=500) | 99.8 (n=500) |  | 56.8 (n=500) | 45.1 (n=221) | 62.2 (n=513) | 14.1/15.9/14.3/14.8/15.7 | 29.1/29.9/25.2/30.6/26.4 | 76%/93%/74%/90%/65% | 955/1444/79/2755/103 |
| KIVI 2-bit (official code) | 84.2 (n=500) | 98.8 (n=500) |  | 51.4 (n=500) | 45.2 (n=221) | 59.6 (n=513) | 5.3/5.3/5.3/5.3/5.3 |  |  |  |
| ShadowKV (official code) | 99.6 (n=500) | 99.8 (n=500) |  |  | 44.2 (n=221) |  | 1.4/1.4/1.5 | 4.3/5.0/5.6 |  | 21119/29190/31981 |
| xKV-4, ranks 512/768 (official code) | 99.2 (n=500) | 99.6 (n=500) |  | 56.2 (n=500) | 43.7 (n=221) | 59.5 (n=513) | 3.5/4.2/1.0/4.9/1.1 |  |  |  |
| kvtc2s:0.08:1.5:0.02:auto:int8:shared:v4 |  | 83.0 (n=200) |  |  |  |  | 146.8 |  |  |  |
| kvtc2s:0.12:1.5:0.02:auto:int8:shared:v4 | 85.0 (n=500) |  |  |  | 44.5 (n=221) |  | 97.0/100.9 |  |  |  |
| kvtc2s:0.15:1.5:0.03:0:none:shared | 64.6 (n=500) |  |  |  |  |  | 85.1 |  |  |  |
| kvtc2s:0.15:1.5:0.03:auto:int8:shared:v4 | 94.0 (n=500) | 98.7 (n=500) | 97.8 (n=200) | 53.6 (n=500) | 44.6 (n=221) | 60.8 (n=513) | 80.5/104.0/193.6/54.3/80.5/59.0 |  |  |  |
| kvtc2s:0.18:1.5:0:auto:int8:shared:v4 | 95.2 (n=500) |  |  |  |  |  | 80.8 |  |  |  |
| kvtc2s:0.25:1.0:0.1:auto:int8:shared:v4 | 99.2 (n=500) |  |  |  |  |  | 41.1 |  |  |  |
| kvtc2s:0.2:1.5:0.05:auto:int8:shared:v4 | 98.6 (n=500) |  |  |  | 44.3 (n=221) |  | 63.7/58.9 |  |  |  |

Several numbers in a cell: per task, in the order of the columns. KVTC, table 2, Llama 3.1 8B:

| | LITM | RULER-VT 8K | RULER-VT 32K | GSM8K | QASPER | MMLU |
|---|---|---|---|---|---|---|
| vanilla | 99.4 | 99.8 |  | 56.8 | 40.4 | 60.5 |
| kvtc16x | 99.3 | 99.1 |  | 56.9 | 40.7 | 60.1 |
| kvtc64x | 90.2 | 95.9 |  | 57.2 | 37.8 | 60.7 |

## qwen3.5-9b-base {#qwen35-9b-base}

| Method | LITM | RULER-VT 8K | RULER-VT 32K | GSM8K | QASPER | MMLU | CR | GPU CR | Hit | Fetched, KB per token |
|---|---|---|---|---|---|---|---|---|---|---|
| vanilla (fp16) | 100.0 (n=500) | 100.0 (n=500) |  |  | 45.4 (n=221) |  |  |  |  |  |
| KVTC 0.25 (ours, reimpl.) | 67.2 (n=500) | 98.0 (n=500) |  |  | 39.2 (n=221) |  | 72.2/93.2/69.5 |  |  |  |
| KVTC 0.5 (ours, reimpl.) | 99.6 (n=500) | 99.8 (n=500) |  |  | 46.0 (n=221) |  | 36.9/46.4/35.3 |  |  |  |
| KVTC 1.0 (ours, reimpl.) | 99.6 (n=500) | 100.0 (n=500) |  |  | 45.2 (n=221) |  | 19.0/23.5/18.1 |  |  |  |
| KVTC-2 (all on GPU) base 0.15, eps 1.5, S 3%, SnapKV 8/7, page 32 | 80.0 (n=500) |  |  |  |  |  | 67.7 |  |  |  |
| KVTC-2 (all on GPU) base 0.25, eps 1.0, S 10% | 94.4 (n=500) | 99.9 (n=500) |  |  | 44.2 (n=221) |  | 33.0/35.0/34.7 |  |  |  |
| KVTC-2 (all on GPU) base 0.25, eps 1.0, S 10%, SnapKV 8/7, page 32 | 99.8 (n=500) |  |  |  |  |  | 33.9 |  |  |  |
| KVTC-2 (all on GPU) base 0.2, eps 1.5, S 5% | 70.8 (n=500) | 99.2 (n=500) |  |  | 42.6 (n=221) |  | 51.8/57.2/55.5 |  |  |  |
| KVTC-2 (all on GPU) base 0.2, eps 1.5, S 5%, SnapKV 8/7, page 32 | 98.6 (n=500) | 99.9 (n=500) |  |  |  |  | 52.0/58.8 |  |  |  |
| KVTC-2 (all on GPU) base 0.5, eps 1.0, S 30% | 99.8 (n=500) | 100.0 (n=500) |  |  | 45.3 (n=221) |  | 14.9/15.7/15.3 |  |  |  |

Several numbers in a cell: per task, in the order of the columns. KVTC, table 2, Llama 3.1 8B:

| | LITM | RULER-VT 8K | RULER-VT 32K | GSM8K | QASPER | MMLU |
|---|---|---|---|---|---|---|
| vanilla | 99.4 | 99.8 |  | 56.8 | 40.4 | 60.5 |
| kvtc16x | 99.3 | 99.1 |  | 56.9 | 40.7 | 60.1 |
| kvtc64x | 90.2 | 95.9 |  | 57.2 | 37.8 | 60.7 |

