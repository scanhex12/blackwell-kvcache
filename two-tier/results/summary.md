# Results {#results}

Mean over sequences. Stored and on the GPU: measured bits per element, with the side data. dNLL: mean NLL of the 512 continuation tokens with the compressed prefix cache minus with the exact one; top10: over the 10% of tokens that depend on the prefix the most. Hit: the share of the selected pages that are stored. Fetched: new compressed refinement bytes per block of 8 tokens, K and V of all layers.

## llama3.1-8b {#llama31-8b}

Sequences: code 2, wiki 8

| Method | Stored, bits/elem | On the GPU, bits/elem | dNLL all | dNLL top10 | Hit | Fetched, KB per block |
|---|---|---|---|---|---|---|
| base 0.25 only | 0.293 | 0.293 | +0.0271 | 0.252 | — | — |
| KVTC 0.35 | 0.305 | — | +0.0775 | 0.503 | — | — |
| base 0.35 only | 0.410 | 0.410 | +0.0275 | 0.260 | — | — |
| KVTC 0.5 | 0.442 | — | +0.0558 | 0.358 | — | — |
| base 0.35, eps 1.5, S 5% | 0.474 | 0.410 | +0.0145 | 0.147 | 43% | 377 |
| base 0.25, eps 1.0, S 10% | 0.479 | 0.293 | +0.0076 | 0.083 | 62% | 990 |
| base 0.35, eps 1.5, S 10% | 0.535 | 0.410 | +0.0109 | 0.110 | 62% | 666 |
| base 0.35, eps 1.0, S 10% | 0.596 | 0.410 | +0.0089 | 0.090 | 62% | 989 |
| KVTC 0.75 | 0.661 | — | +0.0351 | 0.205 | — | — |
| base 0.25, eps 1.0, S 20% | 0.666 | 0.293 | +0.0020 | 0.043 | 79% | 1445 |
| base 0.35, eps 1.0, S 20% | 0.783 | 0.410 | +0.0032 | 0.049 | 79% | 1442 |

## qwen2.5-7b {#qwen25-7b}

Sequences: code 8, wiki 8

| Method | Stored, bits/elem | On the GPU, bits/elem | dNLL all | dNLL top10 | Hit | Fetched, KB per block |
|---|---|---|---|---|---|---|
| base 0.25 only | 0.289 | 0.289 | +0.0302 | 0.278 | — | — |
| KVTC 0.35 | 0.314 | — | +0.0799 | 0.583 | — | — |
| base 0.35 only | 0.375 | 0.375 | +0.0161 | 0.172 | — | — |
| base 0.35, eps 1.5, S 5% | 0.440 | 0.375 | +0.0101 | 0.119 | 42% | 158 |
| KVTC 0.5 | 0.443 | — | +0.0607 | 0.424 | — | — |
| base 0.25, eps 1.0, S 10% | 0.474 | 0.289 | +0.0118 | 0.123 | 59% | 399 |
| base 0.35, eps 1.5, S 10% | 0.502 | 0.375 | +0.0064 | 0.085 | 59% | 274 |
| base 0.35, eps 1.0, S 10% | 0.561 | 0.375 | +0.0053 | 0.069 | 59% | 402 |
| KVTC 0.75 | 0.661 | — | +0.0396 | 0.266 | — | — |
| base 0.25, eps 1.0, S 20% | 0.662 | 0.289 | +0.0088 | 0.092 | 74% | 585 |
| base 0.35, eps 1.0, S 20% | 0.748 | 0.375 | +0.0038 | 0.048 | 74% | 589 |
