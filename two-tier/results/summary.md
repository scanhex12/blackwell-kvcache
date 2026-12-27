# Results {#results}

Mean over sequences. Stored and on the GPU: measured bits per element, with the side data. dNLL: mean NLL of the 512 continuation tokens with the compressed prefix cache minus with the exact one; top10: over the 10% of tokens that depend on the prefix the most. Hit: the share of the selected pages that are stored. Fetched: new compressed refinement bytes per block of 8 tokens, K and V of all layers.

## qwen2.5-7b {#qwen25-7b}

Sequences: wiki 1

| Method | Stored, bits/elem | On the GPU, bits/elem | dNLL all | dNLL top10 | Hit | Fetched, KB per block |
|---|---|---|---|---|---|---|
| base 0.25 only | 0.289 | 0.289 | +0.0426 | 0.375 | — | — |
| KVTC 0.35 | 0.318 | — | +0.1009 | 0.625 | — | — |
| base 0.35 only | 0.377 | 0.377 | +0.0288 | 0.220 | — | — |
| base 0.35, eps 1.5, S 5% | 0.441 | 0.377 | +0.0244 | 0.182 | 48% | 178 |
| KVTC 0.5 | 0.445 | — | +0.0724 | 0.440 | — | — |
| base 0.25, eps 1.0, S 10% | 0.474 | 0.289 | +0.0141 | 0.114 | 72% | 491 |
| base 0.35, eps 1.5, S 10% | 0.504 | 0.377 | +0.0131 | 0.106 | 72% | 336 |
| base 0.35, eps 1.0, S 10% | 0.563 | 0.377 | +0.0108 | 0.103 | 72% | 494 |
| base 0.25, eps 1.0, S 20% | 0.661 | 0.289 | +0.0097 | 0.070 | 86% | 665 |
| KVTC 0.75 | 0.670 | — | +0.0654 | 0.374 | — | — |
| base 0.35, eps 1.0, S 20% | 0.750 | 0.377 | +0.0093 | 0.075 | 87% | 672 |
