# Results {#results}

Mean over sequences. Stored and on the GPU: measured bits per element, with the side data. dNLL: mean NLL of the 512 continuation tokens with the compressed prefix cache minus with the exact one; top10: over the 10% of tokens that depend on the prefix the most. Hit: the share of the selected pages that are stored. Fetched: new compressed refinement bytes per block of 8 tokens, K and V of all layers.

## qwen2.5-7b {#qwen25-7b}

Sequences: code 2, wiki 8

| Method | Stored, bits/elem | On the GPU, bits/elem | dNLL all | dNLL top10 | Hit | Fetched, KB per block |
|---|---|---|---|---|---|---|
| base 0.25 only | 0.289 | 0.289 | +0.0355 | 0.320 | — | — |
| KVTC 0.35 | 0.317 | — | +0.0994 | 0.719 | — | — |
| base 0.35 only | 0.376 | 0.376 | +0.0209 | 0.219 | — | — |
| base 0.35, eps 1.5, S 5% | 0.440 | 0.376 | +0.0141 | 0.157 | 42% | 163 |
| KVTC 0.5 | 0.444 | — | +0.0765 | 0.510 | — | — |
| base 0.25, eps 1.0, S 10% | 0.474 | 0.289 | +0.0156 | 0.146 | 59% | 414 |
| base 0.35, eps 1.5, S 10% | 0.502 | 0.376 | +0.0090 | 0.108 | 59% | 283 |
| base 0.35, eps 1.0, S 10% | 0.560 | 0.376 | +0.0076 | 0.090 | 59% | 417 |
| base 0.25, eps 1.0, S 20% | 0.661 | 0.289 | +0.0119 | 0.108 | 75% | 610 |
| KVTC 0.75 | 0.667 | — | +0.0527 | 0.333 | — | — |
| base 0.35, eps 1.0, S 20% | 0.747 | 0.376 | +0.0049 | 0.061 | 75% | 614 |
