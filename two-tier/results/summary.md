# Results {#results}

Mean over sequences. Stored and on the GPU: measured bits per element, with the side data. dNLL: mean NLL of the 512 continuation tokens with the compressed prefix cache minus with the exact one; top10: over the 10% of tokens that depend on the prefix the most. Hit: the share of the selected pages that are stored. Fetched: new compressed refinement bytes per block of 8 tokens, K and V of all layers.

## qwen2.5-7b {#qwen25-7b}

Sequences: code 5, wiki 8

| Method | Stored, bits/elem | On the GPU, bits/elem | dNLL all | dNLL top10 | Hit | Fetched, KB per block |
|---|---|---|---|---|---|---|
| base 0.25 only | 0.289 | 0.289 | +0.0316 | 0.292 | — | — |
| KVTC 0.35 | 0.315 | — | +0.0860 | 0.619 | — | — |
| base 0.35 only | 0.375 | 0.375 | +0.0178 | 0.189 | — | — |
| base 0.35, eps 1.5, S 5% | 0.440 | 0.375 | +0.0108 | 0.127 | 44% | 164 |
| KVTC 0.5 | 0.443 | — | +0.0661 | 0.441 | — | — |
| base 0.25, eps 1.0, S 10% | 0.474 | 0.289 | +0.0125 | 0.126 | 61% | 414 |
| base 0.35, eps 1.5, S 10% | 0.502 | 0.375 | +0.0070 | 0.089 | 61% | 284 |
| base 0.35, eps 1.0, S 10% | 0.561 | 0.375 | +0.0056 | 0.072 | 61% | 416 |
| base 0.25, eps 1.0, S 20% | 0.662 | 0.289 | +0.0096 | 0.094 | 76% | 600 |
| KVTC 0.75 | 0.663 | — | +0.0447 | 0.281 | — | — |
| base 0.35, eps 1.0, S 20% | 0.748 | 0.375 | +0.0037 | 0.049 | 76% | 604 |
