# Results {#results}

Mean over sequences. Stored and on the GPU: measured bits per element, with the side data. dNLL: mean NLL of the 512 continuation tokens with the compressed prefix cache minus with the exact one; top10: over the 10% of tokens that depend on the prefix the most. Hit: the share of the selected pages that are stored. Fetched: new compressed refinement bytes per block of 8 tokens, K and V of all layers.

## qwen2.5-7b {#qwen25-7b}

Sequences: wiki 8

| Method | Stored, bits/elem | On the GPU, bits/elem | dNLL all | dNLL top10 | Hit | Fetched, KB per block |
|---|---|---|---|---|---|---|
| base 0.25 only | 0.289 | 0.289 | +0.0296 | 0.295 | — | — |
| KVTC 0.35 | 0.318 | — | +0.0941 | 0.706 | — | — |
| base 0.35 only | 0.376 | 0.376 | +0.0159 | 0.197 | — | — |
| base 0.35, eps 1.5, S 5% | 0.440 | 0.376 | +0.0098 | 0.138 | 45% | 163 |
| KVTC 0.5 | 0.445 | — | +0.0736 | 0.509 | — | — |
| base 0.25, eps 1.0, S 10% | 0.474 | 0.289 | +0.0126 | 0.125 | 61% | 415 |
| base 0.35, eps 1.5, S 10% | 0.502 | 0.376 | +0.0055 | 0.093 | 61% | 284 |
| base 0.35, eps 1.0, S 10% | 0.561 | 0.376 | +0.0058 | 0.084 | 61% | 418 |
| base 0.25, eps 1.0, S 20% | 0.661 | 0.289 | +0.0095 | 0.093 | 76% | 603 |
| KVTC 0.75 | 0.670 | — | +0.0518 | 0.328 | — | — |
| base 0.35, eps 1.0, S 20% | 0.748 | 0.376 | +0.0043 | 0.060 | 77% | 608 |
