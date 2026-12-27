# Results {#results}

Mean over sequences. Stored and on the GPU: measured bits per element, with the side data. dNLL: mean NLL of the 512 continuation tokens with the compressed prefix cache minus with the exact one; top10: over the 10% of tokens that depend on the prefix the most. Hit: the share of the selected pages that are stored. Fetched: new compressed refinement bytes per block of 8 tokens, K and V of all layers.

## qwen2.5-7b {#qwen25-7b}

Sequences: wiki 2

| Method | Stored, bits/elem | On the GPU, bits/elem | dNLL all | dNLL top10 | Hit | Fetched, KB per block |
|---|---|---|---|---|---|---|
| base 0.25 only | 0.289 | 0.289 | +0.0308 | 0.331 | — | — |
| KVTC 0.35 | 0.318 | — | +0.0669 | 0.515 | — | — |
| base 0.35 only | 0.377 | 0.377 | +0.0188 | 0.210 | — | — |
| base 0.35, eps 1.5, S 5% | 0.442 | 0.377 | +0.0159 | 0.150 | 57% | 159 |
| KVTC 0.5 | 0.445 | — | +0.0436 | 0.321 | — | — |
| base 0.25, eps 1.0, S 10% | 0.475 | 0.289 | +0.0113 | 0.091 | 74% | 405 |
| base 0.35, eps 1.5, S 10% | 0.504 | 0.377 | +0.0112 | 0.106 | 74% | 277 |
| base 0.35, eps 1.0, S 10% | 0.562 | 0.377 | +0.0097 | 0.084 | 74% | 407 |
| base 0.25, eps 1.0, S 20% | 0.661 | 0.289 | +0.0095 | 0.073 | 85% | 546 |
| KVTC 0.75 | 0.670 | — | +0.0371 | 0.259 | — | — |
| base 0.35, eps 1.0, S 20% | 0.749 | 0.377 | +0.0077 | 0.060 | 85% | 550 |
