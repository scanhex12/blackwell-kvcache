# Results {#results}

Mean over sequences. Stored and on the GPU: measured bits per element, with the side data. dNLL: mean NLL of the 512 continuation tokens with the compressed prefix cache minus with the exact one; top10: over the 10% of tokens that depend on the prefix the most. Hit: the share of the selected pages that are stored. Fetched: new compressed refinement bytes per block of 8 tokens, K and V of all layers.

## qwen2.5-7b {#qwen25-7b}

Sequences: code 6, wiki 8

| Method | Stored, bits/elem | On the GPU, bits/elem | dNLL all | dNLL top10 | Hit | Fetched, KB per block |
|---|---|---|---|---|---|---|
| base 0.25 only | 0.289 | 0.289 | +0.0303 | 0.278 | — | — |
| KVTC 0.35 | 0.315 | — | +0.0822 | 0.603 | — | — |
| base 0.35 only | 0.375 | 0.375 | +0.0176 | 0.182 | — | — |
| base 0.35, eps 1.5, S 5% | 0.440 | 0.375 | +0.0109 | 0.124 | 43% | 161 |
| KVTC 0.5 | 0.443 | — | +0.0629 | 0.435 | — | — |
| base 0.25, eps 1.0, S 10% | 0.474 | 0.289 | +0.0121 | 0.123 | 60% | 405 |
| base 0.35, eps 1.5, S 10% | 0.502 | 0.375 | +0.0070 | 0.087 | 60% | 278 |
| base 0.35, eps 1.0, S 10% | 0.561 | 0.375 | +0.0057 | 0.071 | 60% | 408 |
| base 0.25, eps 1.0, S 20% | 0.662 | 0.289 | +0.0093 | 0.093 | 75% | 589 |
| KVTC 0.75 | 0.662 | — | +0.0421 | 0.276 | — | — |
| base 0.35, eps 1.0, S 20% | 0.748 | 0.375 | +0.0039 | 0.049 | 75% | 593 |
