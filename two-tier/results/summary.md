# Results {#results}

Mean over sequences. Stored and on the GPU: measured bits per element, with the side data. dNLL: mean NLL of the 512 continuation tokens with the compressed prefix cache minus with the exact one; top10: over the 10% of tokens that depend on the prefix the most. Hit: the share of the selected pages that are stored. Fetched: new compressed refinement bytes per block of 8 tokens, K and V of all layers.

## qwen2.5-7b {#qwen25-7b}

Sequences: code 3, wiki 8

| Method | Stored, bits/elem | On the GPU, bits/elem | dNLL all | dNLL top10 | Hit | Fetched, KB per block |
|---|---|---|---|---|---|---|
| base 0.25 only | 0.289 | 0.289 | +0.0327 | 0.299 | — | — |
| KVTC 0.35 | 0.316 | — | +0.0931 | 0.679 | — | — |
| base 0.35 only | 0.375 | 0.375 | +0.0190 | 0.201 | — | — |
| base 0.35, eps 1.5, S 5% | 0.440 | 0.375 | +0.0128 | 0.144 | 42% | 165 |
| KVTC 0.5 | 0.443 | — | +0.0713 | 0.479 | — | — |
| base 0.25, eps 1.0, S 10% | 0.475 | 0.289 | +0.0141 | 0.133 | 59% | 419 |
| base 0.35, eps 1.5, S 10% | 0.502 | 0.375 | +0.0082 | 0.099 | 59% | 288 |
| base 0.35, eps 1.0, S 10% | 0.561 | 0.375 | +0.0069 | 0.082 | 59% | 423 |
| base 0.25, eps 1.0, S 20% | 0.662 | 0.289 | +0.0107 | 0.099 | 75% | 616 |
| KVTC 0.75 | 0.665 | — | +0.0494 | 0.314 | — | — |
| base 0.35, eps 1.0, S 20% | 0.748 | 0.375 | +0.0045 | 0.057 | 75% | 621 |
