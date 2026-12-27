# Results {#results}

Mean over sequences. Stored and on the GPU: measured bits per element, with the side data. dNLL: mean NLL of the 512 continuation tokens with the compressed prefix cache minus with the exact one; top10: over the 10% of tokens that depend on the prefix the most. Hit: the share of the selected pages that are stored. Fetched: new compressed refinement bytes per block of 8 tokens, K and V of all layers.

## qwen2.5-7b {#qwen25-7b}

Sequences: wiki 4

| Method | Stored, bits/elem | On the GPU, bits/elem | dNLL all | dNLL top10 | Hit | Fetched, KB per block |
|---|---|---|---|---|---|---|
| base 0.25 only | 0.289 | 0.289 | +0.0394 | 0.353 | — | — |
| KVTC 0.35 | 0.318 | — | +0.0927 | 0.701 | — | — |
| base 0.35 only | 0.375 | 0.375 | +0.0209 | 0.226 | — | — |
| base 0.35, eps 1.5, S 5% | 0.441 | 0.375 | +0.0149 | 0.150 | 49% | 164 |
| KVTC 0.5 | 0.445 | — | +0.0738 | 0.495 | — | — |
| base 0.25, eps 1.0, S 10% | 0.475 | 0.289 | +0.0152 | 0.103 | 65% | 411 |
| base 0.35, eps 1.5, S 10% | 0.503 | 0.375 | +0.0084 | 0.087 | 65% | 282 |
| base 0.35, eps 1.0, S 10% | 0.561 | 0.375 | +0.0110 | 0.078 | 65% | 414 |
| base 0.25, eps 1.0, S 20% | 0.662 | 0.289 | +0.0115 | 0.072 | 79% | 587 |
| KVTC 0.75 | 0.670 | — | +0.0554 | 0.331 | — | — |
| base 0.35, eps 1.0, S 20% | 0.748 | 0.375 | +0.0076 | 0.055 | 79% | 592 |
