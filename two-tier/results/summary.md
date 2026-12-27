# Results {#results}

Mean over sequences. Stored and on the GPU: measured bits per element, with the side data. dNLL: mean NLL of the 512 continuation tokens with the compressed prefix cache minus with the exact one; top10: over the 10% of tokens that depend on the prefix the most. Hit: the share of the selected pages that are stored. Fetched: new compressed refinement bytes per block of 8 tokens, K and V of all layers.

## llama3.1-8b {#llama31-8b}

Sequences: wiki 3

| Method | Stored, bits/elem | On the GPU, bits/elem | dNLL all | dNLL top10 | Hit | Fetched, KB per block |
|---|---|---|---|---|---|---|
| base 0.25 only | 0.293 | 0.293 | +0.0434 | 0.287 | — | — |
| KVTC 0.35 | 0.305 | — | +0.1048 | 0.650 | — | — |
| base 0.35 only | 0.410 | 0.410 | +0.0436 | 0.295 | — | — |
| KVTC 0.5 | 0.443 | — | +0.0718 | 0.447 | — | — |
| base 0.35, eps 1.5, S 5% | 0.473 | 0.410 | +0.0283 | 0.190 | 42% | 399 |
| base 0.25, eps 1.0, S 10% | 0.478 | 0.293 | +0.0192 | 0.121 | 64% | 1063 |
| base 0.35, eps 1.5, S 10% | 0.535 | 0.410 | +0.0215 | 0.138 | 64% | 711 |
| base 0.35, eps 1.0, S 10% | 0.595 | 0.410 | +0.0202 | 0.128 | 64% | 1062 |
| KVTC 0.75 | 0.664 | — | +0.0405 | 0.235 | — | — |
| base 0.25, eps 1.0, S 20% | 0.666 | 0.293 | +0.0087 | 0.057 | 83% | 1564 |
| base 0.35, eps 1.0, S 20% | 0.783 | 0.410 | +0.0094 | 0.060 | 83% | 1563 |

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
