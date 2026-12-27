# Results {#results}

Mean over sequences. Stored and on the GPU: measured bits per element, with the side data. dNLL: mean NLL of the 512 continuation tokens with the compressed prefix cache minus with the exact one; top10: over the 10% of tokens that depend on the prefix the most. Hit: the share of the selected pages that are stored. Fetched: new compressed refinement bytes per block of 8 tokens, K and V of all layers.

## qwen2.5-7b {#qwen25-7b}

Sequences: wiki 5

| Method | Stored, bits/elem | On the GPU, bits/elem | dNLL all | dNLL top10 | Hit | Fetched, KB per block |
|---|---|---|---|---|---|---|
| base 0.25 only | 0.289 | 0.289 | +0.0368 | 0.343 | — | — |
| KVTC 0.35 | 0.318 | — | +0.0919 | 0.711 | — | — |
| base 0.35 only | 0.376 | 0.376 | +0.0200 | 0.225 | — | — |
| base 0.35, eps 1.5, S 5% | 0.441 | 0.376 | +0.0133 | 0.153 | 50% | 166 |
| KVTC 0.5 | 0.445 | — | +0.0736 | 0.507 | — | — |
| base 0.25, eps 1.0, S 10% | 0.475 | 0.289 | +0.0143 | 0.110 | 67% | 419 |
| base 0.35, eps 1.5, S 10% | 0.503 | 0.376 | +0.0080 | 0.090 | 67% | 288 |
| base 0.35, eps 1.0, S 10% | 0.562 | 0.376 | +0.0096 | 0.082 | 67% | 423 |
| base 0.25, eps 1.0, S 20% | 0.662 | 0.289 | +0.0111 | 0.076 | 80% | 592 |
| KVTC 0.75 | 0.670 | — | +0.0546 | 0.334 | — | — |
| base 0.35, eps 1.0, S 20% | 0.749 | 0.376 | +0.0072 | 0.058 | 81% | 597 |
