# Results {#results}

Mean over sequences. Stored and on the GPU: measured bits per element, with the side data. dNLL: mean NLL of the 512 continuation tokens with the compressed prefix cache minus with the exact one; top10: over the 10% of tokens that depend on the prefix the most. Hit: the share of the selected pages that are stored. Fetched: new compressed refinement bytes per block of 8 tokens, K and V of all layers.

## qwen2.5-7b {#qwen25-7b}

Sequences: wiki 7

| Method | Stored, bits/elem | On the GPU, bits/elem | dNLL all | dNLL top10 | Hit | Fetched, KB per block |
|---|---|---|---|---|---|---|
| base 0.25 only | 0.289 | 0.289 | +0.0327 | 0.327 | — | — |
| KVTC 0.35 | 0.318 | — | +0.1030 | 0.770 | — | — |
| base 0.35 only | 0.376 | 0.376 | +0.0179 | 0.222 | — | — |
| base 0.35, eps 1.5, S 5% | 0.440 | 0.376 | +0.0109 | 0.152 | 47% | 165 |
| KVTC 0.5 | 0.445 | — | +0.0805 | 0.549 | — | — |
| base 0.25, eps 1.0, S 10% | 0.474 | 0.289 | +0.0141 | 0.138 | 63% | 419 |
| base 0.35, eps 1.5, S 10% | 0.502 | 0.376 | +0.0062 | 0.103 | 63% | 286 |
| base 0.35, eps 1.0, S 10% | 0.561 | 0.376 | +0.0065 | 0.094 | 63% | 421 |
| base 0.25, eps 1.0, S 20% | 0.661 | 0.289 | +0.0103 | 0.103 | 78% | 603 |
| KVTC 0.75 | 0.670 | — | +0.0571 | 0.358 | — | — |
| base 0.35, eps 1.0, S 20% | 0.747 | 0.376 | +0.0047 | 0.068 | 78% | 607 |
