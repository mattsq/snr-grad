# Batch size raised when the gate closes

3 seeds, 4 learning rates per optimizer (best per schedule), the same examples for every schedule. Each cell: final metric, mean ± standard error (lower is better), the optimizer steps taken and the final batch.

## SNRAdamW

| Task | fixed 32 | fixed 128 | step ramp | distance ramp | gate trigger |
|---|---|---|---|---|---|
| lowrank_rotated | **0.3108 ± 0.0046 (1500 steps, B 32)** | 0.3592 ± 0.005 (375 steps, B 128) | 0.3408 ± 0.0059 (875 steps, B 128) | **0.3108 ± 0.0046 (1500 steps, B 32)** | **0.3108 ± 0.0046 (1500 steps, B 32)** |
| lowrank_aligned | **0.4217 ± 0.0014 (1500 steps, B 32)** | 0.7665 ± 0.0081 (375 steps, B 128) | 0.4773 ± 0.0045 (875 steps, B 128) | 0.4573 ± 0.0026 (1000 steps, B 64) | **0.4217 ± 0.0014 (1500 steps, B 32)** |
| teacher_mlp | **0.2097 ± 0.0084 (1500 steps, B 32)** | 0.2282 ± 0.016 (375 steps, B 128) | 0.2118 ± 0.0088 (875 steps, B 128) | 0.2122 ± 0.011 (1135 steps, B 32) | **0.2097 ± 0.0084 (1500 steps, B 32)** |
| noisy_labels | **1.474 ± 0.039 (1500 steps, B 32)** | 1.482 ± 0.041 (375 steps, B 128) | 1.489 ± 0.039 (875 steps, B 128) | 1.497 ± 0.042 (652 steps, B 53) | 1.48 ± 0.04 (1037 steps, B 53) |
| markov_lm | 0.009347 ± 0.00015 (800 steps, B 32) | 0.009989 ± 0.00034 (200 steps, B 128) | **0.006165 ± 0.0001 (468 steps, B 32)** | 0.009347 ± 0.00015 (800 steps, B 32) | 0.009347 ± 0.00015 (800 steps, B 32) |
| **metric vs fixed 32** | 1.000 | 1.197 | 0.965 | 1.022 | 1.001 |
| **steps vs fixed 32** | 1.00 | 0.25 | 0.58 | 0.77 | 0.94 |

## SNRMuon column

| Task | fixed 32 | fixed 128 | step ramp | distance ramp | gate trigger |
|---|---|---|---|---|---|
| lowrank_rotated | **0.3668 ± 0.0069 (1500 steps, B 32)** | 0.4194 ± 0.0095 (375 steps, B 128) | 0.4068 ± 0.01 (875 steps, B 128) | **0.3668 ± 0.0069 (1500 steps, B 32)** | 0.3929 ± 0.0089 (1001 steps, B 43) |
| lowrank_aligned | 0.1821 ± 0.0021 (1500 steps, B 32) | 0.3412 ± 0.0023 (375 steps, B 128) | 0.1876 ± 0.0014 (875 steps, B 128) | 0.1821 ± 0.0021 (1478 steps, B 43) | **0.1819 ± 0.0019 (1080 steps, B 53)** |
| teacher_mlp | 0.1974 ± 0.00067 (1500 steps, B 32) | 0.1882 ± 0.0048 (375 steps, B 128) | **0.187 ± 0.0051 (875 steps, B 128)** | 0.1974 ± 0.00067 (1500 steps, B 32) | 0.1965 ± 0.0012 (1446 steps, B 43) |
| noisy_labels | **1.459 ± 0.039 (1500 steps, B 32)** | 1.462 ± 0.039 (375 steps, B 128) | 1.465 ± 0.039 (875 steps, B 128) | 1.466 ± 0.039 (937 steps, B 53) | 1.467 ± 0.039 (941 steps, B 53) |
| markov_lm | 0.007984 ± 0.00013 (800 steps, B 32) | 0.009694 ± 0.00043 (200 steps, B 128) | **0.006279 ± 0.00037 (468 steps, B 32)** | 0.007984 ± 0.00013 (800 steps, B 32) | 0.007984 ± 0.00013 (800 steps, B 32) |
| **metric vs fixed 32** | 1.000 | 1.200 | 0.969 | 1.001 | 1.014 |
| **steps vs fixed 32** | 1.00 | 0.25 | 0.58 | 0.92 | 0.80 |

