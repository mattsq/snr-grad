# Factored gate variance

Seeds: 3. Learning rates: 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1. Each cell: mean ± standard error over seeds at the setting's best learning rate (lower is better), and the optimizer state in bytes per parameter byte. vs full: geometric mean over the task group of the cell divided by the full cell (below 1 = better).

## SNRAdamW

| Task | full | factored |
|---|---|---|
| lowrank_rotated | 0.3108 ± 0.0046 (lr 0.03; state 3.00x) | **0.3099 ± 0.0039 (lr 0.03; state 2.03x)** |
| lowrank_aligned | 0.3561 ± 0.0048 (lr 0.3; state 3.00x) | **0.352 ± 0.0021 (lr 0.1; state 2.03x)** |
| teacher_mlp | **0.2097 ± 0.0084 (lr 0.003; state 3.00x)** | 0.2119 ± 0.0094 (lr 0.003; state 2.07x) |
| noisy_labels | 1.474 ± 0.039 (lr 0.001; state 3.00x) | **1.473 ± 0.039 (lr 0.001; state 2.04x)** |
| markov_lm | **0.009347 ± 0.00015 (lr 0.01; state 3.00x)** | 0.009765 ± 0.00017 (lr 0.01; state 2.09x) |
| drift | **22.36 ± 6.1 (lr 0.1; state 3.00x)** | 22.36 ± 6.1 (lr 0.1; state 3.00x) |
| switch | 30.12 ± 3.8 (lr 0.3; state 3.00x) | **30.12 ± 3.8 (lr 0.3; state 3.00x)** |
| **vs full, stationary** | 1.000 | 1.008 |
| **vs full, non-stationary** | 1.000 | 1.000 |
| **vs full, all** | 1.000 | 1.006 |

## SNRMuon column

| Task | full | factored |
|---|---|---|
| lowrank_rotated | 0.3139 ± 0.0031 (lr 1; state 3.00x) | **0.3135 ± 0.0029 (lr 1; state 2.03x)** |
| lowrank_aligned | 0.1821 ± 0.0021 (lr 0.1; state 3.00x) | **0.1692 ± 0.0019 (lr 0.1; state 2.03x)** |
| teacher_mlp | **0.1974 ± 0.00067 (lr 0.1; state 3.00x)** | 0.1987 ± 0.0018 (lr 0.1; state 2.07x) |
| noisy_labels | 1.459 ± 0.039 (lr 0.03; state 3.00x) | **1.458 ± 0.039 (lr 0.03; state 2.04x)** |
| markov_lm | **0.007984 ± 0.00013 (lr 0.1; state 3.00x)** | 0.008376 ± 0.00011 (lr 0.1; state 2.09x) |
| drift | **15.51 ± 4.4 (lr 0.3; state 3.00x)** | 15.51 ± 4.4 (lr 0.3; state 3.00x) |
| switch | **7.227 ± 2.6 (lr 1; state 3.00x)** | 7.227 ± 2.6 (lr 1; state 3.00x) |
| **vs full, stationary** | 1.000 | 0.996 |
| **vs full, non-stationary** | 1.000 | 1.000 |
| **vs full, all** | 1.000 | 0.997 |

