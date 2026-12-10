# Factored gate variance

Seeds: 3. Learning rates: 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1. Each cell: mean ± standard error over seeds at the setting's best learning rate (lower is better), and the optimizer state in bytes per parameter byte. vs full: geometric mean over the task group of the cell divided by the full cell (below 1 = better).

## SNRAdamW

| Task | full | factored | row | column |
|---|---|---|---|---|
| lowrank_rotated | 0.3108 ± 0.0046 (lr 0.03; state 3.00x) | 0.3099 ± 0.0039 (lr 0.03; state 2.03x) | 0.3088 ± 0.0028 (lr 0.03; state 2.02x) | **0.3055 ± 0.0036 (lr 0.03; state 2.02x)** |
| lowrank_aligned | 0.3561 ± 0.0048 (lr 0.3; state 3.00x) | 0.352 ± 0.0021 (lr 0.1; state 2.03x) | 0.3451 ± 0.0029 (lr 0.1; state 2.02x) | **0.3417 ± 0.0028 (lr 0.1; state 2.02x)** |
| teacher_mlp | 0.2097 ± 0.0084 (lr 0.003; state 3.00x) | 0.2119 ± 0.0094 (lr 0.003; state 2.07x) | **0.2041 ± 0.0096 (lr 0.003; state 2.04x)** | 0.2105 ± 0.015 (lr 0.003; state 2.05x) |
| noisy_labels | 1.474 ± 0.039 (lr 0.001; state 3.00x) | 1.473 ± 0.039 (lr 0.001; state 2.04x) | 1.473 ± 0.039 (lr 0.001; state 2.02x) | **1.471 ± 0.039 (lr 0.001; state 2.03x)** |
| markov_lm | **0.009347 ± 0.00015 (lr 0.01; state 3.00x)** | 0.009765 ± 0.00017 (lr 0.01; state 2.09x) | 0.01021 ± 0.0002 (lr 0.01; state 2.07x) | 0.01018 ± 0.00041 (lr 0.01; state 2.06x) |
| drift | 22.36 ± 6.1 (lr 0.1; state 3.00x) | 22.36 ± 6.1 (lr 0.1; state 3.00x) | **19.98 ± 5.4 (lr 0.1; state 2.00x)** | 22.36 ± 6.1 (lr 0.1; state 3.00x) |
| switch | 30.12 ± 3.8 (lr 0.3; state 3.00x) | 30.12 ± 3.8 (lr 0.3; state 3.00x) | **23.82 ± 4.3 (lr 0.1; state 2.00x)** | 30.12 ± 3.8 (lr 0.3; state 3.00x) |
| **vs full, stationary** | 1.000 | 1.008 | 1.005 | 1.006 |
| **vs full, non-stationary** | 1.000 | 1.000 | 0.841 | 1.000 |
| **vs full, all** | 1.000 | 1.006 | 0.955 | 1.004 |

## SNRMuon column

| Task | full | factored | row | column |
|---|---|---|---|---|
| lowrank_rotated | 0.3139 ± 0.0031 (lr 1; state 3.00x) | 0.3135 ± 0.0029 (lr 1; state 2.03x) | 0.3135 ± 0.0018 (lr 1; state 2.02x) | **0.3105 ± 0.003 (lr 1; state 2.02x)** |
| lowrank_aligned | 0.1821 ± 0.0021 (lr 0.1; state 3.00x) | 0.1692 ± 0.0019 (lr 0.1; state 2.03x) | **0.16 ± 0.0029 (lr 0.1; state 2.02x)** | 0.1985 ± 0.0044 (lr 0.1; state 2.02x) |
| teacher_mlp | **0.1974 ± 0.00067 (lr 0.1; state 3.00x)** | 0.1987 ± 0.0018 (lr 0.1; state 2.07x) | 0.2017 ± 0.0039 (lr 0.1; state 2.04x) | 0.2049 ± 0.0075 (lr 0.03; state 2.05x) |
| noisy_labels | 1.459 ± 0.039 (lr 0.03; state 3.00x) | **1.458 ± 0.039 (lr 0.03; state 2.04x)** | 1.461 ± 0.039 (lr 0.03; state 2.02x) | 1.46 ± 0.038 (lr 0.03; state 2.03x) |
| markov_lm | **0.007984 ± 0.00013 (lr 0.1; state 3.00x)** | 0.008376 ± 0.00011 (lr 0.1; state 2.09x) | 0.009203 ± 0.0003 (lr 0.1; state 2.07x) | 0.009703 ± 0.0002 (lr 0.1; state 2.06x) |
| drift | 15.51 ± 4.4 (lr 0.3; state 3.00x) | 15.51 ± 4.4 (lr 0.3; state 3.00x) | **14.8 ± 4.1 (lr 0.1; state 2.00x)** | 15.51 ± 4.4 (lr 0.3; state 3.00x) |
| switch | 7.227 ± 2.6 (lr 1; state 3.00x) | 7.227 ± 2.6 (lr 1; state 3.00x) | **4.786 ± 1.6 (lr 1; state 2.00x)** | 7.227 ± 2.6 (lr 1; state 3.00x) |
| **vs full, stationary** | 1.000 | 0.996 | 1.007 | 1.064 |
| **vs full, non-stationary** | 1.000 | 1.000 | 0.795 | 1.000 |
| **vs full, all** | 1.000 | 0.997 | 0.941 | 1.045 |

