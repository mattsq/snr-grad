# Defaults of RotatedSNRAdamW and SpectralSNRMuon

Seeds: 5. Learning rates: 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1. Each cell: mean ± standard error over seeds at the configuration's best learning rate (lower is better). Score: geometric mean over tasks of the cell divided by the best cell of its task (1.00 = best everywhere).

## RotatedSNRAdamW

| Task | soft / 0.95 (old default) | soft / 0.999 | snr / 0.95 (new default) | snr / 0.999 (SNRAdamW's) |
|---|---|---|---|---|
| lowrank_rotated | 0.3731 ± 0.015 (lr 0.3) | 0.3894 ± 0.016 (lr 0.3) | 0.3171 ± 0.0025 (lr 0.01) | **0.313 ± 0.0035 (lr 0.03)** |
| lowrank_aligned | **0.2486 ± 0.0019 (lr 0.3)** | 0.2629 ± 0.0026 (lr 0.3) | 0.3272 ± 0.0032 (lr 0.03) | 0.3302 ± 0.0037 (lr 0.03) |
| teacher_mlp | 0.2836 ± 0.012 (lr 0.1) | 0.2831 ± 0.011 (lr 0.1) | **0.208 ± 0.012 (lr 0.003)** | 0.2136 ± 0.015 (lr 0.003) |
| noisy_labels | 1.61 ± 0.02 (lr 0.1) | 1.602 ± 0.025 (lr 0.03) | 1.518 ± 0.025 (lr 0.001) | **1.49 ± 0.024 (lr 0.001)** |
| markov_lm | 0.02379 ± 0.00068 (lr 0.3) | 0.02496 ± 0.001 (lr 0.3) | **0.007351 ± 0.00021 (lr 0.01)** | 0.007782 ± 0.00022 (lr 0.01) |
| **score** | 1.416 | 1.456 | 1.063 | 1.076 |

## SpectralSNRMuon

| Task | soft / 0.95 (old default) | soft / 0.999 | snr / 0.95 (new default) | snr / 0.999 (SNRAdamW's) |
|---|---|---|---|---|
| lowrank_rotated | **0.3372 ± 0.004 (lr 0.03)** | 0.3375 ± 0.0039 (lr 0.03) | 0.3382 ± 0.004 (lr 0.03) | 0.3379 ± 0.004 (lr 0.03) |
| lowrank_aligned | **0.3365 ± 0.0034 (lr 0.03)** | 0.3368 ± 0.0028 (lr 0.03) | 0.3375 ± 0.0034 (lr 0.03) | 0.3373 ± 0.0032 (lr 0.03) |
| teacher_mlp | 0.2059 ± 0.012 (lr 0.003) | **0.2047 ± 0.014 (lr 0.003)** | 0.2433 ± 0.0077 (lr 0.03) | 0.2379 ± 0.017 (lr 0.003) |
| noisy_labels | 1.491 ± 0.024 (lr 0.001) | 1.503 ± 0.025 (lr 0.001) | **1.488 ± 0.024 (lr 0.001)** | 1.506 ± 0.025 (lr 0.001) |
| markov_lm | 0.01307 ± 0.00027 (lr 0.01) | 0.01351 ± 0.00033 (lr 0.01) | **0.01104 ± 0.00038 (lr 0.003)** | 0.0132 ± 0.00032 (lr 0.01) |
| **score** | 1.036 | 1.044 | 1.036 | 1.071 |

