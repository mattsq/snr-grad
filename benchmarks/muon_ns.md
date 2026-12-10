# Relaxed cubic Newton-Schulz (arXiv:2606.00371) in Muon and SNRMuon

## Step bound (`muon_update_gain`)

Largest singular value a step can have, in units of its lr, over all inputs (the bound the memory guard's `spectral_limit=1.25` is set against).

| Schedule | 3 steps | 4 steps | 5 steps | 6 steps | 7 steps |
|---|---|---|---|---|---|
| classical cubic | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| relaxed cubic | 1.3000 | 1.3000 | 1.3000 | 1.0000 | 1.0000 |
| quintic | 1.2024 | 1.2024 | 1.2024 | 1.2024 | 1.2024 |

## Orthogonalization error on synthetic matrices (5 steps)

256x256 matrices with singular values log-spaced from the given floor to 1, and a 256x1024 Gaussian matrix. rel. err = ||NS(X) - U V^T||_F / ||U V^T||_F; sigma range = smallest and largest singular value of NS(X) (1 is exact). float32 and bfloat16 arithmetic.

| Input | Schedule | rel. err fp32 | sigma range fp32 | rel. err bf16 | sigma range bf16 |
|---|---|---|---|---|---|
| logspace 7e-3 256x256 | classical cubic | 0.796 | 0.010 to 0.937 | 0.796 | 0.010 to 0.937 |
| logspace 7e-3 256x256 | relaxed cubic | 0.393 | 0.163 to 1.300 | 0.393 | 0.162 to 1.301 |
| logspace 7e-3 256x256 | quintic | 0.189 | 0.627 to 1.202 | 0.191 | 0.621 to 1.204 |
| logspace 1e-3 256x256 | classical cubic | 0.843 | 0.002 to 0.971 | 0.842 | 0.001 to 0.972 |
| logspace 1e-3 256x256 | relaxed cubic | 0.576 | 0.027 to 1.300 | 0.576 | 0.020 to 1.300 |
| logspace 1e-3 256x256 | quintic | 0.400 | 0.111 to 1.202 | 0.403 | 0.092 to 1.203 |
| logspace 1e-5 256x256 | classical cubic | 0.896 | 0.000 to 0.995 | 0.896 | 0.000 to 0.995 |
| logspace 1e-5 256x256 | relaxed cubic | 0.757 | 0.000 to 1.300 | 0.758 | 0.000 to 1.300 |
| logspace 1e-5 256x256 | quintic | 0.676 | 0.001 to 1.202 | 0.680 | 0.000 to 1.203 |
| gaussian 256x1024 | classical cubic | 0.578 | 0.238 to 0.622 | 0.579 | 0.238 to 0.622 |
| gaussian 256x1024 | relaxed cubic | 0.191 | 0.774 to 1.300 | 0.191 | 0.771 to 1.301 |
| gaussian 256x1024 | quintic | 0.154 | 0.683 to 1.134 | 0.152 | 0.685 to 1.147 |

## Orthogonalization error on SNRMuon's actual inputs (5 steps, float32)

Newton-Schulz inputs of every weight matrix at steps 10, 100 and the last step of one run per task (seed 0, the default SNRMuon's best lr), and the same for SNRMuon column with betas (0.95, 0.99), whose input is the first moment instead of the Adam ratio. Mean over matrices. sigma_min/sigma_max(X): input condition; <7e-3: share of the input's singular values below 7e-3 times the largest (the floor the relaxed schedule is designed for).

| Optimizer | Task | matrices | median sigma_min/sigma_max(X) | <7e-3 | rel. err classical cubic | rel. err relaxed cubic | rel. err quintic |
|---|---|---|---|---|---|---|---|
| SNRMuon | lowrank_rotated | 3 | 1.52e-04 | 9.4% | 0.725 | 0.306 | 0.233 |
| SNRMuon | lowrank_aligned | 3 | 1.56e-03 | 3.1% | 0.630 | 0.261 | 0.218 |
| SNRMuon | teacher_mlp | 9 | 2.26e-02 | 18.1% | 0.479 | 0.329 | 0.297 |
| SNRMuon | noisy_labels | 9 | 1.02e-01 | 5.4% | 0.439 | 0.248 | 0.214 |
| SNRMuon | markov_lm | 21 | 2.67e-02 | 3.1% | 0.521 | 0.229 | 0.203 |
| SNRMuon column, betas 0.95/0.99 | lowrank_rotated | 3 | 2.19e-04 | 14.1% | 0.720 | 0.332 | 0.245 |
| SNRMuon column, betas 0.95/0.99 | lowrank_aligned | 3 | 9.15e-05 | 25.5% | 0.766 | 0.386 | 0.266 |
| SNRMuon column, betas 0.95/0.99 | teacher_mlp | 9 | 6.88e-03 | 20.7% | 0.521 | 0.355 | 0.326 |
| SNRMuon column, betas 0.95/0.99 | noisy_labels | 9 | 9.75e-05 | 13.6% | 0.531 | 0.345 | 0.291 |
| SNRMuon column, betas 0.95/0.99 | markov_lm | 21 | 8.54e-08 | 22.3% | 0.640 | 0.409 | 0.316 |

## Cost per call (5 steps, float32, CPU, 4 threads)

Dominant matrix products: classical and relaxed cubic 10, quintic 15. For an m x n matrix (m >= n) a cubic step costs about 4 m n^2 flops and a quintic step 4 m n^2 + 2 n^3, so the quintic costs 1 + n / (2m) times as much: 1.5x for square matrices, 1.125x at 1:4. Median wall time in milliseconds over two interleaved rounds; CPU timings on a shared machine vary by about 20%.

| Shape | classical cubic | relaxed cubic | quintic | quintic / relaxed cubic, measured | flop ratio |
|---|---|---|---|---|---|
| 64x64 | 0.22 | 0.20 | 0.31 | 1.56x | 1.500x |
| 256x256 | 1.44 | 1.37 | 2.07 | 1.51x | 1.500x |
| 512x512 | 6.74 | 6.86 | 9.64 | 1.41x | 1.500x |
| 1024x1024 | 49.72 | 45.66 | 68.60 | 1.50x | 1.500x |
| 1024x4096 | 197.41 | 254.36 | 286.85 | 1.13x | 1.125x |
| 2048x2048 | 387.73 | 385.05 | 557.10 | 1.45x | 1.500x |

## Training

Seeds: 5. Learning rates: 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1. Each cell: mean ± standard error over seeds at the configuration's best learning rate (lower is better). Score: geometric mean over tasks of the cell divided by the best cell of its task (1.00 = best everywhere). vs base: geometric mean over tasks of the cell divided by its base configuration's cell (below 1 = the schedule beats its base's).

| Configuration | lowrank_rotated | lowrank_aligned | teacher_mlp | noisy_labels | markov_lm | score | vs base |
|---|---|---|---|---|---|---|---|
| Muon | 0.3356 ± 0.004 (lr 0.01) | 0.335 ± 0.0033 (lr 0.01) | 0.2418 ± 0.0077 (lr 0.01) | 1.489 ± 0.024 (lr 0.0003) | 0.01058 ± 0.0002 (lr 0.003) | 1.301 | - |
| Muon, relaxed cubic | 0.3369 ± 0.0041 (lr 0.01) | 0.3362 ± 0.0033 (lr 0.01) | 0.2364 ± 0.0095 (lr 0.01) | 1.502 ± 0.024 (lr 0.0003) | 0.01077 ± 0.00018 (lr 0.003) | 1.304 | 1.002 (vs Muon) |
| Muon, classical cubic | 0.3319 ± 0.0039 (lr 0.01) | 0.3314 ± 0.0033 (lr 0.01) | 0.2121 ± 0.0044 (lr 0.001) | 1.464 ± 0.024 (lr 0.0003) | 0.01087 ± 0.00017 (lr 0.003) | 1.264 | 0.972 (vs Muon) |
| SNRMuon | 0.3217 ± 0.0043 (lr 0.1) | 0.3475 ± 0.0034 (lr 0.3) | **0.1842 ± 0.0084 (lr 0.01)** | 1.481 ± 0.023 (lr 0.01) | 0.009157 ± 0.00025 (lr 0.01) | 1.194 | - |
| SNRMuon, relaxed cubic | 0.3325 ± 0.0041 (lr 0.1) | 0.3486 ± 0.0045 (lr 0.3) | 0.1899 ± 0.0066 (lr 0.01) | 1.479 ± 0.024 (lr 0.003) | 0.008587 ± 0.00018 (lr 0.01) | 1.195 | 1.000 (vs SNRMuon) |
| SNRMuon, quintic | 0.3342 ± 0.0045 (lr 0.1) | 0.3455 ± 0.0043 (lr 0.3) | 0.1872 ± 0.0096 (lr 0.01) | 1.494 ± 0.025 (lr 0.003) | 0.008951 ± 0.00024 (lr 0.01) | 1.203 | 1.007 (vs SNRMuon) |
| SNRMuon column, betas 0.95/0.99 | **0.3102 ± 0.0033 (lr 1)** | **0.1839 ± 0.0031 (lr 0.1)** | 0.1946 ± 0.0022 (lr 0.1) | **1.446 ± 0.023 (lr 0.03)** | 0.007673 ± 0.00021 (lr 0.1) | 1.014 | 0.849 (vs SNRMuon) |
| SNRMuon column, betas 0.95/0.99, relaxed cubic | 0.3316 ± 0.0039 (lr 1) | 0.2034 ± 0.0037 (lr 0.03) | 0.1942 ± 0.0084 (lr 0.03) | 1.45 ± 0.023 (lr 0.03) | **0.007565 ± 0.00018 (lr 0.1)** | 1.046 | 1.031 (vs SNRMuon column, betas 0.95/0.99) |
| SNRMuon column, betas 0.95/0.99, quintic | 0.3368 ± 0.0042 (lr 1) | 0.2102 ± 0.0031 (lr 0.03) | 0.1997 ± 0.0044 (lr 0.1) | 1.449 ± 0.023 (lr 0.03) | 0.007591 ± 0.00022 (lr 0.1) | 1.062 | 1.048 (vs SNRMuon column, betas 0.95/0.99) |
