# Tuning the gate

Part of the [snr-grad documentation](../README.md#documentation).

The first part of this page summarizes what controlled sweeps found about the gate's
hyperparameters, ending with [recommended starting points](#recommended-starting-points).
The second part is a [playbook](#experimental-design-playbook-finding-ideal-snr-settings)
for a broader experiment program to find and validate better defaults.

## Hyperparameter tuning notes

Empirical results from controlled sweeps on sparse linear regression (d=200, k=5, n=100, high noise). See [`studies/hyperparameter_study/`](../studies/hyperparameter_study/) for full experiment code and data.

### `lambda_pop` (regularization strength)

`lambda_pop` controls how aggressively the gate suppresses noisy parameters. For the SNR gate, `q = 0.5` when `m^2/s = lambda_pop`, so it directly sets the decision boundary.

- **Soft gate:** robust across `lambda_pop` 0.01--2.0 (best around 0.5). Degrades when `lambda_pop >= 10` as it starts suppressing signal.
- **SNR gate:** U-shaped response; too low (0.01) leaves noise ungated, too high (100) suppresses signal. Best around 5.0 in this regime.
- The soft gate achieves much better signal/noise separation (noise gates near zero) because its `relu` threshold creates a hard floor. The SNR gate never fully zeros out noise parameters.

### `alpha` (leave-one-out threshold)

`alpha` plays different roles depending on the gate type:

- **Soft gate:** `alpha` sets the threshold `m^2 > alpha * s` below which parameters are fully gated off. Best at `alpha` = 1.0--2.0; too low (0.1) under-thresholds, too high (5.0) over-thresholds and increases variance across seeds.
- **SNR gate:** `alpha` multiplies `lambda_pop` in the denominator (`alpha * lambda_pop * s`), so it's effectively a second scaling knob. Varying `alpha` with fixed `lambda_pop` produces the same effect as varying `lambda_pop` with fixed `alpha`.

### `rho` (variance EMA decay)

`rho` controls the effective memory window for gradient variance estimation: `1/(1-rho)` steps.

- Higher `rho` gives smoother, lower-variance estimates at the cost of slower adaptation.
- **Soft gate:** best at `rho` = 0.995. Slight degradation at 0.999 suggests over-smoothing.
- **SNR gate:** monotonically improves up to `rho` = 0.999 in stationary settings.
- Under distribution shift, `rho` = 0.999 takes ~250 steps to re-adapt vs ~50 for `rho` = 0.95. Choose lower `rho` if non-stationarity is expected.
- Two 2026 papers on Adam's `beta2` point the same way for a memory of this kind. *Adapt or Forget* ([arXiv:2605.04269](https://arxiv.org/abs/2605.04269)) shows a noise-drift tradeoff: long averaging helps when noise dominates and hurts when the objective drifts. *Second-Moment Memory in Coordinatewise Adam* ([arXiv:2608.15824](https://arxiv.org/abs/2608.15824)) shows that a long second-moment memory can slow progress even with finite-variance noise. Both are about Adam's `beta2`, not the gate's `rho`, so they support the advice above by analogy only. See also the [Adam spikes notes](adam-spikes-literature.md).

### `alpha="finite"` (finite-dataset correction)

The correction `alpha = b/(n-b)` accounts for data reuse in finite datasets:

- **Small datasets (n < 500):** `"online"` (alpha=1.0) slightly outperforms `"finite"` -- the correction over-adjusts when data is scarce.
- **Large datasets (n >= 2000):** `"finite"` wins (e.g., 10.9 vs 12.5 MSE at n=10000) as the `b/(n-b)` term properly compensates for batch overlap.
- Rule of thumb: use `alpha="finite"` when `dataset_size / batch_size > 50`.

### Interaction with learning rate

SNR gating benefits increase with higher learning rates. Across 262 sweep trials on three benchmarks, SNR won 84% of trials at `lr > 3e-3` vs 67% at `lr < 1e-3`. Higher learning rates amplify gradient noise, giving the gate more room to suppress noisy updates. If using SNR gating, you can push `lr` slightly higher than you would with plain AdamW.

### Recommended starting points

| Setting | Conservative default | Notes |
|---------|---------------------|-------|
| `gate` | `"snr"` | More robust; switch to `"soft"` for peak performance with tuning |
| `lambda_pop` | 1.0 | Increase for noisier problems, decrease for cleaner signal |
| `alpha` | `"online"` | Use `"finite"` for large finite datasets with high reuse |
| `rho` | 0.99 | Increase to 0.995 for stationary problems; decrease to 0.95 for non-stationary |

## Experimental design playbook: finding ideal SNR settings

This section outlines a rigorous experiment program to identify strong default SNR parameters, understand when they transfer, and map interactions with optimizer, schedule, and data properties.

### 1) Core hypotheses to test

1. There is no single globally-optimal `lambda_pop` / `alpha`; best settings depend on gradient noise scale, effective batch size, and data anisotropy.
2. `gate="snr"` should be more robust across tasks than `"soft"`/`"hard"`, with slightly lower peak performance in highly structured regimes.
3. Matrix-aware variants (`RotatedSNRAdamW`, `SpectralSNRMuon`) should dominate only when gradient covariance is strongly structured and low-rank.
4. Finite-dataset correction (`alpha="finite"`) should help most in small-`n`, high-reuse regimes and can over-regularize in large-`n` settings.

### 2) Factor space (what to sweep)

Use a staged DOE (design of experiments) strategy:

- **Stage A (screening):** broad Latin-hypercube / Sobol exploration.
- **Stage B (interaction):** factorial sweeps around top 10--20% configs.
- **Stage C (local refinement):** Bayesian optimization per task family.

Recommended factors:

- **SNR-specific:**
  - `gate` ∈ {`snr`, `soft`, `hard`}
  - `lambda_pop` ∈ logspace [1e-3, 1e2]
  - `alpha` ∈ {`online`, `finite`, numeric logspace [1e-3, 10]}
  - `rho` ∈ {0.9, 0.95, 0.99, 0.995, 0.999}
  - `gate_eps` ∈ {1e-14, 1e-12, 1e-10}
- **Base optimizer/training:**
  - `lr` (log sweep), `weight_decay`, `betas`, `eps`
  - scheduler type (cosine, linear, constant), warmup ratio
  - gradient clipping threshold, EMA/SWA on/off
- **Batching/noise controls:**
  - batch size, gradient accumulation, label noise, augmentation strength
- **Model/data structure:**
  - parameter count vs sample size ratio (overparameterization index)
  - input covariance condition number and feature correlation
  - target sparsity / low-rankness / rotation (aligned vs rotated signal)

### 3) Benchmark matrix (tasks x regimes)

For each domain, define low/medium/high-noise and low/medium/high-data regimes.

- **Synthetic controlled tasks** (must-have for mechanism clarity):
  - sparse linear regression (already in `benchmark.py`)
  - low-rank matrix recovery with anisotropy + random rotations (`benchmark_hard.py`)
  - heteroscedastic noise variants (feature-dependent variance)
- **Vision:** CIFAR-10/100 with ResNet-18/50 at multiple data fractions (10%, 50%, 100%).
- **NLP:** small transformer on WikiText-103 / OpenWebText subset; vary sequence length and token budget.
- **Tabular:** medium-scale UCI/OpenML tasks with correlated features.

Use at least 5 seeds for screening, then 10--20 seeds for final confirmation on shortlisted settings.

### 4) Measurement protocol (what to record every run)

Record both quality and mechanism metrics:

- **Primary outcomes:** best validation metric, final test metric, time-to-target, area under learning curve.
- **Stability:** divergence rate, NaN incidence, worst-seed percentile, variance across seeds.
- **Efficiency:** tokens/s or samples/s, wall-clock to target, extra optimizer overhead.
- **Gate diagnostics** (from `track_stats`):
  - `mean_gate`, gate quantiles, fraction of near-zero gates
  - layer-wise gate distributions
  - correlation of gate values with gradient norm and update norm
- **Noise diagnostics:** estimated gradient noise scale, signal/noise decomposition by layer.

Persist all metrics as structured tables (CSV/Parquet) keyed by: task, seed, step, and full hyperparameter config hash.

### 5) Statistical analysis plan

1. **Hierarchical mixed-effects model** across all runs:
   - response ~ SNR params + optimizer params + data descriptors + interactions + (1|task) + (1|seed)
2. **Global sensitivity analysis** (Sobol/functional ANOVA): rank which knobs matter most.
3. **Partial dependence / ICE plots:** identify monotonic vs non-monotonic ranges for `lambda_pop`, `rho`, and `alpha`.
4. **Regime clustering:** cluster tasks by gradient covariance statistics and fit per-cluster defaults.
5. **Pareto frontiers:** accuracy vs wall-clock vs stability; pick defaults on Pareto knee.

### 6) Practical output targets

Produce three deliverables:

- **Universal safe default** (max robustness): e.g., `gate="snr"`, conservative `lambda_pop`, high `rho`.
- **Regime-conditional defaults** keyed by measurable quantities:
  - small-data/high-noise
  - anisotropic low-rank structure
  - dense isotropic signal
- **Tuning recipe** (2--3 knobs only): ordered search over `lr` → `lambda_pop` → `rho`, with decision thresholds based on gate diagnostics.

### 7) Minimal reproducible execution plan for this repo

1. Extend existing benchmark scripts to emit per-step CSV logs (loss, metrics, `last_stats`).
2. Add sweep driver (Hydra/W&B/Optuna) with a shared config schema.
3. Run Stage A screening on:
   - `benchmark.py`
   - `benchmark_spectral.py`
   - `benchmark_hard.py`
4. Run Stage B focused factorial sweeps around top configs.
5. Fit analysis notebooks to produce:
   - interaction heatmaps (`lambda_pop` x `lr`, `rho` x batch size)
   - regime recommendation table
   - confidence intervals for suggested defaults.

`experiment_runner.py` covers part of steps 2 to 4: it runs `benchmark.py`,
`benchmark_spectral.py` and `benchmark_hard.py` with parameterized configs for the
`screening` and `interaction` stages, logs per-run summaries and writes a sweep manifest.

### 8) Decision criteria for “ideal” SNR parameters

Treat a setting as ideal only if it is:

- **Consistently strong:** top quartile mean performance across benchmark families.
- **Stable:** low variance and low failure rate across seeds.
- **Efficient:** no large wall-clock penalty for the achieved gain.
- **Interpretable:** gate statistics align with expected noise suppression behavior.

This prevents overfitting to one benchmark and yields deployable parameter guidance.
