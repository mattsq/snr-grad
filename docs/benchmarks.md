# Benchmarks

Part of the [snr-grad documentation](../README.md#documentation).

The repo includes benchmark scripts that can be run to reproduce all figures:

```bash
python benchmark.py           # SNRAdamW vs AdamW on sparse regression
python benchmark_muon.py      # SNRMuon vs SNRAdamW vs AdamW (two-layer network)
python benchmark_spectral.py  # RotatedSNRAdamW & SpectralSNRMuon vs baselines
python benchmark_hard.py      # Low-rank matrix recovery stress test
python benchmark_matrix_defaults.py    # Gate and beta2 defaults of the rotated and spectral classes (~20 min)
python benchmark_mars_snr.py  # MARSSNRAdamW & MARS+Caution vs baselines
python benchmark_adaptive_threshold.py  # Adaptive vs static gate under regime shifts
python benchmark_stability_plrf.py      # Stability sensors on PLRF spikes (~50 min; --quick)
python benchmark_stability_layers.py    # Curvature-proxy fidelity + simulator on an MLP
python plot_whitening.py                # Figures for the centered-whitening ablations
python benchmark_freeze.py              # Freeze vs baseline: memory, backward time, loss
python benchmark_grokfast.py            # Grokfast with and without the SNR gate
python benchmark_regimes.py             # Grokfast across dataset sizes and noise levels
python benchmark_schedulefree.py        # Schedule-free SNRAdamW vs AdamW schedules
python benchmark_schedulefree_decay.py  # Schedule-free weight decay at y or z (~40 min)
python benchmark_dopr.py                # DoPr on a test-time-feedback task (--quick)
python benchmark_dopr_existing.py       # DoPr on the sparse-regression task (--quick)
```

The centered-denominator studies (`benchmark_whitening.py`,
`benchmark_whitening_geometry.py`) take a task argument; their commands are in
[`benchmarks/whitening/README.md`](../benchmarks/whitening/README.md).

Contents:

- Core gate: [`benchmark.py`](#benchmarkpy----core-snr-gating-evaluation)
- Optimizer classes: [`benchmark_muon.py`](#benchmark_muonpy----snrmuon-hybrid-evaluation), [`benchmark_spectral.py`](#benchmark_spectralpy----spectral--rotated-optimizer-evaluation), [`benchmark_hard.py`](#benchmark_hardpy----low-rank-matrix-recovery-stress-test), [`benchmark_matrix_defaults.py`](#benchmark_matrix_defaultspy----defaults-of-the-rotated-and-spectral-classes), [`benchmark_factored_variance.py`](#benchmark_factored_variancepy----factored-gate-variance)
- Training options: [`benchmark_mars_snr.py`](#benchmark_mars_snrpy----mars--cautious-snr-evaluation), [`benchmark_adaptive_threshold.py`](#benchmark_adaptive_thresholdpy----adaptive-vs-static-gate-under-regime-shifts), [`benchmark_freeze.py`](#benchmark_freezepy----freezing-low-snr-parameters), [`benchmark_grokfast.py` and `benchmark_regimes.py`](#benchmark_grokfastpy-and-benchmark_regimespy----grokfast-and-the-data-regime), [`benchmark_schedulefree.py`](#benchmark_schedulefreepy----schedule-free-snradamw), [`benchmark_schedulefree_decay.py`](#benchmark_schedulefree_decaypy----weight-decay-at-y-or-z)
- Variance estimation: [`benchmark_variance_estimators.py`](#benchmark_variance_estimatorspy----variance-backend-comparison), [`benchmark_accumulation_variance.py`](#benchmark_accumulation_variancepy----gate-variance-from-gradient-accumulation)
- DoPr: [`benchmark_dopr.py` and `benchmark_dopr_existing.py`](#benchmark_doprpy-and-benchmark_dopr_existingpy----double-preconditioning)
- Stability sensing: [`benchmark_stability_plrf.py` and `benchmark_stability_layers.py`](#benchmark_stability_plrfpy-and-benchmark_stability_layerspy----curvature-aware-stability-sensing)
- Memory guard: studies E9 to E11 in [`studies/stability_study`](../studies/stability_study/README.md)

## `benchmark.py` -- Core SNR gating evaluation

Sparse linear regression (d=200, k=5 signal features, n=100 training samples, high noise). Demonstrates that SNR gating suppresses updates to the 195 irrelevant features while allowing signal features through. Compares both `"snr"` and `"soft"` gate types.

**Output:** `benchmarks/benchmark_main_*.png`, `benchmark_weights_*.png`, `benchmark_summary_*.png`

## `benchmark_muon.py` -- SNRMuon hybrid evaluation

Two-layer linear network so 2D weight matrices trigger Muon's Newton-Schulz orthogonalization path. Compares SNRMuon (gate after and before Newton-Schulz), SNRAdamW, and AdamW.

**Output:** `benchmarks/benchmark_muon_*.png`

## `benchmark_spectral.py` -- Spectral & rotated optimizer evaluation

Same two-layer sparse regression task, comparing RotatedSNRAdamW, SpectralSNRMuon (diagonal/full coefficients, Adam-normalised or gate singular values), SNRAdamW, and AdamW. Includes a per-seed heatmap showing improvement ratios vs AdamW.

**Output:** `benchmarks/benchmark_spectral_*.png`

## `benchmark_hard.py` -- Low-rank matrix recovery stress test

The most demanding benchmark. Recovers a rank-5 matrix in R^{100x100} from noisy observations with anisotropic input covariance (condition number 100). Tests both axis-aligned and randomly-rotated signal conditions to delineate when matrix-basis gating helps vs hurts.

Metrics tracked: relative Frobenius error, left/right singular subspace alignment, effective (stable) rank, and singular value spectrum of the learned matrix.

**Key finding:** RotatedSNRAdamW reduces Frobenius error by ~34% vs AdamW in the aligned+anisotropic regime, but per-coordinate methods are ~2x better when the signal is dense (rotated case). This clearly shows the matrix-basis methods are preconditioners for structured problems, not universal improvements.

**Output:** `benchmarks/benchmark_hardrot_*.png`

## `benchmark_matrix_defaults.py` -- Defaults of the rotated and spectral classes

Runs `RotatedSNRAdamW` and `SpectralSNRMuon` with the gate set to `"soft"` or `"snr"` and beta2 set to 0.95 or 0.999, each at its best learning rate from a grid of eight (3e-4 to 1), on five tasks with five seeds: low-rank matrix recovery with a dense or an axis-aligned target, MLP regression on a noisy teacher, MLP classification with 20% flipped training labels, and a one-block transformer on a random bigram chain.

| Setting | `RotatedSNRAdamW` score | `SpectralSNRMuon` score |
|---|---|---|
| `"soft"`, 0.95 (old default) | 1.42 | 1.04 |
| `"soft"`, 0.999 | 1.46 | 1.04 |
| `"snr"`, 0.95 (new default) | 1.06 | 1.04 |
| `"snr"`, 0.999 (as `SNRAdamW`) | 1.08 | 1.07 |

The score is the geometric mean over tasks of a setting's final error divided by the best setting's error on that task; 1.00 means best on every task. With `RotatedSNRAdamW` the `"snr"` gate wins four of the five tasks, by a factor of 3.2 on the language model; the `"soft"` gate wins only the axis-aligned low-rank task, and its best learning rates are 10 to 100 times larger. With `SpectralSNRMuon` the two gates tie overall: `"soft"` is better on the teacher regression and `"snr"` on the language model. Beta2 = 0.999 is no better than 0.95 for `RotatedSNRAdamW` and worse for `SpectralSNRMuon` on the language model. Both classes therefore default to `gate="snr"` and keep `betas=(0.9, 0.95)`. A learning rate tuned for `RotatedSNRAdamW` with the old `"soft"` default is likely too large for the new one.

**Output:** `benchmarks/matrix_defaults.md` (per-task table) and `benchmarks/matrix_defaults_results.json` (every run, with its learning curve)

## `benchmark_recent_papers.py` -- Three 2026 optimizer papers

Tests three methods from a December 2026 review of recent papers on the five tasks,
learning-rate grid and scoring of `benchmark_matrix_defaults.py`, with five seeds:

- **MoLS** ([arXiv:2605.05794](https://arxiv.org/abs/2605.05794)): per-module learning-rate
  multipliers `sqrt(S_ref / S_m)` from gradient SNR, measured once at 1% of training.
- **Magma** ([arXiv:2602.15322](https://arxiv.org/abs/2602.15322)): random masking of half
  of the matrix updates, the kept ones scaled by the momentum-gradient alignment.
- **NAMO and NAMO-D** ([arXiv:2602.17080](https://arxiv.org/abs/2602.17080)): Muon's
  orthogonalized momentum scaled by an Adam-style noise factor per matrix or per column.

MoLS and Magma were run as wrappers around AdamW and `SNRAdamW`, NAMO and NAMO-D as
standalone prototypes against plain Muon. "vs base" is the geometric mean over tasks of
the method's error divided by its base's error.

| Method | vs base |
|---|---|
| MoLS on AdamW / on `SNRAdamW` | 1.039 / 1.034 (worse) |
| Magma on AdamW / on `SNRAdamW` | 0.973 / 0.989 (better on two tasks, worse on the axis-aligned low-rank task) |
| NAMO / NAMO-D against Muon | 0.985 / 0.971 (better on three or four tasks, 7% on the language model) |
| `SNRMuon(noise_scale="column")` against `SNRMuon` | 0.904 |
| `SNRMuon(noise_scale="column", betas=(0.95, 0.99))` against `SNRMuon` | **0.849** |
| `SNRMuon(betas=(0.95, 0.99))` against `SNRMuon` (control) | 0.955 |

NAMO-D was the most consistent of the three, so its column scale became the
`noise_scale` option of `SNRMuon`. Combined with the gate it does much better than either
alone: with `betas=(0.95, 0.99)` it has the best overall score of the 18 configurations
(1.016), and against `SNRAdamW` it cuts the error on the axis-aligned low-rank task by
48% and on the language model by 15% (paired over seeds, t below -9 on both). Against
the default `SNRMuon` it is 6% worse on the teacher regression, within noise. The ungated NAMO-D step alone is 4% worse
than `SNRMuon`. On the dense low-rank task its best learning rate was the top of the grid,
1.0. Prototypes and deviations from the papers (parameter tensors as MoLS's modules,
Moonlight's update scale for Muon and NAMO) are listed in the script's docstring.

**Output:** `benchmarks/recent_papers.md` (per-task table) and `benchmarks/recent_papers_results.json` (every run)

## `benchmark_muon_ns.py` -- How much orthogonalization Muon needs

Tests the relaxed cubic Newton-Schulz schedule of
[arXiv:2606.00371](https://arxiv.org/abs/2606.00371) ("cubic5": five cubic steps, ten matrix
products, coefficients re-derived each step) against the classical cubic `1.5x - 0.5x^3`
that `SNRMuon` uses and Jordan et al.'s quintic that plain Muon uses (fifteen products),
in plain Muon, `SNRMuon` and `SNRMuon(noise_scale="column", betas=(0.95, 0.99))`. Tasks,
learning rates, seeds and scoring are those of `benchmark_recent_papers.py`, whose runs
of the three base configurations are reused.

Orthogonalization error, relative to the exact polar factor, on the Newton-Schulz inputs
of the benchmark tasks: classical cubic 0.45 to 0.87, relaxed cubic 0.23 to 0.43, quintic
0.20 to 0.33. On a 256x1024 Gaussian matrix the relaxed cubic lands every singular value
in `[0.774, 1.3]` as designed. Measured CPU time follows the flop count: the quintic takes
about 1.5x as long as either cubic on square matrices and 1.13x on a 1024x4096 matrix.

| Schedule change | vs base |
|---|---|
| Muon: quintic to relaxed cubic | 1.002 (tie, at two-thirds of the products) |
| Muon: quintic to classical cubic | 0.972 |
| `SNRMuon`: classical cubic to relaxed cubic / quintic | 1.000 / 1.007 |
| `SNRMuon` column, betas 0.95/0.99: classical cubic to relaxed cubic / quintic | 1.031 / 1.048 |

The paper's claim holds for plain Muon: the cheaper schedule loses nothing against the
quintic. But more orthogonalization does not help on these tasks. The least orthogonal
schedule, the classical cubic, is as good or better in every family; in the best
configuration the gap comes from the two low-rank tasks (7% and 11%), where the classical
cubic's damping of small singular values seems to help. `SNRMuon` keeps
`ns_schedule="cubic"`. The relaxed cubic's step bound is 1.3 lr_eff, above the memory
guard's default `spectral_limit=1.25` (quintic 1.2024, classical cubic 1).

**Output:** `benchmarks/muon_ns.md` (diagnostics and per-task table) and `benchmarks/muon_ns_results.json` (every run)

## `benchmark_mars_snr.py` -- MARS & Cautious SNR evaluation

Sparse linear regression (d=200, k=5 signal features, n=100 training samples, high noise) comparing MARSSNRAdamW (with and without Caution), SNRAdamW, and standard AdamW. Every arm uses the same learning rate (0.1) over five seeds; no rate is tuned per arm. Mean final test MSE, against an irreducible 9: AdamW 45.5, SNRAdamW 32.3, MARSSNRAdamW 30.8, and MARSSNRAdamW with Caution 28.5. Caution gave the lowest test MSE on all five seeds. An earlier version multiplied the stored momentum by the caution mask instead of masking the update; that version gave 34.6, worse than MARSSNRAdamW without Caution.

**Output:** `benchmarks/benchmark_mars_curves.png`, `benchmarks/benchmark_mars_weights.png`, `benchmarks/benchmark_mars_summary.png`

## `benchmark_variance_estimators.py` -- Variance-backend comparison

Compares how `grad_variances` is supplied to the SNRAdamW gate -- EMA-only (baseline), exact per-sample variance every step, exact every 10 steps, the cheap microbatch (split-batch) estimator at K=2/K=4, and an adaptive `triggered` controller -- across **three regimes**, reporting test loss, probe budget, and ground-truth gate quality (signal-vs-noise separation and AUC, since the true signal coordinates are known). Run `python benchmark_variance_estimators.py` for all three, or `--task {stationary,drift,switch,all}`.

The internal EMA estimates variance *over time* via `s_t = rho*s_{t-1} + (1-rho)*(g_t - m_{t-1})^2`. This equals the within-batch sampling variance only when the gradient distribution is **stationary**. Its blind spot is non-stationarity: on a coordinate whose true gradient is large and *changing*, `(g_t - m_{t-1})^2` is inflated by the drift, so the EMA over-estimates variance there and the gate wrongly suppresses it. Exact and microbatch estimators measure variance *within the current batch* and are immune to this. So the real question is not "is exact better than the EMA?" but **"when is the EMA stale?"** -- exact/microbatch variance acts as a regime-change detector and short-horizon correction.

**When is the EMA stale? A staleness detector.** Probing exact variance periodically and comparing it to the internal EMA gives two cheap signals: the log-variance gap `|log s_exact - log s_ema|` and the gate impact `|q_exact - q_ema|`. They stay low when the EMA is well-calibrated and spike when it goes stale. Across regimes: the signal is highest under continuous **drift** (the EMA is perpetually behind), spikes at an abrupt **task switch**, and -- tellingly -- is also elevated during *early* "stationary" training, when feature learning makes gradients genuinely non-stationary, before settling.

![Staleness detector across regimes](../benchmarks/benchmark_variance_staleness.png)

**Stationary target (control):** the EMA is already well-calibrated, so exact-every-step tracks it closely and the high-variance microbatch estimators slightly *hurt* (they add noise where none is needed). EMA-only is the right default here.

![Variance backends, stationary regime: test loss](../benchmarks/benchmark_variance_stationary_curves.png)

**Non-stationary (drifting) target:** the signal coordinates oscillate, so their gradient is persistently large and time-varying. Here the EMA over-estimates signal-coordinate variance by roughly **10x** (`s_ema/s_exact` median ≈ 10) and throttles the signal (it applies a mean gate of ~0.14 to signal coords, vs ~0.28-0.50 for the within-batch estimators). The within-batch estimators recover a large chunk of that: **exact/step ≈ 17% lower tracking error than EMA-only, microbatch K=4 ≈ 14%, and even the cheap K=2 ≈ 5%**, with higher signal-vs-noise AUC. Note that exact-every-10 barely helps under *fast* drift -- a hybrid cadence must be tightened when the target moves quickly.

![Variance backends, drift regime: test loss relative to EMA](../benchmarks/benchmark_variance_drift_curves.png)

**Abrupt task switch:** the target's signal support is swapped at step 300 (a clean single regime-change event, standing in for curriculum boundaries, schedule changes, RL target syncs, or unfreezing). The EMA's variance state is calibrated to the old task and lags through the transition; the within-batch estimators recover faster (exact/step ≈ 24% lower tracking error, microbatch K=4 ≈ 16%).

![Variance backends, switch regime: test loss relative to EMA](../benchmarks/benchmark_variance_switch_curves.png)

**Adaptive `triggered` controller.** Rather than always probing, run EMA by default, probe exact every 20 steps, and -- when the gate divergence `|q_exact - q_ema|` *spikes* above its running baseline -- switch to exact variance for a short correction window. This recovers most of exact's regime-change benefit at a fraction of the probe budget: on the switch it gets **≈ 13% (vs exact's 24%) using ~390 probes instead of 600**, and on stationary it defers to the EMA and probes little (so it stays much closer to EMA than always-on exact does). The summary's third panel reports probes-per-run as the cost axis.

![Variance backends, switch regime: gate quality and cost](../benchmarks/benchmark_variance_switch_summary.png)

**Takeaway:** the EMA is a good, cheap default on stationary problems; an exact or microbatch within-batch estimate earns its cost precisely when the gradient distribution is non-stationary (drifting targets, abrupt switches, fast curriculum/schedule changes, strong transients) -- and a staleness-triggered controller can spend that cost only when it pays off. The cleaner research framing is **adaptive variance freshness**, not "better variance estimation."

**Output:** `benchmarks/benchmark_variance_{stationary,drift,switch}_{curves,summary}.png`, `benchmark_variance_staleness.png`

## `benchmark_accumulation_variance.py` -- Gate variance from gradient accumulation

Asks whether the variance of the `K` microbatch gradients of an accumulation loop should
replace the internal moving average in the gate. It runs `SNRAdamW` and
`SNRMuon(noise_scale="column", betas=(0.95, 0.99))` on the five tasks of
`benchmark_matrix_defaults.py` plus the drifting and switching regressions of
`benchmark_variance_estimators.py` (scored over the last 300 steps, or the 300 steps after
the switch), with 8 learning rates and 3 seeds, batch 32 per step in every arm. The
variance comes from the internal average (`ema`), from `K` = 2, 4 or 8 microbatches each
step (`accum K`), or from those estimates averaged by `grad_variance_smoothing`
(`accum K, smooth r`). About 40 minutes on 4 CPUs.

Error relative to `ema` (geometric mean over the task group; below 1 is better):

| Source | `SNRAdamW`, stationary | `SNRAdamW`, drift and switch | `SNRMuon` column, stationary | `SNRMuon` column, drift and switch |
|---|---|---|---|---|
| accum 2 | 1.026 | 0.865 | 1.092 | 0.989 |
| accum 4 | 1.034 | 0.618 | 1.062 | 0.904 |
| accum 8 | 1.006 | 0.568 | 1.048 | 0.889 |
| accum 4, smooth 0.9 | 0.982 | 0.525 | 1.012 | 0.772 |
| accum 8, smooth 0.9 | 0.982 | **0.503** | 1.009 | **0.762** |
| accum 4, smooth 0.99 | **0.980** | 0.873 | **0.992** | 0.825 |

- A fresh estimate each step is too noisy for stationary tasks, as in
  `benchmark_variance_estimators.py`, and the noise grows as `K` shrinks.
- Smoothing with 0.9 keeps the within-batch estimate's immunity to drift and removes most
  of its noise. The switch gain holds in every seed (error 0.19-0.43x of `ema` for
  `SNRAdamW`, 0.56-0.82x for `SNRMuon`); on the drifting target alone the seed errors
  overlap, but every seed improves (0.90-0.98x).
- Smoothing with 0.99 is slightly better on stationary tasks and lags after a switch.
- Runs took 2-4 times longer here because each microbatch is a separate call on a tiny CPU
  model. In a real accumulation loop the `K` backward passes already happen.

**Output:** `benchmarks/accumulation_variance.md`, `benchmarks/accumulation_variance_results.json`

## `benchmark_factored_variance.py` -- Factored gate variance

Compares `gate_variance="full"` with `"factored"` (row and column EMAs rebuilt as their
rank-one product) for `SNRAdamW` and `SNRMuon(noise_scale="column", betas=(0.95, 0.99))`, on
the seven tasks of `benchmark_accumulation_variance.py`, with 8 learning rates and 3 seeds.
It also records the optimizer state size. About 20 minutes on 4 CPUs.

| Task | `SNRAdamW` factored / full | `SNRMuon` column, factored / full |
|---|---|---|
| lowrank_rotated | 0.997 | 0.999 |
| lowrank_aligned | 0.989 | 0.929 |
| teacher_mlp | 1.010 | 1.007 |
| noisy_labels | 0.999 | 0.999 |
| markov_lm | 1.045 | 1.049 |
| **stationary (geometric mean)** | **1.008** | **0.996** |

- Optimizer state falls from 3.00x to 2.03-2.09x the parameter bytes.
- The transformer task (`markov_lm`) is worse in every seed (1.04-1.05x for `SNRAdamW`,
  1.02-1.08x for `SNRMuon`). It is the only task with attention and embedding matrices.
- The drifting and switching tasks use a 1 x 200 weight, for which the factored form is
  exact, so they show no difference.
- A first run also tried one value per row and one per column. Both were worse than the
  factored form on the stationary tasks (per column 1.06x full for `SNRMuon`) and were not
  kept.

**Output:** `benchmarks/factored_variance.md`, `benchmarks/factored_variance_results.json`

## `benchmark_adaptive_threshold.py` -- Adaptive vs static gate under regime shifts

A sparse linear regression (`d=200`, `k=5` true signal coordinates → 2.5% active fraction) on a deliberately **nonstationary** schedule: the noise level jumps at step 1000 and the signal support moves at step 2000. Because the true signal coordinates are known, the benchmark measures what mean gate alone cannot disambiguate -- not just binary active fraction, but **update-mass allocation**: the cumulative signal/noise update-mass ratio, precision@k (are the top-k `r=m²/s` coordinates the true signal?), and the distribution of `r` for signal vs noise coordinates.

**Key findings.**

1. *A quota is the wrong objective.* A plain `target_active_fraction` forces a fixed fraction active even when no coordinate deserves it. Excess test loss improves monotonically as the quota approaches the true 2.5% sparsity (and as `active_gate_threshold` drops), but the best quota only *matches* static SNR — it never beats it.
2. *Adaptive conservatism beats static.* Adding an absolute SNR floor (`min_snr_threshold`) turns the target into a cap: the controller stays maximally conservative when nothing clears the floor. This is the first adaptive config to beat static SNR's excess test loss, and the floor sweep shows a clear sweet spot (around `min_snr_threshold ≈ 1–2`). It also allocates relatively more update mass to signal coordinates than any quota config.
3. *Shocks should be conditional.* `shock_then_sparsify` opens its budget only when the top coordinates separate from the bulk, otherwise it just recalibrates faster — so it does not admit noise when a shift brings none.

The takeaway: tie the target to expected signal density, prefer a **cap + SNR floor** over a quota, and respond to regime shifts by recalibrating rather than automatically opening the gate.

![Adaptive vs static gate: allocation diagnostics](../benchmarks/benchmark_adaptive_threshold.png)

![Distribution of r by signal vs noise](../benchmarks/benchmark_adaptive_threshold_rdist.png)

![Sparsity and SNR-floor sweeps](../benchmarks/benchmark_adaptive_threshold_sweep.png)

**Output:** `benchmarks/benchmark_adaptive_threshold.png`, `benchmarks/benchmark_adaptive_threshold_rdist.png`, `benchmarks/benchmark_adaptive_threshold_sweep.png`

## `benchmark_freeze.py` -- Freezing low-SNR parameters

Runs each SNR-gated optimizer with `freeze=None` and with `freeze=FreezeConfig(...)` on an
overparameterized MLP that regresses onto a small, noisy, sparse target. Most of the network
is excess capacity, so its gates should collapse towards 0 and the freeze arm can disable
backward for those subgraphs. It reports peak memory, total backward time, final test loss
and the frozen fraction over time. See [Freezing](training-options.md#freezing-low-snr-parameters-to-save-backward-compute).

**Output:** `benchmarks/freeze_memory_time.png`

## `benchmark_grokfast.py` and `benchmark_regimes.py` -- Grokfast and the data regime

`benchmark_grokfast.py` compares AdamW, SNRAdamW, Grokfast alone and Grokfast with the SNR
gate on the sparse regression task of `benchmark.py` (d=200, k=5, n=100, high label noise).
`benchmark_regimes.py` sweeps the training set size from underdetermined to overdetermined
at low and high noise. Together they back the
[guidance on when to use Grokfast](training-options.md#important-guidance-the-underdetermined-vs-overdetermined-trade-off).

**Output:** `benchmarks/benchmark_grokfast_{curves,summary}.png`, `benchmarks/benchmark_regimes_comparison.png`

## `benchmark_schedulefree.py` -- Schedule-free SNRAdamW

Compares schedule-free SNRAdamW (`schedule_free=ScheduleFreeConfig()`) with AdamW at a flat
learning rate, AdamW with a cosine schedule, and SNRAdamW, on a deep ResNet-MLP that learns
nested concentric hyper-spherical shells. See
[ScheduleFree](training-options.md#schedulefree----iterate-averaging-without-lr-schedules).

**Output:** `benchmarks/benchmark_sf_{curves,summary}.png`

## `benchmark_schedulefree_decay.py` -- Weight decay at `y` or `z`

Tests the SF-NorMuon finding ([arXiv:2605.23061](https://arxiv.org/abs/2605.23061)) that
schedule-free weight decay evaluated at `y` breaks down in long runs while decay at `z`
does not. It trains the ResNet-MLP of `benchmark_schedulefree.py` on a fresh minibatch every
step for 10,000 steps, with `weight_decay=0.1`, 2 seeds, and
`ScheduleFreeConfig(weight_decay_at="y")` against `"z"`. It logs the test loss at the
averaged iterate `x`, `||z||` and the gap `||z - x|| / ||x||`
(`benchmarks/schedulefree_decay_results.json`). Test loss, mean of 2 seeds; chance is
ln 5 = 1.61:

| Optimizer | lr | Decay at | Best test loss | Final test loss | Final gap |
|---|---|---|---|---|---|
| `SNRAdamW` | 3e-3 | `y` | 0.658 | 0.774 | 2.44 |
| `SNRAdamW` | 3e-3 | `z` | **0.631** | **0.633** | 0.90 |
| `SNRAdamW` | 1e-2 | `y` | 0.816 | 1.099 | 2.79 |
| `SNRAdamW` | 1e-2 | `z` | **0.697** | **0.728** | 1.96 |
| `SNRMuon` | 3e-3 | `y` | 1.353 | 2.119 | 2.32 |
| `SNRMuon` | 3e-3 | `z` | 1.370 | **1.370** | 0.79 |
| `SNRMuon` | 1e-2 | `y` | 1.444 | 1.610 | 3.09 |
| `SNRMuon` | 1e-2 | `z` | **1.108** | 1.712 | 2.28 |

- **Decay at `y` breaks down partway through every run.** Both optimizers reach their best
  loss around step 2,500-5,000, then the gap between `z` and `x` widens, `||z||` grows
  again, and the test loss rises (`SNRMuon` at lr 1e-2 falls to chance by step 3,750).
- **Decay at `z` keeps the gap smaller and the loss level or falling** for the whole run in three of
  the four settings. In the fourth (`SNRMuon` at lr 1e-2) it postpones the same breakdown
  from about step 2,500 to step 7,500-10,000, after reaching a much better best loss.
- The two settings are identical for the first few hundred steps, so the difference is a
  long-horizon effect, as the paper reports. Every result above is a slow degradation,
  not a NaN.
- `SNRMuon` is a weak fit for this small MLP (its best loss is about twice `SNRAdamW`'s),
  and at lr 3e-2 and 1e-1 it fell to chance with both settings; those runs are omitted.

## `benchmark_dopr.py` and `benchmark_dopr_existing.py` -- Double preconditioning

`benchmark_dopr.py` reproduces the DoPr paper's behavior-cloning example in a linear
dynamical system and tracks validation loss, feature-subspace distance and rollout cost.
`benchmark_dopr_existing.py` runs DoPr on the sparse regression task of `benchmark.py`, which
it was not designed for, and finds that it slightly worsens both base optimizers. Both are
discussed in [DoPr](dopr.md).

**Output:** `benchmarks/dopr_ttf.png`, `benchmarks/dopr_ttf_rollout_bar.png`, `benchmarks/dopr_existing_{curves,summary}.png`

## `benchmark_stability_plrf.py` and `benchmark_stability_layers.py` -- Curvature-aware stability sensing

Stages 0-3 of the [stability proposal](proposals/curvature-aware-stability-control.md).
The PLRF benchmark samples power-law random features exactly in feature space (D=256,
V=4096, B=8; `--paper` gives D=1024, V=20000). This makes the population loss, the
Hessian and the per-example gradient covariance exact ground truth. Held-out results from
the default run (`benchmarks/stability_plrf_results.json`: 480 checkpoints, 240 of them
held out, 16 real continuations each):

- **Stage 0 replicates.** With the diffuse spectrum (`alpha_spectrum=0.3`, participation
  ratio of H = 203), SGD and AdamW are smooth at every learning rate up to 0.95x the
  measured edge. With concentrated spectra (`alpha >= 0.5`; participation ratio 41 down
  to 3), runs show intermittent excursions without sustained divergence, even at 0.3x the
  edge for `alpha >= 0.7`.
- **Plain GNS points the wrong way.** Euclidean and optimizer-aware GNS are *negatively*
  rank-correlated with excursion severity (Spearman -0.78 / -0.81, pooled).
- **The single-step curvature-weighted sensors do not beat a sharpness baseline.**
  `noise_penalty / excess_loss` reaches Spearman 0.87 (SGD) and 0.98 (AdamW), but
  `lr * lambda_max(P H)` is as good or better (0.995 / 0.993; mean within-stratum 0.83
  vs 0.77). Optimizer awareness helps for AdamW: the noise penalty with `P` scores 0.70,
  against 0.30 with raw gradients.
- **The multi-step simulator ranks best overall.** It scores 0.975 pooled with exact
  noise and 0.935 with probe-fitted noise, and 0.97 for `SNRAdamW`, where sharpness
  scores 0.82. On matched-GNS pairs with different spectra, it orders 92% of pairs
  correctly, against 85% for sharpness and 58% for GNS.
- **Probe quality.** `R` from K=32 microbatches has a median relative error of 13%. Its
  jackknife +/-2 SE interval covers the truth in only 84% of checkpoints, so the SE is
  somewhat optimistic. The concentration estimate abstained (`rank_not_resolved`) at 25%
  of checkpoints.

In the MLP benchmark (`benchmarks/stability_layers_results.json`), the GGN matches the
finite-difference held-out curvature along probe update directions (Spearman 0.996,
median log10 ratio -0.002). The activation proxy is noticeably cruder (0.86, -0.18). The
GGN simulator ranks real continuation severity well (Spearman 0.96, n=46), but here it
costs about 4x a *real* continuation, because the network is tiny. The activation-proxy
simulator does not rank severity at all (-0.26).

Caveats: checkpoints from the same configuration are not independent, and each
configuration has only two held-out seeds. Per the proposal's go/no-go rules, no
controller is built: the cheap one-step sensors add no value over sharpness, and the
simulator's advantage has not yet been shown at a cost below that of real continuations.

**Output:** `benchmarks/stability_plrf_{curves,regimes,sensors}.png`, `benchmarks/stability_layers.png`, `*_results.json`
