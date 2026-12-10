# API reference

Part of the [snr-grad documentation](../README.md#documentation).

## Optimizer classes

`SNRAdamW`, `MARSSNRAdamW`, `SNRMuon`, `RotatedSNRAdamW` and `SpectralSNRMuon` all take
`(params, lr=1e-3, *, ...)` with the shared options below, plus their own geometry
options. All share one step (`GatedOptimizer`), so per-group overrides of any option are
validated the same way.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `lr` | `float` | `1e-3` | Learning rate |
| `betas` | `tuple[float, float]` | `(0.9, 0.999)`; `(0.9, 0.95)` for the rotated and spectral classes | Adam moment coefficients |
| `rho` | `float` | `0.99` | EMA coefficient for gradient variance |
| `gate_variance` | `"full" \| "factored"` | `"full"` | Store the gate variance of per-coordinate matrices as row and column factors (about a third less optimizer memory; see [Factored gate variance](optimizers.md#factored-gate-variance-gate_variance)) |
| `grad_variance_smoothing` | `float \| None` | `None` | Moving-average coefficient for `step(grad_variances=...)` entries; the average also gates steps without an entry (see [Variance from accumulation and data parallelism](variance-estimation.md#variance-from-gradient-accumulation-and-data-parallelism)) |
| `eps` | `float` | `1e-8` | Adam denominator epsilon |
| `gate_eps` | `float` | `1e-12` | Gate denominator epsilon |
| `weight_decay` | `float` | `0.0` | Decoupled weight decay |
| `gate` | `"soft" \| "snr" \| "hard" \| "none"` | `"snr"` | Gate type (see [Gate types](optimizers.md#gate-types)) |
| `denominator` | `"adam" \| "centered"` | `"adam"` | Scaling statistic for the update |
| `centered_warmup` | `int` | `50` | Uncentered startup steps per centered parameter |
| `lambda_pop` | `float` | `1.0` | Population-risk scaling factor |
| `alpha` | `float \| "online" \| "finite"` | `"online"` | Leave-one-out coefficient |
| `batch_size` | `int \| None` | `None` | Required when `alpha="finite"` |
| `dataset_size` | `int \| None` | `None` | Required when `alpha="finite"` |
| `maximize` | `bool` | `False` | Maximize the objective instead of minimizing |
| `track_stats` | `bool` | `False` | Collect per-step gate diagnostics (`last_stats`) |
| `freeze` | `FreezeConfig \| dict \| None` | `None` | Freeze long-gated parameters (see [Freezing](training-options.md#freezing-low-snr-parameters-to-save-backward-compute)) |
| `grokfast` | `GrokfastConfig \| dict \| None` | `None` | Slow-gradient amplification |
| `mars` | `MARSConfig \| dict \| None` | `None`; `MARSConfig()` for `MARSSNRAdamW` | MARS variance reduction |
| `schedule_free` | `ScheduleFreeConfig \| dict \| None` | `None` | Schedule-free iterate averaging |
| `adaptive_threshold` | `AdaptiveThresholdConfig \| dict \| None` | `None` | Self-tune `lambda_pop`/`alpha` to hold a target gate behaviour (see [Adaptive thresholding](training-options.md#adaptive-thresholding-self-tuning-the-gate)) |

Geometry options:

| Class | Parameter | Default | Description |
|-------|-----------|---------|-------------|
| `SNRMuon` | `ns_steps` | `5` | Newton-Schulz iterations |
| `SNRMuon` | `ns_schedule` | `"cubic"` | Newton-Schulz polynomials: `"cubic"` (classical `1.5x - 0.5x^3`), `"relaxed_cubic"` (arXiv:2606.00371) or `"quintic"` (Jordan et al.); see [Newton-Schulz schedule](optimizers.md#newton-schulz-schedule-ns_schedule) |
| `SNRMuon` | `gate_placement` | `"after_ns"` | Gate the orthogonalized update, or orthogonalize the gated one (`"before_ns"`) |
| `SNRMuon` | `noise_scale` | `"none"` | `"column"` (NAMO-D) or `"matrix"` (NAMO): orthogonalize `m_hat` and scale by `\|m_hat\| / sqrt(sum v_hat)` per column or matrix (see [NAMO noise scale](optimizers.md#namo-noise-scale-noise_scale)) |
| `SNRMuon` | `noise_scale_clamp` | `0.1` | NAMO-D clamp `c`: column factors stay within `[c * mean, mean / c]` |
| `RotatedSNRAdamW` | `basis_beta` | `0.95` | EMA for the left/right covariance |
| `RotatedSNRAdamW` | `basis_update_interval` | `50` | Steps between eigenbasis updates |
| `RotatedSNRAdamW` | `basis_statistic` | `"second_moment"` | `"covariance"` fits the axes to centered residuals |
| `SpectralSNRMuon` | `momentum` | `0.9` | Momentum of the matrix whose SVD gives the basis |
| `SpectralSNRMuon` | `singular_values` | `"adam"` | `"adam"` or `"gate"` (see [SpectralSNRMuon](optimizers.md#spectralsnrmuon----svd-basis-snr-gating)) |
| `SpectralSNRMuon` | `coefficients` | `"diagonal"` | `"diagonal"` or `"full"` |

Methods beyond `torch.optim.Optimizer`: `inspect(p)`, `gate_for(p, variance=None, *, gate=None)`,
`linearization`, `count_frozen()`, `get_threshold_state()`, `reset_threshold_state()`,
and `train()` / `eval()` for schedule-free groups.

## Option configs

- **`FreezeConfig(threshold=0.05, patience=200, recheck_interval=1000, beta=0.99)`**
- **`GrokfastConfig(alpha=0.98, lamb=2.0)`**
- **`MARSConfig(gamma=0.025, clip=1.0, apply_to_1d=False, caution=False)`**
- **`ScheduleFreeConfig(beta=0.9, warmup_steps=0, lr_power=2.0, r=0.0)`**

## `AdaptiveThresholdConfig(**kwargs)`

Controls adaptive thresholding for any optimizer class. Key fields:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `mode` | `"off" \| "target_mean_gate" \| "target_active_fraction" \| "shock_then_sparsify"` | `"off"` | Control target |
| `adapt` | `"lambda_pop" \| "alpha" \| "both"` | `"lambda_pop"` | Which threshold to move |
| `target_mean_gate` | `float` | `0.2` | Target average gate value |
| `target_active_fraction` | `float` | `0.2` | Target fraction with `q >= active_gate_threshold` |
| `active_gate_threshold` | `float` | `0.5` | "Active" gate cutoff `q0` |
| `update_interval` | `int` | `50` | Steps between updates |
| `warmup_steps` | `int` | `100` | Steps before any update |
| `beta` | `float` | `0.9` | EMA smoothing for observations / proposals |
| `adaptation_lr` | `float` | `0.05` | Mean-gate controller gain |
| `tolerance` | `float` | `0.02` | Deadband; deviations smaller than this are ignored |
| `max_log_change` | `float` | `0.25` | Cap on per-update log-space movement |
| `min_lambda_pop` / `max_lambda_pop` | `float` | `1e-4` / `1e3` | Clamps on `lambda_pop` |
| `min_alpha` / `max_alpha` | `float` | `1e-4` / `1e3` | Clamps on `alpha` |
| `min_snr_threshold` | `float` | `0.0` | Absolute floor on `r = m²/s`; turns `target_active_fraction` into a cap (0 = off) |
| `sparse_target_active_fraction` | `float` | `0.05` | `shock_then_sparsify` steady-state target |
| `shock_target_active_fraction` | `float` | `0.2` | `shock_then_sparsify` elevated target right after a shift |
| `shock_steps` | `int` | `100` | Controller updates over which the elevated target decays back |
| `shift_detect_threshold` | `float` | `0.1` | Fast/slow mean-gate divergence that triggers a shock |
| `shock_fast_beta` | `float` | `0.5` | Fast-EMA coefficient for shift detection |
| `shock_separation_threshold` | `float` | `2.0` | Top-vs-bulk `r` ratio required before a shock opens the budget |

Use `opt.get_threshold_state()` to read the live thresholds and EMAs and `opt.reset_threshold_state()` to restore the base thresholds.

## Helper functions

- **`resolve_alpha(alpha, *, batch_size, dataset_size)`** -- Resolve an alpha spec to a float.
- **`compute_gate(m_hat, s_hat, *, gate, alpha, lambda_pop, gate_eps)`** -- Compute the gate tensor from bias-corrected moments.
- **`per_sample_variance_term(per_sample_grads)`** -- Compute exact diagonal variance from per-example gradients.

## Adam memory guard (`snr_grad.guard`)

See [Adam memory guard](memory-guard.md) for usage.

- **`GuardedOptimizer(base_optimizer, config=None)`** -- Delegating wrapper: snapshot, `base.step()`, then clip (and refill). Exposes `guard_stats`; other attributes forward to the base.
- **`MemoryGuard(optimizer, config=None)`** -- External form: `.snapshot_()` before and `.guard_()` after the base step; `.last_stats`.
- **`MemoryGuardConfig(limit=1.0, mode="refill", decoupled_weight_decay=None, track_stats=False, spectral_limit=1.25, geometry="auto", spectral_lr_scale=None, power_iters=3)`** -- `mode` is `"refill"` or `"cap"`; `decoupled_weight_decay=None` auto-detects (`torch.optim.Adam` is coupled, everything else decoupled unless the group says otherwise). `spectral_limit` bounds `||delta W||_2 / lr_eff` for orthogonalized (Muon) matrices; `geometry` is `"auto"`, `"spectral"` or `"coordinate"`; `spectral_lr_scale(param, group)` overrides the factor between the group lr and the nominal spectral step; `power_iters=None` computes `||delta W||_2` exactly (SVD) instead of by warm-started power iteration.
- **`adam_update_overshoot(optimizer)`** -- Per-parameter `max |m_hat| / (sqrt(v_hat) + eps)` from Adam-style state; a free spike monitor.
- **`adam_reactivation_gain(beta1, beta2, silence=inf, return_ratio=1.0)`** -- The bound `A` on a reactivated coordinate's step, in units of `lr`.
- **`muon_update_gain(ns_coefficients=(3.4445, -4.7750, 2.0315), steps=5)`** -- The largest singular value of a Muon step, in units of its adjusted lr (1.2024 for the standard coefficients; 1.3 for `"relaxed_cubic"`; 1 for a convergent iteration). `ns_coefficients` is one `(a, b, c)`, a list of per-step triples, or a schedule name of `SNRMuon(ns_schedule=...)`.

## Variance estimation (`snr_grad.variance`)

See [Exact and cheap variance estimation](variance-estimation.md) for usage.

Every estimator takes `loss_fn(model, batch) -> scalar loss averaged over examples` and an optional `params`.

- **`ExactVarianceEstimator(*, chunk_size, include_params, exclude_params, exclude_norm, dtype)`** -- Exact per-example-gradient variance backend; `.estimate(model, loss_fn, batch, params=None)`.
- **`MicrobatchVarianceEstimator(num_splits, *, write_mean_grad=True)`** -- Cheap split-batch backend; owns the backward pass unless `write_mean_grad=False`.
- **`backward_with_microbatch_variance(model, loss_fn, batch, *, num_splits=2, params, group_ids, write_mean_grad=True)`** -- Functional split-batch estimator returning `(loss, grad_variances)`.
- **`microbatch_gradients(model, loss_fn, batch, *, num_splits, params, group_ids, preserve_rng, equal_splits)`** -- `K` chunk mean gradients as a read-only probe.
- **`mean_gradient(grads)`**, **`variance_of_mean(grads)`** -- Reducers over a list of chunk gradients.
- **`per_example_variance_from_batch_mean(s, batch_size)`** -- Converts the `grad_variances` scale to the per-example scale.
- **`per_sample_grad_variances(model, loss_one_sample_fn, batch, *, params, buffers, chunk_size)`** -- Low-level exact per-example variance via `torch.func`, for a loss already written as `loss(params, buffers, example)`.
- **`compare_gate_with_external_variance(optimizer, grad_variances)`** -- Diagnostic: how an external variance estimate would change the gate.
- **`GradientAccumulationVariance(params)`** (`snr_grad.parallel_variance`) -- Call `.observe()` after each microbatch backward of an accumulation loop, then `.variances(scale=1.0)` for the variance of the accumulated `.grad` (pass a `GradScaler`'s scale to undo loss scaling).
- **`DataParallelVariance(process_group=None)`** (`snr_grad.parallel_variance`) -- A `DistributedDataParallel` comm hook (`.attach(ddp_model)`) that also all-reduces squared gradients; `.variances(scale=1.0)` after the backward gives the variance of the averaged `.grad` (pass a `GradScaler`'s scale to undo loss scaling). `.enabled = False` falls back to a plain mean all-reduce.

## Double preconditioning (`snr_grad.activation`)

`DoPr`, `ActivationPreconditioner`, `ActivationPrecondConfig` and the shared wrapper base
`OptimizerWrapper` (with `unwrap`) are described in [DoPr](dopr.md).

## Stability sensing (`snr_grad.stability`, `snr_grad.curvature`, `snr_grad.stability_sim`)

The probe, the curvature proxies and the simulator are listed in
[Stability sensing](stability-sensing.md#pieces).
