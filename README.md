# snr-grad

A PyTorch optimizer that adds an SNR / population-risk gate to AdamW, based on [arXiv:2605.01172](https://arxiv.org/abs/2605.01172).

The gate suppresses parameter updates that are dominated by gradient noise, allowing only updates with a strong signal-to-noise ratio to pass through.

## Installation

Install directly from GitHub:

```bash
uv pip install git+https://github.com/mattsq/snr-grad.git
```

Or clone and install in editable mode for development:

```bash
git clone https://github.com/mattsq/snr-grad.git
cd snr-grad
uv pip install -e .
```

## Quick start

`SNRAdamW` can be used in place of `torch.optim.AdamW` in standard training loops:

```python
from snr_grad import SNRAdamW

optimizer = SNRAdamW(
    model.parameters(),
    lr=3e-4,
    weight_decay=0.01,
)

# Standard training loop
loss.backward()
optimizer.step()
optimizer.zero_grad(set_to_none=True)
```

The package has five optimizer classes, which differ only in the geometry of the update:
`SNRAdamW` (per coordinate), `MARSSNRAdamW` (`SNRAdamW` with MARS variance reduction
switched on), `SNRMuon` (Newton-Schulz orthogonalization), `RotatedSNRAdamW` (a SOAP-style
eigenbasis) and `SpectralSNRMuon` (an SVD basis). They share one step and one set of
options. Every option after `lr` is keyword-only, and the optional stages are passed as
small config objects:

```python
from snr_grad import (FreezeConfig, GrokfastConfig, MARSConfig, ScheduleFreeConfig,
                      AdaptiveThresholdConfig, SNRAdamW)

optimizer = SNRAdamW(
    model.parameters(), lr=3e-4,
    freeze=FreezeConfig(),                 # stop backward through long-gated parameters
    grokfast=GrokfastConfig(),             # amplify slow gradient components
    mars=MARSConfig(),                     # MARS variance reduction
    schedule_free=ScheduleFreeConfig(),    # iterate averaging instead of an lr schedule
    adaptive_threshold=AdaptiveThresholdConfig(mode="target_mean_gate"),
)
```

Each option accepts its config, a plain dict of the config's fields, or `None` (off, the
default), and works on every class and in per-group settings. The one exception is
`MARSConfig(caution=True)`, which needs a per-coordinate update and is rejected by the
three matrix classes.

## Gate types

The following gate settings are available via the `gate` parameter:

| Gate     | Formula | Notes |
|----------|---------|-------|
| `"snr"`  | `m^2 / (m^2 + a*l*s + eps)` | **Default.** Smooth SNR shrinker, robust out of the box |
| `"soft"` | `relu(m^2 - a*s) / (relu(m^2 - a*s) + l*s + eps)` | Paper Algorithm 1. Has hard threshold floor at `m^2 = a*s` |
| `"hard"` | `1[m^2 > a*s]` | Binary gate for ablations |
| `"none"` | `1` | Disable gating for an AdamW or Centered Adam baseline |

Where `m` = bias-corrected first moment, `s` = bias-corrected gradient variance EMA, `a` = alpha, `l` = lambda_pop.

> **Why `"snr"` is the default instead of the paper's `"soft"`:** The soft gate has a hard
> threshold floor — when `m^2 < alpha * s`, the gate is exactly zero. In practice this can
> shut down too many parameters, especially in overparameterized models where most gradients
> are noisy. The SNR gate degrades gracefully: every parameter gets an update proportional to
> its signal-to-noise ratio, with no cliff. It is also less sensitive to `alpha` and
> `lambda_pop`, making it easier to use without tuning. Use `gate="soft"` if you want the
> paper's exact Algorithm 1 formulation.

```python
optimizer = SNRAdamW(model.parameters(), lr=3e-4, gate="soft")  # paper default
```

## Centered Adam and independent variance probes

`SNRAdamW(denominator="centered")` scales momentum by the temporal standard
deviation of each minibatch-gradient coordinate. With `betas=(0.95, 0.95)` and
`gate="none"` this gives the paper's diagonal Centered Adam baseline. Use
`gate="snr"` to apply the population-risk gate as well. The default denominator
is `"adam"`. [Paper, Appendix D](https://arxiv.org/html/2610.24839v2#A4)

```python
opt = SNRAdamW(model.parameters(), lr=3e-4, betas=(0.95, 0.95),
               denominator="centered", gate="snr", centered_warmup=50)
loss.backward()
opt.step()
```

The centered group fits a mean and a variance on the `beta2` time scale using
weighted Welford updates. `beta1` controls the update's momentum and `rho`
controls the gate's residual variance. Matched betas reproduce the centered
second moment in the paper. The first 50 updates of each parameter use its
uncentered denominator while fitting all moments. After warmup a very consistent
gradient can produce a large step. `eps` is added **after** the square root.
Compared with the original gated optimizer, centering uses one extra
parameter-shaped buffer. Centered moments use fp32 for fp16/bfloat16 leaves.

![Mean step against gradient SNR for Adam and centered denominators](benchmarks/whitening/centered_mechanism.png)

On synthetic gradients with a known mean and noise level, Adam's mean step stays
below 1 while the centered step grows with the coordinate's SNR (panel A). Panel
B shows the jump at the end of `centered_warmup`.

The existing `grad_variances` argument supplies the gate. The new
`denominator_variances` argument supplies centered scaling after warmup. Each
accepts the same parameter-to-variance mapping on the **minibatch mean** scale
(unbiased per-example variance divided by batch size). Supply either argument,
or pass one estimate to both. A missing entry uses that parameter's internal
estimate. Per-step overrides leave the temporal statistics available for the
next step.

```python
opt.zero_grad()
loss, variances = backward_with_microbatch_variance(model, loss_fn, batch, num_splits=4)
opt.step(grad_variances=variances, denominator_variances=variances)
```

In `RotatedSNRAdamW`, `basis_statistic="covariance"` fits the left/right axes to
centered gradient residuals. The default `"second_moment"` uses raw gradients.
The centered basis and the centered Adam denominator are separate experiments.
[Paired results, figures and reproduction commands](benchmarks/whitening/README.md)

Every class accepts the same `denominator` and `centered_warmup` options.
`grad_variances` and `denominator_variances` describe coordinates, so they apply only to
parameters whose moments live in the coordinate basis: an entry for a 2-D parameter of
`RotatedSNRAdamW` or `SpectralSNRMuon` raises `ValueError` before anything is updated.

- With `mars=MARSConfig()` the optimizer centers the corrected gradient `c_t`, which is
  also what its momentum and gate see. Parameters that skip the MARS correction
  (`MARSConfig(apply_to_1d=False)`, the default, for 1-D parameters) center the raw
  gradient.
- `RotatedSNRAdamW` fits the mean and variance of 2-D parameters in its rotated
  basis. At each basis change the mean is rotated exactly, and the variance is
  rotated by the squared rotation, the approximation SOAP uses for the second
  moment. Other parameters use the `SNRAdamW` centered update. The centered
  denominator can be combined with either `basis_statistic`.

The repository has no benchmark results for these two combinations yet.

## Finite-dataset correction

For finite datasets, set `alpha="finite"` with dataset metadata to use the leave-one-out coefficient `alpha = b / (n - b)`:

```python
optimizer = SNRAdamW(
    model.parameters(),
    lr=3e-4,
    alpha="finite",
    batch_size=128,
    dataset_size=len(train_dataset),
)
```

`alpha` also accepts `"online"` (equivalent to `1.0`, the default) or any numeric value.

## Freezing low-SNR parameters to save backward compute

The gate `q` already suppresses noise-dominated updates, but the backward pass still computes the gradients and stores the activations needed for them. When a parameter's gate sits near zero for many consecutive steps, those resources are wasted. Passing `freeze=FreezeConfig(...)` makes the optimizer track an EMA of each parameter's gate (decay `beta`) and call `p.requires_grad_(False)` once the EMA has been below `threshold` for `patience` steps. PyTorch's autograd then propagates `needs_input_grad=False` through the subgraph: when every leaf in a module is frozen, its activations are not retained and its backward kernels do not run. Frozen parameters are re-enabled every `recheck_interval` steps of their param group so they can recover if their signal returns.

```python
from snr_grad import FreezeConfig, SNRAdamW

optimizer = SNRAdamW(
    model.parameters(),
    lr=3e-4,
    freeze=FreezeConfig(threshold=0.05, patience=200, recheck_interval=1000, beta=0.99),
)
```

The option works on all five classes. Each exposes `opt.count_frozen()`, returning `(parameters_frozen, elements_frozen)`, and reports the same counts in `opt.last_stats` when `track_stats=True`. Parameters the user has already set to `requires_grad=False` are not touched by the recheck. `benchmark_freeze.py` compares the freeze and baseline arms on an overparameterized MLP.

## Adaptive thresholding (self-tuning the gate)

A fixed threshold says "suppress gradients when `m^2/s` is below a manually chosen boundary". As gradient statistics drift during training — noise level changes, the signal support moves — that fixed boundary stops meaning the same thing, so the gate quietly becomes too permissive or too suppressive. Adaptive thresholding instead *chooses* the boundary so the gate maintains a target behaviour.

Pass an `adaptive_threshold` config (a dataclass or a plain dict) to any of the optimizer classes. The controller adapts `lambda_pop` (by default; set `adapt="alpha"` or `"both"`) per parameter group, leaving your original setting recorded as `base_lambda_pop`. Three modes are implemented:

- **`target_mean_gate`** — keep the average gate value near a target. Robust and general.
- **`target_active_fraction`** — keep a target fraction of coordinates "active" (`q >= active_gate_threshold`), via a closed-form quantile solve. More interpretable: "let roughly 20% of coordinates through strongly".
- **`shock_then_sparsify`** — hold a *sparse* active-fraction target in steady state; on a detected regime shift recalibrate faster and *conditionally* raise the budget (only if the top coordinates separate from the bulk), then decay back. This treats adaptive thresholding as a regime-shift response mechanism rather than a permanent push toward high update density.

**Choosing a target — and why you usually want a cap, not a quota.** The target should reflect the problem's expected signal density, not a generic value. On a genuinely sparse problem (e.g. `d=200`, `k=5` true signal coordinates → a 2.5% active fraction) a *low* mean gate is correct, not a pathology — most coordinates should be suppressed. A plain `target_active_fraction` is a *quota*: it forces that fraction active even when no coordinate deserves it, admitting noise. Set `min_snr_threshold > 0` to turn the target into a **cap with an absolute SNR floor**: at most that fraction is made active, but the boundary is never lowered below the floor on `r = m²/s`, so the controller can keep almost nothing active when nothing clears it. In the benchmark this "adaptive conservatism" is the first adaptive config to *beat* static SNR; a fixed high target (`target_mean_gate=0.3`, `target_active_fraction=0.2`) is over-permissive and hurts.

```python
from snr_grad import SNRAdamW, AdaptiveThresholdConfig

# Hold the average gate near 0.25, adapting lambda_pop.
optimizer = SNRAdamW(
    model.parameters(),
    lr=3e-4,
    gate="snr",
    adaptive_threshold=AdaptiveThresholdConfig(
        mode="target_mean_gate",
        target_mean_gate=0.25,
        update_interval=50,
        warmup_steps=100,
    ),
)

# Adaptive conservatism: cap the active fraction AND keep an absolute SNR floor,
# so the controller can keep almost nothing active when nothing clears the floor.
optimizer = SNRAdamW(
    model.parameters(),
    lr=3e-4,
    gate="snr",
    adaptive_threshold={
        "mode": "target_active_fraction",
        "target_active_fraction": 0.05,    # an upper cap, not a quota
        "active_gate_threshold": 0.25,
        "min_snr_threshold": 1.0,          # absolute floor on r = m^2/s
    },
)

# Stay sparse, but open up briefly when a regime shift brings exploitable signal.
optimizer = SNRAdamW(
    model.parameters(),
    lr=3e-4,
    gate="snr",
    adaptive_threshold={
        "mode": "shock_then_sparsify",
        "sparse_target_active_fraction": 0.025,
        "shock_target_active_fraction": 0.2,
        "shock_steps": 50,
        "shift_detect_threshold": 0.05,
        "shock_separation_threshold": 2.0,  # only open the budget if signal separates
    },
)
```

Thresholds update only every `update_interval` steps and only after `warmup_steps`; small deviations inside `tolerance` are ignored and each update's log-space move is capped by `max_log_change`, so the threshold tracks sustained shifts without chattering. Adaptation is per parameter group, so you can mix policies:

```python
optimizer = SNRAdamW(
    [
        {"params": model.embedding.parameters(), "adaptive_threshold": {"mode": "off"}},
        {"params": model.blocks.parameters(),    "adaptive_threshold": {"mode": "target_active_fraction"}},
        {"params": model.head.parameters(),      "adaptive_threshold": {"mode": "target_mean_gate"}},
    ],
    lr=3e-4,
)
```

Inspect or reset the live state with `optimizer.get_threshold_state()` and `optimizer.reset_threshold_state()`. The adaptive state is saved and restored through `state_dict()` / `load_state_dict()`. `benchmark_adaptive_threshold.py` runs a nonstationary sparse-regression schedule (noise jump, then a shift in the signal support) with signal/noise gate diagnostics and a sparsity sweep; see [its writeup](#benchmark_adaptive_thresholdpy----adaptive-vs-static-gate-under-regime-shifts) for the finding that sparsity-matched targets matter more than the choice of controller.

## Exact and cheap variance estimation

The SNR gate compares `m_hat**2` against an estimate of the variance of the **minibatch
mean gradient**, `s`. Every gated optimizer maintains a cheap streaming EMA of `s`
internally, but you can supply a better per-step estimate through the `grad_variances`
hook:

```python
optimizer.step(grad_variances={param: s_tensor})
```

When supplied for a parameter, `s_tensor` replaces the EMA in the gate for that step
(the internal EMA is still updated for continuity). The hook applies to parameters whose
moments live in the coordinate basis (every parameter of `SNRAdamW`, `MARSSNRAdamW` and
`SNRMuon`, and the 1-D parameters of the two matrix classes); other entries raise
`ValueError`. The `snr_grad.variance` module provides interchangeable backends that
produce these dictionaries, all on the same scale as the internal `s_hat` (unbiased
per-example gradient variance divided by batch size, matching `per_sample_variance_term`;
`per_example_variance_from_batch_mean` converts back).

Every backend takes the same loss function, `loss_fn(model, batch) -> scalar`, which runs
the forward pass and returns the loss **averaged over examples**, and the same optional
`params` (the parameters to estimate; default: all that require a gradient):

```python
def loss_fn(model, batch):
    x, y = batch
    return ((model(x) - y) ** 2).sum(dim=-1).mean()
```

### Exact probe (per-example gradients)

`ExactVarianceEstimator` computes the exact diagonal variance from per-example gradients.
It calls `loss_fn` on batches of one example under `torch.func.vmap`, through
`torch.func.functional_call`, so `loss_fn` must call the model it is given:

```python
from snr_grad import SNRAdamW, ExactVarianceEstimator

estimator = ExactVarianceEstimator(chunk_size=16)   # chunk_size trades memory for speed

optimizer.zero_grad(set_to_none=True)
loss_fn(model, (x, y)).backward()
grad_variances = estimator.estimate(model, loss_fn, (x, y))
optimizer.step(grad_variances=grad_variances)
```

`ExactVarianceEstimator` computes in fp32 by default (robust under mixed precision) and
casts the result back to each parameter's dtype. Use `params`, or `include_params` /
`exclude_params` (name substrings), to restrict which parameters are differentiated —
exact per-example gradients for large embeddings or output heads can dominate memory.
Normalization-layer parameters are excluded by default (`exclude_norm=True`).
`per_sample_grad_variances` is the functional core, for code that already has a
per-example loss in `torch.func` form.

For an exact-every-K-steps cadence, just call `estimate` only when `step % K == 0` and
pass `grad_variances=None` (or omit it) on the other steps, so the EMA is used in between.

### Cheap microbatch estimate (split-batch)

`backward_with_microbatch_variance` splits the minibatch into `K` chunks, runs one
ordinary backward per chunk, and estimates `s = Var_unbiased(chunk_means) / K` (for
`K=2` this is `(h_1 - h_2)**2 / 4`). By default (`write_mean_grad=True`) it **is the
backward pass**: it leaves the full-batch mean gradient in each `param.grad`, so no
separate `loss.backward()` is needed:

```python
from snr_grad import backward_with_microbatch_variance

optimizer.zero_grad(set_to_none=True)
loss, grad_variances = backward_with_microbatch_variance(
    model, loss_fn, (x, y), num_splits=4,
)
optimizer.step(grad_variances=grad_variances)
```

This needs only `K` backward passes instead of per-example gradients, so it scales to
larger models, but the estimate is noisier (especially at `K=2`). With
`write_mean_grad=False` the call is a read-only probe that leaves `.grad` and the RNG as
they were. `group_ids` keeps correlated rows (one sequence, one document) in the same
chunk. The thin wrapper `MicrobatchVarianceEstimator(num_splits=..., write_mean_grad=...)`
exposes the same `.estimate(model, loss_fn, batch, params=...)` interface and stores the
loss on `.last_loss`. With `num_splits` equal to the batch size (one example per chunk)
it gives the exact estimator's result, up to rounding.

The pieces are public: `microbatch_gradients(model, loss_fn, batch, num_splits=K)` returns
the `K` chunk gradients as a read-only probe (the stability sensor's input), and
`mean_gradient(grads)` and `variance_of_mean(grads)` reduce them.

#### `benchmark_stability_plrf.py` / `benchmark_stability_layers.py` -- Curvature-aware stability sensing

Stages 0-3 of the [stability proposal](docs/proposals/curvature-aware-stability-control.md).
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

## Diagnostics

`compare_gate_with_external_variance(optimizer, grad_variances)` answers "would this
variance estimate actually change the gate?" without mutating optimizer state. It returns
the mean internal/external `s`, their ratio, the EMA-vs-external gate means, the fraction
of elements whose gate changes by more than 0.25, and the log-variance correlation.

### When is a better estimate than the EMA worth it?

The internal EMA estimates variance *over time*, which matches the within-batch sampling
variance only when the gradient distribution is stationary. Its blind spot is
**non-stationarity**: on a coordinate whose true gradient is large and changing,
`(g_t - m_{t-1})^2` is inflated by the drift, so the EMA over-estimates variance and the
gate suppresses signal it should pass. Exact and microbatch estimators measure variance
within the current batch and are immune to this. On synthetic non-stationary tasks (a
drifting target, or an abrupt task switch) the EMA over-estimates signal-coordinate variance
by ~10x, and switching to an exact or microbatch estimate cuts tracking error by ~14-24%; on
a stationary task the EMA is already well-calibrated and the cheap estimators add no value
(or slightly hurt). This reframes the goal from "better variance estimation" to **adaptive
variance freshness**: detect when the EMA is stale (the exact and EMA gates diverge) and
spend exact probes only then. See the `benchmark_variance_estimators.py` entry under
[Benchmarks](#benchmarks) for the staleness detector, the three regimes, and an adaptive
`triggered` controller.

### Limitations

- Exact per-sample gradients require a deterministic model: control dropout / RNG, or the
  estimate includes model stochasticity.
- BatchNorm in train mode couples examples through batch statistics; its parameters are
  excluded from exact probes by default and a warning is emitted.
- Microbatch variance is biased if the chunks are not comparable (e.g. strong augmentation
  differences or stateful layers), and is high-variance at small `K`.
- Estimates are local to the current process; distributed aggregation is out of scope.


## Double Preconditioning (DoPr) -- activation preconditioning for test-time feedback

The SNR optimizers above are all **gradient preconditioners (GP)**: they shape the update
purely from gradient statistics. [Double Preconditioning
(DoPr)](https://arxiv.org/abs/2606.06418) adds an orthogonal stage, **activation
preconditioning (AP)**, that left-conditions each layer's gradient by the inverse
covariance of that layer's *input activations* before the GP sees it:

```
G    = dL/dW                                     # weight gradient, [out, in]
S_z  = (1/n) sum_i z_i z_i^T                     # uncentered input-activation cov, [in, in]
M    = G @ (S_z + gamma * tr(S_z)/d_z * I)^-1    # AP step (damped solve)
D    = GP(M)                                     # base optimizer (SNRAdamW, Adam, ...) consumes M
W   <- (1 - eta*lambda) W - eta * D
```

AP debiases the gradient from anisotropic activations, encouraging more uniform / isotropic
**feature learning**. The paper shows this mitigates **test-time feedback (TTF)** -- the
distribution shift that compounds when a model trained on a one-step loss is deployed by
rolling out on its own outputs (autoregressive LLMs, robot policies) -- trading one-step
validation loss for **downstream (rollout) performance**. The improvement shows up in
closed-loop rollout cost / feature-subspace distance and can come *at the cost of*
validation loss, so judging AP by validation loss alone understates it (see `benchmark_dopr.py`).

AP needs module/activation awareness, which the optimizers deliberately lack, so (like the
variance estimators) it is an **external** helper that rewrites `p.grad` in place **after
`backward()` and before `step()`**. It composes with *any* optimizer, including baselines.

```python
from snr_grad import SNRAdamW, DoPr, ActivationPrecondConfig

# Convenience wrapper: precondition_() then base.step()
opt = DoPr(SNRAdamW(model.parameters(), lr=3e-4), model,
           ActivationPrecondConfig(damping=0.1))
loss.backward(); opt.step(); opt.zero_grad()

# Or the external form (works with torch.optim.Adam, Muon, ... too):
from snr_grad import ActivationPreconditioner
ap = ActivationPreconditioner(model, ActivationPrecondConfig(damping=0.1))
loss.backward(); ap.precondition_()
optimizer.step(); optimizer.zero_grad(set_to_none=True); ap.zero_grad()
```

Because AP only rewrites `p.grad`, it commutes with `maximize` (the map `G -> G S^-1` is
linear) and is orthogonal to decoupled weight decay and schedule-free parameter swapping
(which act on `p.data` inside `step`). And because a GP normalizes the update magnitude,
substituting the AP gradient does not change the update norm -- so existing muP /
learning-rate / weight-decay **scaling rules of the base GP transfer directly** to DoPr.

`DoPr` is a delegating wrapper, not a `torch.optim.Optimizer` subclass. It and
`GuardedOptimizer` (below) share one base class, `OptimizerWrapper`, which owns the
closure, `step`, `zero_grad` and `state_dict` (`{"base": ..., "<wrapper key>": ...}`) and
forwards every other attribute to the base, so wrappers nest; `unwrap(opt)` returns the
innermost optimizer. A new wrapper subclasses it and fills in `before_step` /
`after_step`. Attach LR schedulers to the **base** optimizer (they enforce
`isinstance(opt, Optimizer)`). `DoPr` shares the base's `param_groups`, so the scheduler
still controls the learning rate it uses:

```python
base = SNRAdamW(model.parameters(), lr=3e-4)
opt = DoPr(base, model, ActivationPrecondConfig(damping=0.1))
sched = torch.optim.lr_scheduler.CosineAnnealingLR(base, T_max=1000)
loss.backward(); opt.step(); opt.zero_grad(); sched.step()
```

**Supported layers:** `nn.Linear` (including the explicit Q/K/V/out `nn.Linear`
projections used by custom transformer blocks) and `nn.Embedding` (one-hot inputs =>
diagonal covariance = per-token counts, applied efficiently as a row-wise rescale that
upweights rare tokens). Note: **fused `nn.MultiheadAttention` is not preconditioned** —
it computes its projections via `F.linear` and bypasses module hooks, so a warning is
emitted; use explicit `nn.Linear` projections for AP support.

`benchmark_dopr.py` reproduces the paper's minimal LDS behavior-cloning TTF example and
plots validation loss, feature-subspace distance, and rollout cost for `SNRAdamW` vs
`DoPr(SNRAdamW)` (and the same for `Adam`):

```bash
uv run python benchmark_dopr.py            # or --quick
```

**Does AP help on tasks it was *not* designed for?** `benchmark_dopr_existing.py` runs DoPr
on the existing sparse-regression benchmark (`benchmark.py`) — a deliberately honest, even
adversarial, check. The result is **negative**: AP slightly *worsens* both base optimizers
(e.g. final excess test MSE `AdamW 61.4 → DoPr 63.5`, `SNRAdamW 40.2 → DoPr 42.8`; 8 seeds),
and `SNRAdamW` remains the best arm with or without AP. This is expected: the model is a
single `nn.Linear` whose per-minibatch input covariance is heavily rank-deficient
(batch=32 ≪ d=200), so AP reweights gradients using a rank-32 estimate of a 200-dim
covariance and amplifies noise directions. AP targets compounding test-time feedback (the
`benchmark_dopr.py` task), not one-step generalization on isotropic-input regression — use it
where that mechanism applies.

```bash
uv run python benchmark_dopr_existing.py    # or --quick
```

### Limitations

- Supported layers are `nn.Linear` and `nn.Embedding`. Convolutions raise
  `NotImplementedError` (conv unfold / SUA is a future extension); exclude them via
  `ActivationPrecondConfig(exclude_modules=[...])`.
- Tied / shared weights (e.g. tied input/output embeddings) are skipped with a warning,
  because the correct AP is ambiguous (different, even differently shaped, covariances).
- The covariance and its solve run in fp32 by default (`compute_dtype`) for numerical
  stability; the result is cast back to the gradient's dtype. With an fp16 gradient and an
  ill-conditioned covariance the cast-back can overflow (fp16 max ~6.5e4) — this is detected
  and warned once; raise `damping`/`damping_floor` or widen `compute_dtype` if it fires.
- Damping combines a scale-invariant relative term (`gamma`) with a small absolute floor
  (`damping_floor`, default `1e-8`, internally clamped strictly positive) so the solve stays
  well-posed even for zero / masked / rank-deficient activations. The affine-invariance
  property is exact only for the undamped update.
- Under `DistributedDataParallel` the activation covariance is all-reduced across the process
  group before the solve (auto-detected from `torch.distributed.is_initialized()`; opt out with
  `ActivationPrecondConfig(distributed=False)`). This is required for correctness: `.grad` is
  already all-reduced when `precondition_` runs, so all ranks must solve with the same
  covariance or they will diverge. The distributed path requires the ranks in lockstep:
  identical model (same modules registered in the same order), identical step counter /
  `warmup_steps`, and `.grad` genuinely all-reduced — so call `precondition_` only on a
  synchronizing step (not inside DDP `no_sync()` or on non-final gradient-accumulation
  microbatches). A desynced step counter or a non-DDP process group will hang or
  mis-precondition; for a process group that is *not* the DDP grad-averaging group, pass
  `distributed=False`.


## Curvature-aware stability sensing (diagnostics only)

`snr_grad.stability`, `snr_grad.curvature` and `snr_grad.stability_sim` implement the
diagnostics side of
[the curvature-aware stability proposal](docs/proposals/curvature-aware-stability-control.md).
They are **read-only**: nothing here steps an optimizer, writes `.grad`, changes
parameters, `requires_grad` or optimizer state, or shifts the training RNG (tests check
all of this). Their forwards also skip the activation cache of a live `DoPr`
(`isolated_activation_capture`), so probing between `backward()` and `step()` does not
change the next activation-preconditioned update. No batch-size or learning-rate controller is shipped; the proposal makes
that conditional on the sensors proving useful.

At a checkpoint, with per-example gradient covariance `Sigma`, a frozen linearized
optimizer map `P` (update `-lr * P g`) and a PSD curvature proxy `H`, the probe estimates

- `R = tr(H P Sigma P^T)`: the curvature-weighted noise trace. The expected noise-only
  loss penalty of one step is `lr^2 R / (2B)`.
- `D_eff = R^2 / tr(A^2)` with `A = H^1/2 P Sigma P^T H^1/2`: the concentration. A small
  value means that a few sharp, noisy modes dominate, and the relative standard deviation
  of the noise-only penalty is `sqrt(2 / D_eff)` for Gaussian noise.
- Euclidean and optimizer-aware gradient noise scales, the unbiased first-order progress
  `g^T P mu`, and the mean-curvature term, all on the **per-example** scale.

```python
from snr_grad import (
    ActivationCurvature, GGNCurvature, LowRankCurvature, StabilityProbe,
    QuadraticStabilitySimulator, microbatch_gradients,
)

# K disjoint, equally sized microbatches at the current parameters; .grad and RNG restored.
# Keep correlated rows (same sequence / document / duplicate) in one microbatch:
# spreading them across microbatches makes the probe underestimate the noise.
grads = microbatch_gradients(model, loss_fn, batch, num_splits=32,
                             group_ids=sequence_ids)

curv = GGNCurvature(model, x_heldout, lambda out: mse(out, y_heldout))
# or, from DoPr-style activation statistics (cheaper, cruder):
# curv = ActivationCurvature.from_model(model, lambda m: m(x_heldout))

probe = StabilityProbe.from_microbatches(grads, microbatch_size=len(batch[0]) // 32,
                                         optimizer=optimizer, curvature=curv)
m = probe.measure(lr=3e-4, batch_size=256)
m.risk_trace_per_example, m.risk_trace_ci          # R and a log-scale jackknife-t interval
m.concentration, m.concentration_status            # None plus a reason when it abstains
m.noise_penalty, m.risk_score, m.flags             # risk_score is an uncalibrated ranking

# Checkpoint-local continuation: clones params and *all* optimizer state, then replays
# the real optimizer step on synthetic quadratic-surrogate gradients.
# A low-rank GGN keeps each simulated step cheap.
low = LowRankCurvature.from_proxy(curv, probe.params, rank=16, trace_probes=16)
sim = QuadraticStabilitySimulator.from_checkpoint(optimizer, probe, low, model=model,
                                                  loss0=val_loss, noise_model="resample",
                                                  noise_scaling="loss_proportional")
sim.run(n_seeds=16, horizon=200).summary()         # excursion frequency and severity
```

Pieces:

| Component | What it does |
| --- | --- |
| `frozen_update_map(opt)` | One-step linear map `P` for SGD, Adam/AdamW, `SNRAdamW` (gated or ungated) and `DoPr`. With `at_gradient=...`, Adam's map is the exact diagonal Jacobian, including the `g^2` dependence of `v`, which matters early in training. A gated optimizer states its own support in `opt.linearization` (`"diagonal"`, `"nonlinear"` or `"none"`): the Muon family, the rotated class and any optimizer with `mars=` or `schedule_free=` set return an explicit *unsupported* map, because a diagonal linearization of those updates would be wrong. |
| `ExactQuadraticCurvature` | A known dense or diagonal Hessian. Indefinite matrices raise an error unless you choose `psd_projection="clip"`, `"abs"` or `"none"` (the last is flagged `psd=False`). |
| `ActivationCurvature` | The `I_out kron C_h` per-layer proxy from the uncentered input correlation (`ActivationPreconditioner.covariance_snapshot()` is the new read-only DoPr accessor). Biases and norm parameters are listed as uncovered. |
| `LowRankCurvature` | The top-r eigenpairs of any proxy, computed by randomized subspace iteration, plus an optional isotropic remainder (deflated Hutchinson). It makes the simulator's per-step curvature cost two thin matrix products, and its `subspace()` (the eigenvectors) is the simulator's default projection. |
| `GGNCurvature` / `HessianCurvature` | Jacobian-vector and Hessian-vector products on a held-out batch. The Hessian backend may be indefinite and is never used for `D_eff`. |
| `CurvatureProxy` | The interface all proxies share: `matvec`, `quad`, `bilinear`, `matvec_flat(vec, params=None)`, the list `params` the proxy acts on, and `subspace()`. Every call is counted in `metadata.cost`. A new proxy sets `metadata` and `params` and implements `_matvec` (and `_quad` where cheaper). |
| `StabilityProbe` | GNS, `R` with a jackknife SE and a log-scale jackknife-t interval (`risk_trace_ci`), bias-corrected `D_eff`, and the local expected loss change. It **abstains** (`insufficient_samples`, `rank_not_resolved`, `indefinite_curvature`) instead of reporting a rank that `K` samples cannot resolve; the plug-in value is always at most `K-1`. `independent=False` disables every `1/B` extrapolation. |
| `QuadraticStabilitySimulator` | Seeded replay of the real optimizer on `L0 + g0^T d + d^T H d / 2`. The noise is fitted from the probe: Gaussian (`GaussianProbeNoise`, optionally Student-t), or resampled from the observed deviations (`ResampledProbeNoise`, which keeps heavy tails), with optional loss-proportional scaling. It runs Muon and SNR gates exactly, because it calls their real `step`. |
| `detect_excursions` | The shared, preregistered spike definition (trailing-median baseline, robust MAD threshold plus a relative floor, sustained divergence tracked separately). |
| `exact_noise_geometry`, `spectrum_metrics` | Ground truth for quadratic toys, and cheap activation-spectrum proxies, which are labelled as such. |

A follow-up study ([`studies/stability_study`](studies/stability_study/README.md)) tests
these pieces in depth: decoupling noise from sharpness, estimator calibration,
simulator noise models, optimizer timescales, correlated data, and network scale.

Caveats: these are local surrogate quantities, not calibrated spike probabilities (so there
is no `spike_probability` field). Correlated tokens break the `Sigma / B` scaling, and the
activation proxy assumes identity output curvature. See the benchmarks below for how well
each piece held up.

## Adam memory guard -- preventing preconditioner-memory spikes

Adam steps each coordinate by `lr * m_hat / (sqrt(v_hat) + eps)`. When a coordinate's
gradient goes quiet, its second moment `v_hat` decays at rate `beta2`. When the gradient
returns, the step can reach `A(beta1, beta2) = max_k (1-beta1^k)/sqrt(1-beta2^k)` times
`lr`: 6.6 for `beta2 = 0.999`, against at most about 1 in steady training. In
[study E9](studies/stability_study/README.md), such overshoots in a few converged
coordinates caused large, isolated loss spikes in small Transformer LMs trained on
confident targets. The curvature sensors above did not see them.

`GuardedOptimizer` wraps any Adam-family optimizer and bounds each coordinate's update
ratio at `limit` (default 1). By default (`mode="refill"`) it also raises the stale
second moment to the value at which the ratio equals `limit`, so the following steps are
damped too. Steady coordinates are untouched.

```python
from snr_grad import DoPr, GuardedOptimizer, MemoryGuardConfig, SNRAdamW, adam_update_overshoot

base = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.999))
opt = GuardedOptimizer(base)                     # limit=1.0, mode="refill"
sched = torch.optim.lr_scheduler.CosineAnnealingLR(base, T_max=1000)   # attach to base
loss.backward(); opt.step(); opt.zero_grad(); sched.step()

# Composes with the other wrappers and with the SNR optimizers:
opt = GuardedOptimizer(DoPr(SNRAdamW(model.parameters(), lr=3e-4), model),
                       MemoryGuardConfig(limit=1.0, mode="cap", track_stats=True))
opt.guard_stats                                  # {"max_ratio", "clipped", "refilled"}

# External form, around an optimizer you step yourself:
from snr_grad import MemoryGuard
guard = MemoryGuard(optimizer)
loss.backward(); guard.snapshot_(); optimizer.step(); guard.guard_()

# Monitoring only (free): per-parameter max |m_hat| / (sqrt(v_hat) + eps)
adam_update_overshoot(optimizer)
```

How it works:
- The guard snapshots the parameters, lets the base optimizer step, and then clips each
  coordinate's displacement to `limit * lr`.
- Decoupled weight decay is subtracted before clipping and left unchanged.
  `torch.optim.Adam`'s coupled decay is treated as part of the update.
- Because it acts on the actual step, it is exact whatever the base does to the
  gradient internally (gating, Grokfast, maximize, a `DoPr` stage).
- The refill needs Adam-style state (`exp_avg`, `exp_avg_sq`, `step`); parameters
  without it are only clipped. AMSGrad's `max_exp_avg_sq` is raised too.
- With `limit=math.inf` the wrapper reproduces the base optimizer to machine precision
  (tested).

Evidence (study E10; small LMs, 6 seeds each):
- On a configuration where AdamW spiked in 6 of 6 runs (severity up to 24.5), the
  wrapper with default settings left 1 run with an event, of severity 0.43.
- It did not change the loss on that task or on a standard, non-spiking language
  (late loss 1.680 for both).
- For comparison, AMSGrad still produced a spike of 19.4, and a larger `eps` on the
  biases did not help.
- These are small models, so treat the result as promising rather than established at
  scale.

Cost:
- One extra copy of the parameters, plus a few elementwise passes per step.
- On CPU, a full training step of a 110k- and a 1.6M-parameter Transformer took 28%
  and 12% longer. The share falls as forward and backward dominate.
- `track_stats=True` adds one device sync per step.

### Muon-style optimizers

Muon's lr is a step size in *spectral* norm: each step is about `lr_eff * U V^T`, the
orthogonalized momentum. `lr_eff` is the lr after Muon's shape-dependent adjustment. A
per-coordinate cap therefore does not fit it. Under `adjust_lr_fn="match_rms_adamw"` a
typical Muon coordinate already moves about 1.1 lr per step, so a cap at 1 would clip
every step. For the matrices a Muon-style optimizer orthogonalizes, the guard instead
bounds `||delta W||_2` at `spectral_limit * lr_eff`, scaling a larger step down as a
whole. It refills nothing, because there is no second moment. The other parameters
keep the per-coordinate guard and refill.

```python
from snr_grad import GuardedOptimizer, MemoryGuardConfig, muon_update_gain

matrices = [p for n, p in model.named_parameters() if p.ndim == 2 and "blocks" in n]
others = [p for p in model.parameters() if all(p is not m for m in matrices)]
muon = GuardedOptimizer(torch.optim.Muon(matrices, lr=0.02, adjust_lr_fn="match_rms_adamw"))
adamw = GuardedOptimizer(torch.optim.AdamW(others, lr=3e-4))      # the Adam memory guard
for opt in (muon, adamw):
    opt.step()

muon_update_gain()    # 1.2024: the largest Muon step, in units of lr_eff
```

- **Detection** (`geometry="auto"`). A parameter is treated in spectral norm when its
  group has `use_muon=True` (Keller Jordan's `MuonWithAuxAdam` and its descendants, so
  one wrapper covers both halves), or when it is 2-D and its group has `ns_steps`
  (`torch.optim.Muon`, and `SNRMuon`, which steps conv kernels per coordinate).
  Keller's single-device `Muon` has neither key; pass
  `geometry="spectral"` for it. `geometry="spectral"` or `"coordinate"` overrides the
  detection.
- **Shapes.** As in Keller's Muon, a 3-D parameter is a stack of matrices, each capped
  on its own, and a conv kernel is flattened to `(out, rest)`.
- **Nominal step.** `lr_eff` follows `torch.optim.Muon`'s `adjust_lr_fn`, and Jordan's
  `sqrt(max(1, shape[-2]/shape[-1]))` for `use_muon` groups. `spectral_lr_scale(param,
  group)` covers other conventions.
- **Plain Muon is untouched by default.** Newton-Schulz output never exceeds
  `muon_update_gain()`: 1.2024 for the standard coefficients, at any number of
  iterations. The default `spectral_limit=1.25` sits just above that, and the tests
  check that wrapped Muon matches plain Muon exactly.
  - The cap is a safety net for variants whose step can exceed the polar factor:
    row- or element-wise second moments as in NorMuon, gates, custom scalings.
  - `spectral_limit=1.0` enforces the nominal step. Use it with `power_iters=None`:
    power iteration converges slowly on Muon's nearly flat spectrum, and with 3
    iterations steps exceeded the bound by up to 13%. For bfloat16 or float16 parameters the cap stays
    approximate even then, because the result is rounded back onto the parameter's grid.
- **What it does not do.** Muon's documented failure is cumulative: flat update spectra
  grow weight norms and attention logits over many bounded steps (Musec,
  arXiv:2609.11655; Kimi K2's QK-Clip, arXiv:2507.20534). A per-step guard cannot see
  that; weight decay bounds it.

Evidence ([study E11](studies/stability_study/README.md); same setting as E10; Muon on
the hidden matrices, AdamW on the rest):
- Muon alone removed the large spikes: 1 of 6 runs with an event (severity 0.36),
  against 6 of 6 for AdamW (up to 13.0). The AdamW half still overshot to 3.4-5.3 lr.
- With both halves wrapped, 0 of 6 runs had an event, and the loss was unchanged.
- At Muon lr 0.3 the weight spectral norm reached about 550, and the loss degraded
  from 0.154 to 0.19-0.24 without isolated spikes. The guard made no difference, as
  expected. Weight decay 0.1 kept the norm at 25 but did not restore the loss.
- Literature notes: [`docs/muon-spikes-literature.md`](docs/muon-spikes-literature.md).

Scope: optimizers whose parameters hold the iterate.
- Per coordinate: `Adam`, `AdamW` (including `amsgrad`, `foreach` and `fused`),
  `SNRAdamW`, `MARSSNRAdamW`, and `DoPr` around one of these.
- In spectral norm: `torch.optim.Muon`, `MuonWithAuxAdam`-style optimizers, and the 2-D
  parameters of `SNRMuon`.
- Not meaningful with `schedule_free=` set, because the parameters then hold an
  interpolation.

Like `DoPr`, `GuardedOptimizer` is not a `torch.optim.Optimizer` subclass, so attach
schedulers to the base. The wrapper calls a `closure` once itself, so LBFGS-style
optimizers are not supported.

## Experimental extensions

The four classes besides `SNRAdamW` extend SNR gating to matrix-aware update strategies for 2D weight parameters. Non-2D parameters (biases, norms, vectors) use the standard SNR-gated AdamW update in all of them. The optional stages (Grokfast, MARS, schedule-free, freezing, adaptive thresholds) are options of every class, not separate classes.

### `SNRMuon` -- SNR-gated Muon orthogonalization

Combines SNR gating with Muon-style Newton-Schulz orthogonalization for 2D parameters:

- `gate_placement="after_ns"` (default): `q * Ortho(update)` -- gate the orthogonalized update
- `gate_placement="before_ns"`: `Ortho(q * update)` -- orthogonalize the gated update

```python
from snr_grad import SNRMuon

optimizer = SNRMuon(
    model.parameters(),
    lr=3e-4,
    gate="snr",
    gate_placement="after_ns",
    ns_steps=5,
)
```

### `RotatedSNRAdamW` -- Eigenbasis-rotated SNR gating

SOAP-style optimizer that maintains running estimates of the left and right gradient covariance matrices, periodically computes their eigenbases, and applies SNR gating in the rotated coordinate frame. This allows the gate to operate along the natural axes of gradient variation rather than the parameter axes.

```python
from snr_grad import RotatedSNRAdamW

optimizer = RotatedSNRAdamW(
    model.parameters(),
    lr=1e-3,
    gate="snr",
    basis_beta=0.95,            # EMA for covariance tracking
    basis_update_interval=50,   # re-compute eigenbasis every N steps
)
```

`denominator="centered"` replaces the rotated second moment with a centered variance fitted in the same basis (see [Centered Adam](#centered-adam-and-independent-variance-probes)).

### `SpectralSNRMuon` -- SVD-basis SNR gating

Applies SNR gating in the singular value decomposition (SVD) basis of a momentum matrix. Two options control what is gated and how the gated coefficients are used:

| Parameter | Options | Description |
|-----------|---------|-------------|
| `coefficients` | `"diagonal"` / `"full"` | Gate per singular value, or gate the full spectral coefficient matrix |
| `singular_values` | `"adam"` / `"gate"` | Normalise the gated coefficients Adam-style by `sqrt(v_hat)`, or use the gate itself as the singular values |

```python
from snr_grad import SpectralSNRMuon

optimizer = SpectralSNRMuon(
    model.parameters(),
    lr=1e-3,
    gate="snr",
    coefficients="diagonal",   # "diagonal" or "full"
    singular_values="adam",    # "adam" or "gate"
)
```

### Grokfast integration -- Slow-gradient pre-amplification

**Grokfast** tracks and amplifies slow-varying components of the gradients to accelerate generalization and grokking. It is an option of every class.

Grokfast operates via a **Pre-Gate Amplification** strategy: the slow-gradient moving average is computed and added to the gradient *before* the moments and SNR gates are calculated. This helps push parameters out of sharp local minima towards flat, broad valleys that generalize better.

```python
from snr_grad import GrokfastConfig, SNRAdamW

optimizer = SNRAdamW(
    model.parameters(),
    lr=1e-3,
    grokfast=GrokfastConfig(
        alpha=0.98,  # EMA decay factor for slow-gradient tracking
        lamb=2.0,    # slow-gradient amplification strength
    ),
)
```

#### Important Guidance: The Underdetermined vs. Overdetermined Trade-off

Based on rigorous regime sweeps on high-dimensional sparse regression, Grokfast slow-gradient amplification exhibits a critical trade-off:

1. **Underdetermined Regime ($n < d$, e.g., small datasets, high noise):**
   - **Do not use standard Grokfast.** In underdetermined settings, spurious correlations create persistent, static noise-fitting gradients. Grokfast will track and *amplify* this persistent noise-fitting component, leading to severe overfitting.
   - If Grokfast is required, always pair it with the SNR gate (`GrokfastConfig(lamb > 0)` and `lambda_pop > 0.0`), which acts as an adaptive filter to block the noise-amplifying updates.
2. **Overdetermined Regime ($n > d$, e.g., large clean datasets):**
   - **Highly Recommended.** When training data is abundant, the true signals have consistent, slow-moving gradients while noise cancels out. Grokfast excels in this well-determined regime, dramatically accelerating signal learning and slashing test MSE.

### MARS -- Variance-reduced SNR gating (`mars=MARSConfig()`, or `MARSSNRAdamW`)

Combines **ByteDance's MARS (Make Variance Reduction Shine, ICML 2025)** variance-reduction technique with SNR population-risk gating. It tracks historical gradient differences to construct a variance-reduced gradient direction, L2-clips it to prevent optimization spikes under heavy noise, and filters residual noise via the SNR gate. `MARSSNRAdamW` is `SNRAdamW` with `mars=MARSConfig()` as its default; the option works on every class.

`MARSConfig` fields:
1. **`gamma`** (0.025) and **`clip`** (1.0, or `None`): the STORM correction scale and the L2 clipping threshold for the corrected gradient.
2. **`apply_to_1d`** (`False`): whether 1D parameters (biases, layer norm gains) also get the MARS correction or use the plain gradient.
3. **`caution`** (`False`): the "caution" mechanism (from Cautious Optimizers, arXiv:2411.16085). Update coordinates whose sign disagrees with the current raw gradient are zeroed, and the remaining coordinates are scaled by the inverse of the fraction kept. The mask applies to the update only; the stored momentum is unchanged. It applies to parameters that use the MARS correction, and only in the per-coordinate classes (`SNRAdamW`, `MARSSNRAdamW`); the matrix classes reject it.

`denominator="centered"` divides by the variance of `c_t` around its moving mean instead of its raw second moment. See [Centered Adam](#centered-adam-and-independent-variance-probes).

```python
from snr_grad import MARSConfig, MARSSNRAdamW

optimizer = MARSSNRAdamW(
    model.parameters(),
    lr=1e-3,
    weight_decay=0.01,
    gate="snr",             # "snr", "soft", or "hard"
    mars=MARSConfig(
        gamma=0.025,        # STORM variance reduction scaling factor
        clip=1.0,           # L2 norm clipping threshold for corrected gradient (optional)
        apply_to_1d=False,  # 1D params use the plain gradient
        caution=True,       # mask update coordinates that disagree with the gradient
    ),
)
```

### ScheduleFree integration -- Iterate averaging without LR schedules

`schedule_free=ScheduleFreeConfig(...)` turns any class into its ScheduleFree (Defazio et al., [arXiv:2405.15682](https://arxiv.org/abs/2405.15682)) variant.

ScheduleFree replaces the need for LR schedules (warmup/cosine/linear) with built-in Polyak-Ruppert iterate averaging. The model parameters hold the gradient-evaluation point `y = (1 - beta) * z + beta * x` during training; the averaged iterate `x` (used at inference) is reconstructed on demand. The SNR gate is computed exactly as before and filters the per-step Adam-normalized gradient that drives the base sequence `z`. Adam's first moment `m_hat` is used *only* to compute the gate -- it does not appear in the update direction, because ScheduleFree's `y`-interpolation already provides the momentum role.

```python
from snr_grad import ScheduleFreeConfig, SNRAdamW

optimizer = SNRAdamW(
    model.parameters(),
    lr=3e-4,
    weight_decay=0.01,
    schedule_free=ScheduleFreeConfig(
        beta=0.9,            # y-interpolation factor (Polyak averaging strength)
        warmup_steps=500,    # optional linear warmup of effective lr (0 disables)
        lr_power=2.0,        # weight_t = lr_max ** lr_power (Defazio default)
    ),
)

# Training loop
optimizer.train()
for batch in train_loader:
    loss = compute_loss(model, batch)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

# Switch parameters to the averaged iterate x for validation:
optimizer.eval()
model.eval()
with torch.no_grad():
    validate(model)
# Restore y for resumed training:
optimizer.train()
model.train()
```

Calling `.step()` while in eval mode raises an explicit error. `optimizer.eval()` and `optimizer.train()` are idempotent, are no-ops for groups without `schedule_free=`, and survive `state_dict()` / `load_state_dict()` roundtrips.

Defaults follow the ScheduleFree paper: `beta=0.9`, `warmup_steps=0`, `lr_power=2.0`, `r=0.0`. Decoupled weight decay is applied through `y` (Defazio's choice). Grokfast and MARS compose with it.

### When to use which optimizer

Benchmarks on synthetic low-rank matrix recovery with anisotropic inputs reveal clear regimes where each method excels:

| Regime | Best method | Why |
|--------|------------|-----|
| **Axis-aligned sparsity + anisotropic inputs** | `RotatedSNRAdamW` | Eigenbasis rotation compensates for input covariance mismatch; per-coordinate SNR is confused by correlated gradient noise |
| **Dense signal (randomly rotated)** | `SNRAdamW` | Signal is distributed across all parameters; per-coordinate gating correctly treats all entries as having signal |
| **General 2D weights, mild overparameterization** | `SpectralSNRMuon (full)` | Full spectral gating captures cross-singular-value interactions |
| **High-noise, sparse/stochastic optimization** | `MARSSNRAdamW` | STORM variance reduction lowers the variance of the update direction; optional Caution drops update coordinates that disagree with the current gradient |
| **Non-2D parameters** | `SNRAdamW` | All matrix-basis methods fall back to SNRAdamW for 1D params |

The matrix-basis optimizers are **preconditioners**: they add value when there is structured sparsity in the gradient covariance eigenbasis. When signal is uniformly distributed across parameters, standard per-coordinate `SNRAdamW` is preferred.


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

### 8) Decision criteria for “ideal” SNR parameters

Treat a setting as ideal only if it is:

- **Consistently strong:** top quartile mean performance across benchmark families.
- **Stable:** low variance and low failure rate across seeds.
- **Efficient:** no large wall-clock penalty for the achieved gain.
- **Interpretable:** gate statistics align with expected noise suppression behavior.

This prevents overfitting to one benchmark and yields deployable parameter guidance.

## Hyperparameter tuning notes

Empirical results from controlled sweeps on sparse linear regression (d=200, k=5, n=100, high noise). See `studies/hyperparameter_study/` for full experiment code and data.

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

## Benchmarks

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
```

### `benchmark.py` -- Core SNR gating evaluation

Sparse linear regression (d=200, k=5 signal features, n=100 training samples, high noise). Demonstrates that SNR gating suppresses updates to the 195 irrelevant features while allowing signal features through. Compares both `"snr"` and `"soft"` gate types.

**Output:** `benchmarks/benchmark_main_*.png`, `benchmark_weights_*.png`, `benchmark_summary_*.png`

### `benchmark_muon.py` -- SNRMuon hybrid evaluation

Two-layer linear network so 2D weight matrices trigger Muon's Newton-Schulz orthogonalization path. Compares SNRMuon (gate after and before Newton-Schulz), SNRAdamW, and AdamW.

**Output:** `benchmarks/benchmark_muon_*.png`

### `benchmark_spectral.py` -- Spectral & rotated optimizer evaluation

Same two-layer sparse regression task, comparing RotatedSNRAdamW, SpectralSNRMuon (diagonal/full coefficients, Adam-normalised or gate singular values), SNRAdamW, and AdamW. Includes a per-seed heatmap showing improvement ratios vs AdamW.

**Output:** `benchmarks/benchmark_spectral_*.png`

### `benchmark_hard.py` -- Low-rank matrix recovery stress test

The most demanding benchmark. Recovers a rank-5 matrix in R^{100x100} from noisy observations with anisotropic input covariance (condition number 100). Tests both axis-aligned and randomly-rotated signal conditions to delineate when matrix-basis gating helps vs hurts.

Metrics tracked: relative Frobenius error, left/right singular subspace alignment, effective (stable) rank, and singular value spectrum of the learned matrix.

**Key finding:** RotatedSNRAdamW reduces Frobenius error by ~34% vs AdamW in the aligned+anisotropic regime, but per-coordinate methods are ~2x better when the signal is dense (rotated case). This clearly shows the matrix-basis methods are preconditioners for structured problems, not universal improvements.

**Output:** `benchmarks/benchmark_hardrot_*.png`

### `benchmark_matrix_defaults.py` -- Defaults of the rotated and spectral classes

Runs `RotatedSNRAdamW` and `SpectralSNRMuon` with the gate set to `"soft"` or `"snr"` and beta2 set to 0.95 or 0.999, each at its best learning rate from a grid of eight (3e-4 to 1), on five tasks with five seeds: low-rank matrix recovery with a dense or an axis-aligned target, MLP regression on a noisy teacher, MLP classification with 20% flipped training labels, and a one-block transformer on a random bigram chain.

| Setting | `RotatedSNRAdamW` score | `SpectralSNRMuon` score |
|---|---|---|
| `"soft"`, 0.95 (old default) | 1.42 | 1.04 |
| `"soft"`, 0.999 | 1.46 | 1.04 |
| `"snr"`, 0.95 (new default) | 1.06 | 1.04 |
| `"snr"`, 0.999 (as `SNRAdamW`) | 1.08 | 1.07 |

The score is the geometric mean over tasks of a setting's final error divided by the best setting's error on that task; 1.00 means best on every task. With `RotatedSNRAdamW` the `"snr"` gate wins four of the five tasks, by a factor of 3.2 on the language model; the `"soft"` gate wins only the axis-aligned low-rank task, and its best learning rates are 10 to 100 times larger. With `SpectralSNRMuon` the two gates tie overall: `"soft"` is better on the teacher regression and `"snr"` on the language model. Beta2 = 0.999 is no better than 0.95 for `RotatedSNRAdamW` and worse for `SpectralSNRMuon` on the language model. Both classes therefore default to `gate="snr"` and keep `betas=(0.9, 0.95)`. A learning rate tuned for `RotatedSNRAdamW` with the old `"soft"` default is likely too large for the new one.

**Output:** `benchmarks/matrix_defaults.md` (per-task table) and `benchmarks/matrix_defaults_results.json` (every run, with its learning curve)

### `benchmark_mars_snr.py` -- MARS & Cautious SNR evaluation

Sparse linear regression (d=200, k=5 signal features, n=100 training samples, high noise) comparing MARSSNRAdamW (with and without Caution), SNRAdamW, and standard AdamW. Every arm uses the same learning rate (0.1) over five seeds; no rate is tuned per arm. Mean final test MSE, against an irreducible 9: AdamW 45.5, SNRAdamW 32.3, MARSSNRAdamW 30.8, and MARSSNRAdamW with Caution 28.5. Caution gave the lowest test MSE on all five seeds. An earlier version multiplied the stored momentum by the caution mask instead of masking the update; that version gave 34.6, worse than MARSSNRAdamW without Caution.

**Output:** `benchmarks/benchmark_mars_curves.png`, `benchmarks/benchmark_mars_weights.png`, `benchmarks/benchmark_mars_summary.png`

### `benchmark_variance_estimators.py` -- Variance-backend comparison

Compares how `grad_variances` is supplied to the SNRAdamW gate -- EMA-only (baseline), exact per-sample variance every step, exact every 10 steps, the cheap microbatch (split-batch) estimator at K=2/K=4, and an adaptive `triggered` controller -- across **three regimes**, reporting test loss, probe budget, and ground-truth gate quality (signal-vs-noise separation and AUC, since the true signal coordinates are known). Run `python benchmark_variance_estimators.py` for all three, or `--task {stationary,drift,switch,all}`.

The internal EMA estimates variance *over time* via `s_t = rho*s_{t-1} + (1-rho)*(g_t - m_{t-1})^2`. This equals the within-batch sampling variance only when the gradient distribution is **stationary**. Its blind spot is non-stationarity: on a coordinate whose true gradient is large and *changing*, `(g_t - m_{t-1})^2` is inflated by the drift, so the EMA over-estimates variance there and the gate wrongly suppresses it. Exact and microbatch estimators measure variance *within the current batch* and are immune to this. So the real question is not "is exact better than the EMA?" but **"when is the EMA stale?"** -- exact/microbatch variance acts as a regime-change detector and short-horizon correction.

**When is the EMA stale? A staleness detector.** Probing exact variance periodically and comparing it to the internal EMA gives two cheap signals: the log-variance gap `|log s_exact - log s_ema|` and the gate impact `|q_exact - q_ema|`. They stay low when the EMA is well-calibrated and spike when it goes stale. Across regimes: the signal is highest under continuous **drift** (the EMA is perpetually behind), spikes at an abrupt **task switch**, and -- tellingly -- is also elevated during *early* "stationary" training, when feature learning makes gradients genuinely non-stationary, before settling.

![Staleness detector across regimes](benchmarks/benchmark_variance_staleness.png)

**Stationary target (control):** the EMA is already well-calibrated, so exact-every-step tracks it closely and the high-variance microbatch estimators slightly *hurt* (they add noise where none is needed). EMA-only is the right default here.

![Variance backends, stationary regime: test loss](benchmarks/benchmark_variance_stationary_curves.png)

**Non-stationary (drifting) target:** the signal coordinates oscillate, so their gradient is persistently large and time-varying. Here the EMA over-estimates signal-coordinate variance by roughly **10x** (`s_ema/s_exact` median ≈ 10) and throttles the signal (it applies a mean gate of ~0.14 to signal coords, vs ~0.28-0.50 for the within-batch estimators). The within-batch estimators recover a large chunk of that: **exact/step ≈ 17% lower tracking error than EMA-only, microbatch K=4 ≈ 14%, and even the cheap K=2 ≈ 5%**, with higher signal-vs-noise AUC. Note that exact-every-10 barely helps under *fast* drift -- a hybrid cadence must be tightened when the target moves quickly.

![Variance backends, drift regime: test loss relative to EMA](benchmarks/benchmark_variance_drift_curves.png)

**Abrupt task switch:** the target's signal support is swapped at step 300 (a clean single regime-change event, standing in for curriculum boundaries, schedule changes, RL target syncs, or unfreezing). The EMA's variance state is calibrated to the old task and lags through the transition; the within-batch estimators recover faster (exact/step ≈ 24% lower tracking error, microbatch K=4 ≈ 16%).

![Variance backends, switch regime: test loss relative to EMA](benchmarks/benchmark_variance_switch_curves.png)

**Adaptive `triggered` controller.** Rather than always probing, run EMA by default, probe exact every 20 steps, and -- when the gate divergence `|q_exact - q_ema|` *spikes* above its running baseline -- switch to exact variance for a short correction window. This recovers most of exact's regime-change benefit at a fraction of the probe budget: on the switch it gets **≈ 13% (vs exact's 24%) using ~390 probes instead of 600**, and on stationary it defers to the EMA and probes little (so it stays much closer to EMA than always-on exact does). The summary's third panel reports probes-per-run as the cost axis.

![Variance backends, switch regime: gate quality and cost](benchmarks/benchmark_variance_switch_summary.png)

**Takeaway:** the EMA is a good, cheap default on stationary problems; an exact or microbatch within-batch estimate earns its cost precisely when the gradient distribution is non-stationary (drifting targets, abrupt switches, fast curriculum/schedule changes, strong transients) -- and a staleness-triggered controller can spend that cost only when it pays off. The cleaner research framing is **adaptive variance freshness**, not "better variance estimation."

**Output:** `benchmarks/benchmark_variance_{stationary,drift,switch}_{curves,summary}.png`, `benchmark_variance_staleness.png`

### `benchmark_adaptive_threshold.py` -- Adaptive vs static gate under regime shifts

A sparse linear regression (`d=200`, `k=5` true signal coordinates → 2.5% active fraction) on a deliberately **nonstationary** schedule: the noise level jumps at step 1000 and the signal support moves at step 2000. Because the true signal coordinates are known, the benchmark measures what mean gate alone cannot disambiguate -- not just binary active fraction, but **update-mass allocation**: the cumulative signal/noise update-mass ratio, precision@k (are the top-k `r=m²/s` coordinates the true signal?), and the distribution of `r` for signal vs noise coordinates.

**Key findings.**

1. *A quota is the wrong objective.* A plain `target_active_fraction` forces a fixed fraction active even when no coordinate deserves it. Excess test loss improves monotonically as the quota approaches the true 2.5% sparsity (and as `active_gate_threshold` drops), but the best quota only *matches* static SNR — it never beats it.
2. *Adaptive conservatism beats static.* Adding an absolute SNR floor (`min_snr_threshold`) turns the target into a cap: the controller stays maximally conservative when nothing clears the floor. This is the first adaptive config to beat static SNR's excess test loss, and the floor sweep shows a clear sweet spot (around `min_snr_threshold ≈ 1–2`). It also allocates relatively more update mass to signal coordinates than any quota config.
3. *Shocks should be conditional.* `shock_then_sparsify` opens its budget only when the top coordinates separate from the bulk, otherwise it just recalibrates faster — so it does not admit noise when a shift brings none.

The takeaway: tie the target to expected signal density, prefer a **cap + SNR floor** over a quota, and respond to regime shifts by recalibrating rather than automatically opening the gate.

![Adaptive vs static gate: allocation diagnostics](benchmarks/benchmark_adaptive_threshold.png)

![Distribution of r by signal vs noise](benchmarks/benchmark_adaptive_threshold_rdist.png)

![Sparsity and SNR-floor sweeps](benchmarks/benchmark_adaptive_threshold_sweep.png)

**Output:** `benchmarks/benchmark_adaptive_threshold.png`, `benchmarks/benchmark_adaptive_threshold_rdist.png`, `benchmarks/benchmark_adaptive_threshold_sweep.png`

## Diagnostics

Enable `track_stats=True` (any class) to inspect gate behaviour after each step (disabled by default to avoid potential device-sync overhead):

```python
stats = optimizer.last_stats  # GateStats or None
if stats:
    print(f"mean gate: {stats.mean_gate:.4f}")
    print(f"gate range: [{stats.min_gate:.4f}, {stats.max_gate:.4f}]")
    print(f"mean s_hat: {stats.mean_s_hat:.6f}")
    print(f"mean m^2: {stats.mean_m2:.6f}")
    print(f"frozen: {stats.parameters_frozen} params, {stats.elements_frozen} elements")
```

Every gated optimizer also gives a read-only view of its state:

- `optimizer.inspect(p)` returns a `Moments` view of one parameter (`step`, `beta1`, `beta2`,
  `eps`, `basis` (`"coordinate"`, `"rotated"` or `"spectral"`), `m_hat`, `s_hat`,
  `denom_sq()`, `update_ratio()`, ...). `snr_grad.moments(optimizer, p)` gives the same
  view for `torch.optim.Adam` / `AdamW` (including AMSGrad) and through any wrapper.
- `optimizer.gate_for(p, variance=None, *, gate=None)` recomputes the gate a parameter
  would get, from its stored state or from a supplied variance, without changing anything.
- `optimizer.linearization` says whether the stability tools can linearize the update
  (`"diagonal"`, `"nonlinear"` or `"none"`).

## API reference

### Optimizer classes

`SNRAdamW`, `MARSSNRAdamW`, `SNRMuon`, `RotatedSNRAdamW` and `SpectralSNRMuon` all take
`(params, lr=1e-3, *, ...)` with the shared options below, plus their own geometry
options. All share one step (`GatedOptimizer`), so per-group overrides of any option are
validated the same way.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `lr` | `float` | `1e-3` | Learning rate |
| `betas` | `tuple[float, float]` | `(0.9, 0.999)`; `(0.9, 0.95)` for the rotated and spectral classes | Adam moment coefficients |
| `rho` | `float` | `0.99` | EMA coefficient for gradient variance |
| `eps` | `float` | `1e-8` | Adam denominator epsilon |
| `gate_eps` | `float` | `1e-12` | Gate denominator epsilon |
| `weight_decay` | `float` | `0.0` | Decoupled weight decay |
| `gate` | `"soft" \| "snr" \| "hard" \| "none"` | `"snr"` | Gate type (see Gate types) |
| `denominator` | `"adam" \| "centered"` | `"adam"` | Scaling statistic for the update |
| `centered_warmup` | `int` | `50` | Uncentered startup steps per centered parameter |
| `lambda_pop` | `float` | `1.0` | Population-risk scaling factor |
| `alpha` | `float \| "online" \| "finite"` | `"online"` | Leave-one-out coefficient |
| `batch_size` | `int \| None` | `None` | Required when `alpha="finite"` |
| `dataset_size` | `int \| None` | `None` | Required when `alpha="finite"` |
| `maximize` | `bool` | `False` | Maximize the objective instead of minimizing |
| `track_stats` | `bool` | `False` | Collect per-step gate diagnostics (`last_stats`) |
| `freeze` | `FreezeConfig \| dict \| None` | `None` | Freeze long-gated parameters (see Freezing) |
| `grokfast` | `GrokfastConfig \| dict \| None` | `None` | Slow-gradient amplification |
| `mars` | `MARSConfig \| dict \| None` | `None`; `MARSConfig()` for `MARSSNRAdamW` | MARS variance reduction |
| `schedule_free` | `ScheduleFreeConfig \| dict \| None` | `None` | Schedule-free iterate averaging |
| `adaptive_threshold` | `AdaptiveThresholdConfig \| dict \| None` | `None` | Self-tune `lambda_pop`/`alpha` to hold a target gate behaviour (see Adaptive thresholding) |

Geometry options:

| Class | Parameter | Default | Description |
|-------|-----------|---------|-------------|
| `SNRMuon` | `ns_steps` | `5` | Newton-Schulz iterations |
| `SNRMuon` | `gate_placement` | `"after_ns"` | Gate the orthogonalized update, or orthogonalize the gated one (`"before_ns"`) |
| `RotatedSNRAdamW` | `basis_beta` | `0.95` | EMA for the left/right covariance |
| `RotatedSNRAdamW` | `basis_update_interval` | `50` | Steps between eigenbasis updates |
| `RotatedSNRAdamW` | `basis_statistic` | `"second_moment"` | `"covariance"` fits the axes to centered residuals |
| `SpectralSNRMuon` | `momentum` | `0.9` | Momentum of the matrix whose SVD gives the basis |
| `SpectralSNRMuon` | `singular_values` | `"adam"` | `"adam"` or `"gate"` (see SpectralSNRMuon) |
| `SpectralSNRMuon` | `coefficients` | `"diagonal"` | `"diagonal"` or `"full"` |

Methods beyond `torch.optim.Optimizer`: `inspect(p)`, `gate_for(p, variance=None, *, gate=None)`,
`linearization`, `count_frozen()`, `get_threshold_state()`, `reset_threshold_state()`,
and `train()` / `eval()` for schedule-free groups.

### Option configs

- **`FreezeConfig(threshold=0.05, patience=200, recheck_interval=1000, beta=0.99)`**
- **`GrokfastConfig(alpha=0.98, lamb=2.0)`**
- **`MARSConfig(gamma=0.025, clip=1.0, apply_to_1d=False, caution=False)`**
- **`ScheduleFreeConfig(beta=0.9, warmup_steps=0, lr_power=2.0, r=0.0)`**

### `AdaptiveThresholdConfig(**kwargs)`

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

### Helper functions

- **`resolve_alpha(alpha, *, batch_size, dataset_size)`** -- Resolve an alpha spec to a float.
- **`compute_gate(m_hat, s_hat, *, gate, alpha, lambda_pop, gate_eps)`** -- Compute the gate tensor from bias-corrected moments.
- **`per_sample_variance_term(per_sample_grads)`** -- Compute exact diagonal variance from per-example gradients.

### Adam memory guard (`snr_grad.guard`)

See [Adam memory guard](#adam-memory-guard----preventing-preconditioner-memory-spikes) for usage.

- **`GuardedOptimizer(base_optimizer, config=None)`** -- Delegating wrapper: snapshot, `base.step()`, then clip (and refill). Exposes `guard_stats`; other attributes forward to the base.
- **`MemoryGuard(optimizer, config=None)`** -- External form: `.snapshot_()` before and `.guard_()` after the base step; `.last_stats`.
- **`MemoryGuardConfig(limit=1.0, mode="refill", decoupled_weight_decay=None, track_stats=False, spectral_limit=1.25, geometry="auto", spectral_lr_scale=None, power_iters=3)`** -- `mode` is `"refill"` or `"cap"`; `decoupled_weight_decay=None` auto-detects (`torch.optim.Adam` is coupled, everything else decoupled unless the group says otherwise). `spectral_limit` bounds `||delta W||_2 / lr_eff` for orthogonalized (Muon) matrices; `geometry` is `"auto"`, `"spectral"` or `"coordinate"`; `spectral_lr_scale(param, group)` overrides the factor between the group lr and the nominal spectral step; `power_iters=None` computes `||delta W||_2` exactly (SVD) instead of by warm-started power iteration.
- **`adam_update_overshoot(optimizer)`** -- Per-parameter `max |m_hat| / (sqrt(v_hat) + eps)` from Adam-style state; a free spike monitor.
- **`adam_reactivation_gain(beta1, beta2, silence=inf, return_ratio=1.0)`** -- The bound `A` on a reactivated coordinate's step, in units of `lr`.
- **`muon_update_gain(ns_coefficients=(3.4445, -4.7750, 2.0315), steps=5)`** -- The largest singular value of a Muon step, in units of its adjusted lr (1.2024 for the standard coefficients; 1 for a convergent iteration).

### Variance estimation (`snr_grad.variance`)

See [Exact and cheap variance estimation](#exact-and-cheap-variance-estimation) for usage.

Every estimator takes `loss_fn(model, batch) -> scalar loss averaged over examples` and an optional `params`.

- **`ExactVarianceEstimator(*, chunk_size, include_params, exclude_params, exclude_norm, dtype)`** -- Exact per-example-gradient variance backend; `.estimate(model, loss_fn, batch, params=None)`.
- **`MicrobatchVarianceEstimator(num_splits, *, write_mean_grad=True)`** -- Cheap split-batch backend; owns the backward pass unless `write_mean_grad=False`.
- **`backward_with_microbatch_variance(model, loss_fn, batch, *, num_splits=2, params, group_ids, write_mean_grad=True)`** -- Functional split-batch estimator returning `(loss, grad_variances)`.
- **`microbatch_gradients(model, loss_fn, batch, *, num_splits, params, group_ids, preserve_rng, equal_splits)`** -- `K` chunk mean gradients as a read-only probe.
- **`mean_gradient(grads)`**, **`variance_of_mean(grads)`** -- Reducers over a list of chunk gradients.
- **`per_example_variance_from_batch_mean(s, batch_size)`** -- Converts the `grad_variances` scale to the per-example scale.
- **`per_sample_grad_variances(model, loss_one_sample_fn, batch, *, params, buffers, chunk_size)`** -- Low-level exact per-example variance via `torch.func`, for a loss already written as `loss(params, buffers, example)`.
- **`compare_gate_with_external_variance(optimizer, grad_variances)`** -- Diagnostic: how an external variance estimate would change the gate.

## Scope

This package implements the **diagonal SNR / population-risk gated AdamW update** (Algorithm 1 from the paper) along with experimental extensions to matrix-aware gating strategies (rotated eigenbasis, SVD-basis, and Muon-style orthogonalization). It does not implement:

- Distributed aggregation of variance across ranks (estimates are process-local)
- Multi-epoch total-variation corrections for replayed batches
- The full leave-one-out estimator pipeline (only the derived diagonal gate is implemented)

## Citation

```bibtex
@article{litman2026theory,
    title   = {A Theory of Generalization in Deep Learning},
    author  = {Litman, Elon and Guo, Gabe},
    journal = {arXiv preprint arXiv:2605.01172},
    year    = {2026},
}
```

## License

MIT
