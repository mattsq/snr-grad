# Optimizers and the SNR gate

Part of the [snr-grad documentation](../README.md#documentation).

This page covers the five optimizer classes, the gate they share and its options, and how
to inspect the gate. The optional stages that every class accepts (freezing, adaptive
thresholds, Grokfast, MARS and ScheduleFree) are described in
[Training options](training-options.md). Default values for every option are in the
[API reference](api.md).

- [The five classes](#the-five-classes)
- [Gate types](#gate-types)
- [Finite-dataset correction](#finite-dataset-correction)
- [Centered Adam and independent variance probes](#centered-adam-and-independent-variance-probes)
- [Matrix-aware classes](#matrix-aware-classes-experimental-extensions)
- [When to use which optimizer](#when-to-use-which-optimizer)
- [Inspecting the gate](#inspecting-the-gate)

## The five classes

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

![Mean step against gradient SNR for Adam and centered denominators](../benchmarks/whitening/centered_mechanism.png)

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
[Paired results, figures and reproduction commands](../benchmarks/whitening/README.md)

Every class accepts the same `denominator` and `centered_warmup` options.
`grad_variances` and `denominator_variances` describe coordinates, so they apply only to
parameters whose moments live in the coordinate basis: an entry for a 2-D parameter of
`RotatedSNRAdamW` or `SpectralSNRMuon` raises `ValueError` before anything is updated.

- With [`mars=MARSConfig()`](training-options.md#mars----variance-reduced-snr-gating) the optimizer centers the corrected gradient `c_t`, which is
  also what its momentum and gate see. Parameters that skip the MARS correction
  (`MARSConfig(apply_to_1d=False)`, the default, for 1-D parameters) center the raw
  gradient.
- `RotatedSNRAdamW` fits the mean and variance of 2-D parameters in its rotated
  basis. At each basis change the mean is rotated exactly, and the variance is
  rotated by the squared rotation, the approximation SOAP uses for the second
  moment. Other parameters use the `SNRAdamW` centered update. The centered
  denominator can be combined with either `basis_statistic`.

The repository has no benchmark results for these two combinations yet.

## Factored gate variance (`gate_variance`)

Every gated parameter keeps three buffers of its own size: the first moment, the
denominator's second moment and the gate's variance EMA `s`. That is 1.5 times AdamW's
optimizer memory. `gate_variance="factored"` stores `s` for a matrix as two vectors instead,
EMAs of the row and column means of the squared deviation, and rebuilds
`s_ij = row_i * col_j / mean(row)` when the gate needs it. This is the rank-one
reconstruction Adafactor uses for the second moment. An `m x n` matrix then keeps `m + n`
values for the gate instead of `m * n`, which cuts the optimizer state by about a third
(from 3.0x to about 2.05x the parameter bytes in the benchmark below).

```python
opt = SNRMuon(model.parameters(), lr=0.03, noise_scale="column", betas=(0.95, 0.99),
              gate_variance="factored")
```

It applies to 2-D parameters whose moments are per coordinate: every matrix of
`SNRAdamW`, `MARSSNRAdamW` and `SNRMuon`. Other parameters, and the matrices of
`RotatedSNRAdamW` and `SpectralSNRMuon` (whose moments live in another basis), keep the
full buffer. `inspect(p).s_hat` and `gate_for(p)` return the rebuilt full-size variance.

In [`benchmark_factored_variance.py`](benchmarks.md#benchmark_factored_variancepy----factored-gate-variance)
the factored state tied the full one on four of five stationary tasks (geometric mean
1.008x for `SNRAdamW`, 0.996x for the best `SNRMuon` setting), but the one transformer task
was 2-8% worse in every seed. The default stays `"full"`; use `"factored"` when optimizer
memory is the constraint, and check it on your own model.

## Matrix-aware classes (experimental extensions)

The four classes besides `SNRAdamW` extend SNR gating to matrix-aware update strategies for 2D weight parameters. Non-2D parameters (biases, norms, vectors) use the standard SNR-gated AdamW update in all of them. The optional stages (Grokfast, MARS, schedule-free, freezing, adaptive thresholds) are options of every class, not separate classes; see [Training options](training-options.md).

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

#### NAMO noise scale (`noise_scale`)

`noise_scale="column"` replaces the orthogonalized Adam ratio with NAMO-D's step
([Zhang, Liu and Schaeffer, *Adam Improves Muon*, arXiv:2602.17080](https://arxiv.org/abs/2602.17080)):
orthogonalize the first moment `m_hat`, then scale each column by

```
d_j = ||m_hat[:, j]|| / (sqrt(sum_i v_hat[i, j]) + eps)
```

clamped to `[c * mean(d), mean(d) / c]` with `c = noise_scale_clamp` (default 0.1).
`d_j` is near 1 when a column's gradient is consistent from step to step and near 0 when
it is mostly noise, so it is a column-level SNR scale on top of the per-coordinate gate.
`noise_scale="matrix"` is NAMO, one factor `||m_hat||_F / (sqrt(sum v_hat) + eps)` per
matrix. The gate applies as before: after the orthogonalization by default, or before it
with `gate_placement="before_ns"`. The option uses the moments the optimizer already
keeps, so it adds no state.

```python
optimizer = SNRMuon(model.parameters(), lr=3e-2, noise_scale="column", betas=(0.95, 0.99))
```

On the five tasks of [`benchmark_recent_papers.py`](benchmarks.md#benchmark_recent_paperspy----three-2026-optimizer-papers),
this setting had the best score of every configuration tested, 15% better than the
default `SNRMuon` (about 11% from the noise scale and 4% from the betas), and it
beat `SNRAdamW` on four of the five tasks. Its best learning rates were about 10 times
those of the default `SNRMuon`, because `d_j` is below 1. The default stays
`noise_scale="none"`.

#### Newton-Schulz schedule (`ns_schedule`)

`SNRMuon` orthogonalizes with five steps of the classical cubic `1.5 x - 0.5 x^3` (two
matrix products a step). That iteration converges to the polar factor but slowly: a
small singular value grows by at most 1.5x a step, so after five steps the Newton-Schulz
output is far from orthogonal (relative error 0.45 to 0.76 against `U V^T` on the
inputs of the benchmark tasks). Two alternatives are available:

- `ns_schedule="relaxed_cubic"`: the per-step cubic schedule of
  [Huang, *How Much Orthogonalization Does Muon Need?*, arXiv:2606.00371](https://arxiv.org/abs/2606.00371).
  Same cost as the default, maps singular values in `[7e-3, 1]` into `[0.77, 1.3]`.
  Steps after the fifth use the classical cubic.
- `ns_schedule="quintic"`: Jordan et al.'s `(3.4445, -4.7750, 2.0315)`, plain Muon's.
  Closest to orthogonal of the three, 1.5x the matrix products of a cubic step on square
  matrices.

On the five tasks of [`benchmark_muon_ns.py`](benchmarks.md#benchmark_muon_nspy----how-much-orthogonalization-muon-needs),
more orthogonalization did not help `SNRMuon`: the three schedules tie on the default
configuration, and with `noise_scale="column", betas=(0.95, 0.99)` the classical cubic
is 3% better than the relaxed cubic and 5% better than the quintic. The default stays
`"cubic"`. For plain Muon, the relaxed cubic matched the quintic at two-thirds of the
matrix products, as the paper reports. The relaxed cubic's steps can reach 1.3 lr_eff
(`muon_update_gain("relaxed_cubic")`), above the memory guard's default
`spectral_limit=1.25`.

#### Why gate Muon

Xie, *Muon Under Gradient Noise and the Limits of Orthogonalization Near Optima*
([arXiv:2609.32861](https://arxiv.org/abs/2609.32861)), shows that once minibatch noise
dominates, orthogonalization adds covariance to the step, and that this raises the
stationary loss floor at every stable step size; momentum reduces the extra covariance
but does not remove it. The gate and the NAMO noise scale both shrink directions whose
gradient is mostly noise, instead of giving them the full-size step that the polar
factor gives every singular direction. More Muon notes are in
[`muon-spikes-literature.md`](muon-spikes-literature.md).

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

## When to use which optimizer

Benchmarks on synthetic low-rank matrix recovery with anisotropic inputs reveal clear regimes where each method excels:

| Regime | Best method | Why |
|--------|------------|-----|
| **Axis-aligned sparsity + anisotropic inputs** | `RotatedSNRAdamW` | Eigenbasis rotation compensates for input covariance mismatch; per-coordinate SNR is confused by correlated gradient noise |
| **Dense signal (randomly rotated)** | `SNRAdamW` | Signal is distributed across all parameters; per-coordinate gating correctly treats all entries as having signal |
| **General 2D weights, mild overparameterization** | `SpectralSNRMuon (full)` | Full spectral gating captures cross-singular-value interactions |
| **High-noise, sparse/stochastic optimization** | `MARSSNRAdamW` | STORM variance reduction lowers the variance of the update direction; optional Caution drops update coordinates that disagree with the current gradient |
| **Non-2D parameters** | `SNRAdamW` | All matrix-basis methods fall back to SNRAdamW for 1D params |

The matrix-basis optimizers are **preconditioners**: they add value when there is structured sparsity in the gradient covariance eigenbasis. When signal is uniformly distributed across parameters, standard per-coordinate `SNRAdamW` is preferred.

## Inspecting the gate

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
