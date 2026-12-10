# snr-grad

A PyTorch optimizer that adds an SNR / population-risk gate to AdamW, based on
[arXiv:2605.01172](https://arxiv.org/abs/2605.01172).

The gate suppresses parameter updates that are dominated by gradient noise, allowing only
updates with a strong signal-to-noise ratio to pass through. Around the gate, the package
provides five optimizer classes, optional training stages, gradient-variance estimators,
two wrappers that work with any PyTorch optimizer, and read-only stability diagnostics.
[Capabilities at a glance](#capabilities-at-a-glance) lists all of them, and each row
links to a page with the details.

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

The default gate, `gate="snr"`, is a smooth shrinker that is robust out of the box. Use
`gate="soft"` for the paper's exact Algorithm 1.

## Capabilities at a glance

| Capability | What it does | Entry points | Details |
|---|---|---|---|
| **SNR gate** | Scales each coordinate's update by its gradient signal-to-noise ratio. Four gate shapes, a finite-dataset correction, an optional centered denominator and an optional factored variance state (about a third less optimizer memory). | `gate`, `lambda_pop`, `alpha`, `rho`, `denominator`, `gate_variance` | [Optimizers](docs/optimizers.md#gate-types) |
| **Update geometries** | The same gated step per coordinate, with MARS, after Muon's Newton-Schulz orthogonalization (optionally with NAMO's noise scale), in a SOAP-style eigenbasis, or in an SVD basis. | `SNRAdamW`, `MARSSNRAdamW`, `SNRMuon`, `RotatedSNRAdamW`, `SpectralSNRMuon` | [Optimizers](docs/optimizers.md#the-five-classes) |
| **Freezing** | Turns off backward compute for parameters whose gate stays near zero, and rechecks them periodically. | `freeze=FreezeConfig()` | [Training options](docs/training-options.md#freezing-low-snr-parameters-to-save-backward-compute) |
| **Adaptive thresholds** | Moves `lambda_pop` or `alpha` during training to hold a target gate behaviour, with an optional response to regime shifts. | `adaptive_threshold=AdaptiveThresholdConfig(...)` | [Training options](docs/training-options.md#adaptive-thresholding-self-tuning-the-gate) |
| **Grokfast** | Amplifies slow gradient components before the moments and the gate. | `grokfast=GrokfastConfig()` | [Training options](docs/training-options.md#grokfast----slow-gradient-pre-amplification) |
| **MARS** | Variance-reduced (STORM) gradient with clipping and optional Caution masking. | `mars=MARSConfig()` | [Training options](docs/training-options.md#mars----variance-reduced-snr-gating) |
| **ScheduleFree** | Iterate averaging in place of a learning-rate schedule. | `schedule_free=ScheduleFreeConfig()` | [Training options](docs/training-options.md#schedulefree----iterate-averaging-without-lr-schedules) |
| **Variance estimation** | Exact (per-example), split-batch, accumulation or data-parallel gradient variance that replaces the gate's internal estimate, optionally smoothed, and a check of whether it would change the gate. | `ExactVarianceEstimator`, `backward_with_microbatch_variance`, `GradientAccumulationVariance`, `DataParallelVariance`, `grad_variance_smoothing`, `compare_gate_with_external_variance` | [Variance estimation](docs/variance-estimation.md) |
| **Activation preconditioning (DoPr)** | Conditions each layer's gradient on the inverse covariance of its input activations, to reduce test-time feedback in rollouts. Works with any optimizer. | `DoPr`, `ActivationPreconditioner` | [DoPr](docs/dopr.md) |
| **Memory guard** | Bounds the oversized step Adam takes when a quiet coordinate's gradient returns, and the spectral-norm step of Muon-style optimizers. Works with `torch.optim` optimizers too. | `GuardedOptimizer`, `MemoryGuard`, `adam_update_overshoot` | [Memory guard](docs/memory-guard.md) |
| **Stability sensing** | Read-only, curvature-aware noise measures at a checkpoint, and a simulator of loss excursions from that checkpoint. No controller is shipped. | `StabilityProbe`, `QuadraticStabilitySimulator`, `GGNCurvature` | [Stability sensing](docs/stability-sensing.md) |
| **Diagnostics** | Per-step gate statistics, and read-only views of each parameter's moments and gate. | `track_stats=True`, `inspect(p)`, `gate_for(p)`, `moments(opt, p)` | [Optimizers](docs/optimizers.md#inspecting-the-gate) |

## How the pieces fit together

- The five optimizer classes share one step and one set of options. Every option after
  `lr` is keyword-only.
- The training options (freezing, adaptive thresholds, Grokfast, MARS, ScheduleFree) are
  config objects that every class accepts, also per parameter group.
- `DoPr` and `GuardedOptimizer` are wrappers. They nest around each other and around any
  optimizer. Attach learning-rate schedulers to the innermost (base) optimizer.
- The stability tools only read: they never step an optimizer or change parameters,
  gradients or the training RNG.

```python
import torch
from snr_grad import (AdaptiveThresholdConfig, DoPr, FreezeConfig, GuardedOptimizer,
                      MARSConfig, SNRAdamW)

base = SNRAdamW(
    model.parameters(), lr=3e-4,
    mars=MARSConfig(),                      # variance-reduced gradient
    freeze=FreezeConfig(),                  # stop backward through long-gated parameters
    adaptive_threshold=AdaptiveThresholdConfig(mode="target_mean_gate"),
)
opt = GuardedOptimizer(DoPr(base, model))   # activation preconditioning, then the memory guard
sched = torch.optim.lr_scheduler.CosineAnnealingLR(base, T_max=1000)   # attach to the base

loss.backward(); opt.step(); opt.zero_grad(); sched.step()
```

A variance estimate reaches the gate through the optimizer's own `step` (the wrappers'
`step` takes only a closure):

```python
from snr_grad import backward_with_microbatch_variance

optimizer.zero_grad(set_to_none=True)
loss, grad_variances = backward_with_microbatch_variance(model, loss_fn, (x, y), num_splits=4)
optimizer.step(grad_variances=grad_variances)   # replaces the internal estimate for this step
```

## Choosing an optimizer

Benchmarks on synthetic low-rank matrix recovery with anisotropic inputs show where each
class does best:

| Regime | Best class |
|---|---|
| Dense signal (randomly rotated) | `SNRAdamW` |
| High noise, sparse or stochastic optimization | `MARSSNRAdamW` |
| Axis-aligned sparsity with anisotropic inputs | `RotatedSNRAdamW` |
| General 2-D weights, mild overparameterization | `SpectralSNRMuon(coefficients="full")` |
| Mixed tasks with weight matrices (best overall score in the newest benchmark) | `SNRMuon(noise_scale="column", betas=(0.95, 0.99))` |

The matrix-basis classes (`RotatedSNRAdamW`, `SpectralSNRMuon`) are preconditioners for
structured problems, not universal improvements. Every matrix class uses the `SNRAdamW`
update for parameters that are not 2-D. See
[When to use which optimizer](docs/optimizers.md#when-to-use-which-optimizer) for the reasons.

## Starting settings

| Setting | Conservative default | Notes |
|---------|---------------------|-------|
| `gate` | `"snr"` | More robust; switch to `"soft"` for peak performance with tuning |
| `lambda_pop` | 1.0 | Increase for noisier problems, decrease for cleaner signal |
| `alpha` | `"online"` | Use `"finite"` for large finite datasets with high reuse |
| `rho` | 0.99 | Increase to 0.995 for stationary problems; decrease to 0.95 for non-stationary |

SNR gating benefits grow with the learning rate, so you can push `lr` slightly higher than
with plain AdamW. The sweeps behind these settings are in [Tuning](docs/tuning.md).

## Key results

These come from the repository's own benchmarks and studies, which mostly use small
synthetic tasks and small models.

- **Sparse regression**
  ([`benchmark_mars_snr.py`](docs/benchmarks.md#benchmark_mars_snrpy----mars--cautious-snr-evaluation)):
  mean final test MSE, against an irreducible 9, is 45.5 for AdamW, 32.3 for `SNRAdamW`,
  30.8 for `MARSSNRAdamW` and 28.5 for `MARSSNRAdamW` with Caution (one shared learning
  rate, five seeds).
- **Low-rank matrix recovery**
  ([`benchmark_hard.py`](docs/benchmarks.md#benchmark_hardpy----low-rank-matrix-recovery-stress-test)):
  `RotatedSNRAdamW` reduces Frobenius error by about 34% against AdamW when the signal is
  axis-aligned and the inputs are anisotropic. Per-coordinate methods are about 2x better
  when the signal is dense.
- **Variance estimation**
  ([`benchmark_variance_estimators.py`](docs/benchmarks.md#benchmark_variance_estimatorspy----variance-backend-comparison)):
  on drifting or switching targets, exact or microbatch variance cuts tracking error by
  about 14-24% against the internal EMA. On a stationary target the EMA is already well
  calibrated.
- **Accumulation variance**
  ([`benchmark_accumulation_variance.py`](docs/benchmarks.md#benchmark_accumulation_variancepy----gate-variance-from-gradient-accumulation)):
  the variance across 8 accumulated microbatches, smoothed with `grad_variance_smoothing=0.9`,
  ties the internal EMA on five stationary tasks and halves `SNRAdamW`'s error on drifting
  and switching targets (0.76x for `SNRMuon`), at no extra backward compute.
- **Adaptive thresholds**
  ([`benchmark_adaptive_threshold.py`](docs/benchmarks.md#benchmark_adaptive_thresholdpy----adaptive-vs-static-gate-under-regime-shifts)):
  a cap on the active fraction with an absolute SNR floor is the first adaptive
  configuration to beat the static gate. A fixed quota at best matches it.
- **NAMO-D noise scale**
  ([`benchmark_recent_papers.py`](docs/benchmarks.md#benchmark_recent_paperspy----three-2026-optimizer-papers)):
  `SNRMuon(noise_scale="column", betas=(0.95, 0.99))` has a 15% lower error than the
  default `SNRMuon` (geometric mean over five tasks) and beats `SNRAdamW` on four of them.
  Of the three 2026 methods tested, MoLS made things worse and Magma was mixed.
- **Memory guard** ([study E10](studies/stability_study/README.md), small language models,
  6 seeds): AdamW spiked in 6 of 6 runs (severity up to 24.5). With the guard, 1 run had an
  event (severity 0.43), and the loss was unchanged.
- **DoPr**
  ([`benchmark_dopr_existing.py`](docs/benchmarks.md#benchmark_doprpy-and-benchmark_dopr_existingpy----double-preconditioning)):
  on sparse regression, a task it was not designed for, activation preconditioning slightly
  worsens both base optimizers. It targets test-time feedback, which `benchmark_dopr.py`
  reproduces.
- **Stability sensing**
  ([first-round benchmarks](docs/benchmarks.md#benchmark_stability_plrfpy-and-benchmark_stability_layerspy----curvature-aware-stability-sensing)):
  the multi-step simulator ranks excursion severity best (Spearman 0.975 pooled, with exact
  noise). The one-step curvature-weighted sensors do not beat a sharpness baseline, and the
  plain gradient noise scale is negatively correlated with severity.

## Documentation

| Page | Contents |
|---|---|
| [Optimizers and the SNR gate](docs/optimizers.md) | The five classes, gate types, finite-dataset correction, centered denominator, matrix-aware classes, choosing a class, inspecting the gate |
| [Training options](docs/training-options.md) | Freezing, adaptive thresholds, Grokfast, MARS, ScheduleFree |
| [Variance estimation](docs/variance-estimation.md) | The `grad_variances` hook, exact and split-batch estimators, when a better estimate pays off, limitations |
| [Double preconditioning (DoPr)](docs/dopr.md) | Activation preconditioning, the shared wrapper interface, supported layers, distributed training, limitations |
| [Adam memory guard](docs/memory-guard.md) | Per-coordinate and spectral-norm step bounds, Muon-style optimizers, evidence, cost, scope |
| [Stability sensing](docs/stability-sensing.md) | Probe, curvature proxies, simulator, closed-form stability indices |
| [Tuning](docs/tuning.md) | Hyperparameter sweep findings, starting settings, an experimental design playbook |
| [Benchmarks](docs/benchmarks.md) | Every benchmark script, how to run it, and what it found |
| [API reference](docs/api.md) | Constructor options and defaults, config fields, helper functions |

Background and research material:

- [`docs/stability-theory.md`](docs/stability-theory.md): derivations of the closed-form
  stability indices in `snr_grad.stability_theory`.
- [`docs/adam-spikes-literature.md`](docs/adam-spikes-literature.md) and
  [`docs/muon-spikes-literature.md`](docs/muon-spikes-literature.md): literature notes on
  Adam and Muon loss spikes.
- [`docs/proposals/`](docs/proposals/): design proposals for curvature-aware stability
  control, optimizer-aware batch control and the interface refactor.
- [`studies/stability_study`](studies/stability_study/README.md): experiments E0 to E11 on
  stability sensing and the memory guard.
- [`studies/hyperparameter_study`](studies/hyperparameter_study/): the sweep code and data
  behind the tuning notes.
- [`benchmarks/whitening`](benchmarks/whitening/README.md): ablations of the centered
  denominator.

## Scope

This package implements the **diagonal SNR / population-risk gated AdamW update** (Algorithm 1 from the paper) along with experimental extensions to matrix-aware gating strategies (rotated eigenbasis, SVD-basis, and Muon-style orthogonalization). It does not implement:

- Distributed aggregation of the internal statistics across ranks (`DataParallelVariance` measures the variance across data-parallel ranks; other estimators are process-local)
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
