# Curvature-aware stability sensing (diagnostics only)

Part of the [snr-grad documentation](../README.md#documentation).

`snr_grad.stability`, `snr_grad.curvature` and `snr_grad.stability_sim` implement the
diagnostics side of
[the curvature-aware stability proposal](proposals/curvature-aware-stability-control.md).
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

## Pieces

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

## Follow-up study and caveats

A follow-up study ([`studies/stability_study`](../studies/stability_study/README.md)) tests
these pieces in depth: decoupling noise from sharpness, estimator calibration,
simulator noise models, optimizer timescales, correlated data, and network scale.

Caveats: these are local surrogate quantities, not calibrated spike probabilities (so there
is no `spike_probability` field). Correlated tokens break the `Sigma / B` scaling, and the
activation proxy assumes identity output curvature. See [the first-round benchmarks](benchmarks.md#benchmark_stability_plrfpy-and-benchmark_stability_layerspy----curvature-aware-stability-sensing) for how well
each piece held up.

## Closed-form indices

`snr_grad.stability_theory` holds closed-form stability indices for stochastic training on
(locally) quadratic losses: the SGD stochastic edge (`sgd_stochastic_edge`), the Adam edge
(`adam_edge_threshold`, `adam_edge_ratio`) and `noise_fluctuation_index`, among others. It
also holds the step bounds that the [memory guard](memory-guard.md) uses
(`adam_reactivation_gain`, `muon_update_gain`). The derivations are in
[`stability-theory.md`](stability-theory.md).
