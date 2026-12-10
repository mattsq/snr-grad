# Adam memory guard -- preventing preconditioner-memory spikes

Part of the [snr-grad documentation](../README.md#documentation).

Adam steps each coordinate by `lr * m_hat / (sqrt(v_hat) + eps)`. When a coordinate's
gradient goes quiet, its second moment `v_hat` decays at rate `beta2`. When the gradient
returns, the step can reach `A(beta1, beta2) = max_k (1-beta1^k)/sqrt(1-beta2^k)` times
`lr`: 6.6 for `beta2 = 0.999`, against at most about 1 in steady training. In
[study E9](../studies/stability_study/README.md), such overshoots in a few converged
coordinates caused large, isolated loss spikes in small Transformer LMs trained on
confident targets. The [curvature sensors](stability-sensing.md) did not see them.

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
- Literature notes: [`adam-spikes-literature.md`](adam-spikes-literature.md).

Cost:
- One extra copy of the parameters, plus a few elementwise passes per step.
- On CPU, a full training step of a 110k- and a 1.6M-parameter Transformer took 28%
  and 12% longer. The share falls as forward and backward dominate.
- `track_stats=True` adds one device sync per step.

## Muon-style optimizers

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
  - The relaxed cubic schedule (`SNRMuon(ns_schedule="relaxed_cubic")`,
    arXiv:2606.00371) reaches 1.3, so raise `spectral_limit` to 1.3 or more with it if
    its steps should pass untouched.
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

Evidence ([study E11](../studies/stability_study/README.md); same setting as E10; Muon on
the hidden matrices, AdamW on the rest):
- Muon alone removed the large spikes: 1 of 6 runs with an event (severity 0.36),
  against 6 of 6 for AdamW (up to 13.0). The AdamW half still overshot to 3.4-5.3 lr.
- With both halves wrapped, 0 of 6 runs had an event, and the loss was unchanged.
- At Muon lr 0.3 the weight spectral norm reached about 550, and the loss degraded
  from 0.154 to 0.19-0.24 without isolated spikes. The guard made no difference, as
  expected. Weight decay 0.1 kept the norm at 25 but did not restore the loss.
- Literature notes: [`muon-spikes-literature.md`](muon-spikes-literature.md).

Scope: optimizers whose parameters hold the iterate.
- Per coordinate: `Adam`, `AdamW` (including `amsgrad`, `foreach` and `fused`),
  `SNRAdamW`, `MARSSNRAdamW`, and `DoPr` around one of these.
- In spectral norm: `torch.optim.Muon`, `MuonWithAuxAdam`-style optimizers, and the 2-D
  parameters of `SNRMuon`.
- Not meaningful with `schedule_free=` set, because the parameters then hold an
  interpolation.

Like [`DoPr`](dopr.md), `GuardedOptimizer` is not a `torch.optim.Optimizer` subclass, so attach
schedulers to the base. The wrapper calls a `closure` once itself, so LBFGS-style
optimizers are not supported.
