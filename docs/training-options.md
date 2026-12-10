# Training options

Part of the [snr-grad documentation](../README.md#documentation).

Every optimizer class accepts five optional stages. Each is passed as a small config object,
a plain dict of the config's fields, or `None` (off, the default), and each works on every class and in
per-group settings. The one exception is `MARSConfig(caution=True)`, which needs a
per-coordinate update and is rejected by the three matrix classes.

| Option | Config | What it does |
|---|---|---|
| [`freeze=`](#freezing-low-snr-parameters-to-save-backward-compute) | `FreezeConfig` | Stops backward compute through parameters whose gate stays near zero |
| [`adaptive_threshold=`](#adaptive-thresholding-self-tuning-the-gate) | `AdaptiveThresholdConfig` | Moves `lambda_pop` or `alpha` during training to hold a target gate behaviour |
| [`grokfast=`](#grokfast----slow-gradient-pre-amplification) | `GrokfastConfig` | Amplifies slow gradient components before the moments and the gate |
| [`mars=`](#mars----variance-reduced-snr-gating) | `MARSConfig` | MARS variance reduction, clipping and optional Caution masking |
| [`schedule_free=`](#schedulefree----iterate-averaging-without-lr-schedules) | `ScheduleFreeConfig` | Iterate averaging instead of a learning-rate schedule |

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

Inspect or reset the live state with `optimizer.get_threshold_state()` and `optimizer.reset_threshold_state()`. The adaptive state is saved and restored through `state_dict()` / `load_state_dict()`. `benchmark_adaptive_threshold.py` runs a nonstationary sparse-regression schedule (noise jump, then a shift in the signal support) with signal/noise gate diagnostics and a sparsity sweep; see [its writeup](benchmarks.md#benchmark_adaptive_thresholdpy----adaptive-vs-static-gate-under-regime-shifts) for the finding that sparsity-matched targets matter more than the choice of controller.

## Grokfast -- slow-gradient pre-amplification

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

### Important Guidance: The Underdetermined vs. Overdetermined Trade-off

Based on rigorous regime sweeps on high-dimensional sparse regression ([`benchmark_grokfast.py` and `benchmark_regimes.py`](benchmarks.md#benchmark_grokfastpy-and-benchmark_regimespy----grokfast-and-the-data-regime)), Grokfast slow-gradient amplification exhibits a critical trade-off:

1. **Underdetermined Regime ($n < d$, e.g., small datasets, high noise):**
   - **Do not use standard Grokfast.** In underdetermined settings, spurious correlations create persistent, static noise-fitting gradients. Grokfast will track and *amplify* this persistent noise-fitting component, leading to severe overfitting.
   - If Grokfast is required, always pair it with the SNR gate (`GrokfastConfig(lamb > 0)` and `lambda_pop > 0.0`), which acts as an adaptive filter to block the noise-amplifying updates.
2. **Overdetermined Regime ($n > d$, e.g., large clean datasets):**
   - **Highly Recommended.** When training data is abundant, the true signals have consistent, slow-moving gradients while noise cancels out. Grokfast excels in this well-determined regime, dramatically accelerating signal learning and slashing test MSE.

Related work: Acharya and Dhakal, *Grokking as a Variance-Limited Phase Transition: Spectral Gating and the Epsilon-Stability Threshold* ([arXiv:2603.15492](https://arxiv.org/abs/2603.15492)), describe AdamW on modular arithmetic as a variance-gated system: in a middle regime of task size, generalization waits for a "spectral gate" to open. Isotropic noise injection did not induce grokking, which they attribute to the anisotropic noise of adaptive optimizers. That is a variance-based view of the same delay Grokfast shortens, and a reason to read the gate and Grokfast together.

## MARS -- variance-reduced SNR gating

Combines **ByteDance's MARS (Make Variance Reduction Shine, ICML 2025)** variance-reduction technique with SNR population-risk gating. It tracks historical gradient differences to construct a variance-reduced gradient direction, L2-clips it to prevent optimization spikes under heavy noise, and filters residual noise via the SNR gate. `MARSSNRAdamW` is `SNRAdamW` with `mars=MARSConfig()` as its default; the option works on every class.

`MARSConfig` fields:
1. **`gamma`** (0.025) and **`clip`** (1.0, or `None`): the STORM correction scale and the L2 clipping threshold for the corrected gradient. Shulgin et al., *Understanding MARS: When Scaling Momentum Correction Provably Helps* ([ICML 2026, PMLR 306](https://proceedings.mlr.press/v306/shulgin26b.html)), prove that a small, well-chosen `gamma` can lower complexity below unscaled MVR (`gamma = 1`), and in GPT-style pretraining with MARS-AdamW small `gamma` values beat `gamma = 1`. The default here is already small; it has not been re-tuned against the paper.
2. **`apply_to_1d`** (`False`): whether 1D parameters (biases, layer norm gains) also get the MARS correction or use the plain gradient.
3. **`caution`** (`False`): the "caution" mechanism (from Cautious Optimizers, arXiv:2411.16085). Update coordinates whose sign disagrees with the current raw gradient are zeroed, and the remaining coordinates are scaled by the inverse of the fraction kept. The mask applies to the update only; the stored momentum is unchanged. It applies to parameters that use the MARS correction, and only in the per-coordinate classes (`SNRAdamW`, `MARSSNRAdamW`); the matrix classes reject it.

`denominator="centered"` divides by the variance of `c_t` around its moving mean instead of its raw second moment. See [Centered Adam](optimizers.md#centered-adam-and-independent-variance-probes).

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

## ScheduleFree -- iterate averaging without LR schedules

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

Defaults follow the ScheduleFree paper: `beta=0.9`, `warmup_steps=0`, `lr_power=2.0`, `r=0.0`. Decoupled weight decay is evaluated at the base iterate `z` by default, as SF-NorMuon does (see below); `ScheduleFreeConfig(weight_decay_at="y")` evaluates it at `y` instead, which is Defazio's choice and was this library's behaviour before December 2026. Either way the decay term joins `z`'s step. An optimizer state saved before the option existed keeps decaying at `y` when loaded, so resumed runs are unchanged. Grokfast and MARS compose with it.

Related work from 2026:

- **ScheduleFree+** (Defazio, [arXiv:2605.19095](https://arxiv.org/abs/2605.19095)) lists the changes needed to scale schedule-free training to larger batches and models, and reports beating warmup-stable-decay schedules in LLM training, most clearly in long runs (31% at 1000 tokens per parameter).
- **SF-NorMuon** (Apte et al., *Anytime Training with Schedule-Free Spectral Optimization*, [arXiv:2605.23061](https://arxiv.org/abs/2605.23061)) applies schedule-free averaging to a spectral optimizer and matches or beats tuned AdamW on 125M and 772M language models over 1-8x Chinchilla horizons. It applies weight decay to the fast iterate `z` rather than to `y`, and reports that decay at `y` eventually diverged for both SF-AdamW and SF-NorMuon in long runs while decay at `z` stayed stable. The default `weight_decay_at="z"` follows their choice. In [`benchmark_schedulefree_decay.py`](benchmarks.md#benchmark_schedulefree_decaypy----weight-decay-at-y-or-z) (10,000 steps, `weight_decay=0.1`), decay at `y` degraded partway through every run, while decay at `z` held up for the whole run in three of four settings and postponed the breakdown in the fourth.
- **Same Loss, Same Noise, Opposite Schedules** (Singh et al., [arXiv:2607.12360](https://arxiv.org/abs/2607.12360)) shows that whether a learning-rate cooldown helps depends on the noise structure and on whether the optimizer normalizes its update. With gradient-proportional noise, SGD needs no cooldown, but sign-based and normalized methods settle on a noise floor of order `lr^2` that a cooldown lowers. Adam-style and Muon-style updates are normalized, so on this account they are the case where a cooldown, or the averaging that replaces it here, matters.
