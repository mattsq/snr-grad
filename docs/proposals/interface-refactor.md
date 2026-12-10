# Proposal: simpler, consistent interfaces for `snr_grad`

**Status:** Implemented on branch `claude/friendly-clarke-4tysmm`. Sections 1 to 7 are the proposal as written. Section 8 records the decisions taken and where the result differs from the proposal.
**Scope:** `src/snr_grad/` (about 9,500 lines). Tests, benchmarks and studies are call sites to migrate, not targets of the redesign.

## 1. Summary

The library has grown one technique at a time, and each technique arrived with its own conventions. The result is a set of interfaces that overlap without lining up. This proposal makes five changes:

1. **One optimizer pipeline instead of nine copies.** The nine optimizer classes in `_core.py` re-implement the same step (gradient filters, moments, gate, direction, parameter update). A shared base class runs that pipeline once. Each public class only supplies its *geometry* (diagonal, Newton-Schulz, SOAP rotation, SVD spectrum). Schedule-free iteration and the MARS correction become options instead of separate classes, which removes four classes outright.
2. **One convention for optional features.** Core hyperparameters stay flat keyword arguments, as in `torch.optim`. Each optional subsystem (freezing, Grokfast, schedule-free, MARS, adaptive thresholds) becomes a single keyword argument that takes a config dataclass, a dict, or `None`. Today three subsystems use config objects and three use families of prefixed keywords.
3. **An explicit read-only view of optimizer state.** Four modules (`stability`, `guard`, `variance`, `stability_sim`) read optimizer internals through state-dict key names and a private helper. One adapter module and a public `optimizer.inspect(p)` method replace that.
4. **One wrapper base class.** `DoPr` and `GuardedOptimizer` both re-implement the same delegation; a shared `OptimizerWrapper` keeps them consistent.
5. **One loss-function signature and one microbatch primitive.** The variance estimators share a protocol but not a callable signature, and the stability module re-implements microbatch splitting.

The refactor is planned so that phases 1 to 5 change no numerical result and no checkpoint format (section 6). Changes in behaviour, such as filling feature gaps or unifying defaults, are listed separately as decisions (section 7).

## 2. Findings

### 2.1 Nine optimizer classes, two copies of every geometry

`_core.py` holds nine `torch.optim.Optimizer` subclasses. The four schedule-free classes (`_core.py:1368-2106`, about 740 lines) are copies of the four non-schedule-free classes with a different parameter update. Within each class, the "fallback for parameters that are not matrices" branch is another copy of the diagonal `SNRAdamW` update. The moment updates are written out by hand in every branch; the gate-variance update `s.mul_(rho).addcmul_(...)` alone appears 15 times.

Because each class was written separately, the options they support differ in ways that follow from history, not from the mathematics:

| | SNRAdamW | MARS | SNRMuon | Rotated | Spectral | SF AdamW | SF Muon | SF Rotated | SF Spectral |
|---|---|---|---|---|---|---|---|---|---|
| Default `gate` | snr | snr | snr | **soft** | **soft** | snr | snr | **soft** | **soft** |
| Default `betas` | (.9,.999) | (.9,.999) | (.9,.999) | **(.9,.95)** | **(.9,.95)** | (.9,.999) | (.9,.999) | **(.9,.95)** | **(.9,.95)** |
| `gate="none"` | yes | rejected | unchecked | unchecked | unchecked | rejected | unchecked | unchecked | unchecked |
| Validates `lr`, `eps`, `betas`, `rho` | yes | yes | no | no | no | yes | no | no | no |
| `alpha="finite"` | init + step | init + step | init only | raises at first step | raises at first step | init + step | init only | raises at first step | raises at first step |
| `step(grad_variances=)` | yes | yes | no | no | no | yes | no | no | no |
| `step(denominator_variances=)` | yes | no | no | no | no | no | no | no | no |
| `denominator="centered"` | yes | yes | no | yes | no | no | no | no | no |
| `maximize` | yes | yes | yes | yes | **no** | yes | yes | yes | **no** |
| Grokfast | yes | **no** | yes | yes | yes | yes | yes | yes | yes |
| Freeze low-SNR | yes | yes | yes | yes | yes | no | no | no | no |
| Adaptive threshold | yes | yes | no | no | no | no | no | no | no |
| `track_stats` / `last_stats` | yes | yes | no | no | no | no | no | no | no |
| Sparse-gradient error | yes | yes | **no** | yes | yes | yes | yes | yes | yes |

"Unchecked" means the constructor does not validate the value; `compute_gate` then accepts it. The four "SF" columns are `SNRScheduleFreeAdamW`, `SNRScheduleFreeMuon`, `RotatedSNRScheduleFreeAdamW` and `SpectralSNRScheduleFreeMuon`.

Some of these gaps are real design limits (an external per-coordinate variance does not apply to a rotated basis). Most are not. A user cannot tell which is which from the signatures.

Smaller inconsistencies in the same family:

- `SNRAdamW.step` validates `grad_variances` before touching any parameter (`_core.py:521-534`). `SNRScheduleFreeAdamW` and `MARSSNRAdamW` validate the shape inside the loop (`_core.py:1553-1559`, `_core.py:2378-2384`), after earlier parameters, and this parameter's moments, have already been updated. A bad entry therefore leaves a half-applied step.
- `MARSSNRAdamW.last_stats` has type `SNRAdamWStats` (`_core.py:2210`).
- Option names do not say what they do: `SNRMuon(muon_mode="post" | "pre")` (whether the gate is applied after or before orthogonalization), `SpectralSNRMuon(variant="muon_spectral_gate" | "adam_spectral_gate", mode="diag" | "full")`. `SpectralSNRMuon` declares its whole signature on one 637-character line (`_core.py:1111`).
- `alpha` accepts five strings for two meanings (`"online"`, `"fresh"`, `"fresh_batch"`; `"finite"`, `"finite_dataset"`; `_core.py:49`).
- `AdaptiveThresholdConfig` has a mode alias (`"quantile_threshold"` is `"target_active_fraction"`, `adaptive.py:505`) and a `granularity` field whose other values are not implemented or validated (`adaptive.py:77`).

### 2.2 Two conventions for optional features

`AdaptiveThresholdConfig`, `ActivationPrecondConfig` and `MemoryGuardConfig` are dataclasses. Freezing (`freeze_low_snr`, `freeze_threshold`, `freeze_patience`, `freeze_recheck_interval`, `freeze_beta`), Grokfast (`grokfast_alpha`, `grokfast_lamb`) and schedule-free (`sf_beta`, `sf_warmup_steps`, `sf_lr_power`, `sf_r`) are prefixed flat keywords. `SNRAdamW` therefore takes 23 keyword hyperparameters, seven of which belong to the freezing and Grokfast families.

### 2.3 Optimizer state is an undeclared cross-module interface

Several modules need to know what an optimizer holds, and each reads the state dict by key name:

- `stability.frozen_update_map` reads `exp_avg`, `exp_avg_sq`, `exp_grad_var` and `frozen`, imports the private `_temporal_denominator_sq` (`stability.py:64`), and decides which optimizers are supported with two hard-coded `isinstance` tuples (`stability.py:508-513`).
- `guard._adam_moments` and `guard._refill` read `exp_avg`, `exp_avg_sq`, `max_exp_avg_sq`, `centered_var`, `centered_mean` and the group key `centered_warmup`, and also import `_temporal_denominator_sq` (`guard.py:99`, `guard.py:178`, `guard.py:407`).
- `variance.compare_gate_with_external_variance` recomputes the gate from `exp_avg` and `exp_grad_var` (`variance.py:519`). For a 2-D parameter of `RotatedSNRAdamW`, whose state holds `M_c` and `S_c`, this raises `KeyError`.
- Tests, benchmarks and studies read the same keys in at least 23 places.

When a new state layout was added (centered denominators), every one of these readers had to be updated by hand. The key names are also the checkpoint format, so they cannot simply be renamed.

### 2.4 Two wrappers with the same delegation code

`DoPr` (`activation.py:866`) and `GuardedOptimizer` (`guard.py:427`) each re-implement `param_groups`, `state`, `zero_grad`, `state_dict`, `load_state_dict`, closure handling and `__getattr__` forwarding. They already differ: `DoPr.state_dict()` returns `{"base": ..., "ap": ...}`, while `GuardedOptimizer.state_dict()` returns the base optimizer's dict unchanged. The guard finds the innermost optimizer with `_unwrap`, which walks `__dict__["base"]` (`guard.py:169`), a convention that nothing declares.

### 2.5 Variance estimators share a protocol but not a signature

`VarianceEstimator.estimate(model, loss_fn, batch, *, params)` (`variance.py:70`) suggests the two backends are interchangeable. They are not:

- `ExactVarianceEstimator` expects `loss_fn(params, buffers, sample)` (functional, one example).
- `MicrobatchVarianceEstimator` expects `loss_fn(model, sub_batch)` (module, a chunk), runs `backward()` itself, overwrites `.grad`, and ignores `params`.

Separately, `stability.collect_microbatch_gradients` (`stability.py:108`) re-implements splitting a batch into microbatches and taking one backward per chunk, this time preserving `.grad` and the RNG state. The two microbatch implementations have different options (`group_ids` and `preserve_rng` exist only in the stability version).

### 2.6 Curvature proxies duplicate their cost accounting

`CurvatureProxy.matvec` is abstract, so six subclasses each write the same three-line `matvec` that times and counts the call (`curvature.py:319, 466, 603, 659, 795, 828`). Two classes have a `matvec_flat` that is not part of the interface, and the simulator detects a low-rank proxy with `getattr(curvature, "eigenvectors", None)` (`stability_sim.py:465`).

### 2.7 Module layout

`_core.py` is private by name but defines every public optimizer, and other modules import private helpers from it. The package docstring and `pyproject.toml` describe the project as "SNR / population-risk preconditioner for AdamW", while the top-level namespace exports 70 names that mix training-path code (optimizers, configs) with research diagnostics (stability probes, simulators, theory functions).

### 2.8 Probable bugs found while reading

These were found by reading the code and have **not** been confirmed by running it. Phase 0 (section 6) adds tests that would confirm or rule them out.

1. **bfloat16/float16 checkpoints of some optimizers lose their fp32 state.** `torch.optim.Optimizer.load_state_dict` casts floating state to the parameter's dtype. `_freeze_load_state_dict` restores the fp32 copies only when the state has `centered_var` or `QL` (`_core.py:299-300`). `SpectralSNRMuon` keeps fp32 `M`, `a`, `s`, `v` and is not covered. The schedule-free classes do not override `load_state_dict` at all, so `RotatedSNRScheduleFreeAdamW` (fp32 `QL`, `L_cov`, ...) and `SpectralSNRScheduleFreeMuon` are not covered either. After a resume, the SVD or eigendecomposition would run on half-precision tensors, which on CPU is likely to raise.
2. **Half-applied steps on a bad `grad_variances` entry** in `SNRScheduleFreeAdamW` and `MARSSNRAdamW` (section 2.1).
3. **Checkpoints that hold an `AdaptiveThresholdConfig` object** in `param_groups` are expected to fail under `torch.load(..., weights_only=True)`, which is the default since PyTorch 2.6, because the restricted unpickler rejects unknown classes. This matters for the design: configs stored in param groups should be stored as plain dicts.

## 3. Design principles

1. Optimizers remain `torch.optim.Optimizer` subclasses, so learning-rate schedulers, `isinstance` checks and per-group overrides keep working.
2. Core hyperparameters (`lr`, `betas`, `eps`, `weight_decay`, `maximize`, `gate`, `lambda_pop`, `alpha`, `rho`, `gate_eps`, `batch_size`, `dataset_size`, `denominator`, `centered_warmup`) stay flat per-group keys. The adaptive controller and schedulers mutate these keys, so nesting them would make those mutations harder.
3. Each optional subsystem is **one** keyword argument that accepts a frozen dataclass, a plain dict, or `None` (off). Param groups store it as a plain dict, so checkpoints load with `weights_only=True`.
4. A feature either works on an optimizer or is rejected **at construction** with a message that names the option and the optimizer. Nothing is silently ignored, and nothing fails only at the first `step()`.
5. Only one module knows the state layouts. Everything else uses an explicit, read-only inspection API.
6. State-dict keys and checkpoint layout do not change. Old checkpoints load into the new classes.

## 4. Proposed design

### 4.1 One step pipeline, pluggable geometry

A new internal base class, `GatedOptimizer(torch.optim.Optimizer)`, owns everything the nine classes now duplicate: argument validation (in `add_param_group`, so per-group overrides are validated too), closure handling, `alpha` resolution, state initialization, the `grad_variances` / `denominator_variances` overrides (validated before any update), freeze tracking, adaptive thresholds, statistics, `state_dict` / `load_state_dict` (including the fp32 restore for every fp32 state tensor, not a fixed list), and `train()` / `eval()`.

The per-parameter step becomes a fixed sequence of stages:

```text
g = gradient_filters(g)        # maximize, dtype promotion, Grokfast, MARS correction
basis = geometry.observe(g)    # identity, SOAP rotation or SVD basis; may rotate stored moments
m_hat, s_hat, denom_sq = moments.update(basis.coords(g))    # shared; Adam or centered denominator
q = gate(m_hat, s_for_gate)    # shared: compute_gate plus the observers below
numerator = g_coords if schedule_free else m_hat
direction = geometry.direction(q, numerator, denom_sq)       # Adam ratio, Newton-Schulz or spectral
iterate.apply(p, direction, lr, weight_decay)                # standard or schedule-free (z, y) update
```

Three kinds of per-step bookkeeping that are now interleaved by hand in `SNRAdamW.step` and `MARSSNRAdamW.step` (freeze tracking, adaptive-threshold statistics, `last_stats`) become *observers* with one interface: `begin_group(group)`, `observe(p, state, q, m_hat, s_gate, s_internal)`, `end_group(group)`, `end_step()`. This replaces the ten-argument call to `finalize_adaptive_group` (`adaptive.py:509`) and the hand-rolled statistic lists.

The rule that the four schedule-free classes already follow, "in schedule-free mode the update uses the current gradient in place of the first moment, because the (y, z) interpolation supplies the momentum", is written once in `iterate` and `direction` instead of four times.

Public classes become thin. Each chooses a geometry for matrix parameters; every other parameter uses the diagonal geometry.

| Public class | Matrix parameters | Other parameters |
|---|---|---|
| `SNRAdamW` | diagonal | diagonal |
| `SNRMuon` | diagonal moments, then Newton-Schulz | diagonal |
| `RotatedSNRAdamW` | moments in a SOAP-style rotated basis | diagonal |
| `SpectralSNRMuon` | moments of the coefficients in the SVD basis of the momentum | diagonal |
| `MARSSNRAdamW` | preset: `SNRAdamW` with `mars=MARSConfig()` | |

The four schedule-free classes become an option on these four (section 4.2). Their names remain as deprecated factory functions for one release.

### 4.2 Options as single config arguments

```python
from snr_grad import SNRAdamW, FreezeConfig, GrokfastConfig, ScheduleFreeConfig

opt = SNRAdamW(
    model.parameters(), lr=3e-4, weight_decay=0.01,
    gate="snr", lambda_pop=1.0, alpha="online",        # core, flat, adaptable per group
    freeze=FreezeConfig(threshold=0.05, patience=200), # None (default) means off
    grokfast=GrokfastConfig(alpha=0.98, lamb=2.0),
    schedule_free=ScheduleFreeConfig(beta=0.9, warmup_steps=100),
    adaptive_threshold=None,
)
```

The same keywords exist on every public class:

| Keyword | Config | Replaces |
|---|---|---|
| `freeze=` | `FreezeConfig(threshold, patience, recheck_interval, beta)` | `freeze_low_snr`, `freeze_threshold`, `freeze_patience`, `freeze_recheck_interval`, `freeze_beta` |
| `grokfast=` | `GrokfastConfig(alpha, lamb)` | `grokfast_alpha`, `grokfast_lamb` |
| `schedule_free=` | `ScheduleFreeConfig(beta, warmup_steps, lr_power, r)` | the four `*ScheduleFree*` classes and `sf_*` |
| `mars=` | `MARSConfig(gamma, clip, apply_to_1d, caution)` | `MARSSNRAdamW`'s `gamma`, `mars_clip`, `optimize_1d`, `caution` |
| `adaptive_threshold=` | `AdaptiveThresholdConfig(...)` (unchanged) | unchanged, but stored as a dict |

For one release the old flat keywords and classes keep working: they are mapped to the configs and emit a `DeprecationWarning`. Old checkpoints whose param groups hold the flat keys are mapped on load.

Renames in the same pass, each with the old spelling accepted for one release:

| Now | Proposed |
|---|---|
| `SNRMuon(muon_mode="post" \| "pre")` | `gate_placement="after_ns" \| "before_ns"` |
| `SNRMuon(muon_ns_steps=)` | `ns_steps=` (the name `torch.optim.Muon` uses, which the guard already recognizes) |
| `SpectralSNRMuon(variant="muon_spectral_gate" \| "adam_spectral_gate")` | `singular_values="gate" \| "adam"` |
| `SpectralSNRMuon(mode="diag" \| "full")` | `coefficients="diagonal" \| "full"` |
| `alpha="fresh"`, `"fresh_batch"`, `"finite_dataset"` | `"online"`, `"finite"` only |
| `AdaptiveThresholdConfig(mode="quantile_threshold")`, `granularity=` | removed (alias; unimplemented field) |
| `SNRAdamWStats` | `GateStats` |

### 4.3 A read-only view of optimizer state

One private module, `snr_grad/_moments.py`, is the only code that knows state layouts: the SNR family (diagonal, centered, rotated, spectral) and `torch.optim.Adam` / `AdamW` (including AMSGrad). It offers:

```python
@dataclass(frozen=True)
class MomentView:
    step: int
    m_hat: Tensor          # bias-corrected first moment, in `basis`
    s_hat: Tensor          # internal gate variance (None for torch Adam)
    denom_sq: Tensor       # squared update denominator, without per-step overrides
    basis: Literal["coordinate", "rotated", "spectral"]
    frozen: bool

def read(optimizer, p) -> MomentView | None
def raise_denominator_(optimizer, p, floor: Tensor) -> int   # for the guard's refill
```

`GatedOptimizer.inspect(p)` and `GatedOptimizer.gate_for(p, s=None)` expose the read side publicly, so tests and studies stop reading state keys.

Consumers change as follows:

- `frozen_update_map` builds the diagonal map for any optimizer whose view has `basis="coordinate"`, instead of special-casing `SNRAdamW`. Which optimizers have a valid frozen-linear map becomes a class attribute (`linearization = "diagonal" | "nonlinear" | "none"`) instead of the two `isinstance` tuples in `stability.py`.
- `adam_update_overshoot` and `MemoryGuard` use `read` and `raise_denominator_`. The centered-warmup arithmetic in `_refill` moves next to the state it depends on.
- `compare_gate_with_external_variance` uses `gate_for`, and rejects parameters whose basis is not `"coordinate"` with a clear error instead of `KeyError`.
- `_temporal_denominator_sq` stops being imported across modules.

### 4.4 One wrapper base class

```python
class OptimizerWrapper:
    """Delegates to `base`; subclasses add work before and after the base step."""
    def __init__(self, base): ...
    def before_step(self) -> None: ...
    def after_step(self) -> None: ...
    def extra_state(self) -> dict: ...                  # saved under its own key
    def load_extra_state(self, state: dict) -> None: ...
    # provided once: step(closure), zero_grad, param_groups, state,
    # state_dict -> {"base": ..., "<name>": ...}, load_state_dict, __getattr__

def unwrap(optimizer):  # public; replaces guard._unwrap
```

`DoPr` becomes `before_step = ap.precondition_` plus hook management. `GuardedOptimizer` becomes `before_step = guard.snapshot_`, `after_step = guard.guard_`. Both keep their current closure semantics (evaluate the closure once in the wrapper, then step the base without it), now in one place. `GuardedOptimizer.load_state_dict` still accepts the old flat format.

The external forms (`ActivationPreconditioner.precondition_()`, `MemoryGuard.snapshot_()` / `guard_()`) stay as they are; they are already clear.

### 4.5 Variance estimation and microbatch gradients

- **One loss signature everywhere:** `loss_fn(model, batch) -> scalar mean loss`. `ExactVarianceEstimator` derives the per-example function itself: it wraps `model` and `loss_fn` in a small `nn.Module`, calls it through `torch.func.functional_call`, and maps it over examples with `vmap`, giving each call a batch of one. `per_sample_grad_variances(params, buffers, sample)` remains as the low-level functional for users who need it. This needs a short prototype to confirm that `vmap` handles the wrapper for the models in the test suite.
- **One microbatch primitive:** move `collect_microbatch_gradients` from `stability` to `variance` as `microbatch_gradients(model, loss_fn, batch, num_splits, *, params=None, group_ids=None, preserve_rng=True) -> list[ParamDict]`. It never writes `.grad`.
- **Pure reducers:** `mean_gradient(grads)` and `variance_of_mean(grads)`.
- `backward_with_microbatch_variance` becomes the composition of these three plus writing the mean into `.grad`. Its signature and results do not change.
- Both estimators honour `params`. Neither writes `.grad` unless asked (`MicrobatchVarianceEstimator(write_mean_grad=True)`, the current behaviour, stays the default for that class and is documented as such).
- `per_example_variance_from_batch_mean` moves next to the estimators, so both variance scales are defined in one module.

### 4.6 Curvature proxies

- `CurvatureProxy.matvec` and `quad` become concrete and do the timing and counting; subclasses implement `_matvec` (and optionally `_quad`). The six duplicated `matvec` methods disappear.
- `params`, `matvec_flat(vec)` (default: unflatten, `matvec`, flatten) and `subspace() -> Tensor | None` (default `None`; `LowRankCurvature` returns its eigenvectors) join the interface. The simulator calls `curvature.subspace()` instead of `getattr`.

### 4.7 Module layout

```text
snr_grad/
  __init__.py          # optimizers, configs, wrappers, variance estimators
  gate.py              # compute_gate, resolve_alpha, per_sample_variance_term, GateType, AlphaSpec
  optim/
    base.py            # GatedOptimizer: pipeline, validation, state_dict, inspect
    geometry.py        # diagonal, Newton-Schulz, rotated (SOAP), spectral (SVD)
    iterate.py         # standard and schedule-free parameter updates
    features.py        # FreezeConfig, GrokfastConfig, MARSConfig, ScheduleFreeConfig, observers
    adaptive.py        # adaptive threshold controller (moved, unchanged)
    optimizers.py      # the five public classes and deprecated factories
  _moments.py          # the only reader of optimizer state layouts
  wrappers.py          # OptimizerWrapper, unwrap
  activation.py        # ActivationPreconditioner, DoPr
  guard.py             # MemoryGuard, GuardedOptimizer, adam_update_overshoot
  variance.py          # estimators, microbatch primitives, scale conversion
  stability/           # research diagnostics
    curvature.py  probe.py  update_map.py  excursions.py  simulator.py  theory.py
```

The diagnostics names stay importable from the top level for one release through a module-level `__getattr__` that emits a `DeprecationWarning`. Nothing outside `src/` imports `snr_grad._core`, so moving it needs no shim.

## 5. Compatibility

- **Checkpoints:** state keys are unchanged. Param groups saved with old flat keys or a pickled `AdaptiveThresholdConfig` are converted on load. A test loads checkpoints written by the current `main`.
- **Numerics:** phases 1 to 5 must not change any result. Golden-trajectory tests (phase 0) compare parameters after a fixed number of steps for every class and main option, with exact equality on CPU where the operation order is preserved and a tight tolerance where it cannot be.
- **Defaults:** unchanged in phases 1 to 5, including the `"soft"` gate and `(0.9, 0.95)` betas of the rotated and spectral classes.
- **Call sites:** the counts below are occurrences of each call in the repository's Python files, nearly all in tests, benchmarks and studies (for example 148 of the 157 `SNRAdamW(` calls). All keep working during the deprecation release, so they can be migrated gradually.

| Name | Calls | Change for callers |
|---|---|---|
| `SNRAdamW` | 157 | only if they use freeze or Grokfast keywords |
| `ActivationPreconditioner` | 51 | none |
| `DoPr` | 33 | none |
| `GuardedOptimizer` | 23 | none |
| `MARSSNRAdamW` | 21 | none (preset kept) |
| `StabilityProbe` | 20 | import path |
| `frozen_update_map` | 17 | import path |
| `collect_microbatch_gradients` | 16 | renamed `microbatch_gradients` |
| `QuadraticStabilitySimulator` | 16 | import path |
| `ExactVarianceEstimator` | 15 | loss-function signature |
| `SNRScheduleFreeAdamW` and the other three schedule-free classes | 16 | `schedule_free=` option |

## 6. Plan

Each phase is one pull request with the full test suite passing.

0. **Safety net.** Golden-trajectory tests for all nine classes and their main options; checkpoint round-trip tests in float32 and bfloat16; a `weights_only=True` load test. These confirm or rule out the probable bugs in section 2.8, which are then fixed as their own commits.
1. **Extract the pipeline.** Add `GatedOptimizer`, the geometries and the observers; re-implement the nine classes on top with their current signatures. No public change.
2. **Options.** Add the config dataclasses and the `schedule_free=` and `mars=` options; turn the four schedule-free classes into deprecated factories; map the old flat keywords.
3. **State view.** Add `_moments.py`, `inspect()` and `gate_for()`; port `stability`, `guard`, `variance` and the tests to them; replace the `isinstance` tuples.
4. **Wrappers, variance, curvature.** `OptimizerWrapper`; the single loss signature and microbatch primitive; the curvature template methods.
5. **Layout and names.** Move modules, curate `__init__`, apply the renames with deprecation warnings, update the README.
6. **Behaviour changes, only as decided** (section 7).

## 7. Decisions needed

1. **Deprecation policy.** Is one release with warnings, then removal, acceptable? The package is at version 0.1.0, so removal is possible, but studies in this repository would need to be updated or pinned.
2. **Unify defaults.** Should `RotatedSNRAdamW` and `SpectralSNRMuon` default to `gate="snr"` and `betas=(0.9, 0.999)` like the others? This changes their results and every benchmark that relies on the defaults.
3. **Fill feature gaps.** After phase 1, the following become cheap because they live in the shared pipeline: freezing, adaptive thresholds and `track_stats` for the schedule-free and Muon-family optimizers; `maximize` for the spectral optimizers; `alpha="finite"` everywhere; Grokfast with MARS; `denominator="centered"` for `SNRMuon` and `SpectralSNRMuon`. Each is new behaviour without benchmark results in this repository. Which of them are wanted?
4. **External variances in a rotated or spectral basis.** A per-coordinate variance from `grad_variances` does not describe the rotated coordinates. The proposal rejects such entries with an error. The alternative is to apply them only to the parameters that use the diagonal geometry and report how many entries were skipped.
5. **Diagnostics namespace.** Should the stability tools leave the top-level namespace (`snr_grad.stability.StabilityProbe`), or stay exported there permanently?

## 8. Decisions and the result

### 8.1 Answers to section 7

1. **Deprecation policy:** none. The package has a single user, so old names, keywords and classes were removed outright, with no warnings, factories or shims. Every call site in the repository (tests, benchmarks, studies, README) was migrated instead. Section 5's compatibility plan for old keywords therefore does not apply.
2. **Unify defaults:** only if a benchmark shows that `gate="snr"` and `betas=(0.9, 0.999)` are better for `RotatedSNRAdamW` and `SpectralSNRMuon`. `benchmark_matrix_defaults.py` compared the four combinations of gate and beta2, each at its best learning rate, on five tasks with five seeds. The `"snr"` gate is much better for `RotatedSNRAdamW` and ties with `"soft"` for `SpectralSNRMuon`; beta2 = 0.999 is no better for the first and worse for the second. So the gate was unified (both classes now default to `"snr"`, like the other three) and the betas were not (both keep `(0.9, 0.95)`). The golden-trajectory cases of these classes pin `gate="soft"`, so their recordings stay valid.
3. **Feature gaps:** filled as widely as is reasonable. Every class accepts every option (`freeze`, `grokfast`, `schedule_free`, `mars`, `adaptive_threshold`, `track_stats`, `maximize`, `alpha="finite"`, `denominator="centered"`). The one exception is `MARSConfig(caution=True)`, which the matrix classes (`SNRMuon`, `RotatedSNRAdamW`, `SpectralSNRMuon`) reject, because the cautious mask needs an update that is computed per coordinate.
4. **External variances in a rotated or spectral basis:** rejected with a `ValueError`, as proposed. `SNRMuon` accepts them, because its moments and gate stay per coordinate.
5. **Diagnostics namespace:** the stability tools stay exported from the top level, and the modules stay flat (`stability.py`, `stability_sim.py`, `stability_theory.py`, `curvature.py`). No `stability/` subpackage.

### 8.2 Layout as built

```text
snr_grad/
  __init__.py          # everything public, including the stability tools
  gate.py              # compute_gate, resolve_alpha, GateType, AlphaSpec
  optim/
    base.py            # GatedOptimizer: the shared step, validation, state_dict, inspect, gate_for
    geometry.py        # Coordinate, Orthogonalized (Newton-Schulz), Rotated (SOAP), Spectral (SVD)
    features.py        # the option configs, their per-step helpers, GateStats
    moments.py         # Moments, moments(): the only reader of state layouts
    optimizers.py      # SNRAdamW, MARSSNRAdamW, SNRMuon, RotatedSNRAdamW, SpectralSNRMuon
    wrapper.py         # OptimizerWrapper, unwrap
  adaptive.py          # adaptive threshold controller (not moved)
  activation.py        # ActivationPreconditioner, DoPr
  guard.py             # MemoryGuard, GuardedOptimizer, adam_update_overshoot
  variance.py          # estimators, microbatch primitives, scale conversion
  curvature.py  stability.py  stability_sim.py  stability_theory.py
```

Differences from section 4.7: the schedule-free update lives in `features.py` instead of a separate `iterate.py`; the state view is the public `optim/moments.py` (`Moments`, `moments()`) instead of a private `_moments.py`; `adaptive.py` stays at the top level.

### 8.3 Interface changes beyond section 4

- **State view.** `Moments.raise_denominator_(floor)` is a method of the view, not a free function. `GatedOptimizer.linearization` is a property: it reports `"none"` when a group uses MARS or schedule-free iteration, because those updates have no frozen linear map, and otherwise the class attribute `update_linearization`.
- **Microbatch variance.** `backward_with_microbatch_variance` lost `loss_reduction` (the shared `loss_fn` always returns a mean) and renamed `accumulate_full_grad` to `write_mean_grad`. With `write_mean_grad=False` the call is a read-only probe. `microbatch_gradients` takes `equal_splits=True`, which rejects batches that do not divide evenly; with `equal_splits=False` the chunks follow `torch.tensor_split`. It restores `.grad` and the random-number state, and does not trigger `DoPr`'s activation capture.
- **Curvature proxies.** Subclasses implement `_matvec`, and optionally `_quad` and `_matvec_flat`; the public `matvec`, `quad`, `bilinear` and `matvec_flat(vec, params=None)` count and time the calls. Every proxy has `params`, which replaces `ActivationCurvature.covered_params()`. `QuadraticStabilitySimulator(subspace="auto")` uses `curvature.subspace()` and raises a `ValueError` if the proxy covers different parameters from the simulator.
- **`HessianCurvature`** computes Hessian-vector products by double backward instead of forward-over-reverse. The old form failed for losses such as `F.mse_loss`, whose backward builds tensors that `jvp` cannot handle.
- **Top-level exports** add `Moments`, `moments`, `OptimizerWrapper`, `unwrap`, `LossFn`, `microbatch_gradients`, `mean_gradient`, `variance_of_mean` and `per_example_variance_from_batch_mean`.

### 8.4 Numerics and checkpoints

The golden-trajectory tests written in phase 0 pass unchanged after every phase, so the refactor changed no result for the configurations they cover. The three probable bugs in section 2.8 are addressed by the shared step: `load_state_dict` restores every fp32 state tensor of a half-precision parameter, whatever the geometry; all overrides are validated before any parameter changes; and option configs are stored in param groups as plain dicts.
