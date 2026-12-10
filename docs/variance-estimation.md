# Exact and cheap variance estimation

Part of the [snr-grad documentation](../README.md#documentation).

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

## Exact probe (per-example gradients)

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

## Cheap microbatch estimate (split-batch)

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
the `K` chunk gradients as a read-only probe (the input of the [stability sensor](stability-sensing.md)), and
`mean_gradient(grads)` and `variance_of_mean(grads)` reduce them.

## Would an estimate change the gate?

`compare_gate_with_external_variance(optimizer, grad_variances)` answers "would this
variance estimate actually change the gate?" without mutating optimizer state. It returns
the mean internal/external `s`, their ratio, the EMA-vs-external gate means, the fraction
of elements whose gate changes by more than 0.25, and the log-variance correlation.

## When is a better estimate than the EMA worth it?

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
[Benchmarks](benchmarks.md#benchmark_variance_estimatorspy----variance-backend-comparison) for the staleness detector, the three regimes, and an adaptive
`triggered` controller.

## Limitations

- Exact per-sample gradients require a deterministic model: control dropout / RNG, or the
  estimate includes model stochasticity.
- BatchNorm in train mode couples examples through batch statistics; its parameters are
  excluded from exact probes by default and a warning is emitted.
- Microbatch variance is biased if the chunks are not comparable (e.g. strong augmentation
  differences or stateful layers), and is high-variance at small `K`.
- Estimates are local to the current process; distributed aggregation is out of scope.
