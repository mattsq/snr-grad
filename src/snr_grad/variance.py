"""
Variance-estimation backends for the SNR / population-risk gate.

The SNR gate compares the squared bias-corrected first moment ``m_hat**2`` to an
estimate of the variance of the *minibatch mean* gradient, ``s``. A gated optimizer
keeps a cheap streaming EMA of that quantity, and also accepts a per-step
replacement::

    optimizer.step(grad_variances={param: s_tensor})

This module produces such ``grad_variances`` dictionaries. Every estimator takes
the same loss function, ``loss_fn(model, batch) -> scalar``, which runs the forward
pass for a (sub-)batch and returns its loss *averaged over examples*:

* :class:`ExactVarianceEstimator` -- per-example gradients via ``torch.func``
  (``grad`` + ``vmap`` over batches of one example), giving the exact diagonal
  variance of the minibatch mean gradient.
* :class:`MicrobatchVarianceEstimator` /
  :func:`backward_with_microbatch_variance` -- a cheap split-batch estimator that
  uses ``K`` ordinary backward passes instead of per-example gradients.

The split-batch estimator is built from three public pieces that other modules
(``snr_grad.stability``) use directly:

* :func:`microbatch_gradients` -- ``K`` microbatch mean gradients at fixed
  parameters, as a read-only probe (``.grad``, the RNG and any live
  :class:`~snr_grad.DoPr` activation cache are left as they were).
* :func:`mean_gradient` and :func:`variance_of_mean` -- pure reducers over such a
  list.

All estimators return ``s`` on the *same scale as the optimizer's internal
``s_hat``*: the unbiased per-example gradient variance divided by the batch size
(:func:`snr_grad.per_sample_variance_term`). :func:`per_example_variance_from_batch_mean`
converts back to the per-example scale.

Limitations (see docs/variance-estimation.md for details):

* Exact per-example gradients may not work cleanly with all modules or custom ops,
  and require a *deterministic* model (control dropout / RNG) for clean estimates.
* BatchNorm in train mode couples examples through batch statistics, so it is
  excluded from exact probes by default (``exclude_norm=True``) and a warning is
  emitted if a BatchNorm layer is found in training mode.
* Microbatch variance is biased if the chunks are not comparable (e.g. strong
  augmentation differences or stateful layers), and underestimates the noise if
  correlated rows are spread across chunks (pass ``group_ids``).
* Variance estimates are local to the current process. For data-parallel training see
  :class:`snr_grad.DataParallelVariance` in :mod:`snr_grad.parallel_variance`.
"""

from __future__ import annotations

import contextlib
import warnings
from typing import Any, Callable, Iterable, Mapping, Optional, Protocol, Sequence

import torch
from torch import Tensor, nn

from snr_grad.activation import isolated_activation_capture
from snr_grad.curvature import preserved_rng
from snr_grad.gate import GateType, per_sample_variance_term

__all__ = [
    "LossFn",
    "VarianceEstimator",
    "per_sample_grad_variances",
    "ExactVarianceEstimator",
    "microbatch_gradients",
    "mean_gradient",
    "variance_of_mean",
    "backward_with_microbatch_variance",
    "MicrobatchVarianceEstimator",
    "per_example_variance_from_batch_mean",
    "tree_batch_size",
    "tree_split",
    "compare_gate_with_external_variance",
]

LossFn = Callable[[nn.Module, Any], Tensor]
"""``loss_fn(model, batch) -> scalar``: forward pass plus the loss averaged over examples."""


# ---------------------------------------------------------------------------
# Protocol and scale conversion
# ---------------------------------------------------------------------------

class VarianceEstimator(Protocol):
    """Structural type for variance backends.

    An estimator maps a model, a loss function and a batch to a dict
    ``{param_tensor: s}``, where ``s`` is the variance of the minibatch mean gradient
    for that parameter, on the same scale as the optimizer's internal ``s_hat``.
    ``params`` restricts the estimate to some of the model's parameters (default: all
    that require a gradient).
    """

    def estimate(
        self,
        model: nn.Module,
        loss_fn: LossFn,
        batch: Any,
        *,
        params: Optional[Iterable[Tensor]] = None,
    ) -> dict[Tensor, Tensor]:
        ...


def per_example_variance_from_batch_mean(s: Tensor, batch_size: int) -> Tensor:
    """Convert a batch-mean gradient variance (``grad_variances`` scale) to per-example.

    The estimators here and ``optimizer.step(grad_variances=...)`` use the variance
    of the *minibatch mean* gradient, ``Var_per_example / b``. Multiply back by ``b``
    to recover the per-example scale used by batch-size reasoning. Valid only for
    independent examples.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    return s * batch_size


# ---------------------------------------------------------------------------
# Pytree helpers (minimal: Tensor / tuple / list / dict)
# ---------------------------------------------------------------------------

def tree_batch_size(batch: Any) -> int:
    """Return the leading (batch) dimension size of the first tensor leaf found."""
    if isinstance(batch, Tensor):
        if batch.ndim < 1:
            raise ValueError("Cannot infer batch size from a 0-d tensor leaf.")
        return batch.shape[0]
    if isinstance(batch, Mapping):
        for v in batch.values():
            return tree_batch_size(v)
    if isinstance(batch, (tuple, list)):
        for v in batch:
            return tree_batch_size(v)
    raise ValueError(
        f"Could not find a tensor leaf to infer batch size from in {type(batch).__name__}."
    )


def tree_split(batch: Any, num_splits: int) -> list:
    """Split a batch pytree into ``num_splits`` contiguous chunks along dim 0.

    Chunks are as even as possible (``torch.tensor_split`` semantics). Non-tensor
    leaves are shared by reference across all chunks. Returns a list of sub-batches
    with the same structure as ``batch``.
    """
    if num_splits < 1:
        raise ValueError(f"num_splits must be >= 1, got {num_splits}.")

    if isinstance(batch, Tensor):
        return list(torch.tensor_split(batch, num_splits, dim=0))
    if isinstance(batch, Mapping):
        split_values = {k: tree_split(v, num_splits) for k, v in batch.items()}
        return [type(batch)({k: split_values[k][i] for k in batch}) for i in range(num_splits)]
    if isinstance(batch, (tuple, list)):
        split_items = [tree_split(v, num_splits) for v in batch]
        rebuilt = [type(batch)(item[i] for item in split_items) for i in range(num_splits)]
        return rebuilt
    # Non-tensor leaf: share across chunks.
    return [batch for _ in range(num_splits)]


def _tree_cast_floating(batch: Any, dtype: torch.dtype) -> Any:
    """Cast floating-point tensor leaves of a pytree to ``dtype``; share other leaves."""
    if isinstance(batch, Tensor):
        return batch.to(dtype) if torch.is_floating_point(batch) else batch
    if isinstance(batch, Mapping):
        return type(batch)({k: _tree_cast_floating(v, dtype) for k, v in batch.items()})
    if isinstance(batch, (tuple, list)):
        return type(batch)(_tree_cast_floating(v, dtype) for v in batch)
    return batch


def _tree_unsqueeze(batch: Any) -> Any:
    """Add a leading dimension of size one to every tensor leaf of a pytree."""
    if isinstance(batch, Tensor):
        return batch.unsqueeze(0)
    if isinstance(batch, Mapping):
        return type(batch)({k: _tree_unsqueeze(v) for k, v in batch.items()})
    if isinstance(batch, (tuple, list)):
        return type(batch)(_tree_unsqueeze(v) for v in batch)
    return batch


def _tree_index(batch: Any, idx: Tensor) -> Any:
    """Index every tensor leaf of a pytree along dim 0; share other leaves."""
    if isinstance(batch, Tensor):
        return batch[idx.to(batch.device)]
    if isinstance(batch, Mapping):
        return type(batch)({k: _tree_index(v, idx) for k, v in batch.items()})
    if isinstance(batch, (tuple, list)):
        return type(batch)(_tree_index(v, idx) for v in batch)
    return batch


def _split_sizes(n: int, num_splits: int) -> list[int]:
    """Chunk sizes of ``torch.tensor_split(range(n), num_splits)``."""
    base, extra = divmod(n, num_splits)
    return [base + (1 if i < extra else 0) for i in range(num_splits)]


def _group_contiguous(batch: Any, group_ids: Tensor, num_splits: int) -> Any:
    """Reorder rows so groups are contiguous; refuse splits that cut a group."""
    ids = torch.as_tensor(group_ids).reshape(-1).cpu()
    n = tree_batch_size(batch)
    if ids.numel() != n:
        raise ValueError(f"group_ids has {ids.numel()} entries, batch has {n} rows.")
    order = torch.sort(ids, stable=True).indices
    sorted_ids = ids[order]
    boundary = 0
    for k, size in enumerate(_split_sizes(n, num_splits)[:-1], start=1):
        boundary += size
        if bool(sorted_ids[boundary - 1] == sorted_ids[boundary]):
            raise ValueError(
                f"group {int(sorted_ids[boundary])} would straddle microbatches {k - 1} "
                f"and {k}; choose num_splits so that whole groups fill each microbatch."
            )
    return _tree_index(batch, order)


# ---------------------------------------------------------------------------
# Exact per-sample variance backend
# ---------------------------------------------------------------------------

def per_sample_grad_variances(
    model: nn.Module,
    loss_one_sample_fn: Callable[[Mapping[str, Tensor], Mapping[str, Tensor], Any], Tensor],
    batch: Any,
    *,
    params: Optional[Mapping[str, Tensor]] = None,
    buffers: Optional[Mapping[str, Tensor]] = None,
    chunk_size: Optional[int] = None,
) -> dict[Tensor, Tensor]:
    """Exact diagonal variance of the minibatch mean gradient, per parameter (low level).

    The functional core of :class:`ExactVarianceEstimator`, for callers who already
    have a per-example loss in ``torch.func`` form; most code should use the estimator,
    which takes the shared ``loss_fn(model, batch)``.

    Uses ``torch.func.grad`` + ``torch.vmap`` to compute per-example gradients, then
    returns the unbiased per-example variance divided by the batch size
    (:func:`snr_grad.per_sample_variance_term`) for each differentiated parameter.

    Args:
        model:
            The module whose parameters are differentiated. Used to source default
            params/buffers and to key the output by the *live* parameter tensors.
        loss_one_sample_fn:
            ``loss_one_sample_fn(params, buffers, sample) -> scalar``. Receives the
            functional ``params``/``buffers`` dicts and a single example ``sample``
            (one ``vmap`` slice of ``batch``), and returns that example's scalar loss.
            Typically calls ``torch.func.functional_call(model, (params, buffers), ...)``.
        batch:
            A pytree (tensor / tuple / list / dict) whose tensor leaves have a leading
            batch dimension; ``vmap`` maps over dim 0 of each leaf.
        params:
            Optional subset of named parameters to differentiate. Defaults to all of
            ``model.named_parameters()``. Restricting this saves memory for large heads
            or embeddings. Parameters not in ``params`` should be supplied through
            ``buffers`` so ``functional_call`` can still see them.
        buffers:
            Optional buffers dict for ``functional_call``. Defaults to
            ``model.named_buffers()``.
        chunk_size:
            Optional ``vmap`` chunk size, trading memory for speed.

    Returns:
        ``{param_tensor: variance_tensor}`` keyed by the model's live parameter
        tensors, with each variance tensor matching that parameter's shape.
    """
    from torch.func import grad, vmap

    param_by_name = dict(model.named_parameters())
    if params is None:
        params = param_by_name
    else:
        params = dict(params)
    if buffers is None:
        buffers = dict(model.named_buffers())
    else:
        buffers = dict(buffers)

    grad_fn = grad(loss_one_sample_fn)  # differentiate w.r.t. params (argnums=0)
    per_sample_grads = vmap(
        grad_fn,
        in_dims=(None, None, 0),
        chunk_size=chunk_size,
    )(params, buffers, batch)

    out: dict[Tensor, Tensor] = {}
    for name, g in per_sample_grads.items():
        out[param_by_name[name]] = per_sample_variance_term(g)
    return out


def _is_norm_module(module: nn.Module) -> bool:
    """True for normalization layers whose params we exclude from exact probes."""
    norm_types: tuple = (
        nn.modules.batchnorm._BatchNorm,
        nn.GroupNorm,
        nn.LayerNorm,
        nn.LocalResponseNorm,
    )
    # InstanceNorm subclasses _BatchNorm, so it is already covered.
    return isinstance(module, norm_types)


def _norm_param_names(model: nn.Module) -> set:
    """Names of parameters that belong to normalization layers."""
    names: set = set()
    for mod_name, module in model.named_modules():
        if _is_norm_module(module):
            for p_name, _ in module.named_parameters(recurse=False):
                full = f"{mod_name}.{p_name}" if mod_name else p_name
                names.add(full)
    return names


def _has_training_batchnorm(model: nn.Module) -> bool:
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm) and module.training:
            return True
    return False


def _cast_floating(d: Mapping[str, Tensor], dtype: torch.dtype) -> dict[str, Tensor]:
    """Cast floating-point tensors in a dict to ``dtype``; leave others untouched."""
    return {
        k: (v.to(dtype) if torch.is_floating_point(v) else v)
        for k, v in d.items()
    }


def _name_matches(name: str, patterns: Sequence[str]) -> bool:
    return any(pat in name for pat in patterns)


class _BoundLoss(nn.Module):
    """``loss_fn(model, batch)`` as a module, so ``functional_call`` can swap the
    model's parameters while ``loss_fn`` runs."""

    def __init__(self, model: nn.Module, loss_fn: LossFn) -> None:
        super().__init__()
        self.model = model
        self.loss_fn = loss_fn

    def forward(self, batch: Any) -> Tensor:
        return self.loss_fn(self.model, batch)


def _per_example_loss(model: nn.Module, loss_fn: LossFn) -> Callable:
    """Turn ``loss_fn(model, batch)`` into ``loss(params, buffers, example)``.

    Each call sees a batch of one example (``vmap`` removes the batch dimension and
    this adds it back), so a loss averaged over examples is that example's loss.
    """
    from torch.func import functional_call

    bound = _BoundLoss(model, loss_fn)

    def loss_one_example(params, buffers, example):
        state = {f"model.{k}": v for k, v in buffers.items()}
        state.update({f"model.{k}": v for k, v in params.items()})
        return functional_call(bound, state, (_tree_unsqueeze(example),))

    return loss_one_example


class ExactVarianceEstimator:
    """Exact per-example-gradient variance backend.

    Computes the exact diagonal variance of the minibatch mean gradient from
    per-example gradients: ``loss_fn(model, batch)`` is evaluated on batches of one
    example under ``torch.func.vmap``, through ``torch.func.functional_call``. By
    default the computation runs in fp32 (robust under mixed precision) and the
    result is cast back to each parameter's dtype before being handed to the
    optimizer.

    ``loss_fn`` must call the model it is given (not a captured reference to it),
    and must average its loss over examples so that a batch of one gives that
    example's loss.

    Args:
        chunk_size:
            Optional ``vmap`` chunk size, trading memory for speed.
        include_params:
            If given, only parameters whose name contains one of these substrings are
            differentiated. All other parameters fall back to the optimizer's EMA.
        exclude_params:
            Substrings; parameters whose name contains any of them are skipped.
        exclude_norm:
            If True (default), normalization-layer parameters (BatchNorm, GroupNorm,
            LayerNorm, ...) are skipped. Exact per-example gradients through BatchNorm in
            train mode are ill-defined because examples interact via batch statistics.
        dtype:
            Compute dtype for the probe (default fp32). Set to ``None`` to compute in the
            model's native dtype.
        warn_batchnorm:
            If True (default), emit a warning when a BatchNorm layer is in training mode.
    """

    def __init__(
        self,
        *,
        chunk_size: Optional[int] = None,
        include_params: Optional[Iterable[str]] = None,
        exclude_params: Optional[Iterable[str]] = None,
        exclude_norm: bool = True,
        dtype: Optional[torch.dtype] = torch.float32,
        warn_batchnorm: bool = True,
    ) -> None:
        self.chunk_size = chunk_size
        self.include_params = list(include_params) if include_params is not None else None
        self.exclude_params = list(exclude_params) if exclude_params is not None else None
        self.exclude_norm = exclude_norm
        self.dtype = dtype
        self.warn_batchnorm = warn_batchnorm

    def _selected_names(self, model: nn.Module, all_names: Iterable[str]) -> set:
        norm_names = _norm_param_names(model) if self.exclude_norm else set()
        selected = set()
        for name in all_names:
            if self.include_params is not None and not _name_matches(name, self.include_params):
                continue
            if self.exclude_params is not None and _name_matches(name, self.exclude_params):
                continue
            if name in norm_names:
                continue
            selected.add(name)
        return selected

    def estimate(
        self,
        model: nn.Module,
        loss_fn: LossFn,
        batch: Any,
        *,
        params: Optional[Iterable[Tensor]] = None,
    ) -> dict[Tensor, Tensor]:
        """Return ``{param_tensor: s}`` for the selected parameters.

        ``params`` (default: every parameter of ``model`` that requires a gradient)
        is narrowed further by ``include_params``, ``exclude_params`` and
        ``exclude_norm``. Parameters that are left out are absent from the returned
        dict, so the optimizer falls back to its internal EMA for them.
        """
        if self.warn_batchnorm and _has_training_batchnorm(model):
            warnings.warn(
                "ExactVarianceEstimator: model has a BatchNorm layer in training mode. "
                "Per-example gradients couple examples through batch statistics; BatchNorm "
                "parameters are excluded by default. Consider model.eval() for clean probes.",
                RuntimeWarning,
                stacklevel=2,
            )

        named = dict(model.named_parameters())
        name_of = {id(p): n for n, p in named.items()}
        if params is None:
            candidates = [n for n, p in named.items() if p.requires_grad]
        else:
            candidates = []
            for p in params:
                if id(p) not in name_of:
                    raise ValueError(
                        f"ExactVarianceEstimator: params holds a {tuple(p.shape)} tensor that "
                        f"is not a parameter of the model."
                    )
                candidates.append(name_of[id(p)])
        selected = self._selected_names(model, candidates)
        if not selected:
            return {}

        diff_params = {n: p for n, p in named.items() if n in selected}
        fixed_params = {n: p for n, p in named.items() if n not in selected}
        # Fixed (non-differentiated) params are passed through functional_call via the
        # buffers dict so the forward pass still sees the full parameter set.
        merged_buffers = {**dict(model.named_buffers()), **fixed_params}

        compute_params: Mapping[str, Tensor] = diff_params
        compute_batch = batch
        if self.dtype is not None:
            compute_params = _cast_floating(diff_params, self.dtype)
            merged_buffers = _cast_floating(merged_buffers, self.dtype)
            # Cast floating inputs to the compute dtype so the forward pass matches the
            # (possibly upcast) parameters under mixed precision.
            compute_batch = _tree_cast_floating(batch, self.dtype)

        raw = per_sample_grad_variances(
            model,
            _per_example_loss(model, loss_fn),
            compute_batch,
            params=compute_params,
            buffers=merged_buffers,
            chunk_size=self.chunk_size,
        )
        # raw is keyed by the model's live parameter tensors; cast back to their dtype.
        return {p: var.to(dtype=p.dtype) for p, var in raw.items()}


# ---------------------------------------------------------------------------
# Cheap split-batch (microbatch) backend
# ---------------------------------------------------------------------------

def _microbatches(batch: Any, num_splits: int, group_ids: Optional[Tensor], equal_splits: bool) -> list:
    """Validate and split ``batch`` into ``num_splits`` chunks (groups kept whole)."""
    if num_splits < 2:
        raise ValueError(f"num_splits must be >= 2 to estimate a variance, got {num_splits}.")
    n = tree_batch_size(batch)
    if n < num_splits:
        raise ValueError(
            f"batch size ({n}) must be >= num_splits ({num_splits}) so each microbatch is non-empty."
        )
    if equal_splits and n % num_splits != 0:
        raise ValueError(
            f"batch size {n} is not divisible by num_splits={num_splits}; unequal "
            f"microbatches have unequal variance."
        )
    if group_ids is not None:
        batch = _group_contiguous(batch, group_ids, num_splits)
    return tree_split(batch, num_splits)


def _owned_params(model: nn.Module, params: Optional[Iterable[Tensor]]) -> tuple[list[Tensor], list[Tensor]]:
    """``(recorded, touched)``: the parameters to record, and every parameter whose
    ``.grad`` the backward passes can write (the model's plus any extra in ``params``)."""
    model_params = list(model.parameters())
    if params is None:
        return [p for p in model_params if p.requires_grad], model_params
    recorded = list(params)
    known = {id(p) for p in model_params}
    extra = [p for p in recorded if id(p) not in known]
    return recorded, model_params + extra


@contextlib.contextmanager
def _read_only(touched: Sequence[Tensor], preserve_rng: bool):
    """Restore every ``.grad`` in ``touched`` (and the RNG) on exit, and keep the
    forwards inside out of any live activation preconditioner's cache."""
    saved = {p: (None if p.grad is None else p.grad.detach().clone()) for p in touched}
    try:
        with preserved_rng(preserve_rng), isolated_activation_capture():
            yield
    finally:
        for p in touched:
            p.grad = saved[p]


def _chunk_gradients(
    model: nn.Module,
    loss_fn: LossFn,
    chunks: Sequence[Any],
    recorded: Sequence[Tensor],
    touched: Sequence[Tensor],
) -> tuple[list[dict[Tensor, Tensor]], set[int], list[Tensor]]:
    """One backward per chunk: ``(grads, ids_with_grad, losses)``.

    ``grads[j][p]`` is chunk ``j``'s mean gradient (zeros if ``p`` got no gradient in
    that chunk, which is its true gradient there); ``ids_with_grad`` holds the ids of
    parameters that got a gradient in at least one chunk.
    """
    grads: list[dict[Tensor, Tensor]] = []
    with_grad: set[int] = set()
    losses: list[Tensor] = []
    for chunk in chunks:
        for p in touched:
            p.grad = None
        with torch.enable_grad():
            loss = loss_fn(model, chunk)
            loss.backward()
        losses.append(loss.detach())
        row: dict[Tensor, Tensor] = {}
        for p in recorded:
            if p.grad is None:
                row[p] = torch.zeros_like(p)
            else:
                row[p] = p.grad.detach().clone()
                with_grad.add(id(p))
        grads.append(row)
    return grads, with_grad, losses


def microbatch_gradients(
    model: nn.Module,
    loss_fn: LossFn,
    batch: Any,
    *,
    num_splits: int,
    params: Optional[Iterable[Tensor]] = None,
    group_ids: Optional[Tensor] = None,
    preserve_rng: bool = True,
    equal_splits: bool = True,
) -> list[dict[Tensor, Tensor]]:
    """Return ``K`` microbatch mean gradients at the current parameters (a read-only probe).

    Splits ``batch`` into ``num_splits`` contiguous chunks and runs one backward per
    chunk. The ``.grad`` of every parameter and (when ``preserve_rng``) the CPU / CUDA
    RNG state are restored afterwards, and the forwards do not reach a live
    :class:`~snr_grad.DoPr`'s activation cache, so a probe between training steps does
    not change training.

    **Correlated rows must stay in the same microbatch.** If copies of an example,
    or tokens / windows of one sequence, are spread across microbatches, the
    microbatch means become positively correlated and the probe *underestimates*
    the noise (to zero in the limit; see ``studies/stability_study``). Keep
    correlated rows together (pass ``group_ids``) and count *groups* as the
    independent units (``microbatch_size`` in :class:`~snr_grad.StabilityProbe`).

    Args:
        model: Module to differentiate.
        loss_fn: ``loss_fn(model, chunk) -> scalar loss averaged over examples``.
        batch: Pytree with a leading batch dimension.
        num_splits: ``K >= 2``.
        params: Parameters to record (default: every parameter of ``model`` that
            requires a gradient). Each returned dict has exactly these keys; a
            parameter that gets no gradient in a chunk is recorded as zeros.
        group_ids: Optional ``[N]`` integer ids of correlated rows (sequence /
            document / duplicate id). Rows are reordered so each group is
            contiguous, and a ``ValueError`` is raised if any group would straddle
            two microbatches (choose ``num_splits`` so groups pack evenly).
        preserve_rng: Restore RNG state after the probe (dropout etc.).
        equal_splits: Require the batch size to be divisible by ``num_splits`` (the
            default), so every chunk mean has the same variance. With ``False``,
            chunks follow ``torch.tensor_split`` and may differ in size by one.

    Returns:
        A list of ``K`` dicts ``{param: chunk_mean_grad}`` (detached clones).
    """
    chunks = _microbatches(batch, num_splits, group_ids, equal_splits)
    recorded, touched = _owned_params(model, params)
    with _read_only(touched, preserve_rng):
        grads, _, _ = _chunk_gradients(model, loss_fn, chunks, recorded, touched)
    return grads


def mean_gradient(grads: Sequence[Mapping[Tensor, Tensor]]) -> dict[Tensor, Tensor]:
    """Average a list of microbatch gradients parameter by parameter.

    For equal chunks of a loss averaged over examples this is the full-batch mean
    gradient. Every dict must have the same keys.
    """
    if not grads:
        raise ValueError("mean_gradient needs at least one microbatch gradient.")
    return {p: torch.stack([g[p] for g in grads]).mean(dim=0) for p in grads[0]}


def variance_of_mean(grads: Sequence[Mapping[Tensor, Tensor]]) -> dict[Tensor, Tensor]:
    """Variance of the full-batch mean gradient from ``K`` microbatch gradients.

    ``Var_unbiased(h_1, ..., h_K) / K`` per element, which is the ``grad_variances``
    scale (for ``K = 2``: ``(h_1 - h_2)**2 / 4``). Every dict must have the same keys.
    """
    k = len(grads)
    if k < 2:
        raise ValueError(f"variance_of_mean needs at least 2 microbatch gradients, got {k}.")
    return {p: torch.stack([g[p] for g in grads]).var(dim=0, unbiased=True) / k for p in grads[0]}


def backward_with_microbatch_variance(
    model: nn.Module,
    loss_fn: LossFn,
    batch: Any,
    *,
    num_splits: int = 2,
    params: Optional[Iterable[Tensor]] = None,
    group_ids: Optional[Tensor] = None,
    write_mean_grad: bool = True,
) -> tuple[float, dict[Tensor, Tensor]]:
    """Split-batch variance estimator that can replace the training backward pass.

    Splits ``batch`` into ``num_splits`` (``K``) contiguous chunks (as even as
    possible), runs one ordinary backward per chunk to get chunk-mean gradients
    ``h_1, ..., h_K`` and returns :func:`variance_of_mean` of them.

    With ``write_mean_grad`` (the default) this *is* the training backward: every
    parameter that got a gradient has :func:`mean_gradient` written into its
    ``.grad`` (the full-batch mean gradient, for equal chunks), every other
    parameter's ``.grad`` is cleared, and the forwards consume the RNG and reach a
    live :class:`~snr_grad.DoPr` like any training forward. The caller can then
    ``optimizer.step(grad_variances=...)`` directly. With ``write_mean_grad=False``
    the call is a read-only probe, exactly as :func:`microbatch_gradients`.

    Args:
        model:
            The module to differentiate.
        loss_fn:
            ``loss_fn(model, sub_batch) -> scalar``: the forward pass for a chunk and
            its loss averaged over examples, so chunk gradients are directly averageable.
        batch:
            A pytree split along dim 0 into ``num_splits`` chunks.
        num_splits:
            Number of chunks ``K`` (>= 2). Each chunk needs >= 1 example.
        params:
            Parameters to estimate a variance for (default: every parameter of
            ``model`` that requires a gradient). The mean gradient is written for
            every parameter that got one, whatever ``params`` holds.
        group_ids:
            Optional ``[N]`` ids of correlated rows, kept in one chunk (see
            :func:`microbatch_gradients`).
        write_mean_grad:
            Write the averaged chunk gradient into each ``param.grad``.

    Returns:
        ``(mean_loss, grad_variances)`` where ``grad_variances`` maps each parameter
        that got a gradient to its estimated ``s`` (variance of the minibatch mean
        gradient).
    """
    chunks = _microbatches(batch, num_splits, group_ids, equal_splits=False)
    trainable = [p for p in model.parameters() if p.requires_grad]
    wanted, touched = _owned_params(model, params)
    known = {id(p) for p in trainable}
    recorded = trainable + [p for p in wanted if id(p) not in known]
    probe = contextlib.nullcontext() if write_mean_grad else _read_only(touched, preserve_rng=True)
    with probe:
        grads, with_grad, losses = _chunk_gradients(model, loss_fn, chunks, recorded, touched)
    # A parameter that got no gradient in any chunk is not part of this loss.
    used = [p for p in recorded if id(p) in with_grad]
    grads = [{p: g[p] for p in used} for g in grads]
    if write_mean_grad:
        for p in touched:
            p.grad = None
        for p, g in mean_gradient(grads).items():
            p.grad = g
    wanted_ids = {id(p) for p in wanted}
    variances = variance_of_mean([{p: g[p] for p in used if id(p) in wanted_ids} for g in grads])
    return float(torch.stack(losses).mean()), variances


class MicrobatchVarianceEstimator:
    """Cheap split-batch variance backend.

    Thin wrapper around :func:`backward_with_microbatch_variance`. With
    ``write_mean_grad=True`` (the default) ``estimate`` *owns the backward*: it leaves
    the full-batch mean gradient in each ``param.grad`` ready for ``optimizer.step``.
    With ``False`` it is a read-only probe. The most recent loss is stored on
    ``last_loss``.

    Args:
        num_splits:
            Number of chunks ``K`` (>= 2).
        write_mean_grad:
            If True, write the averaged chunk gradient into each ``param.grad``.
    """

    def __init__(self, num_splits: int = 2, *, write_mean_grad: bool = True) -> None:
        if num_splits < 2:
            raise ValueError(f"num_splits must be >= 2, got {num_splits}.")
        self.num_splits = num_splits
        self.write_mean_grad = write_mean_grad
        self.last_loss: Optional[float] = None

    def estimate(
        self,
        model: nn.Module,
        loss_fn: LossFn,
        batch: Any,
        *,
        params: Optional[Iterable[Tensor]] = None,
    ) -> dict[Tensor, Tensor]:
        """Run ``num_splits`` backward passes and return ``{param: s}``."""
        loss, grad_variances = backward_with_microbatch_variance(
            model,
            loss_fn,
            batch,
            num_splits=self.num_splits,
            params=params,
            write_mean_grad=self.write_mean_grad,
        )
        self.last_loss = loss
        return grad_variances


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

@torch.no_grad()
def compare_gate_with_external_variance(
    optimizer: Any,
    grad_variances: Mapping[Tensor, Tensor],
    *,
    gate: Optional[GateType] = None,
) -> dict[str, float]:
    """Compare the gate computed from internal EMA vs. an external variance estimate.

    Answers "would the supplied ``grad_variances`` actually change the gate?" without
    mutating any optimizer state. ``optimizer`` is a gated optimizer; the comparison uses
    its current bias-corrected first moment and stored ``s_hat``
    (:meth:`~snr_grad.optim.GatedOptimizer.gate_for`). Parameters whose moments live in
    a rotated or spectral basis raise ``ValueError``.

    Returns a dict with, where defined:
        ``mean_internal_s``, ``mean_external_s``, ``mean_variance_ratio``
            (external / internal, EMA-weighted means over covered elements),
        ``mean_gate_internal``, ``mean_gate_external``,
        ``frac_gate_changed`` (fraction of elements where the two gates differ by > 0.25),
        ``log_corr`` (Pearson correlation of log internal vs log external variance),
        ``elements_compared``.
    """
    eps = 1e-12
    internal_vals: list[Tensor] = []
    external_vals: list[Tensor] = []
    gate_internal_vals: list[Tensor] = []
    gate_external_vals: list[Tensor] = []

    for group in optimizer.param_groups:
        for p in group["params"]:
            if p not in grad_variances:
                continue
            view = optimizer.inspect(p)
            if view is None:
                continue
            if view.basis != "coordinate":
                raise ValueError(
                    f"{type(optimizer).__name__} keeps the moments of a {tuple(p.shape)} parameter in a "
                    f"{view.basis} basis, where a per-coordinate variance does not apply; leave it out "
                    f"of grad_variances."
                )
            s_internal = view.s_hat
            s_external = grad_variances[p].to(device=p.device, dtype=s_internal.dtype)
            q_int = optimizer.gate_for(p, gate=gate)
            q_ext = optimizer.gate_for(p, s_external, gate=gate)
            internal_vals.append(s_internal.reshape(-1))
            external_vals.append(s_external.reshape(-1))
            gate_internal_vals.append(q_int.reshape(-1))
            gate_external_vals.append(q_ext.reshape(-1))

    if not internal_vals:
        return {"elements_compared": 0.0}

    s_int = torch.cat(internal_vals)
    s_ext = torch.cat(external_vals)
    q_int = torch.cat(gate_internal_vals)
    q_ext = torch.cat(gate_external_vals)

    ratio = s_ext / (s_int + eps)
    log_int = torch.log(s_int.clamp_min(eps))
    log_ext = torch.log(s_ext.clamp_min(eps))
    if log_int.numel() > 1 and torch.std(log_int) > 0 and torch.std(log_ext) > 0:
        log_corr = float(torch.corrcoef(torch.stack([log_int, log_ext]))[0, 1])
    else:
        log_corr = float("nan")

    return {
        "mean_internal_s": float(s_int.mean()),
        "mean_external_s": float(s_ext.mean()),
        "mean_variance_ratio": float(ratio.mean()),
        "mean_gate_internal": float(q_int.mean()),
        "mean_gate_external": float(q_ext.mean()),
        "frac_gate_changed": float(((q_int - q_ext).abs() > 0.25).float().mean()),
        "log_corr": log_corr,
        "elements_compared": float(s_int.numel()),
    }
