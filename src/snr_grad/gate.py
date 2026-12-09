"""
The SNR / population-risk gate of arXiv:2605.01172.

Every optimizer in this package keeps, per moment coordinate, a bias-corrected first
moment ``m_hat`` and an estimate ``s_hat`` of the variance of the minibatch mean
gradient::

    s_t = rho * s_{t-1} + (1 - rho) * (g_t - m_{t-1})^2

and scales its update by a gate ``q`` in ``[0, 1]``:

    snr:  q = m_hat^2 / (m_hat^2 + alpha * lambda_pop * s_hat + gate_eps)
    soft: q = relu(m_hat^2 - alpha * s_hat) /
              (relu(m_hat^2 - alpha * s_hat) + lambda_pop * s_hat + gate_eps)
    hard: q = 1[m_hat^2 > alpha * s_hat]
    none: q = 1

"soft" is the paper's Algorithm 1; "snr" is a smoother shrinker without a threshold
floor; "hard" is for ablations; "none" disables gating.
"""

from __future__ import annotations

from typing import Literal, Optional, Union

from torch import Tensor
import torch

GateType = Literal["snr", "soft", "hard", "none"]
AlphaSpec = Union[float, int, Literal["online", "finite"]]

GATES = ("snr", "soft", "hard", "none")


def resolve_alpha(
    alpha: AlphaSpec,
    *,
    batch_size: Optional[int] = None,
    dataset_size: Optional[int] = None,
) -> float:
    """Resolve the leave-one-out coefficient ``alpha``.

    ``"online"`` (fresh batches) gives 1. ``"finite"`` gives ``b / (n - b)`` for batch
    size ``b`` and training-set size ``n``. A number is used as given.
    """
    if isinstance(alpha, (float, int)) and not isinstance(alpha, bool):
        if alpha < 0:
            raise ValueError(f"Numeric alpha must be non-negative, got {alpha}.")
        return float(alpha)
    if alpha == "online":
        return 1.0
    if alpha == "finite":
        if batch_size is None or dataset_size is None:
            raise ValueError(
                "alpha='finite' requires batch_size and dataset_size, either in the "
                "optimizer param group or passed to step(...)."
            )
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        if dataset_size <= batch_size:
            raise ValueError(
                f"dataset_size must be larger than batch_size for finite alpha; "
                f"got dataset_size={dataset_size}, batch_size={batch_size}."
            )
        return float(batch_size) / float(dataset_size - batch_size)
    raise ValueError(f"Unknown alpha: {alpha!r}. Expected 'online', 'finite' or a number.")


def compute_gate(
    m_hat: Tensor,
    s_hat: Tensor,
    *,
    gate: GateType = "snr",
    alpha: float = 1.0,
    lambda_pop: float = 1.0,
    gate_eps: float = 1e-12,
) -> Tensor:
    """The gate ``q`` from bias-corrected ``m_hat`` and ``s_hat`` (see the module docstring)."""
    if gate == "none":
        return torch.ones_like(m_hat)
    m2 = m_hat.square()
    if gate == "hard":
        return (m2 > alpha * s_hat).to(dtype=m_hat.dtype)
    if gate == "soft":
        delta = torch.relu(m2 - alpha * s_hat)
        return delta / (delta + lambda_pop * s_hat + gate_eps)
    if gate == "snr":
        return m2 / (m2 + alpha * lambda_pop * s_hat + gate_eps)
    raise ValueError(f"Unknown gate: {gate!r}. Expected one of {GATES}.")


def per_sample_variance_term(per_sample_grads: Tensor) -> Tensor:
    """Exact variance of the minibatch mean gradient, on the scale of ``s_hat``.

    Input ``[batch, *shape]`` per-example gradients; returns the unbiased per-example
    variance divided by the batch size (the paper's ``Sigma_B / (b - 1)``).
    """
    if per_sample_grads.ndim < 1:
        raise ValueError("per_sample_grads must have a batch dimension.")
    b = per_sample_grads.shape[0]
    if b < 2:
        raise ValueError("Need at least two per-example gradients to estimate variance.")
    return per_sample_grads.var(dim=0, unbiased=True) / b
