"""
One view of an optimizer's Adam-style moments, for code outside the optimizers.

:func:`moments` reads a parameter's moments from any gated optimizer in this package
(any geometry, Adam or centered denominator) and from ``torch.optim.Adam`` / ``AdamW``
(AMSGrad included). Diagnostics (``snr_grad.stability``, ``snr_grad.guard``,
``snr_grad.variance``) use it instead of reading state keys, so this module is the only
code outside the optimizers that knows the state layouts.

The view holds the optimizer's own tensors, not copies: :meth:`Moments.raise_denominator_`
changes the optimizer state, and everything else only reads it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional

import torch
from torch import Tensor

from snr_grad.optim.wrapper import unwrap

Basis = Literal["coordinate", "rotated", "spectral"]



GATE_VARIANCES = ("full", "factored", "row", "column")
#: State keys of a factored gate variance: EMAs of the squared deviation's row and column means.
FACTOR_KEYS = ("exp_grad_var_row", "exp_grad_var_col")


def init_gate_variance(state, g: Tensor, mode: str, buffer) -> None:
    """Create the gate variance state: a full buffer, or row/column factors for a matrix."""
    if mode == "full" or g.ndim != 2:
        state["exp_grad_var"] = buffer()
        return
    rows, cols = g.shape
    if mode in ("factored", "row"):
        state["exp_grad_var_row"] = torch.zeros(rows, dtype=g.dtype, device=g.device)
    if mode in ("factored", "column"):
        state["exp_grad_var_col"] = torch.zeros(cols, dtype=g.dtype, device=g.device)


def update_gate_variance_(state, deviation: Tensor, rho: float) -> None:
    """``s <- rho * s + (1 - rho) * deviation**2``, on the full buffer or its factors."""
    if "exp_grad_var" in state:
        state["exp_grad_var"].mul_(rho).addcmul_(deviation, deviation, value=1.0 - rho)
        return
    dev2 = deviation.square()
    if "exp_grad_var_row" in state:
        state["exp_grad_var_row"].mul_(rho).add_(dev2.mean(1), alpha=1.0 - rho)
    if "exp_grad_var_col" in state:
        state["exp_grad_var_col"].mul_(rho).add_(dev2.mean(0), alpha=1.0 - rho)


def gate_variance(state) -> Optional[Tensor]:
    """The gate variance EMA (not bias-corrected) at full size, rebuilt from factors if needed.

    Factored (rows and columns): ``row_i * col_j / mean(row)``, the rank-one
    reconstruction Adafactor uses for the second moment. One factor: broadcast it.
    """
    if "exp_grad_var" in state:
        return state["exp_grad_var"]
    row, col = state.get("exp_grad_var_row"), state.get("exp_grad_var_col")
    if row is not None and col is not None:
        total = row.mean()
        out = torch.outer(row, col) / total.clamp_min(torch.finfo(row.dtype).tiny)
        return torch.where(total > 0, out, torch.zeros_like(out))
    if row is not None:
        return row[:, None].expand(-1, state["exp_avg"].shape[1])
    if col is not None:
        return col[None, :].expand(state["exp_avg"].shape[0], -1)
    return None

@dataclass(frozen=True)
class Moments:
    """A parameter's moments after its most recent step (number ``step``).

    ``basis`` says where the moments live: ``"coordinate"`` moments have the
    parameter's shape and index its entries; ``"rotated"`` and ``"spectral"`` moments
    are coefficients in a basis the optimizer maintains, and do not describe single
    parameter entries.
    """

    step: int
    beta1: float
    beta2: float
    eps: float
    basis: Basis
    frozen: bool
    exp_avg: Tensor
    #: Gate variance EMA (gated optimizers only).
    exp_grad_var: Optional[Tensor]
    rho: Optional[float]
    #: The tensor the denominator is built from: ``exp_avg_sq``, AMSGrad's
    #: ``max_exp_avg_sq``, or the centered variance.
    second: Tensor
    #: Centered denominators: the beta2 moving mean and the warmup length.
    centered_mean: Optional[Tensor] = None
    centered_warmup: int = 0
    #: Tensors :meth:`raise_denominator_` raises, all on the scale of ``second``.
    memories: tuple[Tensor, ...] = ()

    @property
    def centered(self) -> bool:
        return self.centered_mean is not None

    @property
    def m_hat(self) -> Tensor:
        """Bias-corrected first moment."""
        return self.exp_avg / (1.0 - self.beta1 ** self.step)

    @property
    def s_hat(self) -> Optional[Tensor]:
        """Bias-corrected gate variance (the variance of the minibatch mean gradient)."""
        if self.exp_grad_var is None or self.rho is None:
            return None
        return self.exp_grad_var / (1.0 - self.rho ** self.step)

    def denom_sq(self, step: Optional[int] = None) -> Tensor:
        """The squared denominator a step numbered ``step`` would divide by (default: the last step).

        Bias-corrected, and without per-step ``denominator_variances`` overrides. A
        centered denominator includes the squared mean during its warmup.
        """
        step = self.step if step is None else step
        if self.centered_mean is not None:
            if step <= self.centered_warmup:
                return self.second + self.centered_mean.square()
            return self.second
        return self.second / (1.0 - self.beta2 ** step)

    def update_ratio(self) -> Tensor:
        """``|m_hat| / (sqrt(denom_sq) + eps)`` per moment coordinate (the ungated Adam step)."""
        return self.m_hat.abs().div_(self.denom_sq().sqrt().add_(self.eps))

    @torch.no_grad()
    def raise_denominator_(self, floor: Tensor) -> Tensor:
        """Raise the stored denominator so that :meth:`denom_sq` is at least ``floor``.

        ``floor`` is on the bias-corrected scale of :meth:`denom_sq`. Changes the
        optimizer state in place and returns the number of coordinates raised.
        """
        if self.centered_mean is not None:
            need = floor - self.centered_mean.square() if self.step <= self.centered_warmup else floor.clone()
        else:
            need = floor * (1.0 - self.beta2 ** self.step)
        count = (need > self.memories[0]).sum()
        for memory in self.memories:
            torch.maximum(memory, need, out=memory)
        return count


def _group_of(optimizer: Any, p: Tensor) -> Optional[dict]:
    for group in optimizer.param_groups:
        if any(q is p for q in group["params"]):
            return group
    return None


def moments(optimizer: Any, p: Tensor) -> Optional[Moments]:
    """The moments of ``p`` in ``optimizer``, or None if it has none yet (or keeps no Adam-style state).

    ``optimizer`` is a gated optimizer of this package or a ``torch.optim.Adam`` /
    ``AdamW``, possibly inside wrappers (:func:`snr_grad.optim.wrapper.unwrap`); other optimizers with ``exp_avg``, ``exp_avg_sq`` and ``step`` state and
    ``betas`` / ``eps`` groups are read the same way as ``Adam``.
    """
    from snr_grad.optim.base import GatedOptimizer

    optimizer = unwrap(optimizer)
    state = optimizer.state.get(p)
    group = _group_of(optimizer, p)
    if not state or group is None or "step" not in state or "exp_avg" not in state or "betas" not in group:
        return None
    step = int(state["step"])
    if step < 1:
        return None
    beta1, beta2 = (float(b) for b in group["betas"])
    eps = float(group.get("eps", 1e-8))
    frozen = bool(state.get("frozen", False))
    if isinstance(optimizer, GatedOptimizer):
        basis = optimizer.geometry(p, group).basis
        common = dict(step=step, beta1=beta1, beta2=beta2, eps=eps, basis=basis, frozen=frozen,
                      exp_avg=state["exp_avg"], exp_grad_var=gate_variance(state), rho=float(group["rho"]))
        if "centered_var" in state:
            return Moments(**common, second=state["centered_var"], centered_mean=state["centered_mean"],
                           centered_warmup=int(group["centered_warmup"]), memories=(state["centered_var"],))
        return Moments(**common, second=state["exp_avg_sq"], memories=(state["exp_avg_sq"],))
    if "exp_avg_sq" not in state:
        return None
    amsgrad = bool(group.get("amsgrad", False)) and "max_exp_avg_sq" in state
    memories = (state["exp_avg_sq"],) + ((state["max_exp_avg_sq"],) if "max_exp_avg_sq" in state else ())
    return Moments(step=step, beta1=beta1, beta2=beta2, eps=eps, basis="coordinate", frozen=frozen,
                   exp_avg=state["exp_avg"], exp_grad_var=None, rho=None,
                   second=state["max_exp_avg_sq"] if amsgrad else state["exp_avg_sq"], memories=memories)
