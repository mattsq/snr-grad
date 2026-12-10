"""
The public gated optimizers. Each one is :class:`~snr_grad.optim.base.GatedOptimizer`
with a geometry per parameter and that geometry's hyperparameters.

===================  ========================================  =========================
Class                Geometry of 2-D parameters                Other parameters
===================  ========================================  =========================
``SNRAdamW``         coordinate (AdamW)                        coordinate
``SNRMuon``          coordinate moments, Newton-Schulz step    coordinate
``RotatedSNRAdamW``  SOAP eigenbasis of the gradient Grams     coordinate
``SpectralSNRMuon``  SVD basis of a gradient EMA               coordinate
===================  ========================================  =========================

``MARSSNRAdamW`` is ``SNRAdamW`` with ``mars=MARSConfig()`` by default.

Every class takes the same shared options (see :class:`GatedOptimizer`), including the
optional stages ``freeze``, ``grokfast``, ``mars``, ``schedule_free`` and
``adaptive_threshold``.
"""

from __future__ import annotations

from typing import Any, Iterable, Literal, Mapping, Optional, Union

from torch import Tensor

from snr_grad.adaptive import AdaptiveThresholdConfig
from snr_grad.gate import AlphaSpec, GateType
from snr_grad.optim.base import GatedOptimizer
from snr_grad.optim.features import (
    FreezeConfig,
    GrokfastConfig,
    MARSConfig,
    ScheduleFreeConfig,
)
from snr_grad.optim.geometry import COORDINATE, NS_SCHEDULES, Coordinate, Orthogonalized, Rotated, Spectral

Params = Iterable[Any]
Betas = tuple[float, float]
Option = Union[Any, Mapping[str, Any], None]

ORTHOGONALIZED = Orthogonalized()
ROTATED = Rotated()
SPECTRAL = Spectral()


def _positive_int(value: Any, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")


def _choice(value: Any, name: str, choices: tuple[str, ...]) -> None:
    if value not in choices:
        raise ValueError(f"Unknown {name}: {value!r}. Expected one of {choices}.")


class SNRAdamW(GatedOptimizer):
    """AdamW with the SNR / population-risk gate of arXiv:2605.01172.

    The step is ``p <- p - lr * (q * m_hat / (sqrt(v_hat) + eps) + weight_decay * p)``
    with the gate ``q`` of :mod:`snr_grad.gate`. See :class:`GatedOptimizer` for the
    shared options. ``mars=MARSConfig(caution=True)`` is supported.
    """

    supports_caution = True

    def __init__(
        self,
        params: Params,
        lr: float = 1e-3,
        *,
        betas: Betas = (0.9, 0.999),
        rho: float = 0.99,
        grad_variance_smoothing: Optional[float] = None,
        gate_variance: Literal["full", "factored", "row", "column"] = "full",
        eps: float = 1e-8,
        gate_eps: float = 1e-12,
        weight_decay: float = 0.0,
        gate: GateType = "snr",
        lambda_pop: float = 1.0,
        alpha: AlphaSpec = "online",
        batch_size: Optional[int] = None,
        dataset_size: Optional[int] = None,
        maximize: bool = False,
        denominator: Literal["adam", "centered"] = "adam",
        centered_warmup: int = 50,
        track_stats: bool = False,
        freeze: Option = None,
        grokfast: Option = None,
        mars: Option = None,
        schedule_free: Option = None,
        adaptive_threshold: Option = None,
    ) -> None:
        super().__init__(params, dict(
            lr=lr, betas=betas, rho=rho,
            grad_variance_smoothing=grad_variance_smoothing, gate_variance=gate_variance, eps=eps, gate_eps=gate_eps, weight_decay=weight_decay,
            gate=gate, lambda_pop=lambda_pop, alpha=alpha, batch_size=batch_size,
            dataset_size=dataset_size, maximize=maximize, denominator=denominator,
            centered_warmup=centered_warmup, track_stats=track_stats, freeze=freeze,
            grokfast=grokfast, mars=mars, schedule_free=schedule_free,
            adaptive_threshold=adaptive_threshold,
        ))


class MARSSNRAdamW(SNRAdamW):
    """:class:`SNRAdamW` with the MARS gradient correction on by default.

    Equivalent to ``SNRAdamW(..., mars=MARSConfig())``; pass ``mars=MARSConfig(...)``
    to change ``gamma``, ``clip``, ``apply_to_1d`` or ``caution``.
    """

    def __init__(self, params: Params, lr: float = 1e-3, *, mars: Option = MARSConfig(), **options: Any) -> None:
        if mars is None:
            raise ValueError("MARSSNRAdamW needs a MARS config; use SNRAdamW for no MARS correction.")
        super().__init__(params, lr, mars=mars, **options)


class SNRMuon(GatedOptimizer):
    """Muon with the SNR gate: Newton-Schulz orthogonalization of the gated Adam step.

    Matrices (2-D parameters) take ``q * NS(m_hat / (sqrt(v_hat) + eps))``
    (``gate_placement="after_ns"``) or ``NS(q * m_hat / (sqrt(v_hat) + eps))``
    (``"before_ns"``), with ``ns_steps`` Newton-Schulz iterations. Other parameters
    take the :class:`SNRAdamW` step. Moments are per coordinate, so ``grad_variances``
    applies to every parameter.

    ``ns_schedule`` picks the Newton-Schulz polynomials: ``"cubic"`` (the classical
    ``1.5 x - 0.5 x^3``), ``"relaxed_cubic"`` (the per-step cubic schedule of
    arXiv:2606.00371, same cost, far closer to orthogonal) or ``"quintic"`` (Jordan et
    al.'s coefficients, 1.5x the matrix products). See
    :func:`snr_grad.optim.geometry.newton_schulz`.

    ``noise_scale="column"`` (or ``"matrix"``) switches matrices to NAMO-D (or NAMO,
    arXiv:2602.17080): ``NS(m_hat)`` scaled per column (or per matrix) by
    ``||m_hat|| / (sqrt(sum v_hat) + eps)``; the column factors are clamped to within
    ``noise_scale_clamp`` of their mean. The gate applies as above.
    """

    def __init__(
        self,
        params: Params,
        lr: float = 1e-3,
        *,
        ns_steps: int = 5,
        ns_schedule: Literal["cubic", "relaxed_cubic", "quintic"] = "cubic",
        gate_placement: Literal["after_ns", "before_ns"] = "after_ns",
        noise_scale: Literal["none", "matrix", "column"] = "none",
        noise_scale_clamp: float = 0.1,
        betas: Betas = (0.9, 0.999),
        rho: float = 0.99,
        grad_variance_smoothing: Optional[float] = None,
        gate_variance: Literal["full", "factored", "row", "column"] = "full",
        eps: float = 1e-8,
        gate_eps: float = 1e-12,
        weight_decay: float = 0.0,
        gate: GateType = "snr",
        lambda_pop: float = 1.0,
        alpha: AlphaSpec = "online",
        batch_size: Optional[int] = None,
        dataset_size: Optional[int] = None,
        maximize: bool = False,
        denominator: Literal["adam", "centered"] = "adam",
        centered_warmup: int = 50,
        track_stats: bool = False,
        freeze: Option = None,
        grokfast: Option = None,
        mars: Option = None,
        schedule_free: Option = None,
        adaptive_threshold: Option = None,
    ) -> None:
        super().__init__(params, dict(
            lr=lr, ns_steps=ns_steps, ns_schedule=ns_schedule, gate_placement=gate_placement, noise_scale=noise_scale,
            noise_scale_clamp=noise_scale_clamp, betas=betas, rho=rho,
            grad_variance_smoothing=grad_variance_smoothing, gate_variance=gate_variance, eps=eps,
            gate_eps=gate_eps, weight_decay=weight_decay, gate=gate, lambda_pop=lambda_pop,
            alpha=alpha, batch_size=batch_size, dataset_size=dataset_size, maximize=maximize,
            denominator=denominator, centered_warmup=centered_warmup, track_stats=track_stats,
            freeze=freeze, grokfast=grokfast, mars=mars, schedule_free=schedule_free,
            adaptive_threshold=adaptive_threshold,
        ))

    update_linearization = "nonlinear"

    def geometry(self, p: Tensor, group: Mapping[str, Any]) -> Coordinate:
        return ORTHOGONALIZED if p.ndim == 2 else COORDINATE

    def _validate_group(self, group: Mapping[str, Any]) -> None:
        super()._validate_group(group)
        _positive_int(group["ns_steps"], "ns_steps")
        _choice(group["ns_schedule"], "ns_schedule", NS_SCHEDULES)
        _choice(group["gate_placement"], "gate_placement", ("after_ns", "before_ns"))
        _choice(group["noise_scale"], "noise_scale", ("none", "matrix", "column"))
        if not 0 < group["noise_scale_clamp"] <= 1:
            raise ValueError(f"noise_scale_clamp must be in (0, 1], got {group['noise_scale_clamp']}.")


class RotatedSNRAdamW(GatedOptimizer):
    """SOAP-style rotated Adam with the SNR gate.

    A matrix's moments, gate and step live in the eigenbasis ``(QL, QR)`` of EMAs
    (``basis_beta``) of ``G G^T`` and ``G^T G``, refreshed every
    ``basis_update_interval`` steps. ``basis_statistic="covariance"`` builds the basis
    from the gradient's deviation from its EMA mean instead of the raw gradient. Other
    parameters take the :class:`SNRAdamW` step.

    Because a matrix's moments are rotated, ``grad_variances`` and
    ``denominator_variances`` accept only its non-matrix parameters.
    """

    def __init__(
        self,
        params: Params,
        lr: float = 1e-3,
        *,
        basis_beta: float = 0.95,
        basis_update_interval: int = 50,
        basis_statistic: Literal["second_moment", "covariance"] = "second_moment",
        betas: Betas = (0.9, 0.95),
        rho: float = 0.99,
        grad_variance_smoothing: Optional[float] = None,
        gate_variance: Literal["full", "factored", "row", "column"] = "full",
        eps: float = 1e-8,
        gate_eps: float = 1e-12,
        weight_decay: float = 0.0,
        gate: GateType = "snr",
        lambda_pop: float = 1.0,
        alpha: AlphaSpec = "online",
        batch_size: Optional[int] = None,
        dataset_size: Optional[int] = None,
        maximize: bool = False,
        denominator: Literal["adam", "centered"] = "adam",
        centered_warmup: int = 50,
        track_stats: bool = False,
        freeze: Option = None,
        grokfast: Option = None,
        mars: Option = None,
        schedule_free: Option = None,
        adaptive_threshold: Option = None,
    ) -> None:
        super().__init__(params, dict(
            lr=lr, basis_beta=basis_beta, basis_update_interval=basis_update_interval,
            basis_statistic=basis_statistic, betas=betas, rho=rho,
            grad_variance_smoothing=grad_variance_smoothing, gate_variance=gate_variance, eps=eps, gate_eps=gate_eps,
            weight_decay=weight_decay, gate=gate, lambda_pop=lambda_pop, alpha=alpha,
            batch_size=batch_size, dataset_size=dataset_size, maximize=maximize,
            denominator=denominator, centered_warmup=centered_warmup, track_stats=track_stats,
            freeze=freeze, grokfast=grokfast, mars=mars, schedule_free=schedule_free,
            adaptive_threshold=adaptive_threshold,
        ))

    update_linearization = "none"

    def geometry(self, p: Tensor, group: Mapping[str, Any]) -> Coordinate:
        return ROTATED if p.ndim == 2 else COORDINATE

    def _validate_group(self, group: Mapping[str, Any]) -> None:
        super()._validate_group(group)
        if not 0 <= group["basis_beta"] < 1:
            raise ValueError(f"Invalid basis_beta: {group['basis_beta']}")
        _positive_int(group["basis_update_interval"], "basis_update_interval")
        _choice(group["basis_statistic"], "basis_statistic", ("second_moment", "covariance"))


class SpectralSNRMuon(GatedOptimizer):
    """Gated Muon in the singular basis of a gradient EMA.

    For a matrix, ``M <- momentum * M + (1 - momentum) * G`` and ``M = U S V^T``. The
    moments and gate live on the coefficients ``C = U^T G V``: the diagonal of ``C``
    (``coefficients="diagonal"``) or all of it (``"full"``). The step is ``U D V^T``
    with ``D`` the gated Adam ratio (``singular_values="adam"``) or the gate alone
    (``"gate"``, the gated Muon step). Other parameters take the :class:`SNRAdamW` step.

    Because a matrix's moments live in the singular basis, ``grad_variances`` and
    ``denominator_variances`` accept only its non-matrix parameters.
    """

    def __init__(
        self,
        params: Params,
        lr: float = 1e-3,
        *,
        momentum: float = 0.9,
        singular_values: Literal["adam", "gate"] = "adam",
        coefficients: Literal["diagonal", "full"] = "diagonal",
        betas: Betas = (0.9, 0.95),
        rho: float = 0.99,
        grad_variance_smoothing: Optional[float] = None,
        gate_variance: Literal["full", "factored", "row", "column"] = "full",
        eps: float = 1e-8,
        gate_eps: float = 1e-12,
        weight_decay: float = 0.0,
        gate: GateType = "snr",
        lambda_pop: float = 1.0,
        alpha: AlphaSpec = "online",
        batch_size: Optional[int] = None,
        dataset_size: Optional[int] = None,
        maximize: bool = False,
        denominator: Literal["adam", "centered"] = "adam",
        centered_warmup: int = 50,
        track_stats: bool = False,
        freeze: Option = None,
        grokfast: Option = None,
        mars: Option = None,
        schedule_free: Option = None,
        adaptive_threshold: Option = None,
    ) -> None:
        super().__init__(params, dict(
            lr=lr, momentum=momentum, singular_values=singular_values, coefficients=coefficients,
            betas=betas, rho=rho,
            grad_variance_smoothing=grad_variance_smoothing, gate_variance=gate_variance, eps=eps, gate_eps=gate_eps, weight_decay=weight_decay, gate=gate,
            lambda_pop=lambda_pop, alpha=alpha, batch_size=batch_size, dataset_size=dataset_size,
            maximize=maximize, denominator=denominator, centered_warmup=centered_warmup,
            track_stats=track_stats, freeze=freeze, grokfast=grokfast, mars=mars,
            schedule_free=schedule_free, adaptive_threshold=adaptive_threshold,
        ))

    update_linearization = "nonlinear"

    def geometry(self, p: Tensor, group: Mapping[str, Any]) -> Coordinate:
        return SPECTRAL if p.ndim == 2 else COORDINATE

    def _validate_group(self, group: Mapping[str, Any]) -> None:
        super()._validate_group(group)
        if not 0 <= group["momentum"] < 1:
            raise ValueError(f"Invalid momentum: {group['momentum']}")
        _choice(group["singular_values"], "singular_values", ("adam", "gate"))
        _choice(group["coefficients"], "coefficients", ("diagonal", "full"))


__all__ = [
    "SNRAdamW",
    "MARSSNRAdamW",
    "SNRMuon",
    "RotatedSNRAdamW",
    "SpectralSNRMuon",
    "FreezeConfig",
    "GrokfastConfig",
    "MARSConfig",
    "ScheduleFreeConfig",
    "AdaptiveThresholdConfig",
]
