"""
Geometries: where a parameter's moments live and how a gated step maps back.

Every gated optimizer runs the same step (see :mod:`snr_grad.optim.base`). A geometry
supplies the three parts that differ:

* ``to_coords``: map the gradient to the coordinates the moments live in (and update
  any basis), returning those coordinates and a context for ``from_coords``;
* ``direction``: combine the gate ``q``, a numerator (the first moment, or the current
  gradient under schedule-free) and the squared denominator into a step in those
  coordinates;
* ``from_coords``: map that step back to the parameter's shape.

Moments are stored under the same state keys in every geometry (``exp_avg``,
``exp_grad_var``, and ``exp_avg_sq`` or ``centered_mean`` / ``centered_var``), in the
geometry's coordinates.
"""

from __future__ import annotations

from typing import Any, Mapping, MutableMapping

import torch
from torch import Tensor

# Moments rotated exactly at a basis change, and second-order moments rotated by the
# squared rotation (the approximation SOAP uses for the second moment).
FIRST_ORDER = ("exp_avg", "centered_mean")
SECOND_ORDER = ("exp_grad_var", "exp_avg_sq", "centered_var")


def newton_schulz(matrix: Tensor, *, steps: int = 5, eps: float = 1e-7) -> Tensor:
    """Approximate the semi-orthogonal factor ``U V^T`` of ``matrix`` by Newton-Schulz iteration."""
    if matrix.ndim != 2:
        raise ValueError("newton_schulz expects a 2-D tensor.")
    m = matrix
    transposed = m.shape[0] < m.shape[1]
    if transposed:
        m = m.t()
    y = m / (m.norm() + eps)
    eye = torch.eye(y.shape[1], dtype=y.dtype, device=y.device)
    for _ in range(steps):
        y = 0.5 * y @ (3.0 * eye - y.transpose(0, 1) @ y)
    return y.t() if transposed else y


class Coordinate:
    """Per-coordinate moments and an Adam-style step ``q * num / (sqrt(denom) + eps)``."""

    #: Where the moments live: ``"coordinate"`` moments index the parameter's entries, so
    #: per-entry external variances (``grad_variances``) describe them.
    basis = "coordinate"
    #: Whether the update is one scalar per moment coordinate (needed by Cautious masking).
    per_coordinate_update = True

    def init_state(self, p: Tensor, g: Tensor, state: MutableMapping[str, Any], group: Mapping[str, Any]) -> None:
        pass

    def moment_buffer(self, p: Tensor, g: Tensor, group: Mapping[str, Any]) -> Tensor:
        return torch.zeros_like(p, dtype=g.dtype, memory_format=torch.preserve_format)

    def to_coords(self, p: Tensor, g: Tensor, state: MutableMapping[str, Any], group: Mapping[str, Any]) -> tuple[Tensor, Any]:
        return g, None

    def direction(self, q: Tensor, num: Tensor, denom_sq: Tensor, group: Mapping[str, Any]) -> Tensor:
        return q * num / (denom_sq.sqrt() + group["eps"])

    def from_coords(self, p: Tensor, u: Tensor, ctx: Any) -> Tensor:
        return u


COORDINATE = Coordinate()


class Orthogonalized(Coordinate):
    """Muon: per-coordinate moments, Newton-Schulz orthogonalization of the step.

    With ``noise_scale="none"`` the orthogonalized matrix is the Adam ratio
    ``m_hat / (sqrt(v_hat) + eps)``. With ``"matrix"`` or ``"column"`` it is the first
    moment ``m_hat``, and the orthogonalized step is scaled by NAMO's noise factor
    (arXiv:2602.17080): ``||m_hat||_F / (sqrt(sum v_hat) + eps)`` for the whole matrix
    (NAMO), or the same ratio per column, clamped to
    ``[c * mean, mean / c]`` with ``c = noise_scale_clamp`` (NAMO-D). Because
    ``v_hat`` is the per-coordinate EMA of ``g**2``, its column sums are NAMO-D's
    column second moments.

    ``gate_placement="after_ns"`` gates the orthogonalized matrix,
    ``"before_ns"`` orthogonalizes the gated one.
    """

    per_coordinate_update = False

    def direction(self, q: Tensor, num: Tensor, denom_sq: Tensor, group: Mapping[str, Any]) -> Tensor:
        eps = group["eps"]
        mode = group.get("noise_scale", "none")
        x = num / (denom_sq.sqrt() + eps) if mode == "none" else num
        if group["gate_placement"] == "before_ns":
            out = newton_schulz(q * x, steps=group["ns_steps"])
        else:
            out = q * newton_schulz(x, steps=group["ns_steps"])
        if mode == "none":
            return out
        # Reduce in float32: squared sums of half-precision moments overflow.
        num32, denom32 = num.float(), denom_sq.float()
        if mode == "matrix":
            return out * (num32.norm() / (denom32.sum().sqrt() + eps)).to(out.dtype)
        d = num32.square().sum(0).sqrt() / (denom32.sum(0).sqrt() + eps)
        c = group["noise_scale_clamp"]
        mean = d.mean()
        return out * torch.minimum(torch.maximum(d, c * mean), mean / c).to(out.dtype)


class Rotated(Coordinate):
    """SOAP-style basis: moments of ``QL^T G QR`` with ``QL``, ``QR`` eigenvectors of ``G G^T``, ``G^T G``.

    The left/right statistics are EMAs (``basis_beta``) of the raw gradient Gram
    matrices (``basis_statistic="second_moment"``) or of the Gram matrices of the
    gradient's deviation from its EMA mean (``"covariance"``). Every
    ``basis_update_interval`` steps the basis is refreshed and the stored moments are
    rotated into it.
    """

    basis = "rotated"
    per_coordinate_update = False

    def init_state(self, p: Tensor, g: Tensor, state: MutableMapping[str, Any], group: Mapping[str, Any]) -> None:
        o, i = p.shape
        for key, n in (("L_cov", o), ("R_cov", i), ("QL", o), ("QR", i)):
            state[key] = torch.eye(n, device=p.device, dtype=torch.float32)

    def moment_buffer(self, p: Tensor, g: Tensor, group: Mapping[str, Any]) -> Tensor:
        return torch.zeros_like(p, dtype=torch.float32)

    def to_coords(self, p: Tensor, g: Tensor, state: MutableMapping[str, Any], group: Mapping[str, Any]) -> tuple[Tensor, Any]:
        G = g.float()
        t = state["step"]
        basis_beta = group["basis_beta"]
        basis_grad = G
        gram_weight = 1 - basis_beta
        if group["basis_statistic"] == "covariance":
            # Centered in the parameter basis; the first observation carries no covariance.
            if "basis_mean" not in state:
                state["basis_mean"] = G.clone()
            weight = (1 - basis_beta) / (1 - basis_beta ** t)
            basis_grad = G - state["basis_mean"]
            state["basis_mean"].lerp_(G, weight)
            gram_weight = (1 - basis_beta) * (1 - weight)
        state["L_cov"].mul_(basis_beta).add_(basis_grad @ basis_grad.t(), alpha=gram_weight)
        state["R_cov"].mul_(basis_beta).add_(basis_grad.t() @ basis_grad, alpha=gram_weight)

        if t % group["basis_update_interval"] == 0:
            _, QL_new = torch.linalg.eigh(state["L_cov"])
            _, QR_new = torch.linalg.eigh(state["R_cov"])
            A = QL_new.t() @ state["QL"]
            B = state["QR"].t() @ QR_new
            for key in FIRST_ORDER:
                if key in state:
                    state[key] = A @ state[key] @ B
            A2, B2 = A.square(), B.square()
            for key in SECOND_ORDER:
                if key in state:
                    state[key] = A2 @ state[key] @ B2
            state["QL"], state["QR"] = QL_new, QR_new
        QL, QR = state["QL"], state["QR"]
        return QL.t() @ G @ QR, (QL, QR)

    def from_coords(self, p: Tensor, u: Tensor, ctx: Any) -> Tensor:
        QL, QR = ctx
        return (QL @ u @ QR.t()).to(dtype=p.dtype)


class Spectral(Coordinate):
    """Moments of the coefficients ``C = U^T G V`` in the SVD basis of a gradient EMA.

    ``M <- momentum * M + (1 - momentum) * G`` sets the basis ``M = U S V^T``.
    ``coefficients="diagonal"`` keeps moments of ``diag(C)`` (one per singular
    direction), ``"full"`` of the whole ``r x r`` matrix ``C``. The step is
    ``U D V^T`` with ``D`` the gate alone (``singular_values="gate"``) or the gated
    Adam ratio (``"adam"``).
    """

    basis = "spectral"
    per_coordinate_update = False

    def init_state(self, p: Tensor, g: Tensor, state: MutableMapping[str, Any], group: Mapping[str, Any]) -> None:
        state["basis_momentum"] = torch.zeros_like(p, dtype=torch.float32)

    def moment_buffer(self, p: Tensor, g: Tensor, group: Mapping[str, Any]) -> Tensor:
        r = min(p.shape)
        shape = (r,) if group["coefficients"] == "diagonal" else (r, r)
        return torch.zeros(shape, device=p.device, dtype=torch.float32)

    def to_coords(self, p: Tensor, g: Tensor, state: MutableMapping[str, Any], group: Mapping[str, Any]) -> tuple[Tensor, Any]:
        G = g.float()
        M = state["basis_momentum"]
        M.mul_(group["momentum"]).add_(G, alpha=1 - group["momentum"])
        U, _, Vh = torch.linalg.svd(M, full_matrices=False)
        V = Vh.t()
        C = U.t() @ G @ V
        diagonal = group["coefficients"] == "diagonal"
        return (C.diag() if diagonal else C), (U, V, diagonal)

    def direction(self, q: Tensor, num: Tensor, denom_sq: Tensor, group: Mapping[str, Any]) -> Tensor:
        if group["singular_values"] == "gate":
            return q
        return super().direction(q, num, denom_sq, group)

    def from_coords(self, p: Tensor, u: Tensor, ctx: Any) -> Tensor:
        U, V, diagonal = ctx
        D = U @ torch.diag(u) @ V.t() if diagonal else U @ u @ V.t()
        return D.to(dtype=p.dtype)
