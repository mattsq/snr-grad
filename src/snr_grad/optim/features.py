"""
Optional stages of the gated optimizers, each configured by one keyword argument.

========================  =====================  ===========================================
Keyword                   Config                 Stage
========================  =====================  ===========================================
``freeze=``               :class:`FreezeConfig`  Stop computing gradients of parameters whose
                                                 gate stays low (``requires_grad_(False)``).
``grokfast=``             :class:`GrokfastConfig`  Amplify the slow gradient component.
``mars=``                 :class:`MARSConfig`    MARS variance-reduced gradient correction.
``schedule_free=``        :class:`ScheduleFreeConfig`  Schedule-free iterate averaging.
``adaptive_threshold=``   :class:`snr_grad.AdaptiveThresholdConfig`  Self-tuning gate threshold.
========================  =====================  ===========================================

Each keyword accepts the config, a plain dict of its fields, or ``None`` (off). Param
groups store the config as a plain dict, so optimizer checkpoints contain only
primitive values and load with ``torch.load(..., weights_only=True)``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Mapping, MutableMapping, Optional, TypeVar

import torch
from torch import Tensor

C = TypeVar("C")


def coerce_config(value: Any, cls: type, name: str) -> Optional[dict]:
    """Validate ``value`` (a ``cls``, a dict of its fields, or None) and return it as a dict."""
    if value is None:
        return None
    if isinstance(value, cls):
        return dataclasses.asdict(value)
    if isinstance(value, Mapping):
        return dataclasses.asdict(cls(**dict(value)))
    raise TypeError(f"{name} must be {cls.__name__}, a dict or None; got {type(value).__name__}.")


def group_config(group: Mapping[str, Any], name: str, cls: type[C]) -> Optional[C]:
    """The config stored in ``group[name]`` as a ``cls`` instance, or None when off."""
    value = group.get(name)
    return None if value is None else cls(**value)


# ---------------------------------------------------------------------------
# Freezing
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FreezeConfig:
    """Freeze parameters whose gate stays low, to save backward compute.

    The optimizer tracks an EMA (``beta``) of each parameter's mean gate. When it stays
    below ``threshold`` for ``patience`` consecutive steps, the parameter is frozen with
    ``requires_grad_(False)``, so autograd skips it. Every ``recheck_interval`` steps the
    parameters this optimizer froze are re-enabled so their gate can recover.
    Parameters the user froze are never touched.
    """

    threshold: float = 0.05
    patience: int = 200
    recheck_interval: int = 1000
    beta: float = 0.99

    def __post_init__(self) -> None:
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(f"freeze threshold must be in [0, 1], got {self.threshold}.")
        if not (isinstance(self.patience, int) and self.patience > 0):
            raise ValueError(f"freeze patience must be a positive int, got {self.patience!r}.")
        if not (isinstance(self.recheck_interval, int) and self.recheck_interval > 0):
            raise ValueError(
                f"freeze recheck_interval must be a positive int, got {self.recheck_interval!r}."
            )
        if not 0.0 <= self.beta < 1.0:
            raise ValueError(f"freeze beta must be in [0, 1), got {self.beta}.")


def update_freeze_state(p: Tensor, state: MutableMapping[str, Any], q: Tensor, cfg: FreezeConfig) -> None:
    """Update the gate EMA of ``p`` and freeze it after ``patience`` low steps."""
    q_mean = float(q.detach().mean().item())
    if "gate_ema" in state:
        state["gate_ema"] = cfg.beta * state["gate_ema"] + (1.0 - cfg.beta) * q_mean
    else:
        state["gate_ema"] = q_mean
    if state["gate_ema"] < cfg.threshold:
        state["below_count"] = state.get("below_count", 0) + 1
        if state["below_count"] >= cfg.patience and not state.get("frozen", False):
            p.requires_grad_(False)
            state["frozen"] = True
    else:
        state["below_count"] = 0


def recheck_frozen(group: MutableMapping[str, Any], state: Mapping[Tensor, Any], cfg: FreezeConfig) -> None:
    """Advance the group's freeze clock; on the recheck cadence, re-enable frozen parameters."""
    group["freeze_clock"] = group.get("freeze_clock", 0) + 1
    if group["freeze_clock"] % cfg.recheck_interval != 0:
        return
    for p in group["params"]:
        st = state.get(p)
        if st is not None and st.get("frozen", False):
            p.requires_grad_(True)
            st["frozen"] = False
            st["below_count"] = 0


# ---------------------------------------------------------------------------
# Gradient filters
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GrokfastConfig:
    """Grokfast-EMA: add ``lamb`` times an EMA (``alpha``) of past gradients to the gradient."""

    alpha: float = 0.98
    lamb: float = 2.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.alpha < 1.0:
            raise ValueError(f"grokfast alpha must be in [0, 1), got {self.alpha}.")
        if self.lamb < 0:
            raise ValueError(f"grokfast lamb must be non-negative, got {self.lamb}.")


def grokfast_filter(g: Tensor, state: MutableMapping[str, Any], cfg: GrokfastConfig) -> Tensor:
    if "g_slow" not in state:
        state["g_slow"] = torch.zeros_like(g, memory_format=torch.preserve_format)
    g_slow = state["g_slow"]
    g_slow.mul_(cfg.alpha).add_(g, alpha=1.0 - cfg.alpha)
    return g + cfg.lamb * g_slow


@dataclass(frozen=True)
class MARSConfig:
    """MARS gradient correction (arXiv:2411.10438) with optional Cautious masking.

    The corrected gradient ``c_t = g_t + gamma * beta1 / (1 - beta1) * (g_t - g_{t-1})``
    (clipped to L2 norm ``clip`` unless None) replaces the gradient everywhere: moments,
    gate and denominator. ``apply_to_1d`` extends the correction to parameters with
    fewer than two dimensions. ``caution`` (arXiv:2411.16085) masks update coordinates
    whose momentum disagrees in sign with the current gradient; it is available only
    for parameters whose update is per coordinate (``SNRAdamW``).
    """

    gamma: float = 0.025
    clip: Optional[float] = 1.0
    apply_to_1d: bool = False
    caution: bool = False

    def __post_init__(self) -> None:
        if self.gamma < 0:
            raise ValueError(f"MARS gamma must be non-negative, got {self.gamma}.")
        if self.clip is not None and self.clip < 0:
            raise ValueError(f"MARS clip must be non-negative or None, got {self.clip}.")


def mars_applies(p: Tensor, cfg: Optional[MARSConfig]) -> bool:
    return cfg is not None and (cfg.apply_to_1d or p.ndim > 1)


def mars_correct(g: Tensor, state: MutableMapping[str, Any], cfg: MARSConfig, beta1: float) -> Tensor:
    """Return the MARS-corrected gradient and remember ``g`` for the next step."""
    if "last_grad" not in state:
        state["last_grad"] = g.detach().clone(memory_format=torch.preserve_format)
        return g.clone()
    last = state["last_grad"]
    c = torch.add(g, g - last, alpha=cfg.gamma * (beta1 / (1.0 - beta1)))
    if cfg.clip is not None:
        c.mul_(torch.clamp(cfg.clip / (torch.norm(c) + 1e-12), max=1.0))
    last.copy_(g)
    return c


def caution_mask(exp_avg: Tensor, g: Tensor) -> Tensor:
    """Cautious mask, rescaled so that its mean is 1 (at least 1e-3 before rescaling)."""
    mask = (exp_avg * g > 0).to(g.dtype)
    return mask.div_(mask.mean().clamp_(min=1e-3))


# ---------------------------------------------------------------------------
# Schedule-free iterate (Defazio et al., arXiv:2405.15682)
#
# The parameters hold y_t = (1 - beta) z_t + beta x_t during training, where z is the
# base iterate (kept in state) and x the Polyak-Ruppert average. eval() swaps the
# parameters to x, train() back to y. The update direction uses the current gradient
# instead of the first moment, because the y interpolation supplies the momentum; the
# gate still uses the first moment.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ScheduleFreeConfig:
    """Schedule-free iterate averaging; see the comment above for the update."""

    beta: float = 0.9
    warmup_steps: int = 0
    lr_power: float = 2.0
    r: float = 0.0
    # Where decoupled weight decay is evaluated: at the base iterate z (the default, as in
    # SF-NorMuon, arXiv:2605.23061, which reports that decay at y can diverge in long runs)
    # or at the gradient point y (Defazio et al.). Either way the decay term joins z's step.
    weight_decay_at: str = "z"

    def __post_init__(self) -> None:
        if self.weight_decay_at not in ("y", "z"):
            raise ValueError(f"schedule-free weight_decay_at must be 'y' or 'z', got {self.weight_decay_at!r}.")
        if not 0.0 < self.beta < 1.0:
            raise ValueError(f"schedule-free beta must be in (0, 1), got {self.beta}.")
        if self.warmup_steps < 0:
            raise ValueError(f"schedule-free warmup_steps must be >= 0, got {self.warmup_steps}.")
        if self.lr_power < 0:
            raise ValueError(f"schedule-free lr_power must be >= 0, got {self.lr_power}.")
        if self.r < 0:
            raise ValueError(f"schedule-free r must be >= 0, got {self.r}.")


def schedule_free_advance(group: MutableMapping[str, Any], cfg: ScheduleFreeConfig) -> tuple[float, float]:
    """Advance the group's schedule-free clock; return the warmed-up lr and averaging weight."""
    t = group["sf_step"] = group.get("sf_step", 0) + 1
    sched = t / cfg.warmup_steps if cfg.warmup_steps > 0 and t <= cfg.warmup_steps else 1.0
    lr_t = float(group["lr"]) * sched
    lr_max = group["sf_lr_max"] = max(group.get("sf_lr_max", 0.0), lr_t)
    weight = (t ** cfg.r) * (lr_max ** cfg.lr_power)
    weight_sum = group["sf_weight_sum"] = group.get("sf_weight_sum", 0.0) + weight
    return lr_t, (weight / weight_sum if weight_sum > 0 else 0.0)


def schedule_free_update_(p: Tensor, z: Tensor, direction: Tensor, lr_t: float, ckp1: float, beta: float) -> None:
    """Step ``z`` along ``-direction`` and move ``p`` from ``y_t`` to ``y_{t+1}`` in place.

    With ``x_{t+1} = (1 - c) x_t + c z_{t+1}`` and ``x_t = (y_t - (1 - beta) z_t) / beta``::

        y_{t+1} = ((1 - beta) + beta c) z_{t+1} + (1 - c) y_t - (1 - c)(1 - beta) z_t
    """
    z_old = z.clone()
    z.add_(direction, alpha=-lr_t)
    p.data.mul_(1.0 - ckp1)
    p.data.add_(z, alpha=(1.0 - beta) + beta * ckp1)
    p.data.add_(z_old, alpha=-(1.0 - ckp1) * (1.0 - beta))


def schedule_free_swap(group: MutableMapping[str, Any], state: Mapping[Tensor, Any], *, to_eval: bool) -> None:
    """Swap the parameters between ``y`` (training) and ``x`` (evaluation)."""
    beta = group["schedule_free"]["beta"]
    weight = 1.0 - 1.0 / beta if to_eval else 1.0 - beta
    for p in group["params"]:
        z = state[p].get("z") if p in state else None
        if z is not None:
            p.data.lerp_(z, weight)
    group["train_mode"] = not to_eval


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

@dataclass
class GateStats:
    """Gate diagnostics of the most recent step (``track_stats=True``)."""

    mean_gate: float
    min_gate: float
    max_gate: float
    mean_s_hat: float
    mean_m2: float
    parameters_seen: int
    parameters_frozen: int = 0
    elements_frozen: int = 0


class StatsCollector:
    """Accumulates gate statistics on device and reads them back once per step."""

    def __init__(self) -> None:
        self._sums: list[Tensor] = []
        self._mins: list[Tensor] = []
        self._maxs: list[Tensor] = []
        self._count = 0
        self.parameters_seen = 0

    def observe(self, q: Tensor, s_gate: Tensor, m_hat: Tensor) -> None:
        q = q.detach()
        self._sums.append(torch.stack([q.sum(), s_gate.detach().sum(), m_hat.detach().square().sum()]))
        self._mins.append(q.min())
        self._maxs.append(q.max())
        self._count += q.numel()
        self.parameters_seen += 1

    def finish(self, frozen: tuple[int, int]) -> Optional[GateStats]:
        if not self.parameters_seen:
            return None
        dev = self._sums[0].device
        dtype = torch.float32 if dev.type == "mps" else torch.float64   # MPS has no float64
        sums = torch.stack([x.to(dev, dtype) for x in self._sums]).sum(0)
        lo = torch.stack([x.to(dev, dtype) for x in self._mins]).min()
        hi = torch.stack([x.to(dev, dtype) for x in self._maxs]).max()
        values = torch.cat([sums, lo.reshape(1), hi.reshape(1)]).cpu().tolist()
        n = self._count
        return GateStats(
            mean_gate=values[0] / n, min_gate=values[3], max_gate=values[4],
            mean_s_hat=values[1] / n, mean_m2=values[2] / n,
            parameters_seen=self.parameters_seen,
            parameters_frozen=frozen[0], elements_frozen=frozen[1],
        )
