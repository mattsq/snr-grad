"""
The step shared by every gated optimizer.

For each parameter with a gradient, :class:`GatedOptimizer` runs::

    g    = gradient (negated if maximize; fp32 for centered half-precision groups)
    g    = grokfast(g)                                  if grokfast=
    g    = mars(g)                                      if mars= (and the parameter qualifies)
    x    = geometry.to_coords(g)                        coordinates of the moments
    m_hat, s_hat, denom_sq = moments(x)                 Adam or centered denominator
    q    = gate(m_hat, s_hat or grad_variances[p])      freeze, adaptive and stats observe q
    u    = geometry.direction(q, x if schedule_free else m_hat, denom_sq)
    step = geometry.from_coords(u)                      (Cautious mask first, if mars.caution)
    p   <- p - lr * (step + weight_decay * p)           or the schedule-free (z, y) update

Subclasses only choose a geometry per parameter (:meth:`GatedOptimizer.geometry`) and
validate their own hyperparameters.
"""

from __future__ import annotations

from typing import Any, ClassVar, Iterable, Mapping, MutableMapping, Optional

import torch
from torch import Tensor
from torch.optim import Optimizer

from snr_grad.adaptive import (
    AdaptiveCollector,
    AdaptiveThresholdConfig,
    get_threshold_state,
    reset_threshold_state,
)
from snr_grad.gate import GATES, compute_gate, resolve_alpha
from snr_grad.optim.features import (
    FreezeConfig,
    GateStats,
    GrokfastConfig,
    MARSConfig,
    ScheduleFreeConfig,
    StatsCollector,
    caution_mask,
    coerce_config,
    grokfast_filter,
    group_config,
    mars_applies,
    mars_correct,
    recheck_frozen,
    schedule_free_advance,
    schedule_free_swap,
    schedule_free_update_,
    update_freeze_state,
)
from snr_grad.optim.geometry import COORDINATE, Coordinate
from snr_grad.optim.moments import (
    GATE_VARIANCES,
    Moments,
    gate_variance,
    init_gate_variance,
    moments,
    update_gate_variance_,
)

CONFIGS: dict[str, type] = {
    "freeze": FreezeConfig,
    "grokfast": GrokfastConfig,
    "mars": MARSConfig,
    "schedule_free": ScheduleFreeConfig,
    "adaptive_threshold": AdaptiveThresholdConfig,
}

_HALF = (torch.float16, torch.bfloat16)


def centered_update_(x: Tensor, mean: Tensor, variance: Tensor, beta2: float, step: int, warmup: int) -> Tensor:
    """Weighted Welford update of ``mean`` and ``variance`` in place on the beta2 window.

    Returns the squared centered denominator, which includes ``mean**2`` while
    ``step <= warmup``. With matched betas the variance equals ``v_hat - m_hat**2``
    without catastrophic cancellation.
    """
    weight = (1.0 - beta2) / (1.0 - beta2 ** step)
    residual = x - mean
    mean.lerp_(x, weight)
    variance.mul_(1.0 - weight).addcmul_(residual, residual, value=weight * (1.0 - weight))
    if step <= warmup:
        return variance + mean.square()
    return variance


class GatedOptimizer(Optimizer):
    """Base class of the SNR-gated optimizers; see the module docstring for the step.

    Hyperparameters shared by every subclass:

    Args:
        lr: Learning rate.
        betas: ``(beta1, beta2)`` for the first moment and the denominator.
        rho: EMA coefficient of the gate variance ``s``.
        gate_variance: How the gate variance EMA is stored for matrices whose moments are
            per coordinate: ``"full"`` (default, one value per entry) or ``"factored"``
            (EMAs of the row and column means of the squared deviation, rebuilt as their
            rank-one product like Adafactor's second moment: ``m + n`` values instead of
            ``m * n``, about a third less optimizer memory). Other parameters, and matrices
            in a rotated or spectral basis, keep the full buffer.
        grad_variance_smoothing: ``None`` (default) uses each ``step(grad_variances=...)``
            entry as given, for that step only. A number ``r`` in ``[0, 1)`` keeps a moving
            average ``r * avg + (1 - r) * entry`` of the entries per parameter (state key
            ``smoothed_grad_var``, started at the first entry) and gates with it, also on
            steps that bring no entry for the parameter. Use it with noisy estimates such
            as :class:`~snr_grad.GradientAccumulationVariance` or
            :class:`~snr_grad.DataParallelVariance`; 0.9 worked best in
            ``benchmark_accumulation_variance.py``.
        eps: Added to the square root of the denominator.
        gate_eps: Added to the gate's denominator.
        weight_decay: Decoupled weight decay.
        gate: ``"snr"``, ``"soft"``, ``"hard"`` or ``"none"`` (see :mod:`snr_grad.gate`).
        lambda_pop: Gate threshold scale.
        alpha: ``"online"``, ``"finite"`` (with ``batch_size`` and ``dataset_size``,
            here or per step) or a number.
        maximize: Maximize the objective.
        denominator: ``"adam"`` (raw second moment) or ``"centered"`` (variance around
            the beta2 moving mean; includes the squared mean for the first
            ``centered_warmup`` steps).
        track_stats: Record :class:`~snr_grad.optim.features.GateStats` in ``last_stats``.
        freeze, grokfast, mars, schedule_free, adaptive_threshold: Optional stages; see
            :mod:`snr_grad.optim.features`.
    """

    #: Whether ``mars.caution`` is available (it needs a per-coordinate update everywhere).
    supports_caution: ClassVar[bool] = False
    #: How the next update depends on the next gradient once the state is frozen:
    #: ``"diagonal"`` (a per-coordinate scaling), ``"nonlinear"`` (orthogonalized), or
    #: ``"none"`` (linear, but no adapter in :func:`snr_grad.frozen_update_map`).
    update_linearization: ClassVar[str] = "diagonal"

    def __init__(self, params: Iterable[Any], defaults: dict[str, Any]) -> None:
        defaults = dict(defaults)
        for key, cls in CONFIGS.items():
            defaults[key] = coerce_config(defaults.get(key), cls, key)
        super().__init__(params, defaults)
        self.last_stats: Optional[GateStats] = None

    # -- configuration ----------------------------------------------------------

    def geometry(self, p: Tensor, group: Mapping[str, Any]) -> Coordinate:
        """The geometry of parameter ``p``; subclasses override."""
        return COORDINATE

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        group = dict(param_group)
        for key, cls in CONFIGS.items():
            if key in group:
                group[key] = coerce_config(group[key], cls, key)
        super().add_param_group(group)
        added = self.param_groups[-1]
        try:
            self._validate_group(added)
        except Exception:
            self.param_groups.pop()
            raise
        if added["schedule_free"] is not None:
            added.setdefault("train_mode", True)

    def _validate_group(self, group: Mapping[str, Any]) -> None:
        name = type(self).__name__
        if float(group["lr"]) < 0:
            raise ValueError(f"Invalid lr: {group['lr']}")
        if group["eps"] <= 0:
            raise ValueError(f"Invalid eps: {group['eps']}")
        if group["gate_eps"] <= 0:
            raise ValueError(f"Invalid gate_eps: {group['gate_eps']}")
        for i, beta in enumerate(group["betas"]):
            if not 0 <= beta < 1:
                raise ValueError(f"Invalid beta{i + 1}: {beta}")
        if not 0 <= group["rho"] < 1:
            raise ValueError(f"Invalid rho: {group['rho']}")
        if group.get("gate_variance", "full") not in GATE_VARIANCES:
            raise ValueError(f"Invalid gate_variance: {group['gate_variance']!r}. Expected one of {GATE_VARIANCES}.")
        smoothing = group.get("grad_variance_smoothing")
        if smoothing is not None and not (isinstance(smoothing, (int, float)) and not isinstance(smoothing, bool)
                                          and 0 <= smoothing < 1):
            raise ValueError(f"Invalid grad_variance_smoothing: {smoothing!r}. Expected None or a number in [0, 1).")
        if group["weight_decay"] < 0:
            raise ValueError(f"Invalid weight_decay: {group['weight_decay']}")
        if group["lambda_pop"] < 0:
            raise ValueError(f"Invalid lambda_pop: {group['lambda_pop']}")
        if group["gate"] not in GATES:
            raise ValueError(f"Invalid gate: {group['gate']!r}. Expected one of {GATES}.")
        alpha = group["alpha"]
        if not (alpha in ("online", "finite") or (isinstance(alpha, (int, float)) and alpha >= 0)):
            raise ValueError(f"Invalid alpha: {alpha!r}. Expected 'online', 'finite' or a number >= 0.")
        if group["denominator"] not in ("adam", "centered"):
            raise ValueError(f"Unknown denominator: {group['denominator']!r}")
        warmup = group["centered_warmup"]
        if not isinstance(warmup, int) or isinstance(warmup, bool) or warmup < 0:
            raise ValueError("centered_warmup must be a non-negative integer")
        mars = group.get("mars")
        if mars is not None and mars["caution"] and not self.supports_caution:
            raise ValueError(f"{name} does not support mars caution: its update is not per coordinate.")

    # -- step -------------------------------------------------------------------

    @torch.no_grad()
    def step(
        self,
        closure: Optional[Any] = None,
        *,
        grad_variances: Optional[Mapping[Tensor, Tensor]] = None,
        denominator_variances: Optional[Mapping[Tensor, Tensor]] = None,
        batch_size: Optional[int] = None,
        dataset_size: Optional[int] = None,
    ) -> Optional[Any]:
        """Take one optimizer step.

        Args:
            closure: Re-evaluates the model and returns the loss.
            grad_variances: ``{param: variance of the minibatch mean gradient}`` (unbiased
                per-example variance / batch size), used by the gate in place of the
                internal ``s_hat`` this step, or folded into a moving average first when
                the group sets ``grad_variance_smoothing``. The internal statistics keep
                updating.
            denominator_variances: Same scale; replaces the centered denominator after
                its warmup. Only for groups with ``denominator="centered"``.
            batch_size, dataset_size: Per-step values for ``alpha="finite"``.

        Entries for tensors that are not parameters of this optimizer are ignored. Both
        mappings are validated before any parameter changes: an entry must match its
        parameter's shape, and its parameter must keep per-coordinate moments
        (``RotatedSNRAdamW`` and ``SpectralSNRMuon`` keep the moments of matrices in
        another basis, so their matrices reject external variances).
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._check_overrides(grad_variances, denominator_variances)

        stats = StatsCollector() if any(g["track_stats"] for g in self.param_groups) else None
        for group in self.param_groups:
            self._step_group(group, grad_variances, denominator_variances, batch_size, dataset_size,
                             stats if group["track_stats"] else None)
        self.last_stats = stats.finish(self.count_frozen()) if stats is not None else None
        return loss

    def _check_overrides(self, grad_variances: Optional[Mapping[Tensor, Tensor]],
                         denominator_variances: Optional[Mapping[Tensor, Tensor]]) -> None:
        if grad_variances is None and denominator_variances is None:
            return
        group_of = {p: g for g in self.param_groups for p in g["params"]}
        validity: dict[torch.device, list[Tensor]] = {}
        for name, variances in (("grad_variances", grad_variances),
                                ("denominator_variances", denominator_variances)):
            for p, variance in (variances or {}).items():
                group = group_of.get(p)
                if group is None:
                    continue
                if variance.shape != p.shape:
                    raise ValueError(f"{name} shape {tuple(variance.shape)} does not match {tuple(p.shape)}")
                geometry = self.geometry(p, group)
                if geometry.basis != "coordinate":
                    raise ValueError(
                        f"{name}: {type(self).__name__} keeps the moments of a {tuple(p.shape)} "
                        f"parameter in a {geometry.basis} basis, where a per-coordinate variance "
                        f"does not apply. Leave such parameters out."
                    )
                if name == "denominator_variances":
                    if group["denominator"] != "centered":
                        raise ValueError("denominator_variances applies only to groups with denominator='centered'")
                    validity.setdefault(variance.device, []).append(
                        (torch.isfinite(variance) & (variance >= 0)).all())
        if any(not torch.stack(checks).all() for checks in validity.values()):
            raise ValueError("denominator_variances must be finite and non-negative")

    def _step_group(self, group: MutableMapping[str, Any], grad_variances, denominator_variances,
                    batch_size, dataset_size, stats: Optional[StatsCollector]) -> None:
        sf = group_config(group, "schedule_free", ScheduleFreeConfig)
        if sf is not None and not group.get("train_mode", True):
            raise RuntimeError(f"{type(self).__name__}.step() called in eval mode. Call optimizer.train() first.")
        freeze = group_config(group, "freeze", FreezeConfig)
        alpha = resolve_alpha(
            group["alpha"],
            batch_size=batch_size if batch_size is not None else group.get("batch_size"),
            dataset_size=dataset_size if dataset_size is not None else group.get("dataset_size"),
        )
        adaptive = AdaptiveCollector.start(group, alpha)
        sf_lr = sf_c = 0.0
        if sf is not None and any(p.grad is not None for p in group["params"]):
            sf_lr, sf_c = schedule_free_advance(group, sf)
        ctx = dict(
            group=group, alpha=alpha, sf=sf, sf_lr=sf_lr, sf_c=sf_c, freeze=freeze, adaptive=adaptive,
            stats=stats, grokfast=group_config(group, "grokfast", GrokfastConfig),
            mars=group_config(group, "mars", MARSConfig),
            grad_variances=grad_variances, denominator_variances=denominator_variances,
        )
        for p in group["params"]:
            if p.grad is not None:
                self._step_param(p, **ctx)
        if adaptive is not None:
            adaptive.finish(group)
        if freeze is not None:
            recheck_frozen(group, self.state, freeze)

    def _step_param(self, p: Tensor, *, group, alpha, sf, sf_lr, sf_c, freeze, adaptive, stats, grokfast,
                    mars, grad_variances, denominator_variances) -> None:
        if p.grad.is_sparse:
            raise RuntimeError(f"{type(self).__name__} does not support sparse gradients.")
        geometry = self.geometry(p, group)
        centered = group["denominator"] == "centered"
        g = p.grad.detach()
        if group["maximize"]:
            g = -g
        if centered and g.dtype in _HALF:
            g = g.float()

        state = self.state[p]
        if "step" not in state:
            state["step"] = 0
            geometry.init_state(p, g, state, group)
            names = ("exp_avg",) + (("centered_mean", "centered_var") if centered else ("exp_avg_sq",))
            for name in names:
                state[name] = geometry.moment_buffer(p, g, group)
            # Factors only where the moments index the matrix's own entries.
            mode = group.get("gate_variance", "full") if geometry.basis == "coordinate" else "full"
            init_gate_variance(state, g, mode, lambda: geometry.moment_buffer(p, g, group))
        if sf is not None and "z" not in state:
            state["z"] = p.data.clone(memory_format=torch.preserve_format)

        if grokfast is not None:
            g = grokfast_filter(g, state, grokfast)
        g_raw = g
        state["step"] += 1
        t = state["step"]
        beta1, beta2 = group["betas"]
        if mars_applies(p, mars):
            g = mars_correct(g, state, mars, beta1)

        x, coords = geometry.to_coords(p, g, state, group)

        # Moments. The gate variance uses the previous first moment m_{t-1}.
        rho = group["rho"]
        m = state["exp_avg"]
        update_gate_variance_(state, x - m, rho)
        m.mul_(beta1).add_(x, alpha=1.0 - beta1)
        m_hat = m / (1.0 - beta1 ** t)
        if centered:
            denom_sq = centered_update_(x, state["centered_mean"], state["centered_var"], beta2, t,
                                        group["centered_warmup"])
            if t > group["centered_warmup"] and denominator_variances is not None and p in denominator_variances:
                denom_sq = denominator_variances[p].to(state["centered_var"])
        else:
            v = state["exp_avg_sq"]
            v.mul_(beta2).addcmul_(x, x, value=1.0 - beta2)
            denom_sq = v / (1.0 - beta2 ** t)
        s_hat = gate_variance(state) / (1.0 - rho ** t)

        external = grad_variances[p] if grad_variances is not None and p in grad_variances else None
        smoothing = group.get("grad_variance_smoothing")
        if smoothing is not None:
            # A moving average of the external estimates; the last average stands in on
            # steps that bring no new estimate for p.
            smoothed = state.get("smoothed_grad_var")
            if external is not None:
                if smoothed is None:
                    state["smoothed_grad_var"] = smoothed = external.to(m, copy=True)
                else:
                    smoothed.mul_(smoothing).add_(external.to(m), alpha=1.0 - smoothing)
            external = smoothed
        overridden = external is not None
        s_gate = external.to(s_hat) if overridden else s_hat
        gate_args = dict(gate=group["gate"], alpha=alpha, lambda_pop=group["lambda_pop"], gate_eps=group["gate_eps"])
        q = compute_gate(m_hat, s_gate, **gate_args)

        if freeze is not None:
            update_freeze_state(p, state, q, freeze)
        if adaptive is not None:
            internal = compute_gate(m_hat, s_hat, **gate_args) if overridden and adaptive.wants_internal_gate else None
            adaptive.observe(q, m_hat, s_gate, group["gate_eps"], internal)
        if stats is not None:
            stats.observe(q, s_gate, m_hat)

        u = geometry.direction(q, x if sf is not None else m_hat, denom_sq, group)
        if mars is not None and mars.caution and mars_applies(p, mars):
            u = u * caution_mask(m, g_raw)
        update = geometry.from_coords(p, u, coords)

        lr, wd = group["lr"], group["weight_decay"]
        if sf is not None:
            z = state["z"]
            if wd != 0:
                update = update + wd * (z if sf.weight_decay_at == "z" else p.data)
            schedule_free_update_(p, z, update, sf_lr, sf_c, sf.beta)
        else:
            if wd != 0:
                p.add_(p, alpha=-lr * wd)
            p.add_(update, alpha=-lr)

    # -- schedule-free modes ------------------------------------------------------

    @torch.no_grad()
    def train(self) -> None:
        """Schedule-free groups: put the training point ``y`` back in the parameters."""
        for group in self.param_groups:
            if group.get("schedule_free") is not None and not group.get("train_mode", True):
                schedule_free_swap(group, self.state, to_eval=False)

    @torch.no_grad()
    def eval(self) -> None:
        """Schedule-free groups: put the averaged iterate ``x`` in the parameters."""
        for group in self.param_groups:
            if group.get("schedule_free") is not None and group.get("train_mode", True):
                schedule_free_swap(group, self.state, to_eval=True)

    # -- inspection ------------------------------------------------------------------

    @property
    def linearization(self) -> str:
        """``update_linearization``, or ``"none"`` when a group uses MARS or schedule-free
        (their next update also depends on the previous gradient or iterate)."""
        if self.update_linearization == "diagonal" and any(
                g.get("mars") is not None or g.get("schedule_free") is not None for g in self.param_groups):
            return "none"
        return self.update_linearization

    def inspect(self, p: Tensor) -> Optional[Moments]:
        """The moments of ``p`` after its last step (None before its first step)."""
        return moments(self, p)

    @torch.no_grad()
    def gate_for(self, p: Tensor, variance: Optional[Tensor] = None, *,
                 gate: Optional[str] = None) -> Optional[Tensor]:
        """The gate of ``p``'s last step from the stored moments, in the moments' basis.

        Args:
            variance: A variance of the minibatch mean gradient to use instead of the
                stored ``s_hat`` (as ``step(grad_variances=...)`` would). Only for
                parameters whose moments are per coordinate.
            gate: Another gate type to evaluate instead of the group's.

        ``alpha="finite"`` resolves with the group's ``batch_size`` and ``dataset_size``.
        Returns None before ``p``'s first step.
        """
        view = self.inspect(p)
        if view is None:
            return None
        group = next(g for g in self.param_groups if any(q is p for q in g["params"]))
        s = view.s_hat
        if variance is not None:
            if view.basis != "coordinate":
                raise ValueError(f"gate_for: the moments of this {tuple(p.shape)} parameter live in a "
                                 f"{view.basis} basis, where a per-coordinate variance does not apply.")
            if variance.shape != p.shape:
                raise ValueError(f"variance shape {tuple(variance.shape)} does not match {tuple(p.shape)}")
            s = variance.to(s)
        alpha = resolve_alpha(group["alpha"], batch_size=group.get("batch_size"),
                              dataset_size=group.get("dataset_size"))
        return compute_gate(view.m_hat, s, gate=gate or group["gate"], alpha=alpha,
                            lambda_pop=group["lambda_pop"], gate_eps=group["gate_eps"])

    def count_frozen(self) -> tuple[int, int]:
        """``(parameters, elements)`` currently frozen by this optimizer."""
        n_params = n_elems = 0
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state.get(p)
                if st is not None and st.get("frozen", False):
                    n_params += 1
                    n_elems += p.numel()
        return n_params, n_elems

    def get_threshold_state(self) -> dict:
        """Live adaptive thresholds per group (see :mod:`snr_grad.adaptive`)."""
        return get_threshold_state(self)

    def reset_threshold_state(self) -> None:
        """Restore base thresholds and clear the adaptive controllers."""
        reset_threshold_state(self)

    # -- checkpoints --------------------------------------------------------------------

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load a checkpoint, keeping saved tensor dtypes and re-freezing frozen parameters.

        ``torch.optim.Optimizer`` casts floating state to the parameter dtype; the
        geometries keep fp32 statistics for half-precision parameters, so saved dtypes
        are restored.
        """
        super().load_state_dict(state_dict)
        for group in self.param_groups:
            # Checkpoints saved before weight_decay_at existed decayed at y; keep them so.
            sf = group.get("schedule_free")
            if sf is not None and "weight_decay_at" not in sf:
                group["schedule_free"] = {**sf, "weight_decay_at": "y"}
        for group, saved in zip(self.param_groups, state_dict["param_groups"]):
            for p, key in zip(group["params"], saved["params"]):
                st = self.state.get(p)
                if not st:
                    continue
                if st.get("frozen", False):
                    p.requires_grad_(False)
                for name, value in state_dict["state"].get(key, {}).items():
                    if isinstance(value, Tensor) and value.dtype != st[name].dtype:
                        st[name] = value.to(device=p.device, copy=True)
