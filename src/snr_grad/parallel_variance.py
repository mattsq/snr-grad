"""
Gate variance from gradients a training loop already computes.

A loop that accumulates gradients over ``K`` microbatches, or averages them over ``W``
data-parallel ranks, holds several independent estimates of the same mean gradient
before it averages them. Their spread estimates the variance of the averaged gradient,
which is what the SNR gate needs, without extra backward passes:

* :class:`GradientAccumulationVariance` reads ``.grad`` after each microbatch backward of
  an accumulation loop (one process).
* :class:`DataParallelVariance` is a ``DistributedDataParallel`` communication hook. It
  all-reduces each gradient bucket together with its elementwise square (twice the
  gradient communication) and keeps the variance across ranks.

Both return ``{param: s}`` on the scale of ``optimizer.step(grad_variances=...)``: the
variance of the gradient the optimizer steps with. ``K`` or ``W`` estimates make a noisy
variance, so pair them with the optimizer option ``grad_variance_smoothing`` (0.9 in
``benchmark_accumulation_variance.py``, where the raw per-step estimate made stationary
tasks 1-9% worse and the smoothed one tied the internal average on them while halving the
error on drifting and switching targets for ``SNRAdamW``).

Both see the gradients before ``GradScaler.unscale_``. With loss scaling, pass the scale
the backward used: ``variances(scale=scaler.get_scale())``, read before ``scaler.update()``.

The estimate assumes the microbatches (or the ranks' batches) are independent draws of
equal size. Correlated rows split across them (one document over several microbatches)
make it too small.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional

import torch
import torch.distributed as dist
from torch import Tensor

__all__ = ["GradientAccumulationVariance", "DataParallelVariance"]


class GradientAccumulationVariance:
    """Variance of an accumulated gradient from its microbatch contributions.

    Call :meth:`observe` after each microbatch's ``backward()`` in an accumulation loop
    that starts from cleared gradients, then :meth:`variances` before the optimizer
    step::

        tracker = GradientAccumulationVariance(model.parameters())
        optimizer.zero_grad(set_to_none=True)
        for chunk in microbatches:                      # K >= 2 chunks
            (loss_fn(model, chunk) / len(microbatches)).backward()
            tracker.observe()
        optimizer.step(grad_variances=tracker.variances())   # also resets the tracker

    Each microbatch adds an independent contribution ``d_k`` to ``.grad``. With ``K``
    contributions the accumulated gradient ``G = sum_k d_k`` has variance
    ``K * Var(d)``, estimated from the unbiased sample variance of the ``d_k``. The
    result is the same whether each microbatch loss is divided by ``K`` or not, because
    it is the variance of whatever ``.grad`` holds. The tracker keeps a running mean
    and sum of squared deviations (Welford) per parameter: two buffers the size of the
    parameter while accumulating, freed by :meth:`reset`.

    Not for a ``DistributedDataParallel`` model: its last backward all-reduces ``.grad``,
    so the last contribution is not local. Use :class:`DataParallelVariance` there.

    Args:
        params: Parameters to track. Those whose gradient stays ``None`` get no entry.
    """

    def __init__(self, params: Iterable[Tensor]) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.count = 0
        self._mean: dict[Tensor, Tensor] = {}
        self._m2: dict[Tensor, Tensor] = {}

    def reset(self) -> None:
        """Forget all contributions (call it if the gradients were cleared without a step)."""
        self.count = 0
        self._mean.clear()
        self._m2.clear()

    @torch.no_grad()
    def observe(self) -> None:
        """Record the contribution of the microbatch whose backward just finished."""
        k = self.count
        self.count += 1
        for p in self.params:
            mean = self._mean.get(p)
            if p.grad is None and mean is None:
                continue                        # no contribution so far
            if p.grad is not None and p.grad.is_sparse:
                raise RuntimeError("GradientAccumulationVariance does not support sparse gradients.")
            if mean is None:
                # Earlier microbatches contributed zero: a mean and squared deviation of 0.
                mean = self._mean[p] = torch.zeros_like(p.grad, dtype=torch.float32)
                self._m2[p] = torch.zeros_like(mean)
            total = p.grad.float() if p.grad is not None else torch.zeros_like(mean)
            contribution = total - mean * k     # mean * k is the gradient before this microbatch
            delta = contribution - mean
            mean.add_(delta, alpha=1.0 / self.count)
            self._m2[p].addcmul_(delta, contribution - mean)

    def variances(self, *, scale: float = 1.0, reset: bool = True) -> dict[Tensor, Tensor]:
        """``{param: variance of its accumulated .grad}``, in the gradient's dtype.

        Args:
            scale: The loss scale the backwards used, e.g. ``scaler.get_scale()`` of a
                ``torch.amp.GradScaler``. The variances are divided by ``scale**2`` so
                they match the unscaled gradient the optimizer steps with.
            reset: Reset the tracker (default).

        Needs at least two :meth:`observe` calls.
        """
        if not scale > 0:
            raise ValueError(f"scale must be positive, got {scale}.")
        if self.count < 2:
            raise RuntimeError(f"variances() needs at least 2 observed microbatches, got {self.count}.")
        factor = self.count / (self.count - 1) / float(scale) ** 2
        out = {p: (m2 * factor).to(p.grad.dtype if p.grad is not None else p.dtype)
               for p, m2 in self._m2.items()}
        if reset:
            self.reset()
        return out


class DataParallelVariance:
    """A ``DistributedDataParallel`` comm hook that also measures the variance across ranks.

    ::

        model = DistributedDataParallel(model)
        dp_variance = DataParallelVariance()
        dp_variance.attach(model)
        ...
        loss.backward()                                  # the hook runs here
        optimizer.step(grad_variances=dp_variance.variances())

    For each gradient bucket the hook all-reduces ``[g, g * g] / W`` in float32 in one
    call, writes the mean gradient back to the bucket (what the default hook does), and
    keeps ``(mean(g^2) - mean(g)^2) / (W - 1)`` per element: the unbiased variance of the
    rank gradients divided by ``W``, i.e. the variance of the averaged gradient. This
    doubles the gradient communication, in float32. Set ``enabled = False`` to fall back to
    a plain mean all-reduce on steps that do not need an estimate; with the optimizer's
    ``grad_variance_smoothing`` the last average keeps gating those steps.

    The one-pass formula loses precision when the variance is many orders of magnitude
    below the squared mean; it is clamped at zero. With gradient accumulation under
    ``no_sync()``, each rank's accumulated gradient is one draw, which is what the
    formula assumes.

    Args:
        process_group: The group to reduce over (default: the default group). It needs
            at least two ranks.
    """

    def __init__(self, process_group: Optional[Any] = None) -> None:
        self.process_group = process_group
        self.enabled = True
        self._variances: dict[Tensor, Tensor] = {}

    def attach(self, ddp_model: torch.nn.parallel.DistributedDataParallel) -> None:
        """Register the hook on ``ddp_model`` (a DDP model takes one comm hook)."""
        if dist.get_world_size(self.process_group) < 2:
            raise ValueError("DataParallelVariance needs at least two ranks.")
        ddp_model.register_comm_hook(None, self.hook)

    def hook(self, _state, bucket):
        """The comm hook (a ``dist.GradBucket`` in, a future of the reduced buffer out).

        Unannotated on purpose: DDP checks the annotations by value, and this module's
        postponed annotations would turn them into strings.
        """
        group = self.process_group
        world = dist.get_world_size(group)
        buffer = bucket.buffer()
        if not self.enabled:
            future = dist.all_reduce(buffer.div_(world), group=group, async_op=True).get_future()
            return future.then(lambda f: f.value()[0])
        n = buffer.numel()
        flat = buffer.float()
        packed = torch.cat([flat, flat * flat]).div_(world)
        params, grads = bucket.parameters(), bucket.gradients()

        def finish(future: torch.futures.Future) -> Tensor:
            reduced = future.value()[0]
            mean, mean_sq = reduced[:n], reduced[n:]
            variance = (mean_sq - mean * mean).clamp_min_(0.0).div_(world - 1)
            offset = 0
            for p, g in zip(params, grads):
                size = g.numel()
                self._variances[p] = variance[offset:offset + size].view_as(g).to(g.dtype)
                offset += size
            buffer.copy_(mean)
            return buffer

        return dist.all_reduce(packed, group=group, async_op=True).get_future().then(finish)

    def variances(self, *, scale: float = 1.0, clear: bool = True) -> dict[Tensor, Tensor]:
        """``{param: variance of its averaged .grad}`` from the last backward.

        Args:
            scale: The loss scale the backward used, e.g. ``scaler.get_scale()`` of a
                ``torch.amp.GradScaler``; the variances are divided by ``scale**2``.
            clear: Forget the stored variances (default).
        """
        if not scale > 0:
            raise ValueError(f"scale must be positive, got {scale}.")
        out = dict(self._variances)
        if scale != 1.0:
            out = {p: v / float(scale) ** 2 for p, v in out.items()}
        if clear:
            self._variances.clear()
        return out
