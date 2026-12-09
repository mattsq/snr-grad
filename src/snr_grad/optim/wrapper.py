"""
A base class for optimizers that add work around another optimizer's step.

:class:`OptimizerWrapper` delegates to its ``base`` optimizer and provides, once, what
every such wrapper needs: closure handling, ``zero_grad``, ``param_groups`` / ``state``,
checkpoints and attribute forwarding. Subclasses add :meth:`~OptimizerWrapper.before_step`
and :meth:`~OptimizerWrapper.after_step`. :class:`snr_grad.DoPr` and
:class:`snr_grad.GuardedOptimizer` are wrappers; they compose, e.g.
``GuardedOptimizer(DoPr(SNRAdamW(...), model))``.

A wrapper is **not** a ``torch.optim.Optimizer``, so stock learning-rate schedulers
refuse it: attach them to the base optimizer. ``param_groups`` is the base's, so the
scheduler still drives the learning rate the wrapper uses.
"""

from __future__ import annotations

from typing import Any, ClassVar, Optional

import torch


class OptimizerWrapper:
    """Runs :meth:`before_step`, ``base.step()``, then :meth:`after_step`; delegates the rest.

    A ``closure`` is evaluated by the wrapper, once and with grad enabled, before
    :meth:`before_step`; the base is then stepped without it, so that the wrapper's own
    work sees (and may change) the gradients the base consumes. Optimizers that need
    several closure evaluations per step (``torch.optim.LBFGS``) are therefore not
    supported.

    ``state_dict()`` returns ``{"base": base.state_dict()}``, plus
    ``{state_key: extra_state()}`` when the subclass sets :attr:`state_key`.
    """

    #: Key of the wrapper's own state in :meth:`state_dict` (None: it keeps none).
    state_key: ClassVar[Optional[str]] = None

    def __init__(self, base: Any) -> None:
        self.base = base

    # -- hooks for subclasses -----------------------------------------------------

    def before_step(self) -> None:
        """Work before the base step (gradients are populated)."""

    def after_step(self) -> None:
        """Work after the base step."""

    def extra_state(self) -> dict[str, Any]:
        """The wrapper's own state, saved under :attr:`state_key`."""
        return {}

    def load_extra_state(self, state: dict[str, Any]) -> None:
        """Restore what :meth:`extra_state` returned."""

    # -- the optimizer interface --------------------------------------------------

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        """Evaluate ``closure`` (if any), run the wrapper's work around one base step.

        Returns the closure's loss, or without a closure whatever the base step returns.
        """
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self.before_step()
        result = self.base.step()
        self.after_step()
        return loss if closure is not None else result

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.base.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict[str, Any]:
        out = {"base": self.base.state_dict()}
        if self.state_key is not None:
            out[self.state_key] = self.extra_state()
        return out

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.base.load_state_dict(state["base"])
        if self.state_key is not None:
            self.load_extra_state(state[self.state_key])

    @property
    def param_groups(self) -> Any:
        return self.base.param_groups

    @property
    def state(self) -> Any:
        return self.base.state

    def __getattr__(self, name: str) -> Any:
        # Only reached when normal lookup fails; delegate to the base optimizer.
        # During copy/deepcopy/unpickle ``base`` may not be set yet: raise
        # AttributeError (not KeyError) so those protocols work.
        try:
            base = self.__dict__["base"]
        except KeyError:
            raise AttributeError(name) from None
        return getattr(base, name)


def unwrap(optimizer: Any) -> Any:
    """The innermost optimizer under any :class:`OptimizerWrapper` layers."""
    while isinstance(optimizer, OptimizerWrapper):
        optimizer = optimizer.base
    return optimizer
