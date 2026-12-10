"""Tests for the optimizer wrapper base class shared by DoPr and GuardedOptimizer."""

import copy

import pytest
import torch
import torch.nn as nn

from snr_grad import DoPr, GuardedOptimizer, MemoryGuardConfig, ScheduleFreeConfig, SNRAdamW
from snr_grad.optim.moments import moments
from snr_grad.optim.wrapper import OptimizerWrapper, unwrap


def _model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(4, 3), nn.Tanh(), nn.Linear(3, 1))


def _loss(model):
    x = torch.linspace(-1, 1, 20).reshape(5, 4)
    return model(x).square().mean()


class Recorder(OptimizerWrapper):
    state_key = "recorder"

    def __init__(self, base):
        super().__init__(base)
        self.events = []
        self.count = 0

    def before_step(self):
        self.events.append(("before", [p.grad is not None for g in self.param_groups for p in g["params"]]))

    def after_step(self):
        self.count += 1
        self.events.append(("after", self.count))

    def extra_state(self):
        return {"count": self.count}

    def load_extra_state(self, state):
        self.count = state["count"]


def test_closure_runs_once_before_the_wrapper_work():
    model = _model()
    opt = Recorder(SNRAdamW(model.parameters(), lr=0.01))
    calls = []

    def closure():
        calls.append(1)
        opt.zero_grad()
        loss = _loss(model)
        loss.backward()
        return loss

    loss = opt.step(closure)
    assert len(calls) == 1 and isinstance(loss, torch.Tensor)
    assert opt.events == [("before", [True] * 4), ("after", 1)]


def test_state_dict_bundles_base_and_extra_state():
    model = _model()
    opt = Recorder(SNRAdamW(model.parameters(), lr=0.01))
    _loss(model).backward()
    opt.step()
    sd = copy.deepcopy(opt.state_dict())
    assert set(sd) == {"base", "recorder"} and sd["recorder"] == {"count": 1}
    other = Recorder(SNRAdamW(_model().parameters(), lr=0.01))
    other.load_state_dict(sd)
    assert other.count == 1
    assert other.base.state_dict()["state"].keys() == sd["base"]["state"].keys()


def test_wrappers_compose_and_unwrap():
    model = _model()
    base = SNRAdamW(model.parameters(), lr=0.01, track_stats=True)
    opt = GuardedOptimizer(DoPr(base, model), MemoryGuardConfig(limit=2.0))
    assert unwrap(opt) is base and unwrap(base) is base
    assert opt.param_groups is base.param_groups and opt.state is base.state
    _loss(model).backward()
    opt.step()
    assert opt.last_stats is base.last_stats is not None      # forwarded attribute
    assert moments(opt, next(model.parameters())) is not None  # the view unwraps too
    sd = opt.state_dict()
    assert set(sd) == {"base"} and set(sd["base"]) == {"base", "ap"}
    opt.base.remove_hooks()


def test_forwarding_reaches_schedule_free_modes():
    model = _model()
    opt = GuardedOptimizer(SNRAdamW(model.parameters(), lr=0.01, schedule_free=ScheduleFreeConfig()))
    _loss(model).backward()
    opt.step()
    opt.eval()
    assert opt.param_groups[0]["train_mode"] is False
    opt.train()
    assert opt.param_groups[0]["train_mode"] is True


def test_missing_attribute_raises_attribute_error():
    opt = GuardedOptimizer(SNRAdamW(_model().parameters()))
    with pytest.raises(AttributeError):
        opt.not_an_attribute
    clone = copy.copy(opt)
    assert clone.base is opt.base
