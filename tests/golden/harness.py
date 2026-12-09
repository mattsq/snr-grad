"""Deterministic optimizer trajectories for the golden-trajectory tests.

Every case steps an optimizer on four float64 parameters (two matrices of different
aspect ratio, a vector and a 3-D tensor) with synthetic gradients ``mu + noise``
drawn from a private generator. The mean changes sign for half the coordinates at
step 25, so adaptive thresholds see a regime shift. Gradients are withheld from
frozen parameters (``requires_grad=False``) and from parameter 1 at step 10.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import torch

SHAPES = [(5, 4), (3, 6), (4,), (2, 3, 2)]
STEPS = 40
RECORD_EVERY = 5


@dataclass
class Case:
    name: str
    build: Callable[[list], Any]
    grad_variances: bool = False
    denominator_variances: bool = False
    step_batch_size: bool = False
    schedule_free: bool = False
    extra: dict = field(default_factory=dict)


def make_params(seed: int = 0) -> list[torch.nn.Parameter]:
    gen = torch.Generator().manual_seed(seed)
    return [torch.nn.Parameter(torch.randn(*s, generator=gen, dtype=torch.float64)) for s in SHAPES]


def _gradient_model(seed: int):
    gen = torch.Generator().manual_seed(seed)
    means = []
    for s in SHAPES:
        mu = 2.0 * torch.rand(*s, generator=gen, dtype=torch.float64) - 1.0
        mask = torch.rand(*s, generator=gen) < 0.5
        means.append(torch.where(mask, 2.0 * mu, 0.05 * mu))
    flips = [torch.rand(*s, generator=gen) < 0.5 for s in SHAPES]
    return gen, means, flips


def run_case(case: Case, seed: int = 0) -> dict[str, Any]:
    params = make_params(seed)
    opt = case.build(params)
    gen, means, flips = _gradient_model(seed + 1)
    trace = {i: [] for i in range(len(params))}
    frozen_trace = []
    for t in range(1, STEPS + 1):
        for i, (p, mu, flip) in enumerate(zip(params, means, flips)):
            mean = torch.where(flip, -mu, mu) if t >= 25 else mu
            g = mean + torch.randn(p.shape, generator=gen, dtype=torch.float64)
            p.grad = g if (p.requires_grad and not (i == 1 and t == 10)) else None
        kwargs: dict[str, Any] = {}
        if case.grad_variances and t % 3 == 0:
            kwargs["grad_variances"] = {
                p: 0.05 + torch.rand(p.shape, generator=gen, dtype=torch.float64) for p in params[:3]
            }
        if case.denominator_variances and t % 2 == 0:
            kwargs["denominator_variances"] = {
                p: 0.1 + torch.rand(p.shape, generator=gen, dtype=torch.float64) for p in params[1:]
            }
        if case.step_batch_size:
            kwargs["batch_size"] = 30 + t % 4
        opt.step(**kwargs)
        if t % RECORD_EVERY == 0:
            for i, p in enumerate(params):
                trace[i].append(p.detach().clone())
            frozen_trace.append([not p.requires_grad for p in params])
    out: dict[str, Any] = {"params": [torch.stack(trace[i]) for i in range(len(params))]}
    if case.schedule_free:
        opt.eval()
        out["eval_params"] = [p.detach().clone() for p in params]
        opt.train()
        out["train_params"] = [p.detach().clone() for p in params]
    stats = getattr(opt, "last_stats", None)
    if stats is not None:
        out["stats"] = {k: float(v) for k, v in vars(stats).items()}
    if any(any(row) for row in frozen_trace):
        out["frozen"] = frozen_trace
    out["thresholds"] = [
        (float(g["lambda_pop"]), g["alpha"] if isinstance(g["alpha"], str) else float(g["alpha"]))
        for g in opt.param_groups
    ]
    return out


def compare(expected: dict, actual: dict, rtol: float, atol: float) -> None:
    assert expected.keys() == actual.keys(), (expected.keys(), actual.keys())
    for key in ("params", "eval_params", "train_params"):
        if key in expected:
            for e, a in zip(expected[key], actual[key]):
                torch.testing.assert_close(a, e, rtol=rtol, atol=atol)
    if "stats" in expected:
        assert expected["stats"].keys() <= actual["stats"].keys()
        for k, v in expected["stats"].items():
            assert abs(actual["stats"][k] - v) <= atol + rtol * abs(v), (k, v, actual["stats"][k])
    for key in ("frozen", "thresholds"):
        if key in expected:
            assert len(expected[key]) == len(actual[key])
            for e, a in zip(expected[key], actual[key]):
                if key == "frozen":
                    assert e == a, (key, expected[key], actual[key])
                elif isinstance(e, (list, tuple)):
                    for x, y in zip(e, a):
                        assert x == y if isinstance(x, (str, int)) else abs(x - y) <= atol + rtol * abs(x), (key, e, a)
                else:
                    assert e == a, (key, e, a)
