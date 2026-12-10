"""Gate variance from accumulation and data-parallel gradients, and its smoothing."""

from __future__ import annotations

import copy
import io
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from snr_grad import (
    DataParallelVariance,
    GradientAccumulationVariance,
    SNRAdamW,
    SNRMuon,
    backward_with_microbatch_variance,
)


def _model() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(6, 5), nn.Tanh(), nn.Linear(5, 2))


def _data(seed: int, n: int = 12) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(n, 6, generator=gen), torch.randn(n, 2, generator=gen)


def _loss(model, batch):
    return ((model(batch[0]) - batch[1]) ** 2).mean()


# ---------------------------------------------------------------------------
# GradientAccumulationVariance
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k", [2, 3, 4])
def test_accumulation_matches_split_batch_estimator(k):
    x, y = _data(1)
    reference = _model()
    _, expected = backward_with_microbatch_variance(reference, _loss, (x, y), num_splits=k)

    model = _model()
    tracker = GradientAccumulationVariance(model.parameters())
    for xs, ys in zip(x.chunk(k), y.chunk(k)):
        (_loss(model, (xs, ys)) / k).backward()
        tracker.observe()
    got = tracker.variances()
    for p, q in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(p.grad, q.grad)
        torch.testing.assert_close(got[p], expected[q], rtol=1e-4, atol=1e-7)
    assert tracker.count == 0


def test_accumulation_is_the_variance_of_whatever_grad_holds():
    """Without dividing the losses by K, .grad is K times larger and its variance K^2 times."""
    x, y = _data(2)
    results = []
    for scale in (1.0 / 4, 1.0):
        model = _model()
        tracker = GradientAccumulationVariance(model.parameters())
        for xs, ys in zip(x.chunk(4), y.chunk(4)):
            (_loss(model, (xs, ys)) * scale).backward()
            tracker.observe()
        results.append((model, tracker.variances()))
    (small, v_small), (large, v_large) = results
    for p, q in zip(small.parameters(), large.parameters()):
        torch.testing.assert_close(v_large[q], 16 * v_small[p], rtol=1e-4, atol=1e-8)


def test_accumulation_scale_undoes_loss_scaling():
    x, y = _data(3)
    results = []
    for loss_scale in (1.0, 1024.0):
        model = _model()
        tracker = GradientAccumulationVariance(model.parameters())
        for xs, ys in zip(x.chunk(4), y.chunk(4)):
            (_loss(model, (xs, ys)) / 4 * loss_scale).backward()
            tracker.observe()
        results.append(tracker.variances(scale=loss_scale))
    for a, b in zip(results[0].values(), results[1].values()):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-10)
    with pytest.raises(ValueError, match="scale"):
        tracker.variances(scale=0.0)


def test_accumulation_parameter_missing_from_early_microbatches():
    """A parameter first reached by a later microbatch had zero contributions before it."""
    a, b = nn.Parameter(torch.ones(3)), nn.Parameter(torch.ones(3))
    tracker = GradientAccumulationVariance([a, b])
    contributions = [torch.tensor([1.0, 2.0, 3.0]), torch.tensor([3.0, 0.0, -1.0]), torch.tensor([2.0, 2.0, 2.0])]
    for i, c in enumerate(contributions):
        (a * c).sum().backward()
        if i == 2:
            (b * c).sum().backward()
        tracker.observe()
    got = tracker.variances()
    stacked = torch.stack(contributions)
    torch.testing.assert_close(got[a], 3 * stacked.var(0))
    b_stacked = torch.stack([torch.zeros(3), torch.zeros(3), contributions[2]])
    torch.testing.assert_close(got[b], 3 * b_stacked.var(0))


def test_accumulation_needs_two_microbatches_and_skips_unused():
    a, unused = nn.Parameter(torch.ones(2)), nn.Parameter(torch.ones(2))
    tracker = GradientAccumulationVariance([a, unused])
    with pytest.raises(RuntimeError, match="at least 2"):
        tracker.variances()
    a.sum().backward()
    tracker.observe()
    with pytest.raises(RuntimeError, match="at least 2"):
        tracker.variances()
    (2 * a).sum().backward()
    tracker.observe()
    got = tracker.variances(reset=False)
    assert set(got) == {a} and tracker.count == 2
    tracker.reset()
    assert tracker.count == 0


# ---------------------------------------------------------------------------
# grad_variance_smoothing
# ---------------------------------------------------------------------------

def _steps(opt_kwargs, variances_per_step, cls=SNRAdamW):
    model = _model()
    opt = cls(model.parameters(), lr=1e-2, **opt_kwargs)
    for t, make in enumerate(variances_per_step):
        x, y = _data(10 + t, 8)
        opt.zero_grad()
        _loss(model, (x, y)).backward()
        opt.step(grad_variances=make(model) if make is not None else None)
    return model, opt


def _const(value):
    return lambda model: {p: torch.full_like(p, value) for p in model.parameters()}


@pytest.mark.parametrize("cls", [SNRAdamW, SNRMuon])
def test_smoothing_zero_matches_raw_override(cls):
    schedule = [_const(v) for v in (0.1, 0.5, 0.2, 1.0)]
    raw, _ = _steps({}, schedule, cls)
    smoothed, opt = _steps(dict(grad_variance_smoothing=0.0), schedule, cls)
    for p, q in zip(raw.parameters(), smoothed.parameters()):
        torch.testing.assert_close(p, q)
    assert all("smoothed_grad_var" in opt.state[p] for p in smoothed.parameters())


def test_smoothing_averages_and_holds_between_estimates():
    _, opt = _steps(dict(grad_variance_smoothing=0.5), [_const(1.0), _const(3.0), None, _const(5.0)])
    p = next(iter(opt.state))
    # 1 -> 0.5 * 1 + 0.5 * 3 = 2 -> (held) -> 0.5 * 2 + 0.5 * 5 = 3.5
    torch.testing.assert_close(opt.state[p]["smoothed_grad_var"], torch.full_like(p, 3.5))

    # A held average gates exactly like passing it again.
    held, _ = _steps(dict(grad_variance_smoothing=0.0), [_const(2.0), None, None])
    explicit, _ = _steps({}, [_const(2.0), _const(2.0), _const(2.0)])
    for a, b in zip(held.parameters(), explicit.parameters()):
        torch.testing.assert_close(a, b)


def test_smoothing_without_estimates_is_the_internal_gate():
    plain, _ = _steps({}, [None] * 4)
    smoothed, opt = _steps(dict(grad_variance_smoothing=0.9), [None] * 4)
    for p, q in zip(plain.parameters(), smoothed.parameters()):
        torch.testing.assert_close(p, q)
    assert not any("smoothed_grad_var" in s for s in opt.state.values())


@pytest.mark.parametrize("bad", [-0.1, 1.0, "0.9", True])
def test_smoothing_validation(bad):
    with pytest.raises(ValueError, match="grad_variance_smoothing"):
        SNRAdamW(_model().parameters(), grad_variance_smoothing=bad)


def test_smoothing_checkpoint_roundtrip_and_old_checkpoints():
    schedule = [_const(v) for v in (0.1, 0.5, 0.2)]
    model, opt = _steps(dict(grad_variance_smoothing=0.9), schedule)
    buffer = io.BytesIO()
    torch.save(opt.state_dict(), buffer)
    buffer.seek(0)
    restored = SNRAdamW(model.parameters(), lr=1e-2, grad_variance_smoothing=0.9)
    restored.load_state_dict(torch.load(buffer, weights_only=True))
    for p in model.parameters():
        torch.testing.assert_close(restored.state[p]["smoothed_grad_var"], opt.state[p]["smoothed_grad_var"])

    # A checkpoint from before the option: its groups lack the key and step as before.
    old = copy.deepcopy(SNRAdamW(model.parameters(), lr=1e-2).state_dict())
    for group in old["param_groups"]:
        del group["grad_variance_smoothing"]
    fresh = SNRAdamW(model.parameters(), lr=1e-2)
    fresh.load_state_dict(old)
    _loss(model, _data(3, 8)).backward()
    fresh.step(grad_variances=_const(0.3)(model))


# ---------------------------------------------------------------------------
# DataParallelVariance (gloo, CPU processes)
# ---------------------------------------------------------------------------

def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _ddp_worker(rank: int, world: int, port: int, bucket_cap_mb: float) -> None:
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        torch.manual_seed(0)
        local = nn.Sequential(nn.Linear(6, 40), nn.Tanh(), nn.Linear(40, 2))
        reference = copy.deepcopy(local)
        ddp = nn.parallel.DistributedDataParallel(local, bucket_cap_mb=bucket_cap_mb)
        tracker = DataParallelVariance()
        tracker.attach(ddp)

        # Every rank computes every rank's gradient without communication: the reference.
        per_rank = []
        for r in range(world):
            reference.zero_grad()
            _loss(reference, _data(100 + r)).backward()
            per_rank.append([p.grad.clone() for p in reference.parameters()])

        for step in range(2):
            ddp.zero_grad()
            tracker.enabled = step == 0
            _loss(ddp, _data(100 + rank)).backward()
            got = tracker.variances()
            for i, p in enumerate(ddp.module.parameters()):
                grads = torch.stack([g[i] for g in per_rank])
                torch.testing.assert_close(p.grad, grads.mean(0), rtol=1e-5, atol=1e-6)
                if step == 0:
                    torch.testing.assert_close(got[p], grads.var(0) / world, rtol=1e-3, atol=1e-7)
            assert len(got) == (4 if step == 0 else 0)

        # A scaled loss (as under GradScaler) with scale= gives the same variances.
        tracker.enabled = True
        ddp.zero_grad()
        (_loss(ddp, _data(100 + rank)) * 256.0).backward()
        scaled = tracker.variances(scale=256.0)
        for i, p in enumerate(ddp.module.parameters()):
            grads = torch.stack([g[i] for g in per_rank])
            torch.testing.assert_close(scaled[p], grads.var(0) / world, rtol=1e-3, atol=1e-7)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world,bucket_cap_mb", [(2, 25.0), (3, 0.0005)])
def test_data_parallel_variance_matches_per_rank_gradients(world, bucket_cap_mb):
    """One bucket, and tiny buckets that split the parameters across several."""
    mp.spawn(_ddp_worker, args=(world, _free_port(), bucket_cap_mb), nprocs=world, join=True)
