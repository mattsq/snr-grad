"""Every option on every optimizer class.

The five public classes share one step (``snr_grad.optim.base``), so every option should
work on every class. These tests run each option on each class, check the options that
have an exact equivalent (``maximize``, ``alpha="finite"``, Grokfast and MARS at zero
strength), and resume from checkpoints in float32 and bfloat16 through
``torch.load(..., weights_only=True)``.
"""

from __future__ import annotations

import copy
import io

import pytest
import torch
from torch import nn

from snr_grad import (
    AdaptiveThresholdConfig,
    FreezeConfig,
    GateStats,
    GrokfastConfig,
    MARSConfig,
    MARSSNRAdamW,
    RotatedSNRAdamW,
    ScheduleFreeConfig,
    SNRAdamW,
    SNRMuon,
    SpectralSNRMuon,
)

CLASSES = [SNRAdamW, MARSSNRAdamW, SNRMuon, RotatedSNRAdamW, SpectralSNRMuon]
MATRIX_CLASSES = [SNRMuon, RotatedSNRAdamW, SpectralSNRMuon]
ids = lambda cls: cls.__name__  # noqa: E731


def _model(dtype: torch.dtype = torch.float32) -> nn.Module:
    """Two weight matrices (matrix geometry) and two biases (coordinate geometry)."""
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(6, 5), nn.Tanh(), nn.Linear(5, 2)).to(dtype)


def _batch(t: int, dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(1000 + t)
    return torch.randn(8, 6, generator=gen).to(dtype), torch.randn(8, 2, generator=gen).to(dtype)


def _train(model: nn.Module, opt, steps: int, *, start: int = 0, sign: float = 1.0) -> None:
    """``steps`` steps on fixed batches; a step whose parameters are all frozen gets no gradient."""
    dtype = next(model.parameters()).dtype
    for t in range(start, start + steps):
        x, y = _batch(t, dtype)
        opt.zero_grad()
        loss = sign * ((model(x) - y) ** 2).mean()
        if loss.requires_grad:
            loss.backward()
        opt.step()


def _params(model: nn.Module) -> list[torch.Tensor]:
    return [p.detach().clone() for p in model.parameters()]


def _same(a: list[torch.Tensor], b: list[torch.Tensor]) -> bool:
    return all(torch.equal(x, y) for x, y in zip(a, b))


def _run(cls, steps: int = 12, *, sign: float = 1.0, **kwargs) -> list[torch.Tensor]:
    model = _model()
    _train(model, cls(model.parameters(), lr=1e-2, **kwargs), steps, sign=sign)
    return _params(model)


# Each option, with the state key it adds to a weight matrix (None: no new key).
OPTIONS = {
    "centered": (dict(denominator="centered", centered_warmup=3), "centered_var"),
    "freeze": (dict(freeze=FreezeConfig(threshold=0.01, patience=2, recheck_interval=5)), "gate_ema"),
    "adaptive": (dict(adaptive_threshold=AdaptiveThresholdConfig(
        mode="target_mean_gate", update_interval=2, warmup_steps=2)), None),
    "track_stats": (dict(track_stats=True), None),
    "finite_alpha": (dict(alpha="finite", batch_size=8, dataset_size=64), None),
    "maximize": (dict(maximize=True), None),
    "grokfast": (dict(grokfast=GrokfastConfig()), "g_slow"),
    "mars": (dict(mars=MARSConfig()), "last_grad"),
    "schedule_free": (dict(schedule_free=ScheduleFreeConfig()), "z"),
    "all": (dict(schedule_free=ScheduleFreeConfig(warmup_steps=2), grokfast=GrokfastConfig(),
                 mars=MARSConfig(apply_to_1d=True), denominator="centered", centered_warmup=2,
                 freeze=FreezeConfig(threshold=0.01, patience=2, recheck_interval=5),
                 adaptive_threshold=AdaptiveThresholdConfig(
                     mode="target_mean_gate", update_interval=2, warmup_steps=2),
                 alpha="finite", batch_size=8, dataset_size=64, track_stats=True), "z"),
}


# ---------------------------------------------------------------------------
# Every option runs on every class
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("option", list(OPTIONS))
@pytest.mark.parametrize("cls", CLASSES, ids=ids)
def test_every_option_runs_on_every_class(cls, option):
    kwargs, key = OPTIONS[option]
    model = _model()
    before = _params(model)
    opt = cls(model.parameters(), lr=1e-2, **kwargs)
    _train(model, opt, 12)
    after = _params(model)
    assert all(torch.isfinite(p).all() for p in after)
    assert all(not torch.equal(a, b) for a, b in zip(before, after))
    if key is not None:
        assert key in opt.state[model[0].weight]


@pytest.mark.parametrize("cls", MATRIX_CLASSES, ids=ids)
def test_matrix_classes_reject_caution(cls):
    with pytest.raises(ValueError, match="caution"):
        cls(_model().parameters(), mars=MARSConfig(caution=True))


@pytest.mark.parametrize("cls", [SNRAdamW, MARSSNRAdamW], ids=ids)
def test_coordinate_classes_accept_caution(cls):
    after = _run(cls, mars=MARSConfig(caution=True, apply_to_1d=True))
    assert all(torch.isfinite(p).all() for p in after)


# ---------------------------------------------------------------------------
# Options with an exact equivalent
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cls", CLASSES, ids=ids)
def test_maximize_equals_minimizing_the_negated_loss(cls):
    assert _same(_run(cls, sign=-1.0, maximize=True), _run(cls))
    assert not _same(_run(cls, maximize=True), _run(cls))


@pytest.mark.parametrize("cls", CLASSES, ids=ids)
def test_finite_alpha_equals_its_value(cls):
    finite = _run(cls, alpha="finite", batch_size=8, dataset_size=64)
    assert _same(finite, _run(cls, alpha=8 / 56))
    assert not _same(finite, _run(cls, alpha="online"))


@pytest.mark.parametrize("cls", [c for c in CLASSES if c is not MARSSNRAdamW], ids=ids)
def test_grokfast_and_mars_compose(cls):
    """At zero strength either one drops out of the combination exactly.

    ``MARSSNRAdamW`` is left out: it is ``SNRAdamW`` with MARS always on, so it has no
    run without MARS to compare with.
    """
    grokfast = GrokfastConfig(alpha=0.9, lamb=2.0)
    mars = MARSConfig(gamma=0.5, clip=None, apply_to_1d=True)
    both = _run(cls, grokfast=grokfast, mars=mars)
    assert _same(_run(cls, grokfast=grokfast, mars=MARSConfig(gamma=0.0, clip=None)), _run(cls, grokfast=grokfast))
    assert _same(_run(cls, grokfast=GrokfastConfig(lamb=0.0), mars=mars), _run(cls, mars=mars))
    assert not _same(both, _run(cls, grokfast=grokfast))
    assert not _same(both, _run(cls, mars=mars))


@pytest.mark.parametrize("cls", CLASSES, ids=ids)
def test_centered_denominator_changes_the_update_after_warmup(cls):
    centered = _run(cls, 12, denominator="centered", centered_warmup=3)
    assert not _same(centered, _run(cls, 12))


# ---------------------------------------------------------------------------
# Observers: freezing, adaptive thresholds, statistics
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cls", CLASSES, ids=ids)
def test_freeze_freezes_every_parameter_and_rechecks(cls):
    model = _model()
    params = list(model.parameters())
    # A gate is always below 1, so threshold 1 freezes every parameter after `patience` steps.
    opt = cls(params, lr=1e-2, freeze=FreezeConfig(threshold=1.0, patience=2, recheck_interval=5, beta=0.0))
    _train(model, opt, 2)
    assert opt.count_frozen() == (len(params), sum(p.numel() for p in params))
    assert not any(p.requires_grad for p in params)
    frozen = _params(model)
    _train(model, opt, 2, start=2)          # no gradients: nothing moves
    assert _same(_params(model), frozen)
    _train(model, opt, 1, start=4)          # fifth step: recheck re-enables them
    assert all(p.requires_grad for p in params)
    assert opt.count_frozen() == (0, 0)


@pytest.mark.parametrize("cls", CLASSES, ids=ids)
def test_adaptive_threshold_moves_lambda_pop(cls):
    model = _model()
    cfg = AdaptiveThresholdConfig(mode="target_mean_gate", target_mean_gate=0.95,
                                  update_interval=2, warmup_steps=2, adaptation_lr=0.5)
    opt = cls(model.parameters(), lr=1e-2, adaptive_threshold=cfg)
    _train(model, opt, 12)
    state = opt.get_threshold_state()["group_0"]
    assert state["step"] == 12
    assert state["ema_mean_gate"] is not None
    assert state["lambda_pop"] != 1.0


@pytest.mark.parametrize("cls", CLASSES, ids=ids)
def test_track_stats_reports_every_parameter(cls):
    model = _model()
    opt = cls(model.parameters(), lr=1e-2, track_stats=True)
    _train(model, opt, 3)
    stats = opt.last_stats
    assert isinstance(stats, GateStats)
    assert stats.parameters_seen == 4
    assert 0.0 <= stats.min_gate <= stats.mean_gate <= stats.max_gate <= 1.0


# ---------------------------------------------------------------------------
# train() and eval()
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cls", CLASSES, ids=ids)
def test_schedule_free_eval_and_train_round_trip_with_every_option(cls):
    kwargs, _ = OPTIONS["all"]
    model = _model()
    opt = cls(model.parameters(), lr=1e-2, **kwargs)
    _train(model, opt, 6)
    y = _params(model)
    opt.eval()
    x = _params(model)
    assert not _same(x, y)
    with pytest.raises(RuntimeError, match="eval mode"):
        _train(model, opt, 1, start=6)
    opt.train()
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(_params(model), y))


@pytest.mark.parametrize("cls", CLASSES, ids=ids)
def test_train_and_eval_do_nothing_without_schedule_free(cls):
    model, reference = _model(), _model()
    opt = cls(model.parameters(), lr=1e-2)
    ref_opt = cls(reference.parameters(), lr=1e-2)
    _train(model, opt, 3)
    _train(reference, ref_opt, 3)
    before = _params(model)
    opt.eval()
    assert _same(_params(model), before)
    _train(model, opt, 2, start=3)          # stepping in eval mode is allowed
    opt.train()
    _train(reference, ref_opt, 2, start=3)
    assert _same(_params(model), _params(reference))


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------

CHECKPOINT_OPTIONS = {
    "plain": {},
    "centered": dict(denominator="centered", centered_warmup=2),
    "schedule_free": dict(schedule_free=ScheduleFreeConfig(warmup_steps=2), grokfast=GrokfastConfig(),
                          mars=MARSConfig(apply_to_1d=True)),
    "observers": dict(freeze=FreezeConfig(threshold=0.01, patience=2, recheck_interval=3),
                      adaptive_threshold=AdaptiveThresholdConfig(
                          mode="target_mean_gate", update_interval=2, warmup_steps=1),
                      track_stats=True),
}


def _round_trip(state_dict: dict) -> dict:
    buffer = io.BytesIO()
    torch.save(state_dict, buffer)
    buffer.seek(0)
    return torch.load(buffer, weights_only=True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["float32", "bfloat16"])
@pytest.mark.parametrize("option", list(CHECKPOINT_OPTIONS))
@pytest.mark.parametrize("cls", CLASSES, ids=ids)
def test_resume_from_weights_only_checkpoint_matches_uninterrupted_run(cls, option, dtype):
    kwargs = CHECKPOINT_OPTIONS[option]
    model = _model(dtype)
    opt = cls(model.parameters(), lr=1e-2, **kwargs)
    _train(model, opt, 4)

    resumed = copy.deepcopy(model)
    resumed_opt = cls(resumed.parameters(), lr=1e-2, **kwargs)
    resumed_opt.load_state_dict(_round_trip(opt.state_dict()))

    for p, q in zip(model.parameters(), resumed.parameters()):
        for name, value in opt.state[p].items():
            loaded = resumed_opt.state[q][name]
            if isinstance(value, torch.Tensor):
                assert loaded.dtype == value.dtype, name
                assert torch.equal(loaded, value), name
            else:
                assert loaded == value, name

    _train(model, opt, 4, start=4)
    _train(resumed, resumed_opt, 4, start=4)
    assert _same(_params(resumed), _params(model))
    if kwargs.get("track_stats"):
        assert resumed_opt.last_stats == opt.last_stats


@pytest.mark.parametrize("cls", MATRIX_CLASSES, ids=ids)
def test_half_precision_matrix_state_stays_float32(cls):
    """The matrix geometries keep float32 statistics for bfloat16 weights, also after a load."""
    model = _model(torch.bfloat16)
    opt = cls(model.parameters(), lr=1e-2)
    _train(model, opt, 2)
    fp32 = {k for k, v in opt.state[model[0].weight].items()
            if isinstance(v, torch.Tensor) and v.dtype == torch.float32}
    if cls is SNRMuon:
        assert not fp32
        return
    assert fp32
    fresh = cls(model.parameters(), lr=1e-2)
    fresh.load_state_dict(_round_trip(opt.state_dict()))
    assert all(fresh.state[model[0].weight][k].dtype == torch.float32 for k in fp32)


# ---------------------------------------------------------------------------
# External variances and the moments' basis
# ---------------------------------------------------------------------------

def _variances(params):
    return {p: torch.full_like(p, 1e-2) for p in params}


@pytest.mark.parametrize("cls", [RotatedSNRAdamW, SpectralSNRMuon], ids=ids)
def test_rotated_and_spectral_reject_variances_of_weight_matrices(cls):
    model = _model()
    opt = cls(model.parameters(), lr=1e-2)
    x, y = _batch(0)
    ((model(x) - y) ** 2).mean().backward()
    before = _params(model)
    with pytest.raises(ValueError):
        opt.step(grad_variances=_variances([model[0].weight]))
    assert _same(_params(model), before)     # rejected before any parameter changed
    opt.step(grad_variances=_variances([model[0].bias, model[2].bias]))
    assert not _same(_params(model), before)


@pytest.mark.parametrize("cls", [SNRAdamW, MARSSNRAdamW, SNRMuon], ids=ids)
def test_per_coordinate_classes_accept_variances_of_every_parameter(cls):
    model = _model()
    opt = cls(model.parameters(), lr=1e-2)
    x, y = _batch(0)
    ((model(x) - y) ** 2).mean().backward()
    opt.step(grad_variances=_variances(list(model.parameters())))
    assert all(torch.isfinite(p).all() for p in model.parameters())


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cls", CLASSES, ids=ids)
def test_defaults(cls):
    """Every class gates with "snr"; the rotated and spectral classes keep beta2 = 0.95.

    ``benchmark_matrix_defaults.py`` chose both: beta2 = 0.999 was no better for
    RotatedSNRAdamW and worse for SpectralSNRMuon.
    """
    opt = cls(_model().parameters())
    assert opt.defaults["gate"] == "snr"
    expected = (0.9, 0.95) if cls in (RotatedSNRAdamW, SpectralSNRMuon) else (0.9, 0.999)
    assert tuple(opt.defaults["betas"]) == expected
