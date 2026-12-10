"""Tests for the moment view (``snr_grad.optim.moments``), ``inspect``, ``gate_for`` and ``linearization``."""

import pytest
import torch

from snr_grad import (
    MARSConfig,
    MARSSNRAdamW,
    RotatedSNRAdamW,
    ScheduleFreeConfig,
    SNRAdamW,
    SNRMuon,
    SpectralSNRMuon,
    adam_update_overshoot,
    compare_gate_with_external_variance,
    compute_gate,
    frozen_update_map,
)
from snr_grad.optim.moments import moments


def _params(dtype=torch.float64):
    gen = torch.Generator().manual_seed(0)
    return [torch.nn.Parameter(torch.randn(4, 3, generator=gen, dtype=dtype)),
            torch.nn.Parameter(torch.randn(3, generator=gen, dtype=dtype))]


def _steps(opt, params, n, seed=1):
    gen = torch.Generator().manual_seed(seed)
    for _ in range(n):
        for p in params:
            p.grad = torch.randn(p.shape, generator=gen, dtype=p.dtype) + 0.5
        opt.step()


def test_inspect_is_none_before_the_first_step():
    params = _params()
    opt = SNRAdamW(params)
    assert opt.inspect(params[0]) is None
    assert opt.gate_for(params[0]) is None


def test_adam_view_matches_the_stored_state():
    params = _params()
    opt = SNRAdamW(params, betas=(0.8, 0.9), rho=0.7)
    _steps(opt, params, 3)
    p = params[0]
    st, view = opt.state[p], opt.inspect(p)
    assert view.step == 3 and view.basis == "coordinate" and not view.centered and not view.frozen
    torch.testing.assert_close(view.m_hat, st["exp_avg"] / (1 - 0.8 ** 3))
    torch.testing.assert_close(view.s_hat, st["exp_grad_var"] / (1 - 0.7 ** 3))
    torch.testing.assert_close(view.denom_sq(), st["exp_avg_sq"] / (1 - 0.9 ** 3))
    torch.testing.assert_close(view.denom_sq(4), st["exp_avg_sq"] / (1 - 0.9 ** 4))
    assert view.exp_avg is st["exp_avg"]  # a view of the live state, not a copy


def test_centered_view_includes_the_mean_during_warmup():
    params = _params()
    opt = SNRAdamW(params, denominator="centered", centered_warmup=3)
    _steps(opt, params, 3)
    st, view = opt.state[params[1]], opt.inspect(params[1])
    assert view.centered
    torch.testing.assert_close(view.denom_sq(), st["centered_var"] + st["centered_mean"].square())
    torch.testing.assert_close(view.denom_sq(4), st["centered_var"])


@pytest.mark.parametrize("cls, basis", [(SNRMuon, "coordinate"), (RotatedSNRAdamW, "rotated"),
                                        (SpectralSNRMuon, "spectral")])
def test_basis_of_matrices_and_vectors(cls, basis):
    params = _params()
    opt = cls(params)
    _steps(opt, params, 2)
    assert opt.inspect(params[0]).basis == basis
    assert opt.inspect(params[1]).basis == "coordinate"


def test_gate_for_reproduces_the_last_gate_and_overrides():
    params = _params()
    opt = SNRAdamW(params, gate="soft", lambda_pop=0.5, alpha="finite", batch_size=8, dataset_size=40)
    _steps(opt, params, 4)
    p = params[0]
    view = opt.inspect(p)
    expected = compute_gate(view.m_hat, view.s_hat, gate="soft", alpha=8 / 32, lambda_pop=0.5)
    torch.testing.assert_close(opt.gate_for(p), expected)
    variance = torch.full_like(p, 0.3)
    torch.testing.assert_close(opt.gate_for(p, variance, gate="hard"),
                               compute_gate(view.m_hat, variance, gate="hard", alpha=8 / 32, lambda_pop=0.5))
    with pytest.raises(ValueError, match="shape"):
        opt.gate_for(p, torch.ones(3))


def test_gate_for_rejects_variances_in_a_rotated_basis():
    params = _params()
    opt = RotatedSNRAdamW(params)
    _steps(opt, params, 2)
    assert opt.gate_for(params[0]).shape == params[0].shape  # the gate itself is available
    with pytest.raises(ValueError, match="rotated basis"):
        opt.gate_for(params[0], torch.ones_like(params[0]))
    with pytest.raises(ValueError, match="rotated basis"):
        compare_gate_with_external_variance(opt, {params[0]: torch.ones_like(params[0])})
    assert compare_gate_with_external_variance(opt, {params[1]: torch.ones(3)})["elements_compared"] == 3


@pytest.mark.parametrize("amsgrad", [False, True])
def test_torch_adam_view_and_raise_denominator(amsgrad):
    params = _params()
    opt = torch.optim.Adam(params, lr=0.01, amsgrad=amsgrad)
    _steps(opt, params, 3)
    p = params[0]
    view = moments(opt, p)
    assert view.s_hat is None and view.basis == "coordinate"
    second = opt.state[p]["max_exp_avg_sq" if amsgrad else "exp_avg_sq"]
    assert view.second is second
    # Raise the denominator so that every coordinate's Adam ratio is at most 0.5.
    floor = view.m_hat.abs().div(0.5).sub(view.eps).clamp_min(0).square()
    raised = view.raise_denominator_(floor)
    assert int(raised) > 0
    assert float(moments(opt, p).update_ratio().max()) <= 0.5 + 1e-9


def test_raise_denominator_on_a_centered_view_during_warmup():
    params = _params()
    opt = SNRAdamW(params, denominator="centered", centered_warmup=10)
    _steps(opt, params, 2)
    view = opt.inspect(params[0])
    floor = view.denom_sq() * 4
    view.raise_denominator_(floor)
    torch.testing.assert_close(opt.inspect(params[0]).denom_sq(), floor)


def test_linearization():
    p = [torch.nn.Parameter(torch.zeros(2, 2))]
    assert SNRAdamW(p).linearization == "diagonal"
    assert SNRAdamW(p, mars=MARSConfig()).linearization == "none"
    assert MARSSNRAdamW(p).linearization == "none"
    assert SNRAdamW(p, schedule_free=ScheduleFreeConfig()).linearization == "none"
    assert SNRMuon(p).linearization == "nonlinear"
    assert SpectralSNRMuon(p).linearization == "nonlinear"
    assert RotatedSNRAdamW(p).linearization == "none"


def test_frozen_update_map_follows_linearization():
    params = _params()
    plain = SNRAdamW(params)
    _steps(plain, params, 2)
    assert frozen_update_map(plain).supported
    params = _params()
    sf = SNRAdamW(params, schedule_free=ScheduleFreeConfig())
    _steps(sf, params, 2)
    unsupported = frozen_update_map(sf)
    assert not unsupported.supported and "no frozen-linear adapter" in unsupported.reason


def test_overshoot_monitor_skips_moments_in_another_basis():
    params = _params()
    opt = RotatedSNRAdamW(params)
    _steps(opt, params, 2)
    assert set(adam_update_overshoot(opt)) == {params[1]}
