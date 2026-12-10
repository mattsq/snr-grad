"""The gate_variance option: full, factored, per-row and per-column gate variance state."""

from __future__ import annotations

import io

import pytest
import torch
from torch import nn

from snr_grad import RotatedSNRAdamW, SNRAdamW, SNRMuon, SpectralSNRMuon
from snr_grad.optim.moments import gate_variance


def _model() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(6, 5), nn.Tanh(), nn.Linear(5, 3))


def _train(model, opt, steps=6, start=0):
    for t in range(start, start + steps):
        gen = torch.Generator().manual_seed(100 + t)
        x, y = torch.randn(8, 6, generator=gen), torch.randn(8, 3, generator=gen)
        opt.zero_grad()
        ((model(x) - y) ** 2).mean().backward()
        opt.step()


@pytest.mark.parametrize("mode,keys", [
    ("full", {"exp_grad_var"}),
    ("factored", {"exp_grad_var_row", "exp_grad_var_col"}),
    ("row", {"exp_grad_var_row"}),
    ("column", {"exp_grad_var_col"}),
])
@pytest.mark.parametrize("cls", [SNRAdamW, SNRMuon])
def test_state_keys_and_shapes(cls, mode, keys):
    model = _model()
    opt = cls(model.parameters(), lr=1e-2, gate_variance=mode)
    _train(model, opt, 3)
    for p in model.parameters():
        state = opt.state[p]
        present = {k for k in ("exp_grad_var", "exp_grad_var_row", "exp_grad_var_col") if k in state}
        assert present == (keys if p.ndim == 2 else {"exp_grad_var"})
        if "exp_grad_var_row" in state:
            assert state["exp_grad_var_row"].shape == (p.shape[0],)
        if "exp_grad_var_col" in state:
            assert state["exp_grad_var_col"].shape == (p.shape[1],)
        assert opt.inspect(p).s_hat.shape == p.shape


def test_factors_are_emas_of_row_and_column_means():
    """The factors track the row and column means of the full EMA exactly."""
    full_model, factored_model = _model(), _model()
    full = SNRAdamW(full_model.parameters(), lr=1e-2, gate="none")
    factored = SNRAdamW(factored_model.parameters(), lr=1e-2, gate="none", gate_variance="factored")
    _train(full_model, full)
    _train(factored_model, factored)
    for p, q in zip(full_model.parameters(), factored_model.parameters()):
        torch.testing.assert_close(p, q)    # gate="none": the variance does not touch the step
        if p.ndim != 2:
            continue
        s = full.state[p]["exp_grad_var"]
        torch.testing.assert_close(factored.state[q]["exp_grad_var_row"], s.mean(1))
        torch.testing.assert_close(factored.state[q]["exp_grad_var_col"], s.mean(0))
        rebuilt = gate_variance(factored.state[q])
        torch.testing.assert_close(rebuilt, torch.outer(s.mean(1), s.mean(0)) / s.mean())


def test_rank_one_variance_is_rebuilt_exactly():
    state = {"exp_avg": torch.zeros(3, 4), "exp_grad_var_row": torch.tensor([1.0, 2.0, 3.0]),
             "exp_grad_var_col": torch.tensor([2.0, 4.0, 1.0, 1.0])}
    # A rank-one s = a b^T has row means a * mean(b) and column means b * mean(a).
    a, b = torch.tensor([1.0, 2.0, 3.0]), torch.tensor([2.0, 4.0, 1.0, 1.0])
    s = torch.outer(a, b)
    state["exp_grad_var_row"], state["exp_grad_var_col"] = s.mean(1), s.mean(0)
    torch.testing.assert_close(gate_variance(state), s)
    state["exp_grad_var_row"].zero_()
    state["exp_grad_var_col"].zero_()
    assert torch.equal(gate_variance(state), torch.zeros(3, 4))


@pytest.mark.parametrize("cls", [RotatedSNRAdamW, SpectralSNRMuon])
def test_rotated_and_spectral_matrices_keep_the_full_buffer(cls):
    model = _model()
    opt = cls(model.parameters(), lr=1e-2, gate_variance="factored")
    _train(model, opt, 3)
    for p in model.parameters():
        assert "exp_grad_var" in opt.state[p] and "exp_grad_var_row" not in opt.state[p]


def test_invalid_gate_variance():
    with pytest.raises(ValueError, match="gate_variance"):
        SNRAdamW(_model().parameters(), gate_variance="diagonal")


@pytest.mark.parametrize("mode", ["factored", "row", "column"])
def test_checkpoint_resume_matches_uninterrupted(mode):
    model = _model()
    opt = SNRMuon(model.parameters(), lr=1e-2, gate_variance=mode)
    _train(model, opt, 6)
    reference = [p.detach().clone() for p in model.parameters()]

    model = _model()
    opt = SNRMuon(model.parameters(), lr=1e-2, gate_variance=mode)
    _train(model, opt, 3)
    buffer = io.BytesIO()
    torch.save({"model": model.state_dict(), "opt": opt.state_dict()}, buffer)
    buffer.seek(0)
    saved = torch.load(buffer, weights_only=True)
    model = _model()
    model.load_state_dict(saved["model"])
    opt = SNRMuon(model.parameters(), lr=1e-2, gate_variance=mode)
    opt.load_state_dict(saved["opt"])
    _train(model, opt, 3, start=3)
    for p, q in zip(model.parameters(), reference):
        torch.testing.assert_close(p, q)


def test_factored_state_is_smaller():
    def size(mode):
        model = nn.Linear(64, 32, bias=False)
        opt = SNRAdamW(model.parameters(), gate_variance=mode)
        model(torch.randn(4, 64)).sum().backward()
        opt.step()
        return sum(v.numel() for v in opt.state[model.weight].values() if isinstance(v, torch.Tensor) and v.ndim)
    assert size("full") == 3 * 64 * 32
    assert size("factored") == 2 * 64 * 32 + 64 + 32
    assert size("column") == 2 * 64 * 32 + 64
