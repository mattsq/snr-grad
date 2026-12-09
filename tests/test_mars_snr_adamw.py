"""Tests for the MARSSNRAdamW optimizer: construction, stepping, and integration."""

import pytest
import torch
import torch.nn as nn

from snr_grad import MARSConfig, MARSSNRAdamW, SNRAdamW


def _make_model_and_loss(dim=10, seed=0):
    """Create a simple linear model with a quadratic loss for testing."""
    torch.manual_seed(seed)
    model = nn.Linear(dim, 1, bias=True)  # bias is True so we have a 1D param
    target = torch.randn(1, dim)
    return model, target


def _do_step(model, target, optimizer):
    """Forward + backward + step."""
    x = torch.ones(1, model.in_features)
    loss = ((model(x) - (target @ x.T).squeeze()) ** 2).mean()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return loss.item()


# ---------------------------------------------------------------------------
# Construction validation
# ---------------------------------------------------------------------------

class TestMARSSNRAdamWConstruction:

    def test_default_construction(self):
        model = nn.Linear(5, 1)
        opt = MARSSNRAdamW(model.parameters())
        assert opt.defaults["gate"] == "snr"
        assert opt.defaults["alpha"] == "online"
        assert opt.defaults["mars"] == dict(gamma=0.025, clip=1.0, apply_to_1d=False, caution=False)

    def test_mars_snradamw_is_snradamw_with_mars(self):
        model = nn.Linear(5, 1)
        assert MARSSNRAdamW(model.parameters()).defaults == SNRAdamW(model.parameters(), mars=MARSConfig()).defaults

    def test_mars_none_raises(self):
        with pytest.raises(ValueError, match="MARS config"):
            MARSSNRAdamW(nn.Linear(5, 1).parameters(), mars=None)

    @pytest.mark.parametrize("gate", ["soft", "snr", "hard"])
    def test_valid_gate_types(self, gate):
        model = nn.Linear(5, 1)
        opt = MARSSNRAdamW(model.parameters(), gate=gate)
        assert opt.defaults["gate"] == gate

    def test_invalid_gamma_raises(self):
        model = nn.Linear(5, 1)
        with pytest.raises(ValueError, match="MARS gamma"):
            MARSSNRAdamW(model.parameters(), mars=MARSConfig(gamma=-0.01))

    def test_invalid_mars_clip_raises(self):
        model = nn.Linear(5, 1)
        with pytest.raises(ValueError, match="MARS clip"):
            MARSSNRAdamW(model.parameters(), mars=MARSConfig(clip=-1.0))


# ---------------------------------------------------------------------------
# Basic stepping and optimization dynamics
# ---------------------------------------------------------------------------

class TestMARSSNRAdamWStep:

    @pytest.mark.parametrize("gate", ["soft", "snr", "hard"])
    def test_step_runs_all_gates(self, gate):
        model, target = _make_model_and_loss()
        opt = MARSSNRAdamW(model.parameters(), lr=1e-3, gate=gate)
        loss = _do_step(model, target, opt)
        assert loss >= 0

    def test_parameters_change_after_step(self):
        model, target = _make_model_and_loss()
        opt = MARSSNRAdamW(model.parameters(), lr=1e-2, gate="snr")
        w_before = model.weight.data.clone()
        b_before = model.bias.data.clone()
        _do_step(model, target, opt)
        assert not torch.equal(model.weight.data, w_before)
        assert not torch.equal(model.bias.data, b_before)

    def test_caution_flag_runs(self):
        model, target = _make_model_and_loss()
        opt = MARSSNRAdamW(model.parameters(), lr=1e-2, gate="snr", mars=MARSConfig(caution=True))
        w_before = model.weight.data.clone()
        _do_step(model, target, opt)
        assert not torch.equal(model.weight.data, w_before)

    def test_caution_masks_the_update_and_keeps_the_momentum(self):
        # Cautious optimizers (arXiv:2411.16085) mask the update; the stored momentum
        # must stay the plain moving average of the corrected gradient.
        torch.manual_seed(3)
        grads = torch.randn(5, 4, 3, dtype=torch.float64)
        params = [nn.Parameter(torch.zeros(4, 3, dtype=torch.float64)) for _ in range(2)]
        settings = dict(lr=1e-2, gate="snr")
        plain = MARSSNRAdamW([params[0]], mars=MARSConfig(gamma=0.2, clip=None), **settings)
        cautious = MARSSNRAdamW([params[1]], mars=MARSConfig(gamma=0.2, clip=None, caution=True), **settings)
        for grad in grads:
            before = [p.detach().clone() for p in params]
            for p in params:
                p.grad = grad.clone()
            plain.step()
            cautious.step()
            exp_avg = cautious.state[params[1]]["exp_avg"]
            torch.testing.assert_close(exp_avg, plain.state[params[0]]["exp_avg"], rtol=0, atol=0)
            mask = (exp_avg * grad > 0).to(grad.dtype)
            mask /= mask.mean().clamp(min=1e-3)
            torch.testing.assert_close(before[1] - params[1], (before[0] - params[0]) * mask)

    def test_apply_to_1d_flag_behaves_correctly(self):
        # We verify apply_to_1d=True and False both run and update bias
        for apply_to_1d in (False, True):
            model, target = _make_model_and_loss()
            opt = MARSSNRAdamW(model.parameters(), lr=1e-2, gate="snr", mars=MARSConfig(apply_to_1d=apply_to_1d))
            b_before = model.bias.data.clone()
            _do_step(model, target, opt)
            assert not torch.equal(model.bias.data, b_before)

    def test_sparse_grad_raises(self):
        emb = nn.Embedding(10, 3, sparse=True)
        opt = MARSSNRAdamW(emb.parameters(), lr=1e-3)
        idx = torch.tensor([0, 1, 2])
        loss = emb(idx).sum()
        loss.backward()
        with pytest.raises(RuntimeError, match="sparse"):
            opt.step()

    def test_exact_variance_override(self):
        model, target = _make_model_and_loss(dim=5)
        opt = MARSSNRAdamW(model.parameters(), lr=1e-3, gate="soft")
        x = torch.ones(1, 5)
        loss = model(x).sum()
        loss.backward()
        param = list(model.parameters())[0]
        fake_var = torch.ones_like(param) * 0.01
        opt.step(grad_variances={param: fake_var})  # should not crash


# ---------------------------------------------------------------------------
# Stats tracking
# ---------------------------------------------------------------------------

class TestMARSSNRAdamWStats:

    def test_stats_populated_after_step(self):
        model, target = _make_model_and_loss()
        opt = MARSSNRAdamW(model.parameters(), lr=1e-3, track_stats=True)
        _do_step(model, target, opt)
        stats = opt.last_stats
        assert stats is not None
        assert stats.parameters_seen == 2  # weight and bias
        assert stats.min_gate >= 0
        assert stats.max_gate <= 1.0
        assert stats.min_gate <= stats.max_gate + 1e-6
        assert stats.mean_s_hat >= 0
        assert stats.mean_m2 >= 0

    def test_stats_none_when_disabled(self):
        model, target = _make_model_and_loss()
        opt = MARSSNRAdamW(model.parameters(), lr=1e-3, track_stats=False)
        _do_step(model, target, opt)
        assert opt.last_stats is None

    def test_multidimensional_tensors_mars_active(self):
        # Create a 3D parameter (e.g. simulating a 1D conv or general 3D weight tensor)
        p3d = nn.Parameter(torch.randn(2, 3, 4))
        opt = MARSSNRAdamW([p3d], lr=1e-3, mars=MARSConfig(apply_to_1d=False))
        
        # Take a step
        loss = p3d.sum()
        loss.backward()
        opt.step()
        
        # Verify that last_grad is initialized in the optimizer state, which proves mars_active is True!
        state = opt.state[p3d]
        assert "last_grad" in state
        assert torch.equal(state["last_grad"], torch.ones_like(p3d))

