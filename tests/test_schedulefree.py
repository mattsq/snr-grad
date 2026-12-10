"""Tests for schedule-free iterate averaging (``schedule_free=ScheduleFreeConfig(...)``)."""

import copy

import pytest
import torch
import torch.nn as nn

from snr_grad import (
    GrokfastConfig,
    RotatedSNRAdamW,
    ScheduleFreeConfig,
    SNRAdamW,
    SNRMuon,
    SpectralSNRMuon,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_linear(dim=8, seed=0):
    torch.manual_seed(seed)
    model = nn.Linear(dim, 1, bias=False)
    target = torch.randn(1, dim)
    return model, target


def _train_step(model, target, optimizer):
    x = torch.ones(1, model.in_features)
    loss = ((model(x) - (target @ x.T).squeeze()) ** 2).mean()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return loss.item()


def _make_2d(seed=0):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(8, 16, bias=False), nn.Linear(16, 4, bias=False))
    x = torch.randn(4, 8)
    y = torch.randn(4, 4)
    return model, x, y


def _train_step_2d(model, x, y, opt):
    opt.zero_grad(set_to_none=True)
    loss = ((model(x) - y) ** 2).mean()
    loss.backward()
    opt.step()
    return loss.item()


def _schedule_free(cls):
    """A constructor for ``cls`` with schedule-free averaging on by default."""
    def build(params, schedule_free=ScheduleFreeConfig(), **kwargs):
        return cls(params, schedule_free=schedule_free, **kwargs)
    build.__name__ = cls.__name__
    return build


SNRScheduleFreeAdamW = _schedule_free(SNRAdamW)
ALL_SF_CLASSES = [_schedule_free(c) for c in (SNRAdamW, SNRMuon, RotatedSNRAdamW, SpectralSNRMuon)]


# ---------------------------------------------------------------------------
# Construction validation
# ---------------------------------------------------------------------------

class TestConstruction:

    @pytest.mark.parametrize("cls", ALL_SF_CLASSES)
    def test_default_construction(self, cls):
        model = nn.Linear(5, 1)
        opt = cls(model.parameters())
        assert opt.defaults["schedule_free"] == dict(
            beta=0.9, warmup_steps=0, lr_power=2.0, r=0.0, weight_decay_at="z")
        assert opt.param_groups[0]["train_mode"] is True

    @pytest.mark.parametrize("cls", ALL_SF_CLASSES)
    def test_invalid_sf_beta_zero(self, cls):
        model = nn.Linear(5, 1)
        with pytest.raises(ValueError, match="schedule-free beta"):
            cls(model.parameters(), schedule_free=dict(beta=0.0))

    @pytest.mark.parametrize("cls", ALL_SF_CLASSES)
    def test_invalid_sf_beta_one(self, cls):
        model = nn.Linear(5, 1)
        with pytest.raises(ValueError, match="schedule-free beta"):
            cls(model.parameters(), schedule_free=dict(beta=1.0))

    @pytest.mark.parametrize("cls", ALL_SF_CLASSES)
    def test_invalid_warmup_negative(self, cls):
        model = nn.Linear(5, 1)
        with pytest.raises(ValueError, match="schedule-free warmup_steps"):
            cls(model.parameters(), schedule_free=dict(warmup_steps=-1))

    @pytest.mark.parametrize("cls", ALL_SF_CLASSES)
    def test_invalid_grokfast_alpha_negative(self, cls):
        model = nn.Linear(5, 1)
        with pytest.raises(ValueError, match="grokfast alpha"):
            cls(model.parameters(), grokfast=dict(alpha=-0.1))


# ---------------------------------------------------------------------------
# State machine after first step
# ---------------------------------------------------------------------------

class TestFirstStepState:

    def test_z_initialized_to_param(self):
        model, target = _make_linear()
        initial_param = list(model.parameters())[0].data.clone()
        opt = SNRScheduleFreeAdamW(model.parameters(), lr=1e-3)
        _train_step(model, target, opt)
        p = list(model.parameters())[0]
        st = opt.state[p]
        assert "z" in st
        # z was initialized from p.data and then updated; should differ slightly from initial.
        # But the diff should be on the order of lr.
        assert (st["z"] - initial_param).abs().max().item() < 1e-1

    @pytest.mark.parametrize("cls", ALL_SF_CLASSES)
    def test_state_keys_after_step(self, cls):
        model, target = _make_linear()
        opt = cls(model.parameters(), lr=1e-3)
        _train_step(model, target, opt)
        p = list(model.parameters())[0]
        st = opt.state[p]
        assert "z" in st
        assert "step" in st
        assert st["step"] == 1

    @pytest.mark.parametrize("cls", ALL_SF_CLASSES)
    def test_weight_sum_grows_monotonically(self, cls):
        model, target = _make_linear()
        opt = cls(model.parameters(), lr=1e-3)
        weight_sums = []
        for _ in range(5):
            _train_step(model, target, opt)
            weight_sums.append(opt.param_groups[0]["sf_weight_sum"])
        # Strictly increasing.
        assert all(b > a for a, b in zip(weight_sums, weight_sums[1:]))

    @pytest.mark.parametrize("cls", ALL_SF_CLASSES)
    def test_lr_max_tracks_max(self, cls):
        model, target = _make_linear()
        opt = cls(model.parameters(), lr=5e-3)
        _train_step(model, target, opt)
        assert opt.param_groups[0]["sf_lr_max"] == pytest.approx(5e-3)


# ---------------------------------------------------------------------------
# train() / eval() swap
# ---------------------------------------------------------------------------

class TestTrainEvalSwap:

    def test_eval_then_train_roundtrips(self):
        model, target = _make_linear()
        opt = SNRScheduleFreeAdamW(model.parameters(), lr=1e-2)
        for _ in range(5):
            _train_step(model, target, opt)
        p = list(model.parameters())[0]
        y_train = p.data.clone()
        opt.eval()
        opt.train()
        y_after = p.data.clone()
        assert torch.allclose(y_train, y_after, atol=1e-6)

    def test_eval_swaps_to_x_identity(self):
        model, target = _make_linear()
        opt = SNRScheduleFreeAdamW(model.parameters(), lr=1e-2, schedule_free=ScheduleFreeConfig(beta=0.9))
        for _ in range(5):
            _train_step(model, target, opt)
        p = list(model.parameters())[0]
        y = p.data.clone()
        z = opt.state[p]["z"]
        opt.eval()
        x_actual = p.data.clone()
        x_expected = (y - (1 - 0.9) * z) / 0.9
        assert torch.allclose(x_actual, x_expected, atol=1e-6)

    def test_eval_idempotent(self):
        model, target = _make_linear()
        opt = SNRScheduleFreeAdamW(model.parameters(), lr=1e-2)
        for _ in range(3):
            _train_step(model, target, opt)
        opt.eval()
        x_first = list(model.parameters())[0].data.clone()
        opt.eval()  # second call should be no-op
        x_second = list(model.parameters())[0].data.clone()
        assert torch.allclose(x_first, x_second)

    def test_train_idempotent(self):
        model, target = _make_linear()
        opt = SNRScheduleFreeAdamW(model.parameters(), lr=1e-2)
        for _ in range(3):
            _train_step(model, target, opt)
        opt.train()  # already in train mode; should be no-op
        y_first = list(model.parameters())[0].data.clone()
        opt.train()
        y_second = list(model.parameters())[0].data.clone()
        assert torch.allclose(y_first, y_second)

    def test_step_in_eval_mode_raises(self):
        model, target = _make_linear()
        opt = SNRScheduleFreeAdamW(model.parameters(), lr=1e-2)
        _train_step(model, target, opt)
        opt.eval()
        x = torch.ones(1, model.in_features)
        loss = ((model(x) - (target @ x.T).squeeze()) ** 2).mean()
        loss.backward()
        with pytest.raises(RuntimeError, match="eval mode"):
            opt.step()

    @pytest.mark.parametrize("cls", ALL_SF_CLASSES)
    def test_2d_train_eval_roundtrips(self, cls):
        model, x, y = _make_2d()
        opt = cls(model.parameters(), lr=1e-3)
        for _ in range(3):
            _train_step_2d(model, x, y, opt)
        snapshots_y = [p.data.clone() for p in model.parameters()]
        opt.eval()
        opt.train()
        snapshots_after = [p.data.clone() for p in model.parameters()]
        for a, b in zip(snapshots_y, snapshots_after):
            assert torch.allclose(a, b, atol=1e-5)


# ---------------------------------------------------------------------------
# Warmup scaling
# ---------------------------------------------------------------------------

class TestWarmup:

    def test_warmup_scales_lr_max_linearly(self):
        model, target = _make_linear()
        opt = SNRScheduleFreeAdamW(
            model.parameters(), lr=1e-2, schedule_free=ScheduleFreeConfig(warmup_steps=10)
        )
        # At step 1, lr_t should be lr * 1/10.
        _train_step(model, target, opt)
        assert opt.param_groups[0]["sf_lr_max"] == pytest.approx(1e-3)
        # By step 10, lr_max should reach full lr.
        for _ in range(9):
            _train_step(model, target, opt)
        assert opt.param_groups[0]["sf_lr_max"] == pytest.approx(1e-2)


# ---------------------------------------------------------------------------
# Loss decreases on a simple fitting task
# ---------------------------------------------------------------------------

class TestConvergence:

    @pytest.mark.parametrize("cls", ALL_SF_CLASSES)
    def test_loss_decreases_2d(self, cls):
        model, x, y = _make_2d()
        opt = cls(model.parameters(), lr=1e-2)
        first_loss = _train_step_2d(model, x, y, opt)
        for _ in range(30):
            last_loss = _train_step_2d(model, x, y, opt)
        assert last_loss < first_loss


# ---------------------------------------------------------------------------
# Grokfast + ScheduleFree combination
# ---------------------------------------------------------------------------

class TestGrokfastCombo:

    def test_grokfast_state_populates_alongside_z(self):
        model, target = _make_linear()
        opt = SNRScheduleFreeAdamW(
            model.parameters(), lr=1e-3,
            grokfast=GrokfastConfig(alpha=0.9, lamb=2.0),
        )
        _train_step(model, target, opt)
        p = list(model.parameters())[0]
        st = opt.state[p]
        assert "g_slow" in st
        assert "z" in st
        assert st["g_slow"].abs().sum().item() > 0


# ---------------------------------------------------------------------------
# No-op step guard: counters must not advance when no params have gradients
# ---------------------------------------------------------------------------

class TestNoOpStepGuard:

    @pytest.mark.parametrize("cls", ALL_SF_CLASSES)
    def test_step_with_no_grads_does_not_advance_counters(self, cls):
        model, target = _make_linear()
        opt = cls(model.parameters(), lr=1e-3)
        # Do one real step so counters initialize.
        _train_step(model, target, opt)
        k_before = opt.param_groups[0]["sf_step"]
        weight_sum_before = opt.param_groups[0]["sf_weight_sum"]
        # zero_grad with set_to_none=True clears grads; subsequent step() is a no-op.
        opt.zero_grad(set_to_none=True)
        opt.step()
        assert opt.param_groups[0]["sf_step"] == k_before
        assert opt.param_groups[0]["sf_weight_sum"] == weight_sum_before

    @pytest.mark.parametrize("cls", ALL_SF_CLASSES)
    def test_step_with_no_grads_before_first_real_step(self, cls):
        # No-op step() before any param has ever had a gradient should leave the
        # group counters absent (or zero) and not raise.
        model, target = _make_linear()
        opt = cls(model.parameters(), lr=1e-3)
        opt.step()
        assert opt.param_groups[0].get("sf_step", 0) == 0
        assert opt.param_groups[0].get("sf_weight_sum", 0.0) == 0.0
        # A real step afterwards still works.
        _train_step(model, target, opt)
        assert opt.param_groups[0]["sf_step"] == 1


# ---------------------------------------------------------------------------
# Sparse-gradient guard
# ---------------------------------------------------------------------------

class TestSparseGradGuard:

    @pytest.mark.parametrize("cls", ALL_SF_CLASSES)
    def test_sparse_grad_raises(self, cls):
        torch.manual_seed(0)
        p = nn.Parameter(torch.randn(4, 4))
        opt = cls([p], lr=1e-3)
        # Manually attach a sparse gradient.
        indices = torch.tensor([[0, 1], [1, 2]])
        values = torch.tensor([1.0, 2.0])
        p.grad = torch.sparse_coo_tensor(indices, values, size=(4, 4))
        with pytest.raises(RuntimeError, match="sparse"):
            opt.step()


# ---------------------------------------------------------------------------
# State dict save / load
# ---------------------------------------------------------------------------

class TestStateDict:

    def test_save_load_preserves_z_and_weight_sum(self):
        torch.manual_seed(0)
        model = nn.Linear(5, 1)
        opt = SNRScheduleFreeAdamW(model.parameters(), lr=1e-3)
        x = torch.randn(4, 5)
        y = torch.randn(4, 1)

        for _ in range(5):
            opt.zero_grad()
            loss = ((model(x) - y) ** 2).mean()
            loss.backward()
            opt.step()

        sd = copy.deepcopy(opt.state_dict())
        weight_sum_before = opt.param_groups[0]["sf_weight_sum"]

        # Build fresh optimizer and load state.
        model2 = nn.Linear(5, 1)
        model2.load_state_dict(model.state_dict())
        opt2 = SNRScheduleFreeAdamW(model2.parameters(), lr=1e-3)
        opt2.load_state_dict(sd)

        assert opt2.param_groups[0]["sf_weight_sum"] == pytest.approx(weight_sum_before)
        p_orig = list(model.parameters())[0]
        p_new = list(model2.parameters())[0]
        assert torch.allclose(opt2.state[p_new]["z"], opt.state[p_orig]["z"])

    def test_save_load_train_mode_preserved(self):
        model, target = _make_linear()
        opt = SNRScheduleFreeAdamW(model.parameters(), lr=1e-3)
        _train_step(model, target, opt)
        opt.eval()
        sd = copy.deepcopy(opt.state_dict())

        model2, _ = _make_linear()
        opt2 = SNRScheduleFreeAdamW(model2.parameters(), lr=1e-3)
        opt2.load_state_dict(sd)
        assert opt2.param_groups[0]["train_mode"] is False


# ---------------------------------------------------------------------------
# Where weight decay is evaluated (weight_decay_at)
# ---------------------------------------------------------------------------

class TestWeightDecayAt:
    def test_invalid_value_raises(self):
        with pytest.raises(ValueError, match="weight_decay_at"):
            ScheduleFreeConfig(weight_decay_at="x")

    @pytest.mark.parametrize("cls", [SNRAdamW, SNRMuon])
    def test_zero_gradient_decays_z_geometrically(self, cls):
        torch.manual_seed(0)
        p = nn.Parameter(torch.randn(4, 6))
        z0 = p.detach().clone()
        lr, wd, n = 0.1, 0.5, 5
        opt = cls([p], lr=lr, weight_decay=wd,
                  schedule_free=ScheduleFreeConfig(weight_decay_at="z"))
        for _ in range(n):
            p.grad = torch.zeros_like(p)
            opt.step()
        z = opt.state[p]["z"]
        torch.testing.assert_close(z, z0 * (1 - lr * wd) ** n)

    def test_y_and_z_differ_after_a_few_steps(self):
        results = {}
        for where in ("y", "z"):
            torch.manual_seed(0)
            p = nn.Parameter(torch.randn(4, 6))
            opt = SNRAdamW([p], lr=0.1, weight_decay=0.5,
                           schedule_free=ScheduleFreeConfig(weight_decay_at=where))
            for _ in range(4):
                p.grad = torch.zeros_like(p)
                opt.step()
            results[where] = opt.state[p]["z"].clone()
        assert not torch.allclose(results["y"], results["z"])

    def test_default_matches_explicit_z(self):
        model_a, x, y = _make_2d(seed=1)
        model_b = copy.deepcopy(model_a)
        opt_a = SNRAdamW(model_a.parameters(), lr=1e-2, weight_decay=0.1,
                         schedule_free=ScheduleFreeConfig())
        opt_b = SNRAdamW(model_b.parameters(), lr=1e-2, weight_decay=0.1,
                         schedule_free=ScheduleFreeConfig(weight_decay_at="z"))
        for _ in range(5):
            _train_step_2d(model_a, x, y, opt_a)
            _train_step_2d(model_b, x, y, opt_b)
        for a, b in zip(model_a.parameters(), model_b.parameters()):
            torch.testing.assert_close(a, b)

    def test_state_dict_roundtrip_keeps_setting(self):
        model, x, y = _make_2d()
        opt = SNRAdamW(model.parameters(), lr=1e-2, weight_decay=0.1,
                       schedule_free=ScheduleFreeConfig(weight_decay_at="y"))
        _train_step_2d(model, x, y, opt)
        opt2 = SNRAdamW(model.parameters(), lr=1e-2, weight_decay=0.1,
                        schedule_free=ScheduleFreeConfig())
        opt2.load_state_dict(opt.state_dict())
        assert opt2.param_groups[0]["schedule_free"]["weight_decay_at"] == "y"

    def test_old_checkpoint_without_setting_keeps_decay_at_y(self):
        model, x, y = _make_2d()
        opt = SNRAdamW(model.parameters(), lr=1e-2, weight_decay=0.1,
                       schedule_free=ScheduleFreeConfig())
        _train_step_2d(model, x, y, opt)
        sd = copy.deepcopy(opt.state_dict())
        for group in sd["param_groups"]:
            del group["schedule_free"]["weight_decay_at"]
        opt2 = SNRAdamW(model.parameters(), lr=1e-2, weight_decay=0.1,
                        schedule_free=ScheduleFreeConfig())
        opt2.load_state_dict(sd)
        assert opt2.param_groups[0]["schedule_free"]["weight_decay_at"] == "y"
