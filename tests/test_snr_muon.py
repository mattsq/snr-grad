import pytest
import torch
import torch.nn as nn

from snr_grad import GrokfastConfig, SNRMuon


def test_snr_muon_runs_with_both_gate_placements():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 8, bias=False), nn.ReLU(), nn.Linear(8, 1))
    x = torch.randn(16, 8)
    y = torch.randn(16, 1)

    for placement in ("before_ns", "after_ns"):
        opt = SNRMuon(model.parameters(), lr=1e-3, gate_placement=placement)
        for _ in range(3):
            opt.zero_grad()
            loss = ((model(x) - y) ** 2).mean()
            loss.backward()
            opt.step()


def test_snr_muon_updates_2d_weight():
    torch.manual_seed(0)
    layer = nn.Linear(4, 4, bias=False)
    before = layer.weight.detach().clone()
    opt = SNRMuon(layer.parameters(), lr=1e-2)

    x = torch.randn(8, 4)
    y = torch.randn(8, 4)
    opt.zero_grad()
    loss = ((layer(x) - y) ** 2).mean()
    loss.backward()
    opt.step()

    assert not torch.equal(before, layer.weight.detach())


def test_snr_muon_runs_with_grokfast_enabled():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 8, bias=False), nn.ReLU(), nn.Linear(8, 1))
    x = torch.randn(16, 8)
    y = torch.randn(16, 1)
    opt = SNRMuon(model.parameters(), lr=1e-3, grokfast=GrokfastConfig(alpha=0.9, lamb=2.0))
    for _ in range(3):
        opt.zero_grad()
        loss = ((model(x) - y) ** 2).mean()
        loss.backward()
        opt.step()
    param = next(model.parameters())
    state = opt.state[param]
    assert "g_slow" in state
    assert state["step"] == 3


def _one_step(noise_scale, gate="none", clamp=0.1):
    torch.manual_seed(1)
    w = torch.nn.Parameter(torch.randn(6, 4))
    g = torch.randn(6, 4)
    opt = SNRMuon([w], lr=1.0, gate=gate, noise_scale=noise_scale, noise_scale_clamp=clamp,
                  betas=(0.95, 0.99))
    before = w.detach().clone()
    w.grad = g.clone()
    opt.step()
    return before - w.detach(), g


def test_noise_scale_matrix_is_namo():
    """After one step m_hat = v_hat**0.5 = |g|, so NAMO's scale is ||g|| / sqrt(sum g**2) = 1."""
    from snr_grad.optim.geometry import newton_schulz
    step, g = _one_step("matrix")
    expected = newton_schulz(g) * (g.norm() / (g.square().sum().sqrt() + 1e-8))
    torch.testing.assert_close(step, expected)


def test_noise_scale_column_is_clamped_namo_d():
    from snr_grad.optim.geometry import newton_schulz
    # Two steps with different gradients give column factors below 1 that differ.
    torch.manual_seed(2)
    w = torch.nn.Parameter(torch.randn(6, 4))
    opt = SNRMuon([w], lr=1.0, gate="none", noise_scale="column", noise_scale_clamp=0.9,
                  betas=(0.5, 0.5))
    g1, g2 = torch.randn(6, 4), torch.randn(6, 4)
    w.grad = g1.clone()
    opt.step()
    before = w.detach().clone()
    w.grad = g2.clone()
    opt.step()
    step = before - w.detach()
    m_hat = (0.5 * 0.5 * g1 + 0.5 * g2) / (1 - 0.25)
    v_hat = (0.5 * 0.5 * g1.square() + 0.5 * g2.square()) / (1 - 0.25)
    d = m_hat.square().sum(0).sqrt() / (v_hat.sum(0).sqrt() + 1e-8)
    d = d.clamp(min=0.9 * d.mean(), max=d.mean() / 0.9)
    torch.testing.assert_close(step, newton_schulz(m_hat) * d)


def test_noise_scale_none_is_unchanged_and_validated():
    import pytest
    base, _ = _one_step("none")
    torch.manual_seed(1)
    w = torch.nn.Parameter(torch.randn(6, 4))
    with pytest.raises(ValueError):
        SNRMuon([w], noise_scale="rows")
    with pytest.raises(ValueError):
        SNRMuon([w], noise_scale="column", noise_scale_clamp=0.0)
    assert torch.isfinite(base).all()


def test_noise_scale_column_trains_with_gate():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 1))
    x, y = torch.randn(64, 8), torch.randn(64, 1)
    for placement in ("after_ns", "before_ns"):
        opt = SNRMuon(model.parameters(), lr=1e-2, noise_scale="column", gate_placement=placement)
        losses = []
        for _ in range(30):
            opt.zero_grad()
            loss = ((model(x) - y) ** 2).mean()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        assert losses[-1] < losses[0]


def test_noise_scale_half_precision_does_not_overflow():
    for mode in ("column", "matrix"):
        w = torch.nn.Parameter(torch.zeros(256, 256, dtype=torch.float16))
        opt = SNRMuon([w], lr=1e-3, gate="none", noise_scale=mode)
        w.grad = torch.full_like(w, 20.0)
        opt.step()
        assert torch.isfinite(w).all() and w.abs().sum() > 0


def test_relaxed_cubic_coefficients_match_the_paper():
    from snr_grad.optim.geometry import relaxed_cubic_coefficients

    # Table in section 2.3 of arXiv:2606.00371 (cubic5, l0 = 7e-3, peak 1.3).
    paper = [(3.3656576, -3.3420992), (2.5744352, -1.4957376), (2.5368962, -1.4312570),
             (2.4418906, -1.2764040), (2.2230472, -0.9630650)]
    coeffs = relaxed_cubic_coefficients(5)
    for (a, b, c), (pa, pb) in zip(coeffs, paper):
        assert a == pytest.approx(pa, abs=1e-6) and b == pytest.approx(pb, abs=1e-6) and c == 0.0
    # Once the lower bound reaches the band, extra steps use the convergent cubic.
    assert relaxed_cubic_coefficients(7)[5:] == [(1.5, -0.5, 0.0)] * 2
    assert relaxed_cubic_coefficients(3) == coeffs[:3]


def test_newton_schulz_schedules():
    from snr_grad.optim.geometry import newton_schulz

    torch.manual_seed(0)
    x = torch.randn(64, 256, dtype=torch.float64)
    sv = {s: torch.linalg.svdvals(newton_schulz(x, schedule=s)) for s in ("cubic", "relaxed_cubic", "quintic")}
    assert 0.774 <= sv["relaxed_cubic"].min() and sv["relaxed_cubic"].max() <= 1.3 + 1e-9
    assert 0.6 <= sv["quintic"].min() and sv["quintic"].max() <= 1.21
    assert sv["cubic"].max() <= 1.0 and sv["cubic"].min() < 0.5       # the classical cubic lags
    assert newton_schulz(x.t(), schedule="relaxed_cubic").shape == (256, 64)

    # The quintic matches Keller Jordan's reference implementation.
    def reference(g, steps=5):
        a, b, c = 3.4445, -4.7750, 2.0315
        y = g / (g.norm() + 1e-7)
        for _ in range(steps):
            s = y @ y.t()
            y = a * y + (b * s + c * s @ s) @ y
        return y
    torch.testing.assert_close(newton_schulz(x, schedule="quintic"), reference(x))
    with pytest.raises(ValueError):
        newton_schulz(x, schedule="septic")


def test_snr_muon_ns_schedule():
    w = torch.nn.Parameter(torch.zeros(16, 8))
    with pytest.raises(ValueError):
        SNRMuon([w], ns_schedule="septic")
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 1))
    x, y = torch.randn(64, 8), torch.randn(64, 1)
    for schedule in ("relaxed_cubic", "quintic"):
        opt = SNRMuon(model.parameters(), lr=1e-2, ns_schedule=schedule, noise_scale="column")
        losses = []
        for _ in range(30):
            opt.zero_grad()
            loss = ((model(x) - y) ** 2).mean()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        assert losses[-1] < losses[0]
