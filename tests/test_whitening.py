import copy

import pytest
import torch

from snr_grad import RotatedSNRAdamW, SNRAdamW, compute_gate, frozen_update_map


@pytest.mark.parametrize("betas", [(0.8, 0.8), (0.7, 0.95)])
@pytest.mark.parametrize("gate", ["none", "snr"])
def test_centered_update_matches_weighted_history(betas, gate):
    p = torch.nn.Parameter(torch.tensor([1., -2.], dtype=torch.float64))
    opt = SNRAdamW([p], lr=.05, eps=.002, weight_decay=.1, gate=gate,
                   betas=betas, denominator="centered", centered_warmup=2)
    grads = torch.tensor([[1., -2.], [4., 1.], [2., 3.], [-1., -1.]], dtype=p.dtype)
    for t, grad in enumerate(grads, 1):
        prev = p.detach().clone()
        p.grad = grad
        opt.step()
        powers = torch.arange(t - 1, -1, -1, dtype=p.dtype)
        w1, w2 = (beta ** powers for beta in betas)
        m = (grads[:t] * (w1 / w1.sum())[:, None]).sum(0)
        center = (grads[:t] * (w2 / w2.sum())[:, None]).sum(0)
        variance = ((grads[:t] - center).square() * (w2 / w2.sum())[:, None]).sum(0)
        torch.testing.assert_close(opt.state[p]["centered_var"], variance)
        denom = (variance + center.square() if t <= 2 else variance).sqrt() + .002
        s = opt.state[p]["exp_grad_var"] / (1 - .99**t)
        q = compute_gate(m, s, gate=gate)
        torch.testing.assert_close(p, (1 - .05 * .1) * prev - .05 * q * m / denom)


def test_centered_recursion_resolves_small_variance_next_to_large_mean():
    p = torch.nn.Parameter(torch.zeros(1))
    opt = SNRAdamW([p], lr=0., denominator="centered", betas=(.9, .9))
    grads = torch.tensor([100_000., 100_001.] * 30)
    for g in grads:
        p.grad = g.reshape(1)
        opt.step()
    w = .9 ** torch.arange(len(grads) - 1, -1, -1, dtype=torch.float64)
    w /= w.sum()
    reference = (w * (grads - (w * grads).sum()).square()).sum()
    assert opt.state[p]["centered_var"].item() == pytest.approx(reference.item(), rel=.025)


@pytest.mark.parametrize("route_gate,route_denom", [(False, False), (True, False), (False, True), (True, True)])
def test_external_routes_warmup_and_fallback(route_gate, route_denom):
    p = torch.nn.Parameter(torch.tensor([0.], dtype=torch.float64))
    opt = SNRAdamW([p], lr=1., betas=(.5, .5), denominator="centered", centered_warmup=1)
    for t, value in enumerate([1., 3., -1.], 1):
        prev = p.detach().clone()
        p.grad = torch.full_like(p, value)
        gate_var, denom_var = torch.full_like(p, 7.), torch.full_like(p, 25.)
        use_gate = route_gate and t < 3
        use_denom = route_denom and t < 3
        opt.step(grad_variances={p: gate_var} if use_gate else None,
                 denominator_variances={p: denom_var} if use_denom else None)
        st = opt.state[p]
        m = st["exp_avg"] / (1 - .5**t)
        s = gate_var if use_gate else st["exp_grad_var"] / (1 - .99**t)
        denom = st["centered_var"] if not use_denom else denom_var
        if t == 1:
            denom = p.grad.square()
        torch.testing.assert_close(prev - p, compute_gate(m, s) * m / (denom.sqrt() + 1e-8))


@pytest.mark.parametrize("bad", [torch.ones(2), torch.tensor([-1.]), torch.tensor([float("nan")])])
def test_invalid_probe_is_atomic(bad):
    a, b = (torch.nn.Parameter(torch.zeros(1)) for _ in range(2))
    opt = SNRAdamW([a, b], denominator="centered")
    a.grad = torch.ones_like(a)
    b.grad = torch.ones_like(b)
    with pytest.raises(ValueError):
        opt.step(denominator_variances={b: bad})
    assert not opt.state and a.item() == b.item() == 0.


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_mixed_groups_checkpoint_and_probe(dtype):
    a = torch.nn.Parameter(torch.zeros(2, dtype=dtype))
    b = torch.nn.Parameter(a.detach().clone())
    opt = SNRAdamW([{"params": [a], "denominator": "centered", "centered_warmup": 2},
                    {"params": [b]}], gate="none")
    for step in (1, 2):
        a.grad = b.grad = torch.tensor([1.237, 3.58], dtype=dtype) * step
        opt.step()
    adapter = frozen_update_map(opt, gated=False)
    assert adapter.supported
    outputs = adapter({a: torch.ones_like(a), b: torch.ones_like(b)})
    assert torch.isfinite(outputs[a]).all()
    checkpoint = copy.deepcopy(opt.state_dict())
    replicas = [torch.nn.Parameter(p.detach().clone()) for p in (a, b)]
    resumed = SNRAdamW([{"params": [p]} for p in replicas])
    resumed.load_state_dict(checkpoint)
    original_low_dtype = opt.state[a]["centered_var"]
    assert original_low_dtype.dtype == resumed.state[replicas[0]]["centered_var"].dtype == torch.float32
    assert torch.equal(original_low_dtype, resumed.state[replicas[0]]["centered_var"])
    for p in [a, b] + replicas:
        p.grad = torch.tensor([2.1, -1.3], dtype=dtype)
    opt.step()
    resumed.step()
    for p, q in zip((a, b), replicas):
        assert torch.equal(p, q)


def test_checkpoint_before_centered_options_preserves_default_update():
    p = torch.nn.Parameter(torch.tensor([.5]))
    opt = SNRAdamW([p])
    p.grad = torch.ones_like(p)
    opt.step()
    saved = copy.deepcopy(opt.state_dict())
    for k in ("denominator", "centered_warmup"):
        del saved["param_groups"][0][k]
    q = torch.nn.Parameter(p.detach().clone())
    loaded = SNRAdamW([q], denominator="centered")
    loaded.load_state_dict(saved)
    q.grad = p.grad.clone()
    loaded.step()
    opt.step()
    assert torch.equal(p, q)


def test_rotated_covariance_tracks_centered_row_and_column_grams_across_rotations():
    p = torch.nn.Parameter(torch.zeros(3, 2))
    opt = RotatedSNRAdamW([p], basis_beta=.8, basis_update_interval=2, basis_statistic="covariance")
    generator = torch.Generator().manual_seed(18)
    history = torch.randn(6, 3, 2, generator=generator) + 6
    for t, grad in enumerate(history, 1):
        p.grad = grad
        opt.step()
        weights = (1 - .8) * .8 ** torch.arange(t - 1, -1, -1)
        mean = torch.einsum("t,tij->ij", weights / weights.sum(), history[:t])
        residual = history[:t] - mean
        for name, eq, d in [("L_cov", "t,tij,tkj->ik", 3), ("R_cov", "t,tij,tik->jk", 2)]:
            want = .8**t * torch.eye(d) + torch.einsum(eq, weights, residual, residual)
            torch.testing.assert_close(opt.state[p][name], want, atol=1e-5, rtol=2e-5)


def test_memory_guard_refills_centered_variance_and_caps_the_actual_step():
    from snr_grad import GuardedOptimizer, MemoryGuardConfig, adam_update_overshoot

    p = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    opt = SNRAdamW([p], gate="none", denominator="centered", centered_warmup=1)
    guarded = GuardedOptimizer(opt, MemoryGuardConfig(limit=2.))
    for _ in range(4):
        before = p.detach().clone()
        p.grad = torch.tensor([1., -3.], dtype=p.dtype)
        guarded.step()
        assert (before - p).abs().max() <= .00200001
        assert adam_update_overshoot(opt)[p] <= 2.00001
    assert (opt.state[p]["centered_var"] > 0).all()


def test_rotated_covariance_checkpoint_preserves_fp32_basis_for_bfloat16_leaf():
    p = torch.nn.Parameter(torch.zeros(2, 2, dtype=torch.bfloat16))
    opt = RotatedSNRAdamW([p], basis_statistic="covariance", basis_update_interval=2)
    p.grad = torch.tensor([[1., -1.], [2., .5]], dtype=p.dtype)
    opt.step()
    q = torch.nn.Parameter(p.detach().clone())
    resumed = RotatedSNRAdamW([q])
    resumed.load_state_dict(copy.deepcopy(opt.state_dict()))
    assert resumed.state[q]["basis_mean"].dtype == torch.float32
    q.grad = p.grad = -p.grad
    resumed.step()
    opt.step()
    assert torch.equal(p, q)


def test_ungated_adam_matches_torch_adamw_with_decay():
    p = torch.nn.Parameter(torch.tensor([.5, -.25], dtype=torch.float64))
    q = torch.nn.Parameter(p.detach().clone())
    settings = dict(lr=.07, betas=(.83, .96), eps=.002, weight_decay=.12)
    opt = SNRAdamW([p], gate="none", **settings)
    ref = torch.optim.AdamW([q], **settings)
    for grad in [[1., .5], [-.3, 0.], [0., 1.8]]:
        p.grad = q.grad = torch.tensor(grad, dtype=p.dtype)
        opt.step()
        ref.step()
        torch.testing.assert_close(p, q, rtol=1e-12, atol=1e-12)


def _weighted_variance(history, beta):
    """Mean and variance of ``history`` under normalized weights ``beta ** age``."""
    weights = beta ** torch.arange(len(history) - 1, -1, -1, dtype=history.dtype)
    weights = (weights / weights.sum()).reshape(-1, *([1] * (history.ndim - 1)))
    mean = (weights * history).sum(0)
    return mean, (weights * (history - mean).square()).sum(0)


@pytest.mark.parametrize("optimizer", ["mars", "rotated"])
@pytest.mark.parametrize("bad", [dict(denominator="median"), dict(centered_warmup=-1), dict(centered_warmup=1.5)])
def test_centered_options_are_validated(optimizer, bad):
    from snr_grad import MARSSNRAdamW

    cls = MARSSNRAdamW if optimizer == "mars" else RotatedSNRAdamW
    p = torch.nn.Parameter(torch.zeros(2, 2))
    with pytest.raises(ValueError):
        cls([p], **bad)
    with pytest.raises(ValueError):
        cls([{"params": [p], **bad}])


@pytest.mark.parametrize("gate", ["snr", "hard"])
def test_mars_centered_without_correction_matches_snradamw(gate):
    from snr_grad import MARSSNRAdamW

    generator = torch.Generator().manual_seed(5)
    weight, bias = torch.zeros(3, 4, dtype=torch.float64), torch.zeros(3, dtype=torch.float64)
    mine = [torch.nn.Parameter(t.clone()) for t in (weight, bias)]
    ref = [torch.nn.Parameter(t.clone()) for t in (weight, bias)]
    settings = dict(lr=.03, betas=(.8, .9), weight_decay=.1, gate=gate,
                    denominator="centered", centered_warmup=3)
    mars = MARSSNRAdamW(mine, gamma=0., mars_clip=None, **settings)
    plain = SNRAdamW(ref, **settings)
    for _ in range(8):
        for a, b in zip(mine, ref):
            a.grad = b.grad = torch.randn(a.shape, generator=generator, dtype=a.dtype) + 1
        mars.step()
        plain.step()
        for a, b in zip(mine, ref):
            torch.testing.assert_close(a, b)
            torch.testing.assert_close(mars.state[a]["centered_var"], plain.state[b]["centered_var"])
    assert "exp_avg_sq" not in mars.state[mine[0]]


def test_mars_centered_variance_is_taken_over_the_corrected_gradient():
    from snr_grad import MARSSNRAdamW

    gamma, beta1, beta2 = .3, .8, .9
    p = torch.nn.Parameter(torch.zeros(2, 3, dtype=torch.float64))
    opt = MARSSNRAdamW([p], lr=0., betas=(beta1, beta2), gamma=gamma, mars_clip=None,
                       denominator="centered")
    grads = torch.randn(6, 2, 3, generator=torch.Generator().manual_seed(9), dtype=p.dtype)
    corrected = [grads[0]]
    for t, grad in enumerate(grads, 1):
        if t > 1:
            corrected.append(grad + gamma * beta1 / (1 - beta1) * (grad - grads[t - 2]))
        p.grad = grad
        opt.step()
        mean, variance = _weighted_variance(torch.stack(corrected), beta2)
        torch.testing.assert_close(opt.state[p]["centered_mean"], mean)
        torch.testing.assert_close(opt.state[p]["centered_var"], variance)


def test_rotated_centered_matches_snradamw_before_the_first_basis_change():
    generator = torch.Generator().manual_seed(11)
    weight, bias = torch.zeros(3, 4), torch.zeros(3)
    mine = [torch.nn.Parameter(t.clone()) for t in (weight, bias)]
    ref = [torch.nn.Parameter(t.clone()) for t in (weight, bias)]
    settings = dict(lr=.03, betas=(.8, .9), weight_decay=.1, gate="snr",
                    denominator="centered", centered_warmup=3)
    rotated = RotatedSNRAdamW(mine, basis_update_interval=1000, **settings)
    plain = SNRAdamW(ref, **settings)
    for _ in range(8):
        for a, b in zip(mine, ref):
            a.grad = b.grad = torch.randn(a.shape, generator=generator) + 1
        rotated.step()
        plain.step()
        for a, b in zip(mine, ref):
            torch.testing.assert_close(a, b)
    torch.testing.assert_close(rotated.state[mine[0]]["centered_var_c"], plain.state[ref[0]]["centered_var"])
    assert "V_c" not in rotated.state[mine[0]]
    assert "exp_avg_sq" not in rotated.state[mine[1]]


@pytest.mark.parametrize("basis_statistic", ["second_moment", "covariance"])
def test_rotated_centered_mean_is_the_rotated_running_mean(basis_statistic):
    beta2 = .9
    p = torch.nn.Parameter(torch.zeros(3, 2))
    opt = RotatedSNRAdamW([p], lr=0., betas=(.8, beta2), basis_update_interval=2,
                          basis_statistic=basis_statistic, denominator="centered")
    history = torch.randn(7, 3, 2, generator=torch.Generator().manual_seed(4)) * 2 + 1
    for t, grad in enumerate(history, 1):
        p.grad = grad
        opt.step()
        st = opt.state[p]
        mean, _ = _weighted_variance(history[:t], beta2)
        torch.testing.assert_close(st["centered_mean_c"], st["QL"].t() @ mean @ st["QR"], atol=1e-5, rtol=1e-5)
        assert (st["centered_var_c"] >= 0).all()
    assert not torch.equal(opt.state[p]["QL"], torch.eye(3))


def test_memory_guard_caps_mars_centered_steps():
    from snr_grad import GuardedOptimizer, MARSSNRAdamW, MemoryGuardConfig, adam_update_overshoot

    p = torch.nn.Parameter(torch.zeros(2, 2, dtype=torch.float64))
    opt = MARSSNRAdamW([p], lr=.001, denominator="centered", centered_warmup=1)
    guarded = GuardedOptimizer(opt, MemoryGuardConfig(limit=2.))
    for _ in range(5):
        before = p.detach().clone()
        p.grad = torch.tensor([[1., -3.], [.5, 2.]], dtype=p.dtype)
        guarded.step()
        assert (before - p).abs().max() <= .00200001
        assert adam_update_overshoot(opt)[p] <= 2.00001
    assert (opt.state[p]["centered_var"] > 0).all()


@pytest.mark.parametrize("optimizer", ["mars", "rotated"])
def test_centered_checkpoint_keeps_fp32_statistics_for_bfloat16_leaves(optimizer):
    from snr_grad import MARSSNRAdamW

    cls = MARSSNRAdamW if optimizer == "mars" else RotatedSNRAdamW
    params = [torch.nn.Parameter(torch.zeros(2, 2, dtype=torch.bfloat16)),
              torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))]
    opt = cls(params, lr=.01, denominator="centered")
    for step in (1, 2):
        params[0].grad = torch.tensor([[1.237, -3.58], [2.1, .4]], dtype=torch.bfloat16) * step
        params[1].grad = torch.tensor([1.237, 3.58], dtype=torch.bfloat16) * step
        opt.step()
    names = {"mars": ("centered_var", "centered_var"), "rotated": ("centered_var_c", "centered_var")}[optimizer]
    for p, name in zip(params, names):
        assert opt.state[p][name].dtype == torch.float32
    replicas = [torch.nn.Parameter(p.detach().clone()) for p in params]
    resumed = cls(replicas)
    resumed.load_state_dict(copy.deepcopy(opt.state_dict()))
    for p, q, name in zip(params, replicas, names):
        assert torch.equal(opt.state[p][name], resumed.state[q][name])
        p.grad = q.grad = -p.grad
    opt.step()
    resumed.step()
    for p, q in zip(params, replicas):
        assert torch.equal(p, q)
