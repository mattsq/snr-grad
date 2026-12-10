"""The shared curvature-proxy interface: params, counted calls, flat products, subspace."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from snr_grad import (
    ActivationCurvature,
    CurvatureProxy,
    ExactQuadraticCurvature,
    GGNCurvature,
    HessianCurvature,
    LowRankCurvature,
    PreconditionedCurvature,
    QuadraticStabilitySimulator,
    SNRAdamW,
)
from snr_grad.curvature import CurvatureMetadata, flatten_params, unflatten_like


def _mlp():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(3, 4), nn.Tanh(), nn.Linear(4, 2)).double()
    x = torch.randn(10, 3, dtype=torch.float64)
    y = torch.randn(10, 2, dtype=torch.float64)
    return model, x, y


def _proxies():
    model, x, y = _mlp()
    params = list(model.parameters())
    loss = lambda out: F.mse_loss(out, y)  # noqa: E731
    ggn = GGNCurvature(model, x, loss)
    n = sum(p.numel() for p in params)
    a = torch.randn(n, n, dtype=torch.float64)
    exact = ExactQuadraticCurvature(params, a @ a.t())
    return {
        "exact": exact,
        "activation": ActivationCurvature.from_model(model, lambda m: m(x)),
        "ggn": ggn,
        "hessian": HessianCurvature(model, x, loss),
        "low_rank": LowRankCurvature.from_proxy(exact, params, rank=3),
        "preconditioned": PreconditionedCurvature(ggn, {p: torch.rand_like(p) for p in params}),
    }, params


@pytest.mark.parametrize("name", ["exact", "activation", "ggn", "hessian", "low_rank", "preconditioned"])
def test_every_proxy_shares_the_interface(name):
    proxies, params = _proxies()
    proxy = proxies[name]
    before = dict(proxy.metadata.cost)
    assert all(any(p is q for q in params) for p in proxy.params)
    torch.manual_seed(1)
    u = {p: torch.randn_like(p) for p in proxy.params}
    hu = proxy.matvec(u)
    quad = proxy.quad(u)
    assert quad == pytest.approx(sum(float((u[p] * hu[p]).sum()) for p in proxy.params), rel=1e-6)
    assert proxy.bilinear(u, u) == pytest.approx(quad, rel=1e-6)

    flat = flatten_params(u, proxy.params)
    assert torch.allclose(proxy.matvec_flat(flat), flatten_params(hu, proxy.params))
    # Any other layout gives the same product, rearranged.
    other = list(reversed(params))
    flat_other = flatten_params({p: u.get(p, torch.zeros_like(p)) for p in other}, other)
    out_other = unflatten_like(proxy.matvec_flat(flat_other, other), other)
    for p in proxy.params:
        assert torch.allclose(out_other[p], hu[p])

    cost = proxy.metadata.cost
    assert cost["quad_calls"] - before["quad_calls"] == 1
    assert cost["matvec_calls"] - before["matvec_calls"] == 4
    expected = proxy.eigenvectors if name == "low_rank" else None
    assert proxy.subspace() is expected


def test_subclass_needs_only_matvec():
    p = nn.Parameter(torch.zeros(3, dtype=torch.float64))

    class Diagonal(CurvatureProxy):
        def __init__(self):
            self.metadata = CurvatureMetadata(name="diag", psd=True)
            self.params = [p]

        def _matvec(self, update):
            return {q: 2.0 * u for q, u in update.items()}

    proxy = Diagonal()
    u = {p: torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)}
    assert proxy.quad(u) == pytest.approx(28.0)
    assert torch.equal(proxy.matvec_flat(u[p]), 2.0 * u[p])
    assert proxy.subspace() is None
    assert proxy.metadata.cost["quad_calls"] == 1 and proxy.metadata.cost["matvec_calls"] == 1


def test_simulator_takes_subspace_from_proxy():
    torch.manual_seed(0)
    p = nn.Parameter(torch.randn(6, dtype=torch.float64))
    h = torch.diag(torch.arange(1.0, 7.0, dtype=torch.float64))
    low = LowRankCurvature.from_proxy(ExactQuadraticCurvature([p], h), [p], rank=2)
    opt = SNRAdamW([p], lr=1e-2)
    sim = QuadraticStabilitySimulator([p], opt, low, {p: torch.ones(6, dtype=torch.float64)}, None)
    assert torch.equal(sim.subspace, low.eigenvectors)

    q = nn.Parameter(torch.randn(6, dtype=torch.float64))
    with pytest.raises(ValueError, match="different parameters"):
        QuadraticStabilitySimulator(
            [q], SNRAdamW([q], lr=1e-2), low, {q: torch.ones(6, dtype=torch.float64)}, None
        )
    explicit = QuadraticStabilitySimulator(
        [q], SNRAdamW([q], lr=1e-2), low, {q: torch.ones(6, dtype=torch.float64)}, None, subspace=None
    )
    assert explicit.subspace is None


@pytest.mark.parametrize("loss_name", ["mse_loss", "cross_entropy"])
def test_hessian_matches_dense_hessian_with_builtin_losses(loss_name):
    from torch.autograd.functional import hessian
    from torch.func import functional_call

    model, x, y = _mlp()
    params = list(model.parameters())
    names = [n for n, _ in model.named_parameters()]
    target = y if loss_name == "mse_loss" else y.softmax(dim=-1)
    loss = lambda out: getattr(F, loss_name)(out, target)  # noqa: E731

    def loss_of_flat(flat):
        d = unflatten_like(flat, params)
        return loss(functional_call(model, {n: d[p] for n, p in zip(names, params)}, (x,)))

    dense = hessian(loss_of_flat, flatten_params({p: p.detach() for p in params}, params))
    v = torch.randn(dense.shape[0], dtype=torch.float64)
    got = HessianCurvature(model, x, loss).matvec_flat(v)
    assert torch.allclose(got, dense @ v, atol=1e-12)
