"""Fixed-checkpoint batch scaling and independently rotated gradient-noise experiments."""
import argparse
import json
import math
from pathlib import Path

import torch

from snr_grad import RotatedSNRAdamW, SNRAdamW


@torch.no_grad()
def batch_scaling():
    # Fixed population gradient and diagonal per-example covariance. Paired
    # histories across B isolate the scaling. Freeze weights with lr=0 while
    # fitting moments, then fork one checkpoint into independent next updates.
    beta = .95
    mean = torch.tensor([1., .5, -.25, .25], dtype=torch.float64)
    std = torch.tensor([.5, 1., 2., 4.], dtype=mean.dtype)
    result = []
    for seed in range(8):
        rng = torch.Generator().manual_seed(seed)
        history = torch.randn(300, len(mean), generator=rng, dtype=mean.dtype)
        draws = torch.randn(4096, len(mean), generator=rng, dtype=mean.dtype)
        for batch in (4, 16, 64, 256):
            noise_std = std / math.sqrt(batch)
            grads = mean + draws * noise_std
            p = torch.nn.Parameter(torch.zeros_like(mean))
            opt = SNRAdamW([p], denominator="centered", gate="none", lr=0, betas=(beta, beta))
            for noise in history:
                p.grad = mean + noise * noise_std
                opt.step()
            state = opt.state[p]
            raw_mean = beta * state["exp_avg"] + (1 - beta) * grads
            next_mean = raw_mean / (1 - beta ** (state["step"] + 1))
            updates = {"oracle": grads / noise_std,
                       "frozen_centered": next_mean / (state["centered_var"].sqrt() + 1e-8)}
            for gate in ("none", "snr"):
                # Every row starts at the same checkpoint with its own next gradient.
                clone = torch.nn.Parameter(p.expand_as(grads).clone())
                branch = SNRAdamW([clone], denominator="centered", gate=gate, lr=1, betas=(beta, beta))
                branch.state[clone] = {k: v.expand_as(clone).clone() if isinstance(v, torch.Tensor) else v
                                       for k, v in state.items()}
                clone.grad = grads
                branch.step()
                updates["live_" + gate] = -clone.detach()
            for method, update in updates.items():
                result.append(dict(seed=seed, batch=batch, method=method,
                                   mean_norm=float(update.mean(0).norm()),
                                   noise_trace=float(update.var(0, unbiased=True).sum())))
    return result


@torch.no_grad()
def basis_run(noises, target, axis, method, lr):
    p = torch.nn.Parameter(torch.zeros_like(target))
    settings = dict(lr=lr, gate="snr", betas=(.9, .95))
    if method == "coordinate":
        opt = SNRAdamW([p], **settings)
    else:
        opt = RotatedSNRAdamW([p], basis_statistic=method, basis_update_interval=20, **settings)
    tail, alignment = [], None
    for step, noise in enumerate(noises, 1):
        p.grad = p - target + noise
        opt.step()
        if step == 40 and method != "coordinate":
            state = opt.state[p]
            # Squared cosine of the leading learned row axis to the true noisy axis.
            alignment = float((state["QL"][:, -1] @ axis).square())
        if step > len(noises) - 50:
            tail.append(float(.5 * (p - target).square().sum()))
    return sum(tail) / len(tail), alignment


def rotated_noise():
    dims = 6
    target = torch.zeros(dims, dims)
    target[0, 0] = 4
    dev, evaluation = list(range(4)), list(range(100, 108))
    rates = [.003, .01, .03, .1, .3, 1.]
    rows = []
    for seed in dev + evaluation:
        draws = torch.randn(400, dims, dims, generator=torch.Generator().manual_seed(seed))
        for angle in (0, 45, 90):
            axis = torch.zeros(dims)
            axis[:2] = torch.tensor([math.cos(math.radians(angle)), math.sin(math.radians(angle))])
            # Same eigenvalues for every angle. Rotate both factors of the
            # noise covariance while the loss Hessian and sparse target stay fixed.
            factor = .3 * torch.eye(dims) + 1.7 * torch.outer(axis, axis)
            noise = factor @ draws @ factor.T
            for method in ("coordinate", "second_moment", "covariance"):
                for lr in rates:
                    loss, alignment = basis_run(noise, target, axis, method, lr)
                    rows.append(dict(seed=seed, angle=angle, method=method, lr=lr,
                                     loss=loss, row_alignment_at_40=alignment))
    return dict(dev_seeds=dev, eval_seeds=evaluation, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["batch", "basis"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = batch_scaling() if args.experiment == "batch" else rotated_noise()
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
