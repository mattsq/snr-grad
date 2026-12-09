"""Paired regression study of the SNR gate and centered denominator.

Run from the repository root with PYTHONPATH=src. Each tensor row is a separate
seed; all optimizer operations here are coordinatewise, so batching seeds only
removes Python overhead. Selection uses dev seeds and scoring uses fresh seeds.
"""

import argparse
import json
from itertools import product
from pathlib import Path

import torch

from benchmark_variance_estimators import Config, DRIFT_PRESET, SWITCH_PRESET, make_targets
from snr_grad import SNRAdamW


def regression(task, seeds, rates, dev_seeds, record_curves=False):
    """Select each arm's rate on dev seeds and score it on the rest.

    With record_curves, each result also holds the held-out mean excess MSE
    after every update at the selected rate. Recording does not change the
    optimization or the scores.
    """
    moving = task in ("drift", "switch")
    preset = {"drift": DRIFT_PRESET, "switch": SWITCH_PRESET}.get(task, {"n_steps": 5000})
    cfg = Config(task=task, **preset)
    targets = [make_targets(cfg, seed)[0] for seed in seeds]
    weights = torch.stack([target(0) for target in targets])
    if task == "dense":
        dense = torch.stack([torch.randn(cfg.d, generator=torch.Generator().manual_seed(2000 + s))
                             for s in seeds])
        weights = dense * (weights.norm(dim=1) / dense.norm(dim=1)).unsqueeze(1)

    def draw(shape, offset):
        return torch.stack([torch.randn(*shape, generator=torch.Generator().manual_seed(offset + s))
                            for s in seeds])

    features = draw((cfg.n_train, cfg.d), 3000)
    fixed_labels = torch.bmm(features, weights.unsqueeze(2)).squeeze(2) + cfg.sigma_noise * draw((cfg.n_train,), 4000)
    batch_rng = [torch.Generator().manual_seed(5000 + s) for s in seeds]
    label_rng = [torch.Generator().manual_seed(6000 + s) for s in seeds]
    rows = torch.arange(len(seeds))[:, None]

    # The first arm retains the repo benchmark's original beta2; the factorial
    # arms share beta1 = beta2 = .95. Exact routes add one probe per minibatch.
    arms = [("original SNRAdamW", "adam", "snr", False, False, (cfg.beta1, .999))]
    for denom, gate in product(("adam", "centered"), ("none", "snr")):
        arms.append((f"{denom}/{gate}", denom, gate, False, False, (.95, .95)))
    if moving:
        arms.extend([("original SNRAdamW/exact-gate", "adam", "snr", True, False, (cfg.beta1, .999)),
                     ("adam/snr/exact-gate", "adam", "snr", True, False, (.95, .95))])
        for gate_probe, denom_probe in [(True, False), (False, True), (True, True)]:
            source = ("both" if gate_probe and denom_probe else "gate" if gate_probe else "denominator")
            arms.append((f"centered/snr/exact-{source}", "centered", "snr", gate_probe, denom_probe, (.95, .95)))

    all_params, groups = [], []
    for (name, denom, gate, gp, dp, betas), lr in product(arms, rates):
        p = torch.nn.Parameter(torch.zeros_like(weights))
        groups.append(dict(params=[p], lr=lr, denominator=denom, gate=gate, betas=betas))
        all_params.append((p, gp, dp))
    opt = SNRAdamW(groups, alpha="online" if moving else "finite", batch_size=cfg.batch_size,
                   dataset_size=cfg.n_train, lambda_pop=cfg.lambda_pop, rho=cfg.rho)
    scores, trace = [], []
    for t in range(cfg.n_steps):
        idx = torch.stack([torch.randint(cfg.n_train, (cfg.batch_size,), generator=g) for g in batch_rng])
        x = features[rows, idx]
        if moving:
            weights = torch.stack([target(t) for target in targets])
            noise = torch.stack([torch.randn(cfg.batch_size, generator=g) for g in label_rng])
            y = torch.bmm(x, weights.unsqueeze(2)).squeeze(2) + cfg.sigma_noise * noise
        else:
            y = fixed_labels[rows, idx]
        gate_vars, denom_vars = {}, {}
        for p, gp, dp in all_params:
            residual = torch.bmm(x, p.detach().unsqueeze(2)).squeeze(2) - y
            p.grad = torch.bmm((2 * residual / cfg.batch_size).unsqueeze(1), x).squeeze(1)
            if gp or dp:
                gradients = (2 * residual).unsqueeze(2) * x
                variance = gradients.var(dim=1, unbiased=True) / cfg.batch_size
                if gp:
                    gate_vars[p] = variance
                if dp:
                    denom_vars[p] = variance
        opt.step(grad_variances=gate_vars, denominator_variances=denom_vars)
        # Exact population excess MSE under independent standard normal features.
        scored = ((task == "drift" and t >= cfg.n_steps - 2 * cfg.drift_period)
                  or (task == "switch" and t >= cfg.switch_step)
                  or (not moving and t == cfg.n_steps - 1))
        if scored or record_curves:
            error = torch.stack([(p.detach() - weights).square().sum(1) for p, _, _ in all_params])
            if scored:
                scores.append(error)
            if record_curves:
                trace.append(error)
    by_seed = torch.stack(scores).mean(0).reshape(len(arms), len(rates), len(seeds))
    if not torch.isfinite(by_seed).all():
        raise ValueError(f"Non-finite results on {task}")
    if record_curves:
        trace = torch.stack(trace).reshape(cfg.n_steps, len(arms), len(rates), len(seeds))
    results = {}
    for index, ((name, *_), losses) in enumerate(zip(arms, by_seed)):
        best = int(losses[:, :dev_seeds].mean(1).argmin())
        held = losses[best, dev_seeds:]
        results[name] = dict(lr=rates[best], mean=float(held.mean()), heldout=held.tolist(),
                             dev_by_lr=losses[:, :dev_seeds].mean(1).tolist())
        if record_curves:
            results[name]["curve"] = trace[:, index, best, dev_seeds:].mean(1).tolist()
    return dict(task=task, steps=cfg.n_steps, rates=rates, dev_seeds=seeds[:dev_seeds],
                eval_seeds=seeds[dev_seeds:], results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("sparse", "dense", "drift", "switch"))
    parser.add_argument("--dev-seeds", type=int, default=4)
    parser.add_argument("--eval-seeds", type=int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.dev_seeds, args.eval_seeds) < 1:
        parser.error("both seed sets must be nonempty")
    torch.set_num_threads(1)
    rates = ([.001, .003, .01, .03, .1, .3, 1.] if args.task in ("drift", "switch")
             else [.00003, .0001, .0003, .001, .003, .01])
    seeds = list(range(args.dev_seeds)) + list(range(100, 100 + args.eval_seeds))
    result = regression(args.task, seeds, rates, args.dev_seeds)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, row in result["results"].items():
        print(f"{name:32s}  LR {row['lr']:.5f}  loss {row['mean']:.5f}")


if __name__ == "__main__":
    main()
