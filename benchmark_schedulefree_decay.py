"""
Where should schedule-free weight decay act: at the gradient point ``y`` or the base
iterate ``z``?

SF-NorMuon (Apte et al., arXiv:2605.23061) reports that decay at ``y``, the choice of
Defazio et al., eventually diverges in long runs, while decay at ``z`` stays stable. This
benchmark trains the ResNet-MLP of ``benchmark_schedulefree.py`` on a fresh minibatch
every step (an online stream, as in pretraining) for a long horizon and compares
``ScheduleFreeConfig(weight_decay_at="y")`` with ``weight_decay_at="z"`` for
``SNRAdamW`` and ``SNRMuon``.

It logs the test loss at the averaged iterate ``x``, the norm of ``z`` and the gap
``||z - x|| / ||x||``. Results go to ``benchmarks/schedulefree_decay_results.json``.

    python benchmark_schedulefree_decay.py            # full run
    python benchmark_schedulefree_decay.py --quick    # smoke test
"""

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
import torch.nn as nn

from benchmark_schedulefree import BenchmarkConfig, ResNetMLP, make_dataset
from snr_grad import ScheduleFreeConfig, SNRAdamW, SNRMuon

OPTIMIZERS = {"SNRAdamW": SNRAdamW, "SNRMuon": SNRMuon}


def _norms(model, opt):
    """Return (||z||, ||z - x|| / ||x||) over all parameters, without changing modes."""
    z_sq = gap_sq = x_sq = 0.0
    beta = opt.param_groups[0]["schedule_free"]["beta"]
    for group in opt.param_groups:
        for p in group["params"]:
            z = opt.state[p].get("z")
            if z is None:
                continue
            # y = (1 - beta) z + beta x  =>  x = (y - (1 - beta) z) / beta
            x = (p.data - (1 - beta) * z) / beta
            z_sq += float(z.pow(2).sum())
            gap_sq += float((z - x).pow(2).sum())
            x_sq += float(x.pow(2).sum())
    return math.sqrt(z_sq), math.sqrt(gap_sq) / max(math.sqrt(x_sq), 1e-12)


def run(job):
    name, where, lr, wd, seed, n_steps, log_every = job
    torch.set_num_threads(1)
    cfg = BenchmarkConfig()
    X_test, y_test = make_dataset(cfg.test_size, cfg.d_signal, cfg.d_noise, cfg.num_classes, seed=9999)
    torch.manual_seed(seed + 1000)
    model = ResNetMLP(cfg.d_signal + cfg.d_noise, cfg.hidden_features, cfg.num_classes, cfg.depth)
    opt = OPTIMIZERS[name](model.parameters(), lr=lr, weight_decay=wd,
                           schedule_free=ScheduleFreeConfig(weight_decay_at=where))
    opt.train()
    crit = nn.CrossEntropyLoss()
    data_gen = torch.Generator().manual_seed(seed)
    log = []
    diverged = False
    t0 = time.time()
    for step in range(1, n_steps + 1):
        X_b, y_b = make_dataset(cfg.batch_size, cfg.d_signal, cfg.d_noise, cfg.num_classes,
                                seed=int(torch.randint(0, 10**6, (1,), generator=data_gen)))
        opt.zero_grad(set_to_none=True)
        loss = crit(model(X_b), y_b)
        if not torch.isfinite(loss):
            diverged = True
            break
        loss.backward()
        opt.step()
        if step % log_every == 0 or step == n_steps:
            z_norm, gap = _norms(model, opt)
            opt.eval()
            with torch.no_grad():
                test_loss = float(crit(model(X_test), y_test))
            opt.train()
            log.append(dict(step=step, train_loss=float(loss.detach()), test_loss=test_loss,
                            z_norm=z_norm, gap=gap))
            if not math.isfinite(test_loss) or not math.isfinite(z_norm):
                diverged = True
                break
    return dict(optimizer=name, weight_decay_at=where, lr=lr, weight_decay=wd, seed=seed,
                diverged=diverged, seconds=time.time() - t0, log=log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--wd", type=float, nargs="+", default=[0.1])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--optimizers", nargs="+", default=list(OPTIMIZERS), choices=list(OPTIMIZERS))
    ap.add_argument("--out", default="benchmarks/schedulefree_decay_results.json")
    args = ap.parse_args()
    steps, seeds = (300, 1) if args.quick else (args.steps, args.seeds)
    lrs = {"SNRAdamW": [3e-3, 1e-2], "SNRMuon": [3e-3, 1e-2]}
    jobs = [(name, where, lr, wd, seed, steps, max(steps // 40, 1))
            for name in args.optimizers for lr in lrs[name] for wd in args.wd
            for seed in range(seeds) for where in ("y", "z")]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(run, jobs))
    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps(dict(steps=steps, results=results), indent=1))

    print(f"{'optimizer':9} {'lr':>6} {'wd':>5} {'at':>2} | {'final test':>10} {'best test':>9} "
          f"{'z norm':>8} {'gap':>6} {'div':>3}")
    keys = sorted({(r["optimizer"], r["lr"], r["weight_decay"], r["weight_decay_at"]) for r in results})
    for key in keys:
        rs = [r for r in results if (r["optimizer"], r["lr"], r["weight_decay"], r["weight_decay_at"]) == key]
        mean = lambda f: sum(f(r) for r in rs) / len(rs)
        print(f"{key[0]:9} {key[1]:6.0e} {key[2]:5.2f} {key[3]:>2} | "
              f"{mean(lambda r: r['log'][-1]['test_loss']):10.4f} "
              f"{mean(lambda r: min(e['test_loss'] for e in r['log'])):9.4f} "
              f"{mean(lambda r: r['log'][-1]['z_norm']):8.1f} "
              f"{mean(lambda r: r['log'][-1]['gap']):6.3f} {sum(r['diverged'] for r in rs):3d}")


if __name__ == "__main__":
    main()
