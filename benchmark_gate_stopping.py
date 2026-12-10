"""
Can the gate's activity tell training when to stop, without a validation set?

The SNR gate passes a coordinate's update when its mean gradient stands out from the
minibatch noise. Once a model has fitted what generalizes and starts memorizing noise, the
per-example gradients disagree and the gate should close. If the gate's activity falls
around the point where test loss bottoms out, a rule on it could stop training without
holding out data.

This benchmark trains ``SNRAdamW`` and ``SNRMuon(noise_scale="column", betas=(0.95, 0.99))``
for 6000 steps (batch 32) on three finite-data tasks that overfit, records every 50 steps
the test loss, the full training loss, the mean gate, the fraction of coordinates with a
gate above 0.5 (from ``gate_for``) and the aggregate signal-to-noise ratio
``mean(m_hat^2) / mean(s_hat)``, then applies stopping rules to the recorded trajectories:

  train patience P       smoothed training loss has not improved by 0.1% for P evaluations
  validation patience P  the same on a held-out set of 200 examples with the same label
                         noise as the training set (standard practice; costs that data)
  <signal> drop r        smoothed signal has fallen below r times its running maximum
                         (signal: mean gate, active fraction, aggregate SNR)

Signals are smoothed with a moving average over evaluations (coefficient 0.8). A rule
that never fires stops at the end. Each rule is scored by its regret, the test loss at the
stop divided by the run's best test loss, minus one, and by the fraction of steps used.

Tasks (test metrics against clean targets):

  noisy_labels        MLP 32-128-128-10, 2000 examples, 20% of labels flipped
  noisy_labels_small  the same with 500 examples and 30% flipped (overfits harder)
  teacher_mlp         MLP 32-64-64-1 regression on 1000 noisy teacher outputs

Usage:
  python benchmark_gate_stopping.py            # full run
  python benchmark_gate_stopping.py --quick    # smoke test
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import statistics
import time
from multiprocessing import Pool
from pathlib import Path

import torch
import torch.nn.functional as F

from benchmark_matrix_defaults import _finite_batches, _mlp
from snr_grad import SNRAdamW, SNRMuon

OPTIMIZERS = {
    "SNRAdamW": (SNRAdamW, {}, [1e-3, 3e-3, 1e-2]),
    "SNRMuon column": (SNRMuon, dict(noise_scale="column", betas=(0.95, 0.99)), [1e-2, 3e-2, 1e-1]),
}
TASKS = ["noisy_labels", "noisy_labels_small", "teacher_mlp"]
STEPS, EVAL_EVERY, SMOOTH = 6000, 50, 0.8


def task_noisy_labels(seed: int, n: int, flip_rate: float):
    gen = torch.Generator().manual_seed(seed)
    centers = 0.6 * torch.randn(10, 32, generator=gen)

    def sample(k, noisy):
        labels = torch.randint(0, 10, (k,), generator=gen)
        x = centers[labels] + 2.0 * torch.randn(k, 32, generator=gen)
        if noisy:
            flip = torch.rand(k, generator=gen) < flip_rate
            labels = torch.where(flip, torch.randint(0, 10, (k,), generator=gen), labels)
        return x, labels
    x, y = sample(n, True)
    x_val, y_val = sample(200, True)
    x_test, y_test = sample(4000, False)
    torch.manual_seed(seed)
    model = _mlp([32, 128, 128, 10])

    def loss_on(m, xs, ys):
        with torch.no_grad():
            return float(F.cross_entropy(m(xs), ys))
    return model, _finite_batches(x, y, 32, gen), lambda m, b: F.cross_entropy(m(b[0]), b[1]), dict(
        train=lambda m: loss_on(m, x, y), val=lambda m: loss_on(m, x_val, y_val),
        test=lambda m: loss_on(m, x_test, y_test))


def task_teacher(seed: int):
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(10_000 + seed)
    teacher = _mlp([32, 32, 32, 1])
    with torch.no_grad():
        x_test = torch.randn(4000, 32, generator=gen)
        scale = 1.0 / teacher(x_test).std()
        y_test = scale * teacher(x_test)
        x, x_val = torch.randn(1000, 32, generator=gen), torch.randn(200, 32, generator=gen)
        y = scale * teacher(x) + 0.5 * torch.randn(1000, 1, generator=gen)
        y_val = scale * teacher(x_val) + 0.5 * torch.randn(200, 1, generator=gen)
    torch.manual_seed(seed)
    model = _mlp([32, 64, 64, 1])

    def loss_on(m, xs, ys):
        with torch.no_grad():
            return float(F.mse_loss(m(xs), ys))
    return model, _finite_batches(x, y, 32, gen), lambda m, b: F.mse_loss(m(b[0]), b[1]), dict(
        train=lambda m: loss_on(m, x, y), val=lambda m: loss_on(m, x_val, y_val),
        test=lambda m: loss_on(m, x_test, y_test))


def make_task(name: str, seed: int):
    if name == "noisy_labels":
        return task_noisy_labels(seed, 2000, 0.2)
    if name == "noisy_labels_small":
        return task_noisy_labels(seed, 500, 0.3)
    if name == "teacher_mlp":
        return task_teacher(seed)
    raise ValueError(name)


def run_one(job: tuple) -> dict:
    opt_name, lr, task, seed, steps = job
    torch.set_num_threads(1)
    model, next_batch, loss_fn, evals = make_task(task, seed)
    cls, options, _ = OPTIMIZERS[opt_name]
    opt = cls(model.parameters(), lr=lr, track_stats=True, **options)
    trace: dict[str, list[float]] = {k: [] for k in ("step", "train", "val", "test", "mean_gate",
                                                     "active", "snr")}
    gate_sum = m2_sum = s_sum = 0.0
    count = 0
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        loss_fn(model, next_batch(step)).backward()
        opt.step()
        st = opt.last_stats
        gate_sum += st.mean_gate
        m2_sum += st.mean_m2
        s_sum += st.mean_s_hat
        count += 1
        if step % EVAL_EVERY == 0:
            with torch.no_grad():
                gates = torch.cat([opt.gate_for(p).flatten() for p in model.parameters()])
            trace["step"].append(step)
            for key, fn in evals.items():
                trace[key].append(fn(model))
            # Averages over the steps since the last evaluation.
            trace["mean_gate"].append(gate_sum / count)
            trace["snr"].append(m2_sum / max(s_sum, 1e-30))
            trace["active"].append(float((gates > 0.5).float().mean()))
            gate_sum = m2_sum = s_sum = 0.0
            count = 0
    return dict(opt=opt_name, lr=lr, task=task, seed=seed, trace=trace)


# ---------------------------------------------------------------------------
# Stopping rules, applied to a recorded trajectory
# ---------------------------------------------------------------------------

def smooth(values: list[float]) -> list[float]:
    out, acc = [], None
    for v in values:
        acc = v if acc is None else SMOOTH * acc + (1 - SMOOTH) * v
        out.append(acc)
    return out


def patience_stop(values: list[float], patience: int, tol: float = 1e-3) -> int:
    best, since = float("inf"), 0
    for i, v in enumerate(smooth(values)):
        if v < best * (1 - tol):
            best, since = v, 0
        else:
            since += 1
            if since >= patience:
                return i
    return len(values) - 1


def drop_stop(values: list[float], ratio: float, warmup: int = 4) -> int:
    peak = -float("inf")
    for i, v in enumerate(smooth(values)):
        peak = max(peak, v)
        if i >= warmup and v < ratio * peak:
            return i
    return len(values) - 1


RULES = {
    "train patience 10": lambda t: patience_stop(t["train"], 10),
    "train patience 20": lambda t: patience_stop(t["train"], 20),
    "validation patience 10": lambda t: patience_stop(t["val"], 10),
    "mean gate drop 0.5": lambda t: drop_stop(t["mean_gate"], 0.5),
    "mean gate drop 0.25": lambda t: drop_stop(t["mean_gate"], 0.25),
    "active fraction drop 0.5": lambda t: drop_stop(t["active"], 0.5),
    "active fraction drop 0.25": lambda t: drop_stop(t["active"], 0.25),
    "aggregate SNR drop 0.25": lambda t: drop_stop(t["snr"], 0.25),
    "aggregate SNR drop 0.1": lambda t: drop_stop(t["snr"], 0.1),
    "never (run to the end)": lambda t: len(t["test"]) - 1,
}


def spearman(a: list[float], b: list[float]) -> float:
    def ranks(x):
        order = sorted(range(len(x)), key=x.__getitem__)
        r = [0.0] * len(x)
        for rank, i in enumerate(order):
            r[i] = float(rank)
        return r
    ra, rb = ranks(a), ranks(b)
    ma, mb = statistics.fmean(ra), statistics.fmean(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    var = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return cov / var if var else float("nan")


def summarize(runs: list[dict]) -> dict:
    rows = []
    for r in runs:
        t = r["trace"]
        test = t["test"]
        if not all(math.isfinite(v) for v in test):
            continue
        best_i = min(range(len(test)), key=test.__getitem__)
        entry = dict(opt=r["opt"], lr=r["lr"], task=r["task"], seed=r["seed"], best_step=t["step"][best_i],
                     overfit=test[-1] / test[best_i] - 1, rules={})
        for name, rule in RULES.items():
            i = rule(t)
            entry["rules"][name] = dict(step=t["step"][i], regret=test[i] / test[best_i] - 1,
                                        steps_used=t["step"][i] / t["step"][-1])
        # How each signal tracks the test loss over the run after its best point.
        tail = slice(best_i, len(test))
        for sig in ("mean_gate", "active", "snr"):
            entry[f"spearman_{sig}_after_best"] = spearman(t[sig][tail], test[tail]) if len(test) - best_i > 3 \
                else float("nan")
        rows.append(entry)
    table: dict = {}
    for group, keep in [(f"{o}, {task}", (lambda e, o=o, task=task: e["opt"] == o and e["task"] == task))
                        for o in OPTIMIZERS for task in TASKS] + [("all", lambda e: True)]:
        sel = [e for e in rows if keep(e)]
        if not sel:
            continue
        table[group] = dict(
            runs=len(sel), best_step=statistics.median(e["best_step"] for e in sel),
            overfit=statistics.fmean(e["overfit"] for e in sel),
            rules={name: dict(
                mean_regret=statistics.fmean(e["rules"][name]["regret"] for e in sel),
                median_regret=statistics.median(e["rules"][name]["regret"] for e in sel),
                worst_regret=max(e["rules"][name]["regret"] for e in sel),
                steps_used=statistics.fmean(e["rules"][name]["steps_used"] for e in sel))
                for name in RULES})
    return dict(rows=rows, table=table)


def report(summary: dict, n_seeds: int) -> str:
    lines = ["# Stopping on the gate's activity", "",
             f"{n_seeds} seeds, 3 learning rates per optimizer, {STEPS} steps, evaluation every {EVAL_EVERY}. "
             "Regret: test loss at the stop divided by the run's best test loss, minus one (lower is better). "
             "Steps used: the stop as a fraction of the run.", ""]
    t = summary["table"]
    lines += ["## All runs", "", "| Rule | mean regret | median regret | worst regret | steps used |",
              "|---|---|---|---|---|"]
    for name, v in t["all"]["rules"].items():
        lines.append(f"| {name} | {v['mean_regret']:.3f} | {v['median_regret']:.3f} | {v['worst_regret']:.3f} | "
                     f"{v['steps_used']:.2f} |")
    lines += ["", "## Mean regret by optimizer and task", "",
              "| Rule | " + " | ".join(g for g in t if g != "all") + " |", "|---|" + "---|" * (len(t) - 1)]
    for name in RULES:
        lines.append(f"| {name} | " + " | ".join(f"{t[g]['rules'][name]['mean_regret']:.3f}"
                                               for g in t if g != "all") + " |")
    lines.append("| *overfitting by the end* | " + " | ".join(f"{t[g]['overfit']:.3f}" for g in t if g != "all") + " |")
    lines.append("| *median best step* | " + " | ".join(f"{t[g]['best_step']:.0f}" for g in t if g != "all") + " |")
    rows = summary["rows"]
    lines += ["", "## Do the signals fall as test loss rises?", "",
              "Median Spearman correlation, after each run's best test loss, between the signal and the "
              "test loss (negative: the signal falls while test loss rises).", ""]
    for sig in ("mean_gate", "active", "snr"):
        vals = [e[f"spearman_{sig}_after_best"] for e in rows if math.isfinite(e[f"spearman_{sig}_after_best"])]
        lines.append(f"- {sig}: {statistics.median(vals):.2f} over {len(vals)} runs")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--quick", action="store_true", help="one seed, 600 steps")
    parser.add_argument("--out", type=Path, default=Path("benchmarks"))
    args = parser.parse_args()
    seeds = list(range(1 if args.quick else args.seeds))
    steps = 600 if args.quick else STEPS
    jobs = [(o, lr, task, seed, steps) for o in OPTIMIZERS for lr in OPTIMIZERS[o][2]
            for task, seed in itertools.product(TASKS, seeds)]
    start = time.time()
    with Pool(args.workers) as pool:
        runs = []
        for i, r in enumerate(pool.imap_unordered(run_one, jobs, chunksize=1), 1):
            runs.append(r)
            if i % 10 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} runs, {time.time() - start:.0f}s", flush=True)
    summary = summarize(runs)
    text = report(summary, len(seeds))
    print(text)
    if not args.quick:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "gate_stopping.md").write_text(text + "\n")
        with open(args.out / "gate_stopping_results.json", "w") as f:
            json.dump(dict(summary=summary, runs=runs), f)


if __name__ == "__main__":
    main()
