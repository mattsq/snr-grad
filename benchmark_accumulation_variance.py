"""
Free gate variance from gradient accumulation.

A training loop that accumulates ``K`` microbatch gradients into one step already holds
``K`` independent gradients of the same parameters. Their spread estimates the variance
of the minibatch mean gradient directly, which is what the SNR gate needs, at no extra
backward compute: the ``K`` backwards over ``B / K`` examples each are the accumulation
loop itself. ``backward_with_microbatch_variance`` computes exactly this.

``benchmark_variance_estimators.py`` tested the per-step split-batch estimate on one
sparse-regression task with ``SNRAdamW`` at one learning rate: it helped on drifting and
switching targets and slightly hurt on a stationary one, because a ``K``-sample estimate
is noisy. This benchmark asks whether accumulation variance should be the default
whenever a loop accumulates, on the five tasks of ``benchmark_matrix_defaults.py`` plus
the drifting and switching regressions, for ``SNRAdamW`` and the best ``SNRMuon``
configuration, each at its best learning rate. It also tests a smoothed version: an
exponential moving average of the within-batch estimates. That keeps the estimate free
of the drift that inflates the internal average ``(g_t - m_{t-1})^2`` while averaging
away most of the ``K``-sample noise.

Variance sources (every arm uses batch 32 per step and the same number of examples):

  ema               the optimizer's internal moving average (the current default)
  accum K           the split-batch estimate over K microbatches, fresh every step
  accum K, smooth r a moving average with coefficient r of the split-batch estimates

Usage:
  python benchmark_accumulation_variance.py            # full run
  python benchmark_accumulation_variance.py --quick    # smoke test
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import time
from multiprocessing import Pool
from pathlib import Path

import torch
import torch.nn as nn

from benchmark_matrix_defaults import make_task as make_matrix_task
from snr_grad import SNRAdamW, SNRMuon, backward_with_microbatch_variance

OPTIMIZERS = {
    "SNRAdamW": (SNRAdamW, {}),
    "SNRMuon column": (SNRMuon, dict(noise_scale="column", betas=(0.95, 0.99))),
}
# name -> (K microbatches or None for the internal average, smoothing coefficient or None)
SOURCES = {
    "ema": (None, None),
    "accum 2": (2, None),
    "accum 4": (4, None),
    "accum 8": (8, None),
    "accum 4, smooth 0.9": (4, 0.9),
    "accum 8, smooth 0.9": (8, 0.9),
    "accum 4, smooth 0.99": (4, 0.99),
}
LRS = [3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
MATRIX_TASKS = ["lowrank_rotated", "lowrank_aligned", "teacher_mlp", "noisy_labels", "markov_lm"]
TASKS = MATRIX_TASKS + ["drift", "switch"]
STEPS = {"lowrank_rotated": 1500, "lowrank_aligned": 1500, "teacher_mlp": 1500,
         "noisy_labels": 1500, "markov_lm": 800, "drift": 600, "switch": 600}
EVAL_EVERY = {t: 100 for t in MATRIX_TASKS} | {"drift": 10, "switch": 10}


# ---------------------------------------------------------------------------
# Non-stationary regressions (the presets of benchmark_variance_estimators.py)
# ---------------------------------------------------------------------------

def task_nonstationary(seed: int, kind: str):
    """Sparse linear regression whose target drifts (``kind="drift"``) or switches.

    Fresh label noise every step on a finite input set of 200 rows (d=200, 5 signal
    coordinates, noise SD 0.5). Metric: squared error against the noiseless current
    target on 5000 test inputs; the score averages it over the last 300 steps (the
    drift) or over the 300 steps after the switch (the recovery).
    """
    d, k, n_train, sigma, magnitude = 200, 5, 200, 0.5, 3.0
    gen = torch.Generator().manual_seed(seed)
    if kind == "drift":
        idx = torch.randperm(d, generator=gen)[:k]
        base = torch.randn(k, generator=gen) * magnitude
        phase = torch.rand(k, generator=gen) * 2 * math.pi

        def target(step):
            w = torch.zeros(d)
            w[idx] = base * (1.0 + 0.9 * torch.sin(2 * math.pi * step / 40 + phase))
            return w
    else:
        w_a, w_b = torch.zeros(d), torch.zeros(d)
        w_a[torch.randperm(d, generator=gen)[:k]] = torch.randn(k, generator=gen) * magnitude
        w_b[torch.randperm(d, generator=gen)[:k]] = torch.randn(k, generator=gen) * magnitude

        def target(step):
            return w_a if step < 300 else w_b
    x_train = torch.randn(n_train, d, generator=gen)
    x_test = torch.randn(5000, d, generator=torch.Generator().manual_seed(9999 + seed))
    batch_gen = torch.Generator().manual_seed(seed + 5)
    torch.manual_seed(seed + 1000)
    model = nn.Linear(d, 1, bias=False)
    nn.init.zeros_(model.weight)
    clock = {"step": 0}

    def next_batch(step):
        clock["step"] = step
        rows = torch.randint(n_train, (32,), generator=batch_gen)
        xb = x_train[rows]
        return xb, xb @ target(step) + sigma * torch.randn(32, generator=batch_gen)

    def loss_fn(m, batch):
        return ((m(batch[0]).squeeze(1) - batch[1]) ** 2).mean()

    def metric(m):
        with torch.no_grad():
            return float(((m(x_test).squeeze(1) - x_test @ target(clock["step"])) ** 2).mean())
    return model, next_batch, loss_fn, metric


def make_task(name: str, seed: int):
    if name in ("drift", "switch"):
        return task_nonstationary(seed, name)
    return make_matrix_task(name, seed)


def score_curve(task: str, curve: list[float]) -> float:
    """The run's final metric: last three evaluations, or the last 300 steps for drift/switch."""
    if task in ("drift", "switch"):
        tail = curve[-300 // EVAL_EVERY[task]:]
    else:
        tail = curve[-3:]
    return sum(tail) / len(tail)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_one(job: tuple) -> dict:
    opt_name, source, lr, task, seed, steps = job
    torch.set_num_threads(1)
    model, next_batch, loss_fn, metric = make_task(task, seed)
    cls, options = OPTIMIZERS[opt_name]
    opt = cls(model.parameters(), lr=lr, **options)
    num_splits, smooth = SOURCES[source]
    smoothed: dict = {}
    curve: list[float] = []
    start = time.perf_counter()
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        batch = next_batch(step)
        if num_splits is None:
            loss = loss_fn(model, batch)
            loss_value = float(loss)
            if math.isfinite(loss_value):
                loss.backward()
            variances = None
        else:
            loss_value, variances = backward_with_microbatch_variance(
                model, loss_fn, batch, num_splits=num_splits)
            if smooth is not None:
                for p, s in variances.items():
                    acc = smoothed.get(p)
                    smoothed[p] = s.clone() if acc is None else acc.mul_(smooth).add_(s, alpha=1 - smooth)
                # Bias correction is unnecessary: the average starts at the first estimate.
                variances = dict(smoothed)
        if not math.isfinite(loss_value):
            curve.append(float("inf"))
            break
        opt.step(grad_variances=variances)
        if step % EVAL_EVERY[task] == 0 or step == steps:
            value = metric(model)
            curve.append(value if math.isfinite(value) else float("inf"))
    final = score_curve(task, curve) if math.isfinite(curve[-1]) else float("inf")
    return dict(opt=opt_name, source=source, lr=lr, task=task, seed=seed, final=final,
                seconds=time.perf_counter() - start, curve=curve)


def summarize(runs: list[dict]) -> dict:
    """Best learning rate per (optimizer, task, source); scores relative to each task's best."""
    table: dict = {}
    seconds: dict = {}
    for r in runs:
        table.setdefault((r["opt"], r["task"], r["source"], r["lr"]), []).append(r["final"])
        seconds.setdefault((r["opt"], r["source"]), []).append(r["seconds"])
    summary: dict = {}
    for opt_name in OPTIMIZERS:
        per_task: dict = {}
        for task in TASKS:
            per_source = {}
            for source in SOURCES:
                means = {lr: sum(v) / len(v) for lr in LRS
                         if (v := table.get((opt_name, task, source, lr)))}
                if not means:
                    continue
                best_lr = min(means, key=means.get)
                values = table[(opt_name, task, source, best_lr)]
                mean = means[best_lr]
                sem = (sum((v - mean) ** 2 for v in values) / max(len(values) - 1, 1) / len(values)) ** 0.5 \
                    if math.isfinite(mean) else float("nan")
                per_source[source] = dict(best_lr=best_lr, mean=mean, sem=sem, by_lr=means)
            if per_source:
                per_task[task] = per_source
        vs_ema = {}
        for source in SOURCES:
            for group, tasks in (("stationary", MATRIX_TASKS), ("non-stationary", ["drift", "switch"]),
                                 ("all", TASKS)):
                logs = [math.log(per_task[t][source]["mean"] / per_task[t]["ema"]["mean"])
                        for t in tasks if t in per_task and source in per_task[t]]
                vs_ema[(source, group)] = math.exp(sum(logs) / len(logs)) if logs else float("nan")
        summary[opt_name] = dict(
            tasks=per_task,
            vs_ema={f"{s} | {g}": v for (s, g), v in vs_ema.items()},
            seconds={s: sum(v) / len(v) for (o, s), v in seconds.items() if o == opt_name})
    return summary


def report(summary: dict, seeds: list[int]) -> str:
    lines = ["# Gate variance from gradient accumulation", "",
             f"Seeds: {len(seeds)}. Learning rates: {', '.join(f'{lr:g}' for lr in LRS)}. Batch 32 per step "
             "in every arm. Each cell: mean ± standard error over seeds at the arm's best learning rate "
             "(lower is better). vs ema: geometric mean over the task group of the cell divided by the "
             "ema cell (below 1 = better than the internal moving average).", ""]
    for opt_name, s in summary.items():
        lines += [f"## {opt_name}", "", "| Task | " + " | ".join(SOURCES) + " |",
                  "|---|" + "---|" * len(SOURCES)]
        for task, per_source in s["tasks"].items():
            best = min(c["mean"] for c in per_source.values())
            cells = []
            for source in SOURCES:
                c = per_source.get(source)
                if c is None:
                    cells.append("-")
                    continue
                cell = f"{c['mean']:.4g} ± {c['sem']:.2g} (lr {c['best_lr']:g})"
                cells.append(f"**{cell}**" if c["mean"] == best else cell)
            lines.append(f"| {task} | " + " | ".join(cells) + " |")
        for group in ("stationary", "non-stationary", "all"):
            lines.append(f"| **vs ema, {group}** | "
                         + " | ".join(f"{s['vs_ema'][f'{src} | {group}']:.3f}" for src in SOURCES) + " |")
        lines.append("| seconds per run | " + " | ".join(f"{s['seconds'].get(src, float('nan')):.1f}"
                                                         for src in SOURCES) + " |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--quick", action="store_true", help="two learning rates, 100 steps, one seed")
    parser.add_argument("--out", type=Path, default=Path("benchmarks"))
    args = parser.parse_args()

    global LRS
    seeds = list(range(1 if args.quick else args.seeds))
    if args.quick:
        LRS = [1e-3, 1e-2]
    jobs = [(o, src, lr, task, seed, 100 if args.quick else STEPS[task])
            for o, src, lr, task, seed in itertools.product(OPTIMIZERS, SOURCES, LRS, TASKS, seeds)]
    # Longest jobs first, so the pool does not end on a straggler.
    jobs.sort(key=lambda j: -(j[5] * (SOURCES[j[1]][0] or 1)))
    start = time.time()
    with Pool(args.workers) as pool:
        runs = []
        for i, r in enumerate(pool.imap_unordered(run_one, jobs, chunksize=1), 1):
            runs.append(r)
            if i % 100 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} runs, {time.time() - start:.0f}s", flush=True)
    summary = summarize(runs)
    text = report(summary, seeds)
    print(text)
    if not args.quick:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "accumulation_variance.md").write_text(text + "\n")
        with open(args.out / "accumulation_variance_results.json", "w") as f:
            json.dump(dict(lrs=LRS, seeds=seeds, sources={k: list(v) for k, v in SOURCES.items()},
                           summary=summary, runs=runs), f, indent=1)


if __name__ == "__main__":
    main()
