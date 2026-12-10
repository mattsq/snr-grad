"""
A lighter gate variance state: factored like Adafactor's second moment.

Every gated parameter keeps three full-size buffers: the first moment, the denominator's
second moment and the gate's variance EMA, 1.5 times AdamW's optimizer memory. The best
``SNRMuon`` setting already measures noise per column (NAMO-D), which suggests the gate
may not need one variance per entry. This benchmark stores the gate variance of matrices
whose moments are per coordinate in two ways (``gate_variance=``):

  full      one value per entry (the default)
  factored  EMAs of the row and column means of the squared deviation, rebuilt as their
            rank-one product (Adafactor's reconstruction of the second moment)

The first run also tried one value per row and one per column (broadcast). Both were
worse than "factored" on the stationary tasks (per column 1.06x full for SNRMuon), and
were dropped.

for ``SNRAdamW`` and ``SNRMuon(noise_scale="column", betas=(0.95, 0.99))`` on the tasks of
``benchmark_accumulation_variance.py`` (the five of ``benchmark_matrix_defaults.py`` plus
the drifting and switching regressions), 8 learning rates, 3 seeds, and reports the
optimizer state size of each setting.

Usage:
  python benchmark_factored_variance.py            # full run
  python benchmark_factored_variance.py --quick    # smoke test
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

from benchmark_accumulation_variance import EVAL_EVERY, MATRIX_TASKS, STEPS, TASKS, make_task, score_curve
from snr_grad import SNRAdamW, SNRMuon

OPTIMIZERS = {
    "SNRAdamW": (SNRAdamW, {}),
    "SNRMuon column": (SNRMuon, dict(noise_scale="column", betas=(0.95, 0.99))),
}
MODES = ["full", "factored"]
LRS = [3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]


def state_bytes(opt) -> int:
    return sum(v.numel() * v.element_size() for s in opt.state.values() for v in s.values()
               if isinstance(v, torch.Tensor))


def run_one(job: tuple) -> dict:
    opt_name, mode, lr, task, seed, steps = job
    torch.set_num_threads(1)
    model, next_batch, loss_fn, metric = make_task(task, seed)
    cls, options = OPTIMIZERS[opt_name]
    opt = cls(model.parameters(), lr=lr, gate_variance=mode, **options)
    curve: list[float] = []
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model, next_batch(step))
        if not torch.isfinite(loss):
            curve.append(float("inf"))
            break
        loss.backward()
        opt.step()
        if step % EVAL_EVERY[task] == 0 or step == steps:
            value = metric(model)
            curve.append(value if math.isfinite(value) else float("inf"))
    final = score_curve(task, curve) if math.isfinite(curve[-1]) else float("inf")
    return dict(opt=opt_name, mode=mode, lr=lr, task=task, seed=seed, final=final, curve=curve,
                state_bytes=state_bytes(opt),
                param_bytes=sum(p.numel() * p.element_size() for p in model.parameters()))


def summarize(runs: list[dict]) -> dict:
    table: dict = {}
    memory: dict = {}
    for r in runs:
        table.setdefault((r["opt"], r["task"], r["mode"], r["lr"]), []).append(r["final"])
        memory[(r["opt"], r["task"], r["mode"])] = r["state_bytes"] / r["param_bytes"]
    summary: dict = {}
    for opt_name in OPTIMIZERS:
        per_task: dict = {}
        for task in TASKS:
            per_mode = {}
            for mode in MODES:
                means = {lr: sum(v) / len(v) for lr in LRS if (v := table.get((opt_name, task, mode, lr)))}
                if not means:
                    continue
                best_lr = min(means, key=means.get)
                values = table[(opt_name, task, mode, best_lr)]
                mean = means[best_lr]
                sem = (sum((v - mean) ** 2 for v in values) / max(len(values) - 1, 1) / len(values)) ** 0.5 \
                    if math.isfinite(mean) else float("nan")
                per_mode[mode] = dict(best_lr=best_lr, mean=mean, sem=sem, by_lr=means,
                                      state_per_param=memory[(opt_name, task, mode)])
            if per_mode:
                per_task[task] = per_mode
        vs_full = {}
        for mode in MODES:
            for group, tasks in (("stationary", MATRIX_TASKS), ("non-stationary", ["drift", "switch"]),
                                 ("all", TASKS)):
                logs = [math.log(per_task[t][mode]["mean"] / per_task[t]["full"]["mean"])
                        for t in tasks if t in per_task and mode in per_task[t]]
                vs_full[f"{mode} | {group}"] = math.exp(sum(logs) / len(logs)) if logs else float("nan")
        summary[opt_name] = dict(tasks=per_task, vs_full=vs_full)
    return summary


def report(summary: dict, seeds: list[int]) -> str:
    lines = ["# Factored gate variance", "",
             f"Seeds: {len(seeds)}. Learning rates: {', '.join(f'{lr:g}' for lr in LRS)}. Each cell: mean ± "
             "standard error over seeds at the setting's best learning rate (lower is better), and the "
             "optimizer state in bytes per parameter byte. vs full: geometric mean over the task group of "
             "the cell divided by the full cell (below 1 = better).", ""]
    for opt_name, s in summary.items():
        lines += [f"## {opt_name}", "", "| Task | " + " | ".join(MODES) + " |", "|---|" + "---|" * len(MODES)]
        for task, per_mode in s["tasks"].items():
            best = min(c["mean"] for c in per_mode.values())
            cells = []
            for mode in MODES:
                c = per_mode[mode]
                cell = f"{c['mean']:.4g} ± {c['sem']:.2g} (lr {c['best_lr']:g}; state {c['state_per_param']:.2f}x)"
                cells.append(f"**{cell}**" if c["mean"] == best else cell)
            lines.append(f"| {task} | " + " | ".join(cells) + " |")
        for group in ("stationary", "non-stationary", "all"):
            lines.append(f"| **vs full, {group}** | "
                         + " | ".join(f"{s['vs_full'][f'{m} | {group}']:.3f}" for m in MODES) + " |")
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
    jobs = [(o, mode, lr, task, seed, 100 if args.quick else STEPS[task])
            for o, mode, lr, task, seed in itertools.product(OPTIMIZERS, MODES, LRS, TASKS, seeds)]
    jobs.sort(key=lambda j: -j[5])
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
        (args.out / "factored_variance.md").write_text(text + "\n")
        with open(args.out / "factored_variance_results.json", "w") as f:
            json.dump(dict(lrs=LRS, seeds=seeds, modes=MODES, summary=summary, runs=runs), f, indent=1)


if __name__ == "__main__":
    main()
