"""
Raise the batch size when the SNR gate closes.

``benchmark_gate_stopping.py`` found that the gate's activity collapses early, when the
fast learning ends, and not when overfitting begins. A closing gate means minibatch noise
now dominates most coordinates' mean gradients, which is the usual argument for a larger
batch. This benchmark doubles the batch when the gate closes and compares that with fixed
batches and two predetermined schedules, at the same number of training examples:

  fixed 32, fixed 128  constant batch
  step ramp            32, then 64 after a third of the examples, then 128 after two thirds
  distance ramp        batch 32 * (d / d0)^2 rounded down to 32, 64, 128 or 256 and never
                       lowered, where d is the distance from initialization and d0 that
                       distance after the first 10% of examples (after Fazla et al.,
                       arXiv:2610.02355, whose scheduler raises the batch as the iterate moves
                       away from initialization)
  gate trigger         after the first 10% of examples, double the batch (up to 256) when the
                       mean gate, smoothed over steps (coefficient 0.98), falls below half of
                       its peak since the last change; at most one change per 50 steps

The batch is built from 32-example chunks of each task's own sampler, so every schedule
sees the same examples in the same order. Tasks and metrics are those of
``benchmark_matrix_defaults.py`` (lower is better), each with its usual example budget
(1500 chunks of 32, or 800 for markov_lm). Learning rates: 4 per optimizer, best per
schedule; the learning rate is not changed with the batch.

Usage:
  python benchmark_gate_batch.py            # full run
  python benchmark_gate_batch.py --quick    # smoke test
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

from benchmark_matrix_defaults import STEPS as CHUNKS, TASKS, make_task
from snr_grad import SNRAdamW, SNRMuon

OPTIMIZERS = {
    "SNRAdamW": (SNRAdamW, {}, [1e-3, 3e-3, 1e-2, 3e-2]),
    "SNRMuon column": (SNRMuon, dict(noise_scale="column", betas=(0.95, 0.99)), [1e-2, 3e-2, 1e-1, 3e-1]),
}
SCHEDULES = ["fixed 32", "fixed 128", "step ramp", "distance ramp", "gate trigger"]
RUNGS = [1, 2, 4, 8]         # chunks of 32 per step
EVAL_CHUNKS = 100


class Schedule:
    def __init__(self, name: str, total: int, model) -> None:
        self.name, self.total = name, total
        self.k = 4 if name == "fixed 128" else 1
        self.init = [p.detach().clone() for p in model.parameters()]
        self.d0 = None
        self.peak = -math.inf
        self.smoothed = None
        self.last_change = 0

    def chunks(self, used: int, step: int, model, opt) -> int:
        if self.name == "step ramp":
            self.k = 1 if used < self.total / 3 else 2 if used < 2 * self.total / 3 else 4
        elif self.name == "distance ramp":
            d = math.sqrt(sum(float((p.detach() - q).square().sum()) for p, q in zip(model.parameters(), self.init)))
            if self.d0 is None:
                if used >= 0.1 * self.total and d > 0:
                    self.d0 = d
            else:
                target = (d / self.d0) ** 2
                self.k = max(self.k, max(r for r in RUNGS if r <= max(target, 1)))
        elif self.name == "gate trigger" and opt.last_stats is not None and used >= 0.1 * self.total:
            g = opt.last_stats.mean_gate
            self.smoothed = g if self.smoothed is None else 0.98 * self.smoothed + 0.02 * g
            self.peak = max(self.peak, self.smoothed)
            if (self.smoothed < 0.5 * self.peak and step - self.last_change >= 50 and self.k < RUNGS[-1]):
                self.k *= 2
                self.last_change = step
                self.peak, self.smoothed = -math.inf, None   # measure the new batch afresh
        return self.k


def run_one(job: tuple) -> dict:
    opt_name, schedule_name, lr, task, seed, total = job
    torch.set_num_threads(1)
    model, next_batch, loss_fn, metric = make_task(task, seed)
    cls, options, _ = OPTIMIZERS[opt_name]
    opt = cls(model.parameters(), lr=lr, track_stats=True, **options)
    schedule = Schedule(schedule_name, total, model)
    used, step, next_eval = 0, 0, EVAL_CHUNKS
    curve: list[float] = []
    batches: list[int] = []
    while used < total:
        k = min(schedule.chunks(used, step, model, opt), total - used)
        parts = [next_batch(used + i + 1) for i in range(k)]
        batch = torch.cat(parts) if isinstance(parts[0], torch.Tensor) else \
            tuple(torch.cat([p[j] for p in parts]) for j in range(len(parts[0])))
        used += k
        step += 1
        batches.append(32 * k)
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model, batch)
        if not torch.isfinite(loss):
            curve.append(float("inf"))
            break
        loss.backward()
        opt.step()
        while used >= next_eval:
            value = metric(model)
            curve.append(value if math.isfinite(value) else float("inf"))
            next_eval += EVAL_CHUNKS
    final = sum(curve[-3:]) / len(curve[-3:]) if curve and math.isfinite(curve[-1]) else float("inf")
    return dict(opt=opt_name, schedule=schedule_name, lr=lr, task=task, seed=seed, final=final, curve=curve,
                steps=step, first_change=next((i for i, b in enumerate(batches) if b != batches[0]), None),
                final_batch=batches[-1] if batches else 0)


def summarize(runs: list[dict]) -> dict:
    table: dict = {}
    for r in runs:
        table.setdefault((r["opt"], r["task"], r["schedule"], r["lr"]), []).append(r)
    summary: dict = {}
    for opt_name, (_, _, lrs) in OPTIMIZERS.items():
        per_task: dict = {}
        for task in TASKS:
            per_sched = {}
            for sched in SCHEDULES:
                means = {lr: sum(x["final"] for x in v) / len(v) for lr in lrs
                         if (v := table.get((opt_name, task, sched, lr)))}
                if not means:
                    continue
                best_lr = min(means, key=means.get)
                sel = table[(opt_name, task, sched, best_lr)]
                mean = means[best_lr]
                sem = (sum((x["final"] - mean) ** 2 for x in sel) / max(len(sel) - 1, 1) / len(sel)) ** 0.5 \
                    if math.isfinite(mean) else float("nan")
                per_sched[sched] = dict(best_lr=best_lr, mean=mean, sem=sem,
                                        steps=sum(x["steps"] for x in sel) / len(sel),
                                        final_batch=sum(x["final_batch"] for x in sel) / len(sel),
                                        first_change=[x["first_change"] for x in sel])
            if per_sched:
                per_task[task] = per_sched
        vs = {}
        for sched in SCHEDULES:
            logs = [math.log(per_task[t][sched]["mean"] / per_task[t]["fixed 32"]["mean"]) for t in per_task]
            steps = [per_task[t][sched]["steps"] / per_task[t]["fixed 32"]["steps"] for t in per_task]
            vs[sched] = dict(metric=math.exp(sum(logs) / len(logs)), steps=sum(steps) / len(steps))
        summary[opt_name] = dict(tasks=per_task, vs_fixed32=vs)
    return summary


def report(summary: dict, n_seeds: int) -> str:
    lines = ["# Batch size raised when the gate closes", "",
             f"{n_seeds} seeds, 4 learning rates per optimizer (best per schedule), the same examples for every "
             "schedule. Each cell: final metric, mean ± standard error (lower is better), the optimizer steps "
             "taken and the final batch.", ""]
    for opt_name, s in summary.items():
        lines += [f"## {opt_name}", "", "| Task | " + " | ".join(SCHEDULES) + " |", "|---|" + "---|" * len(SCHEDULES)]
        for task, per in s["tasks"].items():
            best = min(c["mean"] for c in per.values())
            cells = []
            for sched in SCHEDULES:
                c = per[sched]
                cell = f"{c['mean']:.4g} ± {c['sem']:.2g} ({c['steps']:.0f} steps, B {c['final_batch']:.0f})"
                cells.append(f"**{cell}**" if c["mean"] == best else cell)
            lines.append(f"| {task} | " + " | ".join(cells) + " |")
        lines.append("| **metric vs fixed 32** | " + " | ".join(f"{s['vs_fixed32'][x]['metric']:.3f}" for x in SCHEDULES) + " |")
        lines.append("| **steps vs fixed 32** | " + " | ".join(f"{s['vs_fixed32'][x]['steps']:.2f}" for x in SCHEDULES) + " |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--quick", action="store_true", help="one seed, 300 chunks")
    parser.add_argument("--out", type=Path, default=Path("benchmarks"))
    args = parser.parse_args()
    seeds = list(range(1 if args.quick else args.seeds))
    jobs = [(o, sched, lr, task, seed, 300 if args.quick else CHUNKS[task])
            for o in OPTIMIZERS for sched in SCHEDULES for lr in OPTIMIZERS[o][2]
            for task, seed in itertools.product(TASKS, seeds)]
    start = time.time()
    with Pool(args.workers) as pool:
        runs = []
        for i, r in enumerate(pool.imap_unordered(run_one, jobs, chunksize=1), 1):
            runs.append(r)
            if i % 50 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} runs, {time.time() - start:.0f}s", flush=True)
    summary = summarize(runs)
    text = report(summary, len(seeds))
    print(text)
    if not args.quick:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "gate_batch.md").write_text(text + "\n")
        with open(args.out / "gate_batch_results.json", "w") as f:
            json.dump(dict(summary=summary, runs=runs), f)


if __name__ == "__main__":
    main()
