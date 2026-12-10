"""
How much orthogonalization does Muon need? (arXiv:2606.00371) on the defaults tasks.

The paper replaces Muon's five quintic Newton-Schulz steps (15 matrix products) with a
five-step cubic schedule (10 products) whose coefficients are re-derived each step from
the current worst-case singular-value interval: the "relaxed cubic" or "cubic5" schedule,
``SNRMuon(ns_schedule="relaxed_cubic")``. SNRMuon's existing default is the classical
cubic ``1.5 x - 0.5 x^3`` (also 10 products), so the schedule is a free upgrade in cost
there, and a one-third saving against the quintic of plain Muon.

Three Newton-Schulz schedules, five steps each:

  cubic          classical (1.5, -0.5): SNRMuon's default
  relaxed_cubic  the paper's per-step cubic schedule
  quintic        Jordan et al.'s (3.4445, -4.7750, 2.0315): plain Muon's

Part 1 (diagnostics, a few seconds): orthogonalization error against the exact polar
factor ``U V^T`` (from an SVD in float64) on synthetic spectra and on the actual
Newton-Schulz inputs of SNRMuon on the five tasks; the step bound
:func:`snr_grad.muon_update_gain`; matrix products and CPU time per call.

Part 2 (training): the three schedules in plain Muon, SNRMuon and SNRMuon with NAMO-D's
column scale and betas (0.95, 0.99), with the tasks, learning-rate grid and scoring of
``benchmark_recent_papers.py``. Runs of configurations that already exist there are
reused from ``benchmarks/recent_papers_results.json``.

Usage:
  python benchmark_muon_ns.py                    # diagnostics and training
  python benchmark_muon_ns.py --diagnostics-only
  python benchmark_muon_ns.py --quick            # smoke test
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

import benchmark_matrix_defaults as bmd
import benchmark_recent_papers as brp
from snr_grad import SNRMuon, muon_update_gain
from snr_grad.optim import geometry
from snr_grad.optim.geometry import newton_schulz

SCHEDULES = ("cubic", "relaxed_cubic", "quintic")
LABEL = {"cubic": "classical cubic", "relaxed_cubic": "relaxed cubic", "quintic": "quintic"}
PRODUCTS = {"cubic": 2, "relaxed_cubic": 2, "quintic": 3}   # dominant matrix products per step
COLUMN = dict(noise_scale="column", betas=(0.95, 0.99))

CONFIGS = {
    # name: (family, factory(params, lr), base name). The un-suffixed names are those of
    # benchmark_recent_papers.py, so their runs are reused.
    "Muon": brp.CONFIGS["Muon"],
    "Muon, relaxed cubic": ("plain", lambda ps, lr: brp.MatrixOptimizer(ps, lr, kind="muon", ns="relaxed_cubic"), "Muon"),
    "Muon, classical cubic": ("plain", lambda ps, lr: brp.MatrixOptimizer(ps, lr, kind="muon", ns="cubic"), "Muon"),
    "SNRMuon": brp.CONFIGS["SNRMuon"],
    "SNRMuon, relaxed cubic": ("plain", lambda ps, lr: SNRMuon(ps, lr, ns_schedule="relaxed_cubic"), "SNRMuon"),
    "SNRMuon, quintic": ("plain", lambda ps, lr: SNRMuon(ps, lr, ns_schedule="quintic"), "SNRMuon"),
    "SNRMuon column, betas 0.95/0.99": brp.CONFIGS["SNRMuon column, betas 0.95/0.99"],
    "SNRMuon column, betas 0.95/0.99, relaxed cubic": (
        "plain", lambda ps, lr: SNRMuon(ps, lr, ns_schedule="relaxed_cubic", **COLUMN), "SNRMuon column, betas 0.95/0.99"),
    "SNRMuon column, betas 0.95/0.99, quintic": (
        "plain", lambda ps, lr: SNRMuon(ps, lr, ns_schedule="quintic", **COLUMN), "SNRMuon column, betas 0.95/0.99"),
}
brp.CONFIGS = CONFIGS   # brp.run_one and brp.summarize look configurations up here
REUSED = ("Muon", "SNRMuon", "SNRMuon column, betas 0.95/0.99")


# ---------------------------------------------------------------------------
# Part 1: diagnostics
# ---------------------------------------------------------------------------

def polar_metrics(x: torch.Tensor, out: torch.Tensor) -> dict:
    """Error of ``out`` against the polar factor of ``x``, and the spread of its singular values."""
    x64, o64 = x.double(), out.double()
    u, _, vh = torch.linalg.svd(x64, full_matrices=False)
    polar = u @ vh
    s_out = torch.linalg.svdvals(o64)
    return dict(
        rel_err=float((o64 - polar).norm() / polar.norm()),
        cosine=float((o64 * polar).sum() / (o64.norm() * polar.norm())),
        s_min=float(s_out.min()), s_max=float(s_out.max()),
    )


def synthetic(shape: tuple[int, int], kind: str, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    m, n = shape
    if kind == "gaussian":
        return torch.randn(m, n, generator=gen, dtype=torch.float64)
    lo = {"logspace 7e-3": 7e-3, "logspace 1e-3": 1e-3, "logspace 1e-5": 1e-5}[kind]
    k = min(m, n)
    u, _ = torch.linalg.qr(torch.randn(m, k, generator=gen, dtype=torch.float64))
    v, _ = torch.linalg.qr(torch.randn(n, k, generator=gen, dtype=torch.float64))
    s = torch.logspace(math.log10(lo), 0.0, k, dtype=torch.float64)
    return u @ torch.diag(s) @ v.t()


def capture_inputs(task: str, factory, lr: float, steps: int, at: tuple[int, ...], seed: int = 0) -> list:
    """The Newton-Schulz inputs of every matrix at the given steps of one SNRMuon run."""
    captured: list = []
    original = geometry.newton_schulz
    state = {"step": 0}

    def recorder(matrix, **kw):
        if state["step"] in at:
            captured.append((state["step"], matrix.detach().clone()))
        return original(matrix, **kw)

    geometry.newton_schulz = recorder
    try:
        torch.manual_seed(seed)
        model, next_batch, loss_fn, _ = bmd.make_task(task, seed)
        opt = factory(list(model.parameters()), lr)
        for step in range(1, steps + 1):
            state["step"] = step
            opt.zero_grad()
            loss_fn(model, next_batch(step)).backward()
            opt.step()
    finally:
        geometry.newton_schulz = original
    return captured


def time_call(fn, x: torch.Tensor, reps: int) -> float:
    for _ in range(2):
        fn(x)
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn(x)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def diagnostics(quick: bool) -> tuple[str, dict]:
    lines: list[str] = []
    data: dict = {}

    # Step bound
    lines += ["## Step bound (`muon_update_gain`)", "",
              "Largest singular value a step can have, in units of its lr, over all inputs "
              "(the bound the memory guard's `spectral_limit=1.25` is set against).", "",
              "| Schedule | 3 steps | 4 steps | 5 steps | 6 steps | 7 steps |", "|---|---|---|---|---|---|"]
    data["gain"] = {}
    for s in SCHEDULES:
        g = [muon_update_gain(s, steps=k) for k in (3, 4, 5, 6, 7)]
        data["gain"][s] = g
        lines.append(f"| {LABEL[s]} | " + " | ".join(f"{v:.4f}" for v in g) + " |")

    # Synthetic spectra
    lines += ["", "## Orthogonalization error on synthetic matrices (5 steps)", "",
              "256x256 matrices with singular values log-spaced from the given floor to 1, and a "
              "256x1024 Gaussian matrix. rel. err = ||NS(X) - U V^T||_F / ||U V^T||_F; "
              "sigma range = smallest and largest singular value of NS(X) (1 is exact). "
              "float32 and bfloat16 arithmetic.", "",
              "| Input | Schedule | rel. err fp32 | sigma range fp32 | rel. err bf16 | sigma range bf16 |",
              "|---|---|---|---|---|---|"]
    data["synthetic"] = {}
    for kind, shape in (("logspace 7e-3", (256, 256)), ("logspace 1e-3", (256, 256)),
                        ("logspace 1e-5", (256, 256)), ("gaussian", (256, 1024))):
        x = synthetic(shape, kind)
        for s in SCHEDULES:
            row = {}
            for dt in (torch.float32, torch.bfloat16):
                out = newton_schulz(x.to(dt), schedule=s).float()
                row[str(dt).split(".")[-1]] = polar_metrics(x, out)
            data["synthetic"][f"{kind}/{s}"] = row
            f, b = row["float32"], row["bfloat16"]
            lines.append(f"| {kind} {shape[0]}x{shape[1]} | {LABEL[s]} | {f['rel_err']:.3f} | "
                         f"{f['s_min']:.3f} to {f['s_max']:.3f} | {b['rel_err']:.3f} | "
                         f"{b['s_min']:.3f} to {b['s_max']:.3f} |")

    # Real SNRMuon inputs
    lines += ["", "## Orthogonalization error on SNRMuon's actual inputs (5 steps, float32)", "",
              "Newton-Schulz inputs of every weight matrix at steps 10, 100 and the last step of one "
              "run per task (seed 0, the default SNRMuon's best lr), and the same for SNRMuon column "
              "with betas (0.95, 0.99), whose input is the first moment instead of the Adam ratio. "
              "Mean over matrices. sigma_min/sigma_max(X): input condition; <7e-3: share of the "
              "input's singular values below 7e-3 times the largest (the floor the relaxed schedule "
              "is designed for).", "",
              "| Optimizer | Task | matrices | median sigma_min/sigma_max(X) | <7e-3 | "
              + " | ".join(f"rel. err {LABEL[s]}" for s in SCHEDULES) + " |",
              "|---|---|---|---|---|" + "---|" * len(SCHEDULES)]
    data["real"] = {}
    prev = json.loads(Path("benchmarks/recent_papers_results.json").read_text())["summary"]["tasks"]
    variants = {"SNRMuon": lambda ps, lr: SNRMuon(ps, lr),
                "SNRMuon column, betas 0.95/0.99": lambda ps, lr: SNRMuon(ps, lr, **COLUMN)}
    for name, factory in variants.items():
        for task in bmd.TASKS:
            steps = 120 if quick else bmd.STEPS[task]
            lr = prev[task][name]["best_lr"]
            mats = capture_inputs(task, factory, lr, steps, (10, 100, steps))
            conds, low, errs = [], [], {s: [] for s in SCHEDULES}
            for _, x in mats:
                sv = torch.linalg.svdvals(x.double())
                conds.append(float(sv.min() / sv.max()))
                low.append(float((sv < 7e-3 * sv.max()).double().mean()))
                for s in SCHEDULES:
                    errs[s].append(polar_metrics(x, newton_schulz(x, schedule=s))["rel_err"])
            row = dict(n=len(mats), cond=statistics.median(conds), low=statistics.mean(low),
                       **{s: statistics.mean(v) for s, v in errs.items()})
            data["real"][f"{name}/{task}"] = row
            lines.append(f"| {name} | {task} | {row['n']} | {row['cond']:.2e} | {row['low']:.1%} | "
                         + " | ".join(f"{row[s]:.3f}" for s in SCHEDULES) + " |")

    # Cost
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    shapes = [(64, 64), (256, 256), (512, 512), (1024, 1024), (1024, 4096), (2048, 2048)]
    if quick:
        shapes = shapes[:3]
    lines += ["", "## Cost per call (5 steps, float32, CPU, "
              f"{torch.get_num_threads()} threads)", "",
              "Dominant matrix products: classical and relaxed cubic 10, quintic 15. For an m x n "
              "matrix (m >= n) a cubic step costs about 4 m n^2 flops and a quintic step 4 m n^2 + 2 n^3, "
              "so the quintic costs 1 + n / (2m) times as much: 1.5x for square matrices, 1.125x at "
              "1:4. Median wall time in milliseconds over two interleaved rounds; CPU timings on a "
              "shared machine vary by about 20%.", "",
              "| Shape | " + " | ".join(LABEL[s] for s in SCHEDULES)
              + " | quintic / relaxed cubic, measured | flop ratio |",
              "|---|" + "---|" * (len(SCHEDULES) + 2)]
    data["time_ms"] = {}
    for shape in shapes:
        x = torch.randn(*shape)
        reps = 50 if shape[0] * shape[1] <= 512 * 512 else 15
        rounds = {s: [] for s in SCHEDULES}
        for _ in range(2):
            for s in SCHEDULES:
                rounds[s].append(1e3 * time_call(lambda m, s=s: newton_schulz(m, schedule=s), x, reps))
        t = {s: statistics.median(v) for s, v in rounds.items()}
        data["time_ms"][f"{shape[0]}x{shape[1]}"] = t
        flops = 1 + min(shape) / (2 * max(shape))
        lines.append(f"| {shape[0]}x{shape[1]} | " + " | ".join(f"{t[s]:.2f}" for s in SCHEDULES)
                     + f" | {t['quintic'] / t['relaxed_cubic']:.2f}x | {flops:.3f}x |")
    return "\n".join(lines), data


# ---------------------------------------------------------------------------
# Part 2: training
# ---------------------------------------------------------------------------

def training(args) -> tuple[str, dict]:
    lrs = [1e-3, 1e-2] if args.quick else bmd.LRS
    brp.LRS = lrs
    seeds = list(range(1 if args.quick else args.seeds))
    runs: list[dict] = []
    if args.reuse is not None:
        runs = json.loads(args.reuse.read_text())["runs"]
    elif not args.quick and args.previous.exists():
        runs = [r for r in json.loads(args.previous.read_text())["runs"] if r["config"] in REUSED]
    # Keep only reused runs inside this run's grid, so every cell averages the same seeds.
    runs = [r for r in runs if r["config"] in CONFIGS and r["lr"] in lrs and r["seed"] in seeds]
    done = {(r["config"], r["lr"], r["task"], r["seed"]) for r in runs}
    jobs = [(cfg, lr, task, seed, 100 if args.quick else bmd.STEPS[task])
            for cfg, lr, task, seed in itertools.product(CONFIGS, lrs, bmd.TASKS, seeds)
            if (cfg, lr, task, seed) not in done]
    jobs.sort(key=lambda j: -j[4])
    start = time.time()
    with Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(brp.run_one, jobs, chunksize=1), 1):
            runs.append(r)
            if i % 50 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} runs, {time.time() - start:.0f}s", flush=True)
    summary = brp.summarize(runs)
    table = brp.report(summary, seeds).split("\n", 2)[2]   # drop brp's title
    table = table.replace("(below 1 = the paper's method helps)", "(below 1 = the schedule beats its base's)")
    return "## Training\n\n" + table, dict(lrs=lrs, seeds=seeds, summary=summary, runs=runs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--quick", action="store_true", help="two learning rates, 100 steps, one seed")
    parser.add_argument("--diagnostics-only", action="store_true")
    parser.add_argument("--previous", type=Path, default=Path("benchmarks/recent_papers_results.json"),
                        help="benchmark_recent_papers.py results whose Muon, SNRMuon and column runs are reused")
    parser.add_argument("--reuse", type=Path, default=None, help="earlier results of this script to keep")
    parser.add_argument("--out", type=Path, default=Path("benchmarks"))
    args = parser.parse_args()

    diag_text, diag_data = diagnostics(args.quick)
    print(diag_text, flush=True)
    sections = ["# Relaxed cubic Newton-Schulz (arXiv:2606.00371) in Muon and SNRMuon", "", diag_text]
    results: dict = dict(diagnostics=diag_data)
    if not args.diagnostics_only:
        train_text, train_data = training(args)
        print(train_text)
        sections += ["", train_text]
        results.update(train_data)
    if not args.quick:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "muon_ns.md").write_text("\n".join(sections) + "\n")
        with open(args.out / "muon_ns_results.json", "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
