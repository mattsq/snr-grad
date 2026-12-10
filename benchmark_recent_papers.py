"""
Three recent optimizer papers, tested against the gated classes on the defaults tasks.

The candidates came from a review of 2026 papers that the repository did not yet cite:

  MoLS   arXiv:2605.05794  module-wise learning-rate multipliers sqrt(S_ref / S_m) from the
                           gradient SNR S_m of each module, measured once early in training
  NAMO   arXiv:2602.17080  Muon's orthogonalized momentum times an Adam-style noise scale
                           ||M_hat||_F / (sqrt(v_hat) + eps) (one scalar per matrix), and
                           NAMO-D, a clamped per-column version of that scale
  Magma  arXiv:2602.15322  random block masking (keep probability 1/2) of each update, the
                           kept blocks scaled by an EMA of sigmoid(cos(momentum, grad) / tau)

MoLS and Magma rescale a base optimizer's update per parameter tensor, so they are tested
as wrappers around both AdamW and SNRAdamW. NAMO and NAMO-D are tested against plain Muon,
SNRMuon and SpectralSNRMuon. Each prototype follows its paper; the deviations are:

  - MoLS's modules are the parameter tensors (the tasks are too small for the paper's
    Emb / QK / VO / MLP / Head groups), and the reference SNR is their geometric mean, so
    the multipliers have geometric mean 1. Calibration takes 16 extra minibatches at 1% of
    training; the multipliers ramp linearly from 1 to their value by 10% of training.
  - Muon, NAMO and NAMO-D use Moonlight's update scale 0.2 * sqrt(max(rows, cols)) so that
    one learning rate serves the matrices and the AdamW-trained other parameters.
  - Magma applies to the 2-D parameters only (the paper: attention and MLP matrices).

The tasks, learning-rate grid and scoring are those of ``benchmark_matrix_defaults.py``.
Each candidate is judged against its own base (``vs base`` in the report).

NAMO-D was the most consistent, so its column scale became ``SNRMuon(noise_scale=...)``.
The last configurations test that option with and without the gate, with NAMO's betas
(0.95, 0.99), and a control with those betas alone. Result (benchmarks/recent_papers.md):
``SNRMuon(noise_scale="column", betas=(0.95, 0.99))`` has the best score of all, 0.849 of
the default SNRMuon's error; MoLS is worse than its base and Magma is mixed.

Usage:
  python benchmark_recent_papers.py              # full run
  python benchmark_recent_papers.py --quick      # smoke test
  python benchmark_recent_papers.py --reuse benchmarks/recent_papers_results.json
                                                 # rerun only configurations not in the file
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
from typing import Any, Callable

import torch

import benchmark_matrix_defaults as bmd
from snr_grad import OptimizerWrapper, SNRAdamW, SNRMuon, SpectralSNRMuon
from snr_grad.optim.geometry import newton_schulz


# ---------------------------------------------------------------------------
# Prototypes
# ---------------------------------------------------------------------------

def quintic_ns(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Keller Jordan's quintic Newton-Schulz iteration (approximate polar factor)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g / (g.norm() + eps)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.t()
    for _ in range(steps):
        s = x @ x.t()
        x = a * x + (b * s + c * s @ s) @ x
    return x.t() if transposed else x


class MatrixOptimizer(torch.optim.Optimizer):
    """Muon, NAMO or NAMO-D on 2-D parameters, AdamW on the rest (one learning rate)."""

    def __init__(self, params, lr: float = 1e-3, *, kind: str = "muon", momentum: float = 0.95,
                 mu2: float = 0.99, clamp_c: float = 0.1, betas=(0.9, 0.95), eps: float = 1e-8,
                 weight_decay: float = 0.0, ns: str = "quintic") -> None:
        super().__init__(params, dict(lr=lr, kind=kind, momentum=momentum, mu2=mu2, clamp_c=clamp_c,
                                      betas=betas, eps=eps, weight_decay=weight_decay, ns=ns))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr, wd, eps = group["lr"], group["weight_decay"], group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g, st = p.grad, self.state[p]
                if not st:
                    st["t"] = 0
                st["t"] += 1
                t = st["t"]
                if p.ndim != 2:
                    b1, b2 = group["betas"]
                    m = st.setdefault("m", torch.zeros_like(p))
                    v = st.setdefault("v", torch.zeros_like(p))
                    m.lerp_(g, 1 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1 - b2)
                    upd = (m / (1 - b1 ** t)) / ((v / (1 - b2 ** t)).sqrt() + eps)
                    p.mul_(1 - lr * wd).add_(upd, alpha=-lr)
                    continue
                scale = 0.2 * math.sqrt(max(p.shape))
                mu = group["momentum"]
                ortho = quintic_ns if group["ns"] == "quintic" else \
                    (lambda x, s=group["ns"]: newton_schulz(x, schedule=s))
                buf = st.setdefault("m", torch.zeros_like(p))
                if group["kind"] == "muon":
                    buf.mul_(mu).add_(g)
                    upd = ortho(g + mu * buf)                       # Nesterov
                else:
                    mu2 = group["mu2"]
                    buf.lerp_(g, 1 - mu)
                    o = ortho(buf)
                    if group["kind"] == "namo":
                        v = st.get("v", torch.zeros((), dtype=p.dtype))
                        v = mu2 * v + (1 - mu2) * g.square().sum()
                        st["v"] = v
                        alpha = (buf.norm() / (1 - mu ** t)) / ((v / (1 - mu2 ** t)).sqrt() + eps)
                        upd = alpha * o
                    else:                                                # namo_d
                        v = st.setdefault("v", torch.zeros(p.shape[1], dtype=p.dtype))
                        v.mul_(mu2).add_(g.square().sum(0), alpha=1 - mu2)
                        d = (buf.square().sum(0).sqrt() / (1 - mu ** t)) / ((v / (1 - mu2 ** t)).sqrt() + eps)
                        c, dbar = group["clamp_c"], d.mean()
                        d = d.clamp(min=c * dbar, max=dbar / c)
                        upd = o * d
                p.mul_(1 - lr * wd).add_(upd, alpha=-lr * scale)
        return None


class UpdateRescaler(OptimizerWrapper):
    """Lets the base step, then replaces each parameter's update ``delta`` by ``f(p) * delta``."""

    def before_step(self) -> None:
        self._before = {p: p.detach().clone() for g in self.base.param_groups
                        for p in g["params"] if p.grad is not None}

    def factor(self, p: torch.Tensor) -> Any:
        return 1.0

    @torch.no_grad()
    def after_step(self) -> None:
        for p, old in self._before.items():
            f = self.factor(p)
            if isinstance(f, float) and f == 1.0:
                continue
            p.copy_(old + f * (p - old))


class Magma(UpdateRescaler):
    """Momentum-aligned random block masking (arXiv:2602.15322), one block per matrix."""

    def __init__(self, base, *, keep: float = 0.5, tau: float = 2.0, beta1: float = 0.9,
                 seed: int = 0) -> None:
        super().__init__(base)
        self.keep, self.tau, self.beta1 = keep, tau, beta1
        self.gen = torch.Generator().manual_seed(seed)
        self.mom: dict = {}
        self.score: dict = {}

    def factor(self, p):
        if p.ndim != 2:
            return 1.0
        g = p.grad
        mom = self.mom.setdefault(p, torch.zeros_like(p))
        mom.lerp_(g, 1 - self.beta1)
        cos = torch.nn.functional.cosine_similarity(mom.flatten(), g.flatten(), dim=0, eps=1e-12)
        s_new = float(torch.sigmoid(cos / self.tau))
        s = 0.9 * self.score[p] + 0.1 * s_new if p in self.score else s_new
        self.score[p] = s
        kept = float(torch.rand((), generator=self.gen)) < self.keep
        return s if kept else 0.0


class MoLS(UpdateRescaler):
    """Per-tensor learning-rate multipliers from gradient SNR (arXiv:2605.05794).

    ``calibrate`` takes ``n_batches`` minibatch gradients at fixed parameters; the
    multiplier of tensor ``m`` is ``sqrt(S_ref / S_m)`` with ``S_m`` the mean coordinate
    SNR ``mu^2 / sigma^2`` of the tensor and ``S_ref`` the geometric mean over tensors.
    It ramps linearly from 1 at the calibration step to its value at ``ramp_end``.
    """

    def __init__(self, base, *, calib_step: int, ramp_end: int) -> None:
        super().__init__(base)
        self.calib_step, self.ramp_end = calib_step, ramp_end
        self.t = 0
        self.mult: dict = {}

    def calibrate(self, grad_fn: Callable[[], None], params: list, n_batches: int = 16) -> None:
        sums = {p: torch.zeros_like(p) for p in params}
        sqs = {p: torch.zeros_like(p) for p in params}
        for _ in range(n_batches):
            grad_fn()
            for p in params:
                if p.grad is not None:
                    sums[p] += p.grad
                    sqs[p] += p.grad.square()
        snr = {}
        for p in params:
            mu = sums[p] / n_batches
            var = (sqs[p] / n_batches - mu.square()) * n_batches / (n_batches - 1)
            snr[p] = float((mu.square() / var.clamp_min(1e-30)).mean())
        logs = [math.log(max(s, 1e-30)) for s in snr.values()]
        ref = math.exp(sum(logs) / len(logs))
        self.mult = {p: math.sqrt(ref / max(s, 1e-30)) for p, s in snr.items()}

    def factor(self, p):
        if p not in self.mult:
            return 1.0
        if self.t <= self.calib_step:
            return 1.0
        frac = min(1.0, (self.t - self.calib_step) / max(self.ramp_end - self.calib_step, 1))
        return 1.0 + frac * (self.mult[p] - 1.0)

    def before_step(self) -> None:
        self.t += 1
        super().before_step()


# ---------------------------------------------------------------------------
# Configurations
# ---------------------------------------------------------------------------

ADAMW = dict(gate="none")              # SNRAdamW without the gate is AdamW
CONFIGS: dict[str, tuple[str, Callable, str]] = {
    # name: (family, factory(params, lr), base name)
    "AdamW": ("adam", lambda ps, lr: SNRAdamW(ps, lr, **ADAMW), "AdamW"),
    "SNRAdamW": ("adam", lambda ps, lr: SNRAdamW(ps, lr), "SNRAdamW"),
    "AdamW + MoLS": ("mols", lambda ps, lr: SNRAdamW(ps, lr, **ADAMW), "AdamW"),
    "SNRAdamW + MoLS": ("mols", lambda ps, lr: SNRAdamW(ps, lr), "SNRAdamW"),
    "AdamW + Magma": ("magma", lambda ps, lr: SNRAdamW(ps, lr, **ADAMW), "AdamW"),
    "SNRAdamW + Magma": ("magma", lambda ps, lr: SNRAdamW(ps, lr), "SNRAdamW"),
    "Muon": ("plain", lambda ps, lr: MatrixOptimizer(ps, lr, kind="muon"), "Muon"),
    "SNRMuon": ("plain", lambda ps, lr: SNRMuon(ps, lr), "SNRMuon"),
    "SpectralSNRMuon": ("plain", lambda ps, lr: SpectralSNRMuon(ps, lr), "SpectralSNRMuon"),
    "NAMO": ("plain", lambda ps, lr: MatrixOptimizer(ps, lr, kind="namo"), "Muon"),
    "NAMO-D": ("plain", lambda ps, lr: MatrixOptimizer(ps, lr, kind="namo_d"), "Muon"),
    # NAMO-D's column noise scale inside SNRMuon (noise_scale="column")
    "SNRMuon column, no gate": ("plain", lambda ps, lr: SNRMuon(ps, lr, noise_scale="column", gate="none"), "SNRMuon"),
    "SNRMuon column": ("plain", lambda ps, lr: SNRMuon(ps, lr, noise_scale="column"), "SNRMuon"),
    "SNRMuon column, before_ns": ("plain", lambda ps, lr: SNRMuon(ps, lr, noise_scale="column", gate_placement="before_ns"), "SNRMuon"),
    "SNRMuon column, betas 0.95/0.99": ("plain", lambda ps, lr: SNRMuon(ps, lr, noise_scale="column", betas=(0.95, 0.99)), "SNRMuon"),
    "SNRMuon matrix": ("plain", lambda ps, lr: SNRMuon(ps, lr, noise_scale="matrix"), "SNRMuon"),
    "SNRMuon matrix, betas 0.95/0.99": ("plain", lambda ps, lr: SNRMuon(ps, lr, noise_scale="matrix", betas=(0.95, 0.99)), "SNRMuon"),
    "SNRMuon, betas 0.95/0.99": ("plain", lambda ps, lr: SNRMuon(ps, lr, betas=(0.95, 0.99)), "SNRMuon"),
}
LRS = bmd.LRS
TASKS = bmd.TASKS


def run_one(job: tuple) -> dict:
    config, lr, task, seed, steps = job
    torch.set_num_threads(1)
    model, next_batch, loss_fn, metric = bmd.make_task(task, seed)
    family, factory, _ = CONFIGS[config]
    params = list(model.parameters())
    opt: Any = factory(params, lr)
    if family == "magma":
        opt = Magma(opt, seed=seed)
    elif family == "mols":
        opt = MoLS(opt, calib_step=max(10, steps // 100), ramp_end=steps // 10)
    curve: list[float] = []
    for step in range(1, steps + 1):
        if family == "mols" and step == opt.calib_step:
            def grad_fn(step=step):
                opt.zero_grad()
                loss_fn(model, next_batch(step)).backward()
            opt.calibrate(grad_fn, params)
        opt.zero_grad()
        loss = loss_fn(model, next_batch(step))
        if not torch.isfinite(loss):
            curve.append(float("inf"))
            break
        loss.backward()
        opt.step()
        if step % bmd.EVAL_EVERY == 0 or step == steps:
            value = metric(model)
            curve.append(value if math.isfinite(value) else float("inf"))
    final = sum(curve[-3:]) / len(curve[-3:])
    out = dict(config=config, lr=lr, task=task, seed=seed, final=final, curve=curve)
    if family == "mols":
        out["multipliers"] = [round(v, 4) for v in opt.mult.values()]
    return out


def summarize(runs: list[dict]) -> dict:
    table: dict = {}
    for r in runs:
        table.setdefault((r["task"], r["config"], r["lr"]), []).append(r["final"])
    per_task: dict = {}
    for task in TASKS:
        per_config = {}
        for config in CONFIGS:
            means = {lr: sum(v) / len(v) for lr in LRS if (v := table.get((task, config, lr)))}
            if not means:
                continue
            best_lr = min(means, key=means.get)
            values = table[(task, config, best_lr)]
            mean = means[best_lr]
            sem = (sum((v - mean) ** 2 for v in values) / max(len(values) - 1, 1) / len(values)) ** 0.5 \
                if math.isfinite(mean) else float("nan")
            per_config[config] = dict(best_lr=best_lr, mean=mean, sem=sem)
        per_task[task] = per_config
    score, vs_base = {}, {}
    for config, (_, _, base) in CONFIGS.items():
        logs, base_logs = [], []
        for task, pc in per_task.items():
            if config not in pc:
                continue
            best = min(c["mean"] for c in pc.values())
            logs.append(math.log(pc[config]["mean"] / best))
            if base in pc:
                base_logs.append(math.log(pc[config]["mean"] / pc[base]["mean"]))
        if logs:
            score[config] = math.exp(sum(logs) / len(logs))
            ratio = math.exp(sum(base_logs) / len(base_logs)) if base_logs else float("nan")
            vs_base[config] = dict(ratio=ratio, base=base)
    return dict(tasks=per_task, score=score, vs_base=vs_base)


def report(summary: dict, seeds: list[int]) -> str:
    lines = ["# Three recent papers against the gated classes", "",
             f"Seeds: {len(seeds)}. Learning rates: {', '.join(f'{lr:g}' for lr in LRS)}. "
             "Each cell: mean ± standard error over seeds at the configuration's best learning rate "
             "(lower is better). Score: geometric mean over tasks of the cell divided by the best cell "
             "of its task (1.00 = best everywhere). vs base: geometric mean over tasks of the cell "
             "divided by its base configuration's cell (below 1 = the paper's method helps).", "",
             "| Configuration | " + " | ".join(TASKS) + " | score | vs base |",
             "|---|" + "---|" * (len(TASKS) + 2)]
    for config, (_, _, base) in CONFIGS.items():
        if config not in summary["score"]:
            continue
        cells = []
        for task in TASKS:
            pc = summary["tasks"][task]
            c = pc[config]
            best = min(x["mean"] for x in pc.values())
            cell = f"{c['mean']:.4g} ± {c['sem']:.2g} (lr {c['best_lr']:g})"
            cells.append(f"**{cell}**" if c["mean"] == best else cell)
        vb = summary["vs_base"][config]
        vb_cell = "-" if base == config else f"{vb['ratio']:.3f} (vs {base})"
        lines.append(f"| {config} | " + " | ".join(cells) + f" | {summary['score'][config]:.3f} | {vb_cell} |")
    return "\n".join(lines)


def main() -> None:
    global LRS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--quick", action="store_true", help="two learning rates, 100 steps, one seed")
    parser.add_argument("--configs", nargs="*", default=None, help="subset of configurations")
    parser.add_argument("--out", type=Path, default=Path("benchmarks"))
    parser.add_argument("--reuse", type=Path, default=None,
                        help="results JSON of an earlier run whose runs are kept (and not rerun)")
    args = parser.parse_args()
    seeds = list(range(1 if args.quick else args.seeds))
    if args.quick:
        LRS = [1e-3, 1e-2]
    configs = args.configs or list(CONFIGS)
    jobs = [(cfg, lr, task, seed, 100 if args.quick else bmd.STEPS[task])
            for cfg, lr, task, seed in itertools.product(configs, LRS, TASKS, seeds)]
    runs: list[dict] = []
    if args.reuse is not None:
        runs = json.loads(args.reuse.read_text())["runs"]
        done = {(r["config"], r["lr"], r["task"], r["seed"]) for r in runs}
        jobs = [j for j in jobs if j[:4] not in done]
    jobs.sort(key=lambda j: -j[4])
    start = time.time()
    with Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run_one, jobs, chunksize=1), 1):
            runs.append(r)
            if i % 50 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} runs, {time.time() - start:.0f}s", flush=True)
    summary = summarize(runs)
    text = report(summary, seeds)
    print(text)
    if not args.quick:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "recent_papers.md").write_text(text + "\n")
        with open(args.out / "recent_papers_results.json", "w") as f:
            json.dump(dict(lrs=LRS, seeds=seeds, summary=summary, runs=runs), f, indent=1)


if __name__ == "__main__":
    main()
