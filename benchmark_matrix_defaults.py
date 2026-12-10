"""
Defaults of RotatedSNRAdamW and SpectralSNRMuon.

SNRAdamW and SNRMuon default to ``gate="snr", betas=(0.9, 0.999)``. RotatedSNRAdamW and
SpectralSNRMuon used to default to ``gate="soft", betas=(0.9, 0.95)``. This benchmark runs
the four combinations of gate in {soft, snr} and beta2 in {0.95, 0.999} for both classes,
each over a learning-rate grid, on five small tasks with weight matrices:

  lowrank_rotated  rank-5 64x64 linear map, anisotropic inputs, dense W*   (finite data)
  lowrank_aligned  the same with an axis-aligned W*                        (finite data)
  teacher_mlp      MLP regression on a noisy teacher MLP                   (finite data)
  noisy_labels     MLP classification with 20% flipped training labels     (finite data)
  markov_lm        one-block transformer on a random bigram chain          (fresh batches)

Metrics (lower is better, all positive):
  lowrank_*     relative Frobenius error ||W - W*|| / ||W*||
  teacher_mlp   test MSE against the noiseless teacher
  noisy_labels  test cross-entropy against the clean labels
  markov_lm     KL from the chain's true next-token distribution to the model's

Each metric is the mean of the last three evaluations. For each class, task and
configuration the learning rate with the lowest mean over seeds is selected. Configurations
are then compared by the geometric mean, over tasks, of their best metric divided by the
best configuration's metric on that task (1.0 = best on every task).

Result (benchmarks/matrix_defaults.md): the "snr" gate is best for RotatedSNRAdamW by a
wide margin and ties with "soft" for SpectralSNRMuon, so both classes now default to
``gate="snr"``. beta2 = 0.999 is no better for RotatedSNRAdamW and worse for
SpectralSNRMuon, so they keep ``betas=(0.9, 0.95)``.

Usage:
  python benchmark_matrix_defaults.py                 # full run (about 20 minutes on 4 CPUs)
  python benchmark_matrix_defaults.py --quick         # smoke test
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
import torch.nn.functional as F

from snr_grad import RotatedSNRAdamW, SpectralSNRMuon

CLASSES = {"RotatedSNRAdamW": RotatedSNRAdamW, "SpectralSNRMuon": SpectralSNRMuon}
CONFIGS = {
    "soft / 0.95 (old default)": dict(gate="soft", betas=(0.9, 0.95)),
    "soft / 0.999": dict(gate="soft", betas=(0.9, 0.999)),
    "snr / 0.95 (new default)": dict(gate="snr", betas=(0.9, 0.95)),
    "snr / 0.999 (SNRAdamW's)": dict(gate="snr", betas=(0.9, 0.999)),
}
LRS = [3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
TASKS = ["lowrank_rotated", "lowrank_aligned", "teacher_mlp", "noisy_labels", "markov_lm"]
STEPS = {"lowrank_rotated": 1500, "lowrank_aligned": 1500, "teacher_mlp": 1500,
         "noisy_labels": 1500, "markov_lm": 800}
EVAL_EVERY = 100


# ---------------------------------------------------------------------------
# Tasks: each returns (model, next_batch(step), loss_fn(model, batch), metric(model))
# ---------------------------------------------------------------------------

def _orthogonal(n: int, k: int, gen: torch.Generator) -> torch.Tensor:
    q, _ = torch.linalg.qr(torch.randn(n, k, generator=gen))
    return q


def _finite_batches(x: torch.Tensor, y: torch.Tensor, batch: int, gen: torch.Generator):
    n = x.shape[0]
    order: list[int] = []

    def next_batch(_step: int):
        nonlocal order
        if len(order) < batch:
            order = torch.randperm(n, generator=gen).tolist()
        idx, order = order[:batch], order[batch:]
        return x[idx], y[idx]
    return next_batch


def task_lowrank(seed: int, aligned: bool):
    d, k, n_train, sigma = 64, 5, 500, 1.0
    gen = torch.Generator().manual_seed(seed)
    s = torch.tensor([10.0, 7.0, 5.0, 3.0, 2.0])
    if aligned:
        w_star = torch.zeros(d, d)
        w_star[range(k), range(k)] = s
    else:
        w_star = _orthogonal(d, k, gen) @ torch.diag(s) @ _orthogonal(d, k, gen).T
    transform = _orthogonal(d, d, gen) @ torch.diag(torch.logspace(0, 2, d).sqrt())  # condition number 100
    x = torch.randn(n_train, d, generator=gen) @ transform.T / math.sqrt(10.0)   # input variances 0.1 to 10
    y = x @ w_star.T + sigma * torch.randn(n_train, d, generator=gen)
    model = nn.Linear(d, d, bias=False)
    nn.init.zeros_(model.weight)
    norm = w_star.norm()

    def loss_fn(m, batch):
        return F.mse_loss(m(batch[0]), batch[1])

    def metric(m):
        return float((m.weight.detach() - w_star).norm() / norm)
    return model, _finite_batches(x, y, 32, gen), loss_fn, metric


def _mlp(sizes: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.GELU()]
    return nn.Sequential(*layers[:-1])


def task_teacher_mlp(seed: int):
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(10_000 + seed)
    teacher = _mlp([32, 32, 32, 1])
    with torch.no_grad():
        x, x_test = torch.randn(1000, 32, generator=gen), torch.randn(4000, 32, generator=gen)
        scale = 1.0 / teacher(x_test).std()          # unit signal variance; noise variance 0.25
        y = scale * teacher(x) + 0.5 * torch.randn(1000, 1, generator=gen)
        y_test = scale * teacher(x_test)
    torch.manual_seed(seed)
    model = _mlp([32, 64, 64, 1])

    def loss_fn(m, batch):
        return F.mse_loss(m(batch[0]), batch[1])

    def metric(m):
        with torch.no_grad():
            return float(F.mse_loss(m(x_test), y_test))
    return model, _finite_batches(x, y, 32, gen), loss_fn, metric


def task_noisy_labels(seed: int):
    gen = torch.Generator().manual_seed(seed)
    centers = 0.6 * torch.randn(10, 32, generator=gen)    # overlapping classes

    def sample(n):
        labels = torch.randint(0, 10, (n,), generator=gen)
        return centers[labels] + 2.0 * torch.randn(n, 32, generator=gen), labels
    x, y = sample(2000)
    flip = torch.rand(2000, generator=gen) < 0.2
    y = torch.where(flip, torch.randint(0, 10, (2000,), generator=gen), y)
    x_test, y_test = sample(4000)
    torch.manual_seed(seed)
    model = _mlp([32, 128, 128, 10])

    def loss_fn(m, batch):
        return F.cross_entropy(m(batch[0]), batch[1])

    def metric(m):
        with torch.no_grad():
            return float(F.cross_entropy(m(x_test), y_test))
    return model, _finite_batches(x, y, 32, gen), loss_fn, metric


class TinyTransformer(nn.Module):
    def __init__(self, vocab: int = 16, d: int = 32, heads: int = 4, length: int = 32) -> None:
        super().__init__()
        self.heads = heads
        self.embed = nn.Embedding(vocab, d)
        self.pos = nn.Parameter(0.02 * torch.randn(length, d))
        self.ln1, self.ln2, self.ln_f = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.head = nn.Linear(d, vocab)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        b, t = tokens.shape
        h = self.embed(tokens) + self.pos[:t]
        q, k, v = self.qkv(self.ln1(h)).view(b, t, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        h = h + self.proj(a.transpose(1, 2).reshape(b, t, -1))
        h = h + self.mlp(self.ln2(h))
        return self.head(self.ln_f(h))


def task_markov_lm(seed: int):
    vocab, length = 16, 32
    torch.manual_seed(20_000 + seed)                 # Dirichlet sampling takes no generator
    trans = torch.distributions.Dirichlet(torch.full((vocab,), 0.3)).sample((vocab,))
    trans = trans.clamp_min(1e-6)
    trans = trans / trans.sum(-1, keepdim=True)

    def sample(n, g):
        seq = torch.empty(n, length + 1, dtype=torch.long)
        seq[:, 0] = torch.randint(0, vocab, (n,), generator=g)
        for i in range(length):
            seq[:, i + 1] = torch.multinomial(trans[seq[:, i]], 1, generator=g).squeeze(1)
        return seq
    test = sample(256, torch.Generator().manual_seed(50_000 + seed))
    stream = torch.Generator().manual_seed(60_000 + seed)
    torch.manual_seed(seed)
    model = TinyTransformer(vocab, length=length)

    def loss_fn(m, batch):
        return F.cross_entropy(m(batch[:, :-1]).reshape(-1, vocab), batch[:, 1:].reshape(-1))

    def metric(m):
        with torch.no_grad():
            log_q = F.log_softmax(m(test[:, :-1]), -1)
            p = trans[test[:, :-1]]
            return float((p * (p.log() - log_q)).sum(-1).mean())
    return model, lambda _step: sample(32, stream), loss_fn, metric


def make_task(name: str, seed: int):
    if name == "lowrank_rotated":
        return task_lowrank(seed, aligned=False)
    if name == "lowrank_aligned":
        return task_lowrank(seed, aligned=True)
    if name == "teacher_mlp":
        return task_teacher_mlp(seed)
    if name == "noisy_labels":
        return task_noisy_labels(seed)
    if name == "markov_lm":
        return task_markov_lm(seed)
    raise ValueError(name)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_one(job: tuple) -> dict:
    cls_name, config, lr, task, seed, steps = job
    torch.set_num_threads(1)
    model, next_batch, loss_fn, metric = make_task(task, seed)
    opt = CLASSES[cls_name](model.parameters(), lr=lr, **CONFIGS[config])
    curve: list[float] = []
    for step in range(1, steps + 1):
        opt.zero_grad()
        loss = loss_fn(model, next_batch(step))
        if not torch.isfinite(loss):
            curve.append(float("inf"))
            break
        loss.backward()
        opt.step()
        if step % EVAL_EVERY == 0 or step == steps:
            value = metric(model)
            curve.append(value if math.isfinite(value) else float("inf"))
    final = sum(curve[-3:]) / len(curve[-3:])
    return dict(cls=cls_name, config=config, lr=lr, task=task, seed=seed, final=final, curve=curve)


def summarize(runs: list[dict], seeds: list[int]) -> dict:
    """Best learning rate per (class, task, config), then normalized geometric means."""
    table: dict = {}
    for r in runs:
        table.setdefault((r["cls"], r["task"], r["config"], r["lr"]), []).append(r["final"])
    summary: dict = {}
    for cls_name in CLASSES:
        per_task: dict = {}
        for task in TASKS:
            per_config = {}
            for config in CONFIGS:
                means = {lr: sum(v) / len(v) for lr in LRS
                         if (v := table.get((cls_name, task, config, lr)))}
                if not means:
                    continue
                best_lr = min(means, key=means.get)
                values = table[(cls_name, task, config, best_lr)]
                mean = means[best_lr]
                sem = (sum((v - mean) ** 2 for v in values) / max(len(values) - 1, 1) / len(values)) ** 0.5 \
                    if math.isfinite(mean) else float("nan")
                per_config[config] = dict(best_lr=best_lr, mean=mean, sem=sem, by_lr=means)
            if per_config:
                per_task[task] = per_config
        scores = {}
        for config in CONFIGS:
            logs = []
            for task, per_config in per_task.items():
                best = min(c["mean"] for c in per_config.values())
                logs.append(math.log(per_config[config]["mean"] / best))
            scores[config] = math.exp(sum(logs) / len(logs)) if logs else float("nan")
        summary[cls_name] = dict(tasks=per_task, score=scores)
    return summary


def report(summary: dict, seeds: list[int]) -> str:
    lines = ["# Defaults of RotatedSNRAdamW and SpectralSNRMuon", "",
             f"Seeds: {len(seeds)}. Learning rates: {', '.join(f'{lr:g}' for lr in LRS)}. "
             "Each cell: mean ± standard error over seeds at the configuration's best learning rate "
             "(lower is better). Score: geometric mean over tasks of the cell divided by the best cell "
             "of its task (1.00 = best everywhere).", ""]
    for cls_name, s in summary.items():
        lines += [f"## {cls_name}", "", "| Task | " + " | ".join(CONFIGS) + " |",
                  "|---|" + "---|" * len(CONFIGS)]
        for task, per_config in s["tasks"].items():
            best = min(c["mean"] for c in per_config.values())
            cells = []
            for config in CONFIGS:
                c = per_config[config]
                cell = f"{c['mean']:.4g} ± {c['sem']:.2g} (lr {c['best_lr']:g})"
                cells.append(f"**{cell}**" if c["mean"] == best else cell)
            lines.append(f"| {task} | " + " | ".join(cells) + " |")
        lines.append("| **score** | " + " | ".join(f"{s['score'][c]:.3f}" for c in CONFIGS) + " |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--quick", action="store_true", help="two learning rates, 100 steps, one seed")
    parser.add_argument("--out", type=Path, default=Path("benchmarks"))
    args = parser.parse_args()

    global LRS
    seeds = list(range(1 if args.quick else args.seeds))
    if args.quick:
        LRS = [1e-3, 1e-2]
    jobs = [(c, cfg, lr, task, seed, 100 if args.quick else STEPS[task])
            for c, cfg, lr, task, seed in itertools.product(CLASSES, CONFIGS, LRS, TASKS, seeds)]
    start = time.time()
    with Pool(args.workers) as pool:
        runs = []
        for i, r in enumerate(pool.imap_unordered(run_one, jobs, chunksize=1), 1):
            runs.append(r)
            if i % 25 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} runs, {time.time() - start:.0f}s", flush=True)
    summary = summarize(runs, seeds)
    text = report(summary, seeds)
    print(text)
    if not args.quick:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "matrix_defaults.md").write_text(text + "\n")
        with open(args.out / "matrix_defaults_results.json", "w") as f:
            json.dump(dict(lrs=LRS, seeds=seeds, configs={k: dict(gate=v["gate"], betas=list(v["betas"]))
                                                          for k, v in CONFIGS.items()},
                           summary=summary, runs=runs), f, indent=1)


if __name__ == "__main__":
    main()
