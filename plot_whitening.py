"""Figures for the centered-whitening ablations in benchmarks/whitening/.

Most panels read the committed result files and recompute nothing. Two inputs
are produced here:

* ``curves.json``: held-out excess MSE after every update, at each arm's selected
  rate. It is rebuilt with ``benchmark_whitening.regression`` when missing or
  when ``--recompute-curves`` is given. Only the selected rates are rerun, and
  the script checks that rate selection on the dev seeds matches the committed
  results.
* ``centered_mechanism.png``: synthetic gradients with a known mean and noise
  level, fed to the real ``SNRAdamW`` to show what centering does to the step.

Run from the repository root with PYTHONPATH=src.
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from snr_grad import SNRAdamW

OUT = Path("benchmarks/whitening")
TASKS = ("sparse", "dense", "drift", "switch")
TASK_TITLES = {
    "sparse": "Sparse target",
    "dense": "Dense target",
    "drift": "Drifting target",
    "switch": "Abrupt switch at step 300",
}

# Chart chrome and a categorical palette validated for colour-vision deficiency
# (first three slots, all pairs). Blue marks the uncentered second moment and
# orange the centered statistic in every figure; gray is the reference arm.
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8c8c8c"

# name -> (label, colour, line style, filled marker, uses an exact probe)
ARMS = {
    "original SNRAdamW": ("Original SNRAdamW (β₂ = 0.999)", GRAY, "-", True, False),
    "adam/none": ("Adam, ungated", BLUE, "--", False, False),
    "adam/snr": ("Adam + SNR gate", BLUE, "-", True, False),
    "centered/none": ("Centered, ungated", ORANGE, "--", False, False),
    "centered/snr": ("Centered + SNR gate", ORANGE, "-", True, False),
    "original SNRAdamW/exact-gate": ("Original + exact gate", GRAY, "-", True, True),
    "adam/snr/exact-gate": ("Adam + exact gate", BLUE, "-", True, True),
    "centered/snr/exact-gate": ("Centered + exact gate", ORANGE, "-", True, True),
    "centered/snr/exact-denominator": ("Centered + exact denominator", ORANGE, "-", True, True),
    "centered/snr/exact-both": ("Centered + exact gate and denominator", ORANGE, "-", True, True),
}
TEMPORAL = ["original SNRAdamW", "adam/none", "adam/snr", "centered/none", "centered/snr"]


def style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelcolor": INK2,
        "ytick.labelcolor": INK2,
        "legend.frameon": False,
        "legend.labelcolor": INK,
        "lines.linewidth": 1.6,
        "lines.markersize": 6,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def marker_style(color, filled, size=6):
    return dict(marker="o", markersize=size, markeredgewidth=1.4, markeredgecolor=color,
                markerfacecolor=color if filled else "white")


def arm_handle(name):
    label, color, line, filled, _ = ARMS[name]
    return Line2D([], [], color=color, linestyle=line, label=label, **marker_style(color, filled))


def log_ticks(ax, axis="y"):
    """Plain-number ticks on a log axis: the coarsest 1-2-5-style set giving three or more."""
    low, high = sorted(ax.get_ylim() if axis == "y" else ax.get_xlim())
    for mantissas in ((1,), (1, 3), (1, 2, 5), (1, 1.5, 2, 3, 5, 7), (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8),
                      tuple(np.arange(1, 10, 0.5))):
        ticks = [m * 10.0 ** k for k in range(-5, 5) for m in mantissas if low <= m * 10.0 ** k <= high]
        if len(ticks) >= 3:
            break
    target = ax.yaxis if axis == "y" else ax.xaxis
    target.set_major_locator(FixedLocator(ticks))
    target.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    target.set_minor_locator(NullLocator())


def save(fig, name):
    path = OUT / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def load(task):
    return json.loads((OUT / f"{task}.json").read_text())


# ---------------------------------------------------------------------------
# Mechanism: what the centered denominator does to a single coordinate
# ---------------------------------------------------------------------------

@torch.no_grad()
def expected_steps(snrs, steps, reps=512, seed=0):
    """Per-step update of SNRAdamW (lr = 1) on gradients mean + N(0, 1).

    Returns arm -> array (steps, len(snrs)) averaged over ``reps`` independent
    coordinates. The gradient does not depend on the parameters, so the update
    is exactly the parameter change.
    """
    mean = torch.tensor(snrs, dtype=torch.float64)[:, None].expand(-1, reps)
    noise = torch.randn(steps, *mean.shape, generator=torch.Generator().manual_seed(seed),
                        dtype=torch.float64)
    out = {}
    for name in TEMPORAL[1:]:
        denominator, gate = name.split("/")
        p = torch.nn.Parameter(torch.zeros_like(mean))
        opt = SNRAdamW([p], lr=1.0, betas=(0.95, 0.95), denominator=denominator, gate=gate)
        trace = []
        for t in range(steps):
            before = p.detach().clone()
            p.grad = mean + noise[t]
            opt.step()
            trace.append((before - p.detach()).mean(1))
        out[name] = torch.stack(trace).numpy()
    return out


def plot_mechanism():
    snrs = np.logspace(-1.5, 1.5, 25)
    steady = expected_steps(snrs, steps=2000)
    burn = 500
    focus = [3.0]
    early = expected_steps(focus, steps=150, reps=4096, seed=1)

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw=dict(width_ratios=[1.15, 1]))

    for name in TEMPORAL[1:]:
        _, color, line, filled, _ = ARMS[name]
        ax_a.plot(snrs, steady[name][burn:].mean(0), color=color, linestyle=line,
                  **marker_style(color, filled, size=4))
    ax_a.plot(snrs, snrs, color=INK2, linestyle=":", linewidth=1)
    ax_a.text(snrs[-1] * 0.92, snrs[-1] * 1.2, "step = |μ|/σ", color=INK2, ha="right", va="bottom", fontsize=8)
    ax_a.axhline(1.0, color=INK2, linestyle=":", linewidth=1)
    ax_a.text(snrs[0], 1.12, "step = 1", color=INK2, ha="left", va="bottom", fontsize=8)
    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlabel("Gradient SNR of the coordinate, |μ| / σ")
    ax_a.set_ylabel("Mean step along the signal (lr = 1)")
    ax_a.set_title("A. Steady state: centering removes Adam's cap of 1")
    ax_a.set_ylim(3e-4, 60)
    log_ticks(ax_a, "x")
    log_ticks(ax_a, "y")

    steps = np.arange(1, early["adam/none"].shape[0] + 1)
    for name in TEMPORAL[1:]:
        _, color, line, _, _ = ARMS[name]
        ax_b.plot(steps, early[name][:, 0], color=color, linestyle=line)
    ax_b.axvline(50, color=INK2, linewidth=1)
    ax_b.text(53, 0.12, "centered_warmup = 50. Until here the centered\narms divide by √(μ² + σ²) like Adam, so they\n"
              "hide the blue lines. Afterwards they divide by σ.", color=INK2, fontsize=8, va="bottom")
    ax_b.set_xlabel("Update")
    ax_b.set_ylabel("Mean step along the signal (lr = 1)")
    ax_b.set_title(f"B. Start of training at |μ| / σ = {focus[0]:g}")
    ax_b.set_ylim(0, None)

    fig.legend(handles=[arm_handle(n) for n in TEMPORAL[1:]], loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Centered Adam scales momentum by the temporal standard deviation of each coordinate",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.text(0.01, -0.1, "Synthetic gradients μ + N(0, σ²) per coordinate fed to SNRAdamW with betas (0.95, 0.95), "
             "default gate settings. Panel A averages updates 501–2000 over 512 coordinates per SNR; "
             "panel B averages 4,096 coordinates.", color=INK2, fontsize=8)
    fig.tight_layout()
    save(fig, "centered_mechanism.png")


# ---------------------------------------------------------------------------
# Regression ablations
# ---------------------------------------------------------------------------

def plot_factorial(data):
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), sharey=True)
    for ax, task in zip(axes, TASKS):
        res = data[task]["results"]
        base = res["original SNRAdamW"]["mean"]
        for denominator in ("adam", "centered"):
            color = BLUE if denominator == "adam" else ORANGE
            means = [res[f"{denominator}/{gate}"]["mean"] / base for gate in ("none", "snr")]
            ax.plot([0, 1], means, color=color, linewidth=1.6, zorder=2)
            for x, gate, mean in zip((0, 1), ("none", "snr"), means):
                ax.plot([x], [mean], zorder=3, **marker_style(color, gate == "snr", size=7))
        ax.axhline(1.0, color=GRAY, linewidth=1.2, zorder=1)
        ax.set_xticks([0, 1], ["Ungated", "SNR gate"])
        ax.set_xlim(-0.3, 1.3)
        ax.grid(axis="x", visible=False)
        ax.set_title(TASK_TITLES[task])
    axes[0].set_yscale("log")
    axes[0].set_ylim(0.55, 1.85)
    log_ticks(axes[0], "y")
    axes[0].set_ylabel("Mean held-out loss ÷ original SNRAdamW")
    handles = [Line2D([], [], color=BLUE, label="Adam denominator √v", **marker_style(BLUE, True)),
               Line2D([], [], color=ORANGE, label="Centered denominator σ", **marker_style(ORANGE, True)),
               Line2D([], [], color=GRAY, label="Original SNRAdamW, β₂ = 0.999 (ratio 1)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("Matched betas of 0.95, rate tuned per arm. The gate matters most on moving targets; "
                 "centering adds most on the sparse target. Lower is better.",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    save(fig, "regression_factorial.png")


def plot_paired(data):
    order = ["adam/none", "adam/snr", "centered/none", "centered/snr",
             "original SNRAdamW/exact-gate", "adam/snr/exact-gate", "centered/snr/exact-gate",
             "centered/snr/exact-denominator", "centered/snr/exact-both"]
    rows = {name: i for i, name in enumerate(order)}
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.6), sharey=True, sharex=True)
    jitter = np.linspace(-0.18, 0.18, 8)
    for ax, task in zip(axes, TASKS):
        res = data[task]["results"]
        base = np.array(res["original SNRAdamW"]["heldout"])
        for name in order:
            if name not in res:
                continue
            _, color, _, _, probe = ARMS[name]
            ratio = np.array(res[name]["heldout"]) / base
            y = rows[name]
            ax.scatter(ratio, y + jitter, s=14, color=color, alpha=0.45, linewidths=0, zorder=2)
            geo = float(np.exp(np.log(ratio).mean()))
            ax.plot([geo], [y], zorder=3, **marker_style(color, probe, size=8))
            ax.text(1.03, y, f"{int((ratio < 1).sum())}/{len(ratio)}", transform=ax.get_yaxis_transform(),
                    ha="left", va="center", color=INK2, fontsize=8, clip_on=False)
        ax.axvline(1.0, color=GRAY, linewidth=1.2, zorder=1)
        ax.axhline(3.5, color=AXIS, linewidth=0.8)
        ax.text(1.03, -0.75, "Below 1", transform=ax.get_yaxis_transform(), ha="left", va="center",
                color=INK2, fontsize=7.5, clip_on=False)
        ax.set_xscale("log")
        ax.set_title(TASK_TITLES[task])
        ax.set_xlabel("Loss ÷ original SNRAdamW, same seed")
        ax.grid(axis="y", visible=False)
        if task in ("sparse", "dense"):
            ax.text(0.5, 6.5, "Exact probes were\nrun only on the\nmoving tasks", ha="center", va="center",
                    color=INK2, fontsize=8, transform=ax.get_yaxis_transform())
    axes[0].set_yticks(range(len(order)), [ARMS[n][0] for n in order])
    axes[0].set_ylim(len(order) - 0.5, -0.5)
    axes[0].set_xlim(0.22, 3.2)
    log_ticks(axes[0], "x")
    handles = [Line2D([], [], linestyle="", label="One evaluation seed", marker="o", markersize=5,
                      markerfacecolor=INK2, markeredgecolor=INK2, alpha=0.5),
               Line2D([], [], linestyle="", label="Geometric mean, temporal estimates",
                      **marker_style(INK2, False, size=8)),
               Line2D([], [], linestyle="", label="Geometric mean, exact probe", **marker_style(INK2, True, size=8)),
               Line2D([], [], color=GRAY, label="Original SNRAdamW (ratio 1)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle("Paired by seed: features, label noise and minibatches are shared across arms. "
                 "Below 1 beats the original SNRAdamW on that seed.", x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout(w_pad=3)
    save(fig, "regression_paired.png")


def plot_lr(data):
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    for ax, task in zip(axes, TASKS):
        rates = data[task]["rates"]
        res = data[task]["results"]
        for name in TEMPORAL:
            _, color, line, filled, _ = ARMS[name]
            dev = res[name]["dev_by_lr"]
            ax.plot(rates, dev, color=color, linestyle=line, **marker_style(color, filled, size=4))
            best = rates.index(res[name]["lr"])
            ax.plot([rates[best]], [dev[best]], marker="o", markersize=11, markerfacecolor="none",
                    markeredgecolor=color, markeredgewidth=1.2, linestyle="")
        ax.set_xscale("log")
        ax.set_yscale("log")
        log_ticks(ax, "y")
        ax.set_title(TASK_TITLES[task])
        ax.set_xlabel("Learning rate")
        ax.set_ylabel("Dev-seed excess MSE (mean, 4 seeds)" if task == "sparse" else "")
    handles = [arm_handle(n) for n in TEMPORAL]
    handles.append(Line2D([], [], linestyle="", marker="o", markersize=11, markerfacecolor="none",
                          markeredgecolor=INK2, label="Selected rate"))
    fig.legend(handles=handles, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("Learning-rate selection on the development seeds", x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    save(fig, "regression_lr.png")


def compute_curves(data):
    from benchmark_variance_estimators import Config, DRIFT_PRESET, SWITCH_PRESET
    from benchmark_whitening import regression

    torch.set_num_threads(1)
    curves = {}
    for task in TASKS:
        committed = data[task]
        # Each (arm, rate) trajectory is independent of the others, so rerunning
        # only the selected rates reproduces the committed selection.
        rates = sorted({row["lr"] for row in committed["results"].values()})
        seeds = committed["dev_seeds"] + committed["eval_seeds"]
        rerun = regression(task, seeds, rates, len(committed["dev_seeds"]), record_curves=True)
        stride = 10 if task in ("sparse", "dense") else 1
        entry, worst = {}, 0.0
        for name, row in rerun["results"].items():
            reference = committed["results"][name]
            if row["lr"] != reference["lr"]:
                raise RuntimeError(f"{task}/{name}: selected {row['lr']}, committed {reference['lr']}")
            # float32 rounding differs between CPUs and compounds over 5,000 updates.
            if not math.isclose(row["mean"], reference["mean"], rel_tol=1e-2):
                raise RuntimeError(f"{task}/{name}: held-out mean {row['mean']} vs committed {reference['mean']}")
            worst = max(worst, abs(row["mean"] / reference["mean"] - 1))
            entry[name] = dict(lr=row["lr"], curve=[float(f"{v:.5g}") for v in row["curve"][stride - 1::stride]])
        preset = {"drift": DRIFT_PRESET, "switch": SWITCH_PRESET}.get(task, {"n_steps": 5000})
        cfg = Config(task=task, **preset)
        curves[task] = dict(steps=list(range(stride, cfg.n_steps + 1, stride)), drift_period=cfg.drift_period,
                            switch_step=cfg.switch_step, results=entry)
        print(f"curves for {task}: rates match; largest relative change in a held-out mean {worst:.1e}")
    path = OUT / "curves.json"
    path.write_text(json.dumps(curves, indent=1) + "\n")
    print(f"wrote {path}")
    return curves


def plot_curves(curves):
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    for ax, task in zip(axes, TASKS):
        entry = curves[task]
        steps = np.array(entry["steps"])
        for name in TEMPORAL:
            _, color, line, _, _ = ARMS[name]
            curve = np.array(entry["results"][name]["curve"])
            x = steps
            if task == "drift":
                # The target cycles every drift_period updates; average over one cycle.
                window = entry["drift_period"]
                curve = np.convolve(curve, np.ones(window) / window, mode="valid")
                x = steps[window - 1:]
            ax.plot(x, curve, color=color, linestyle=line)
        if task == "switch":
            ax.axvspan(entry["switch_step"], steps[-1], color=GRID, alpha=0.5, linewidth=0, zorder=0)
            ax.axvline(entry["switch_step"], color=INK2, linewidth=1)
            ax.text(0.98, 0.97, "scored", transform=ax.transAxes, color=INK2, fontsize=8, va="top", ha="right")
        elif task == "drift":
            start = steps[-1] - 2 * entry["drift_period"]
            ax.axvspan(start, steps[-1], color=GRID, alpha=0.5, linewidth=0, zorder=0)
            ax.text(start - 8, 0.97, "scored", transform=ax.get_xaxis_transform(),
                    color=INK2, fontsize=8, va="top", ha="right")
            ax.text(0.97, 0.3, f"Moving mean over one\n{entry['drift_period']}-update drift cycle",
                    transform=ax.transAxes, color=INK2, fontsize=8, ha="right")
        else:
            ax.text(0.98, 0.97, "scored at the last update", transform=ax.transAxes,
                    color=INK2, fontsize=8, va="top", ha="right")
        ax.set_yscale("log")
        log_ticks(ax, "y")
        ax.set_xlim(0, steps[-1])
        ax.set_title(TASK_TITLES[task])
        ax.set_xlabel("Update")
        ax.set_ylabel("Held-out excess MSE (mean, 8 seeds)" if task == "sparse" else "")
    fig.legend(handles=[Line2D([], [], color=ARMS[n][1], linestyle=ARMS[n][2], label=ARMS[n][0])
                        for n in TEMPORAL], loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.09))
    fig.suptitle("Learning curves at each arm's selected rate", x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    save(fig, "regression_curves.png")


# ---------------------------------------------------------------------------
# Geometry: batch scaling at a fixed checkpoint, rotated gradient noise
# ---------------------------------------------------------------------------

def plot_geometry():
    batch = json.loads((OUT / "batch.json").read_text())
    basis = json.loads((OUT / "basis.json").read_text())
    batches = sorted({r["batch"] for r in batch})
    methods = [("oracle", "Oracle whitening", GRAY, "-", True),
               ("frozen_centered", "Frozen centered", AQUA, "-", True),
               ("live_none", "Live centered, ungated", ORANGE, "--", False),
               ("live_snr", "Live centered + SNR gate", ORANGE, "-", True)]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2))
    for ax, key, ylabel, title in (
            (axes[0, 0], "noise_trace", "Trace of the update covariance",
             "A. Noise in one update grows with batch for the live optimizer"),
            (axes[0, 1], "mean_norm", "Norm of the mean update",
             "B. The mean update grows as √B for every method (8× from 4 to 256)")):
        for method, label, color, line, filled in methods:
            values = np.array([[r[key] for r in batch if r["batch"] == b and r["method"] == method]
                               for b in batches])
            ax.scatter(np.repeat(batches, values.shape[1]), values.ravel(), s=10, color=color,
                       alpha=0.35, linewidths=0, zorder=2)
            ax.plot(batches, values.mean(1), color=color, linestyle=line, label=label, zorder=3,
                    **marker_style(color, filled, size=6))
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(batches, [str(b) for b in batches])
        log_ticks(ax, "y")
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("Batch size B")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
    # The four lines overlap in panel B, whose upper left is empty.
    axes[0, 1].legend(loc="upper left", title="Panels A and B", title_fontsize=8, alignment="left")

    rows = basis["rows"]
    dev, evaluation = set(basis["dev_seeds"]), basis["eval_seeds"]
    angles = sorted({r["angle"] for r in rows})
    basis_methods = [("coordinate", "Coordinate gate (SNRAdamW)", AQUA),
                     ("second_moment", "Raw-Gram basis", BLUE),
                     ("covariance", "Centered basis", ORANGE)]
    offsets = dict(zip([m for m, _, _ in basis_methods], (-6, 0, 6)))
    for method, label, color in basis_methods:
        losses, aligned = [], []
        for angle in angles:
            cell = [r for r in rows if r["angle"] == angle and r["method"] == method]
            rates = sorted({r["lr"] for r in cell})
            best = min(rates, key=lambda lr: np.mean([r["loss"] for r in cell if r["lr"] == lr and r["seed"] in dev]))
            chosen = sorted((r for r in cell if r["lr"] == best and r["seed"] in evaluation), key=lambda r: r["seed"])
            losses.append([r["loss"] for r in chosen])
            aligned.append([r["row_alignment_at_40"] for r in chosen])
        losses = np.array(losses)
        x = np.array(angles) + offsets[method]
        axes[1, 0].scatter(np.repeat(x, losses.shape[1]), losses.ravel(), s=10, color=color, alpha=0.35,
                           linewidths=0, zorder=2)
        axes[1, 0].plot(x, losses.mean(1), color=color, label=label, zorder=3, **marker_style(color, True))
        if method != "coordinate":
            aligned = np.array(aligned, dtype=float)
            axes[1, 1].scatter(np.repeat(x, aligned.shape[1]), aligned.ravel(), s=10, color=color, alpha=0.35,
                               linewidths=0, zorder=2)
            axes[1, 1].plot(x, aligned.mean(1), color=color, label=label, zorder=3, **marker_style(color, True))
    axes[1, 0].set_yscale("log")
    log_ticks(axes[1, 0], "y")
    axes[1, 0].set_ylabel("Final 50-step mean loss")
    axes[1, 0].set_title("C. Loss when the noise axis rotates away from the target")
    axes[1, 0].legend(loc="lower left")
    axes[1, 1].set_ylabel("cos² (leading learned row axis, true noise axis)")
    axes[1, 1].set_title("D. Centering finds the noise axis; loss need not follow")
    axes[1, 1].legend(loc="lower left")
    for ax in axes[1]:
        ax.set_xticks(angles, [f"{a}°" for a in angles])
        ax.set_xlabel("Angle between the noise axis and the target")
        ax.grid(axis="x", visible=False)
    fig.suptitle("Geometry experiments: means over evaluation seeds, dots are single seeds",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.text(0.01, -0.02, "A–B: eight fitted checkpoints per batch size, 4,096 independent next gradients each. "
             "C–D: 6×6 quadratic with a fixed rank-one target, rate selected on four development seeds; "
             "alignment measured at update 40.", color=INK2, fontsize=8)
    fig.tight_layout()
    save(fig, "geometry.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recompute-curves", action="store_true",
                        help="rerun the selected rates to rebuild curves.json (a few minutes on one CPU)")
    args = parser.parse_args()
    style()
    data = {task: load(task) for task in TASKS}
    curves_path = OUT / "curves.json"
    if args.recompute_curves or not curves_path.exists():
        curves = compute_curves(data)
    else:
        curves = json.loads(curves_path.read_text())
    plot_mechanism()
    plot_factorial(data)
    plot_paired(data)
    plot_lr(data)
    plot_curves(curves)
    plot_geometry()


if __name__ == "__main__":
    main()
