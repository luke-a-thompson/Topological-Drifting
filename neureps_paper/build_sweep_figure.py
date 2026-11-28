"""Summarize the alpha/tau sweep and draw its figure.

Each sweep cell is paired by seed with the Euclidean run of the tagged suite.
Effects are reported in units of the Euclidean seed standard deviation.

    uv run --frozen --extra paper python neureps_paper/build_sweep_figure.py \
        --suite paper_results/neurips-workshop-v1 --sweep paper_results/sweep-v1
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np
from scipy import stats

PAPER_DIR = Path(__file__).resolve().parent
TASKS = (("earthquakes", "Earthquakes"), ("brain", "Brain"), ("traffic", "Traffic"))
ALPHAS = (0.0, 0.1, 1.0, 10.0)
TAUS = (0.0, 0.5, 2.0)
CONTROLS = ("graph_off", "pointwise", "permuted")
CONTROL_COLORS = ("#7a7a7a", "#e6ab02", "#7b3294", "#1769aa")
CONTROL_LABELS = ("graph off", "pointwise", "permuted $L$", "native $L$")


def _tag(value: float) -> str:
    return f"{value:g}".replace(".", "p")


def _load(directory: Path) -> dict[int, float]:
    values = {}
    for seed in range(10):
        record = json.loads((directory / f"seed-{seed}.json").read_text())
        values[seed] = float(record["evaluation"]["metrics"]["checkpoint"]["W1"])
    return values


def summarize(suite: Path, sweep: Path) -> dict:
    out = {}
    for task, _ in TASKS:
        euclidean = _load(suite / f"{task}_mlp_euclidean")
        scale = statistics.stdev(euclidean.values())
        cells = {}
        for alpha in ALPHAS:
            for tau in TAUS:
                if (alpha, tau) == (0.0, 0.0):
                    continue
                directory = (
                    suite / f"{task}_mlp_hodge"
                    if (alpha, tau) == (0.1, 0.5)
                    else sweep / f"{task}_mlp_hodge_a{_tag(alpha)}_t{_tag(tau)}"
                )
                hodge = _load(directory)
                diff = np.array([hodge[s] - euclidean[s] for s in range(10)]) / scale
                low, high = stats.t.interval(
                    0.95, 9, loc=diff.mean(), scale=stats.sem(diff)
                )
                cells[f"{alpha:g},{tau:g}"] = {
                    "alpha": alpha,
                    "tau": tau,
                    "mean_sd": float(diff.mean()),
                    "ci_low_sd": float(low),
                    "ci_high_sd": float(high),
                    "p_value": float(stats.ttest_1samp(diff, 0.0).pvalue),
                    "hodge_mean": statistics.fmean(hodge.values()),
                }
        out[task] = {
            "euclidean_mean": statistics.fmean(euclidean.values()),
            "euclidean_sd": scale,
            "cells": cells,
        }
    return out


def summarize_brain_controls(suite: Path, sweep: Path) -> dict:
    """Brain GCN predictor controls, in graph-off run-to-run s.d."""
    groups = [_load(sweep / f"brain_gcn_{name}") for name in CONTROLS]
    groups.append(_load(suite / "brain_gcn_euclidean"))
    center = statistics.fmean(groups[0].values())
    scale = statistics.stdev(groups[0].values())
    comparisons = {}
    for name, (left, right) in {
        "pointwise_minus_graph_off": (0, 1),
        "permuted_minus_pointwise": (1, 2),
        "native_minus_permuted": (2, 3),
        "native_minus_graph_off": (0, 3),
    }.items():
        diff = np.array([groups[right][s] - groups[left][s] for s in range(10)]) / scale
        low, high = stats.t.interval(0.95, 9, loc=diff.mean(), scale=stats.sem(diff))
        comparisons[name] = {
            "mean_sd": float(diff.mean()),
            "ci_low_sd": float(low),
            "ci_high_sd": float(high),
            "p_value": float(stats.ttest_1samp(diff, 0.0).pvalue),
        }
    return {
        "means": dict(
            zip(
                ("graph_off", "pointwise", "permuted", "native"),
                (statistics.fmean(g.values()) for g in groups),
                strict=True,
            )
        ),
        "graph_off_sd": scale,
        "comparisons": comparisons,
        "relative": [{s: (v - center) / scale for s, v in g.items()} for g in groups],
    }


def draw_brain_controls(controls: dict, output: Path) -> None:
    """Same layout as the earthquake panel drawn by build_artifacts.py."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"font.family": "serif", "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42}
    )
    groups = controls["relative"]
    figure, axis = plt.subplots(figsize=(3.60, 0.95))
    for seed in range(10):
        values = [group[seed] for group in groups]
        axis.plot(
            [0, 1, 2], values[:3], color="#aaaaaa", alpha=0.28, linewidth=0.55, zorder=1
        )
        axis.plot(
            [2, 3], values[2:], color="#aaaaaa", alpha=0.28, linewidth=0.55, zorder=1
        )
        axis.scatter(
            [0, 1, 2, 3],
            values,
            c=list(CONTROL_COLORS),
            s=12,
            edgecolors="white",
            linewidths=0.35,
            zorder=2,
        )
    for position, (group, color) in enumerate(zip(groups, CONTROL_COLORS, strict=True)):
        mean = statistics.fmean(group.values())
        axis.plot(
            [position - 0.18, position + 0.18],
            [mean, mean],
            color=color,
            linewidth=3.0,
            solid_capstyle="butt",
            zorder=3,
        )
    axis.axhline(0.0, color="#999999", linewidth=0.5, linestyle=":", zorder=0)
    axis.set_xticks([0, 1, 2, 3], list(CONTROL_LABELS))
    axis.set_xlim(-0.35, 3.35)
    axis.set_ylabel(r"$\Delta W_1$ (s.d.)")
    axis.set_title("(c) Brain", fontsize=8, pad=2)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.tick_params(labelsize=7, width=0.6, length=2.5)
    axis.spines["left"].set_linewidth(0.6)
    axis.spines["bottom"].set_linewidth(0.6)
    figure.savefig(
        output,
        bbox_inches="tight",
        pad_inches=0.025,
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(figure)


def draw(summary: dict, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    plt.rcParams.update(
        {"font.family": "serif", "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42}
    )
    cmap = LinearSegmentedColormap.from_list(
        "diverging", ["#1769aa", "#f0efec", "#c0392b"]
    )
    limit = 1.5
    figure, axes = plt.subplots(
        1, len(TASKS), figsize=(3.5, 1.35), sharey=True, constrained_layout=True
    )
    for axis, (task, title) in zip(axes, TASKS, strict=True):
        grid = np.full((len(TAUS), len(ALPHAS)), np.nan)
        for j, alpha in enumerate(ALPHAS):
            for i, tau in enumerate(TAUS):
                cell = summary[task]["cells"].get(f"{alpha:g},{tau:g}")
                if cell is None:
                    continue
                grid[i, j] = cell["mean_sd"]
                excludes_zero = cell["ci_low_sd"] > 0 or cell["ci_high_sd"] < 0
                value = cell["mean_sd"]
                label = "0.0" if abs(value) < 0.05 else f"{value:.1f}"
                label = label.replace("-", "\u2212")
                if excludes_zero:
                    label += "*"
                axis.text(
                    j,
                    i,
                    label,
                    ha="center",
                    va="center",
                    fontsize=5.5,
                    color="white" if abs(value) > 0.9 else "#222222",
                )
        axis.imshow(
            grid, cmap=cmap, vmin=-limit, vmax=limit, origin="lower", aspect="auto"
        )
        axis.text(0, 0, "Euc.", ha="center", va="center", fontsize=6.0, color="#777777")
        axis.add_patch(
            plt.Rectangle((0.5, 0.5), 1, 1, fill=False, edgecolor="#222222", lw=0.8)
        )
        axis.set_title(title, fontsize=8, pad=2)
        axis.set_xticks(range(len(ALPHAS)), [f"{a:g}" for a in ALPHAS])
        axis.set_yticks(range(len(TAUS)), [f"{t:g}" for t in TAUS])
        axis.tick_params(length=0, labelsize=7)
        axis.set_xlabel(r"$\alpha$", labelpad=1)
        for spine in axis.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel(r"$\tau$", labelpad=1)
    figure.savefig(
        output,
        bbox_inches="tight",
        pad_inches=0.02,
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--sweep", type=Path, required=True)
    args = parser.parse_args()
    summary = summarize(args.suite, args.sweep)
    controls = summarize_brain_controls(args.suite, args.sweep)
    summary["brain_gcn_controls"] = {
        k: v for k, v in controls.items() if k != "relative"
    }
    (PAPER_DIR / "sweep_statistics.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    draw(
        {k: v for k, v in summary.items() if k != "brain_gcn_controls"},
        PAPER_DIR / "figures" / "sweep.pdf",
    )
    draw_brain_controls(controls, PAPER_DIR / "figures" / "graph_control_brain.pdf")


if __name__ == "__main__":
    main()
