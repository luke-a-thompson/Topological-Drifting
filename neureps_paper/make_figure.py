"""Build the main result figure from the frozen benchmark artifacts."""

from __future__ import annotations

import csv
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "paper_results"
FIGURES = Path(__file__).resolve().parent / "figures"
EUCLIDEAN = "#1769aa"
HODGE = "#d95f02"
DISABLED = "#7a7a7a"
PERMUTED = "#7b3294"


def read_runs(path: Path) -> dict[int, float]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = csv.DictReader(handle)
        return {
            int(row["seed"]): float(row["metric.checkpoint.W1"])
            for row in rows
            if row["status"] == "complete"
        }


def paired_summary(left: dict[int, float], right: dict[int, float]) -> tuple[float, float, float, float]:
    seeds = sorted(set(left) & set(right))
    if len(seeds) != 10:
        raise ValueError(f"expected ten matched seeds, found {seeds}")
    difference = np.asarray([left[seed] - right[seed] for seed in seeds])
    interval = stats.t.interval(
        0.95,
        len(difference) - 1,
        loc=float(difference.mean()),
        scale=stats.sem(difference),
    )
    _statistic, p_value = stats.ttest_rel(
        [left[seed] for seed in seeds],
        [right[seed] for seed in seeds],
    )
    return float(difference.mean()), float(interval[0]), float(interval[1]), float(p_value)


def earthquake_laplacian() -> np.ndarray:
    with (ROOT / "datasets" / "earthquakes" / "eqs.pkl").open("rb") as handle:
        pickle.load(handle)
        return np.asarray(pickle.load(handle), dtype=np.float64)


def style_axis(axis: plt.Axes) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(labelsize=7, width=0.6, length=2.5)
    axis.spines["left"].set_linewidth(0.6)
    axis.spines["bottom"].set_linewidth(0.6)


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8,
            "axes.labelsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    FIGURES.mkdir(parents=True, exist_ok=True)

    brain_laplacian = np.asarray(
        scipy.io.loadmat(ROOT / "datasets" / "brain" / "lap.mat")["L"],
        dtype=np.float64,
    )
    brain_eigenvalues = np.linalg.eigvalsh(0.5 * (brain_laplacian + brain_laplacian.T))
    earthquake = earthquake_laplacian()
    earthquake_eigenvalues = np.linalg.eigvalsh(0.5 * (earthquake + earthquake.T))
    spectrum_figure, spectrum_axis = plt.subplots(figsize=(3.05, 1.38))
    frequency = np.linspace(0.0, 2.05, 500)
    response = (1.0 + 0.1 * frequency) * np.exp(-0.5 * frequency)
    spectrum_axis.plot(frequency, response, color=HODGE, linewidth=2.0, label=r"$h(\lambda)$")
    spectrum_axis.vlines(
        np.clip(brain_eigenvalues, 0.0, None),
        0.377,
        0.394,
        color=EUCLIDEAN,
        alpha=0.28,
        linewidth=0.45,
        label=r"brain $\lambda_i$",
    )
    spectrum_axis.vlines(
        np.clip(earthquake_eigenvalues, 0.0, None),
        0.405,
        0.422,
        color="#4daf4a",
        alpha=0.22,
        linewidth=0.4,
        label=r"earthquake $\lambda_i$",
    )
    spectrum_axis.set_xlim(0.0, 2.05)
    spectrum_axis.set_ylim(0.36, 1.04)
    spectrum_axis.set_xlabel(r"Hodge eigenvalue $\lambda$")
    spectrum_axis.set_ylabel(r"update multiplier $h(\lambda)$")
    spectrum_axis.legend(loc="upper right", frameon=False, fontsize=5.5, handlelength=1.4, labelspacing=0.25)
    style_axis(spectrum_axis)
    spectrum_figure.savefig(FIGURES / "loss_geometry.pdf", bbox_inches="tight", pad_inches=0.025)
    plt.close(spectrum_figure)

    disabled = read_runs(
        RESULTS
        / "protocol_corrected_gcn_euclidean_earthquakes_spatial_control"
        / "runs.csv"
    )
    euclidean = read_runs(
        RESULTS / "protocol_corrected_gcn_euclidean_earthquakes_spatial" / "runs.csv"
    )
    permuted = read_runs(
        RESULTS
        / "protocol_corrected_gcn_euclidean_earthquakes_permuted"
        / "runs.csv"
    )
    hodge = read_runs(
        RESULTS / "protocol_corrected_gcn_hodge_earthquakes_spatial" / "runs.csv"
    )
    seeds = sorted(set(disabled) & set(permuted) & set(euclidean) & set(hodge))
    if len(seeds) != 10:
        raise ValueError(f"expected ten common earthquake seeds, found {seeds}")
    if not all(permuted[seed] < disabled[seed] for seed in seeds):
        raise ValueError("expected the permuted GCN to beat graph-off on every seed")
    result_figure, result_axis = plt.subplots(figsize=(3.60, 1.38))
    groups = [disabled, permuted, euclidean, hodge]
    colors = [DISABLED, PERMUTED, EUCLIDEAN, HODGE]
    for seed in seeds:
        values = [group[seed] for group in groups]
        result_axis.plot([0, 1], values[:2], color=PERMUTED, alpha=0.20, linewidth=0.65, zorder=1)
        result_axis.plot([1, 2, 3], values[1:], color="#aaaaaa", alpha=0.28, linewidth=0.55, zorder=1)
        result_axis.scatter([0, 1, 2, 3], values, c=colors, s=12, edgecolors="white", linewidths=0.35, zorder=2)
    means = [np.mean([group[seed] for seed in seeds]) for group in groups]
    for position, (mean, color) in enumerate(zip(means, colors, strict=True)):
        result_axis.plot([position - 0.18, position + 0.18], [mean, mean], color=color, linewidth=3.0, solid_capstyle="butt", zorder=3)
    difference, lower, upper, p_value = paired_summary(permuted, disabled)
    alignment_difference, alignment_lower, alignment_upper, alignment_p_value = paired_summary(euclidean, permuted)
    result_axis.set_xticks(
        [0, 1, 2, 3],
        ["graph off\nEuclidean", "permuted $L$\nEuclidean", "native $L$\nEuclidean", "native $L$\nHodge"],
    )
    result_axis.set_xlim(-0.35, 3.35)
    result_axis.set_ylim(5.714, 5.767)
    result_axis.set_ylabel(r"checkpoint Sinkhorn $W_1$ (lower is better)")
    style_axis(result_axis)
    result_figure.savefig(FIGURES / "graph_control.pdf", bbox_inches="tight", pad_inches=0.025)
    plt.close(result_figure)
    print(
        "Permuted GCN minus graph-off: "
        f"{difference:.8f}, 95% CI [{lower:.8f}, {upper:.8f}], p={p_value:.3g}"
    )
    print(
        "Native GCN minus permuted GCN: "
        f"{alignment_difference:.8f}, 95% CI [{alignment_lower:.8f}, "
        f"{alignment_upper:.8f}], p={alignment_p_value:.3g}"
    )


if __name__ == "__main__":
    main()
