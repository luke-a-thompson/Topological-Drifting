"""Export compact benchmark evidence and derive every numeric paper artifact."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import pickle
import statistics
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = Path(__file__).resolve().parent
SUITE_MANIFEST = ROOT / "paper" / "suite-v1.json"
EVIDENCE_DIR = ROOT / "paper" / "evidence" / "neurips-workshop-v1"
GENERATED_DIR = PAPER_DIR / "generated"
FIGURES_DIR = PAPER_DIR / "figures"
INTERVENTION_SCRIPT = PAPER_DIR / "intervention_diagnostics.py"

EUCLIDEAN = "#1769aa"
HODGE = "#d95f02"
DISABLED = "#7a7a7a"
POINTWISE = "#e6ab02"
PERMUTED = "#7b3294"

PAIR_ROWS = (
    ("Brain", "MLP", "brain_mlp_euclidean", "brain_mlp_hodge"),
    (
        "Earthquakes",
        "MLP",
        "earthquakes_mlp_euclidean",
        "earthquakes_mlp_hodge",
    ),
    ("Traffic", "MLP", "traffic_mlp_euclidean", "traffic_mlp_hodge"),
    (
        "Single cell",
        "MLP",
        "single_cell_mlp_euclidean",
        "single_cell_mlp_hodge",
    ),
    ("Ocean", "MLP", "ocean_mlp_euclidean", "ocean_mlp_hodge"),
    ("Brain", "GCN", "brain_gcn_euclidean", "brain_gcn_hodge"),
    (
        "Earthquakes",
        "GCN",
        "earthquakes_gcn_euclidean",
        "earthquakes_gcn_hodge",
    ),
)

EVIDENCE_FIELDS = (
    "suite",
    "variant",
    "runner",
    "task",
    "seed",
    "checkpoint_sinkhorn1",
    "inference_median_seconds",
    "inference_solver_steps",
    "parameter_count",
    "active_parameter_count",
    "graph_first_layer_ratio",
    "graph_final_layer_ratio",
    "code_revision",
    "code_state_sha256",
    "external_source_revision",
    "split_test_indices_sha256",
    "graph_mode",
    "graph_native_sha256",
    "graph_applied_sha256",
    "operator_permutation_seed",
    "record_path",
    "record_sha256",
    "checkpoint_path",
    "checkpoint_sha256",
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checkpoint_sinkhorn1(record: Mapping[str, Any]) -> float:
    metrics = record["evaluation"]["metrics"]
    if "checkpoint" in metrics:
        checkpoint = metrics["checkpoint"]
        key = "W1_4" if record["task"] == "single_cell" else "W1"
        return float(checkpoint[key])
    return float(metrics["W1"])


def _split_hash(record: Mapping[str, Any]) -> str:
    if "split_protocol" in record:
        return str(record["split_protocol"]["test_indices_sha256"])
    return str(record["configuration"]["splits"]["test"]["indices_sha256"])


def _graph_metadata(record: Mapping[str, Any]) -> Mapping[str, Any]:
    graph = record.get("configuration", {}).get("graph_operator")
    return {} if graph is None else graph


def _validate_complete_suite(
    results: Path, manifest: Mapping[str, Any]
) -> tuple[dict[str, Any], list[tuple[Path, dict[str, Any]]]]:
    summary_path = results / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"missing suite summary: {summary_path}")
    summary = json.loads(summary_path.read_text())
    if (
        summary.get("suite") != manifest["suite_id"]
        or summary.get("status") != "complete"
    ):
        raise ValueError("results are not a complete instance of the paper suite")
    if summary.get("worktree_dirty"):
        raise ValueError("final evidence cannot be exported from a dirty worktree run")
    if not summary.get("exact_tags"):
        raise ValueError("final evidence must come from an exactly tagged commit")
    expected = {
        (variant["id"], int(seed))
        for variant in manifest["variants"]
        for seed in manifest["seeds"]
    }
    observed = {(run.get("variant"), int(run["seed"])) for run in summary["runs"]}
    if observed != expected or len(summary["runs"]) != len(expected):
        raise ValueError("suite records do not match the versioned variant/seed matrix")

    records = []
    for run in summary["runs"]:
        if run.get("status") != "complete":
            raise ValueError(
                f"incomplete run: {run.get('variant')} seed {run.get('seed')}"
            )
        record_path = results / run["record"]
        record = json.loads(record_path.read_text())
        if record.get("status") != "complete":
            raise ValueError(f"incomplete raw record: {record_path}")
        if record.get("variant") != run["variant"]:
            raise ValueError(f"variant mismatch: {record_path}")
        seed = record.get("configuration", {}).get("seed")
        if seed is None:
            seed = record.get("configuration", {}).get("run", {}).get("seed")
        if int(seed) != int(run["seed"]):
            raise ValueError(f"seed mismatch: {record_path}")
        if run["baseline"] == "native":
            if record.get("source_revision") != summary["source_revision"]:
                raise ValueError(f"native source revision mismatch: {record_path}")
            if record.get("worktree_state_sha256") != summary["worktree_state_sha256"]:
                raise ValueError(f"native worktree state mismatch: {record_path}")
        else:
            adapter = record.get("adapter", {})
            if adapter.get("source_revision") != summary["source_revision"]:
                raise ValueError(f"adapter source revision mismatch: {record_path}")
            if adapter.get("worktree_state_sha256") != summary["worktree_state_sha256"]:
                raise ValueError(f"adapter worktree state mismatch: {record_path}")
        checkpoint = record.get("checkpoint") or {}
        checkpoint_name = checkpoint.get("path")
        checkpoint_hash = checkpoint.get("sha256")
        if not checkpoint_name or not checkpoint_hash:
            raise ValueError(f"record has no checkpoint provenance: {record_path}")
        checkpoint_path = Path(checkpoint_name).expanduser().resolve()
        if not checkpoint_path.is_relative_to(results.resolve()):
            raise ValueError(
                f"checkpoint is outside the suite directory: {record_path}"
            )
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"missing checkpoint: {checkpoint_path}")
        if file_sha256(checkpoint_path) != checkpoint_hash:
            raise ValueError(f"checkpoint hash mismatch: {checkpoint_path}")
        records.append((record_path, record))
    return summary, records


def _calculate_intervention_diagnostics() -> dict[str, Any]:
    spec = importlib.util.spec_from_file_location(
        "intervention_diagnostics", INTERVENTION_SCRIPT
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {INTERVENTION_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.calculate_diagnostics()


def export_evidence(
    results: Path,
    *,
    archive_url: str | None,
    archive_sha256: str | None,
) -> None:
    manifest = json.loads(SUITE_MANIFEST.read_text())
    summary, records = _validate_complete_suite(results, manifest)
    rows = []
    external_revisions = set()
    for record_path, record in records:
        graph = _graph_metadata(record)
        graph_diagnostics = record.get("graph_term_diagnostics") or {}
        graph_layers = graph_diagnostics.get("layers") or []
        external_revision = (
            str(record["source_revision"]) if record.get("method") == "i-tfm" else ""
        )
        if external_revision:
            external_revisions.add(external_revision)
        rows.append(
            {
                "suite": manifest["suite_id"],
                "variant": record["variant"],
                "runner": "tfm" if record.get("method") == "i-tfm" else "native",
                "task": record["task"],
                "seed": int(
                    record["configuration"].get(
                        "seed", record["configuration"].get("run", {}).get("seed")
                    )
                ),
                "checkpoint_sinkhorn1": _checkpoint_sinkhorn1(record),
                "inference_median_seconds": float(
                    record["inference"]["seconds"]["median"]
                ),
                "inference_solver_steps": int(record["inference"]["solver_steps"]),
                "parameter_count": int(record["parameter_count"]),
                "active_parameter_count": int(
                    record.get("active_parameter_count", record["parameter_count"])
                ),
                "graph_first_layer_ratio": (
                    graph_layers[0]["graph_to_pointwise_ratio"] if graph_layers else ""
                ),
                "graph_final_layer_ratio": graph_diagnostics.get(
                    "final_layer_ratio", ""
                ),
                "code_revision": summary["source_revision"],
                "code_state_sha256": summary["worktree_state_sha256"],
                "external_source_revision": external_revision,
                "split_test_indices_sha256": _split_hash(record),
                "graph_mode": graph.get("mode", ""),
                "graph_native_sha256": graph.get("native_sha256", ""),
                "graph_applied_sha256": graph.get("applied_sha256", ""),
                "operator_permutation_seed": graph.get("permutation_seed", ""),
                "record_path": str(record_path.relative_to(results)),
                "record_sha256": file_sha256(record_path),
                "checkpoint_path": str(
                    Path(record["checkpoint"]["path"])
                    .resolve()
                    .relative_to(results.resolve())
                ),
                "checkpoint_sha256": record["checkpoint"]["sha256"],
            }
        )
    rows.sort(key=lambda row: (str(row["variant"]), int(row["seed"])))
    intervention_data = _calculate_intervention_diagnostics()
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    evidence_path = EVIDENCE_DIR / "runs.csv"
    with evidence_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=EVIDENCE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    intervention_path = EVIDENCE_DIR / "intervention.json"
    intervention_path.write_text(
        json.dumps(intervention_data, indent=2, sort_keys=True) + "\n"
    )
    provenance = {
        "schema_version": 1,
        "suite": manifest["suite_id"],
        "suite_manifest": str(SUITE_MANIFEST.relative_to(ROOT)),
        "suite_manifest_sha256": file_sha256(SUITE_MANIFEST),
        "evidence_csv": str(evidence_path.relative_to(ROOT)),
        "evidence_csv_sha256": file_sha256(evidence_path),
        "run_count": len(rows),
        "code_revision": summary["source_revision"],
        "code_tags": summary["exact_tags"],
        "code_state_sha256": summary["worktree_state_sha256"],
        "uv_lock_sha256": summary.get("uv_lock_sha256"),
        "external_source_revisions": sorted(external_revisions),
        "intervention_diagnostics": {
            "path": str(intervention_path.relative_to(ROOT)),
            "sha256": file_sha256(intervention_path),
            "generator": str(INTERVENTION_SCRIPT.relative_to(ROOT)),
            "generator_sha256": file_sha256(INTERVENTION_SCRIPT),
        },
        "checkpoint_archive": {
            "url": archive_url,
            "sha256": archive_sha256,
            "status": "published" if archive_url and archive_sha256 else "pending",
        },
    }
    (EVIDENCE_DIR / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    )


def load_evidence() -> list[dict[str, Any]]:
    evidence_path = EVIDENCE_DIR / "runs.csv"
    provenance_path = EVIDENCE_DIR / "provenance.json"
    if not evidence_path.is_file() or not provenance_path.is_file():
        raise FileNotFoundError(
            "tracked paper evidence is missing; export a complete suite first"
        )
    provenance = json.loads(provenance_path.read_text())
    if file_sha256(evidence_path) != provenance["evidence_csv_sha256"]:
        raise ValueError("evidence CSV does not match its provenance hash")
    if file_sha256(SUITE_MANIFEST) != provenance["suite_manifest_sha256"]:
        raise ValueError("paper suite manifest does not match evidence provenance")
    with evidence_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    manifest = json.loads(SUITE_MANIFEST.read_text())
    expected = {
        (variant["id"], str(seed))
        for variant in manifest["variants"]
        for seed in manifest["seeds"]
    }
    if {(row["variant"], row["seed"]) for row in rows} != expected:
        raise ValueError("tracked evidence does not cover the exact paper suite")
    for row in rows:
        for key in ("checkpoint_sinkhorn1", "inference_median_seconds"):
            if not math.isfinite(float(row[key])):
                raise ValueError(f"non-finite evidence value: {row['variant']} {key}")
    return rows


def load_intervention_evidence() -> dict[str, Any]:
    provenance_path = EVIDENCE_DIR / "provenance.json"
    if not provenance_path.is_file():
        raise FileNotFoundError("tracked paper evidence provenance is missing")
    provenance = json.loads(provenance_path.read_text())
    metadata = provenance.get("intervention_diagnostics") or {}
    relative_path = metadata.get("path")
    if not relative_path:
        raise ValueError("intervention diagnostics are absent from provenance")
    path = ROOT / relative_path
    if not path.is_file() or file_sha256(path) != metadata.get("sha256"):
        raise ValueError("intervention diagnostics do not match provenance")
    if file_sha256(INTERVENTION_SCRIPT) != metadata.get("generator_sha256"):
        raise ValueError("intervention diagnostic generator changed after export")
    return json.loads(path.read_text())


def _by_variant(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[int, float]]:
    grouped: dict[str, dict[int, float]] = {}
    for row in rows:
        grouped.setdefault(str(row["variant"]), {})[int(row["seed"])] = float(
            row["checkpoint_sinkhorn1"]
        )
    return grouped


def _paired_summary(
    left: Mapping[int, float], right: Mapping[int, float]
) -> dict[str, float | int]:
    seeds = sorted(set(left) & set(right))
    if seeds != list(range(10)):
        raise ValueError(f"expected matched seeds 0--9, found {seeds}")
    left_values = np.asarray([left[seed] for seed in seeds])
    right_values = np.asarray([right[seed] for seed in seeds])
    difference = left_values - right_values
    mean_difference = float(difference.mean())
    if np.allclose(difference, difference[0], rtol=0.0, atol=0.0):
        interval = (mean_difference, mean_difference)
        p_value = 1.0 if mean_difference == 0.0 else 0.0
    else:
        interval = stats.t.interval(
            0.95,
            len(difference) - 1,
            loc=mean_difference,
            scale=stats.sem(difference),
        )
        p_value = float(stats.ttest_rel(left_values, right_values).pvalue)
    return {
        "mean_difference": mean_difference,
        "ci_lower": float(interval[0]),
        "ci_upper": float(interval[1]),
        "p_value": p_value,
        "left_wins": int(np.sum(left_values < right_values)),
        "right_wins": int(np.sum(right_values < left_values)),
    }


def _welch_summary(left: Sequence[float], right: Sequence[float]) -> dict[str, float]:
    left_values = np.asarray(left, dtype=np.float64)
    right_values = np.asarray(right, dtype=np.float64)
    if left_values.size < 2 or right_values.size < 2:
        raise ValueError("Welch comparison requires at least two values per group")
    mean_difference = float(left_values.mean() - right_values.mean())
    left_variance = float(left_values.var(ddof=1))
    right_variance = float(right_values.var(ddof=1))
    left_term = left_variance / left_values.size
    right_term = right_variance / right_values.size
    standard_error = math.sqrt(left_term + right_term)
    if standard_error == 0.0:
        interval = (mean_difference, mean_difference)
        p_value = 1.0 if mean_difference == 0.0 else 0.0
    else:
        degrees_of_freedom = (left_term + right_term) ** 2 / (
            left_term**2 / (left_values.size - 1)
            + right_term**2 / (right_values.size - 1)
        )
        critical_value = float(stats.t.ppf(0.975, degrees_of_freedom))
        interval = (
            mean_difference - critical_value * standard_error,
            mean_difference + critical_value * standard_error,
        )
        p_value = float(
            stats.ttest_ind(left_values, right_values, equal_var=False).pvalue
        )
    return {
        "mean_difference": mean_difference,
        "ci_lower": float(interval[0]),
        "ci_upper": float(interval[1]),
        "p_value": p_value,
    }


def _variant_field_values(
    rows: Sequence[Mapping[str, Any]], variant: str, field: str
) -> list[float]:
    values = [
        float(row[field])
        for row in rows
        if row["variant"] == variant and row.get(field, "") != ""
    ]
    if len(values) != 10:
        raise ValueError(
            f"expected ten {field} values for {variant}, found {len(values)}"
        )
    return values


def _variant_parameter_count(
    rows: Sequence[Mapping[str, Any]], variant: str, field: str
) -> int:
    values = {
        int(row[field])
        for row in rows
        if row["variant"] == variant and row.get(field, "") != ""
    }
    if len(values) != 1:
        raise ValueError(
            f"expected one invariant {field} for {variant}, found {values}"
        )
    return values.pop()


def calculate_statistics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    grouped = _by_variant(rows)
    pair_statistics = []
    for task, predictor, euclidean_name, hodge_name in PAIR_ROWS:
        euclidean = grouped[euclidean_name]
        hodge = grouped[hodge_name]
        comparison = _paired_summary(hodge, euclidean)
        margin = 0.01 * statistics.fmean(euclidean.values())
        pair_statistics.append(
            {
                "task": task,
                "predictor": predictor,
                "euclidean_variant": euclidean_name,
                "hodge_variant": hodge_name,
                "euclidean_mean": statistics.fmean(euclidean.values()),
                "euclidean_sample_std": statistics.stdev(euclidean.values()),
                "hodge_mean": statistics.fmean(hodge.values()),
                "hodge_sample_std": statistics.stdev(hodge.values()),
                "ci_contains_zero": (
                    comparison["ci_lower"] <= 0.0 <= comparison["ci_upper"]
                ),
                "ci_within_one_percent": (
                    comparison["ci_lower"] >= -margin
                    and comparison["ci_upper"] <= margin
                ),
                **comparison,
            }
        )
    graph_off = grouped["earthquakes_gcn_graph_off"]
    pointwise = grouped["earthquakes_gcn_pointwise"]
    permuted = grouped["earthquakes_gcn_permuted"]
    native = grouped["earthquakes_gcn_euclidean"]
    pointwise_improvement = _paired_summary(graph_off, pointwise)
    propagation_improvement = _paired_summary(pointwise, permuted)
    alignment = _paired_summary(native, permuted)
    latency = {
        (str(row["variant"]), int(row["seed"])): float(row["inference_median_seconds"])
        for row in rows
    }
    speedups = [
        latency[("brain_itfm", seed)] / latency[("brain_gcn_euclidean", seed)]
        for seed in range(10)
    ]
    drifting_values = list(grouped["brain_gcn_euclidean"].values())
    itfm_values = list(grouped["brain_itfm"].values())
    graph_variants = (
        "earthquakes_gcn_graph_off",
        "earthquakes_gcn_pointwise",
        "earthquakes_gcn_permuted",
        "earthquakes_gcn_euclidean",
    )
    return {
        "schema_version": 1,
        "geometry_pairs": pair_statistics,
        "geometry_summary": {
            "intervals_containing_zero": sum(
                row["ci_contains_zero"] for row in pair_statistics
            ),
            "intervals_within_one_percent": sum(
                row["ci_within_one_percent"] for row in pair_statistics
            ),
        },
        "graph_control": {
            "graph_off_minus_pointwise": pointwise_improvement,
            "pointwise_minus_permuted": propagation_improvement,
            "native_minus_permuted": alignment,
        },
        "graph_capacity": {
            variant: {
                "active_parameter_count": _variant_parameter_count(
                    rows, variant, "active_parameter_count"
                ),
                "parameter_count": _variant_parameter_count(
                    rows, variant, "parameter_count"
                ),
            }
            for variant in graph_variants
        },
        "graph_term_ratios": {
            variant: {
                "first_layer_mean": statistics.fmean(
                    _variant_field_values(rows, variant, "graph_first_layer_ratio")
                ),
                "final_layer_mean": statistics.fmean(
                    _variant_field_values(rows, variant, "graph_final_layer_ratio")
                ),
            }
            for variant in (
                "earthquakes_gcn_permuted",
                "earthquakes_gcn_euclidean",
            )
        },
        "brain_itfm": {
            "drifting_mean": statistics.fmean(drifting_values),
            "drifting_sample_std": statistics.stdev(drifting_values),
            "itfm_mean": statistics.fmean(itfm_values),
            "itfm_sample_std": statistics.stdev(itfm_values),
            "paired_speedup_mean": statistics.fmean(speedups),
            "paired_speedup_sample_std": statistics.stdev(speedups),
            "welch_comparison": _welch_summary(drifting_values, itfm_values),
        },
    }


def _latex_number(value: float, *, significant: int = 3) -> str:
    if value == 0.0:
        return "0"
    magnitude = abs(value)
    exponent = math.floor(math.log10(magnitude))
    decimals = max(0, significant - exponent - 1)
    if exponent < -3 or exponent >= 4:
        coefficient = value / 10**exponent
        return f"{coefficient:.{significant - 1}f}\\times10^{{{exponent}}}"
    return f"{value:.{decimals}f}"


def _write_geometry_table(statistics_data: Mapping[str, Any], output: Path) -> None:
    lines = [
        r"\begin{tabular}{@{}llllll@{}}",
        r"\toprule",
        r"Task & Predictor & Euclidean & Hodge & $\Delta$ [paired 95\% CI] & CI within $1\%$ \\",
        r"\midrule",
    ]
    for index, row in enumerate(statistics_data["geometry_pairs"]):
        if index == 5:
            lines.append(r"\midrule")
        decimals = 3 if row["task"] == "Brain" else 5
        euclidean = (
            f"{row['euclidean_mean']:.{decimals}f}"
            f"\\,({row['euclidean_sample_std']:.{decimals}f})"
        )
        hodge = (
            f"{row['hodge_mean']:.{decimals}f}"
            f"\\,({row['hodge_sample_std']:.{decimals}f})"
        )
        difference = f"{row['mean_difference']:.{decimals}f}"
        lower = f"{row['ci_lower']:.{decimals}f}"
        upper = f"{row['ci_upper']:.{decimals}f}"
        within = "Yes" if row["ci_within_one_percent"] else "No"
        lines.append(
            f"{row['task']} & {row['predictor']} & ${euclidean}$ & ${hodge}$ & "
            f"${difference}\\;[{lower},\\,{upper}]$ & {within} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    output.write_text("\n".join(lines) + "\n")


def _write_result_macros(
    statistics_data: Mapping[str, Any],
    output: Path,
    intervention_data: Mapping[str, Any] | None = None,
) -> None:
    brain = statistics_data["brain_itfm"]
    graph = statistics_data["graph_control"]
    pointwise = graph["graph_off_minus_pointwise"]
    propagation = graph["pointwise_minus_permuted"]
    alignment = graph["native_minus_permuted"]
    welch = brain["welch_comparison"]
    capacity = statistics_data["graph_capacity"]
    ratios = statistics_data["graph_term_ratios"]
    native_ratios = ratios["earthquakes_gcn_euclidean"]
    permuted_ratios = ratios["earthquakes_gcn_permuted"]

    def integer(value: int) -> str:
        return f"{value:,}".replace(",", "{,}")

    macros = {
        "BrainDriftingMean": _latex_number(brain["drifting_mean"]),
        "BrainDriftingStd": _latex_number(brain["drifting_sample_std"]),
        "BrainITFMMean": _latex_number(brain["itfm_mean"]),
        "BrainITFMStd": _latex_number(brain["itfm_sample_std"]),
        "BrainInferenceSpeedup": f"{brain['paired_speedup_mean']:.1f}",
        "BrainDriftingMinusITFM": _latex_number(welch["mean_difference"]),
        "BrainDriftingMinusITFMLower": _latex_number(welch["ci_lower"]),
        "BrainDriftingMinusITFMUpper": _latex_number(welch["ci_upper"]),
        "PointwiseImprovement": f"{pointwise['mean_difference']:.5f}",
        "PointwiseImprovementLower": f"{pointwise['ci_lower']:.5f}",
        "PointwiseImprovementUpper": f"{pointwise['ci_upper']:.5f}",
        "PropagationImprovement": f"{propagation['mean_difference']:.5f}",
        "PropagationImprovementLower": f"{propagation['ci_lower']:.5f}",
        "PropagationImprovementUpper": f"{propagation['ci_upper']:.5f}",
        "GraphAlignmentDifference": f"{alignment['mean_difference']:.5f}",
        "GraphAlignmentLower": f"{alignment['ci_lower']:.5f}",
        "GraphAlignmentUpper": f"{alignment['ci_upper']:.5f}",
        "GraphAlignmentPValue": f"{alignment['p_value']:.3f}",
        "GeometryIntervalsContainingZero": str(
            statistics_data["geometry_summary"]["intervals_containing_zero"]
        ),
        "GeometryIntervalsWithinOnePercent": str(
            statistics_data["geometry_summary"]["intervals_within_one_percent"]
        ),
        "GraphOffActiveParameters": integer(
            capacity["earthquakes_gcn_graph_off"]["active_parameter_count"]
        ),
        "PointwiseActiveParameters": integer(
            capacity["earthquakes_gcn_pointwise"]["active_parameter_count"]
        ),
        "PropagationActiveParameters": integer(
            capacity["earthquakes_gcn_euclidean"]["active_parameter_count"]
        ),
        "GraphNominalParameters": integer(
            capacity["earthquakes_gcn_euclidean"]["parameter_count"]
        ),
        "NativeFirstLayerRatio": f"{native_ratios['first_layer_mean']:.3f}",
        "NativeFinalLayerRatio": f"{native_ratios['final_layer_mean']:.2f}",
        "PermutedFirstLayerRatio": f"{permuted_ratios['first_layer_mean']:.3f}",
        "PermutedFinalLayerRatio": f"{permuted_ratios['final_layer_mean']:.2f}",
    }
    if intervention_data is not None:
        task_diagnostics = intervention_data["tasks"].values()
        displacements = [
            float(task["relative_field_displacement"]) for task in task_diagnostics
        ]
        affinity_correlations = [
            float(task["affinity_correlation"])
            for task in intervention_data["tasks"].values()
            if task["affinity_correlation"] is not None
        ]
        macros.update(
            {
                "MinimumFieldDisplacementPercent": f"{100.0 * min(displacements):.0f}",
                "MaximumFieldDisplacementPercent": f"{100.0 * max(displacements):.0f}",
                "MinimumAffinityCorrelation": f"{min(affinity_correlations):.4f}",
            }
        )
    output.write_text(
        "".join(
            f"\\newcommand{{\\{name}}}{{{value}}}\n" for name, value in macros.items()
        )
    )


def _write_intervention_table(
    intervention_data: Mapping[str, Any], output: Path
) -> None:
    task_order = (
        ("brain", "Brain"),
        ("earthquakes", "Earthquakes"),
        ("traffic", "Traffic"),
        ("single_cell", "Single cell"),
        ("ocean", "Ocean"),
    )
    lines = [
        r"\begin{tabular}{@{}lccccc@{}}",
        r"\toprule",
        r"Task & $h(\lambda_{\min},\lambda_{\mathrm{med}},\lambda_{\max})$ & $r_d$ & $r_A$ & $c_V$ & $\rho_V$ \\",
        r"\midrule",
    ]
    for task_name, task_label in task_order:
        task = intervention_data["tasks"][task_name]
        response = ",".join(
            f"{float(value):.3f}" for value in task["response_min_median_max"]
        )
        distance_value = task["distance_correlation"]
        affinity_value = task["affinity_correlation"]
        distance = "--" if distance_value is None else f"{float(distance_value):.5f}"
        affinity = "--" if affinity_value is None else f"{float(affinity_value):.5f}"
        lines.append(
            f"{task_label} & $({response})$ & {distance} & {affinity} & "
            f"{float(task['mean_field_cosine']):.3f} & "
            f"{float(task['relative_field_displacement']):.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    output.write_text("\n".join(lines) + "\n")


def _earthquake_laplacian() -> np.ndarray:
    with (ROOT / "datasets" / "earthquakes" / "eqs.pkl").open("rb") as handle:
        pickle.load(handle)
        return np.asarray(pickle.load(handle), dtype=np.float64)


def _style_axis(axis: Any) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(labelsize=7, width=0.6, length=2.5)
    axis.spines["left"].set_linewidth(0.6)
    axis.spines["bottom"].set_linewidth(0.6)


def _write_figures(rows: Sequence[Mapping[str, Any]], output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8,
            "axes.labelsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_metadata = {"CreationDate": None, "ModDate": None}

    brain = np.asarray(
        scipy.io.loadmat(ROOT / "datasets" / "brain" / "lap.mat")["L"],
        dtype=np.float64,
    )
    brain_eigenvalues = np.linalg.eigvalsh(0.5 * (brain + brain.T))
    earthquake = _earthquake_laplacian()
    earthquake_eigenvalues = np.linalg.eigvalsh(0.5 * (earthquake + earthquake.T))
    figure, axis = plt.subplots(figsize=(3.05, 1.38))
    frequency = np.linspace(0.0, 2.05, 500)
    response = (1.0 + 0.1 * frequency) * np.exp(-0.5 * frequency)
    axis.plot(frequency, response, color=HODGE, linewidth=2.0, label=r"$h(\lambda)$")
    axis.vlines(
        np.clip(brain_eigenvalues, 0.0, None),
        0.377,
        0.394,
        color=EUCLIDEAN,
        alpha=0.28,
        linewidth=0.45,
        label=r"brain $\lambda_i$",
    )
    axis.vlines(
        np.clip(earthquake_eigenvalues, 0.0, None),
        0.405,
        0.422,
        color="#4daf4a",
        alpha=0.22,
        linewidth=0.4,
        label=r"earthquake $\lambda_i$",
    )
    axis.set(
        xlim=(0.0, 2.05),
        ylim=(0.36, 1.04),
        xlabel=r"Hodge eigenvalue $\lambda$",
        ylabel=r"update multiplier $h(\lambda)$",
    )
    axis.legend(
        loc="upper right",
        frameon=False,
        fontsize=5.5,
        handlelength=1.4,
        labelspacing=0.25,
    )
    _style_axis(axis)
    figure.savefig(
        output_dir / "loss_geometry.pdf",
        bbox_inches="tight",
        pad_inches=0.025,
        metadata=pdf_metadata,
    )
    plt.close(figure)

    grouped = _by_variant(rows)
    # Express every run as its change from the graph-off mean, in units of the
    # graph-off run-to-run standard deviation (the scale used in Table 1).
    reference = list(grouped["earthquakes_gcn_graph_off"].values())
    center = statistics.fmean(reference)
    scale = statistics.stdev(reference)
    groups = [
        {seed: (value - center) / scale for seed, value in grouped[name].items()}
        for name in (
            "earthquakes_gcn_graph_off",
            "earthquakes_gcn_pointwise",
            "earthquakes_gcn_permuted",
            "earthquakes_gcn_euclidean",
        )
    ]
    colors = [DISABLED, POINTWISE, PERMUTED, EUCLIDEAN]
    seeds = sorted(set.intersection(*(set(group) for group in groups)))
    figure, axis = plt.subplots(figsize=(3.60, 0.95))
    for seed in seeds:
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
            c=colors,
            s=12,
            edgecolors="white",
            linewidths=0.35,
            zorder=2,
        )
    means = [statistics.fmean(group.values()) for group in groups]
    for position, (mean, color) in enumerate(zip(means, colors, strict=True)):
        axis.plot(
            [position - 0.18, position + 0.18],
            [mean, mean],
            color=color,
            linewidth=3.0,
            solid_capstyle="butt",
            zorder=3,
        )
    all_values = np.asarray([[group[seed] for seed in seeds] for group in groups])
    padding = 0.05 * float(np.ptp(all_values))
    axis.axhline(0.0, color="#999999", linewidth=0.5, linestyle=":", zorder=0)
    axis.set_xticks(
        [0, 1, 2, 3],
        ["graph off", "pointwise", "permuted $L$", "native $L$"],
    )
    axis.set_xlim(-0.35, 3.35)
    axis.set_ylim(float(all_values.min() - padding), float(all_values.max() + padding))
    axis.set_ylabel(r"$\Delta W_1$ (s.d.)")
    axis.set_title("(b) Earthquakes", fontsize=8, pad=2)
    _style_axis(axis)
    figure.savefig(
        output_dir / "graph_control.pdf",
        bbox_inches="tight",
        pad_inches=0.025,
        metadata=pdf_metadata,
    )
    plt.close(figure)


def build_artifacts(*, check: bool) -> None:
    rows = load_evidence()
    intervention_data = load_intervention_evidence()
    statistics_data = calculate_statistics(rows)
    statistics_bytes = (
        json.dumps(statistics_data, indent=2, sort_keys=True) + "\n"
    ).encode()
    if check:
        with tempfile.TemporaryDirectory(prefix="paper-artifacts-") as temporary:
            temporary_dir = Path(temporary)
            _write_geometry_table(statistics_data, temporary_dir / "geometry_table.tex")
            _write_intervention_table(
                intervention_data, temporary_dir / "intervention_table.tex"
            )
            _write_result_macros(
                statistics_data,
                temporary_dir / "results.tex",
                intervention_data,
            )
            _write_figures(rows, temporary_dir)
            expected = {
                "geometry_table.tex": GENERATED_DIR / "geometry_table.tex",
                "intervention_table.tex": GENERATED_DIR / "intervention_table.tex",
                "results.tex": GENERATED_DIR / "results.tex",
                "loss_geometry.pdf": FIGURES_DIR / "loss_geometry.pdf",
                "graph_control.pdf": FIGURES_DIR / "graph_control.pdf",
                "statistics.json": EVIDENCE_DIR / "statistics.json",
            }
            stale = [
                name
                for name, tracked in expected.items()
                if not tracked.is_file()
                or tracked.read_bytes()
                != (
                    statistics_bytes
                    if name == "statistics.json"
                    else (temporary_dir / name).read_bytes()
                )
            ]
            if stale:
                raise RuntimeError(
                    f"stale generated paper artifacts: {', '.join(stale)}"
                )
        return
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    _write_geometry_table(statistics_data, GENERATED_DIR / "geometry_table.tex")
    _write_intervention_table(
        intervention_data, GENERATED_DIR / "intervention_table.tex"
    )
    _write_result_macros(
        statistics_data, GENERATED_DIR / "results.tex", intervention_data
    )
    _write_figures(rows, FIGURES_DIR)
    (EVIDENCE_DIR / "statistics.json").write_bytes(statistics_bytes)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--export-evidence", action="store_true")
    parser.add_argument("--archive-url")
    parser.add_argument("--archive-sha256")
    parser.add_argument("--check", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.check and args.export_evidence:
        raise ValueError("--check and --export-evidence are mutually exclusive")
    if args.export_evidence:
        if args.results is None:
            raise ValueError("--results is required with --export-evidence")
        if (args.archive_url is None) != (args.archive_sha256 is None):
            raise ValueError(
                "provide both --archive-url and --archive-sha256 or neither"
            )
        export_evidence(
            args.results.expanduser().resolve(),
            archive_url=args.archive_url,
            archive_sha256=args.archive_sha256,
        )
    elif args.results is not None:
        raise ValueError("--results is meaningful only with --export-evidence")
    build_artifacts(check=args.check)


if __name__ == "__main__":
    main()
