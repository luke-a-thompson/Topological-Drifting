"""Paper statistics and LaTeX are derived from compact evidence rows."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "build_artifacts", ROOT / "neureps_paper/build_artifacts.py"
)
assert SPEC is not None and SPEC.loader is not None
build_artifacts = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(build_artifacts)


def _synthetic_rows() -> list[dict[str, str]]:
    manifest = json.loads((ROOT / "paper/suite-v1.json").read_text())
    rows = []
    for variant_index, variant in enumerate(manifest["variants"]):
        for seed in manifest["seeds"]:
            value = 1.0 + 0.01 * variant_index + 0.001 * seed
            if variant["id"] == "earthquakes_gcn_graph_off":
                value = 2.0 + 0.001 * seed
            elif variant["id"] == "earthquakes_gcn_pointwise":
                value = 1.95 + 0.001 * seed
            elif variant["id"] == "earthquakes_gcn_permuted":
                value = 1.9 + 0.001 * seed
            active_parameters = {
                "earthquakes_gcn_graph_off": 80,
                "earthquakes_gcn_pointwise": 90,
                "earthquakes_gcn_permuted": 100,
                "earthquakes_gcn_euclidean": 100,
            }.get(variant["id"], 100)
            graph_ratio = (
                "0.25"
                if variant["id"]
                in {"earthquakes_gcn_permuted", "earthquakes_gcn_euclidean"}
                else ""
            )
            rows.append(
                {
                    "variant": variant["id"],
                    "seed": str(seed),
                    "checkpoint_sinkhorn1": str(value),
                    "inference_median_seconds": (
                        "1.0" if variant["id"] == "brain_itfm" else "0.1"
                    ),
                    "parameter_count": "100",
                    "active_parameter_count": str(active_parameters),
                    "graph_first_layer_ratio": graph_ratio,
                    "graph_final_layer_ratio": graph_ratio,
                }
            )
    return rows


def _synthetic_intervention() -> dict[str, object]:
    task = {
        "affinity_correlation": 0.99999,
        "distance_correlation": 0.99998,
        "mean_field_cosine": 0.98,
        "relative_field_displacement": 0.2,
        "response_min_median_max": [1.0, 0.8, 0.6],
    }
    return {
        "tasks": {
            name: {**task}
            for name in ("brain", "earthquakes", "traffic", "single_cell", "ocean")
        }
    }


def test_statistics_cover_all_pairs_controls_and_speedup() -> None:
    statistics = build_artifacts.calculate_statistics(_synthetic_rows())
    assert len(statistics["geometry_pairs"]) == 7
    pointwise = statistics["graph_control"]["graph_off_minus_pointwise"]
    propagation = statistics["graph_control"]["pointwise_minus_permuted"]
    assert pointwise["mean_difference"] == pytest.approx(0.05)
    assert propagation["mean_difference"] == pytest.approx(0.05)
    assert statistics["brain_itfm"]["paired_speedup_mean"] == pytest.approx(10.0)


def test_generated_latex_contains_no_hard_coded_task_rows(tmp_path: Path) -> None:
    statistics = build_artifacts.calculate_statistics(_synthetic_rows())
    table = tmp_path / "table.tex"
    macros = tmp_path / "macros.tex"
    build_artifacts._write_geometry_table(statistics, table)
    build_artifacts._write_result_macros(statistics, macros)
    assert table.read_text().count(" & MLP & ") == 5
    assert table.read_text().count(" & GCN & ") == 2
    assert r"\newcommand{\PointwiseImprovement}{0.05000}" in macros.read_text()
    assert r"\newcommand{\BrainInferenceSpeedup}{10.0}" in macros.read_text()
    assert "CI within $1\\%$" in table.read_text()


@pytest.mark.parametrize(
    ("value", "expected"),
    [(5.824, "5.82"), (0.14, "0.140"), (0.000156, r"1.56\times10^{-4}")],
)
def test_latex_number_formatting(value: float, expected: str) -> None:
    assert build_artifacts._latex_number(value) == expected


def test_complete_suite_requires_a_verified_local_checkpoint(tmp_path: Path) -> None:
    results = tmp_path / "suite"
    record_path = results / "variant-a" / "seed-0.json"
    checkpoint_path = record_path.with_suffix(".eqx")
    checkpoint_path.parent.mkdir(parents=True)
    checkpoint_path.write_bytes(b"checkpoint")
    record = {
        "checkpoint": {
            "path": str(checkpoint_path),
            "sha256": build_artifacts.file_sha256(checkpoint_path),
        },
        "configuration": {"seed": 0},
        "source_revision": "abc",
        "status": "complete",
        "variant": "variant-a",
        "worktree_state_sha256": "state",
    }
    record_path.write_text(json.dumps(record))
    summary = {
        "exact_tags": ["test-tag"],
        "runs": [
            {
                "baseline": "native",
                "record": "variant-a/seed-0.json",
                "seed": 0,
                "status": "complete",
                "variant": "variant-a",
            }
        ],
        "source_revision": "abc",
        "status": "complete",
        "suite": "test-suite",
        "worktree_dirty": False,
        "worktree_state_sha256": "state",
    }
    (results / "summary.json").write_text(json.dumps(summary))
    manifest = {
        "seeds": [0],
        "suite_id": "test-suite",
        "variants": [{"id": "variant-a"}],
    }

    _summary, records = build_artifacts._validate_complete_suite(results, manifest)
    assert records[0][0] == record_path

    checkpoint_path.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checkpoint hash mismatch"):
        build_artifacts._validate_complete_suite(results, manifest)


def test_exporter_accepts_and_hashes_the_exact_full_matrix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = json.loads((ROOT / "paper/suite-v1.json").read_text())
    temporary_root = tmp_path / "repository"
    manifest_path = temporary_root / "paper/suite-v1.json"
    intervention_script = temporary_root / "neureps_paper/intervention_diagnostics.py"
    evidence_dir = temporary_root / "paper/evidence"
    results = temporary_root / "paper_results"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(json.dumps(manifest))
    intervention_script.parent.mkdir(parents=True)
    intervention_script.write_text("# synthetic diagnostic generator\n")
    runs = []
    for variant_index, variant in enumerate(manifest["variants"]):
        for seed in manifest["seeds"]:
            relative_record = Path(variant["id"]) / f"seed-{seed}.json"
            record_path = results / relative_record
            checkpoint_path = record_path.with_suffix(
                ".pt" if variant["runner"] == "tfm" else ".eqx"
            )
            record_path.parent.mkdir(parents=True, exist_ok=True)
            checkpoint_path.write_bytes(f"{variant['id']}:{seed}".encode())
            value = 1.0 + 0.01 * variant_index + 0.001 * seed
            endpoint = {"W1_4" if variant["task"] == "single_cell" else "W1": value}
            record = {
                "checkpoint": {
                    "path": str(checkpoint_path),
                    "sha256": build_artifacts.file_sha256(checkpoint_path),
                },
                "configuration": {"seed": seed},
                "evaluation": {"metrics": {"checkpoint": endpoint}},
                "graph_term_diagnostics": {
                    "final_layer_ratio": 0.25,
                    "layers": [{"graph_to_pointwise_ratio": 0.25}],
                },
                "inference": {"seconds": {"median": 0.1}, "solver_steps": 1},
                "method": "euclidean_drifting",
                "parameter_count": 100,
                "active_parameter_count": 100,
                "source_revision": "code-revision",
                "status": "complete",
                "task": variant["task"],
                "variant": variant["id"],
                "worktree_state_sha256": "code-state",
            }
            if variant["runner"] == "tfm":
                record.update(
                    {
                        "adapter": {
                            "source_revision": "code-revision",
                            "worktree_state_sha256": "code-state",
                        },
                        "configuration": {"run": {"seed": seed}},
                        "evaluation": {"metrics": {"W1": value}},
                        "method": "i-tfm",
                        "source_revision": "external-revision",
                        "split_protocol": {"test_indices_sha256": "split-hash"},
                    }
                )
            else:
                record["configuration"]["splits"] = {
                    "test": {"indices_sha256": "split-hash"}
                }
            record_path.write_text(json.dumps(record))
            runs.append(
                {
                    "baseline": variant["runner"],
                    "record": str(relative_record),
                    "seed": seed,
                    "status": "complete",
                    "variant": variant["id"],
                }
            )
    summary = {
        "exact_tags": ["code-tag"],
        "runs": runs,
        "source_revision": "code-revision",
        "status": "complete",
        "suite": manifest["suite_id"],
        "uv_lock_sha256": "lock-hash",
        "worktree_dirty": False,
        "worktree_state_sha256": "code-state",
    }
    (results / "summary.json").write_text(json.dumps(summary))
    monkeypatch.setattr(build_artifacts, "ROOT", temporary_root)
    monkeypatch.setattr(build_artifacts, "SUITE_MANIFEST", manifest_path)
    monkeypatch.setattr(build_artifacts, "INTERVENTION_SCRIPT", intervention_script)
    monkeypatch.setattr(build_artifacts, "EVIDENCE_DIR", evidence_dir)
    monkeypatch.setattr(
        build_artifacts,
        "_calculate_intervention_diagnostics",
        _synthetic_intervention,
    )

    build_artifacts.export_evidence(
        results,
        archive_url=None,
        archive_sha256=None,
    )

    rows = build_artifacts.load_evidence()
    provenance = json.loads((evidence_dir / "provenance.json").read_text())
    assert len(rows) == 180
    assert provenance["run_count"] == 180
    assert provenance["code_tags"] == ["code-tag"]
    assert all(row["record_sha256"] for row in rows)
    assert all(row["checkpoint_sha256"] for row in rows)
