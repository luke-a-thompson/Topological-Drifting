"""The versioned suite is the sole source of paper benchmark commands."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from topological_drifting.benchmarking import validate_record, write_suite_outputs
from topological_drifting.cli.paper_suite import _run_plan, load_manifest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "paper/suite-v1.json"


def _plans(tmp_path: Path) -> list[dict]:
    manifest = load_manifest(MANIFEST_PATH)
    revision = json.loads((ROOT / "external/revisions.json").read_text())[
        "topological_flow_matching"
    ]["revision"]
    return [
        _run_plan(
            variant,
            seed=seed,
            output_dir=tmp_path,
            manifest_path=MANIFEST_PATH,
            manifest=manifest,
            tfm_revision=revision,
            tfm_device="cuda",
        )
        for variant in manifest["variants"]
        for seed in manifest["seeds"]
    ]


def test_suite_has_exactly_18_variants_and_180_runs(tmp_path: Path) -> None:
    manifest = load_manifest(MANIFEST_PATH)
    assert manifest["suite_id"] == "neurips-workshop-v1"
    assert manifest["seeds"] == list(range(10))
    assert len(manifest["variants"]) == 18
    plans = _plans(tmp_path)
    assert len(plans) == 180
    assert len({(plan["variant"], plan["seed"]) for plan in plans}) == 180


def test_permuted_control_is_first_class_and_seeded_per_run(tmp_path: Path) -> None:
    plans = _plans(tmp_path)
    controls = [plan for plan in plans if plan["variant"] == "earthquakes_gcn_permuted"]
    for plan in controls:
        command = plan["command"]
        index = command.index("--operator-permutation-seed")
        assert command[index + 1] == str(10_000 + plan["seed"])
        assert (
            plan["expected"]["configuration"]["operator_permutation_seed"]
            == 10_000 + plan["seed"]
        )


def test_pointwise_control_keeps_the_correction_branch_active(tmp_path: Path) -> None:
    controls = [
        plan
        for plan in _plans(tmp_path)
        if plan["variant"] == "earthquakes_gcn_pointwise"
    ]
    assert len(controls) == 10
    for plan in controls:
        command = plan["command"]
        mode_index = command.index("--gcn-propagation-mode")
        scale_index = command.index("--gcn-residual-scale")
        assert command[mode_index + 1] == "pointwise"
        assert float(command[scale_index + 1]) == 0.1


def test_tfm_commands_receive_the_fixed_split_and_source_pin(tmp_path: Path) -> None:
    tfm = [plan for plan in _plans(tmp_path) if plan["variant"] == "brain_itfm"]
    assert len(tfm) == 10
    expected_revision = json.loads((ROOT / "external/revisions.json").read_text())[
        "topological_flow_matching"
    ]["revision"]
    for plan in tfm:
        command = plan["command"]
        assert str(ROOT / "paper/splits/brain-v1.json") in command
        assert plan["expected"]["source_revision"] == expected_revision
        assert f"run.seed={plan['seed']}" in command


@pytest.mark.parametrize(
    "mutation",
    [
        lambda value: value.update(schema_version=2),
        lambda value: value.update(seeds=[0, 0]),
        lambda value: value["variants"][0].update(runner="unknown"),
        lambda value: value["variants"][1].update(id=value["variants"][0]["id"]),
    ],
)
def test_manifest_validation_rejects_ambiguous_protocols(
    tmp_path: Path, mutation
) -> None:
    manifest = json.loads(MANIFEST_PATH.read_text())
    mutation(manifest)
    path = tmp_path / "suite.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        load_manifest(path)


def test_data_manifest_and_sha256s_cover_exactly_retained_binaries() -> None:
    manifest = json.loads((ROOT / "datasets/manifest.json").read_text())
    listed = {entry["path"]: entry for entry in manifest["files"]}
    retained = {
        str(path.relative_to(ROOT / "datasets"))
        for path in (ROOT / "datasets").glob("*/*")
        if path.is_file()
    }
    assert retained == set(listed)
    for relative, entry in listed.items():
        data = (ROOT / "datasets" / relative).read_bytes()
        assert len(data) == entry["bytes"]
        assert hashlib.sha256(data).hexdigest() == entry["sha256"]


def test_record_validation_and_aggregation_preserve_variant_identity(
    tmp_path: Path,
) -> None:
    output = tmp_path / "suite"
    record_path = output / "variant-a/seed-0.json"
    record_path.parent.mkdir(parents=True)
    record = {
        "configuration": {"seed": 0},
        "evaluation": {
            "metrics": {"checkpoint": {"w1_mean": 1.25}, "final": {"w1_mean": 1.5}}
        },
        "inference": {"seconds": {"median": 0.01}, "solver_steps": 1},
        "method": "euclidean_drifting",
        "parameter_count": 12,
        "runtime": {"backend": "cpu"},
        "status": "complete",
        "task": "brain",
        "training": {"seconds": 2.0},
        "variant": "variant-a",
    }
    record_path.write_text(json.dumps(record))
    suite = {
        "runs": [
            {
                "log": "variant-a/seed-0.log",
                "method": "euclidean_drifting",
                "record": "variant-a/seed-0.json",
                "seed": 0,
                "status": "complete",
                "task": "brain",
                "variant": "variant-a",
            }
        ]
    }
    validated = validate_record(
        record_path,
        method="euclidean_drifting",
        task="brain",
        seed=0,
        require_gpu=False,
        variant="variant-a",
    )
    assert validated["evaluation"]["metrics"]["checkpoint"]["w1_mean"] == 1.25
    write_suite_outputs(output, suite)
    with (output / "runs.csv").open(newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row["variant"] == "variant-a"
    assert float(row["metric.checkpoint.w1_mean"]) == 1.25
