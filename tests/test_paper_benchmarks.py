"""Paper benchmark suites preserve commands, records, and aggregate statistics."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from topological_drifting.benchmarking import (
    parse_seeds,
    resolve_seeds,
    validate_record,
    write_suite_outputs,
)
from topological_drifting.cli.paper_baselines import (
    build_command as build_baseline_command,
)
from topological_drifting.cli.paper_baselines import (
    build_parser as build_baseline_parser,
)
from topological_drifting.cli.paper_experiments import (
    build_command as build_experiment_command,
)
from topological_drifting.cli.paper_experiments import (
    build_parser as build_experiment_parser,
)
from topological_drifting.train.experiments import EXPERIMENTS


def _record(seed: int, w1: float) -> dict:
    return {
        "status": "complete",
        "method": "drifting",
        "task": "brain",
        "configuration": {"seed": seed},
        "parameter_count": 100,
        "runtime": {"backend": "gpu"},
        "training": {
            "seconds": 2.0 + seed,
            "wall_seconds_including_validation": 3.0 + seed,
            "loss_evaluation_seconds": 0.5,
            "selection_seconds": 0.5,
            "peak_memory_bytes": 1024,
        },
        "evaluation": {
            "seconds": 0.25,
            "best_epoch": 2,
            "metrics": {
                "checkpoint": {"W1": w1, "sqrt_W2": w1 + 1.0},
                "final": {"W1": w1 + 2.0, "sqrt_W2": w1 + 3.0},
            },
        },
        "inference": {
            "seconds": {"median": 0.01 + seed * 0.001},
            "solver_steps": 1,
            "peak_memory_bytes": 512,
        },
    }


def test_seed_selection_is_explicit_and_reproducible() -> None:
    assert parse_seeds("4,1,9") == [4, 1, 9]
    assert resolve_seeds(seeds=None, num_seeds=3, seed_start=5) == [5, 6, 7]
    with pytest.raises(ValueError, match="duplicates"):
        parse_seeds("1,1")
    with pytest.raises(ValueError, match="exactly one"):
        resolve_seeds(seeds=None, num_seeds=None, seed_start=0)


def test_native_cli_defaults_to_every_registered_experiment(tmp_path: Path) -> None:
    parser = build_experiment_parser()
    args = parser.parse_args(["--num-seeds", "2"])
    assert tuple(args.experiments) == tuple(EXPERIMENTS)
    assert tuple(args.methods) == (
        "topological_drifting",
        "euclidean_drifting",
    )

    topological = build_experiment_command(
        method="topological_drifting",
        experiment="brain",
        seed=3,
        record=tmp_path / "seed-3.json",
        args=args,
    )
    euclidean = build_experiment_command(
        method="euclidean_drifting",
        experiment="brain",
        seed=3,
        record=tmp_path / "seed-3.json",
        args=args,
    )
    assert topological[2:4] == ["topological_drifting.cli.train", "brain"]
    assert topological[topological.index("--geometry") + 1] == "hodge"
    assert euclidean[euclidean.index("--geometry") + 1] == "euclidean"
    assert topological[topological.index("--seed") + 1] == "3"
    assert "--benchmark-json" in topological
    assert "--checkpoint-path" in topological
    assert topological[topological.index("--metric-p2-scaling") + 1] == "0.9"
    assert topological[topological.index("--metric-device") + 1] == "auto"
    assert "--metric-samples" not in topological
    assert "--metric-repeats" not in topological


def test_native_cli_collects_gcn_hodge_architecture_ablation(
    tmp_path: Path,
) -> None:
    parser = build_experiment_parser()
    args = parser.parse_args(
        [
            "--num-seeds",
            "10",
            "--methods",
            "topological_drifting",
            "--experiments",
            "brain",
            "--model-kind",
            "gcn",
            "--width-size",
            "512",
            "--depth",
            "4",
            "--no-spectral",
            "--gcn-residual-scale",
            "0.1",
            "--metric-alpha",
            "1.0",
            "--smooth-tau",
            "1.5",
            "--componentwise-hodge-loss",
        ]
    )
    command = build_experiment_command(
        method="topological_drifting",
        experiment="brain",
        seed=3,
        record=tmp_path / "seed-3.json",
        args=args,
    )

    assert command[command.index("--geometry") + 1] == "hodge"
    assert command[command.index("--model-kind") + 1] == "gcn"
    assert command[command.index("--width-size") + 1] == "512"
    assert command[command.index("--depth") + 1] == "4"
    assert "--no-spectral" in command
    assert command[command.index("--gcn-residual-scale") + 1] == "0.1"
    assert command[command.index("--metric-alpha") + 1] == "1.0"
    assert command[command.index("--smooth-tau") + 1] == "1.5"
    assert "--componentwise-hodge-loss" in command
    assert command[command.index("--metric-p2-scaling") + 1] == "0.9"
    assert "--metric-samples" not in command
    assert "--metric-repeats" not in command
    assert "--checkpoint-path" in command


def test_baseline_cli_uses_pinned_environments_and_official_configs(
    tmp_path: Path,
) -> None:
    parser = build_baseline_parser()
    args = parser.parse_args(["--num-seeds", "1"])
    tfm = build_baseline_command(
        method="tfm",
        task="traffic",
        seed=2,
        record=tmp_path / "tfm.json",
        args=args,
    )
    tsbm = build_baseline_command(
        method="tsbm",
        task="brain",
        seed=2,
        record=tmp_path / "tsbm.json",
        args=args,
    )

    assert "--frozen" in tfm and "experiment=traffic/itfm" in tfm
    assert "run.seed=2" in tfm
    assert "--frozen" in tsbm
    assert tsbm[tsbm.index("--iterations") + 1] == "2000"


def test_suite_writes_run_and_aggregate_tables(tmp_path: Path) -> None:
    runs = []
    for seed, w1 in ((0, 3.0), (1, 5.0)):
        relative = Path("brain") / f"seed-{seed}.json"
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_record(seed, w1)))
        validate_record(
            path,
            method="drifting",
            task="brain",
            seed=seed,
            require_gpu=True,
            expected={"configuration": {"seed": seed}},
        )
        runs.append(
            {
                "method": "drifting",
                "task": "brain",
                "seed": seed,
                "status": "complete",
                "record": str(relative),
                "log": str(relative.with_suffix(".log")),
            }
        )

    suite = {
        "schema_version": 1,
        "suite": "test",
        "status": "complete",
        "runs": runs,
    }
    write_suite_outputs(tmp_path, suite)

    summary = json.loads((tmp_path / "summary.json").read_text())
    statistics = summary["aggregates"][0]["statistics"]
    assert statistics["metric.checkpoint.W1"]["mean"] == 4.0
    assert statistics["metric.checkpoint.W1"]["sample_std"] == pytest.approx(
        2**0.5
    )
    assert (tmp_path / "runs.csv").is_file()
    assert (tmp_path / "summary.csv").is_file()


def test_record_validation_rejects_resume_configuration_mismatch(
    tmp_path: Path,
) -> None:
    path = tmp_path / "record.json"
    record = _record(0, 3.0)
    record["configuration"]["epochs"] = 20
    path.write_text(json.dumps(record))

    with pytest.raises(ValueError, match="configuration.epochs"):
        validate_record(
            path,
            method="drifting",
            task="brain",
            seed=0,
            require_gpu=True,
            expected={"configuration": {"epochs": 1}},
        )
