"""Run pinned I-TFM and TSBM paper baselines over multiple seeds."""

from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path
from typing import Any

from topological_drifting.benchmarking import (
    assert_clean_worktree,
    execute_suite,
    git_provenance,
    resolve_seeds,
    utc_now,
    verify_pinned_source,
)
from topological_drifting.train.experiments import EXPERIMENTS


REPO_ROOT = Path(__file__).resolve().parents[3]
EXTERNAL_DIR = REPO_ROOT / "external"
SUPPORTED_TASKS = {
    "tfm": tuple(EXPERIMENTS),
    "tsbm": ("brain",),
}
REPORTED_METHODS = {
    "tfm": "i-tfm",
    "tsbm": "tsbm-bm",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    seed_group = parser.add_mutually_exclusive_group(required=True)
    seed_group.add_argument("--seeds", help="Comma-separated explicit seeds.")
    seed_group.add_argument("--num-seeds", type=int, help="Number of consecutive seeds.")
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=tuple(SUPPORTED_TASKS),
        default=tuple(SUPPORTED_TASKS),
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=tuple(EXPERIMENTS),
        default=tuple(EXPERIMENTS),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("paper_results") / "baselines",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--tsbm-iterations", type=int, default=2000)
    parser.add_argument("--inference-batch-size", type=int, default=512)
    parser.add_argument("--inference-warmup", type=int, default=1)
    parser.add_argument("--inference-repeats", type=int, default=5)
    existing_group = parser.add_mutually_exclusive_group()
    existing_group.add_argument(
        "--resume",
        action="store_true",
        help="Reuse valid completed records and rerun incomplete records.",
    )
    existing_group.add_argument(
        "--overwrite",
        action="store_true",
        help="Rerun and replace records selected by this invocation.",
    )
    parser.add_argument("--keep-going", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def build_command(
    *,
    method: str,
    task: str,
    seed: int,
    record: Path,
    args: argparse.Namespace,
) -> list[str]:
    if method == "tfm":
        return [
            "uv",
            "run",
            "--frozen",
            "--project",
            str(EXTERNAL_DIR / "tfm"),
            "python",
            str(EXTERNAL_DIR / "tfm" / "run_benchmark.py"),
            "--output",
            str(record),
            "--inference-batch-size",
            str(args.inference_batch_size),
            "--inference-warmup",
            str(args.inference_warmup),
            "--inference-repeats",
            str(args.inference_repeats),
            f"experiment={task}/itfm",
            f"run.device={args.device}",
            f"run.seed={seed}",
            "run.use_wandb=false",
            "plot.history.enabled=false",
            "plot.predictions.enabled=false",
        ]
    if method == "tsbm":
        return [
            "uv",
            "run",
            "--frozen",
            "--project",
            str(EXTERNAL_DIR / "tsbm"),
            "python",
            str(EXTERNAL_DIR / "tsbm" / "run_benchmark.py"),
            "--output",
            str(record),
            "--device",
            args.device,
            "--seed",
            str(seed),
            "--iterations",
            str(args.tsbm_iterations),
            "--inference-batch-size",
            str(args.inference_batch_size),
            "--inference-warmup",
            str(args.inference_warmup),
            "--inference-repeats",
            str(args.inference_repeats),
        ]
    raise ValueError(f"unknown baseline method: {method}")


def _new_run(
    *,
    method: str,
    task: str,
    seed: int,
    output_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    directory = output_dir / method / task
    record = directory / f"seed-{seed}.json"
    log = directory / f"seed-{seed}.log"
    command = build_command(
        method=method,
        task=task,
        seed=seed,
        record=record,
        args=args,
    )
    if method == "tsbm":
        expected_configuration = {
            "seed": seed,
            "num_itr": args.tsbm_iterations,
        }
    else:
        expected_configuration = {"run": {"seed": seed}}
    return {
        "baseline": method,
        "method": REPORTED_METHODS[method],
        "task": task,
        "seed": seed,
        "status": "planned",
        "record": str(record.relative_to(output_dir)),
        "log": str(log.relative_to(output_dir)),
        "command": command,
        "expected": {
            "configuration": expected_configuration,
            "inference": {
                "batch_size": args.inference_batch_size,
                "warmup": args.inference_warmup,
                "repeats": args.inference_repeats,
            },
        },
    }


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.tsbm_iterations <= 0:
        raise ValueError("--tsbm-iterations must be positive")
    seeds = resolve_seeds(
        seeds=args.seeds,
        num_seeds=args.num_seeds,
        seed_start=args.seed_start,
    )
    methods = list(dict.fromkeys(args.methods))
    tasks = list(dict.fromkeys(args.tasks))
    output_dir = args.output_dir.expanduser().resolve()
    combinations = [
        (method, task)
        for method in methods
        for task in tasks
        if task in SUPPORTED_TASKS[method]
    ]
    skipped = [
        {"method": method, "task": task, "reason": "unsupported by verified adapter"}
        for method in methods
        for task in tasks
        if task not in SUPPORTED_TASKS[method]
    ]
    if not combinations:
        raise ValueError("the selected methods and tasks have no supported combinations")
    runs = [
        _new_run(
            method=method,
            task=task,
            seed=seed,
            output_dir=output_dir,
            args=args,
        )
        for method, task in combinations
        for seed in seeds
    ]

    if args.dry_run:
        for item in skipped:
            print(
                f"skip {item['method']}/{item['task']}: {item['reason']}"
            )
        for run in runs:
            print(shlex.join(run["command"]))
        return

    if not args.allow_dirty:
        assert_clean_worktree(REPO_ROOT)
    revisions = json.loads((EXTERNAL_DIR / "revisions.json").read_text())
    for method in methods:
        revision_key = (
            "topological_flow_matching"
            if method == "tfm"
            else "topological_schrodinger_bridge_matching"
        )
        source_name = (
            "topological-flow-matching"
            if method == "tfm"
            else "topological-sb-matching"
        )
        verify_pinned_source(
            EXTERNAL_DIR / "sources" / source_name,
            expected_revision=revisions[revision_key]["revision"],
            allow_dirty=args.allow_dirty,
        )

    suite: dict[str, Any] = {
        "schema_version": 1,
        "suite": "external_paper_baselines",
        "status": "running",
        "started_at": utc_now(),
        "finished_at": None,
        **git_provenance(REPO_ROOT),
        "configuration": {
            "methods": methods,
            "tasks": tasks,
            "seeds": seeds,
            "device": args.device,
            "tsbm_iterations": args.tsbm_iterations,
            "inference_batch_size": args.inference_batch_size,
            "inference_warmup": args.inference_warmup,
            "inference_repeats": args.inference_repeats,
            "pinned_revisions": revisions,
            "skipped_combinations": skipped,
        },
        "runs": runs,
    }
    for run in runs:
        revision_key = (
            "topological_flow_matching"
            if run["baseline"] == "tfm"
            else "topological_schrodinger_bridge_matching"
        )
        run["expected"]["source_revision"] = revisions[revision_key]["revision"]
        run["expected"]["adapter"] = {
            "source_revision": suite["source_revision"],
            "worktree_diff_sha256": suite["worktree_diff_sha256"],
        }
    require_gpu = args.device.startswith("cuda")
    execute_suite(
        suite=suite,
        output_dir=output_dir,
        cwd=REPO_ROOT,
        require_gpu=require_gpu,
        resume=args.resume,
        overwrite=args.overwrite,
        keep_going=args.keep_going,
    )
    print(f"Suite JSON: {output_dir / 'summary.json'}")
    print(f"Aggregate CSV: {output_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
