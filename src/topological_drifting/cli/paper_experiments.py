"""Run matched Topological and Euclidean Drifting experiments over multiple seeds."""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path
from typing import Any

from topological_drifting.benchmarking import (
    assert_clean_worktree,
    execute_suite,
    git_provenance,
    resolve_seeds,
    utc_now,
)
from topological_drifting.train.experiments import DRIFTING_METHODS, EXPERIMENTS


REPO_ROOT = Path(__file__).resolve().parents[3]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    seed_group = parser.add_mutually_exclusive_group(required=True)
    seed_group.add_argument("--seeds", help="Comma-separated explicit seeds.")
    seed_group.add_argument("--num-seeds", type=int, help="Number of consecutive seeds.")
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=tuple(DRIFTING_METHODS),
        default=tuple(DRIFTING_METHODS),
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=tuple(EXPERIMENTS),
        default=tuple(EXPERIMENTS),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("paper_results") / "drifting",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument(
        "--model-kind",
        choices=(
            "residual_nn",
            "residual_map",
            "gcn",
            "hodge_decomposed_gcn",
        ),
        help="Optional architecture override shared by the selected methods.",
    )
    parser.add_argument("--width-size", type=int)
    parser.add_argument("--depth", type=int)
    parser.add_argument(
        "--spectral",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override the experiment's paper coordinate frame.",
    )
    parser.add_argument(
        "--gcn-residual-scale",
        type=float,
        default=0.1,
        help="Scale of the additive GCN correction when --model-kind=gcn.",
    )
    parser.add_argument("--metric-alpha", type=float, default=0.1)
    parser.add_argument("--smooth-tau", type=float, default=0.5)
    parser.add_argument("--componentwise-hodge-loss", action="store_true")
    parser.add_argument(
        "--metric-samples",
        type=int,
        help="Override the task-specific released-TFM endpoint sample count.",
    )
    parser.add_argument(
        "--metric-repeats",
        type=int,
        help="Override the released-TFM default of one endpoint evaluation.",
    )
    parser.add_argument("--metric-blur", type=float, default=0.05)
    parser.add_argument("--metric-p2-scaling", type=float, default=0.9)
    parser.add_argument(
        "--metric-device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    parser.add_argument("--inference-batch-size", type=int, default=512)
    parser.add_argument("--inference-warmup", type=int, default=1)
    parser.add_argument("--inference-repeats", type=int, default=5)
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--gpu", type=int, default=0)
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
    experiment: str,
    seed: int,
    record: Path,
    args: argparse.Namespace,
) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "topological_drifting.cli.train",
        experiment,
        "--geometry",
        DRIFTING_METHODS[method],
        "--seed",
        str(seed),
        "--benchmark-json",
        str(record),
        "--metric-blur",
        str(args.metric_blur),
        "--metric-alpha",
        str(args.metric_alpha),
        "--smooth-tau",
        str(args.smooth_tau),
        "--metric-p2-scaling",
        str(args.metric_p2_scaling),
        "--metric-device",
        args.metric_device,
        "--checkpoint-path",
        str(record.with_suffix(".eqx")),
        "--inference-batch-size",
        str(args.inference_batch_size),
        "--inference-warmup",
        str(args.inference_warmup),
        "--inference-repeats",
        str(args.inference_repeats),
    ]
    if args.metric_samples is not None:
        command.extend(["--metric-samples", str(args.metric_samples)])
    if args.metric_repeats is not None:
        command.extend(["--metric-repeats", str(args.metric_repeats)])
    if args.model_kind is not None:
        command.extend(["--model-kind", args.model_kind])
    if args.width_size is not None:
        command.extend(["--width-size", str(args.width_size)])
    if args.depth is not None:
        command.extend(["--depth", str(args.depth)])
    if args.spectral is not None:
        command.append("--spectral" if args.spectral else "--no-spectral")
    if args.model_kind in ("gcn", "hodge_decomposed_gcn"):
        command.extend(
            ["--gcn-residual-scale", str(args.gcn_residual_scale)]
        )
    if args.componentwise_hodge_loss:
        command.append("--componentwise-hodge-loss")
    command.extend(["--epochs", str(args.epochs)])
    if args.data_root is not None:
        command.extend(["--data-root", str(args.data_root.resolve())])
    return command


def _new_run(
    *,
    method: str,
    experiment: str,
    seed: int,
    output_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    directory = output_dir / method / experiment
    record = directory / f"seed-{seed}.json"
    log = directory / f"seed-{seed}.log"
    command = build_command(
        method=method,
        experiment=experiment,
        seed=seed,
        record=record,
        args=args,
    )
    return {
        "baseline": method,
        "method": method,
        "task": experiment,
        "seed": seed,
        "status": "planned",
        "record": str(record.relative_to(output_dir)),
        "log": str(log.relative_to(output_dir)),
        "command": command,
        "expected": {
            "configuration": {
                "seed": seed,
                "geometry": DRIFTING_METHODS[method],
                "drift_estimator": "paper",
                "epochs": args.epochs,
                "metric_samples": args.metric_samples,
                "metric_repeats": args.metric_repeats,
                "metric_blur": args.metric_blur,
                "metric_alpha": args.metric_alpha,
                "smooth_tau": args.smooth_tau,
                "metric_p2_scaling": args.metric_p2_scaling,
                "metric_device": args.metric_device,
                "model_kind": args.model_kind,
                "width_size": args.width_size,
                "depth": args.depth,
                "spectral": args.spectral,
                "gcn_residual_scale": args.gcn_residual_scale,
                "componentwise_hodge_loss": args.componentwise_hodge_loss,
                "inference_batch_size": args.inference_batch_size,
                "inference_warmup": args.inference_warmup,
                "inference_repeats": args.inference_repeats,
            },
            "inference": {
                "batch_size": args.inference_batch_size,
                "warmup": args.inference_warmup,
                "repeats": args.inference_repeats,
            },
        },
    }


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    seeds = resolve_seeds(
        seeds=args.seeds,
        num_seeds=args.num_seeds,
        seed_start=args.seed_start,
    )
    methods = list(dict.fromkeys(args.methods))
    experiments = list(dict.fromkeys(args.experiments))
    output_dir = args.output_dir.expanduser().resolve()
    runs = [
        _new_run(
            method=method,
            experiment=experiment,
            seed=seed,
            output_dir=output_dir,
            args=args,
        )
        for method in methods
        for experiment in experiments
        for seed in seeds
    ]

    if args.dry_run:
        for run in runs:
            print(shlex.join(run["command"]))
        return
    if not args.allow_dirty:
        assert_clean_worktree(REPO_ROOT)

    suite: dict[str, Any] = {
        "schema_version": 2,
        "suite": "native_drifting_paper_experiments",
        "status": "running",
        "started_at": utc_now(),
        "finished_at": None,
        **git_provenance(REPO_ROOT),
        "configuration": {
            "methods": methods,
            "experiments": experiments,
            "seeds": seeds,
            "epochs": args.epochs,
            "device": args.device,
            "gpu": args.gpu,
            "metric_samples": args.metric_samples,
            "metric_repeats": args.metric_repeats,
            "metric_blur": args.metric_blur,
            "metric_alpha": args.metric_alpha,
            "smooth_tau": args.smooth_tau,
            "metric_p2_scaling": args.metric_p2_scaling,
            "metric_device": args.metric_device,
            "model_kind": args.model_kind,
            "width_size": args.width_size,
            "depth": args.depth,
            "spectral": args.spectral,
            "gcn_residual_scale": args.gcn_residual_scale,
            "componentwise_hodge_loss": args.componentwise_hodge_loss,
            "inference_batch_size": args.inference_batch_size,
            "inference_warmup": args.inference_warmup,
            "inference_repeats": args.inference_repeats,
            "data_root": (
                None if args.data_root is None else str(args.data_root.resolve())
            ),
        },
        "runs": runs,
    }
    for run in runs:
        run["expected"].update(
            {
                "source_revision": suite["source_revision"],
                "worktree_diff_sha256": suite["worktree_diff_sha256"],
            }
        )
    environment = {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    if args.device == "cpu":
        environment["JAX_PLATFORMS"] = "cpu"
    else:
        environment["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    execute_suite(
        suite=suite,
        output_dir=output_dir,
        cwd=REPO_ROOT,
        require_gpu=args.device == "gpu",
        resume=args.resume,
        overwrite=args.overwrite,
        keep_going=args.keep_going,
        env=environment,
    )
    print(f"Suite JSON: {output_dir / 'summary.json'}")
    print(f"Aggregate CSV: {output_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
