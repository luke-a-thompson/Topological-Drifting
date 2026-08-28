"""Run the versioned experiment matrix used by the workshop paper."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path
from typing import Any

from topological_drifting.benchmarking import (
    assert_clean_worktree,
    execute_suite,
    file_sha256,
    git_provenance,
    utc_now,
    verify_pinned_source,
)
from topological_drifting.train.experiments import DRIFTING_METHODS, EXPERIMENTS

REPO_ROOT = Path(__file__).resolve().parents[3]
EXTERNAL_DIR = REPO_ROOT / "external"
DEFAULT_MANIFEST = REPO_ROOT / "paper" / "suite-v1.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--variant",
        action="append",
        dest="selected_variants",
        help="Run only this manifest variant; repeat to select more than one.",
    )
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--gpu", type=int, default=0)
    existing = parser.add_mutually_exclusive_group()
    existing.add_argument("--resume", action="store_true")
    existing.add_argument("--overwrite", action="store_true")
    parser.add_argument("--keep-going", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def load_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text())
    if manifest.get("schema_version") != 1:
        raise ValueError("paper suite manifest must use schema_version 1")
    seeds = manifest.get("seeds")
    if not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("paper suite seeds must be a non-empty unique list")
    if any(not isinstance(seed, int) for seed in seeds):
        raise ValueError("paper suite seeds must be integers")
    variants = manifest.get("variants")
    if not isinstance(variants, list) or not variants:
        raise ValueError("paper suite must define variants")
    identifiers = [variant.get("id") for variant in variants]
    if any(
        not isinstance(identifier, str) or not identifier for identifier in identifiers
    ):
        raise ValueError("every paper variant needs a non-empty id")
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("paper variant ids must be unique")
    for variant in variants:
        runner = variant.get("runner")
        if runner not in {"native", "tfm"}:
            raise ValueError(f"unknown runner for {variant['id']}: {runner}")
        if variant.get("task") not in EXPERIMENTS:
            raise ValueError(f"unknown task for {variant['id']}")
        if runner == "native":
            if variant.get("geometry") not in {"euclidean", "hodge"}:
                raise ValueError(f"invalid geometry for {variant['id']}")
            if variant.get("model_kind") not in {"residual_nn", "gcn"}:
                raise ValueError(f"invalid model kind for {variant['id']}")
            if int(variant.get("epochs", 0)) <= 0:
                raise ValueError(f"invalid epoch count for {variant['id']}")
            propagation_mode = variant.get("propagation_mode", "native")
            if propagation_mode not in {"native", "pointwise"}:
                raise ValueError(f"invalid propagation mode for {variant['id']}")
            if propagation_mode == "pointwise" and variant.get("model_kind") != "gcn":
                raise ValueError(
                    f"pointwise propagation requires a GCN: {variant['id']}"
                )
            if propagation_mode == "pointwise" and "permutation_seed_offset" in variant:
                raise ValueError(
                    f"pointwise propagation cannot be permuted: {variant['id']}"
                )
    return manifest


def _native_command(
    variant: dict[str, Any],
    *,
    seed: int,
    record: Path,
    manifest: dict[str, Any],
) -> list[str]:
    protocol = manifest["native_protocol"]
    inference = manifest["inference"]
    residual_scale = float(variant.get("residual_scale", 0.1))
    propagation_mode = str(variant.get("propagation_mode", "native"))
    command = [
        sys.executable,
        "-m",
        "topological_drifting.cli.train",
        variant["task"],
        "--variant-id",
        variant["id"],
        "--geometry",
        variant["geometry"],
        "--model-kind",
        variant["model_kind"],
        "--seed",
        str(seed),
        "--split-seed",
        str(protocol["split_seed"]),
        "--epochs",
        str(variant["epochs"]),
        "--temps",
        protocol["temperatures"],
        "--kernel-normalization",
        protocol["kernel_normalization"],
        "--metric-alpha",
        str(protocol["metric_alpha"]),
        "--smooth-tau",
        str(protocol["smooth_tau"]),
        "--metric-blur",
        str(protocol["metric_blur"]),
        "--metric-p2-scaling",
        str(protocol["metric_p2_scaling"]),
        "--gcn-residual-scale",
        str(residual_scale),
        "--gcn-propagation-mode",
        propagation_mode,
        "--inference-batch-size",
        str(inference["batch_size"]),
        "--inference-warmup",
        str(inference["warmup"]),
        "--inference-repeats",
        str(inference["repeats"]),
        "--benchmark-json",
        str(record),
        "--checkpoint-path",
        str(record.with_suffix(".eqx")),
    ]
    command.append("--spectral" if variant["spectral"] else "--no-spectral")
    command.append(
        "--normalize-distances"
        if protocol["normalize_distances"]
        else "--no-normalize-distances"
    )
    command.append(
        "--normalize-drift" if protocol["normalize_drift"] else "--no-normalize-drift"
    )
    if "permutation_seed_offset" in variant:
        command.extend(
            [
                "--operator-permutation-seed",
                str(int(variant["permutation_seed_offset"]) + seed),
            ]
        )
    return command


def _tfm_command(
    variant: dict[str, Any],
    *,
    seed: int,
    record: Path,
    manifest_path: Path,
    manifest: dict[str, Any],
    device: str,
) -> list[str]:
    inference = manifest["inference"]
    split_manifest = REPO_ROOT / manifest["split_manifest"]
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
        "--variant-id",
        variant["id"],
        "--split-manifest",
        str(split_manifest),
        "--suite-manifest",
        str(manifest_path),
        "--inference-batch-size",
        str(inference["batch_size"]),
        "--inference-warmup",
        str(inference["warmup"]),
        "--inference-repeats",
        str(inference["repeats"]),
        "experiment=brain/itfm",
        f"run.device={device}",
        f"run.seed={seed}",
        "run.use_wandb=false",
        "plot.history.enabled=false",
        "plot.predictions.enabled=false",
    ]


def _run_plan(
    variant: dict[str, Any],
    *,
    seed: int,
    output_dir: Path,
    manifest_path: Path,
    manifest: dict[str, Any],
    tfm_revision: str,
    tfm_device: str,
) -> dict[str, Any]:
    record = output_dir / variant["id"] / f"seed-{seed}.json"
    log = output_dir / variant["id"] / f"seed-{seed}.log"
    if variant["runner"] == "native":
        geometry = variant["geometry"]
        method = next(
            method
            for method, registered_geometry in DRIFTING_METHODS.items()
            if registered_geometry == geometry
        )
        command = _native_command(
            variant,
            seed=seed,
            record=record,
            manifest=manifest,
        )
        permutation_seed = (
            int(variant["permutation_seed_offset"]) + seed
            if "permutation_seed_offset" in variant
            else None
        )
        expected: dict[str, Any] = {
            "configuration": {
                "epochs": variant["epochs"],
                "geometry": geometry,
                "gcn_residual_scale": float(variant.get("residual_scale", 0.1)),
                "gcn_propagation_mode": str(variant.get("propagation_mode", "native")),
                "model_kind": variant["model_kind"],
                "operator_permutation_seed": permutation_seed,
                "seed": seed,
                "spectral": variant["spectral"],
                "split_seed": manifest["native_protocol"]["split_seed"],
                "variant_id": variant["id"],
            }
        }
    else:
        method = "i-tfm"
        command = _tfm_command(
            variant,
            seed=seed,
            record=record,
            manifest_path=manifest_path,
            manifest=manifest,
            device=tfm_device,
        )
        expected = {
            "configuration": {"run": {"seed": seed}},
            "source_revision": tfm_revision,
            "split_protocol": {
                "manifest_sha256": file_sha256(REPO_ROOT / manifest["split_manifest"])
            },
        }
    return {
        "baseline": variant["runner"],
        "command": command,
        "expected": expected,
        "log": str(log.relative_to(output_dir)),
        "method": method,
        "record": str(record.relative_to(output_dir)),
        "seed": seed,
        "status": "planned",
        "task": variant["task"],
        "variant": variant["id"],
    }


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    manifest_path = args.manifest.expanduser().resolve()
    manifest = load_manifest(manifest_path)
    variants = manifest["variants"]
    if args.selected_variants:
        requested = set(args.selected_variants)
        available = {variant["id"] for variant in variants}
        unknown = sorted(requested - available)
        if unknown:
            raise ValueError(f"unknown selected variants: {', '.join(unknown)}")
        variants = [variant for variant in variants if variant["id"] in requested]
    output_dir = (
        REPO_ROOT / "paper_results" / manifest["suite_id"]
        if args.output_dir is None
        else args.output_dir.expanduser().resolve()
    )
    revisions = json.loads((EXTERNAL_DIR / "revisions.json").read_text())
    tfm_revision = revisions["topological_flow_matching"]["revision"]
    tfm_device = "cpu" if args.device == "cpu" else "cuda"
    runs = [
        _run_plan(
            variant,
            seed=seed,
            output_dir=output_dir,
            manifest_path=manifest_path,
            manifest=manifest,
            tfm_revision=tfm_revision,
            tfm_device=tfm_device,
        )
        for variant in variants
        for seed in manifest["seeds"]
    ]
    if args.dry_run:
        for run in runs:
            print(shlex.join(run["command"]))
        return
    if not args.allow_dirty:
        assert_clean_worktree(REPO_ROOT)
    verify_pinned_source(
        EXTERNAL_DIR / "sources" / "topological-flow-matching",
        expected_revision=tfm_revision,
        allow_dirty=args.allow_dirty,
    )

    provenance = git_provenance(REPO_ROOT)
    suite: dict[str, Any] = {
        "configuration": {
            "device": args.device,
            "gpu": args.gpu,
            "manifest": str(manifest_path.relative_to(REPO_ROOT)),
            "manifest_sha256": file_sha256(manifest_path),
            "selected_variants": [variant["id"] for variant in variants],
        },
        "finished_at": None,
        **provenance,
        "runs": runs,
        "schema_version": 1,
        "started_at": utc_now(),
        "status": "running",
        "suite": manifest["suite_id"],
    }
    for run in runs:
        if run["baseline"] == "native":
            run["expected"].update(
                {
                    "source_revision": suite["source_revision"],
                    "worktree_state_sha256": suite["worktree_state_sha256"],
                }
            )
        else:
            run["expected"]["adapter"] = {
                "source_revision": suite["source_revision"],
                "worktree_state_sha256": suite["worktree_state_sha256"],
            }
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
    print(f"Runs CSV: {output_dir / 'runs.csv'}")


if __name__ == "__main__":
    main()
