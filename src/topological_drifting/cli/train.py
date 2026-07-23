"""Train a registered drifting experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import socket
import statistics
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax

import topological_drifting.train.loop as train_loop
from topological_drifting.train import (
    drifting_loss,
    evaluate_endpoint_wasserstein,
    evaluate_single_cell_phate_wasserstein,
    make_experiment_geometry,
    make_eval_loader,
    make_loader,
    train,
)
from topological_drifting.train.experiments import EXPERIMENTS, resolve_experiment


def parse_temps(value: str) -> tuple[float, ...]:
    temps = tuple(float(part.strip()) for part in value.split(",") if part.strip())
    if not temps:
        raise argparse.ArgumentTypeError("--temps must contain at least one value.")
    if any(temp <= 0.0 for temp in temps):
        raise argparse.ArgumentTypeError("--temps values must be positive.")
    return temps


def format_endpoint_metric(
    metrics: dict[str, float | int], key: str
) -> str:
    value = float(metrics[f"{key}_mean"])
    if int(metrics["repeats"]) == 1:
        return f"{value:.6g}"
    return f"{value:.6g} +/- {float(metrics[f'{key}_std']):.6g}"


def _block_tree(tree: Any) -> None:
    for leaf in jax.tree_util.tree_leaves(eqx.filter(tree, eqx.is_array)):
        jax.block_until_ready(leaf)


def _parameter_count(model: eqx.Module) -> int:
    return sum(
        int(leaf.size)
        for leaf in jax.tree_util.tree_leaves(
            eqx.filter(model, eqx.is_inexact_array)
        )
    )


def _memory_stats() -> dict[str, int] | None:
    stats = jax.devices()[0].memory_stats()
    if stats is None:
        return None
    return {
        key: int(value)
        for key, value in stats.items()
        if isinstance(value, (int, np.integer))
    }


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(np.ceil(percentile * len(ordered))) - 1)
    return ordered[max(index, 0)]


def _json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def _git_provenance() -> dict[str, Any]:
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()
    diff = subprocess.check_output(["git", "diff", "--binary", "HEAD"])
    return {
        "source_revision": revision,
        "worktree_dirty": bool(diff),
        "worktree_diff_sha256": hashlib.sha256(diff).hexdigest(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=tuple(EXPERIMENTS))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--optimizer", choices=("adamw", "adam"), default="adamw")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float)
    parser.add_argument("--width-size", type=int)
    parser.add_argument("--depth", type=int)
    parser.add_argument("--model-kind", choices=("residual_nn", "residual_map", "gcn"))
    parser.add_argument(
        "--temps",
        type=parse_temps,
        default=(0.02, 0.05, 0.2),
        help="Comma-separated temperatures for aggregated drifting fields.",
    )
    parser.add_argument("--geometry", choices=("hodge", "euclidean"), default="hodge")
    parser.add_argument("--metric-alpha", type=float, default=0.1)
    parser.add_argument("--smooth-tau", type=float, default=0.5)
    parser.add_argument(
        "--kernel-normalization",
        choices=("y", "xy"),
        default="xy",
        help="Kernel normalization; 'xy' is the paper's implementation.",
    )
    parser.add_argument(
        "--normalize-distances",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--normalize-drift",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument(
        "--spectral",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use spectral coordinates (default: the paper frame for the experiment).",
    )
    parser.add_argument(
        "--metric-samples",
        type=int,
        default=512,
        help="Generated endpoint sample count.",
    )
    parser.add_argument("--metric-repeats", type=int, default=16)
    parser.add_argument("--metric-blur", type=float, default=0.05)
    parser.add_argument(
        "--benchmark-json",
        type=Path,
        help="Write GPU timing, parameter, metric, and provenance data as JSON.",
    )
    parser.add_argument("--inference-batch-size", type=int, default=512)
    parser.add_argument("--inference-warmup", type=int, default=1)
    parser.add_argument("--inference-repeats", type=int, default=5)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    benchmark_started_at = datetime.now(timezone.utc).isoformat()
    if args.inference_batch_size <= 0 or args.inference_repeats <= 0:
        raise ValueError("inference batch size and repeats must be positive")
    if args.inference_warmup < 0:
        raise ValueError("inference warmup must be non-negative")
    model_key, train_key = jr.split(jr.PRNGKey(args.seed))

    spec = EXPERIMENTS[args.experiment]
    grad_clip = spec.grad_clip if args.grad_clip is None else args.grad_clip
    train_ds, model, loss_kwargs = resolve_experiment(
        args.experiment,
        key=model_key,
        split="train",
        split_seed=args.seed,
        data_root=args.data_root,
        spectral=args.spectral,
        width_size=args.width_size,
        depth=args.depth,
        model_kind=args.model_kind,
    )
    use_spectral = train_ds.spectral_basis is not None
    requested_batch_size = spec.batch_size if args.batch_size is None else args.batch_size
    batch_size = min(requested_batch_size, len(train_ds))
    dataset_type = spec.dataset
    dataset_kwargs = {
        "split_seed": args.seed,
        "spectral": use_spectral,
        "laplacian_kind": spec.laplacian_kind,
    }
    val_ds = dataset_type(data_root=args.data_root, split="val", **dataset_kwargs)
    test_ds = dataset_type(data_root=args.data_root, split="test", **dataset_kwargs)
    geometry = make_experiment_geometry(
        args.experiment,
        train_ds,
        kind=args.geometry,
        metric_alpha=args.metric_alpha,
        smooth_tau=args.smooth_tau,
    )

    loss_fn = partial(
        drifting_loss,
        geometry=geometry,
        temps=args.temps,
        normalize_distances=args.normalize_distances,
        kernel_normalization=args.kernel_normalization,
        normalize_drift=args.normalize_drift,
        **loss_kwargs,
    )
    output_transform = val_ds.inverse_transform if use_spectral else None
    selection_time_s = 0.0
    loss_evaluation_time_s = 0.0

    def validation_endpoint_metric(candidate, key):
        nonlocal selection_time_s
        start = time.perf_counter()
        if args.experiment == "single_cell":
            metrics = evaluate_single_cell_phate_wasserstein(
                candidate,
                val_ds,
                key=key,
                blur=args.metric_blur,
                output_transform=output_transform,
            )
            jax.block_until_ready(jnp.asarray(metrics["W2_4"]))
            selection_time_s += time.perf_counter() - start
            return float(metrics["W2_4"])
        metrics = evaluate_endpoint_wasserstein(
            candidate,
            val_ds,
            key=key,
            **loss_kwargs,
            n_samples=args.metric_samples,
            repeats=1,
            resample_target=spec.task == "analytic_to_analytic",
            blur=args.metric_blur,
            output_transform=output_transform,
        )
        jax.block_until_ready(jnp.asarray(metrics["w1_mean"]))
        selection_time_s += time.perf_counter() - start
        return float(metrics["w1_mean"])

    original_evaluate = train_loop.evaluate

    def measured_evaluate(*evaluate_args, **evaluate_kwargs):
        nonlocal loss_evaluation_time_s
        start = time.perf_counter()
        value = original_evaluate(*evaluate_args, **evaluate_kwargs)
        jax.block_until_ready(jnp.asarray(value))
        loss_evaluation_time_s += time.perf_counter() - start
        return value

    train_start = time.perf_counter()
    train_loader = make_loader(
        train_ds,
        batch_size,
        independent_fields=spec.task == "empirical_to_empirical",
    )
    train_loop.evaluate = measured_evaluate
    try:
        with tempfile.TemporaryDirectory(prefix="topological-drifting-") as tmpdir:
            if args.optimizer == "adamw":
                optimizer = optax.adamw(
                    args.lr, weight_decay=args.weight_decay
                )
            else:
                optimizer = optax.adam(args.lr)
            if grad_clip is not None:
                optimizer = optax.chain(
                    optax.clip_by_global_norm(grad_clip), optimizer
                )

            checkpoint_model, final_model, _opt_state, history = train(
                model,
                train_loader,
                loss_fn,
                optimizer=optimizer,
                key=train_key,
                val_loader=make_eval_loader(val_ds, batch_size),
                test_loader=make_eval_loader(test_ds, batch_size),
                epochs=args.epochs,
                checkpoint_path=Path(tmpdir) / "best.eqx",
                selection_fn=validation_endpoint_metric,
                progress=True,
            )
    finally:
        train_loop.evaluate = original_evaluate
    _block_tree((checkpoint_model, final_model))
    train_time_s = time.perf_counter() - train_start
    train_memory = _memory_stats()
    train_key, metric_key = jr.split(train_key)
    metric_start = time.perf_counter()
    output_transform = test_ds.inverse_transform if use_spectral else None
    if args.experiment == "single_cell":
        checkpoint_metrics = evaluate_single_cell_phate_wasserstein(
            checkpoint_model,
            test_ds,
            key=metric_key,
            blur=args.metric_blur,
            output_transform=output_transform,
        )
        final_metrics = evaluate_single_cell_phate_wasserstein(
            final_model,
            test_ds,
            key=metric_key,
            blur=args.metric_blur,
            output_transform=output_transform,
        )
    else:
        checkpoint_metrics = evaluate_endpoint_wasserstein(
            checkpoint_model,
            test_ds,
            key=metric_key,
            **loss_kwargs,
            n_samples=args.metric_samples,
            repeats=args.metric_repeats,
            resample_target=spec.task == "analytic_to_analytic",
            blur=args.metric_blur,
            output_transform=output_transform,
        )
        final_metrics = evaluate_endpoint_wasserstein(
            final_model,
            test_ds,
            key=metric_key,
            **loss_kwargs,
            n_samples=args.metric_samples,
            repeats=args.metric_repeats,
            resample_target=spec.task == "analytic_to_analytic",
            blur=args.metric_blur,
            output_transform=output_transform,
        )
    metric_time_s = time.perf_counter() - metric_start
    best_epoch = int(history["best_epoch"][0]) + 1
    print()
    print(f"Experiment: {args.experiment}")
    print(f"Frame: {'spectral' if use_spectral else 'standard'}")
    print(f"Best checkpoint epoch: {best_epoch}/{args.epochs}")
    print("Checkpoint:")
    selection_name = "W2_4" if args.experiment == "single_cell" else "W1"
    print(
        f"  val {selection_name}:     "
        f"{history['selection'][best_epoch - 1]:.6g}"
    )
    print(f"  val loss:   {history['val'][best_epoch - 1]:.6g}")
    print(f"  test loss:  {history['test'][0]:.6g}")
    if args.experiment == "single_cell":
        print(f"  W1_4:       {checkpoint_metrics['W1_4']:.6g}")
        print(f"  W2_4:       {checkpoint_metrics['W2_4']:.6g}")
    else:
        print(f"  W1:         {format_endpoint_metric(checkpoint_metrics, 'w1')}")
        print(f"  sqrt-W2:    {format_endpoint_metric(checkpoint_metrics, 'sqrt_w2')}")
    print("Final epoch:")
    print(f"  val {selection_name}:     {history['selection'][-1]:.6g}")
    print(f"  train loss: {history['train_epoch'][-1]:.6g}")
    print(f"  val loss:   {history['val'][-1]:.6g}")
    print(f"  test loss:  {history['test_final'][0]:.6g}")
    if args.experiment == "single_cell":
        print(f"  W1_4:       {final_metrics['W1_4']:.6g}")
        print(f"  W2_4:       {final_metrics['W2_4']:.6g}")
    else:
        print(f"  W1:         {format_endpoint_metric(final_metrics, 'w1')}")
        print(f"  sqrt-W2:    {format_endpoint_metric(final_metrics, 'sqrt_w2')}")
    print("Timing:")
    print(f"  train:     {train_time_s:.3f}s")
    print(f"  inference: {metric_time_s:.3f}s")

    if args.benchmark_json is not None:
        source_name = loss_kwargs.get("source")
        if source_name is None:
            sampler = loss_kwargs.get("sampler")
            shape = next(iter(test_ds.sample_shape.values()))
            if sampler is None:
                inference_inputs = jr.normal(
                    metric_key,
                    (args.inference_batch_size, *shape),
                    dtype=jnp.float32,
                )
            else:
                inference_inputs = sampler(
                    metric_key,
                    args.inference_batch_size,
                    shape,
                    jnp.float32,
                )
            inference_source = "analytic"
        else:
            source = jnp.asarray(
                test_ds.as_array_dict()[str(source_name)], dtype=jnp.float32
            )
            repeats = int(np.ceil(args.inference_batch_size / source.shape[0]))
            inference_inputs = jnp.tile(
                source, (repeats,) + (1,) * (source.ndim - 1)
            )[: args.inference_batch_size]
            inference_source = f"tiled_test_{source_name}"
        inference_inputs = jax.device_put(inference_inputs)

        jitted_forward = jax.jit(jax.vmap(checkpoint_model))
        compile_start = time.perf_counter()
        compiled_forward = jitted_forward.lower(inference_inputs).compile()
        compile_time_s = time.perf_counter() - compile_start
        for _ in range(args.inference_warmup):
            jax.block_until_ready(compiled_forward(inference_inputs))

        inference_times = []
        for _ in range(args.inference_repeats):
            start = time.perf_counter()
            jax.block_until_ready(compiled_forward(inference_inputs))
            inference_times.append(time.perf_counter() - start)
        inference_memory = _memory_stats()

        device = jax.devices()[0]
        def endpoint_metrics(metrics):
            if args.experiment == "single_cell":
                return {
                    "W1_4": metrics["W1_4"],
                    "sqrt_W2_4": metrics["W2_4"],
                }
            return {
                "W1": metrics["w1_mean"],
                "W1_std": metrics["w1_std"],
                "sqrt_W2": metrics["sqrt_w2_mean"],
                "sqrt_W2_std": metrics["sqrt_w2_std"],
            }

        benchmark = {
            "schema_version": 2,
            "status": "complete",
            "baseline": "topological_drifting",
            "method": "drifting",
            "task": args.experiment,
            "started_at": benchmark_started_at,
            "host": socket.gethostname(),
            **_git_provenance(),
            "configuration": {
                **vars(args),
                "frame": "spectral" if use_spectral else "standard",
                "resolved_batch_size": batch_size,
                "resolved_width_size": (
                    spec.width_size
                    if args.width_size is None
                    else args.width_size
                ),
                "resolved_depth": (
                    spec.depth if args.depth is None else args.depth
                ),
                "resolved_model_kind": (
                    spec.model if args.model_kind is None else args.model_kind
                ),
            },
            "parameter_count": _parameter_count(checkpoint_model),
            "training": {
                "seconds": max(
                    0.0,
                    train_time_s
                    - loss_evaluation_time_s
                    - selection_time_s,
                ),
                "wall_seconds_including_validation": train_time_s,
                "loss_evaluation_seconds": loss_evaluation_time_s,
                "selection_seconds": selection_time_s,
                "epochs": args.epochs,
                "optimizer_updates": (
                    args.epochs * train_loader.steps_per_epoch
                ),
                "batch_size": batch_size,
                "peak_memory_bytes": (
                    None
                    if train_memory is None
                    else train_memory.get("peak_bytes_in_use")
                ),
            },
            "evaluation": {
                "seconds": metric_time_s,
                "best_epoch": best_epoch,
                "metrics": {
                    "checkpoint": endpoint_metrics(checkpoint_metrics),
                    "final": endpoint_metrics(final_metrics),
                },
            },
            "inference": {
                "measurement": "one_step_generator",
                "batch_size": args.inference_batch_size,
                "source": inference_source,
                "solver_steps": 1,
                "warmup": args.inference_warmup,
                "repeats": args.inference_repeats,
                "compile_seconds": compile_time_s,
                "seconds": {
                    "mean": statistics.fmean(inference_times),
                    "median": statistics.median(inference_times),
                    "p95": _percentile(inference_times, 0.95),
                },
                "peak_memory_bytes": (
                    None
                    if inference_memory is None
                    else inference_memory.get("peak_bytes_in_use")
                ),
            },
            "runtime": {
                "python": platform.python_version(),
                "jax": jax.__version__,
                "backend": jax.default_backend(),
                "device": device.device_kind,
                "platform_version": device.client.platform_version,
            },
            "finished_at": datetime.now(timezone.utc).isoformat(),
        }
        args.benchmark_json.parent.mkdir(parents=True, exist_ok=True)
        args.benchmark_json.write_text(
            json.dumps(_json_value(benchmark), indent=2, sort_keys=True) + "\n"
        )
        print(f"Benchmark JSON: {args.benchmark_json.resolve()}")


if __name__ == "__main__":
    main()
