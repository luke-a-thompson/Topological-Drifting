"""Train a registered drifting experiment."""

from __future__ import annotations

import argparse
import json
import platform
import socket
import statistics
import tempfile
import time
from contextlib import nullcontext
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax

from topological_drifting.benchmarking import file_sha256, git_provenance
from topological_drifting.models import GCNReadout
from topological_drifting.train import (
    drifting_loss,
    evaluate,
    evaluate_endpoint_wasserstein,
    evaluate_single_cell_phate_wasserstein,
    make_eval_loader,
    make_experiment_geometry,
    make_loader,
    train,
)
from topological_drifting.train.experiments import (
    EXPERIMENTS,
    graph_operator_metadata,
    method_for_geometry,
    resolve_experiment,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def parse_temps(value: str) -> tuple[float, ...]:
    temps = tuple(float(part.strip()) for part in value.split(",") if part.strip())
    if not temps:
        raise argparse.ArgumentTypeError("--temps must contain at least one value.")
    if any(temp <= 0.0 for temp in temps):
        raise argparse.ArgumentTypeError("--temps values must be positive.")
    return temps


def format_endpoint_metric(metrics: dict[str, float | int], key: str) -> str:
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
        for leaf in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_inexact_array))
    )


def _active_parameter_count(
    model: eqx.Module,
    *,
    residual_scale: float,
    propagation_mode: str,
) -> int:
    total = _parameter_count(model)
    if not isinstance(model, GCNReadout):
        return total
    if residual_scale == 0.0:
        return total - _parameter_count(model.graph)
    if propagation_mode == "pointwise":
        inactive = sum(int(layer.linear.weight.size) for layer in model.graph.layers)
        return total - inactive
    return total


def _graph_term_diagnostics(
    model: eqx.Module,
    inputs: jax.Array,
) -> dict[str, Any] | None:
    """Measure graph and pointwise terms in each trained graph layer."""

    if not isinstance(model, GCNReadout):
        return None
    hidden = inputs[..., None] if inputs.ndim == 2 else inputs
    layers = []
    for index, layer in enumerate(model.graph.layers):
        propagation = jnp.asarray(layer.propagation.value, dtype=hidden.dtype)

        def terms(sample, propagation=propagation, layer=layer):
            if propagation.ndim == 1:
                propagated = propagation[:, None] * sample
            else:
                propagated = propagation @ sample
            pointwise = jax.vmap(layer.self_linear)(sample)
            graph = jax.vmap(layer.linear)(propagated)
            return pointwise, graph

        pointwise, graph = jax.vmap(terms)(hidden)
        pointwise_norm = jnp.mean(
            jnp.linalg.vector_norm(pointwise.reshape(pointwise.shape[0], -1), axis=1)
        )
        graph_norm = jnp.mean(
            jnp.linalg.vector_norm(graph.reshape(graph.shape[0], -1), axis=1)
        )
        pointwise_value, graph_value = jax.device_get((pointwise_norm, graph_norm))
        layers.append(
            {
                "layer": index,
                "mean_pointwise_norm": float(pointwise_value),
                "mean_graph_norm": float(graph_value),
                "graph_to_pointwise_ratio": float(
                    graph_value / max(float(pointwise_value), 1e-12)
                ),
            }
        )
        hidden = pointwise + graph
        if index + 1 < len(model.graph.layers):
            hidden = model.graph.activation(hidden)
    return {
        "layers": layers,
        "final_layer_ratio": layers[-1]["graph_to_pointwise_ratio"],
    }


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=tuple(EXPERIMENTS))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float)
    parser.add_argument("--width-size", type=int)
    parser.add_argument("--depth", type=int)
    parser.add_argument(
        "--model-kind",
        choices=("residual_nn", "gcn"),
    )
    parser.add_argument(
        "--gcn-residual-scale",
        type=float,
        default=0.1,
        help="Scale of the zero-initialized additive GCN correction.",
    )
    parser.add_argument(
        "--gcn-propagation-mode",
        choices=("native", "pointwise"),
        default="native",
        help="Use the graph operator or retain only the trainable pointwise correction.",
    )
    parser.add_argument(
        "--operator-permutation-seed",
        type=int,
        help="Permute both axes of the spatial GCN operator with this seed.",
    )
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
    parser.add_argument(
        "--split-seed",
        type=int,
        default=0,
        help="Data-partition seed, kept separate from the model seed.",
    )
    parser.add_argument("--variant-id", help="Paper-suite variant identifier.")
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
        help=(
            "Override the released-TFM endpoint sample count. By default, "
            "analytic-to-empirical tasks use the full empirical target and "
            "analytic-to-analytic tasks use 512 samples."
        ),
    )
    parser.add_argument(
        "--metric-repeats",
        type=int,
        help="Override the released-TFM default of one endpoint evaluation.",
    )
    parser.add_argument("--metric-blur", type=float, default=0.05)
    parser.add_argument(
        "--metric-p2-scaling",
        type=float,
        default=0.9,
        help=(
            "GeomLoss epsilon-scaling ratio for p=2. The accuracy-oriented "
            "0.9 setting avoids negative approximate Sinkhorn divergences."
        ),
    )
    parser.add_argument(
        "--metric-device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help=(
            "Device for the Sinkhorn metric. 'auto' follows the selected JAX "
            "backend, matching released TFM GPU evaluation in GPU runs."
        ),
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        help=(
            "Persist the selected model here. Benchmark runs default to an "
            ".eqx file beside their JSON record."
        ),
    )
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
    method = method_for_geometry(args.geometry)
    benchmark_started_at = datetime.now(UTC).isoformat()
    if args.epochs <= 0:
        raise ValueError("epochs must be positive")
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
        split_seed=args.split_seed,
        data_root=args.data_root,
        spectral=args.spectral,
        width_size=args.width_size,
        depth=args.depth,
        model_kind=args.model_kind,
        gcn_residual_scale=args.gcn_residual_scale,
        gcn_propagation_mode=args.gcn_propagation_mode,
        operator_permutation_seed=args.operator_permutation_seed,
    )
    use_spectral = train_ds.spectral_basis is not None
    requested_batch_size = (
        spec.batch_size if args.batch_size is None else args.batch_size
    )
    batch_size = min(requested_batch_size, len(train_ds))
    dataset_type = spec.dataset
    dataset_kwargs = {
        "split_seed": args.split_seed,
        "spectral": use_spectral,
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
    metric_device = (
        ("cuda" if jax.default_backend() == "gpu" else "cpu")
        if args.metric_device == "auto"
        else args.metric_device
    )
    selection_time_s = 0.0
    loss_evaluation_time_s = 0.0

    def endpoint_schedule(dataset) -> tuple[int, int, bool]:
        resample_target = spec.task == "analytic_to_analytic"
        released_samples = 512 if resample_target else len(dataset)
        samples = (
            released_samples if args.metric_samples is None else args.metric_samples
        )
        repeats = 1 if args.metric_repeats is None else args.metric_repeats
        if samples <= 0 or repeats <= 0:
            raise ValueError("metric samples and repeats must be positive")
        return samples, repeats, resample_target

    def validation_endpoint_metric(candidate, key):
        nonlocal selection_time_s
        start = time.perf_counter()
        if args.experiment == "single_cell":
            metrics = evaluate_single_cell_phate_wasserstein(
                candidate,
                val_ds,
                key=key,
                blur=args.metric_blur,
                p2_scaling=args.metric_p2_scaling,
                output_transform=output_transform,
                device=metric_device,
            )
            jax.block_until_ready(jnp.asarray(metrics["W2_4"]))
            selection_time_s += time.perf_counter() - start
            return float(metrics["W2_4"])
        metric_samples, _metric_repeats, resample_target = endpoint_schedule(val_ds)
        metrics = evaluate_endpoint_wasserstein(
            candidate,
            val_ds,
            key=key,
            **loss_kwargs,
            n_samples=metric_samples,
            repeats=1,
            resample_target=resample_target,
            blur=args.metric_blur,
            p2_scaling=args.metric_p2_scaling,
            output_transform=output_transform,
            device=metric_device,
        )
        jax.block_until_ready(jnp.asarray(metrics["w1_mean"]))
        selection_time_s += time.perf_counter() - start
        return float(metrics["w1_mean"])

    def measured_evaluate(*evaluate_args, **evaluate_kwargs):
        nonlocal loss_evaluation_time_s
        start = time.perf_counter()
        value = evaluate(*evaluate_args, **evaluate_kwargs)
        jax.block_until_ready(jnp.asarray(value))
        loss_evaluation_time_s += time.perf_counter() - start
        return value

    train_start = time.perf_counter()
    train_loader = make_loader(
        train_ds,
        batch_size,
        independent_fields=spec.task == "empirical_to_empirical",
    )
    persistent_checkpoint = args.checkpoint_path
    if persistent_checkpoint is None and args.benchmark_json is not None:
        persistent_checkpoint = args.benchmark_json.with_suffix(".eqx")
    if persistent_checkpoint is not None:
        persistent_checkpoint = persistent_checkpoint.expanduser().resolve()
        persistent_checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_context = nullcontext(None)
    else:
        checkpoint_context = tempfile.TemporaryDirectory(prefix="topological-drifting-")

    with checkpoint_context as tmpdir:
        checkpoint_path = (
            persistent_checkpoint
            if persistent_checkpoint is not None
            else Path(tmpdir) / "best.eqx"
        )
        optimizer = optax.adamw(args.lr, weight_decay=args.weight_decay)
        if grad_clip is not None:
            optimizer = optax.chain(
                optax.clip_by_global_norm(grad_clip),
                optimizer,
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
            checkpoint_path=checkpoint_path,
            selection_fn=validation_endpoint_metric,
            evaluation_fn=measured_evaluate,
            progress=True,
        )
    _block_tree((checkpoint_model, final_model))
    train_time_s = time.perf_counter() - train_start
    train_memory = _memory_stats()
    train_key, metric_key = jr.split(train_key)
    metric_start = time.perf_counter()
    output_transform = test_ds.inverse_transform if use_spectral else None
    metric_samples, metric_repeats, resample_target = endpoint_schedule(test_ds)
    if args.experiment == "single_cell":
        checkpoint_metrics = evaluate_single_cell_phate_wasserstein(
            checkpoint_model,
            test_ds,
            key=metric_key,
            blur=args.metric_blur,
            p2_scaling=args.metric_p2_scaling,
            output_transform=output_transform,
            device=metric_device,
        )
        final_metrics = evaluate_single_cell_phate_wasserstein(
            final_model,
            test_ds,
            key=metric_key,
            blur=args.metric_blur,
            p2_scaling=args.metric_p2_scaling,
            output_transform=output_transform,
            device=metric_device,
        )
    else:
        checkpoint_metrics = evaluate_endpoint_wasserstein(
            checkpoint_model,
            test_ds,
            key=metric_key,
            **loss_kwargs,
            n_samples=metric_samples,
            repeats=metric_repeats,
            resample_target=resample_target,
            blur=args.metric_blur,
            p2_scaling=args.metric_p2_scaling,
            output_transform=output_transform,
            device=metric_device,
        )
        final_metrics = evaluate_endpoint_wasserstein(
            final_model,
            test_ds,
            key=metric_key,
            **loss_kwargs,
            n_samples=metric_samples,
            repeats=metric_repeats,
            resample_target=resample_target,
            blur=args.metric_blur,
            p2_scaling=args.metric_p2_scaling,
            output_transform=output_transform,
            device=metric_device,
        )
    metric_time_s = time.perf_counter() - metric_start
    best_epoch = int(history["best_epoch"][0]) + 1
    print()
    print(f"Method: {method}")
    print(f"Experiment: {args.experiment}")
    print(f"Frame: {'spectral' if use_spectral else 'standard'}")
    print(f"Best checkpoint epoch: {best_epoch}/{args.epochs}")
    print("Checkpoint:")
    selection_name = "W2_4" if args.experiment == "single_cell" else "W1"
    print(f"  val {selection_name}:     {history['selection'][best_epoch - 1]:.6g}")
    print(f"  val loss:   {history['val'][best_epoch - 1]:.6g}")
    print(f"  test loss:  {history['test'][0]:.6g}")
    if args.experiment == "single_cell":
        print(f"  Sinkhorn-1 day 4: {checkpoint_metrics['W1_4']:.6g}")
        print(f"  W2_4:       {checkpoint_metrics['W2_4']:.6g}")
    else:
        print(f"  Sinkhorn-1: {format_endpoint_metric(checkpoint_metrics, 'w1')}")
        print(
            f"  sqrt Sinkhorn-2: {format_endpoint_metric(checkpoint_metrics, 'sqrt_w2')}"
        )
    print("Final epoch:")
    print(f"  val {selection_name}:     {history['selection'][-1]:.6g}")
    print(f"  train loss: {history['train_epoch'][-1]:.6g}")
    print(f"  val loss:   {history['val'][-1]:.6g}")
    print(f"  test loss:  {history['test_final'][0]:.6g}")
    if args.experiment == "single_cell":
        print(f"  Sinkhorn-1 day 4: {final_metrics['W1_4']:.6g}")
        print(f"  W2_4:       {final_metrics['W2_4']:.6g}")
    else:
        print(f"  Sinkhorn-1: {format_endpoint_metric(final_metrics, 'w1')}")
        print(f"  sqrt Sinkhorn-2: {format_endpoint_metric(final_metrics, 'sqrt_w2')}")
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
            inference_inputs = jnp.tile(source, (repeats,) + (1,) * (source.ndim - 1))[
                : args.inference_batch_size
            ]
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
            "baseline": method,
            "method": method,
            "variant": args.variant_id,
            "task": args.experiment,
            "started_at": benchmark_started_at,
            "host": socket.gethostname(),
            **git_provenance(REPO_ROOT),
            "configuration": {
                **vars(args),
                "drift_estimator": "paper",
                "frame": "spectral" if use_spectral else "standard",
                "splits": {
                    "train": train_ds.split_metadata,
                    "val": val_ds.split_metadata,
                    "test": test_ds.split_metadata,
                },
                "endpoint_protocol": "released_tfm",
                "metric_protocol": {
                    "blur": args.metric_blur,
                    "debias": True,
                    "implementation": "geomloss.SamplesLoss",
                    "interpretation": "debiased Sinkhorn divergence, not exact Wasserstein distance",
                    "p1_scaling": 0.5,
                    "p2_scaling": args.metric_p2_scaling,
                },
                "sinkhorn_p2_scaling": args.metric_p2_scaling,
                "resolved_metric_samples": metric_samples,
                "resolved_metric_repeats": metric_repeats,
                "resample_target": resample_target,
                "resolved_metric_device": metric_device,
                "resolved_batch_size": batch_size,
                "resolved_width_size": (
                    spec.width_size if args.width_size is None else args.width_size
                ),
                "resolved_depth": (spec.depth if args.depth is None else args.depth),
                "resolved_model_kind": (
                    spec.model if args.model_kind is None else args.model_kind
                ),
                "graph_operator": (
                    graph_operator_metadata(
                        train_ds,
                        permutation_seed=args.operator_permutation_seed,
                        residual_scale=args.gcn_residual_scale,
                        propagation_mode=args.gcn_propagation_mode,
                    )
                    if (spec.model if args.model_kind is None else args.model_kind)
                    == "gcn"
                    else None
                ),
            },
            "parameter_count": _parameter_count(checkpoint_model),
            "active_parameter_count": _active_parameter_count(
                checkpoint_model,
                residual_scale=args.gcn_residual_scale,
                propagation_mode=args.gcn_propagation_mode,
            ),
            "graph_term_diagnostics": _graph_term_diagnostics(
                checkpoint_model,
                inference_inputs,
            ),
            "training": {
                "seconds": max(
                    0.0,
                    train_time_s - loss_evaluation_time_s - selection_time_s,
                ),
                "wall_seconds_including_validation": train_time_s,
                "loss_evaluation_seconds": loss_evaluation_time_s,
                "selection_seconds": selection_time_s,
                "epochs": args.epochs,
                "optimizer_updates": (args.epochs * train_loader.steps_per_epoch),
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
            "checkpoint": (
                None
                if persistent_checkpoint is None
                else {
                    "path": str(persistent_checkpoint),
                    "sha256": file_sha256(persistent_checkpoint),
                }
            ),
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
            "finished_at": datetime.now(UTC).isoformat(),
        }
        args.benchmark_json.parent.mkdir(parents=True, exist_ok=True)
        args.benchmark_json.write_text(
            json.dumps(_json_value(benchmark), indent=2, sort_keys=True) + "\n"
        )
        print(f"Benchmark JSON: {args.benchmark_json.resolve()}")


if __name__ == "__main__":
    main()
