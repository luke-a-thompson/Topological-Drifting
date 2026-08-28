"""Measure isolated JAX generator forward-pass latency."""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from topological_drifting.train.experiments import EXPERIMENTS, resolve_experiment
from topological_drifting.train.loop import load_model


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=tuple(EXPERIMENTS))
    parser.add_argument("--batch-size", type=positive_int, default=512)
    parser.add_argument("--runs", type=positive_int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument(
        "--spectral", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument("--width-size", type=int)
    parser.add_argument("--depth", type=int)
    parser.add_argument(
        "--model-kind",
        choices=(
            "residual_nn",
            "residual_map",
            "gcn",
            "hodge_decomposed_gcn",
        ),
    )
    parser.add_argument("--gcn-residual-scale", type=float, default=0.1)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Optional Equinox checkpoint to load into the experiment model.",
    )
    return parser


def _as_batch(array: Any, batch_size: int) -> jax.Array:
    array = jnp.asarray(array, dtype=jnp.float32)
    if array.shape[0] >= batch_size:
        return array[:batch_size]
    repeats = int(np.ceil(batch_size / array.shape[0]))
    tiled = jnp.tile(array, (repeats,) + (1,) * (array.ndim - 1))
    return tiled[:batch_size]


def _make_input(
    dataset: Any,
    *,
    source: str | None,
    sampler: Any | None,
    target: str,
    batch_size: int,
    key: jax.Array,
) -> tuple[jax.Array, str]:
    if source is not None:
        source_array = dataset.as_array_dict()[source]
        return _as_batch(source_array, batch_size), source

    sample_shape = dataset.sample_shape[target]
    if sampler is not None:
        return (
            sampler(key, batch_size, sample_shape, jnp.float32),
            "pre-sampled analytic source",
        )
    return (
        jr.normal(key, (batch_size, *sample_shape), dtype=jnp.float32),
        "pre-sampled Gaussian noise",
    )


def _percentile(values: list[float], percentile: float) -> float:
    if len(values) == 1:
        return values[0]
    ordered = sorted(values)
    index = (len(ordered) - 1) * percentile
    lower = int(np.floor(index))
    upper = int(np.ceil(index))
    if lower == upper:
        return ordered[lower]
    weight = index - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.warmup < 0:
        raise ValueError("--warmup must be non-negative")
    model_key, input_key = jr.split(jr.PRNGKey(args.seed))
    dataset, model, loss_kwargs = resolve_experiment(
        args.experiment,
        key=model_key,
        split=args.split,
        split_seed=args.seed,
        data_root=args.data_root,
        spectral=args.spectral,
        width_size=args.width_size,
        depth=args.depth,
        model_kind=args.model_kind,
        gcn_residual_scale=args.gcn_residual_scale,
    )
    if args.checkpoint is not None:
        model = load_model(args.checkpoint, model)

    target = str(loss_kwargs.get("target", "x1"))
    source = loss_kwargs.get("source")
    if source is not None:
        source = str(source)
    sampler = loss_kwargs.get("sampler")
    batch_size = min(args.batch_size, len(dataset))
    inputs, input_source = _make_input(
        dataset,
        source=source,
        sampler=sampler,
        target=target,
        batch_size=batch_size,
        key=input_key,
    )
    inputs = jax.device_put(inputs)

    def forward(batch):
        return jax.vmap(model)(batch)

    jitted = jax.jit(forward)

    lower_start = time.perf_counter()
    lowered = jitted.lower(inputs)
    lower_time_s = time.perf_counter() - lower_start

    compile_start = time.perf_counter()
    compiled = lowered.compile()
    compile_time_s = time.perf_counter() - compile_start

    for _ in range(args.warmup):
        jax.block_until_ready(compiled(inputs))

    times_s: list[float] = []
    for _ in range(args.runs):
        start = time.perf_counter()
        jax.block_until_ready(compiled(inputs))
        times_s.append(time.perf_counter() - start)

    mean_s = statistics.fmean(times_s)
    median_s = statistics.median(times_s)
    min_s = min(times_s)
    max_s = max(times_s)
    p95_s = _percentile(times_s, 0.95)
    throughput = batch_size / mean_s if mean_s > 0.0 else float("inf")

    print(f"Experiment: {args.experiment}")
    print(
        f"Frame: {'spectral' if dataset.spectral_basis is not None else 'standard'}"
    )
    print(f"Split: {args.split}")
    print(f"Input source: {input_source}")
    print(f"Input shape: {tuple(inputs.shape)}")
    print("Compilation:")
    print(f"  lower:   {lower_time_s:.6f}s")
    print(f"  compile: {compile_time_s:.6f}s")
    print("Forward pass:")
    print(f"  warmup:     {args.warmup}")
    print(f"  runs:       {args.runs}")
    print(f"  mean:       {mean_s * 1_000.0:.3f}ms")
    print(f"  median:     {median_s * 1_000.0:.3f}ms")
    print(f"  p95:        {p95_s * 1_000.0:.3f}ms")
    print(f"  min/max:    {min_s * 1_000.0:.3f}ms / {max_s * 1_000.0:.3f}ms")
    print(f"  throughput: {throughput:.1f} samples/s")


if __name__ == "__main__":
    main()
