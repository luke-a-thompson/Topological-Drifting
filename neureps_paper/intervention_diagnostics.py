"""Measure how strongly the canonical Hodge geometry changes one matched batch."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from topological_drifting.train.drift_geometries import EuclideanGeometry
from topological_drifting.train.experiments import (
    EXPERIMENTS,
    make_experiment_geometry,
    resolve_experiment,
)
from topological_drifting.train.loss import (
    _field_at_temperature,
    _masked_softmax,
    _prepare_field_inputs,
    generate,
)

TEMPERATURES = (0.02, 0.05, 0.2)


def _correlation(left: np.ndarray, right: np.ndarray) -> float | None:
    left = np.asarray(left).reshape(-1)
    right = np.asarray(right).reshape(-1)
    if left.size < 2 or np.std(left) == 0.0 or np.std(right) == 0.0:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def _affinity(inputs, temp: float) -> jax.Array:
    logits = -jnp.concatenate([inputs.dist_neg, inputs.dist_pos], axis=1) / temp
    valid = jnp.concatenate([inputs.valid_neg, inputs.valid_pos], axis=1)
    affinity = _masked_softmax(logits, valid, axis=1)
    transpose_affinity = _masked_softmax(logits, valid, axis=0)
    affinity = jnp.sqrt(jnp.clip(affinity * transpose_affinity, min=1e-6))
    return jnp.where(valid, affinity, 0.0)


def _normalized_field(inputs, geometry, feature_size: int) -> jax.Array:
    old_scaled = inputs.disp_pos[:, 0, :] * 0.0
    field_sum = None
    for temp in TEMPERATURES:
        field = _field_at_temperature(inputs, temp=temp, kernel_normalization="xy")
        field = field / inputs.feature_scale
        mean_sq_norm = (
            geometry.paired_sq_distance(
                old_scaled,
                geometry.update(old_scaled, field, 1.0),
            )
            / feature_size
        )
        scale = jnp.sqrt(jnp.maximum(jnp.mean(mean_sq_norm), 1e-8))
        field = field / scale
        field_sum = field if field_sum is None else field_sum + field
    assert field_sum is not None
    return field_sum


def _distance_vector(inputs) -> np.ndarray:
    negative = np.asarray(inputs.dist_neg)
    if negative.shape[0] > 1:
        negative = negative[~np.eye(negative.shape[0], dtype=bool)]
    else:
        negative = np.empty((0,), dtype=negative.dtype)
    return np.concatenate(
        [negative.reshape(-1), np.asarray(inputs.dist_pos).reshape(-1)]
    )


def diagnose_task(name: str) -> dict[str, object]:
    spec = EXPERIMENTS[name]
    model_key, source_key = jr.split(jr.PRNGKey(0))
    dataset, model, loss_kwargs = resolve_experiment(
        name,
        key=model_key,
        split="train",
        split_seed=0,
        spectral=True,
        model_kind="residual_nn",
    )
    count = min(spec.batch_size, len(dataset))
    batch = {field: values[:count] for field, values in dataset.as_array_dict().items()}
    generated, positive = generate(
        model,
        batch,
        source_key,
        target="x1",
        **loss_kwargs,
    )
    geometries = {
        "euclidean": EuclideanGeometry(),
        "hodge": make_experiment_geometry(
            name,
            dataset,
            kind="hodge",
            metric_alpha=0.1,
            smooth_tau=0.5,
        ),
    }
    prepared = {
        key: _prepare_field_inputs(
            generated,
            positive,
            generated,
            geometry,
            mask=None,
            normalize_distances=True,
            exclude_self=True,
        )
        for key, geometry in geometries.items()
    }
    affinities = {
        key: np.concatenate(
            [np.asarray(_affinity(inputs, temp)).reshape(-1) for temp in TEMPERATURES]
        )
        for key, inputs in prepared.items()
    }
    fields = {
        key: np.asarray(_normalized_field(inputs, geometries[key], generated.shape[-1]))
        for key, inputs in prepared.items()
    }
    euclidean_field = fields["euclidean"]
    hodge_field = fields["hodge"]
    products = np.sum(euclidean_field * hodge_field, axis=1)
    norms = np.linalg.norm(euclidean_field, axis=1) * np.linalg.norm(
        hodge_field, axis=1
    )
    valid_cosines = norms > 1e-12
    eigenvalues = np.maximum(np.asarray(dataset.spectral_eigenvalues), 0.0)
    spectral_points = np.asarray(
        [eigenvalues.min(), np.median(eigenvalues), eigenvalues.max()]
    )
    response = (1.0 + 0.1 * spectral_points) * np.exp(-0.5 * spectral_points)
    return {
        "batch_size": count,
        "distance_correlation": (
            None
            if count < 2
            else _correlation(
                _distance_vector(prepared["euclidean"]),
                _distance_vector(prepared["hodge"]),
            )
        ),
        "affinity_correlation": (
            None
            if count < 2
            else _correlation(affinities["euclidean"], affinities["hodge"])
        ),
        "mean_field_cosine": (
            float(np.mean(products[valid_cosines] / norms[valid_cosines]))
            if np.any(valid_cosines)
            else None
        ),
        "relative_field_displacement": float(
            np.linalg.norm(hodge_field - euclidean_field)
            / max(np.linalg.norm(euclidean_field), 1e-12)
        ),
        "lambda_min_median_max": spectral_points.tolist(),
        "response_min_median_max": response.tolist(),
    }


def calculate_diagnostics() -> dict[str, object]:
    """Return the deterministic seed-0 intervention diagnostics."""

    results: dict[str, object] = {
        "description": "Seed-0 initialization diagnostics on the first fixed training batch in each task's active spectral frame.",
        "metric_alpha": 0.1,
        "smooth_tau": 0.5,
        "temperatures": list(TEMPERATURES),
        "tasks": {name: diagnose_task(name) for name in EXPERIMENTS},
    }
    tasks = results["tasks"]
    assert isinstance(tasks, dict)
    if not all(
        math.isfinite(value)
        for task in tasks.values()
        for value in task["response_min_median_max"]
    ):
        raise FloatingPointError("non-finite spectral response")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("paper_results/intervention_diagnostics.json"),
    )
    args = parser.parse_args()
    results = calculate_diagnostics()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
