"""Paper-comparable Wasserstein evaluation for the drifting loops.

Training reports the optimization loss; these helpers score the learned
endpoint distribution with the Sinkhorn settings used by TFM/TSB: GeomLoss
``SamplesLoss(loss="sinkhorn", p=1 or p=2, blur=0.05)`` with a square root
applied to the p=2 value.

The evaluators consume batches through the same Cyreal loader and ``generate``
convention as :mod:`topological_drifting.train.loop` and
:mod:`topological_drifting.train.loss`, so source/target/noise handling lives in
one place rather than being re-derived here.
"""

from __future__ import annotations

from typing import Any, Callable

import jax
import jax.random as jr
import numpy as np
from jax import Array

from topological_drifting.train.drift_geometries import SourceSampler
from topological_drifting.train.loop import make_loader
from topological_drifting.train.loss import generate


def _load_metric_deps():
    try:
        import torch
        from geomloss import SamplesLoss
    except ImportError as exc:
        raise ImportError(
            "Wasserstein evaluation requires torch and geomloss. "
            "Install the project dependencies or run `uv sync`."
        ) from exc
    return torch, SamplesLoss


def _flatten_samples(samples: Any) -> np.ndarray:
    array = np.asarray(samples, dtype=np.float32)
    if array.ndim == 0:
        raise ValueError("samples must have a leading sample axis")
    return array.reshape(array.shape[0], -1)


def _as_1d_weights(weights: Any | None) -> np.ndarray | None:
    if weights is None:
        return None
    array = np.asarray(weights, dtype=np.float32).reshape(-1)
    total = float(array.sum())
    if total <= 0.0:
        raise ValueError("weights must have positive total mass")
    return array / total


def _summary(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    ddof = 1 if array.size > 1 else 0
    return float(array.mean()), float(array.std(ddof=ddof))


def sinkhorn_wasserstein(
    pred: Any,
    target: Any,
    *,
    pred_weights: Any | None = None,
    target_weights: Any | None = None,
    blur: float = 0.05,
    backend: str = "auto",
    device: str | None = None,
) -> dict[str, float]:
    """Return GeomLoss W1 and sqrt-W2 between two empirical distributions."""

    torch, SamplesLoss = _load_metric_deps()
    pred_np = _flatten_samples(pred)
    target_np = _flatten_samples(target)

    pred_t = torch.as_tensor(pred_np, dtype=torch.float32, device=device)
    target_t = torch.as_tensor(target_np, dtype=torch.float32, device=device)
    pred_w = _as_1d_weights(pred_weights)
    target_w = _as_1d_weights(target_weights)

    if (pred_w is None) != (target_w is None):
        raise ValueError("pred_weights and target_weights must be provided together")
    if pred_w is not None and (
        pred_w.shape[0] != pred_np.shape[0] or target_w.shape[0] != target_np.shape[0]
    ):
        raise ValueError("weights must match the number of samples")

    def compute(p: int) -> float:
        loss = SamplesLoss(loss="sinkhorn", p=p, blur=blur, backend=backend)
        if pred_w is None:
            value = loss(pred_t, target_t)
        else:
            value = loss(
                torch.as_tensor(pred_w, dtype=torch.float32, device=device),
                pred_t,
                torch.as_tensor(target_w, dtype=torch.float32, device=device),
                target_t,
            )
        return float(value.detach().cpu())

    w2 = compute(2)
    return {"w1": compute(1), "sqrt_w2": float(np.sqrt(max(w2, 0.0)))}


def normalize_probability(values: Any, *, eps: float = 1e-12) -> np.ndarray:
    """Clip a vector to non-negative probability mass for weighted metrics.

    Falls back to a uniform distribution when no positive mass remains.
    """

    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.size == 0:
        raise ValueError("probability values must be non-empty")
    mass = np.maximum(array, 0.0)
    total = float(mass.sum())
    if total <= eps:
        return np.full_like(mass, 1.0 / mass.size)
    return mass / total


def endpoint_wasserstein(
    model: Any,
    batch: dict[str, Array],
    mask: Array,
    key: Array,
    *,
    source: str | None = "x0",
    target: str = "x1",
    sampler: SourceSampler | None = None,
    output_transform: Callable[[Any], Any] | None = None,
    blur: float = 0.05,
    backend: str = "auto",
) -> dict[str, float]:
    """Score one batch of generated endpoints against its targets (W1/sqrt-W2).

    Shares the ``(model, batch, mask, key)`` shape of the training loss; ``mask``
    drops padded rows before the metric is computed.
    """

    pred, target_array = generate(
        model, batch, key, target=target, source=source, sampler=sampler
    )
    if output_transform is not None:
        pred = output_transform(pred)
        target_array = output_transform(target_array)
    valid = np.asarray(mask).astype(bool)
    return sinkhorn_wasserstein(
        np.asarray(pred)[valid],
        np.asarray(target_array)[valid],
        blur=blur,
        backend=backend,
    )


def evaluate_endpoint_wasserstein(
    model: Any,
    dataset: Any,
    *,
    key: Array,
    source: str | None = "x0",
    target: str = "x1",
    sampler: SourceSampler | None = None,
    output_transform: Callable[[Any], Any] | None = None,
    n_samples: int = 512,
    repeats: int = 16,
    blur: float = 0.05,
    backend: str = "auto",
) -> dict[str, float | int]:
    """Evaluate generated endpoints against target samples with W1/sqrt-W2.

    Each of ``repeats`` draws shuffles the dataset and scores one fixed-size
    batch of ``n_samples`` (capped at the dataset size), matching the TFM/TSB
    protocol of equal-size estimates; the mean and std over draws are reported.
    Matching tasks pass ``source="x0"``; generation tasks pass ``source=None``
    to draw standard Gaussian noise, or supply a ``sampler`` (e.g.
    :func:`~topological_drifting.train.drift_geometries.make_heat_gaussian_sampler`).
    """

    n_samples = min(n_samples, len(dataset))
    loader = make_loader(dataset, n_samples, ordering="shuffle", drop_last=True)
    next_batch = jax.jit(loader.next)

    metrics = []
    for _ in range(repeats):
        key, sample_key, gen_key = jr.split(key, 3)
        batch, _state, mask = next_batch(loader.init_state(sample_key))
        metrics.append(
            endpoint_wasserstein(
                model,
                batch,
                mask,
                gen_key,
                source=source,
                target=target,
                sampler=sampler,
                output_transform=output_transform,
                blur=blur,
                backend=backend,
            )
        )

    w1_mean, w1_std = _summary([m["w1"] for m in metrics])
    sqrt_w2_mean, sqrt_w2_std = _summary([m["sqrt_w2"] for m in metrics])
    return {
        "w1_mean": w1_mean,
        "w1_std": w1_std,
        "sqrt_w2_mean": sqrt_w2_mean,
        "sqrt_w2_std": sqrt_w2_std,
        "repeats": repeats,
        "n_samples": n_samples,
    }


def evaluate_single_cell_phate_wasserstein(
    model: Any,
    dataset: Any,
    *,
    source: str = "x0",
    target: str = "x1",
    blur: float = 0.05,
    backend: str = "auto",
) -> dict[str, float]:
    """Evaluate a single-cell mass vector as weighted PHATE point clouds."""

    phate = np.asarray(dataset.phate, dtype=np.float32)
    pred, target_mass = generate(
        model, dataset.as_array_dict(), jr.PRNGKey(0), target=target, source=source
    )
    return sinkhorn_wasserstein(
        phate,
        phate,
        pred_weights=normalize_probability(np.asarray(pred)),
        target_weights=normalize_probability(np.asarray(target_mass)),
        blur=blur,
        backend=backend,
    )
