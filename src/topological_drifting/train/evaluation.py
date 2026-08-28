"""Paper-comparable debiased Sinkhorn evaluation for the drifting loops.

Training reports the optimization loss; these helpers score the learned endpoint distribution with the settings used by TFM: GeomLoss ``SamplesLoss(loss="sinkhorn", p=1 or p=2, blur=0.05)`` with a square root applied to the p=2 value. GeomLoss returns a debiased entropic Sinkhorn divergence here, not the exact Wasserstein distance; the legacy ``w1`` result keys are retained for compatibility with the released benchmark.

The evaluators consume batches through the same Cyreal loader and ``generate``
convention as :mod:`topological_drifting.train.loop` and
:mod:`topological_drifting.train.loss`, so source/target/noise handling lives in
one place rather than being re-derived here.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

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
    # The released TFM experiments evaluate in float64.  This matters for the
    # debiased p=2 Sinkhorn divergence: in float32, small positive values in the
    # single-cell PHATE metric can round below zero and make checkpoint ranking
    # degenerate after the square root.
    array = np.asarray(samples, dtype=np.float64)
    if array.ndim == 0:
        raise ValueError("samples must have a leading sample axis")
    return array.reshape(array.shape[0], -1)


def _as_1d_weights(weights: Any | None) -> np.ndarray | None:
    if weights is None:
        return None
    array = np.asarray(weights, dtype=np.float64).reshape(-1)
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
    p2_scaling: float = 0.9,
    backend: str = "auto",
    device: str | None = None,
) -> dict[str, float]:
    """Return p=1 and square-root p=2 debiased Sinkhorn divergences."""

    torch, SamplesLoss = _load_metric_deps()
    pred_np = _flatten_samples(pred)
    target_np = _flatten_samples(target)

    pred_t = torch.as_tensor(pred_np, dtype=torch.float64, device=device)
    target_t = torch.as_tensor(target_np, dtype=torch.float64, device=device)
    pred_w = _as_1d_weights(pred_weights)
    target_w = _as_1d_weights(target_weights)

    if (pred_w is None) != (target_w is None):
        raise ValueError("pred_weights and target_weights must be provided together")
    if pred_w is not None and (
        pred_w.shape[0] != pred_np.shape[0] or target_w.shape[0] != target_np.shape[0]
    ):
        raise ValueError("weights must match the number of samples")

    if not 0.0 < p2_scaling < 1.0:
        raise ValueError("p2_scaling must lie strictly between zero and one")

    def compute(p: int) -> float:
        kwargs = {}
        if p == 2:
            # GeomLoss documents scaling=.5 as an aggressive approximation and
            # recommends values above .9 when accuracy matters.  The aggressive
            # descent can make its theoretically nonnegative debiased divergence
            # negative on the single-cell PHATE clouds.
            kwargs["scaling"] = p2_scaling
        loss = SamplesLoss(loss="sinkhorn", p=p, blur=blur, backend=backend, **kwargs)
        if pred_w is None:
            value = loss(pred_t, target_t)
        else:
            value = loss(
                torch.as_tensor(pred_w, dtype=torch.float64, device=device),
                pred_t,
                torch.as_tensor(target_w, dtype=torch.float64, device=device),
                target_t,
            )
        return float(value.detach().cpu())

    w2 = compute(2)
    if w2 < -1e-10:
        raise FloatingPointError(
            f"p=2 Sinkhorn divergence is materially negative ({w2}); "
            "refusing to hide an invalid checkpoint score."
        )
    return {"w1": compute(1), "sqrt_w2": float(np.sqrt(max(w2, 0.0)))}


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
    p2_scaling: float = 0.9,
    backend: str = "auto",
    device: str | None = None,
) -> dict[str, float]:
    """Score one batch with the benchmark's two Sinkhorn divergences.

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
        p2_scaling=p2_scaling,
        backend=backend,
        device=device,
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
    repeats: int = 1,
    resample_target: bool = False,
    blur: float = 0.05,
    p2_scaling: float = 0.9,
    backend: str = "auto",
    device: str | None = None,
) -> dict[str, float | int]:
    """Evaluate generated endpoints with the benchmark's Sinkhorn divergences.

    Empirical matching tasks are evaluated exactly once on the full dataset.
    Generation tasks draw ``n_samples`` fresh source points per repeat and compare
    their predictions with the full empirical target. Set ``resample_target`` for
    analytic-to-analytic tasks such as ocean, where each repeat also draws
    ``n_samples`` fresh target points.
    """

    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    if repeats <= 0:
        raise ValueError("repeats must be positive")

    if source is not None:
        batch = dataset.as_array_dict()
        mask = np.ones(len(dataset), dtype=bool)
        metric = endpoint_wasserstein(
            model,
            batch,
            mask,
            key,
            source=source,
            target=target,
            output_transform=output_transform,
            blur=blur,
            p2_scaling=p2_scaling,
            backend=backend,
            device=device,
        )
        return {
            "w1_mean": metric["w1"],
            "w1_std": 0.0,
            "sqrt_w2_mean": metric["sqrt_w2"],
            "sqrt_w2_std": 0.0,
            "repeats": 1,
            "n_samples": len(dataset),
            "target_samples": len(dataset),
        }

    target_array = dataset.as_array_dict()[target]
    sample_shape = tuple(target_array.shape[1:])
    source_dtype = target_array.dtype
    fixed_target = None
    if not resample_target:
        fixed_target = np.asarray(target_array)
        if output_transform is not None:
            fixed_target = output_transform(fixed_target)

    target_loader = None
    next_target_batch = None
    if resample_target:
        if n_samples > len(dataset):
            raise ValueError("resampled targets require n_samples <= len(dataset)")
        target_loader = make_loader(
            dataset, n_samples, ordering="shuffle", drop_last=True
        )
        next_target_batch = jax.jit(target_loader.next)

    metrics = []
    for _ in range(repeats):
        key, source_key, target_key = jr.split(key, 3)
        if sampler is None:
            model_input = jr.normal(
                source_key, (n_samples, *sample_shape), dtype=source_dtype
            )
        else:
            model_input = sampler(source_key, n_samples, sample_shape, source_dtype)
        pred = jax.vmap(model)(model_input)

        if fixed_target is None:
            assert target_loader is not None and next_target_batch is not None
            batch, _state, mask = next_target_batch(
                target_loader.init_state(target_key)
            )
            current_target = np.asarray(batch[target])[np.asarray(mask)]
            if output_transform is not None:
                current_target = output_transform(current_target)
        else:
            current_target = fixed_target
        if output_transform is not None:
            pred = output_transform(pred)

        metrics.append(
            sinkhorn_wasserstein(
                pred,
                current_target,
                blur=blur,
                p2_scaling=p2_scaling,
                backend=backend,
                device=device,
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
        "target_samples": (
            n_samples if resample_target else int(target_array.shape[0])
        ),
    }


def evaluate_single_cell_phate_wasserstein(
    model: Any,
    dataset: Any,
    *,
    key: Array | None = None,
    source: str = "x0",
    target: str = "x1",
    output_transform: Callable[[Any], Any] | None = None,
    blur: float = 0.05,
    p2_scaling: float = 0.9,
    backend: str = "auto",
    device: str | None = None,
) -> dict[str, float]:
    """Reproduce TFM's day-wise single-cell PHATE endpoint metric.

    The generated mass ranking induces predicted day labels. For each day, the
    corresponding PHATE cloud is compared with the true day cloud.
    """

    phate = np.asarray(dataset.phate, dtype=np.float32)
    true_times = np.asarray(dataset.true_times).reshape(-1)
    pred, _target_mass = generate(
        model,
        dataset.as_array_dict(),
        jr.PRNGKey(0) if key is None else key,
        target=target,
        source=source,
    )
    transform = (
        dataset.inverse_transform if output_transform is None else output_transform
    )
    pred = np.asarray(transform(pred)).squeeze(0)
    if pred.shape != true_times.shape or phate.shape[0] != true_times.size:
        raise ValueError("single-cell predictions, labels, and PHATE rows must align")
    predicted_times = true_times[np.argsort(pred)]

    result: dict[str, float] = {}
    for day in range(5):
        metric = sinkhorn_wasserstein(
            phate[predicted_times == day],
            phate[true_times == day],
            blur=blur,
            p2_scaling=p2_scaling,
            backend=backend,
            device=device,
        )
        result[f"W1_{day}"] = metric["w1"]
        result[f"W2_{day}"] = metric["sqrt_w2"]
    return result
