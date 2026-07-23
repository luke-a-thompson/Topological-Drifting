"""Minimal dataset/model pairings for experiment runs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array

from topological_drifting.data.datasets import (
    BrainDataset,
    EarthquakesDataset,
    OceanDataset,
    SingleCellDataset,
    Split,
    TrafficDataset,
    _BaseDataset,
)
from topological_drifting.models import GCN, ResidualMap, ResidualNN
from topological_drifting.topology import adjacency_from_comb_unnorm
from topological_drifting.train.drift_geometries import (
    DriftGeometry,
    EuclideanGeometry,
    HodgeCochainGeometry,
    SpectralHodgeCochainGeometry,
    make_diagonal_gaussian_sampler,
)
from topological_drifting.train.factory import make_residual_nn

ExperimentName = Literal["brain", "earthquakes", "single_cell", "traffic", "ocean"]
TaskKind = Literal[
    "empirical_to_empirical", "analytic_to_empirical", "analytic_to_analytic"
]
ModelKind = Literal["residual_nn", "residual_map", "gcn"]
GeometryKind = Literal["euclidean", "hodge"]


@dataclass(frozen=True)
class ExperimentSpec:
    dataset: type[_BaseDataset]
    task: TaskKind
    cochain_rank: int
    laplacian_kind: str = "default"
    model: ModelKind = "residual_nn"
    width_size: int = 256
    depth: int = 3
    batch_size: int = 64
    grad_clip: float | None = None
    paper_spectral: bool = True
    output_init_scale: float = 1.0


EXPERIMENTS: dict[ExperimentName, ExperimentSpec] = {
    "brain": ExperimentSpec(
        BrainDataset,
        "empirical_to_empirical",
        cochain_rank=0,
        width_size=512,
        depth=4,
        batch_size=32,
        grad_clip=1.0,
    ),
    "earthquakes": ExperimentSpec(
        EarthquakesDataset,
        "analytic_to_empirical",
        cochain_rank=0,
        batch_size=28,
    ),
    "single_cell": ExperimentSpec(
        SingleCellDataset,
        "empirical_to_empirical",
        cochain_rank=0,
        batch_size=1,
        # Match the ~1e-2 spectral endpoint norm instead of starting ~36x too large.
        output_init_scale=0.03,
    ),
    "traffic": ExperimentSpec(
        TrafficDataset,
        "analytic_to_empirical",
        cochain_rank=1,
        laplacian_kind="hodge_norm",
        batch_size=512,
    ),
    "ocean": ExperimentSpec(
        OceanDataset,
        "analytic_to_analytic",
        cochain_rank=1,
        batch_size=512,
    ),
}


def resolve_experiment(
    name: ExperimentName,
    *,
    key: Array,
    split: Split | None = None,
    split_seed: int = 0,
    data_root: str | Path | None = None,
    spectral: bool | None = None,
    width_size: int | None = None,
    depth: int | None = None,
    model_kind: ModelKind | None = None,
) -> tuple[_BaseDataset, GCN | ResidualMap | ResidualNN, dict[str, Any]]:
    spec = EXPERIMENTS[name]
    use_spectral = spec.paper_spectral if spectral is None else spectral
    dataset = spec.dataset(
        data_root=data_root,
        split=split,
        split_seed=split_seed,
        spectral=use_spectral,
        laplacian_kind=spec.laplacian_kind,
    )
    signal_size = next(iter(dataset.sample_shape.values()))[0]
    model_width = spec.width_size if width_size is None else width_size
    model_depth = spec.depth if depth is None else depth
    resolved_model = spec.model if model_kind is None else model_kind
    match resolved_model:
        case "gcn":
            if use_spectral:
                raise ValueError("--spectral is not compatible with the brain GCN.")
            adjacency = adjacency_from_comb_unnorm(dataset.laplacian("comb_unnorm"))
            model = GCN(
                signal_size,
                signal_size,
                model_width,
                model_depth,
                adjacency=adjacency,
                key=key,
            )
        case "residual_nn":
            model = make_residual_nn(
                signal_size,
                width_size=model_width,
                depth=model_depth,
                key=key,
            )
            if spec.output_init_scale != 1.0:
                model = eqx.tree_at(
                    lambda candidate: (
                        candidate.output_layer.weight,
                        candidate.output_layer.bias,
                    ),
                    model,
                    (
                        model.output_layer.weight * spec.output_init_scale,
                        model.output_layer.bias * spec.output_init_scale,
                    ),
                )
        case "residual_map":
            model = ResidualMap(
                signal_size,
                signal_size,
                model_width,
                model_depth,
                key=key,
            )
        case _:
            raise ValueError(f"Unknown model kind: {spec.model!r}")
    if spec.task == "empirical_to_empirical":
        return dataset, model, {"source": "x0"}
    if spec.task == "analytic_to_analytic":
        return dataset, model, {"source": None, "sampler": dataset.source_sampler}

    statistics_dataset = dataset
    if name == "traffic" and split != "train":
        statistics_dataset = spec.dataset(
            data_root=data_root,
            split="train",
            split_seed=split_seed,
            spectral=use_spectral,
            laplacian_kind=spec.laplacian_kind,
        )
    target = np.asarray(statistics_dataset.as_array_dict()["x1"])
    ddof = 1 if target.shape[0] > 1 else 0
    sampler = make_diagonal_gaussian_sampler(
        jnp.asarray(target.mean(axis=0), dtype=jnp.float32),
        jnp.asarray(target.std(axis=0, ddof=ddof), dtype=jnp.float32),
    )
    return dataset, model, {"source": None, "sampler": sampler}


def make_experiment_geometry(
    name: ExperimentName,
    dataset: _BaseDataset,
    *,
    kind: GeometryKind = "hodge",
    metric_alpha: float = 0.1,
    smooth_tau: float = 0.5,
) -> DriftGeometry:
    """Build the drift geometry for a registered cochain experiment."""

    if kind == "euclidean":
        return EuclideanGeometry()
    spec = EXPERIMENTS[name]
    eigenvalues = dataset.spectral_eigenvalues
    if eigenvalues is not None:
        return SpectralHodgeCochainGeometry(
            eigenvalues,
            metric_alpha=metric_alpha,
            smooth_tau=smooth_tau,
        )
    try:
        laplacian = dataset.laplacian(spec.laplacian_kind)  # type: ignore[attr-defined]
    except NotImplementedError as exc:
        raise NotImplementedError(
            f"{name} does not expose a dense rank-{spec.cochain_rank} Laplacian; "
            "use --geometry euclidean or add an eigenpair-backed Hodge geometry."
        ) from exc
    return HodgeCochainGeometry(
        laplacian,
        metric_alpha=metric_alpha,
        smooth_tau=smooth_tau,
        coordinate_basis=getattr(dataset, "spectral_basis", None),
    )
