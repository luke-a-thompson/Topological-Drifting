"""Minimal dataset/model pairings for experiment runs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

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
)
from topological_drifting.train.factory import make_residual_nn

ExperimentName = Literal["brain", "earthquakes", "single_cell", "traffic", "ocean"]
TaskKind = Literal["matching", "generation"]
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


EXPERIMENTS: dict[ExperimentName, ExperimentSpec] = {
    "brain": ExperimentSpec(
        BrainDataset,
        "matching",
        cochain_rank=0,
        width_size=512,
        depth=4,
        batch_size=32,
        grad_clip=1.0,
    ),
    "earthquakes": ExperimentSpec(EarthquakesDataset, "generation", cochain_rank=0),
    "single_cell": ExperimentSpec(SingleCellDataset, "matching", cochain_rank=0),
    "traffic": ExperimentSpec(TrafficDataset, "generation", cochain_rank=1),
    "ocean": ExperimentSpec(OceanDataset, "generation", cochain_rank=1),
}


def resolve_experiment(
    name: ExperimentName,
    *,
    key: Array,
    split: Split | None = None,
    data_root: str | Path | None = None,
    spectral: bool = False,
    width_size: int | None = None,
    depth: int | None = None,
    model_kind: ModelKind | None = None,
) -> tuple[_BaseDataset, GCN | ResidualMap | ResidualNN, dict[str, str | None]]:
    spec = EXPERIMENTS[name]
    if spectral and name != "brain":
        raise ValueError("--spectral is only wired for the brain experiment.")
    dataset_kwargs = {"spectral": spectral} if name == "brain" else {}
    dataset = spec.dataset(data_root=data_root, split=split, **dataset_kwargs)
    signal_size = next(iter(dataset.sample_shape.values()))[0]
    model_width = spec.width_size if width_size is None else width_size
    model_depth = spec.depth if depth is None else depth
    resolved_model = spec.model if model_kind is None else model_kind
    match resolved_model:
        case "gcn":
            if spectral:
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
    return dataset, model, {"source": "x0" if spec.task == "matching" else None}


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
    )
