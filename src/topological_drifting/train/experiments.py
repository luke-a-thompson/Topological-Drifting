"""Registered dataset, model, source, and geometry configurations."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array

from topological_drifting.data.datasets import (
    BaseDataset,
    BrainDataset,
    EarthquakesDataset,
    OceanDataset,
    SingleCellDataset,
    Split,
    TrafficDataset,
)
from topological_drifting.models import GCNReadout, ResidualNN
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
    "empirical_to_empirical",
    "analytic_to_empirical",
    "analytic_to_analytic",
]
ModelKind = Literal["residual_nn", "gcn"]
GeometryKind = Literal["euclidean", "hodge"]
GraphPropagationMode = Literal["native", "pointwise"]
DriftingMethod = Literal["topological_drifting", "euclidean_drifting"]

DRIFTING_METHODS: dict[DriftingMethod, GeometryKind] = {
    "topological_drifting": "hodge",
    "euclidean_drifting": "euclidean",
}
_METHOD_BY_GEOMETRY = {
    geometry: method for method, geometry in DRIFTING_METHODS.items()
}


def method_for_geometry(geometry: GeometryKind) -> DriftingMethod:
    return _METHOD_BY_GEOMETRY[geometry]


@dataclass(frozen=True)
class ExperimentSpec:
    dataset: type[BaseDataset]
    task: TaskKind
    cochain_rank: int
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
        output_init_scale=0.03,
    ),
    "traffic": ExperimentSpec(
        TrafficDataset,
        "analytic_to_empirical",
        cochain_rank=1,
        batch_size=512,
    ),
    "ocean": ExperimentSpec(
        OceanDataset,
        "analytic_to_analytic",
        cochain_rank=1,
        batch_size=512,
    ),
}


def operator_sha256(operator: np.ndarray) -> str:
    """Hash an operator in a platform-independent float64 representation."""

    canonical = np.ascontiguousarray(np.asarray(operator, dtype="<f8"))
    return hashlib.sha256(canonical.tobytes()).hexdigest()


def permuted_operator(
    operator: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return P L P.T and the seeded vertex ordering used to construct it."""

    matrix = np.asarray(operator)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("operator must be a square matrix")
    permutation = np.random.default_rng(seed).permutation(matrix.shape[0])
    return matrix[np.ix_(permutation, permutation)], permutation


def graph_operator_metadata(
    dataset: BaseDataset,
    *,
    permutation_seed: int | None,
    residual_scale: float,
    propagation_mode: GraphPropagationMode = "native",
) -> dict[str, Any]:
    """Describe and hash the exact graph operator supplied to a GCN."""

    native = np.asarray(dataset.laplacian())  # type: ignore[attr-defined]
    if propagation_mode not in {"native", "pointwise"}:
        raise ValueError(f"unknown graph propagation mode: {propagation_mode}")
    if propagation_mode == "pointwise" and permutation_seed is not None:
        raise ValueError("a pointwise correction cannot also request a permutation")
    if residual_scale == 0.0 and propagation_mode != "native":
        raise ValueError("a graph-off control cannot change the propagation mode")

    applied = np.zeros_like(native) if propagation_mode == "pointwise" else native
    permutation_sha256 = None
    mode = "off" if residual_scale == 0.0 else propagation_mode
    if permutation_seed is not None:
        if residual_scale == 0.0:
            raise ValueError("a graph-off control cannot also request a permutation")
        applied, permutation = permuted_operator(native, permutation_seed)
        permutation_sha256 = hashlib.sha256(
            np.asarray(permutation, dtype="<i8").tobytes()
        ).hexdigest()
        mode = "permuted"
    return {
        "mode": mode,
        "permutation_seed": permutation_seed,
        "permutation_sha256": permutation_sha256,
        "native_sha256": operator_sha256(native),
        "applied_sha256": operator_sha256(applied),
        "dimension": int(native.shape[0]),
        "residual_scale": residual_scale,
        "propagation_mode": propagation_mode,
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
    gcn_residual_scale: float = 0.1,
    gcn_propagation_mode: GraphPropagationMode = "native",
    operator_permutation_seed: int | None = None,
) -> tuple[BaseDataset, GCNReadout | ResidualNN, dict[str, Any]]:
    """Construct one registered experiment without hidden model variants."""

    spec = EXPERIMENTS[name]
    resolved_model = spec.model if model_kind is None else model_kind
    use_spectral = spec.paper_spectral if spectral is None else spectral
    if (
        spectral is None
        and name in {"brain", "earthquakes"}
        and resolved_model == "gcn"
    ):
        use_spectral = False
    if operator_permutation_seed is not None and resolved_model != "gcn":
        raise ValueError("operator permutation requires model_kind='gcn'")
    if operator_permutation_seed is not None and use_spectral:
        raise ValueError("operator permutation requires the spatial coordinate frame")
    if gcn_propagation_mode not in {"native", "pointwise"}:
        raise ValueError(f"unknown graph propagation mode: {gcn_propagation_mode}")
    if gcn_propagation_mode == "pointwise" and resolved_model != "gcn":
        raise ValueError("pointwise propagation requires model_kind='gcn'")
    if gcn_propagation_mode == "pointwise" and operator_permutation_seed is not None:
        raise ValueError("pointwise propagation cannot also request a permutation")

    dataset = spec.dataset(
        data_root=data_root,
        split=split,
        split_seed=split_seed,
        spectral=use_spectral,
    )
    signal_size = next(iter(dataset.sample_shape.values()))[0]
    model_width = spec.width_size if width_size is None else width_size
    model_depth = spec.depth if depth is None else depth
    if resolved_model == "gcn":
        if use_spectral:
            if dataset.spectral_eigenvalues is None:
                raise ValueError("spectral GCN requires Laplacian eigenvalues")
            propagation = dataset.spectral_eigenvalues
        else:
            propagation = np.asarray(dataset.laplacian())  # type: ignore[attr-defined]
            if operator_permutation_seed is not None:
                propagation, _permutation = permuted_operator(
                    propagation,
                    operator_permutation_seed,
                )
        if gcn_propagation_mode == "pointwise":
            propagation = np.zeros_like(propagation)
        model: GCNReadout | ResidualNN = GCNReadout(
            signal_size,
            signal_size,
            model_width,
            model_depth,
            propagation=jnp.asarray(propagation, dtype=jnp.float32),
            key=key,
            residual_scale=gcn_residual_scale,
        )
    elif resolved_model == "residual_nn":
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
    else:
        raise ValueError(f"unknown model kind: {resolved_model}")

    if spec.task == "empirical_to_empirical":
        return dataset, model, {"source": "x0"}
    if spec.task == "analytic_to_analytic":
        assert isinstance(dataset, OceanDataset)
        return dataset, model, {"source": None, "sampler": dataset.source_sampler}

    statistics_dataset = dataset
    if name == "traffic" and split != "train":
        statistics_dataset = spec.dataset(
            data_root=data_root,
            split="train",
            split_seed=split_seed,
            spectral=use_spectral,
        )
    target = np.asarray(statistics_dataset.as_array_dict()["x1"])
    sampler = make_diagonal_gaussian_sampler(
        jnp.asarray(target.mean(axis=0), dtype=jnp.float32),
        jnp.asarray(
            target.std(axis=0, ddof=1 if target.shape[0] > 1 else 0),
            dtype=jnp.float32,
        ),
    )
    return dataset, model, {"source": None, "sampler": sampler}


def make_experiment_geometry(
    name: ExperimentName,
    dataset: BaseDataset,
    *,
    kind: GeometryKind = "hodge",
    metric_alpha: float = 0.1,
    smooth_tau: float = 0.5,
) -> DriftGeometry:
    """Build the Euclidean or Hodge geometry for a registered experiment."""

    if kind == "euclidean":
        return EuclideanGeometry()
    eigenvalues = dataset.spectral_eigenvalues
    if eigenvalues is not None:
        return SpectralHodgeCochainGeometry(
            eigenvalues,
            metric_alpha=metric_alpha,
            smooth_tau=smooth_tau,
        )
    try:
        laplacian = dataset.laplacian()  # type: ignore[attr-defined]
    except AttributeError as error:
        rank = EXPERIMENTS[name].cochain_rank
        raise NotImplementedError(
            f"{name} has no dense rank-{rank} Laplacian; use its spectral frame"
        ) from error
    return HodgeCochainGeometry(
        laplacian,
        mass=dataset.laplacian_mass() if isinstance(dataset, TrafficDataset) else None,
        metric_alpha=metric_alpha,
        smooth_tau=smooth_tau,
    )
