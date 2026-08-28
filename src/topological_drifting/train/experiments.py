"""Minimal dataset/model pairings for experiment runs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import equinox as eqx
import jax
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
from topological_drifting.models import (
    FewStepDriftingRefiner,
    GCNReadout,
    HodgeDecomposedGCNReadout,
    ResidualMap,
    ResidualNN,
)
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
ModelKind = Literal[
    "residual_nn",
    "residual_map",
    "gcn",
    "hodge_decomposed_gcn",
    "few_step_refiner",
]
GeometryKind = Literal["euclidean", "hodge"]
DriftingMethod = Literal["topological_drifting", "euclidean_drifting"]

DRIFTING_METHODS: dict[DriftingMethod, GeometryKind] = {
    "topological_drifting": "hodge",
    "euclidean_drifting": "euclidean",
}
_METHOD_BY_GEOMETRY: dict[GeometryKind, DriftingMethod] = {
    geometry: method for method, geometry in DRIFTING_METHODS.items()
}


def method_for_geometry(geometry: GeometryKind) -> DriftingMethod:
    """Return the reported native method name for a geometry."""

    return _METHOD_BY_GEOMETRY[geometry]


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
    gcn_residual_scale: float = 0.1,
    few_step_steps: int = 4,
    few_step_kappa: float = 0.0,
    few_step_width_size: int | None = None,
    few_step_depth: int | None = None,
    few_step_control_mode: str = "shared",
    few_step_condition_on_base: bool = False,
    few_step_heat_schedule: str = "constant",
    few_step_velocity_scale: float = 1.0,
    few_step_freeze_base: bool = True,
) -> tuple[
    _BaseDataset,
    FewStepDriftingRefiner
    | GCNReadout
    | HodgeDecomposedGCNReadout
    | ResidualMap
    | ResidualNN,
    dict[str, Any],
]:
    spec = EXPERIMENTS[name]
    resolved_model = spec.model if model_kind is None else model_kind
    use_spectral = spec.paper_spectral if spectral is None else spectral
    if (
        spectral is None
        and name in ("brain", "earthquakes")
        and resolved_model in ("gcn", "few_step_refiner")
    ):
        # A spatial GCN should convolve over graph vertices. These tasks use a
        # full eigensystem, so retaining the standard frame changes neither
        # dimension nor endpoint protocol.
        use_spectral = False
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
    match resolved_model:
        case "few_step_refiner":
            if name != "brain":
                raise ValueError(
                    "few_step_refiner is currently a focused brain experiment."
                )
            if use_spectral:
                raise ValueError(
                    "few_step_refiner expects the saved spatial brain GCN frame."
                )
            operator = jnp.asarray(
                dataset.laplacian(spec.laplacian_kind), dtype=jnp.float32
            )
            base = GCNReadout(
                signal_size,
                signal_size,
                model_width,
                model_depth,
                propagation=operator,
                key=key,
                residual_scale=gcn_residual_scale,
            )
            model = FewStepDriftingRefiner(
                base,
                signal_size,
                (
                    model_width
                    if few_step_width_size is None
                    else few_step_width_size
                ),
                model_depth if few_step_depth is None else few_step_depth,
                operator,
                steps=few_step_steps,
                kappa=few_step_kappa,
                control_mode=few_step_control_mode,
                condition_on_base=few_step_condition_on_base,
                heat_schedule=few_step_heat_schedule,
                velocity_scale=few_step_velocity_scale,
                freeze_base=few_step_freeze_base,
                key=jax.random.fold_in(key, 2),
            )
        case "gcn":
            # Use the same Hodge operator as the drift geometry.
            # GraphConvolution learns independent degree-zero and degree-one
            # polynomial terms. In the paper frame that operator is diagonal;
            # otherwise it acts in node coordinates.
            if use_spectral:
                eigenvalues = dataset.spectral_eigenvalues
                if eigenvalues is None:
                    raise ValueError("spectral GCN requires Laplacian eigenvalues.")
                propagation = jnp.asarray(eigenvalues, dtype=jnp.float32)
            else:
                propagation = jnp.asarray(
                    dataset.laplacian(spec.laplacian_kind), dtype=jnp.float32
                )
            model = GCNReadout(
                signal_size,
                signal_size,
                model_width,
                model_depth,
                propagation=propagation,
                key=key,
                residual_scale=gcn_residual_scale,
            )
        case "hodge_decomposed_gcn":
            if not isinstance(dataset, OceanDataset):
                raise ValueError(
                    "hodge_decomposed_gcn currently requires the released ocean "
                    "gradient/curl spectral decomposition."
                )
            component_propagations = tuple(
                jnp.asarray(dataset.eigenpairs[f"{name}_vals"], dtype=jnp.float32)
                for name in ("grad", "curl", "harm")
                if dataset.eigenpairs[f"{name}_vals"].size > 0
            )
            model = HodgeDecomposedGCNReadout(
                component_propagations,
                model_width,
                model_depth,
                key=key,
                residual_scale=gcn_residual_scale,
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
        mass=(
            dataset.laplacian_mass(spec.laplacian_kind)
            if isinstance(dataset, TrafficDataset)
            else None
        ),
        metric_alpha=metric_alpha,
        smooth_tau=smooth_tau,
        coordinate_basis=getattr(dataset, "spectral_basis", None),
    )
