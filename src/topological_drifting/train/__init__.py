"""Experiment helpers for topological drifting."""

from topological_drifting.train.factory import make_residual_nn
from topological_drifting.train.drift_geometries import (
    EuclideanGeometry,
    HodgeCochainGeometry,
    LowRankHodgeCochainGeometry,
    SpectralHodgeCochainGeometry,
    make_diagonal_gaussian_sampler,
    make_heat_gaussian_sampler,
)
from topological_drifting.train.evaluation import (
    endpoint_wasserstein,
    evaluate_endpoint_wasserstein,
    evaluate_single_cell_phate_wasserstein,
    sinkhorn_wasserstein,
)
from topological_drifting.train.experiments import (
    DRIFTING_METHODS,
    EXPERIMENTS,
    DriftingMethod,
    ExperimentName,
    ExperimentSpec,
    GeometryKind,
    ModelKind,
    TaskKind,
    make_experiment_geometry,
    method_for_geometry,
    resolve_experiment,
)
from topological_drifting.train.loop import (
    evaluate,
    load_model,
    make_eval_loader,
    make_loader,
    save_model,
    train,
)
from topological_drifting.train.loss import (
    componentwise_drifting_loss,
    compute_drift_field,
    drifting_loss,
    drifting_sample_loss,
    generate,
    trajectory_drifting_loss,
)

__all__ = [
    "make_residual_nn",
    "EuclideanGeometry",
    "HodgeCochainGeometry",
    "LowRankHodgeCochainGeometry",
    "SpectralHodgeCochainGeometry",
    "make_diagonal_gaussian_sampler",
    "make_heat_gaussian_sampler",
    "ExperimentName",
    "DriftingMethod",
    "TaskKind",
    "ModelKind",
    "ExperimentSpec",
    "EXPERIMENTS",
    "DRIFTING_METHODS",
    "GeometryKind",
    "make_experiment_geometry",
    "method_for_geometry",
    "resolve_experiment",
    "make_loader",
    "make_eval_loader",
    "train",
    "evaluate",
    "save_model",
    "load_model",
    "compute_drift_field",
    "componentwise_drifting_loss",
    "drifting_loss",
    "drifting_sample_loss",
    "generate",
    "trajectory_drifting_loss",
    "sinkhorn_wasserstein",
    "endpoint_wasserstein",
    "evaluate_endpoint_wasserstein",
    "evaluate_single_cell_phate_wasserstein",
]
