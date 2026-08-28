"""Experiment registry keeps dataset/model pairing explicit."""

from __future__ import annotations

from typing import get_args

import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from topological_drifting.data import (
    BrainDataset,
    EarthquakesDataset,
    OceanDataset,
    SingleCellDataset,
    TrafficDataset,
)
from topological_drifting.models import (
    FewStepDriftingRefiner,
    GCNReadout,
    HodgeDecomposedGCNReadout,
    ResidualMap,
    ResidualNN,
)
from topological_drifting.topology import symmetric_laplacian
from topological_drifting.train.experiments import (
    EXPERIMENTS,
    ModelKind,
    make_experiment_geometry,
    resolve_experiment,
)
from topological_drifting.train.drift_geometries import (
    EuclideanGeometry,
    HodgeCochainGeometry,
    SpectralHodgeCochainGeometry,
)
from topological_drifting.cli.inference_time import build_parser as build_inference_parser
from topological_drifting.cli.train import build_parser as build_train_parser


def test_registry_pairs_tasks_with_literal_model_kind() -> None:
    assert set(get_args(ModelKind)) == {
        "residual_nn",
        "residual_map",
        "gcn",
        "hodge_decomposed_gcn",
        "few_step_refiner",
    }
    assert {name: spec.task for name, spec in EXPERIMENTS.items()} == {
        "brain": "empirical_to_empirical",
        "earthquakes": "analytic_to_empirical",
        "ocean": "analytic_to_analytic",
        "single_cell": "empirical_to_empirical",
        "traffic": "analytic_to_empirical",
    }
    assert {name: spec.model for name, spec in EXPERIMENTS.items()} == {
        "brain": "residual_nn",
        "earthquakes": "residual_nn",
        "ocean": "residual_nn",
        "single_cell": "residual_nn",
        "traffic": "residual_nn",
    }


def test_resolve_matching_experiment() -> None:
    dataset, model, loss_kwargs = resolve_experiment(
        "brain", key=jr.PRNGKey(0), split="train"
    )

    shape = next(iter(dataset.sample_shape.values()))
    assert set(dataset.sample_shape) == {"x0", "x1"}
    assert isinstance(model, ResidualNN)
    assert model(jnp.zeros(shape, dtype=jnp.float32)).shape == shape
    assert loss_kwargs == {"source": "x0"}


def test_resolve_brain_few_step_refiner() -> None:
    dataset, model, loss_kwargs = resolve_experiment(
        "brain",
        key=jr.PRNGKey(0),
        split="train",
        model_kind="few_step_refiner",
        few_step_steps=3,
        few_step_kappa=0.5,
        few_step_width_size=8,
        few_step_depth=2,
        few_step_control_mode="untied",
        few_step_condition_on_base=True,
        few_step_heat_schedule="frontloaded",
    )

    assert dataset.spectral_basis is None
    assert isinstance(model, FewStepDriftingRefiner)
    assert model.steps == 3
    assert model.kappa == 0.5
    assert model.control_mode == "untied"
    assert model.condition_on_base
    assert model.heat_schedule == "frontloaded"
    assert loss_kwargs == {"source": "x0"}


def test_brain_spectral_dataset_round_trips_to_standard_frame() -> None:
    standard = BrainDataset(split="train")
    spectral = BrainDataset(split="train", spectral=True)

    standard_x0 = np.asarray(standard.as_array_dict()["x0"][:4])
    spectral_x0 = np.asarray(spectral.as_array_dict()["x0"][:4])

    assert not np.allclose(standard_x0, spectral_x0)
    assert np.allclose(spectral.inverse_transform(spectral_x0), standard_x0)


def test_traffic_weighted_spectral_dataset_round_trips_to_standard_frame() -> None:
    standard = TrafficDataset(split="test")
    spectral = TrafficDataset(
        split="test",
        spectral=True,
        laplacian_kind="hodge_norm",
    )

    standard_x1 = np.asarray(standard.as_array_dict()["x1"][:4])
    spectral_x1 = np.asarray(spectral.as_array_dict()["x1"][:4])
    mass = spectral.laplacian_mass("hodge_norm")

    assert np.allclose(
        spectral.inverse_transform(spectral_x1),
        standard_x1,
        rtol=1e-5,
        atol=1e-5,
    )
    assert np.allclose(
        np.sum(np.square(spectral_x1), axis=1),
        np.sum(np.square(standard_x1) * mass, axis=1),
        rtol=1e-5,
        atol=1e-5,
    )


def test_split_seed_controls_reproducible_partitions() -> None:
    first = BrainDataset(split="train", split_seed=3).as_array_dict()["x0"]
    repeated = BrainDataset(split="train", split_seed=3).as_array_dict()["x0"]
    different = BrainDataset(split="train", split_seed=4).as_array_dict()["x0"]

    assert np.array_equal(first, repeated)
    assert not np.array_equal(first, different)


def test_resolve_generation_experiment() -> None:
    dataset, model, loss_kwargs = resolve_experiment(
        "earthquakes", key=jr.PRNGKey(1), split="train"
    )

    shape = next(iter(dataset.sample_shape.values()))
    assert set(dataset.sample_shape) == {"x1"}
    assert isinstance(model, ResidualNN)
    assert model(jnp.zeros(shape, dtype=jnp.float32)).shape == shape
    assert loss_kwargs["source"] is None
    samples = loss_kwargs["sampler"](
        jr.PRNGKey(2), 3, shape, jnp.float32
    )
    assert samples.shape == (3, *shape)


def test_brain_residual_nn_supports_spectral_frame() -> None:
    dataset, model, loss_kwargs = resolve_experiment(
        "brain", key=jr.PRNGKey(0), split="train", spectral=True
    )

    shape = next(iter(dataset.sample_shape.values()))
    assert isinstance(model, ResidualNN)
    assert model(jnp.zeros(shape, dtype=jnp.float32)).shape == shape
    assert loss_kwargs == {"source": "x0"}


def test_brain_gcn_supports_spectral_frame() -> None:
    dataset, model, loss_kwargs = resolve_experiment(
        "brain",
        key=jr.PRNGKey(0),
        split="train",
        spectral=True,
        model_kind="gcn",
        width_size=4,
        depth=1,
    )

    shape = next(iter(dataset.sample_shape.values()))
    assert isinstance(model, GCNReadout)
    assert model(jnp.zeros(shape, dtype=jnp.float32)).shape == shape
    assert loss_kwargs == {"source": "x0"}


def test_ocean_hodge_decomposed_gcn_uses_released_components() -> None:
    dataset, model, loss_kwargs = resolve_experiment(
        "ocean",
        key=jr.PRNGKey(0),
        split="train",
        model_kind="hodge_decomposed_gcn",
        width_size=16,
        depth=1,
    )

    assert isinstance(model, HodgeDecomposedGCNReadout)
    assert model.component_sizes == (94, 406)
    assert model(jnp.zeros(500, dtype=jnp.float32)).shape == (500,)
    assert dataset.spectral_eigenvalues is not None
    assert loss_kwargs["source"] is None
    assert callable(loss_kwargs["sampler"])


def test_hodge_decomposed_gcn_rejects_dataset_without_component_basis() -> None:
    with pytest.raises(ValueError, match="requires the released ocean"):
        resolve_experiment(
            "brain",
            key=jr.PRNGKey(0),
            split="train",
            model_kind="hodge_decomposed_gcn",
            width_size=4,
            depth=1,
        )


@pytest.mark.parametrize("name", ("brain", "earthquakes"))
def test_full_rank_gcn_defaults_to_spatial_graph_frame(name: str) -> None:
    dataset, model, loss_kwargs = resolve_experiment(
        name,
        key=jr.PRNGKey(0),
        split="train",
        model_kind="gcn",
        width_size=4,
        depth=1,
    )

    shape = next(iter(dataset.sample_shape.values()))
    assert isinstance(model, GCNReadout)
    assert dataset.spectral_basis is None
    assert model.graph.layers[0].propagation.ndim == 2
    assert model(jnp.zeros(shape, dtype=jnp.float32)).shape == shape
    if name == "brain":
        assert loss_kwargs == {"source": "x0"}
    else:
        assert loss_kwargs["source"] is None
        assert callable(loss_kwargs["sampler"])


def test_resolve_residual_map_override() -> None:
    dataset, model, loss_kwargs = resolve_experiment(
        "brain", key=jr.PRNGKey(0), split="train", model_kind="residual_map"
    )

    shape = next(iter(dataset.sample_shape.values()))
    assert isinstance(model, ResidualMap)
    assert model(jnp.zeros(shape, dtype=jnp.float32)).shape == shape
    assert loss_kwargs == {"source": "x0"}


def test_train_cli_accepts_all_registered_experiments() -> None:
    parser = build_train_parser()

    for name in EXPERIMENTS:
        args = parser.parse_args([name])
        assert args.experiment == name
        assert args.geometry == "hodge"
        assert args.lr == 5e-4
        assert args.gcn_residual_scale == 0.1
        assert args.metric_samples is None
        assert args.metric_repeats is None
        assert args.metric_p2_scaling == 0.9
        assert args.metric_device == "auto"
        assert args.temps == (0.02, 0.05, 0.2)
        assert args.kernel_normalization == "xy"
        assert args.normalize_distances
        assert args.normalize_drift

    args = parser.parse_args(["brain", "--spectral"])
    assert args.spectral

    args = parser.parse_args(["brain", "--temps", "0.5,1.0,2.0"])
    assert args.temps == (0.5, 1.0, 2.0)


def test_inference_time_cli_defaults_to_isolated_forward_timer() -> None:
    parser = build_inference_parser()

    args = parser.parse_args(["brain"])
    assert args.experiment == "brain"
    assert args.batch_size == 512
    assert args.runs == 50
    assert args.warmup == 5
    assert args.split == "test"


def test_make_experiment_geometry_builds_brain_hodge_geometry() -> None:
    dataset = BrainDataset(split="train")
    geometry = make_experiment_geometry(
        "brain", dataset, kind="hodge", metric_alpha=0.1, smooth_tau=0.5
    )

    assert isinstance(geometry, HodgeCochainGeometry)
    assert geometry.cells == 360


def test_make_experiment_geometry_supports_euclidean_fallback() -> None:
    dataset = BrainDataset(split="train")
    geometry = make_experiment_geometry("brain", dataset, kind="euclidean")

    assert isinstance(geometry, EuclideanGeometry)


def test_traffic_ambient_geometry_uses_normalized_hodge_mass() -> None:
    dataset = TrafficDataset(split="train", spectral=False)
    geometry = make_experiment_geometry("traffic", dataset)
    laplacian = dataset.laplacian("hodge_norm")
    mass = dataset.laplacian_mass("hodge_norm")
    expected_metric = np.diag(mass) + 0.1 * mass[:, None] * laplacian

    assert isinstance(geometry, HodgeCochainGeometry)
    assert np.allclose(geometry.cell_metric, expected_metric, atol=1e-6)
    assert np.allclose(
        mass[:, None] * np.asarray(geometry.smoother),
        np.asarray(geometry.smoother).T * mass[None, :],
        atol=1e-6,
    )


def test_paper_frame_is_default_for_every_registered_experiment() -> None:
    expected_shapes = {
        "brain": 360,
        "earthquakes": 576,
        "traffic": 340,
        "single_cell": 256,
        "ocean": 500,
    }
    for name, expected_size in expected_shapes.items():
        dataset, _model, _kwargs = resolve_experiment(
            name, key=jr.PRNGKey(0), split="test", width_size=4, depth=1
        )
        assert dataset.spectral_basis is not None
        assert next(iter(dataset.sample_shape.values())) == (expected_size,)
        assert isinstance(make_experiment_geometry(name, dataset), SpectralHodgeCochainGeometry)


def test_single_cell_uses_target_scale_output_initialization() -> None:
    key = jr.PRNGKey(0)
    dataset, model, _kwargs = resolve_experiment(
        "single_cell", key=key, split="train"
    )
    unscaled = ResidualNN(256, 256, 256, 3, key=key)

    assert dataset.sample_shape["x1"] == (256,)
    assert np.allclose(
        model.output_layer.weight,
        unscaled.output_layer.weight * 0.03,
    )
    assert np.allclose(
        model.output_layer.bias,
        unscaled.output_layer.bias * 0.03,
    )


def test_tfm_dataset_split_protocols() -> None:
    assert [len(TrafficDataset(split=split)) for split in ("train", "val", "test")] == [
        12235,
        1359,
        3398,
    ]
    assert [len(EarthquakesDataset(split=split)) for split in ("train", "val", "test")] == [
        28,
        28,
        28,
    ]
    assert [len(SingleCellDataset(split=split)) for split in ("train", "val", "test")] == [
        1,
        1,
        1,
    ]
    assert [len(OceanDataset(split=split)) for split in ("val", "test")] == [512, 512]


def test_traffic_paper_frame_uses_shipped_normalized_hodge_operator() -> None:
    dataset, _model, _kwargs = resolve_experiment(
        "traffic", key=jr.PRNGKey(0), split="test", width_size=4, depth=1
    )
    laplacian = TrafficDataset().laplacian("hodge_norm")
    mass = TrafficDataset().laplacian_mass("hodge_norm")
    expected = np.linalg.eigvalsh(symmetric_laplacian(laplacian, mass))
    expected = np.maximum(expected, 0.0)
    assert np.allclose(dataset.spectral_eigenvalues, expected, atol=1e-6)
