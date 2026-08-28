"""The registry and data adapters must encode only the paper experiments."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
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
    split_indices,
)
from topological_drifting.models import GCNReadout, ResidualNN
from topological_drifting.train import (
    EuclideanGeometry,
    HodgeCochainGeometry,
    SpectralHodgeCochainGeometry,
)
from topological_drifting.train.experiments import (
    EXPERIMENTS,
    ModelKind,
    graph_operator_metadata,
    make_experiment_geometry,
    operator_sha256,
    permuted_operator,
    resolve_experiment,
)

ROOT = Path(__file__).resolve().parents[1]


def test_registry_is_exactly_the_five_paper_tasks() -> None:
    assert tuple(EXPERIMENTS) == (
        "brain",
        "earthquakes",
        "single_cell",
        "traffic",
        "ocean",
    )
    assert set(get_args(ModelKind)) == {"residual_nn", "gcn"}
    assert {name: spec.cochain_rank for name, spec in EXPERIMENTS.items()} == {
        "brain": 0,
        "earthquakes": 0,
        "single_cell": 0,
        "traffic": 1,
        "ocean": 1,
    }


def test_brain_partition_matches_the_versioned_manifest() -> None:
    manifest = json.loads((ROOT / "paper/splits/brain-v1.json").read_text())
    observed = {}
    for split in ("train", "val", "test"):
        dataset = BrainDataset(split=split, split_seed=manifest["seed"])
        observed[split] = dataset.split_metadata
        assert len(dataset) == manifest["splits"][split]["count"]
        assert (
            dataset.split_metadata["indices_sha256"]
            == manifest["splits"][split]["indices_sha256"]
        )
    assert sum(item["count"] for item in observed.values()) == manifest["num_samples"]


def test_portable_split_is_disjoint_complete_and_seeded() -> None:
    partitions = [
        split_indices(101, split, train_fraction=0.72, val_fraction=0.08, seed=7)
        for split in ("train", "val", "test")
    ]
    assert len(np.unique(np.concatenate(partitions))) == 101
    assert not set(partitions[0]).intersection(partitions[1])
    assert np.array_equal(
        partitions[0],
        split_indices(101, "train", train_fraction=0.72, val_fraction=0.08, seed=7),
    )
    assert not np.array_equal(
        partitions[0],
        split_indices(101, "train", train_fraction=0.72, val_fraction=0.08, seed=8),
    )


@pytest.mark.parametrize(
    ("dataset_type", "expected_shape", "expected_protocol"),
    [
        (BrainDataset, (360,), None),
        (EarthquakesDataset, (576,), "reuse_all_samples"),
        (TrafficDataset, (340,), None),
        (SingleCellDataset, (256,), "reuse_endpoint_pair"),
        (OceanDataset, (500,), "independent_analytic_draws"),
    ],
)
def test_dataset_frames_match_the_paper(
    dataset_type, expected_shape: tuple[int, ...], expected_protocol: str | None
) -> None:
    dataset = dataset_type(split="test", spectral=True)
    assert set(dataset.sample_shape.values()) == {expected_shape}
    assert dataset.spectral_eigenvalues is not None
    assert dataset.spectral_basis is not None
    if expected_protocol is not None:
        assert dataset.split_metadata["protocol"] == expected_protocol


@pytest.mark.parametrize("dataset_type", [BrainDataset, TrafficDataset])
def test_full_rank_spectral_roundtrip(dataset_type) -> None:
    spatial = dataset_type(split="test", spectral=False)
    spectral = dataset_type(split="test", spectral=True)
    field_name = next(iter(spatial.as_array_dict()))
    original = np.asarray(spatial.as_array_dict()[field_name][:3])
    encoded = np.asarray(spectral.as_array_dict()[field_name][:3])
    assert np.allclose(
        spectral.inverse_transform(encoded), original, rtol=2e-4, atol=2e-4
    )


def test_operator_permutation_is_deterministic_and_spectrum_preserving() -> None:
    operator = np.asarray([[2.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 1.0]])
    first, permutation = permuted_operator(operator, 19)
    second, second_permutation = permuted_operator(operator, 19)
    other, _ = permuted_operator(operator, 21)
    assert np.array_equal(first, second)
    assert np.array_equal(permutation, second_permutation)
    assert not np.array_equal(first, other)
    assert np.allclose(np.linalg.eigvalsh(first), np.linalg.eigvalsh(operator))
    assert operator_sha256(first) == operator_sha256(second)
    assert operator_sha256(operator.astype(">f8")) == operator_sha256(operator)


def test_graph_operator_metadata_distinguishes_native_permuted_and_off() -> None:
    dataset = EarthquakesDataset(spectral=False)
    native = graph_operator_metadata(dataset, permutation_seed=None, residual_scale=0.1)
    permuted = graph_operator_metadata(
        dataset, permutation_seed=10_000, residual_scale=0.1
    )
    graph_off = graph_operator_metadata(
        dataset, permutation_seed=None, residual_scale=0.0
    )
    pointwise = graph_operator_metadata(
        dataset,
        permutation_seed=None,
        residual_scale=0.1,
        propagation_mode="pointwise",
    )
    assert (
        native["mode"] == "native"
        and native["applied_sha256"] == native["native_sha256"]
    )
    assert (
        permuted["mode"] == "permuted"
        and permuted["applied_sha256"] != permuted["native_sha256"]
    )
    assert len(permuted["permutation_sha256"]) == hashlib.sha256().digest_size * 2
    assert graph_off["mode"] == "off" and graph_off["residual_scale"] == 0.0
    assert pointwise["mode"] == "pointwise"
    assert pointwise["applied_sha256"] != pointwise["native_sha256"]
    with pytest.raises(ValueError, match="graph-off"):
        graph_operator_metadata(dataset, permutation_seed=1, residual_scale=0.0)
    with pytest.raises(ValueError, match="pointwise"):
        graph_operator_metadata(
            dataset,
            permutation_seed=1,
            residual_scale=0.1,
            propagation_mode="pointwise",
        )


def test_resolve_experiment_selects_only_mlp_or_gcn() -> None:
    dataset, mlp, source = resolve_experiment(
        "brain", key=jr.PRNGKey(0), split="train", width_size=8, depth=1
    )
    assert isinstance(dataset, BrainDataset)
    assert isinstance(mlp, ResidualNN)
    assert source == {"source": "x0"}
    graph_dataset, gcn, _ = resolve_experiment(
        "earthquakes",
        key=jr.PRNGKey(0),
        split="train",
        width_size=8,
        depth=1,
        model_kind="gcn",
        spectral=False,
        operator_permutation_seed=10_000,
    )
    assert isinstance(graph_dataset, EarthquakesDataset)
    assert isinstance(gcn, GCNReadout)
    with pytest.raises(ValueError, match="requires model_kind"):
        resolve_experiment(
            "earthquakes",
            key=jr.PRNGKey(0),
            model_kind="residual_nn",
            operator_permutation_seed=1,
        )


def test_experiment_geometries_follow_the_active_frame() -> None:
    spatial = BrainDataset(split="train", spectral=False)
    spectral = BrainDataset(split="train", spectral=True)
    assert isinstance(
        make_experiment_geometry("brain", spatial, kind="euclidean"), EuclideanGeometry
    )
    assert isinstance(
        make_experiment_geometry("brain", spatial, kind="hodge"), HodgeCochainGeometry
    )
    geometry = make_experiment_geometry("brain", spectral, kind="hodge")
    assert isinstance(geometry, SpectralHodgeCochainGeometry)
    assert geometry.metric.shape == (360,)


def test_analytic_source_sampler_has_the_requested_shape() -> None:
    _dataset, _model, loss_kwargs = resolve_experiment(
        "earthquakes", key=jr.PRNGKey(0), split="train", width_size=8, depth=1
    )
    samples = loss_kwargs["sampler"](jr.PRNGKey(1), 4, (576,), jnp.float32)
    assert samples.shape == (4, 576)
    assert np.isfinite(samples).all()
