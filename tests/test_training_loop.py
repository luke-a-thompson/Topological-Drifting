"""The canonical training loop and geometry invariants must remain explicit."""

from __future__ import annotations

from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
from cyreal.loader import DataLoader
from cyreal.sources import ArraySource
from cyreal.transforms import BatchTransform
from jax import Array

from topological_drifting.data import BrainDataset
from topological_drifting.data.datasets import IndependentArraySource
from topological_drifting.train import (
    EuclideanGeometry,
    HodgeCochainGeometry,
    SpectralHodgeCochainGeometry,
    compute_drift_field,
    drifting_loss,
    drifting_sample_loss,
    load_model,
    make_eval_loader,
    make_loader,
    make_residual_nn,
    train,
)


class BiasGenerator(eqx.Module):
    bias: Array

    def __init__(self, signal_size: int) -> None:
        self.bias = jnp.zeros((signal_size,), dtype=jnp.float32)

    def __call__(self, x: Array) -> Array:
        return jnp.broadcast_to(self.bias, x.shape)


class ScalarWeight(eqx.Module):
    weight: Array

    def __init__(self, value: float) -> None:
        self.weight = jnp.asarray(value, dtype=jnp.float32)

    def __call__(self, x: Array) -> Array:
        return x * self.weight


class IdentityGenerator(eqx.Module):
    def __call__(self, x: Array) -> Array:
        return x


def _one_value_loader() -> DataLoader:
    return DataLoader(
        [
            ArraySource(
                {"x1": jnp.zeros((1, 1), dtype=jnp.float32)}, ordering="sequential"
            ),
            BatchTransform(batch_size=1, drop_last=True),
        ]
    )


def test_jitted_loader_has_stable_shapes_and_eval_padding() -> None:
    loader = make_loader(BrainDataset(split="train"), batch_size=64)
    next_batch = jax.jit(loader.next)
    state = loader.init_state(jr.PRNGKey(0))
    batch, state, mask = next_batch(state)
    next_batch_value, _state, next_mask = next_batch(state)
    assert batch["x0"].shape == next_batch_value["x0"].shape == (64, 360)
    assert mask.shape == next_mask.shape == (64,)

    evaluation = make_eval_loader(BrainDataset(split="val"), batch_size=64)
    state = evaluation.init_state(jr.PRNGKey(0))
    valid = 0
    for _ in range(evaluation.steps_per_epoch):
        _batch, state, batch_mask = evaluation.next(state)
        valid += int(batch_mask.sum())
    assert valid == 95


def test_independent_array_source_uses_distinct_field_permutations() -> None:
    values = jnp.arange(128)
    source = IndependentArraySource({"x0": values, "x1": values})
    state = source.init_state(jr.PRNGKey(0))
    assert not np.array_equal(state[0].indices, state[1].indices)


def test_drifting_loss_uses_an_analytic_source_sampler() -> None:
    target = jnp.full((4, 3), 0.25, dtype=jnp.float32)

    def sampler(_key, n_samples, sample_shape, dtype):
        return jnp.full((n_samples, *sample_shape), 0.25, dtype=dtype)

    loss = eqx.filter_jit(
        partial(
            drifting_loss,
            geometry=EuclideanGeometry(),
            sampler=sampler,
            temp=1.0,
        )
    )(
        IdentityGenerator(),
        {"x1": target},
        jnp.ones((4,), dtype=bool),
        jr.PRNGKey(0),
    )
    assert np.isclose(float(loss), 0.0, atol=1e-7)


def test_drift_field_is_zero_at_equality_and_antisymmetric() -> None:
    query, positive, negative = jr.normal(jr.PRNGKey(1), (3, 12, 4))
    geometry = EuclideanGeometry()
    for normalization in ("y", "xy"):
        zero = compute_drift_field(
            query,
            positive,
            positive,
            geometry,
            kernel_normalization=normalization,
        )
        forward = compute_drift_field(
            query,
            positive,
            negative,
            geometry,
            kernel_normalization=normalization,
        )
        reverse = compute_drift_field(
            query,
            negative,
            positive,
            geometry,
            kernel_normalization=normalization,
        )
        assert np.allclose(zero, 0.0, atol=1e-7)
        assert np.allclose(forward, -reverse, atol=1e-6)


def test_stop_gradient_objective_descends_in_the_drift_direction() -> None:
    generated = jnp.zeros((8, 3), dtype=jnp.float32)
    positive = jnp.full((8, 3), 0.25, dtype=jnp.float32)

    def loss(samples):
        return jnp.mean(
            drifting_sample_loss(samples, positive, EuclideanGeometry(), temp=1.0)
        )

    gradient = jax.grad(loss)(generated)
    assert jnp.sum((-gradient) * (positive - generated)) > 0.0


def test_hodge_geometry_reduces_to_euclidean_at_zero_parameters() -> None:
    laplacian = jnp.asarray(
        [[1.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 1.0]],
        dtype=jnp.float32,
    )
    hodge = HodgeCochainGeometry(laplacian, metric_alpha=0.0, smooth_tau=0.0)
    euclidean = EuclideanGeometry()
    x, y = jr.normal(jr.PRNGKey(2), (2, 5, 3))
    assert np.allclose(hodge.distance(x, y), euclidean.distance(x, y), atol=1e-6)
    assert np.allclose(
        hodge.displacement(x, y), euclidean.displacement(x, y), atol=1e-6
    )
    assert np.allclose(
        hodge.paired_sq_distance(x, y), euclidean.paired_sq_distance(x, y), atol=1e-6
    )


def test_dense_and_spectral_hodge_geometries_agree() -> None:
    laplacian = jnp.asarray(
        [[1.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 1.0]],
        dtype=jnp.float32,
    )
    eigenvalues, basis = jnp.linalg.eigh(laplacian)
    dense = HodgeCochainGeometry(laplacian, metric_alpha=0.1, smooth_tau=0.5)
    spectral = SpectralHodgeCochainGeometry(
        eigenvalues, metric_alpha=0.1, smooth_tau=0.5
    )
    x, y = jr.normal(jr.PRNGKey(3), (2, 7, 3))
    x_spectral, y_spectral = x @ basis, y @ basis
    assert np.allclose(
        dense.distance(x, y), spectral.distance(x_spectral, y_spectral), atol=1e-5
    )
    assert np.allclose(
        dense.displacement(x, y),
        spectral.displacement(x_spectral, y_spectral) @ basis.T,
        atol=1e-5,
    )


def test_train_uses_injected_evaluation_and_endpoint_selection() -> None:
    loader = _one_value_loader()
    evaluations = []

    def loss_fn(model, _batch, _mask, _key):
        return jnp.square(model.weight)

    def evaluation_fn(model, _loader, _loss_fn, *, key):
        del key
        value = float(jnp.square(model.weight))
        evaluations.append(value)
        return value

    def selection_fn(model, _key):
        return abs(float(model.weight) - 1.0)

    best, final, _state, history = train(
        ScalarWeight(0.1),
        loader,
        loss_fn,
        optimizer=optax.sgd(2.0),
        key=jr.PRNGKey(0),
        epochs=2,
        val_loader=loader,
        test_loader=loader,
        selection_fn=selection_fn,
        evaluation_fn=evaluation_fn,
    )
    assert history["best_epoch"] == [1]
    assert np.isclose(float(best.weight), 0.9)
    assert np.isclose(float(final.weight), 0.9)
    assert len(evaluations) == 4


def test_train_persists_and_reloads_selected_checkpoint(tmp_path) -> None:
    loader = _one_value_loader()
    checkpoint = tmp_path / "best.eqx"

    def loss_fn(model, _batch, _mask, _key):
        return jnp.square(model.weight)

    best, final, _state, history = train(
        ScalarWeight(0.1),
        loader,
        loss_fn,
        optimizer=optax.sgd(2.0),
        key=jr.PRNGKey(0),
        epochs=2,
        val_loader=loader,
        test_loader=loader,
        checkpoint_path=checkpoint,
    )
    assert history["best_epoch"] == [0]
    assert np.isclose(float(best.weight), -0.3)
    assert np.isclose(float(final.weight), 0.9)
    assert np.isclose(float(load_model(checkpoint, ScalarWeight(0.0)).weight), -0.3)


def test_one_epoch_integration_on_the_real_brain_adapter() -> None:
    model = make_residual_nn(360, width_size=16, depth=1, key=jr.PRNGKey(0))
    train_loader = make_loader(BrainDataset(split="train"), batch_size=857)
    val_loader = make_eval_loader(BrainDataset(split="val"), batch_size=95)
    test_loader = make_eval_loader(BrainDataset(split="test"), batch_size=238)
    best, final, _state, history = train(
        model,
        train_loader,
        partial(drifting_loss, geometry=EuclideanGeometry(), temp=1.0, source="x0"),
        optimizer=optax.adam(1e-3),
        key=jr.PRNGKey(1),
        epochs=1,
        val_loader=val_loader,
        test_loader=test_loader,
    )
    assert isinstance(best, type(final))
    assert len(history["train"]) == 1
    assert np.isfinite(history["train"] + history["val"] + history["test"]).all()
