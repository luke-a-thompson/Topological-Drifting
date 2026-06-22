"""The canonical Cyreal training loop must run and jit with drifting losses."""

from __future__ import annotations

from functools import partial

import equinox as eqx
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
from jax import Array

from cyreal.loader import DataLoader
from cyreal.sources import ArraySource
from cyreal.transforms import BatchTransform

from topological_drifting.data import BrainDataset
from topological_drifting.train import (
    EuclideanGeometry,
    drifting_loss,
    drifting_sample_loss,
    load_model,
    make_eval_loader,
    make_loader,
    make_mlp,
    train,
)


class BiasGenerator(eqx.Module):
    """Tiny generator used to test optimizer plumbing."""

    bias: Array

    def __init__(self, signal_size: int):
        self.bias = jnp.zeros((signal_size,), dtype=jnp.float32)

    def __call__(self, x: Array) -> Array:
        return jnp.broadcast_to(self.bias, x.shape)


def test_jit_loader_next_yields_stable_batches() -> None:
    loader = make_loader(BrainDataset(), batch_size=64)
    next_batch = jax.jit(loader.next)
    state = loader.init_state(jr.PRNGKey(0))

    batch, state, mask = next_batch(state)
    assert set(batch) == {"x0", "x1"}
    assert batch["x0"].shape == (64, 360)
    assert mask.shape == (64,)

    # Stable bound method => identical shapes (no recompile) on the next call.
    batch2, _state, _mask = next_batch(state)
    assert batch2["x0"].shape == (64, 360)


def test_train_runs_on_real_dataset() -> None:
    model_key, train_key = jr.split(jr.PRNGKey(0))
    loader = make_loader(BrainDataset(split="train"), batch_size=64)
    val_loader = make_eval_loader(BrainDataset(split="val"), batch_size=64)
    test_loader = make_eval_loader(BrainDataset(split="test"), batch_size=64)
    model = make_mlp(360, width_size=64, depth=2, key=model_key)
    loss_fn = partial(drifting_loss, geometry=EuclideanGeometry(), temp=1.0)

    _model, _opt_state, history = train(
        model,
        loader,
        loss_fn,
        optimizer=optax.adam(1e-3),
        key=train_key,
        val_loader=val_loader,
        test_loader=test_loader,
        epochs=2,
    )

    assert len(history["train"]) == 2 * loader.steps_per_epoch
    assert np.isfinite(history["train"]).all()
    assert len(history["val"]) == 2
    assert len(history["test"]) == 1 and np.isfinite(history["test"][0])


def test_drifting_loss_gradient_moves_samples_toward_positive_set() -> None:
    """The stop-gradient objective should descend in the computed drift direction."""

    gen = jnp.zeros((8, 3), dtype=jnp.float32)
    pos = jnp.ones((8, 3), dtype=jnp.float32) * 0.25
    geometry = EuclideanGeometry()

    def loss(samples):
        return jnp.mean(drifting_sample_loss(samples, pos, geometry, temp=1.0))

    grad = jax.grad(loss)(gen)
    drift = -0.5 * grad
    assert jnp.sum(drift * (pos - gen)) > 0.0


def test_train_optimizes_bias_generator_with_drifting_loss() -> None:
    signal_size, n_samples = 4, 512
    target = jnp.ones((n_samples, signal_size), dtype=jnp.float32) * 0.25

    def synthetic_loader() -> DataLoader:
        return DataLoader(
            [
                ArraySource({"x1": target}, ordering="shuffle"),
                BatchTransform(batch_size=128, drop_last=True),
            ]
        )

    model = BiasGenerator(signal_size)
    loss_fn = partial(drifting_loss, geometry=EuclideanGeometry(), temp=1.0)
    initial_distance = float(jnp.linalg.norm(model.bias - target[0]))

    model, _opt_state, _history = train(
        model,
        synthetic_loader(),
        loss_fn,
        optimizer=optax.adam(5e-2),
        key=jr.PRNGKey(0),
        val_loader=synthetic_loader(),
        test_loader=synthetic_loader(),
        epochs=20,
    )

    final_distance = float(jnp.linalg.norm(model.bias - target[0]))
    assert final_distance < initial_distance


def test_split_partitions_full_dataset() -> None:
    full = len(BrainDataset())
    parts = sum(len(BrainDataset(split=s)) for s in ("train", "val", "test"))
    assert parts == full


def test_train_val_test_with_eqx_checkpoint(tmp_path) -> None:
    model_key, train_key, test_key = jr.split(jr.PRNGKey(0), 3)
    config = dict(width_size=64, depth=2)

    train_loader = make_loader(BrainDataset(split="train"), batch_size=64)
    val_loader = make_eval_loader(BrainDataset(split="val"), batch_size=64)
    test_loader = make_eval_loader(BrainDataset(split="test"), batch_size=64)

    model = make_mlp(360, key=model_key, **config)
    checkpoint = tmp_path / "best.eqx"

    best_model, _opt_state, history = train(
        model,
        train_loader,
        partial(drifting_loss, geometry=EuclideanGeometry(), temp=1.0),
        optimizer=optax.adam(1e-3),
        key=train_key,
        epochs=3,
        val_loader=val_loader,
        test_loader=test_loader,
        checkpoint_path=checkpoint,
    )

    assert len(history["val"]) == 3
    assert len(history["test"]) == 1 and np.isfinite(history["test"][0])
    assert checkpoint.exists()  # a best-val model was serialised

    # train returns the loaded lowest-val artefact, not the final-epoch model.
    reloaded = load_model(checkpoint, make_mlp(360, key=model_key, **config))
    assert np.array_equal(best_model.output_layer.weight, reloaded.output_layer.weight)
