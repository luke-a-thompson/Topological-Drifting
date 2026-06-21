"""The canonical Cyreal training loop must run, jit, and optimize."""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax

from cyreal.loader import DataLoader
from cyreal.sources import ArraySource
from cyreal.transforms import BatchTransform

from topological_drifting.data import BrainDataset
from topological_drifting.train import (
    flow_matching_loss,
    load_model,
    make_eval_loader,
    make_loader,
    make_mlp,
    train,
)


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

    _model, _opt_state, history = train(
        model,
        loader,
        flow_matching_loss,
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


def test_train_optimizes_learnable_target() -> None:
    """On a constant-velocity target the loop must drive the loss to ~zero."""

    signal_size, n_samples = 16, 2048
    x0 = jr.normal(jr.PRNGKey(1), (n_samples, signal_size))
    shift = jr.normal(jr.PRNGKey(2), (signal_size,))
    x1 = x0 + shift  # velocity = shift, a learnable constant

    def synthetic_loader() -> DataLoader:
        return DataLoader(
            [
                ArraySource({"x0": x0, "x1": x1}, ordering="shuffle"),
                BatchTransform(batch_size=128, drop_last=True),
            ]
        )

    model_key, train_key = jr.split(jr.PRNGKey(0))
    model = make_mlp(signal_size, width_size=64, depth=2, key=model_key)

    _model, _opt_state, history = train(
        model,
        synthetic_loader(),
        flow_matching_loss,
        optimizer=optax.adam(1e-2),
        key=train_key,
        val_loader=synthetic_loader(),
        test_loader=synthetic_loader(),
        epochs=15,
    )

    train_hist = np.asarray(history["train"])
    assert np.mean(train_hist[-5:]) < 0.05 * np.mean(train_hist[:5])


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
        flow_matching_loss,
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
