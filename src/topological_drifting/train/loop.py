"""Canonical Cyreal training/validation/test loops for topological drifting.

Follows the Cyreal producer/transform model: a dataset's ``make_source`` is
composed with a ``BatchTransform`` into a ``DataLoader``, then iterated with the
``jit(loader.next)`` convention (see ``cyreal.loader.DataLoader.next``). The loops
are loss-agnostic; pass any ``loss_fn(model, batch, mask, key) -> scalar``.

``train`` records per-epoch validation loss and serialises the selected model
to an Equinox artefact; ``load_model`` + ``evaluate`` run the final test on it.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
from cyreal.loader import DataLoader
from cyreal.transforms import BatchTransform
from jax import Array
from tqdm.auto import tqdm

from topological_drifting.data.datasets import BaseDataset, Ordering

Batch = dict[str, Array]
LossFn = Callable[[eqx.Module, Batch, Array, Array], Array]
SelectionFn = Callable[[eqx.Module, Array], float]
EvaluationFn = Callable[..., float]


def make_loader(
    dataset: BaseDataset,
    batch_size: int,
    *,
    ordering: Ordering = "shuffle",
    drop_last: bool = True,
    pad_last_batch: bool = False,
    independent_fields: bool = False,
) -> DataLoader:
    """Compose a dataset source with a batch transform into a Cyreal loader."""

    source = (
        dataset.make_source(ordering=ordering, independent_fields=True)
        if independent_fields
        else dataset.make_source(ordering=ordering)
    )
    return DataLoader(
        [
            source,
            BatchTransform(
                batch_size=batch_size,
                drop_last=drop_last,
                pad_last_batch=pad_last_batch,
            ),
        ]
    )


def make_eval_loader(dataset: BaseDataset, batch_size: int) -> DataLoader:
    """A deterministic loader that scores every sample exactly once.

    Uses sequential ordering and pads (rather than drops or wraps) the final
    batch, so the mask marks the padding and aggregation stays exact.
    """

    return make_loader(
        dataset,
        batch_size,
        ordering="sequential",
        drop_last=False,
        pad_last_batch=True,
    )


def save_model(path: str | Path, model: eqx.Module) -> None:
    """Serialise model leaves to an Equinox artefact."""

    eqx.tree_serialise_leaves(str(path), model)


def load_model(path: str | Path, like: eqx.Module) -> eqx.Module:
    """Load model leaves into a template with the same structure as ``like``."""

    return eqx.tree_deserialise_leaves(str(path), like)


def _run_epoch(
    loader: DataLoader,
    carry: Any,
    key: Array,
    body_fn: Callable[[Any, Batch, Array, Array], tuple[Any, Any]],
    *,
    progress_desc: str | None = None,
    progress_position: int = 0,
    progress_leave: bool = True,
) -> tuple[Any, list[Any]]:
    """Iterate one epoch with the ``jit(loader.next)`` convention.

    ``body_fn(carry, batch, mask, key) -> (carry, output)`` runs per batch; the
    threaded carry and the collected outputs are returned. Both training and
    evaluation share this loop, differing only in their body.
    """

    next_batch = jax.jit(loader.next)
    state = loader.init_state(key)
    outputs: list[Any] = []
    steps = range(loader.steps_per_epoch)
    if progress_desc is not None:
        steps = tqdm(
            steps,
            desc=progress_desc,
            position=progress_position,
            leave=progress_leave,
        )
    for _ in steps:
        batch, state, mask = next_batch(state)
        key, batch_key = jr.split(key)
        carry, output = body_fn(carry, batch, mask, batch_key)
        outputs.append(output)
    return carry, outputs


def evaluate(
    model: eqx.Module,
    loader: DataLoader,
    loss_fn: LossFn,
    *,
    key: Array,
) -> float:
    """Return the mask-weighted mean loss over one pass of ``loader``."""

    eval_loss = eqx.filter_jit(loss_fn)

    def body(carry: tuple[float, float], batch, mask, key):
        total, count = carry
        valid = float(jnp.sum(mask))
        total += float(eval_loss(model, batch, mask, key)) * valid
        return (total, count + valid), None

    (total, count), _ = _run_epoch(loader, (0.0, 0.0), key, body)
    return total / max(count, 1.0)


def train(
    model: eqx.Module,
    loader: DataLoader,
    loss_fn: LossFn,
    *,
    optimizer: optax.GradientTransformation,
    key: Array,
    val_loader: DataLoader,
    test_loader: DataLoader,
    epochs: int = 1,
    checkpoint_path: str | Path | None = None,
    selection_fn: SelectionFn | None = None,
    evaluation_fn: EvaluationFn = evaluate,
    progress: bool = False,
) -> tuple[eqx.Module, eqx.Module, Any, dict[str, list[float]]]:
    """Train over ``epochs`` using the canonical Cyreal loop.

    Each epoch runs a train epoch then a validation epoch (both via
    :func:`_run_epoch`). By default checkpoints minimize validation loss; pass
    ``selection_fn`` to minimize an endpoint metric instead. After training,
    the selected model and final-epoch model are scored once on ``test_loader``.

    Returns the best-val model, final-epoch model, final optimizer state, and a
    history dict with per-step and epoch-mean train losses plus validation/test
    losses and checkpoint-selection scores.
    """

    opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))

    @eqx.filter_jit
    def step(model, opt_state, batch, mask, key):
        loss, grads = eqx.filter_value_and_grad(loss_fn)(model, batch, mask, key)
        updates, opt_state = optimizer.update(grads, opt_state, model)
        return eqx.apply_updates(model, updates), opt_state, loss

    def body(carry, batch, mask, key):
        model, opt_state = carry
        model, opt_state, loss = step(model, opt_state, batch, mask, key)
        return (model, opt_state), float(loss)

    history: dict[str, list[float]] = {
        "train": [],
        "train_epoch": [],
        "val": [],
        "selection": [],
        "test": [],
        "test_final": [],
        "best_epoch": [],
    }
    best_score = math.inf
    best_epoch = -1
    best_model = model
    epoch_steps = range(epochs)
    if progress:
        epoch_steps = tqdm(epoch_steps, desc="epochs", position=0)
    for epoch in epoch_steps:
        key, epoch_key, val_key, selection_key = jr.split(key, 4)
        (model, opt_state), losses = _run_epoch(
            loader,
            (model, opt_state),
            epoch_key,
            body,
            progress_desc="batches" if progress else None,
            progress_position=1,
            progress_leave=False,
        )
        history["train"].extend(losses)
        train_epoch_loss = float(sum(losses) / max(len(losses), 1))
        history["train_epoch"].append(train_epoch_loss)

        val_loss = evaluation_fn(model, val_loader, loss_fn, key=val_key)
        history["val"].append(val_loss)
        selection_score = (
            val_loss if selection_fn is None else selection_fn(model, selection_key)
        )
        history["selection"].append(selection_score)
        if progress:
            epoch_steps.set_postfix(
                train=train_epoch_loss, val=val_loss, select=selection_score
            )
        if selection_score < best_score:
            best_score = selection_score
            best_epoch = epoch
            best_model = model
            if checkpoint_path is not None:
                save_model(checkpoint_path, model)

    final_model = model
    if checkpoint_path is not None:
        best_model = load_model(checkpoint_path, final_model)
    key, test_key = jr.split(key)
    history["test"].append(
        evaluation_fn(best_model, test_loader, loss_fn, key=test_key)
    )
    history["test_final"].append(
        evaluation_fn(final_model, test_loader, loss_fn, key=test_key)
    )
    history["best_epoch"].append(best_epoch)
    return best_model, final_model, opt_state, history
