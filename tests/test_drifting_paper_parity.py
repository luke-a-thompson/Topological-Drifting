"""Parity checks against the released Drifting Models JAX loss."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array

from topological_drifting.train import (
    EuclideanGeometry,
    HodgeCochainGeometry,
    drifting_sample_loss,
)


def _cdist(x: Array, y: Array) -> Array:
    xydot = jnp.einsum("nd,md->nm", x, y)
    xnorms = jnp.einsum("nd,nd->n", x, x)
    ynorms = jnp.einsum("md,md->m", y, y)
    sq_dist = xnorms[:, None] + ynorms[None, :] - 2.0 * xydot
    return jnp.sqrt(jnp.clip(sq_dist, min=1e-8))


def _released_jax_loss(
    gen: Array,
    pos: Array,
    temperatures: tuple[float, ...],
) -> Array:
    """Small independent transcription of lambertae/drifting/drift_loss.py."""

    sample_count, feature_size = gen.shape
    old_gen = jax.lax.stop_gradient(gen.astype(jnp.float32))
    pos = pos.astype(jnp.float32)
    targets = jnp.concatenate([old_gen, pos], axis=0)

    dist = _cdist(old_gen, targets)
    scale = jnp.mean(dist)
    scale_inputs = jnp.clip(scale / jnp.sqrt(feature_size), min=1e-3)
    old_gen_scaled = old_gen / scale_inputs
    targets_scaled = targets / scale_inputs
    dist_normed = dist / jnp.clip(scale, min=1e-3)
    self_mask = jnp.pad(
        jnp.eye(sample_count, dtype=jnp.float32),
        ((0, 0), (0, pos.shape[0])),
    )
    dist_normed = dist_normed + 100.0 * self_mask

    force = jnp.zeros_like(old_gen_scaled)
    for temperature in temperatures:
        logits = -dist_normed / temperature
        affinity = jnp.sqrt(
            jnp.clip(
                jax.nn.softmax(logits, axis=1)
                * jax.nn.softmax(logits, axis=0),
                min=1e-6,
            )
        )
        affinity_neg = affinity[:, :sample_count]
        affinity_pos = affinity[:, sample_count:]
        coeff_neg = -affinity_neg * jnp.sum(
            affinity_pos, axis=-1, keepdims=True
        )
        coeff_pos = affinity_pos * jnp.sum(
            affinity_neg, axis=-1, keepdims=True
        )
        coefficients = jnp.concatenate([coeff_neg, coeff_pos], axis=1)
        force_at_temperature = coefficients @ targets_scaled
        force_at_temperature = force_at_temperature - (
            jnp.sum(coefficients, axis=-1, keepdims=True) * old_gen_scaled
        )
        force_scale = jnp.sqrt(
            jnp.clip(jnp.mean(force_at_temperature**2), min=1e-8)
        )
        force = force + force_at_temperature / force_scale

    target = jax.lax.stop_gradient(old_gen_scaled + force)
    return jnp.mean((gen / scale_inputs - target) ** 2)


def test_euclidean_loss_matches_released_jax_value_and_gradient() -> None:
    gen = jr.normal(jr.PRNGKey(0), (7, 5), dtype=jnp.float32)
    pos = jr.normal(jr.PRNGKey(1), (7, 5), dtype=jnp.float32)
    temperatures = (0.02, 0.05, 0.2)

    def shared_loss(samples: Array) -> Array:
        return jnp.mean(
            drifting_sample_loss(
                samples,
                pos,
                EuclideanGeometry(),
                temps=temperatures,
                normalize_distances=True,
                kernel_normalization="xy",
                normalize_drift=True,
            )
        )

    expected_value, expected_grad = jax.value_and_grad(_released_jax_loss)(
        gen, pos, temperatures
    )
    actual_value, actual_grad = jax.value_and_grad(shared_loss)(gen)

    assert np.allclose(actual_value, expected_value, rtol=2e-5, atol=2e-6)
    # The shared implementation contracts displacement tensors while the
    # released code contracts coefficients with endpoints. They are
    # algebraically identical, but the different float32 reduction order is
    # amplified by the low-temperature softmax.
    assert np.allclose(actual_grad, expected_grad, rtol=2e-2, atol=2e-4)


def test_masked_padding_does_not_change_valid_sample_losses() -> None:
    gen = jr.normal(jr.PRNGKey(2), (5, 4), dtype=jnp.float32)
    pos = jr.normal(jr.PRNGKey(3), (5, 4), dtype=jnp.float32)
    padded_gen = jnp.concatenate([gen, jnp.zeros((3, 4), dtype=gen.dtype)])
    padded_pos = jnp.concatenate([pos, jnp.zeros((3, 4), dtype=pos.dtype)])
    mask = jnp.asarray([True] * 5 + [False] * 3)
    kwargs = {
        "temps": (0.02, 0.05, 0.2),
        "normalize_distances": True,
        "kernel_normalization": "xy",
        "normalize_drift": True,
    }

    expected = drifting_sample_loss(gen, pos, EuclideanGeometry(), **kwargs)
    actual = drifting_sample_loss(
        padded_gen,
        padded_pos,
        EuclideanGeometry(),
        mask=mask,
        **kwargs,
    )

    assert np.allclose(actual[:5], expected, rtol=2e-5, atol=2e-6)
    assert np.array_equal(actual[5:], jnp.zeros((3,), dtype=actual.dtype))


def test_geometry_is_the_only_difference_between_native_methods() -> None:
    gen = jr.normal(jr.PRNGKey(4), (6, 4), dtype=jnp.float32)
    pos = jr.normal(jr.PRNGKey(5), (6, 4), dtype=jnp.float32)
    hodge_identity = HodgeCochainGeometry(
        jnp.zeros((4, 4), dtype=jnp.float32),
        metric_alpha=0.0,
        smooth_tau=0.0,
    )
    kwargs = {
        "temps": (0.02, 0.05, 0.2),
        "normalize_distances": True,
        "kernel_normalization": "xy",
        "normalize_drift": True,
    }

    euclidean = drifting_sample_loss(gen, pos, EuclideanGeometry(), **kwargs)
    topological_identity = drifting_sample_loss(
        gen, pos, hodge_identity, **kwargs
    )

    # EuclideanGeometry uses the released dot-product cdist; the Hodge path
    # evaluates the equivalent quadratic form on explicit displacements.
    assert np.allclose(euclidean, topological_identity, rtol=3e-3, atol=1e-5)
