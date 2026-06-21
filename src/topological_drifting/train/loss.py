"""Loss helpers for topological drifting."""

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
from jax import Array

from topological_drifting.train.drift_geometries import DriftGeometry


def flow_matching_loss(
    model: eqx.Module,
    batch: dict[str, Array],
    mask: Array,
    key: Array,
    *,
    source: str = "x0",
    target: str = "x1",
) -> Array:
    """Mask-aware conditional flow-matching loss for a time-conditioned model.

    Uses the linear interpolant ``x_t = (1-t) x0 + t x1`` with target velocity
    ``x1 - x0``, regressing ``model(concat([x_t, t]))`` onto it. Matches the
    ``train.train`` loss signature; for generation tasks (no ``x0`` field) supply
    a prior sample as the source via :func:`functools.partial`.
    """

    x0 = batch[source].astype(jnp.float32)
    x1 = batch[target].astype(jnp.float32)
    t = jr.uniform(key, (x0.shape[0], 1), dtype=jnp.float32)

    x_t = (1.0 - t) * x0 + t * x1
    velocity = x1 - x0
    prediction = model(jnp.concatenate([x_t, t], axis=-1))

    sq_err = jnp.mean((prediction - velocity) ** 2, axis=-1)
    weight = mask.astype(sq_err.dtype)
    return jnp.sum(sq_err * weight) / jnp.maximum(jnp.sum(weight), 1.0)


def compute_drift_field(
    x_bd: Array,
    ypos_bd: Array,
    yneg_bd: Array,
    geometry: DriftGeometry,
    temp: float = 0.05,
    eps: float = 1e-12,
) -> Array:
    """Compute V_pq(x) using a pluggable geometry."""

    n_x = x_bd.shape[0]
    n_neg = yneg_bd.shape[0]

    targets = jnp.concatenate([yneg_bd, ypos_bd], axis=0)

    dist = geometry.distance(x_bd, targets)

    # Remove self-neighbor influence for paired generated batches.
    if n_x == n_neg:
        self_mask = jnp.eye(n_x, n_neg, dtype=bool)
        dist = dist.at[:, :n_neg].set(jnp.where(self_mask, jnp.inf, dist[:, :n_neg]))

    kernel = jnp.exp(-dist / temp)

    row_mass = jnp.sum(kernel, axis=-1, keepdims=True)
    col_mass = jnp.sum(kernel, axis=-2, keepdims=True)
    normalizer = jnp.sqrt(jnp.maximum(row_mass * col_mass, eps))
    normalized_kernel = kernel / normalizer

    k_neg = normalized_kernel[:, :n_neg]
    k_pos = normalized_kernel[:, n_neg:]

    pos_coeff = k_pos * jnp.sum(k_neg, axis=-1, keepdims=True)
    neg_coeff = k_neg * jnp.sum(k_pos, axis=-1, keepdims=True)

    disp = geometry.displacement(x_bd, targets)
    disp_neg = disp[:, :n_neg]
    disp_pos = disp[:, n_neg:]

    return jnp.einsum("bn,bn...->b...", pos_coeff, disp_pos) - jnp.einsum(
        "bn,bn...->b...", neg_coeff, disp_neg
    )
