"""Loss helpers for topological drifting experiments."""

from __future__ import annotations

import jax.numpy as jnp


def cdist(x: jnp.ndarray, y: jnp.ndarray, eps: float = 0.0) -> jnp.ndarray:
    """Compute pairwise Euclidean distances between rows of ``x`` and ``y``.

    Args:
        x: Array with shape ``[N_x, D]``.
        y: Array with shape ``[N_y, D]``.
        eps: Optional floor inside the square root.

    Returns:
        Array with shape ``[N_x, N_y]``.
    """

    x_sq = jnp.sum(jnp.square(x), axis=-1, keepdims=True)
    y_sq = jnp.sum(jnp.square(y), axis=-1, keepdims=True).T
    sq_dist = x_sq + y_sq - 2.0 * (x @ y.T)
    return jnp.sqrt(jnp.maximum(sq_dist, eps))


def compute_drift_field(
    x_bd: jnp.ndarray,
    ypos_bd: jnp.ndarray,
    yneg_bd: jnp.ndarray,
    temp: float = 0.05,
    eps: float = 1e-12,
) -> jnp.ndarray:
    """Compute the drift field ``V_pq(f(eps))``.

    Args:
        x_bd: Evaluation points with shape ``[N, D]``.
        ypos_bd: Samples from the positive/data distribution ``p``, with shape
            ``[N_pos, D]``.
        yneg_bd: Samples from the negative/current distribution ``q``, with
            shape ``[N_neg, D]``.
        temp: Temperature for the exponential distance kernel.
        eps: Minimum value used to keep normalizers numerically stable.

    Returns:
        Drift vectors with shape ``[N, D]``.
    """

    n_x = x_bd.shape[0]
    n_neg = yneg_bd.shape[0]

    targets = jnp.concatenate([yneg_bd, ypos_bd], axis=0)
    dist = cdist(x_bd, targets, eps=eps)

    # When x_bd and yneg_bd are paired batches, remove self-neighbor influence.
    if n_x == n_neg:
        self_mask = jnp.eye(n_x, n_neg, dtype=bool)
        dist = dist.at[:, :n_neg].set(
            jnp.where(self_mask, jnp.inf, dist[:, :n_neg])
        )

    kernel = jnp.exp(-dist / temp)

    row_mass = jnp.sum(kernel, axis=-1, keepdims=True)
    col_mass = jnp.sum(kernel, axis=-2, keepdims=True)
    normalizer = jnp.sqrt(jnp.maximum(row_mass * col_mass, eps))
    normalized_kernel = kernel / normalizer

    k_neg = normalized_kernel[:, :n_neg]
    k_pos = normalized_kernel[:, n_neg:]

    pos_coeff = k_pos * jnp.sum(k_neg, axis=-1, keepdims=True)
    neg_coeff = k_neg * jnp.sum(k_pos, axis=-1, keepdims=True)

    return (pos_coeff @ ypos_bd) - (neg_coeff @ yneg_bd)