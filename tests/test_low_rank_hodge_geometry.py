"""Low-rank ambient Hodge geometry must equal its dense operator form."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from topological_drifting.train.drift_geometries import (
    LowRankHodgeCochainGeometry,
)


def test_low_rank_geometry_matches_explicit_ambient_operators() -> None:
    basis = jnp.asarray(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 0.0],
        ]
    )
    eigenvalues = jnp.asarray([2.0, 3.0])
    alpha = 0.4
    tau = 0.7
    geometry = LowRankHodgeCochainGeometry(
        basis,
        eigenvalues,
        metric_alpha=alpha,
        smooth_tau=tau,
    )
    x = jnp.asarray([[1.0, -1.0, 2.0], [0.0, 2.0, -3.0]])
    y = jnp.asarray([[2.0, 1.0, 0.5], [-1.0, 0.0, 4.0]])

    metric = jnp.eye(3) + basis @ jnp.diag(alpha * eigenvalues) @ basis.T
    smoother = jnp.eye(3) + basis @ jnp.diag(
        jnp.exp(-tau * eigenvalues) - 1.0
    ) @ basis.T
    pairwise = y[None, ...] - x[:, None, ...]

    expected_distance = jnp.sqrt(
        jnp.einsum("nmc,cd,nmd->nm", pairwise, metric, pairwise)
    )
    expected_displacement = jnp.einsum("cd,nmd->nmc", smoother, pairwise)
    expected_paired = jnp.einsum("nc,cd,nd->n", y - x, metric, y - x)

    assert np.allclose(geometry.distance(x, y), expected_distance)
    assert np.allclose(geometry.displacement(x, y), expected_displacement)
    assert np.allclose(geometry.paired_sq_distance(x, y), expected_paired)


def test_low_rank_geometry_preserves_unrepresented_complement() -> None:
    geometry = LowRankHodgeCochainGeometry(
        jnp.asarray([[1.0], [0.0]]),
        jnp.asarray([4.0]),
        metric_alpha=1.0,
        smooth_tau=1.0,
    )
    x = jnp.asarray([[0.0, 0.0]])
    y = jnp.asarray([[0.0, 3.0]])

    assert np.allclose(geometry.distance(x, y), [[3.0]])
    assert np.allclose(geometry.displacement(x, y), [[[0.0, 3.0]]])
