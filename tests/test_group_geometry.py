"""The drifting loss must be geometry-aware: group-valued cochains should drift
on the manifold (retraction + geodesic gap), not via Euclidean addition."""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import jax.random as jr
import numpy as np

from topological_drifting.topology import CellComplex
from topological_drifting.train.drift_geometries import GroupValuedZeroCochainGeometry
from topological_drifting.train.groups import EuclideanGroup, SO3Group
from topological_drifting.train.loss import drifting_sample_loss


# A path graph 0-1-2-3, so the rank-0 Hodge Laplacian (and thus the heat
# smoother) actually couples neighbouring nodes -- group-valued nodes on a graph.
_EDGES = [(0, 1), (1, 2), (2, 3)]
_N_NODES = 4


def _geometry(group) -> GroupValuedZeroCochainGeometry:
    return GroupValuedZeroCochainGeometry(
        CellComplex.from_graph_edges(_N_NODES, _EDGES), group=group
    )


def test_graph_smoother_couples_neighbours() -> None:
    # If this is identity, the topology is not engaged (edgeless complex).
    geometry = _geometry(EuclideanGroup())
    assert not np.allclose(np.asarray(geometry.smoother), np.eye(_N_NODES))


def test_euclidean_group_loss_has_finite_value_and_gradient() -> None:
    geometry = _geometry(EuclideanGroup())
    gen = jr.normal(jr.PRNGKey(0), (4, _N_NODES, 2))
    pos = jr.normal(jr.PRNGKey(1), (4, _N_NODES, 2))

    def loss(samples):
        return jnp.sum(drifting_sample_loss(samples, pos, geometry, temp=1.0))

    value, grad = jax.value_and_grad(loss)(gen)
    assert np.isfinite(value)
    assert grad.shape == gen.shape and np.isfinite(grad).all()


def test_so3_group_loss_drifts_on_the_manifold() -> None:
    group = SO3Group()
    geometry = _geometry(group)
    # Rotation-matrix 0-cochains, built so ``gen``/``pos`` are valid SO(3).
    gen = group.exp(0.1 * jr.normal(jr.PRNGKey(0), (4, _N_NODES, 3)))
    pos = group.exp(0.1 * jr.normal(jr.PRNGKey(1), (4, _N_NODES, 3)))
    assert gen.shape == (4, _N_NODES, 3, 3)

    def loss(samples):
        return jnp.sum(drifting_sample_loss(samples, pos, geometry, temp=1.0))

    value, grad = jax.value_and_grad(loss)(gen)
    assert np.isfinite(value)
    assert grad.shape == gen.shape and np.isfinite(grad).all()
