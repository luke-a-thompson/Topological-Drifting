from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from topological_drifting.models import (
    GCN,
    GraphConvolution,
    ResidualMap,
    normalized_adjacency,
)


def test_normalized_adjacency_adds_self_loops() -> None:
    adjacency = jnp.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=jnp.float32)

    support = normalized_adjacency(adjacency)

    assert np.allclose(support, [[0.5, 0.5], [0.5, 0.5]])


def test_graph_convolution_supports_flat_graph_signal() -> None:
    propagation = jnp.eye(3, dtype=jnp.float32)
    layer = GraphConvolution(1, 2, propagation, key=jr.PRNGKey(0))

    y = layer(jnp.ones((3,), dtype=jnp.float32))

    assert y.shape == (3, 2)
    assert np.isfinite(y).all()


def test_gcn_maps_flat_signal_to_flat_signal_and_jits() -> None:
    adjacency = jnp.asarray(
        [[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
        dtype=jnp.float32,
    )
    model = GCN(3, 3, width_size=4, depth=2, adjacency=adjacency, key=jr.PRNGKey(0))
    x = jnp.arange(3, dtype=jnp.float32)

    y = model(x)
    compiled_y = eqx.filter_jit(lambda model, x: model(x))(model, x)

    assert y.shape == (3,)
    assert compiled_y.shape == (3,)
    assert np.isfinite(compiled_y).all()


def test_gcn_graph_support_is_not_a_trainable_leaf() -> None:
    adjacency = jnp.eye(3, dtype=jnp.float32)
    model = GCN(3, 3, width_size=4, depth=1, adjacency=adjacency, key=jr.PRNGKey(0))

    trainable_leaves = jax.tree.leaves(eqx.filter(model, eqx.is_inexact_array))

    assert trainable_leaves
    assert all(leaf.shape != (3, 3) for leaf in trainable_leaves)


def test_residual_map_adds_learned_displacement() -> None:
    model = ResidualMap(3, 3, width_size=4, depth=2, key=jr.PRNGKey(0))
    x = jnp.arange(3, dtype=jnp.float32)

    y = model(x)

    assert y.shape == x.shape
    assert np.isfinite(y).all()
    assert np.allclose(y - x, model.displacement(x))
