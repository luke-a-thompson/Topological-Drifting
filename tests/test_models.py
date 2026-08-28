"""Tests for the two model families used by the paper suite."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from topological_drifting.models import (
    GCN,
    GCNReadout,
    GraphConvolution,
    ResidualNN,
    normalized_adjacency,
    swiglu,
)


def test_swiglu_has_expected_value_and_shape() -> None:
    inputs = jnp.asarray([[0.0, 1.0, 2.0, 3.0]])
    expected = jax.nn.silu(inputs[:, :2]) * inputs[:, 2:]
    assert np.allclose(swiglu(inputs), expected)


@pytest.mark.parametrize(
    ("dimensions", "depth"),
    [((0, 2, 3), 1), ((2, 0, 3), 1), ((2, 3, 0), 1), ((2, 3, 4), 0)],
)
def test_residual_nn_rejects_invalid_sizes(
    dimensions: tuple[int, int, int], depth: int
) -> None:
    with pytest.raises(ValueError):
        ResidualNN(*dimensions, depth, key=jr.PRNGKey(0))


def test_residual_nn_is_jittable() -> None:
    model = ResidualNN(5, 3, 8, 3, key=jr.PRNGKey(0))
    output = eqx.filter_jit(model)(jnp.arange(5, dtype=jnp.float32))
    assert output.shape == (3,)
    assert np.isfinite(output).all()


def test_normalized_adjacency_matches_manual_path_graph() -> None:
    adjacency = jnp.asarray([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    with_loops = np.asarray(adjacency) + np.eye(3)
    degree = with_loops.sum(axis=1)
    expected = with_loops / np.sqrt(degree[:, None] * degree[None, :])
    assert np.allclose(normalized_adjacency(adjacency), expected)


@pytest.mark.parametrize("shape", [(2, 3), (2, 2, 1)])
def test_normalized_adjacency_rejects_non_square_inputs(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="square"):
        normalized_adjacency(jnp.zeros(shape))


def test_graph_convolution_dense_and_diagonal_support_agree() -> None:
    diagonal = jnp.asarray([0.25, 0.5, 0.75], dtype=jnp.float32)
    vector_layer = GraphConvolution(1, 2, diagonal, key=jr.PRNGKey(0))
    dense_layer = GraphConvolution(1, 2, jnp.diag(diagonal), key=jr.PRNGKey(0))
    signal = jnp.asarray([1.0, -2.0, 3.0])
    assert np.allclose(vector_layer(signal), dense_layer(signal))


def test_graph_convolution_validates_input_shape() -> None:
    layer = GraphConvolution(1, 1, jnp.eye(3), key=jr.PRNGKey(0))
    with pytest.raises(ValueError, match="node dimension"):
        layer(jnp.ones((4,)))
    with pytest.raises(ValueError, match="expects shape"):
        layer(jnp.ones((3, 1, 1)))


def test_gcn_is_jittable_for_scalar_graph_signals() -> None:
    model = GCN(
        4,
        4,
        8,
        2,
        propagation=jnp.eye(4),
        key=jr.PRNGKey(0),
    )
    output = eqx.filter_jit(model)(jnp.arange(4, dtype=jnp.float32))
    assert output.shape == (4,)
    assert np.isfinite(output).all()


def test_gcn_requires_exactly_one_compatible_graph_support() -> None:
    kwargs = dict(in_size=3, out_size=3, width_size=4, depth=1, key=jr.PRNGKey(0))
    with pytest.raises(ValueError, match="exactly one"):
        GCN(**kwargs)
    with pytest.raises(ValueError, match="exactly one"):
        GCN(**kwargs, adjacency=jnp.eye(3), propagation=jnp.eye(3))
    with pytest.raises(ValueError, match="graph size"):
        GCN(3, 3, 4, 1, propagation=jnp.eye(4), key=jr.PRNGKey(0))


def test_gcn_readout_starts_as_its_mlp_and_graph_off_is_exact() -> None:
    signal = jr.normal(jr.PRNGKey(1), (5,))
    model = GCNReadout(
        5,
        5,
        8,
        2,
        propagation=jnp.eye(5),
        key=jr.PRNGKey(0),
        residual_scale=0.1,
    )
    graph_off = GCNReadout(
        5,
        5,
        8,
        2,
        propagation=jnp.eye(5),
        key=jr.PRNGKey(0),
        residual_scale=0.0,
    )
    assert np.allclose(model.graph(signal), 0.0)
    assert np.allclose(model(signal), model.readout(signal))
    assert np.array_equal(graph_off(signal), graph_off.readout(signal))
    with pytest.raises(ValueError, match="non-negative"):
        GCNReadout(
            5,
            5,
            8,
            2,
            propagation=jnp.eye(5),
            key=jr.PRNGKey(0),
            residual_scale=-0.1,
        )


def test_zero_propagation_retains_a_trainable_pointwise_branch() -> None:
    signal = jr.normal(jr.PRNGKey(1), (5,))
    model = GCNReadout(
        5,
        5,
        8,
        2,
        propagation=jnp.zeros((5, 5)),
        key=jr.PRNGKey(0),
        residual_scale=0.1,
    )
    pointwise_weight = model.graph.layers[-1].self_linear.weight
    model = eqx.tree_at(
        lambda candidate: candidate.graph.layers[-1].self_linear.weight,
        model,
        jnp.ones_like(pointwise_weight),
    )
    assert not np.allclose(model.graph(signal), 0.0)
