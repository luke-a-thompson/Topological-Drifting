from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from topological_drifting.models import (
    FewStepDriftingRefiner,
    GCN,
    GCNReadout,
    GraphConvolution,
    HodgeDecomposedGCNReadout,
    HodgeProjectedReadout,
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


def test_graph_convolution_keeps_identity_term_with_zero_propagation() -> None:
    layer = GraphConvolution(
        1,
        2,
        jnp.zeros((3, 3), dtype=jnp.float32),
        key=jr.PRNGKey(0),
    )
    x = jnp.arange(3, dtype=jnp.float32)

    y = layer(x)
    expected = jax.vmap(layer.self_linear)(x[:, None])

    assert np.allclose(y, expected)


def test_diagonal_graph_support_matches_dense_matrix() -> None:
    diagonal = jnp.asarray([0.0, 0.5, 2.0], dtype=jnp.float32)
    vector_layer = GraphConvolution(1, 2, diagonal, key=jr.PRNGKey(0))
    dense_layer = GraphConvolution(1, 2, jnp.diag(diagonal), key=jr.PRNGKey(0))
    x = jnp.arange(3, dtype=jnp.float32)

    assert np.allclose(vector_layer(x), dense_layer(x))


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


def test_gcn_readout_maps_graph_signal_to_graph_signal() -> None:
    model = GCNReadout(
        3,
        3,
        width_size=4,
        depth=1,
        propagation=jnp.eye(3, dtype=jnp.float32),
        key=jr.PRNGKey(0),
    )

    y = model(jnp.arange(3, dtype=jnp.float32))

    assert y.shape == (3,)
    assert np.isfinite(y).all()
    assert np.allclose(y, model.readout(jnp.arange(3, dtype=jnp.float32)))


def test_hodge_decomposed_gcn_keeps_components_separate_and_jits() -> None:
    model = HodgeDecomposedGCNReadout(
        (
            jnp.asarray([0.1, 0.2], dtype=jnp.float32),
            jnp.asarray([0.3, 0.4, 0.5], dtype=jnp.float32),
        ),
        width_size=8,
        depth=2,
        key=jr.PRNGKey(0),
    )
    x = jnp.arange(5, dtype=jnp.float32)
    changed_curl = x.at[2:].add(10.0)
    changed_gradient = x.at[:2].add(10.0)

    y = model(x)
    compiled_y = eqx.filter_jit(lambda candidate, value: candidate(value))(model, x)

    assert y.shape == x.shape
    assert np.allclose(y, compiled_y)
    assert np.allclose(model(x)[:2], model(changed_curl)[:2])
    assert np.allclose(model(x)[2:], model(changed_gradient)[2:])


def test_hodge_decomposed_gcn_matches_full_gcn_parameter_budget() -> None:
    full = GCNReadout(
        500,
        500,
        width_size=256,
        depth=3,
        propagation=jnp.ones(500, dtype=jnp.float32),
        key=jr.PRNGKey(0),
    )
    decomposed = HodgeDecomposedGCNReadout(
        (
            jnp.ones(94, dtype=jnp.float32),
            jnp.ones(406, dtype=jnp.float32),
        ),
        width_size=256,
        depth=3,
        key=jr.PRNGKey(1),
    )

    def parameter_count(model) -> int:
        return sum(
            leaf.size
            for leaf in jax.tree.leaves(eqx.filter(model, eqx.is_inexact_array))
        )

    full_count = parameter_count(full)
    decomposed_count = parameter_count(decomposed)

    assert decomposed.component_width == 205
    assert abs(decomposed_count - full_count) / full_count < 0.002


def test_hodge_projected_readout_constrains_output_without_new_parameters() -> None:
    readout = ResidualMap(3, 3, width_size=4, depth=2, key=jr.PRNGKey(0))
    basis = jnp.asarray([[1.0], [0.0], [0.0]], dtype=jnp.float32)
    projected = HodgeProjectedReadout(readout, basis)
    x = jnp.arange(3, dtype=jnp.float32)

    y = projected(x)
    compiled_y = eqx.filter_jit(lambda model, value: model(value))(projected, x)

    assert np.allclose(y, compiled_y)
    assert np.allclose(y[1:], 0.0)
    assert sum(
        leaf.size
        for leaf in jax.tree.leaves(eqx.filter(projected, eqx.is_inexact_array))
    ) == sum(
        leaf.size
        for leaf in jax.tree.leaves(eqx.filter(readout, eqx.is_inexact_array))
    )


def test_residual_map_adds_learned_displacement() -> None:
    model = ResidualMap(3, 3, width_size=4, depth=2, key=jr.PRNGKey(0))
    x = jnp.arange(3, dtype=jnp.float32)

    y = model(x)

    assert y.shape == x.shape
    assert np.isfinite(y).all()
    assert np.allclose(y - x, model.displacement(x))


def test_few_step_refiner_has_exact_euclidean_control_and_heat_effect() -> None:
    base = ResidualMap(3, 3, width_size=4, depth=2, key=jr.PRNGKey(0))
    operator = jnp.asarray([0.0, 1.0, 2.0], dtype=jnp.float32)
    euclidean = FewStepDriftingRefiner(
        base,
        3,
        width_size=4,
        depth=2,
        operator=operator,
        steps=4,
        kappa=0.0,
        key=jr.PRNGKey(1),
    )
    topological = FewStepDriftingRefiner(
        base,
        3,
        width_size=4,
        depth=2,
        operator=operator,
        steps=4,
        kappa=1.0,
        key=jr.PRNGKey(1),
    )
    x = jnp.asarray([1.0, 2.0, 3.0], dtype=jnp.float32)
    base_output = base(x)

    trajectory = topological.trajectory(x)
    assert len(trajectory) == 4
    assert np.allclose(trajectory[-1], topological(x))
    assert np.allclose(euclidean(x), base_output)
    assert np.allclose(
        topological(x),
        base_output * jnp.exp(-operator),
        rtol=1e-5,
        atol=1e-5,
    )
    assert np.allclose(
        eqx.filter_jit(lambda model, value: model(value))(topological, x),
        topological(x),
    )


def test_few_step_refiner_supports_untied_base_conditioned_controls() -> None:
    base = ResidualMap(3, 3, width_size=4, depth=2, key=jr.PRNGKey(0))
    model = FewStepDriftingRefiner(
        base,
        3,
        width_size=4,
        depth=2,
        operator=jnp.asarray([0.0, 1.0, 2.0], dtype=jnp.float32),
        steps=3,
        kappa=0.5,
        control_mode="untied",
        condition_on_base=True,
        heat_schedule="frontloaded",
        key=jr.PRNGKey(1),
    )
    x = jnp.asarray([1.0, 2.0, 3.0], dtype=jnp.float32)

    assert isinstance(model.control, tuple)
    assert len(model.control) == 3
    assert model.control[0].input_layer.weight.shape[1] == 7
    assert model(x).shape == x.shape
    assert np.isfinite(model(x)).all()
