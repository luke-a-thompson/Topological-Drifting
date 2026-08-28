"""Graph convolutional networks for graph-valued signals."""

from __future__ import annotations

from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array

from topological_drifting.models.mlp import ResidualNN


def _as_static_array(value: Array) -> np.ndarray:
    return np.asarray(jax.device_get(value))


class _StaticArray:
    def __init__(self, value: Array) -> None:
        self.value = _as_static_array(value)

    @property
    def ndim(self) -> int:
        return self.value.ndim

    @property
    def shape(self) -> tuple[int, ...]:
        return self.value.shape

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        array = self.value if dtype is None else np.asarray(self.value, dtype=dtype)
        if copy is None:
            return array
        return np.array(array, copy=copy)


def normalized_adjacency(
    adjacency: Array,
    *,
    add_self_loops: bool = True,
    eps: float = 1e-12,
) -> Array:
    """Return ``D^-1/2 A D^-1/2`` for a dense graph adjacency matrix."""

    adjacency = jnp.asarray(adjacency)
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("adjacency must be a square matrix.")

    if add_self_loops:
        adjacency = adjacency + jnp.eye(adjacency.shape[0], dtype=adjacency.dtype)

    degree = jnp.sum(adjacency, axis=1)
    safe_degree = jnp.where(degree > eps, degree, 1.0)
    inv_sqrt = jnp.where(degree > eps, safe_degree**-0.5, 0.0)
    return inv_sqrt[:, None] * adjacency * inv_sqrt[None, :]


def _graph_support(
    *,
    adjacency: Array | None,
    propagation: Array | None,
    add_self_loops: bool,
    normalize: bool,
) -> np.ndarray:
    if (adjacency is None) == (propagation is None):
        raise ValueError("Provide exactly one of adjacency or propagation.")

    if propagation is not None:
        support = jnp.asarray(propagation)
    else:
        support = jnp.asarray(adjacency)
        if support.ndim != 2 or support.shape[0] != support.shape[1]:
            raise ValueError("adjacency must be a square matrix.")
        if normalize:
            support = normalized_adjacency(
                support,
                add_self_loops=add_self_loops,
            )
        elif add_self_loops:
            support = support + jnp.eye(support.shape[0], dtype=support.dtype)

    if support.ndim == 1:
        if support.size == 0:
            raise ValueError("diagonal graph support must be non-empty.")
    elif support.ndim != 2 or support.shape[0] != support.shape[1]:
        raise ValueError("graph support must be a vector or square matrix.")
    return _as_static_array(support)


class GraphConvolution(eqx.Module):
    """Order-one polynomial graph convolution ``H W_0 + S H W_1 + b``.

    ``propagation`` is kept static so only the channel weights and biases are
    trainable Equinox leaves.  Keeping the identity term separate from the
    graph-propagated term prevents every layer from being an unavoidable
    low-pass filter and matches the degree-zero/degree-one parameterization
    used by spectral GCNs. A vector propagation stores a diagonal spectral
    operator without materializing a dense matrix.
    """

    self_linear: eqx.nn.Linear
    linear: eqx.nn.Linear
    propagation: _StaticArray = eqx.field(static=True)

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        propagation: Array,
        *,
        key: Array,
        use_bias: bool = True,
    ) -> None:
        propagation = _as_static_array(propagation)
        if propagation.ndim == 1:
            if propagation.size == 0:
                raise ValueError("diagonal propagation must be non-empty.")
        elif propagation.ndim != 2 or propagation.shape[0] != propagation.shape[1]:
            raise ValueError("propagation must be a vector or square matrix.")

        self.propagation = _StaticArray(propagation)
        self_key, graph_key = jr.split(key)
        self.self_linear = eqx.nn.Linear(
            in_channels,
            out_channels,
            use_bias=use_bias,
            key=self_key,
        )
        self.linear = eqx.nn.Linear(
            in_channels,
            out_channels,
            use_bias=False,
            key=graph_key,
        )

    def __call__(self, x: Array) -> Array:
        squeeze_output = x.ndim == 1
        if x.ndim == 1:
            x = x[:, None]
        elif x.ndim != 2:
            raise ValueError(
                "GraphConvolution expects shape (nodes,) or (nodes, channels)."
            )

        if x.shape[0] != self.propagation.shape[0]:
            raise ValueError(
                "input node dimension must match the propagation matrix size."
            )
        if x.shape[-1] != self.linear.weight.shape[1]:
            raise ValueError("input channel dimension does not match the layer.")

        propagation = jnp.asarray(self.propagation.value, dtype=x.dtype)
        if propagation.ndim == 1:
            propagated = propagation[:, None] * x
        else:
            propagated = propagation @ x
        y = jax.vmap(self.self_linear)(x)
        y = y + jax.vmap(self.linear)(propagated)
        if squeeze_output and y.shape[-1] == 1:
            return y[:, 0]
        return y


class GCN(eqx.Module):
    """Graph convolutional generator for scalar signals on a fixed graph."""

    layers: tuple[GraphConvolution, ...]
    activation: Callable[[Array], Array] = eqx.field(static=True)

    def __init__(
        self,
        in_size: int,
        out_size: int,
        width_size: int,
        depth: int,
        *,
        adjacency: Array | None = None,
        propagation: Array | None = None,
        key: Array,
        add_self_loops: bool = True,
        normalize: bool = True,
        activation: Callable[[Array], Array] = jax.nn.relu,
        use_bias: bool = True,
    ) -> None:
        """Build a GCN that maps ``(in_size,)`` graph signals to ``(out_size,)``."""

        if depth < 1:
            raise ValueError("depth must be at least 1 for GCN.")

        support = _graph_support(
            adjacency=adjacency,
            propagation=propagation,
            add_self_loops=add_self_loops,
            normalize=normalize,
        )
        if support.shape[0] != in_size or support.shape[0] != out_size:
            raise ValueError(
                "GCN requires in_size and out_size to match the graph size."
            )

        keys = jr.split(key, depth + 1)
        channels = (1, *([width_size] * depth), 1)
        self.layers = tuple(
            GraphConvolution(
                channels[i],
                channels[i + 1],
                support,
                key=layer_key,
                use_bias=use_bias,
            )
            for i, layer_key in enumerate(keys)
        )
        self.activation = activation

    def __call__(self, x: Array) -> Array:
        squeeze_output = x.ndim == 1
        for layer in self.layers[:-1]:
            x = self.activation(layer(x))
        x = self.layers[-1](x)
        if squeeze_output and x.ndim == 2 and x.shape[-1] == 1:
            return x[:, 0]
        return x


class GCNReadout(eqx.Module):
    """Residual GCN feature filter followed by a global residual readout.

    The graph block supplies the local/topological inductive bias while the
    readout lets the generator model long-range dependencies between graph
    locations.  This is the same high-level split used by the GCN backbone in
    Topological Flow Matching, without its time-conditioning branch. The graph
    branch is deliberately shallow and zero-initialized, so this model starts
    as the corresponding :class:`ResidualNN` and learns an additive graph
    correction without perturbing the MLP input.
    """

    graph: GCN
    readout: ResidualNN
    residual_scale: float = eqx.field(static=True)

    def __init__(
        self,
        in_size: int,
        out_size: int,
        width_size: int,
        depth: int,
        *,
        adjacency: Array | None = None,
        propagation: Array | None = None,
        key: Array,
        residual_scale: float = 0.1,
    ) -> None:
        if residual_scale < 0.0:
            raise ValueError("residual_scale must be non-negative.")
        self.residual_scale = float(residual_scale)
        graph_key = jr.fold_in(key, 1)
        graph = GCN(
            in_size,
            out_size,
            width_size,
            depth=1,
            adjacency=adjacency,
            propagation=propagation,
            key=graph_key,
        )
        self.graph = eqx.tree_at(
            lambda candidate: (
                candidate.layers[-1].self_linear.weight,
                candidate.layers[-1].self_linear.bias,
                candidate.layers[-1].linear.weight,
            ),
            graph,
            (
                jnp.zeros_like(graph.layers[-1].self_linear.weight),
                jnp.zeros_like(graph.layers[-1].self_linear.bias),
                jnp.zeros_like(graph.layers[-1].linear.weight),
            ),
        )
        self.readout = ResidualNN(
            in_size,
            out_size,
            width_size,
            depth=depth,
            key=key,
        )

    def __call__(self, x: Array) -> Array:
        return self.readout(x) + self.residual_scale * self.graph(x)
