"""Graph convolutional networks for graph-valued signals."""

from __future__ import annotations

from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array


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

    if support.ndim != 2 or support.shape[0] != support.shape[1]:
        raise ValueError("graph support must be a square matrix.")
    return _as_static_array(support)


class GraphConvolution(eqx.Module):
    """Dense GCN layer ``H -> S H W + b``.

    ``propagation`` is kept static so only the channel weights and biases are
    trainable Equinox leaves.
    """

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
        if propagation.ndim != 2 or propagation.shape[0] != propagation.shape[1]:
            raise ValueError("propagation must be a square matrix.")

        self.propagation = _StaticArray(propagation)
        self.linear = eqx.nn.Linear(
            in_channels,
            out_channels,
            use_bias=use_bias,
            key=key,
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
        y = jax.vmap(self.linear)(propagation @ x)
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
