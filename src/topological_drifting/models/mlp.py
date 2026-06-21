import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jax import Array


def swiglu(x: Array) -> Array:
    """Apply a SwiGLU activation over the last axis."""

    gate, value = jnp.split(x, 2, axis=-1)
    return jax.nn.silu(gate) * value


class MLP(eqx.Module):
    """Simple MLP using SwiGLU hidden activations."""

    hidden_layers: tuple[eqx.nn.Linear, ...]
    output_layer: eqx.nn.Linear

    def __init__(
        self,
        in_size: int,
        out_size: int,
        width_size: int,
        depth: int,
        *,
        key: Array,
    ):
        if depth < 1:
            raise ValueError("depth must be at least 1 for an MLP.")

        keys = jr.split(key, depth + 1)
        sizes = [(in_size, width_size)] + [
            (width_size, width_size) for _ in range(depth - 1)
        ]

        self.hidden_layers = tuple(
            eqx.nn.Linear(in_features, 2 * out_features, key=layer_key)
            for (in_features, out_features), layer_key in zip(sizes, keys[:-1])
        )
        self.output_layer = eqx.nn.Linear(width_size, out_size, key=keys[-1])

    def __call__(self, x: Array) -> Array:
        for layer in self.hidden_layers:
            x = x @ layer.weight.T
            if layer.bias is not None:
                x = x + layer.bias
            x = swiglu(x)

        x = x @ self.output_layer.weight.T
        if self.output_layer.bias is not None:
            x = x + self.output_layer.bias
        return x
