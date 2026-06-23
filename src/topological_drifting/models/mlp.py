import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jax import Array


def swiglu(x: Array) -> Array:
    """Apply a SwiGLU activation over the last axis."""

    gate, value = jnp.split(x, 2, axis=-1)
    return jax.nn.silu(gate) * value


class ResidualNN(eqx.Module):
    """Residual fully connected network using SwiGLU hidden activations."""

    input_layer: eqx.nn.Linear
    residual_layers: tuple[eqx.nn.Linear, ...]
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
            raise ValueError("depth must be at least 1 for ResidualNN.")

        keys = jr.split(key, depth + 1)
        self.input_layer = eqx.nn.Linear(in_size, 2 * width_size, key=keys[0])
        self.residual_layers = tuple(
            eqx.nn.Linear(width_size, 2 * width_size, key=layer_key)
            for layer_key in keys[1:-1]
        )
        self.output_layer = eqx.nn.Linear(width_size, out_size, key=keys[-1])

    def __call__(self, x: Array) -> Array:
        x = swiglu(self.input_layer(x))
        for layer in self.residual_layers:
            x = (x + swiglu(layer(x))) / jnp.sqrt(2.0)
        return self.output_layer(x)


class ResidualMap(eqx.Module):
    """Map a signal by adding a learned residual displacement."""

    displacement: ResidualNN

    def __init__(
        self,
        in_size: int,
        out_size: int,
        width_size: int,
        depth: int,
        *,
        key: Array,
    ):
        if in_size != out_size:
            raise ValueError("ResidualMap requires matching input/output sizes.")
        self.displacement = ResidualNN(
            in_size, out_size, width_size, depth, key=key
        )

    def __call__(self, x: Array) -> Array:
        return x + self.displacement(x)
