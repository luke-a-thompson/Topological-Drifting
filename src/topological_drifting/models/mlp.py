import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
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


class _StaticHeatOperator:
    """Host-backed heat operator excluded from Equinox's trainable leaves."""

    def __init__(self, value: Array) -> None:
        self.value = np.asarray(jax.device_get(value))


class FewStepDriftingRefiner(eqx.Module):
    """Frozen one-step generator followed by a short heat/control trajectory.

    This is intentionally labelled a hybrid rather than a canonical Drifting
    Model: inference evaluates ``base`` once, then takes ``steps`` explicit
    refinement steps.  A shared, time-conditioned control keeps the trainable
    parameter budget independent of the number of steps.  Strang splitting
    applies half of the prescribed heat evolution before and after each learned
    correction, so setting ``kappa=0`` is an exact architecture-matched
    Euclidean control.

    The base call is stop-gradient.  Optimizers without decoupled weight decay
    therefore leave the loaded base checkpoint exactly frozen.
    """

    base: eqx.Module
    control: ResidualNN | tuple[ResidualNN, ...]
    heat_half_step: _StaticHeatOperator = eqx.field(static=True)
    signal_size: int = eqx.field(static=True)
    steps: int = eqx.field(static=True)
    kappa: float = eqx.field(static=True)
    control_mode: str = eqx.field(static=True)
    condition_on_base: bool = eqx.field(static=True)
    heat_schedule: str = eqx.field(static=True)
    velocity_scale: float = eqx.field(static=True)
    freeze_base: bool = eqx.field(static=True)

    def __init__(
        self,
        base: eqx.Module,
        signal_size: int,
        width_size: int,
        depth: int,
        operator: Array,
        *,
        steps: int = 4,
        kappa: float = 0.0,
        control_mode: str = "shared",
        condition_on_base: bool = False,
        heat_schedule: str = "constant",
        velocity_scale: float = 1.0,
        freeze_base: bool = True,
        key: Array,
    ) -> None:
        if signal_size <= 0:
            raise ValueError("signal_size must be positive.")
        if steps <= 0:
            raise ValueError("steps must be positive.")
        if kappa < 0.0:
            raise ValueError("kappa must be non-negative.")
        if control_mode not in {"shared", "untied"}:
            raise ValueError("control_mode must be 'shared' or 'untied'.")
        if heat_schedule not in {"constant", "frontloaded"}:
            raise ValueError(
                "heat_schedule must be 'constant' or 'frontloaded'."
            )
        if velocity_scale <= 0.0:
            raise ValueError("velocity_scale must be positive.")

        if heat_schedule == "constant":
            heat_weights = jnp.ones((steps,), dtype=jnp.float32)
        else:
            # The weights decrease linearly from almost 2 to almost 0 and
            # average to one, preserving total integrated heat strength while
            # leaving later correction steps comparatively unconstrained.
            times = (jnp.arange(steps, dtype=jnp.float32) + 0.5) / steps
            heat_weights = 2.0 * (1.0 - times)

        operator = jnp.asarray(operator, dtype=jnp.float32)
        if operator.ndim == 1:
            if operator.shape != (signal_size,):
                raise ValueError("diagonal operator must match signal_size.")
            eigenvalues = jnp.maximum(operator, 0.0)
            heat_half_step = jnp.exp(
                -0.5
                * float(kappa)
                * heat_weights[:, None]
                * eigenvalues[None, :]
                / int(steps)
            )
        elif operator.shape == (signal_size, signal_size):
            symmetric = 0.5 * (operator + operator.T)
            eigenvalues, eigenvectors = jnp.linalg.eigh(symmetric)
            spectral_heat = jnp.exp(
                -0.5
                * float(kappa)
                * heat_weights[:, None]
                * jnp.maximum(eigenvalues, 0.0)[None, :]
                / int(steps)
            )
            heat_half_step = jax.vmap(
                lambda weights: (eigenvectors * weights) @ eigenvectors.T
            )(spectral_heat)
        else:
            raise ValueError(
                "operator must be a diagonal vector or square signal matrix."
            )

        self.base = base
        self.signal_size = int(signal_size)
        self.steps = int(steps)
        self.kappa = float(kappa)
        self.control_mode = control_mode
        self.condition_on_base = bool(condition_on_base)
        self.heat_schedule = heat_schedule
        self.velocity_scale = float(velocity_scale)
        self.freeze_base = bool(freeze_base)
        self.heat_half_step = _StaticHeatOperator(heat_half_step)
        control_input_size = signal_size + 1
        if condition_on_base:
            control_input_size += signal_size

        def make_control(control_key: Array) -> ResidualNN:
            control = ResidualNN(
                control_input_size,
                signal_size,
                width_size,
                depth,
                key=control_key,
            )
            return eqx.tree_at(
                lambda candidate: (
                    candidate.output_layer.weight,
                    candidate.output_layer.bias,
                ),
                control,
                (
                    jnp.zeros_like(control.output_layer.weight),
                    jnp.zeros_like(control.output_layer.bias),
                ),
            )

        # Begin as "frozen base + prescribed heat". This makes the kappa=0
        # control exactly equal to the checkpoint before refinement training.
        if control_mode == "shared":
            self.control = make_control(key)
        else:
            self.control = tuple(
                make_control(control_key) for control_key in jr.split(key, steps)
            )

    def _heat(self, x: Array, step: int) -> Array:
        heat = jnp.asarray(self.heat_half_step.value[step], dtype=x.dtype)
        if heat.ndim == 1:
            return heat * x
        return heat @ x

    def trajectory(self, source: Array) -> tuple[Array, ...]:
        """Return the state after every heat/control refinement step."""

        base_output = self.base(source)
        if self.freeze_base:
            base_output = jax.lax.stop_gradient(base_output)
        x = base_output
        states = []
        step_size = 1.0 / self.steps
        for step in range(self.steps):
            x = self._heat(x, step)
            time = jnp.asarray((step + 0.5) * step_size, dtype=x.dtype)
            control_inputs = [x]
            if self.condition_on_base:
                control_inputs.append(base_output)
            control_inputs.append(time[None])
            control = (
                self.control
                if self.control_mode == "shared"
                else self.control[step]
            )
            # A bounded velocity keeps the short explicit trajectory stable
            # under the distribution-level Drifting objective, whose target
            # direction is RMS-normalized rather than magnitude-calibrated.
            velocity = jnp.tanh(
                control(jnp.concatenate(tuple(control_inputs)))
            )
            x = x + step_size * self.velocity_scale * velocity
            x = self._heat(x, step)
            states.append(x)
        return tuple(states)

    def __call__(self, source: Array) -> Array:
        return self.trajectory(source)[-1]
