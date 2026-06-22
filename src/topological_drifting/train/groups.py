"""Minimal Lie-group operations used by zero-cochain geometries."""

from typing import Protocol

import equinox as eqx
import jax.numpy as jnp
from jax import Array


class Group(Protocol):
    """Minimal Lie-group interface used by zero-cochain geometries."""

    def inverse(self, x: Array) -> Array: ...
    def multiply(self, lhs: Array, rhs: Array) -> Array: ...
    def log(self, x: Array) -> Array: ...
    def exp(self, x: Array) -> Array: ...


class EuclideanGroup(eqx.Module):
    """Additive Euclidean vector group."""

    def inverse(self, x: Array) -> Array:
        return -x

    def multiply(self, lhs: Array, rhs: Array) -> Array:
        return lhs + rhs

    def log(self, x: Array) -> Array:
        return x

    def exp(self, x: Array) -> Array:
        return x


class SO3Group(eqx.Module):
    """SO(3) represented by rotation matrices and axis-angle tangents."""

    def inverse(self, x: Array) -> Array:
        return jnp.swapaxes(x, -1, -2)

    def multiply(self, lhs: Array, rhs: Array) -> Array:
        return lhs @ rhs

    def log(self, rot: Array) -> Array:
        trace = jnp.trace(rot, axis1=-2, axis2=-1)
        cos_theta = jnp.clip((trace - 1.0) / 2.0, -1.0, 1.0)
        theta = jnp.arccos(cos_theta)
        sin_theta = jnp.sin(theta)
        theta_sq = theta * theta
        small = theta_sq < 1e-12
        safe_sin_theta = jnp.where(small, 1.0, sin_theta)
        factor = jnp.where(
            small,
            0.5 + theta_sq / 12.0,
            theta / (2.0 * safe_sin_theta),
        )
        skew_part = rot - jnp.swapaxes(rot, -1, -2)
        return factor[..., None] * self._vee(skew_part)

    def exp(self, omega: Array) -> Array:
        theta_sq = jnp.sum(jnp.square(omega), axis=-1, keepdims=True)
        theta = jnp.sqrt(theta_sq)
        small = theta_sq < 1e-12
        safe_theta = jnp.where(small, 1.0, theta)
        safe_theta_sq = jnp.where(small, 1.0, theta_sq)

        sin_over_theta = jnp.where(
            small,
            1.0 - theta_sq / 6.0 + theta_sq * theta_sq / 120.0,
            jnp.sin(safe_theta) / safe_theta,
        )
        one_minus_cos_over_theta_sq = jnp.where(
            small,
            0.5 - theta_sq / 24.0 + theta_sq * theta_sq / 720.0,
            (1.0 - jnp.cos(safe_theta)) / safe_theta_sq,
        )

        omega_hat = self._hat(omega)
        omega_hat_sq = omega_hat @ omega_hat
        eye = jnp.eye(3, dtype=omega.dtype)
        return (
            eye
            + sin_over_theta[..., None] * omega_hat
            + one_minus_cos_over_theta_sq[..., None] * omega_hat_sq
        )

    def _hat(self, omega: Array) -> Array:
        wx, wy, wz = jnp.moveaxis(omega, -1, 0)
        zero = jnp.zeros_like(wx)
        return jnp.stack(
            [
                jnp.stack([zero, -wz, wy], axis=-1),
                jnp.stack([wz, zero, -wx], axis=-1),
                jnp.stack([-wy, wx, zero], axis=-1),
            ],
            axis=-2,
        )

    def _vee(self, skew: Array) -> Array:
        return jnp.stack(
            [
                skew[..., 2, 1],
                skew[..., 0, 2],
                skew[..., 1, 0],
            ],
            axis=-1,
        )
