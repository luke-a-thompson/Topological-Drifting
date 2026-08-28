"""Euclidean and Hodge--Sobolev geometries used in the paper."""

from collections.abc import Callable
from typing import Protocol

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
from jax import Array

SourceSampler = Callable[[Array, int, tuple[int, ...], jnp.dtype], Array]


class DriftGeometry(Protocol):
    """Operations required by the drifting field and regression loss."""

    def distance(self, x: Array, y: Array) -> Array: ...

    def displacement(self, x: Array, y: Array) -> Array: ...

    def update(self, x: Array, v: Array, step_size: float) -> Array: ...

    def paired_sq_distance(self, x: Array, y: Array) -> Array: ...


class EuclideanGeometry(eqx.Module):
    """Standard geometry for flat signal vectors."""

    def displacement(self, x: Array, y: Array) -> Array:
        return y[None, ...] - x[:, None, ...]

    def distance(self, x: Array, y: Array, eps: float = 1e-8) -> Array:
        x_flat = x.reshape(x.shape[0], -1)
        y_flat = y.reshape(y.shape[0], -1)
        xydot = jnp.einsum("nd,md->nm", x_flat, y_flat)
        xnorms = jnp.einsum("nd,nd->n", x_flat, x_flat)
        ynorms = jnp.einsum("md,md->m", y_flat, y_flat)
        sq_dist = xnorms[:, None] + ynorms[None, :] - 2.0 * xydot
        return jnp.sqrt(jnp.clip(sq_dist, min=eps))

    def update(self, x: Array, v: Array, step_size: float) -> Array:
        return x + step_size * v

    def paired_sq_distance(self, x: Array, y: Array) -> Array:
        return jnp.sum(jnp.square(y - x), axis=tuple(range(1, x.ndim)))


def _validate_parameters(metric_alpha: float, smooth_tau: float) -> None:
    if metric_alpha < 0.0:
        raise ValueError("metric_alpha must be non-negative")
    if smooth_tau < 0.0:
        raise ValueError("smooth_tau must be non-negative")


class HodgeCochainGeometry(eqx.Module):
    """Dense Hodge--Sobolev geometry for real-valued fixed-rank cochains."""

    cell_metric: Array
    smoother: Array
    cells: int = eqx.field(static=True)

    def __init__(
        self,
        laplacian: Array,
        *,
        mass: Array | None = None,
        metric_alpha: float = 0.1,
        smooth_tau: float = 0.5,
        coordinate_basis: Array | None = None,
    ) -> None:
        _validate_parameters(metric_alpha, smooth_tau)
        laplacian = jnp.asarray(laplacian, dtype=jnp.float32)
        if laplacian.ndim != 2 or laplacian.shape[0] != laplacian.shape[1]:
            raise ValueError("laplacian must be a square matrix")
        self.cells = int(laplacian.shape[0])
        if mass is None:
            mass = jnp.ones((self.cells,), dtype=laplacian.dtype)
        else:
            mass = jnp.asarray(mass, dtype=laplacian.dtype)
        if mass.shape != (self.cells,) or bool(jnp.any(mass <= 0.0)):
            raise ValueError("mass must contain one positive value per cell")

        cell_metric = hodge_sobolev_metric(laplacian, mass, metric_alpha)
        smoother = hodge_heat_kernel(laplacian, mass, smooth_tau)
        if coordinate_basis is not None:
            coordinate_basis = jnp.asarray(coordinate_basis, dtype=laplacian.dtype)
            if coordinate_basis.shape != laplacian.shape:
                raise ValueError("coordinate_basis must match the laplacian")
            cell_metric = coordinate_basis.T @ cell_metric @ coordinate_basis
            smoother = coordinate_basis.T @ smoother @ coordinate_basis
        self.cell_metric = cell_metric
        self.smoother = smoother

    def _cell_axis(self, x: Array) -> int:
        if x.shape[-1] == self.cells:
            return x.ndim - 1
        if x.ndim >= 2 and x.shape[-2] == self.cells:
            return x.ndim - 2
        raise ValueError(
            f"expected a cochain axis of length {self.cells}, got {x.shape}"
        )

    def _apply_cell_matrix(self, matrix: Array, x: Array) -> Array:
        cell_axis = self._cell_axis(x)
        moved = jnp.moveaxis(x, cell_axis, -1)
        applied = jnp.einsum("cd,...d->...c", matrix, moved)
        return jnp.moveaxis(applied, -1, cell_axis)

    def _sq_norm(self, tangent: Array, *, leading_ndim: int) -> Array:
        cell_axis = self._cell_axis(tangent)
        moved = jnp.moveaxis(tangent, cell_axis, -1)
        sq_norm = jnp.einsum("...c,cd,...d->...", moved, self.cell_metric, moved)
        if sq_norm.ndim > leading_ndim:
            sq_norm = jnp.sum(sq_norm, axis=tuple(range(leading_ndim, sq_norm.ndim)))
        return sq_norm

    def displacement(self, x: Array, y: Array) -> Array:
        return self._apply_cell_matrix(self.smoother, y[None, ...] - x[:, None, ...])

    def distance(self, x: Array, y: Array, eps: float = 1e-8) -> Array:
        sq_dist = self._sq_norm(y[None, ...] - x[:, None, ...], leading_ndim=2)
        return jnp.sqrt(jnp.maximum(sq_dist, eps))

    def update(self, x: Array, v: Array, step_size: float) -> Array:
        return x + step_size * v

    def paired_sq_distance(self, x: Array, y: Array) -> Array:
        return self._sq_norm(y - x, leading_ndim=1)


class SpectralHodgeCochainGeometry(eqx.Module):
    """Hodge--Sobolev geometry in an orthonormal Laplacian eigenbasis."""

    metric: Array
    smoother: Array
    cells: int = eqx.field(static=True)

    def __init__(
        self,
        eigenvalues: Array,
        *,
        metric_alpha: float = 0.1,
        smooth_tau: float = 0.5,
    ) -> None:
        _validate_parameters(metric_alpha, smooth_tau)
        eigenvalues = jnp.asarray(eigenvalues, dtype=jnp.float32)
        if eigenvalues.ndim != 1 or eigenvalues.size == 0:
            raise ValueError("eigenvalues must be a non-empty vector")
        eigenvalues = jnp.maximum(eigenvalues, 0.0)
        self.cells = int(eigenvalues.size)
        self.metric = 1.0 + metric_alpha * eigenvalues
        self.smoother = jnp.exp(-smooth_tau * eigenvalues)

    def _check_shape(self, x: Array) -> None:
        if x.shape[-1] != self.cells:
            raise ValueError(
                f"expected a final spectral axis of length {self.cells}, got {x.shape}"
            )

    def displacement(self, x: Array, y: Array) -> Array:
        self._check_shape(x)
        self._check_shape(y)
        return (y[None, ...] - x[:, None, ...]) * self.smoother

    def distance(self, x: Array, y: Array, eps: float = 1e-8) -> Array:
        displacement = y[None, ...] - x[:, None, ...]
        self._check_shape(displacement)
        return jnp.sqrt(
            jnp.maximum(jnp.sum(jnp.square(displacement) * self.metric, axis=-1), eps)
        )

    def update(self, x: Array, v: Array, step_size: float) -> Array:
        return x + step_size * v

    def paired_sq_distance(self, x: Array, y: Array) -> Array:
        displacement = y - x
        self._check_shape(displacement)
        return jnp.sum(jnp.square(displacement) * self.metric, axis=-1)


def hodge_heat_kernel(laplacian: Array, mass: Array, tau: float) -> Array:
    """Construct ``exp(-tau Delta)`` for a diagonally self-adjoint Laplacian."""

    if tau < 0.0:
        raise ValueError("tau must be non-negative")
    mass = jnp.asarray(mass, dtype=laplacian.dtype)
    if mass.shape != (laplacian.shape[0],) or bool(jnp.any(mass <= 0.0)):
        raise ValueError("mass must contain one positive value per cell")
    sqrt_mass = jnp.sqrt(mass)
    inv_sqrt_mass = 1.0 / sqrt_mass
    symmetric = sqrt_mass[:, None] * laplacian * inv_sqrt_mass[None, :]
    symmetric = 0.5 * (symmetric + symmetric.T)
    eigenvalues, eigenvectors = jnp.linalg.eigh(symmetric)
    heat = (
        eigenvectors * jnp.exp(-tau * jnp.maximum(eigenvalues, 0.0))
    ) @ eigenvectors.T
    heat = 0.5 * (heat + heat.T)
    return inv_sqrt_mass[:, None] * heat * sqrt_mass[None, :]


def hodge_sobolev_metric(laplacian: Array, mass: Array, metric_alpha: float) -> Array:
    """Construct the dense cell metric ``M + alpha M Delta``."""

    if metric_alpha < 0.0:
        raise ValueError("metric_alpha must be non-negative")
    weighted_laplacian = mass[:, None] * laplacian
    metric = jnp.diag(mass) + 0.5 * metric_alpha * (
        weighted_laplacian + weighted_laplacian.T
    )
    return 0.5 * (metric + metric.T)


def make_diagonal_gaussian_sampler(mean: Array, std: Array) -> SourceSampler:
    """Return a coordinatewise Gaussian sampler in the active frame."""

    mean = jnp.asarray(mean)
    std = jnp.asarray(std)
    if mean.shape != std.shape or mean.ndim == 0:
        raise ValueError("mean and std must be same-shaped feature arrays")
    if bool(jnp.any(std < 0.0)):
        raise ValueError("std must be non-negative")

    def sampler(
        key: Array, n_samples: int, sample_shape: tuple[int, ...], dtype: jnp.dtype
    ) -> Array:
        if n_samples <= 0:
            raise ValueError("n_samples must be positive")
        if sample_shape != mean.shape:
            raise ValueError(
                f"Gaussian sample shape {mean.shape} does not match {sample_shape}"
            )
        noise = jr.normal(key, (n_samples, *sample_shape), dtype=dtype)
        return mean.astype(dtype) + std.astype(dtype) * noise

    return sampler
