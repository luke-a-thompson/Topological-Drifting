from typing import Callable

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
from jax import Array

from topological_drifting.topology import CellComplex


class DriftGeometry:
    """Domain-specific operations for drifting."""

    distance: Callable[[Array, Array, float], Array]
    displacement: Callable[[Array, Array], Array]
    update: Callable[[Array, Array, float], Array] | None = None


def hodge_heat_kernel(laplacian: Array, mass: Array, tau: float) -> Array:
    """Build ``exp(-tau Delta)`` for a diagonal-Hodge Laplacian."""

    mass = jnp.asarray(mass, dtype=laplacian.dtype)
    sqrt_mass = jnp.sqrt(mass)
    inv_sqrt_mass = 1.0 / sqrt_mass
    symmetric_laplacian = (
        sqrt_mass[:, None] * laplacian * inv_sqrt_mass[None, :]
    )
    symmetric_laplacian = 0.5 * (
        symmetric_laplacian + symmetric_laplacian.T
    )
    eigvals, eigvecs = jnp.linalg.eigh(symmetric_laplacian)
    heat_symmetric = (
        eigvecs * jnp.exp(-tau * jnp.maximum(eigvals, 0.0))
    ) @ eigvecs.T
    return inv_sqrt_mass[:, None] * heat_symmetric * sqrt_mass[None, :]


def sample_heat_gaussian(
    key: Array,
    laplacian: Array,
    n_samples: int,
    *,
    kappa: float = 2.0,
    mass: Array | None = None,
) -> Array:
    """Sample 0-cochains from the heat Gaussian prior ``N(0, exp(-kappa Delta))``.

    This is the topology-aware generative source ``x0`` used by Topological Flow
    Matching: low-frequency (small-eigenvalue) modes carry more variance while
    high-frequency modes are damped. ``kappa=0`` recovers the standard
    ``N(0, I)``. The covariance square root ``exp(-kappa Delta / 2)`` is exactly
    ``hodge_heat_kernel`` at half the smoothing time, so the prior reuses the
    same operator the geometry already builds.

    Returns an array of shape ``[n_samples, n_cells]``.
    """

    n_cells = laplacian.shape[0]
    if mass is None:
        mass = jnp.ones((n_cells,), dtype=laplacian.dtype)
    sqrt_cov = hodge_heat_kernel(laplacian, mass, 0.5 * kappa)
    noise = jr.normal(key, (n_samples, n_cells), dtype=laplacian.dtype)
    return noise @ sqrt_cov.T


def hodge_sobolev_metric(
    laplacian: Array,
    mass: Array,
    metric_alpha: float,
) -> Array:
    """Construct ``M + alpha * Delta`` as a dense 0-cell metric."""

    mass_matrix = jnp.diag(mass)
    cell_metric = mass_matrix + metric_alpha * 0.5 * (
        mass_matrix @ laplacian + laplacian.T @ mass_matrix
    )
    return 0.5 * (cell_metric + cell_metric.T)


class GroupValuedZeroCochainGeometry(eqx.Module):
    """Lie-group-valued 0-cochain geometry on a cell complex.

    Group elements have shape ``[batch, n_0, *group_shape]``. Tangent
    displacements have shape ``[batch, n_0, *tangent_shape]`` and are
    smoothed over the 0-cell axis by the rank-0 Hodge heat kernel.
    """

    cell_metric: Array
    smoother: Array
    group: object = eqx.field(static=True)
    cells: int = eqx.field(static=True)

    def __init__(
        self,
        complex_: CellComplex,
        *,
        group: object,
        metric_alpha: float = 0.1,
        smooth_tau: float = 0.5,
    ):
        laplacian = complex_.dense_laplacian(0)
        mass = complex_.mass[0]
        self.cell_metric = hodge_sobolev_metric(laplacian, mass, metric_alpha)
        self.smoother = hodge_heat_kernel(laplacian, mass, smooth_tau)
        self.group = group
        self.cells = complex_.cell_counts[0]

    def tangent_sq_norm(self, tangent: Array) -> Array:
        """Compute Hodge-weighted squared norms of tangent 0-cochains."""

        tangent_flat = tangent.reshape(*tangent.shape[:-1], -1)
        return jnp.einsum(
            "...ci,cd,...di->...",
            tangent_flat,
            self.cell_metric,
            tangent_flat,
        )

    def paired_sq_distance(self, x: Array, y: Array) -> Array:
        """Compute squared distances between paired group-valued 0-cochains."""

        rel = self.group.multiply(self.group.inverse(x), y)
        return self.tangent_sq_norm(self.group.log(rel))

    def displacement(self, x: Array, y: Array) -> Array:
        """Compute smoothed left-trivialized group displacements."""

        rel = self.group.multiply(
            self.group.inverse(x[:, None, ...]),
            y[None, :, ...],
        )
        tangent = self.group.log(rel)
        return jnp.einsum("ij,bnj...->bni...", self.smoother, tangent)

    def distance(self, x: Array, y: Array, eps: float = 1e-12) -> Array:
        """Compute pairwise Hodge-weighted tangent distances."""

        rel = self.group.multiply(
            self.group.inverse(x[:, None, ...]),
            y[None, :, ...],
        )
        tangent = self.group.log(rel)
        sq_dist = self.tangent_sq_norm(tangent)
        return jnp.sqrt(jnp.maximum(sq_dist, eps))

    def update(self, x: Array, v: Array, step_size: float) -> Array:
        """Update every 0-cell by right-multiplying the exponential map."""

        return self.group.multiply(x, self.group.exp(step_size * v))
