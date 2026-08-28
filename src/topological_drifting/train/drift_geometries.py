from typing import Callable, Protocol

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
from jax import Array

from topological_drifting.topology import CellComplex
from topological_drifting.train.groups import Group

SourceSampler = Callable[[Array, int, tuple[int, ...], jnp.dtype], Array]


class DriftGeometry(Protocol):
    """Operations the drifting loss requires of a geometry.

    ``distance``/``displacement`` build the drift field; ``update`` retracts a
    tangent drift onto the manifold and ``paired_sq_distance`` measures the
    squared geodesic gap between paired points.
    """

    def distance(self, x: Array, y: Array) -> Array: ...
    def displacement(self, x: Array, y: Array) -> Array: ...
    def update(self, x: Array, v: Array, step_size: float) -> Array: ...
    def paired_sq_distance(self, x: Array, y: Array) -> Array: ...


class EuclideanGeometry(eqx.Module):
    """Standard Euclidean geometry for flat signal vectors."""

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


class HodgeCochainGeometry(eqx.Module):
    """Topology-aware Euclidean geometry for real-valued rank-k cochains.

    Signals may be scalar cochains with shape ``[batch, n_cells]`` or
    multi-channel cochains with shape ``[batch, n_cells, ...]``. The update stays
    Euclidean, while distances and paired gaps are measured with a Hodge/Sobolev
    metric and drift displacements can be heat-smoothed over the cell axis.
    """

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
    ):
        laplacian = jnp.asarray(laplacian, dtype=jnp.float32)
        self.cells = int(laplacian.shape[0])
        if laplacian.shape != (self.cells, self.cells):
            raise ValueError("laplacian must be a square [n_cells, n_cells] array.")
        if mass is None:
            mass = jnp.ones((self.cells,), dtype=laplacian.dtype)
        else:
            mass = jnp.asarray(mass, dtype=laplacian.dtype)
        cell_metric = hodge_sobolev_metric(laplacian, mass, metric_alpha)
        smoother = hodge_heat_kernel(laplacian, mass, smooth_tau)
        if coordinate_basis is not None:
            coordinate_basis = jnp.asarray(coordinate_basis, dtype=laplacian.dtype)
            if coordinate_basis.shape != (self.cells, self.cells):
                raise ValueError(
                    "coordinate_basis must be a square matrix matching laplacian."
                )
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
            f"expected a cochain axis of length {self.cells}, got shape {x.shape}"
        )

    def _apply_cell_matrix(self, matrix: Array, x: Array) -> Array:
        cell_axis = self._cell_axis(x)
        moved = jnp.moveaxis(x, cell_axis, -1)
        applied = jnp.einsum("cd,...d->...c", matrix, moved)
        return jnp.moveaxis(applied, -1, cell_axis)

    def _sq_norm(self, tangent: Array, *, leading_ndim: int) -> Array:
        cell_axis = self._cell_axis(tangent)
        moved = jnp.moveaxis(tangent, cell_axis, -1)
        sq = jnp.einsum("...c,cd,...d->...", moved, self.cell_metric, moved)
        if sq.ndim > leading_ndim:
            sq = jnp.sum(sq, axis=tuple(range(leading_ndim, sq.ndim)))
        return sq

    def displacement(self, x: Array, y: Array) -> Array:
        disp = y[None, ...] - x[:, None, ...]
        return self._apply_cell_matrix(self.smoother, disp)

    def distance(self, x: Array, y: Array, eps: float = 1e-8) -> Array:
        disp = y[None, ...] - x[:, None, ...]
        sq_dist = self._sq_norm(disp, leading_ndim=2)
        return jnp.sqrt(jnp.maximum(sq_dist, eps))

    def update(self, x: Array, v: Array, step_size: float) -> Array:
        return x + step_size * v

    def paired_sq_distance(self, x: Array, y: Array) -> Array:
        return self._sq_norm(y - x, leading_ndim=1)


class SpectralHodgeCochainGeometry(eqx.Module):
    """Hodge/Sobolev geometry in an orthonormal Laplacian eigenbasis.

    This is the low-rank form needed by the single-cell and ocean experiments:
    it stores only the retained eigenvalues instead of reconstructing a dense
    ambient Laplacian.
    """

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
        eigenvalues = jnp.asarray(eigenvalues, dtype=jnp.float32)
        if eigenvalues.ndim != 1 or eigenvalues.size == 0:
            raise ValueError("eigenvalues must be a non-empty vector.")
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
        disp = y[None, ...] - x[:, None, ...]
        self._check_shape(disp)
        sq_dist = jnp.sum(jnp.square(disp) * self.metric, axis=-1)
        return jnp.sqrt(jnp.maximum(sq_dist, eps))

    def update(self, x: Array, v: Array, step_size: float) -> Array:
        return x + step_size * v

    def paired_sq_distance(self, x: Array, y: Array) -> Array:
        disp = y - x
        self._check_shape(disp)
        return jnp.sum(jnp.square(disp) * self.metric, axis=-1)


class LowRankHodgeCochainGeometry(eqx.Module):
    """Ambient Hodge geometry backed by a truncated orthonormal eigensystem.

    This is the ambient-coordinate counterpart of
    :class:`SpectralHodgeCochainGeometry`.  It keeps the Euclidean metric and
    identity heat action on the unrepresented orthogonal complement, while
    applying the Hodge/Sobolev correction and heat smoothing on the retained
    modes.  It therefore avoids materialising a dense ambient Laplacian for
    meshes such as the 19,023-edge ocean complex.
    """

    basis: Array
    metric_correction: Array
    smoother_correction: Array
    cells: int = eqx.field(static=True)
    modes: int = eqx.field(static=True)

    def __init__(
        self,
        eigenvectors: Array,
        eigenvalues: Array,
        *,
        metric_alpha: float = 0.1,
        smooth_tau: float = 0.5,
    ) -> None:
        basis = jnp.asarray(eigenvectors, dtype=jnp.float32)
        eigenvalues = jnp.asarray(eigenvalues, dtype=jnp.float32)
        if basis.ndim != 2 or basis.shape[1] == 0:
            raise ValueError(
                "eigenvectors must have shape [ambient_cells, retained_modes]."
            )
        if eigenvalues.shape != (basis.shape[1],):
            raise ValueError("eigenvectors and eigenvalues have incompatible shapes.")
        if metric_alpha < 0.0 or smooth_tau < 0.0:
            raise ValueError("metric_alpha and smooth_tau must be non-negative.")

        eigenvalues = jnp.maximum(eigenvalues, 0.0)
        self.basis = basis
        self.metric_correction = metric_alpha * eigenvalues
        self.smoother_correction = jnp.exp(-smooth_tau * eigenvalues) - 1.0
        self.cells = int(basis.shape[0])
        self.modes = int(basis.shape[1])

    def _check_shape(self, x: Array) -> None:
        if x.shape[-1] != self.cells:
            raise ValueError(
                f"expected a final ambient axis of length {self.cells}, got {x.shape}"
            )

    def _analysis(self, x: Array) -> Array:
        return jnp.einsum("...c,cm->...m", x, self.basis)

    def _synthesis(self, coefficients: Array) -> Array:
        return jnp.einsum("...m,cm->...c", coefficients, self.basis)

    def displacement(self, x: Array, y: Array) -> Array:
        self._check_shape(x)
        self._check_shape(y)
        disp = y[None, ...] - x[:, None, ...]
        correction = self._analysis(disp) * self.smoother_correction
        return disp + self._synthesis(correction)

    def distance(self, x: Array, y: Array, eps: float = 1e-8) -> Array:
        self._check_shape(x)
        self._check_shape(y)
        disp = y[None, ...] - x[:, None, ...]
        spectral = self._analysis(disp)
        sq_dist = jnp.sum(jnp.square(disp), axis=-1)
        sq_dist = sq_dist + jnp.sum(
            jnp.square(spectral) * self.metric_correction, axis=-1
        )
        return jnp.sqrt(jnp.maximum(sq_dist, eps))

    def update(self, x: Array, v: Array, step_size: float) -> Array:
        return x + step_size * v

    def paired_sq_distance(self, x: Array, y: Array) -> Array:
        self._check_shape(x)
        self._check_shape(y)
        disp = y - x
        spectral = self._analysis(disp)
        return jnp.sum(jnp.square(disp), axis=-1) + jnp.sum(
            jnp.square(spectral) * self.metric_correction, axis=-1
        )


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
    # GPU matrix multiplication may use reduced-precision products. Restore
    # the exact symmetry required by the mass-self-adjoint similarity transform.
    heat_symmetric = 0.5 * (heat_symmetric + heat_symmetric.T)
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


def make_heat_gaussian_sampler(
    laplacian: Array,
    *,
    kappa: float = 2.0,
    mass: Array | None = None,
) -> SourceSampler:
    """Return a source sampler drawing ``x0`` from ``N(0, exp(-kappa L))``."""

    laplacian = jnp.asarray(laplacian)
    mass_array = None if mass is None else jnp.asarray(mass)

    def sampler(
        key: Array,
        n_samples: int,
        sample_shape: tuple[int, ...],
        dtype: jnp.dtype,
    ) -> Array:
        samples = sample_heat_gaussian(
            key, laplacian, n_samples, kappa=kappa, mass=mass_array
        )
        if tuple(samples.shape[1:]) != sample_shape:
            raise ValueError(
                f"heat Gaussian sample shape {tuple(samples.shape[1:])} "
                f"does not match target shape {sample_shape}"
            )
        return samples.astype(dtype)

    return sampler


def make_diagonal_gaussian_sampler(mean: Array, std: Array) -> SourceSampler:
    """Return a coordinatewise Gaussian sampler in the active frame."""

    mean = jnp.asarray(mean)
    std = jnp.asarray(std)
    if mean.shape != std.shape or mean.ndim == 0:
        raise ValueError("mean and std must be same-shaped feature arrays.")
    if bool(jnp.any(std < 0.0)):
        raise ValueError("std must be non-negative.")

    def sampler(
        key: Array,
        n_samples: int,
        sample_shape: tuple[int, ...],
        dtype: jnp.dtype,
    ) -> Array:
        if sample_shape != mean.shape:
            raise ValueError(
                f"Gaussian sample shape {mean.shape} does not match target shape "
                f"{sample_shape}"
            )
        noise = jr.normal(key, (n_samples, *sample_shape), dtype=dtype)
        return mean.astype(dtype) + std.astype(dtype) * noise

    return sampler


def hodge_sobolev_metric(
    laplacian: Array,
    mass: Array,
    metric_alpha: float,
) -> Array:
    """Construct ``M + alpha * M Delta`` as a dense cell metric."""

    mass_matrix = jnp.diag(mass)
    # Elementwise diagonal scaling is exact in float32. Dense diagonal
    # matmuls may use TF32 on GPU and needlessly perturb this sparse operation.
    weighted_laplacian = mass[:, None] * laplacian
    cell_metric = mass_matrix + metric_alpha * 0.5 * (
        weighted_laplacian + weighted_laplacian.T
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
    group: Group = eqx.field(static=True)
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
