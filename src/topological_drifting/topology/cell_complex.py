"""Dense diagonal-Hodge cell-complex utilities.

The first implementation is intentionally small: incidence matrices are dense
JAX arrays and Hodge stars are positive diagonal vectors. That is enough for
fixed graph and small simplicial-complex domains while preserving the DEC
identities the larger implementation will rely on.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations

import jax.numpy as jnp
import numpy as np
from jax import Array


def _as_float_array(value: Array | np.ndarray | Sequence[float]) -> Array:
    return jnp.asarray(value, dtype=jnp.float32)


def _apply_left(matrix: Array, x: Array) -> Array:
    """Apply ``matrix`` to the cell axis of a cochain tensor."""

    return jnp.einsum("oi,...ic->...oc", matrix, x)


def _mass_shape(mass: Array, x: Array) -> tuple[int, ...]:
    return (1,) * (x.ndim - 2) + (mass.shape[0], 1)


@dataclass(frozen=True)
class CellComplex:
    """Finite oriented complex with diagonal Hodge stars.

    Attributes:
        cell_counts: Number of cells per rank.
        incidence: ``B[k]`` has shape ``[n_{k-1}, n_k]``.
        mass: Positive diagonal Hodge/mass entries per rank.
    """

    cell_counts: Mapping[int, int]
    incidence: Mapping[int, Array]
    mass: Mapping[int, Array]

    def __post_init__(self) -> None:
        cell_counts = {int(k): int(v) for k, v in self.cell_counts.items()}
        incidence = {int(k): _as_float_array(v) for k, v in self.incidence.items()}
        mass = {int(k): _as_float_array(v) for k, v in self.mass.items()}

        for k, count in cell_counts.items():
            if count < 1:
                raise ValueError(f"rank {k} must contain at least one cell.")
            if k not in mass:
                mass[k] = jnp.ones((count,), dtype=jnp.float32)
            if mass[k].shape != (count,):
                raise ValueError(
                    f"mass[{k}] must have shape {(count,)}, got {mass[k].shape}."
                )
            if bool(jnp.any(mass[k] <= 0.0)):
                raise ValueError(f"mass[{k}] must be strictly positive.")

        for k, boundary in incidence.items():
            expected = (cell_counts[k - 1], cell_counts[k])
            if boundary.shape != expected:
                raise ValueError(
                    f"incidence[{k}] must have shape {expected}, got {boundary.shape}."
                )

        object.__setattr__(self, "cell_counts", cell_counts)
        object.__setattr__(self, "incidence", incidence)
        object.__setattr__(self, "mass", mass)

    @classmethod
    def from_zero_cells(
        cls,
        num_cells: int,
        *,
        mass: Sequence[float] | np.ndarray | None = None,
    ) -> CellComplex:
        """Build a zero-dimensional complex."""

        if num_cells < 1:
            raise ValueError("num_cells must be positive.")
        return cls(
            cell_counts={0: num_cells},
            incidence={},
            mass={
                0: _as_float_array(
                    np.ones(num_cells, dtype=np.float32) if mass is None else mass
                )
            },
        )

    @classmethod
    def from_graph_edges(
        cls,
        num_nodes: int,
        edges: Sequence[tuple[int, int]] | np.ndarray,
        *,
        node_mass: Sequence[float] | np.ndarray | None = None,
        edge_mass: Sequence[float] | np.ndarray | None = None,
    ) -> CellComplex:
        """Build a one-dimensional complex from oriented graph edges.

        Each edge ``(tail, head)`` is oriented from ``tail`` to ``head``. The
        boundary convention is ``head - tail``, so ``d_0 f`` evaluates to
        ``f[head] - f[tail]`` on that edge.
        """

        if num_nodes < 1:
            raise ValueError("num_nodes must be positive.")

        edges_np = np.asarray(edges, dtype=np.int32)
        if edges_np.ndim != 2 or edges_np.shape[1] != 2:
            raise ValueError("edges must have shape [n_edges, 2].")
        if np.any(edges_np < 0) or np.any(edges_np >= num_nodes):
            raise ValueError("edge endpoint out of range.")

        boundary = np.zeros((num_nodes, edges_np.shape[0]), dtype=np.float32)
        for edge_idx, (tail, head) in enumerate(edges_np):
            if tail == head:
                raise ValueError("self edges are not valid cells.")
            boundary[tail, edge_idx] = -1.0
            boundary[head, edge_idx] = 1.0

        return cls(
            cell_counts={0: num_nodes, 1: int(edges_np.shape[0])},
            incidence={1: jnp.asarray(boundary)},
            mass={
                0: _as_float_array(
                    np.ones(num_nodes, dtype=np.float32)
                    if node_mass is None
                    else node_mass
                ),
                1: _as_float_array(
                    np.ones(edges_np.shape[0], dtype=np.float32)
                    if edge_mass is None
                    else edge_mass
                ),
            },
        )

    @classmethod
    def from_simplices(
        cls,
        maximal_simplices: Iterable[Sequence[int]],
        *,
        mass: Mapping[int, Sequence[float] | np.ndarray] | None = None,
    ) -> CellComplex:
        """Build the oriented simplicial closure of sorted maximal simplices.

        Simplices are canonicalised by sorting vertex ids, so the orientation is
        the increasing vertex order. This is deliberately conservative; custom
        polygonal or polyhedral cell orientations should be represented by
        explicitly supplied incidence matrices in a later sparse implementation.
        """

        closure: dict[int, set[tuple[int, ...]]] = {}
        for simplex in maximal_simplices:
            vertices = tuple(sorted(int(v) for v in simplex))
            if len(set(vertices)) != len(vertices):
                raise ValueError(f"simplex has duplicate vertices: {simplex}.")
            if not vertices:
                raise ValueError("simplices must be non-empty.")
            for rank in range(len(vertices)):
                closure.setdefault(rank, set()).update(
                    tuple(face)
                    for face in combinations(vertices, rank + 1)
                )

        if not closure:
            raise ValueError("at least one simplex is required.")

        cells = {rank: sorted(rank_cells) for rank, rank_cells in closure.items()}
        cell_counts = {rank: len(rank_cells) for rank, rank_cells in cells.items()}
        cell_index = {
            rank: {cell: idx for idx, cell in enumerate(rank_cells)}
            for rank, rank_cells in cells.items()
        }

        incidence = {}
        for rank in range(1, max(cells) + 1):
            boundary = np.zeros(
                (cell_counts[rank - 1], cell_counts[rank]), dtype=np.float32
            )
            for col, simplex in enumerate(cells[rank]):
                for delete_idx in range(rank + 1):
                    face = simplex[:delete_idx] + simplex[delete_idx + 1 :]
                    sign = -1.0 if delete_idx % 2 else 1.0
                    boundary[cell_index[rank - 1][face], col] = sign
            incidence[rank] = jnp.asarray(boundary)

        mass_by_rank = {}
        supplied_mass = {} if mass is None else dict(mass)
        for rank, count in cell_counts.items():
            mass_by_rank[rank] = _as_float_array(
                supplied_mass.get(rank, np.ones(count, dtype=np.float32))
            )

        return cls(cell_counts=cell_counts, incidence=incidence, mass=mass_by_rank)

    @property
    def ranks(self) -> tuple[int, ...]:
        return tuple(sorted(self.cell_counts))

    @property
    def max_rank(self) -> int:
        return max(self.cell_counts)

    def boundary(self, rank: int) -> Array:
        """Return ``B_rank`` with shape ``[n_{rank-1}, n_rank]``."""

        return self.incidence[rank]

    def coboundary(self, rank: int, x: Array) -> Array:
        """Apply ``d_rank: C^rank -> C^{rank+1}``."""

        boundary = self.incidence[rank + 1]
        return _apply_left(boundary.T, x)

    def codifferential(self, rank: int, x: Array) -> Array:
        """Apply ``delta_rank: C^rank -> C^{rank-1}``.

        The adjoint relation is implemented as
        ``M_{rank-1} delta x = B_rank M_rank x``.
        """

        boundary = self.incidence[rank]
        weighted = x * self.mass[rank].reshape(_mass_shape(self.mass[rank], x))
        lowered = _apply_left(boundary, weighted)
        return lowered / self.mass[rank - 1].reshape(
            _mass_shape(self.mass[rank - 1], lowered)
        )

    def laplacian_up(self, rank: int, x: Array) -> Array:
        """Apply the upper Hodge Laplacian ``delta_{k+1} d_k``."""

        if rank + 1 not in self.incidence:
            return jnp.zeros_like(x)
        return self.codifferential(rank + 1, self.coboundary(rank, x))

    def laplacian_down(self, rank: int, x: Array) -> Array:
        """Apply the lower Hodge Laplacian ``d_{k-1} delta_k``."""

        if rank not in self.incidence:
            return jnp.zeros_like(x)
        return self.coboundary(rank - 1, self.codifferential(rank, x))

    def laplacian(self, rank: int, x: Array) -> Array:
        """Apply the Hodge Laplacian on rank-``k`` cochains."""

        return self.laplacian_up(rank, x) + self.laplacian_down(rank, x)

    def dense_laplacian(self, rank: int) -> Array:
        """Materialise the rank-``k`` Laplacian as a dense left operator."""

        basis = jnp.eye(self.cell_counts[rank], dtype=jnp.float32)
        return self.laplacian(rank, basis)

    def mass_matrix(self, rank: int) -> Array:
        return jnp.diag(self.mass[rank])

    def boundary_residuals(self) -> dict[int, float]:
        """Return max-norm residuals for ``B_{k-1} B_k = 0``."""

        residuals = {}
        for rank in range(2, self.max_rank + 1):
            if rank in self.incidence and rank - 1 in self.incidence:
                residual = self.incidence[rank - 1] @ self.incidence[rank]
                residuals[rank] = float(jnp.max(jnp.abs(residual)))
        return residuals

    def assert_boundary_identities(self, atol: float = 0.0) -> None:
        """Raise if any boundary-of-boundary identity fails."""

        for rank, residual in self.boundary_residuals().items():
            if residual > atol:
                raise ValueError(
                    f"boundary identity failed at rank {rank}: max residual {residual}."
                )

    def cochain_inner(self, rank: int, x: Array, y: Array) -> Array:
        """Compute a diagonal-Hodge inner product over cells and channels."""

        mass = self.mass[rank].reshape(_mass_shape(self.mass[rank], x))
        return jnp.sum(x * mass * y, axis=(-2, -1))
