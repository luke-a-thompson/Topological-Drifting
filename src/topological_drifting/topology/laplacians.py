"""Generic Laplacian constructions shared by the canonical dataloaders.

These functions are deliberately dataset-agnostic: they take a raw operator
(an adjacency matrix for graphs, a node-edge incidence ``B1`` for Hodge) and
produce a requested Laplacian variant. Datasets that ship only a precomputed
operator (and no recoverable raw structure) serve that operator directly
instead of calling into this module.

Reproduction notes verified against the shipped artifacts:

- ``comb_unnorm`` is exactly ``D - A``.
- ``comb`` is the spectrally scaled combinatorial Laplacian ``(D - A) / lambda_max``
  (matches ``brain/lapComb.mat``).
- ``sym`` is ``I - D^{-1/2} A D^{-1/2}`` with isolated nodes mapped to zero rows
  (matches ``earthquakes`` stored Laplacian).
- ``rw`` is ``I - D^{-1} A`` with the same isolated-node convention.
- ``hodge`` (unnormalized) is ``B1^T B1`` for a complex without filled 2-cells.
"""

from __future__ import annotations

from typing import Literal

import jax.numpy as jnp
import numpy as np
from jax import Array

GraphLaplacianKind = Literal["comb_unnorm", "comb", "sym", "rw"]

_GRAPH_KINDS: tuple[GraphLaplacianKind, ...] = ("comb_unnorm", "comb", "sym", "rw")


def _as_float(value: Array) -> Array:
    return jnp.asarray(value, dtype=jnp.float64)


def adjacency_from_comb_unnorm(laplacian: Array) -> Array:
    """Recover the adjacency ``A`` from a combinatorial Laplacian ``D - A``."""

    laplacian = _as_float(laplacian)
    adjacency = -laplacian
    return adjacency - jnp.diag(jnp.diag(adjacency))


def _safe_pow(values: Array, power: float) -> Array:
    """Raise positive entries to ``power``; map non-positive entries to zero."""

    values = _as_float(values)
    positive = values > 0.0
    safe = jnp.where(positive, values, 1.0)
    return jnp.where(positive, safe**power, 0.0)


def graph_laplacian(adjacency: Array, kind: GraphLaplacianKind = "comb_unnorm") -> Array:
    """Build a rank-0 graph Laplacian of the requested ``kind`` from ``A``.

    Isolated nodes (zero degree) produce all-zero rows for the normalized
    variants, matching the shipped earthquakes Laplacian.
    """

    adjacency = _as_float(adjacency)
    degree = jnp.sum(adjacency, axis=1)
    diag_degree = jnp.diag(degree)
    connected = degree > 0.0

    if kind == "comb_unnorm":
        return diag_degree - adjacency
    if kind == "comb":
        combinatorial = diag_degree - adjacency
        eigvals = jnp.linalg.eigvalsh(0.5 * (combinatorial + combinatorial.T))
        return combinatorial / jnp.max(eigvals)
    if kind == "sym":
        inv_sqrt = _safe_pow(degree, -0.5)
        normalized = inv_sqrt[:, None] * adjacency * inv_sqrt[None, :]
        return jnp.diag(connected.astype(adjacency.dtype)) - normalized
    if kind == "rw":
        inv = _safe_pow(degree, -1.0)
        normalized = inv[:, None] * adjacency
        return jnp.diag(connected.astype(adjacency.dtype)) - normalized
    raise ValueError(f"Unknown graph Laplacian kind: {kind!r}. Use one of {_GRAPH_KINDS}.")


def hodge_laplacian(incidence_b1: Array) -> Array:
    """Build the (unnormalized) edge Hodge Laplacian ``B1^T B1``.

    Valid when the complex has no filled 2-cells, so the upper term vanishes.
    """

    incidence_b1 = _as_float(incidence_b1)
    return incidence_b1.T @ incidence_b1


def infer_self_adjoint_mass(
    laplacian: Array | np.ndarray,
    *,
    atol: float = 1e-12,
    rtol: float = 1e-9,
) -> np.ndarray:
    """Infer diagonal masses ``M`` satisfying ``M L = L.T M``.

    Random-walk-normalized graph and Hodge Laplacians need not be symmetric in
    the standard Euclidean coordinates. They are instead self-adjoint in a
    weighted inner product. This routine recovers a positive diagonal mass from
    pairwise detailed balance. Each connected component is normalized
    independently; that arbitrary scale cancels from the corresponding
    symmetric similarity transform.
    """

    operator = np.asarray(laplacian, dtype=np.float64)
    if operator.ndim != 2 or operator.shape[0] != operator.shape[1]:
        raise ValueError("laplacian must be a square matrix.")
    if not np.isfinite(operator).all():
        raise ValueError("laplacian must contain only finite values.")

    support = np.abs(operator) > atol
    np.fill_diagonal(support, False)
    if not np.array_equal(support, support.T):
        raise ValueError("laplacian must have symmetric off-diagonal support.")

    size = operator.shape[0]
    log_mass = np.full(size, np.nan, dtype=np.float64)
    for root in range(size):
        if np.isfinite(log_mass[root]):
            continue
        log_mass[root] = 0.0
        component = [root]
        stack = [root]
        while stack:
            row = stack.pop()
            for column in np.flatnonzero(support[row]):
                forward = operator[row, column]
                reverse = operator[column, row]
                if forward * reverse <= 0.0:
                    raise ValueError(
                        "laplacian is not diagonally symmetrizable with "
                        "positive masses."
                    )
                candidate = (
                    log_mass[row]
                    + np.log(np.abs(forward))
                    - np.log(np.abs(reverse))
                )
                if not np.isfinite(log_mass[column]):
                    log_mass[column] = candidate
                    component.append(int(column))
                    stack.append(int(column))
                elif not np.isclose(
                    log_mass[column], candidate, atol=atol, rtol=rtol
                ):
                    raise ValueError(
                        "laplacian does not satisfy diagonal detailed balance."
                    )

        component_index = np.asarray(component, dtype=np.int64)
        log_mass[component_index] -= np.max(log_mass[component_index])

    mass = np.exp(log_mass)
    weighted = mass[:, None] * operator
    if not np.allclose(weighted, weighted.T, atol=atol, rtol=rtol):
        raise ValueError("inferred mass does not make the laplacian self-adjoint.")
    return mass


def symmetric_laplacian(
    laplacian: Array | np.ndarray,
    mass: Array | np.ndarray,
    *,
    atol: float = 1e-12,
    rtol: float = 1e-9,
) -> np.ndarray:
    """Return the mass-orthonormal form ``M^(1/2) L M^(-1/2)``."""

    operator = np.asarray(laplacian, dtype=np.float64)
    mass = np.asarray(mass, dtype=np.float64)
    if operator.ndim != 2 or operator.shape[0] != operator.shape[1]:
        raise ValueError("laplacian must be a square matrix.")
    if mass.shape != (operator.shape[0],):
        raise ValueError("mass must have one positive entry per Laplacian row.")
    if not np.isfinite(mass).all() or np.any(mass <= 0.0):
        raise ValueError("mass entries must be finite and positive.")

    sqrt_mass = np.sqrt(mass)
    symmetric = sqrt_mass[:, None] * operator / sqrt_mass[None, :]
    if not np.allclose(symmetric, symmetric.T, atol=atol, rtol=rtol):
        raise ValueError("laplacian is not self-adjoint under the supplied mass.")
    return 0.5 * (symmetric + symmetric.T)
