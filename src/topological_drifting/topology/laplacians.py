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
