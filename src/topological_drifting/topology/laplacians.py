"""Linear-algebra helpers for diagonally self-adjoint Hodge operators."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def infer_self_adjoint_mass(
    operator: ArrayLike,
    *,
    atol: float = 1e-12,
    rtol: float = 1e-9,
) -> NDArray[np.float64]:
    """Recover a positive diagonal mass M satisfying M L = L.T M."""

    matrix = np.asarray(operator, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("operator must be a square matrix")
    if not np.isfinite(matrix).all():
        raise ValueError("operator must contain only finite values")

    support = np.abs(matrix) > atol
    np.fill_diagonal(support, False)
    if not np.array_equal(support, support.T):
        raise ValueError("operator has asymmetric off-diagonal support")

    log_mass = np.full(matrix.shape[0], np.nan)
    for root in range(matrix.shape[0]):
        if np.isfinite(log_mass[root]):
            continue
        log_mass[root] = 0.0
        component = [root]
        stack = [root]
        while stack:
            row = stack.pop()
            for column in np.flatnonzero(support[row]):
                forward = matrix[row, column]
                reverse = matrix[column, row]
                if forward * reverse <= 0.0:
                    raise ValueError("operator is not positively symmetrizable")
                candidate = log_mass[row] + np.log(abs(forward)) - np.log(abs(reverse))
                if not np.isfinite(log_mass[column]):
                    log_mass[column] = candidate
                    component.append(int(column))
                    stack.append(int(column))
                elif not np.isclose(
                    log_mass[column],
                    candidate,
                    atol=atol,
                    rtol=rtol,
                ):
                    raise ValueError("operator violates diagonal detailed balance")
        indices = np.asarray(component)
        log_mass[indices] -= np.max(log_mass[indices])

    mass = np.exp(log_mass)
    weighted = mass[:, None] * matrix
    if not np.allclose(weighted, weighted.T, atol=atol, rtol=rtol):
        raise ValueError("inferred mass does not make the operator self-adjoint")
    return mass


def symmetric_laplacian(
    operator: ArrayLike,
    mass: ArrayLike,
) -> NDArray[np.float64]:
    """Return the symmetric similarity transform M^(1/2) L M^(-1/2)."""

    matrix = np.asarray(operator, dtype=np.float64)
    mass_array = np.asarray(mass, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("operator must be a square matrix")
    if mass_array.shape != (matrix.shape[0],) or np.any(mass_array <= 0.0):
        raise ValueError("mass must contain one positive value per coordinate")
    sqrt_mass = np.sqrt(mass_array)
    symmetric = sqrt_mass[:, None] * matrix / sqrt_mass[None, :]
    if not np.allclose(symmetric, symmetric.T, atol=1e-10, rtol=1e-8):
        raise ValueError("operator is not self-adjoint under the supplied mass")
    return 0.5 * (symmetric + symmetric.T)
