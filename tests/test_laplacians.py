"""Linear-algebra checks for the retained paper operators."""

from __future__ import annotations

import numpy as np
import pytest

from topological_drifting.data.datasets import (
    load_brain_laplacian,
    load_earthquake_laplacian,
    load_traffic_laplacian,
)
from topological_drifting.topology import infer_self_adjoint_mass, symmetric_laplacian


def test_mass_inference_recovers_a_diagonally_self_adjoint_operator() -> None:
    symmetric = np.asarray([[1.0, -0.5, 0.0], [-0.5, 1.0, -0.25], [0.0, -0.25, 1.0]])
    true_mass = np.asarray([1.0, 0.5, 2.0])
    operator = symmetric / np.sqrt(true_mass[:, None]) * np.sqrt(true_mass[None, :])
    mass = infer_self_adjoint_mass(operator)
    transformed = symmetric_laplacian(operator, mass)
    assert np.allclose(transformed, transformed.T)
    assert np.allclose(np.linalg.eigvalsh(transformed), np.linalg.eigvalsh(symmetric))


@pytest.mark.parametrize(
    "operator",
    [
        np.ones((2, 3)),
        np.asarray([[0.0, -1.0], [1.0, 0.0]]),
        np.asarray([[0.0, 1.0], [0.0, 0.0]]),
    ],
)
def test_mass_inference_rejects_invalid_operators(operator: np.ndarray) -> None:
    with pytest.raises(ValueError):
        infer_self_adjoint_mass(operator)


@pytest.mark.parametrize("loader", [load_brain_laplacian, load_earthquake_laplacian])
def test_shipped_vertex_laplacians_are_symmetric_psd(loader) -> None:
    operator = loader()
    assert np.allclose(operator, operator.T, atol=1e-7)
    tolerance = 1e-7 * max(1.0, float(np.linalg.norm(operator, ord=2)))
    assert np.linalg.eigvalsh(0.5 * (operator + operator.T))[0] >= -tolerance


def test_shipped_traffic_operator_is_self_adjoint_and_psd_in_its_mass() -> None:
    operator = load_traffic_laplacian()
    mass = infer_self_adjoint_mass(operator)
    transformed = symmetric_laplacian(operator, mass)
    tolerance = 1e-7 * max(1.0, float(np.linalg.norm(transformed, ord=2)))
    assert np.allclose(mass[:, None] * operator, operator.T * mass[None, :])
    assert np.linalg.eigvalsh(transformed)[0] >= -tolerance
