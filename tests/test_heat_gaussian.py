"""The heat Gaussian prior must sample from ``N(0, exp(-kappa L))``."""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import jax.random as jr
import numpy as np

from topological_drifting.topology import graph_laplacian
from topological_drifting.train.drift_geometries import sample_heat_gaussian

# Small path graph 0-1-2-3 as a reusable test operator.
_ADJ = jnp.asarray(
    [
        [0.0, 1.0, 0.0, 0.0],
        [1.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 0.0],
    ]
)
_L = graph_laplacian(_ADJ, "comb_unnorm")


def test_shape_and_determinism() -> None:
    key = jr.PRNGKey(0)
    samples = sample_heat_gaussian(key, _L, 16, kappa=2.0)
    assert samples.shape == (16, 4)
    assert np.array_equal(samples, sample_heat_gaussian(key, _L, 16, kappa=2.0))


def test_empirical_covariance_matches_heat_kernel() -> None:
    kappa = 1.5
    samples = sample_heat_gaussian(jr.PRNGKey(1), _L, 400_000, kappa=kappa)
    empirical = np.cov(np.asarray(samples), rowvar=False)
    eigvals, eigvecs = jnp.linalg.eigh(_L)
    expected = (eigvecs * jnp.exp(-kappa * eigvals)) @ eigvecs.T
    assert np.allclose(empirical, np.asarray(expected), atol=2e-2)


def test_kappa_zero_is_standard_gaussian() -> None:
    samples = sample_heat_gaussian(jr.PRNGKey(2), _L, 400_000, kappa=0.0)
    empirical = np.cov(np.asarray(samples), rowvar=False)
    assert np.allclose(empirical, np.eye(4), atol=2e-2)
