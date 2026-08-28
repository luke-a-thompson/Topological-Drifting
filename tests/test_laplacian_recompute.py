"""Gate tests: recomputed Laplacians must match the shipped artifacts.

These verify the compute-first paths reproduce the operators upstream ships,
where reproduction is mathematically possible. Variants that derive from raw
structure not present on disk (brain ``sym``/``rw``, the normalized traffic
Hodge Laplacian) are served from disk and are not asserted here.
"""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np
import scipy.io

from topological_drifting.data.datasets import (
    BrainDataset,
    EarthquakesDataset,
    TrafficDataset,
    _dataset_dir,
    load_earthquakes_laplacian,
    load_traffic_laplacian,
)
from topological_drifting.topology import (
    infer_self_adjoint_mass,
    symmetric_laplacian,
)


def test_brain_comb_unnorm_matches_shipped() -> None:
    data_dir = _dataset_dir("brain")
    shipped = np.asarray(
        scipy.io.loadmat(data_dir / "lapComb_unnormalized.mat")["LComb"], dtype=np.float64
    )
    computed = BrainDataset().laplacian("comb_unnorm")
    assert np.allclose(computed, shipped)


def test_brain_comb_matches_shipped() -> None:
    data_dir = _dataset_dir("brain")
    shipped = np.asarray(scipy.io.loadmat(data_dir / "lapComb.mat")["LComb"], dtype=np.float64)
    computed = BrainDataset().laplacian("comb")
    assert np.allclose(computed, shipped)


def test_earthquakes_sym_matches_shipped() -> None:
    shipped = load_earthquakes_laplacian()
    computed = EarthquakesDataset().laplacian("sym")
    assert np.allclose(computed, shipped, atol=1e-8)


def test_traffic_hodge_is_b1_gram() -> None:
    traffic = TrafficDataset()
    b1 = traffic.b1
    computed = traffic.laplacian("hodge")
    assert np.allclose(computed, b1.T @ b1)
    # Distinct from the shipped normalized operator, which we keep as hodge_norm.
    assert not np.allclose(computed, load_traffic_laplacian())


def test_traffic_normalized_hodge_has_mass_symmetric_psd_form() -> None:
    laplacian = load_traffic_laplacian()
    mass = infer_self_adjoint_mass(laplacian)
    symmetric = symmetric_laplacian(laplacian, mass)

    assert np.all(mass > 0.0)
    assert np.allclose(
        mass[:, None] * laplacian,
        laplacian.T * mass[None, :],
        atol=1e-12,
    )
    assert np.allclose(symmetric, symmetric.T, atol=1e-12)
    assert np.linalg.eigvalsh(symmetric)[0] >= -1e-12
    assert not np.allclose(symmetric, 0.5 * (laplacian + laplacian.T))


def test_capabilities_are_advertised() -> None:
    assert set(BrainDataset.LAPLACIANS) == {"comb_unnorm", "comb", "sym", "rw"}
    assert set(EarthquakesDataset.LAPLACIANS) == {"comb_unnorm", "comb", "sym", "rw"}
    assert set(TrafficDataset.LAPLACIANS) == {"hodge", "hodge_norm"}
