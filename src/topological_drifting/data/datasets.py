"""Cyreal dataset loaders for the topological drifting experiments.

Each dataset exposes its samples through ``make_loader`` and its static topology
through ``laplacian(kind)``. Where the raw graph structure is shipped, Laplacian
variants are recomputed; otherwise the shipped operator is served directly.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar, Literal
import csv
import pickle

import jax

jax.config.update("jax_enable_x64", True)

import networkx as nx
import numpy as np
import scipy.io
import torch

from cyreal.datasets.dataset_protocol import DatasetProtocol
from cyreal.datasets.utils import to_host_jax_array as _to_host_jax_array
from cyreal.sources import ArraySource
from topological_drifting.topology.laplacians import (
    adjacency_from_comb_unnorm,
    graph_laplacian,
    hodge_laplacian,
)


DatasetName = Literal["brain", "earthquakes", "single_cell", "traffic", "ocean_pacific"]
Ordering = Literal["sequential", "shuffle"]
Split = Literal["train", "val", "test"]

# Defaultable Laplacian selectors per topology kind.
GraphKind = Literal["default", "comb_unnorm", "comb", "sym", "rw"]
TrafficKind = Literal["default", "hodge", "hodge_norm"]

__all__ = [
    "BrainDataset",
    "EarthquakesDataset",
    "OceanDataset",
    "SingleCellDataset",
    "TrafficDataset",
]


def default_data_root() -> Path:
    """Return the repo-local dataset root copied from the upstream project."""

    source_root = Path(__file__).resolve().parents[3] / "datasets"
    if source_root.exists():
        return source_root
    return Path.cwd() / "datasets"


def _dataset_dir(name: str, data_root: str | Path | None = None) -> Path:
    root = Path(data_root) if data_root is not None else default_data_root()
    data_dir = root / name
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {data_dir}")
    return data_dir


def _as_numpy(array: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(array, torch.Tensor):
        return array.detach().cpu().numpy()
    return np.asarray(array)


def _split_bounds(
    n: int, split: Split, train_fraction: float, val_fraction: float
) -> tuple[int, int]:
    """Return the contiguous ``[start, stop)`` sample range for a split."""

    n_train = int(round(n * train_fraction))
    n_val = int(round(n * val_fraction))
    if split == "train":
        return 0, n_train
    if split == "val":
        return n_train, n_train + n_val
    return n_train + n_val, n


def load_brain_data(
    data_root: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load paired brain fMRI signals as ``(x0, x1)``.

    Mirrors upstream ``topofm.data.load_brain_data``: ``liberal.mat['Xl'].T``
    and ``aligned.mat['Xa'].T``.
    """

    data_dir = _dataset_dir("brain", data_root)
    x0 = scipy.io.loadmat(data_dir / "liberal.mat")["Xl"].T
    x1 = scipy.io.loadmat(data_dir / "aligned.mat")["Xa"].T
    return np.asarray(x0), np.asarray(x1)


def load_brain_comb_unnorm(data_root: str | Path | None = None) -> np.ndarray:
    """Load the raw combinatorial Laplacian ``D - A`` (recovers the adjacency)."""

    data_dir = _dataset_dir("brain", data_root)
    return np.asarray(
        scipy.io.loadmat(data_dir / "lapComb_unnormalized.mat")["LComb"], dtype=np.float64
    )


def load_brain_shipped_laplacian(
    kind: Literal["sym", "rw"], data_root: str | Path | None = None
) -> np.ndarray:
    """Load a shipped brain Laplacian variant from disk.

    ``sym`` and ``rw`` are normalizations of a weighted graph whose adjacency is
    not shipped, so they cannot be recomputed and are served from disk.
    """

    data_dir = _dataset_dir("brain", data_root)
    if kind == "sym":
        return np.asarray(scipy.io.loadmat(data_dir / "lap.mat")["L"])
    return np.asarray(scipy.io.loadmat(data_dir / "lap_rw.mat")["Lrw"])


def load_brain_regions_centroids(
    data_root: str | Path | None = None,
) -> np.ndarray:
    """Load brain-region centroids as an ``(N, 3)`` float array."""

    data_dir = _dataset_dir("brain", data_root)
    with (data_dir / "brain_regions_centroids.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        reader = csv.DictReader(handle)
        return np.asarray(
            [
                (float(row["x"]), float(row["y"]), float(row["z"]))
                for row in reader
            ],
            dtype=np.float64,
        )


def _read_earthquakes_pickle(
    data_root: str | Path | None = None,
) -> tuple[object, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    data_dir = _dataset_dir("earthquakes", data_root)
    with (data_dir / "eqs.pkl").open("rb") as handle:
        graph = pickle.load(handle)
        laplacian = pickle.load(handle)
        eigenvalues = pickle.load(handle)
        eigenvectors = pickle.load(handle)
        signals = pickle.load(handle)
    return graph, laplacian, eigenvalues, eigenvectors, signals


def load_earthquakes_data(data_root: str | Path | None = None) -> np.ndarray:
    """Load yearly earthquake graph signals.

    Mirrors upstream ``topofm.data.load_earthquakes_data``, including the
    final-row drop via ``GS[:-1]``.
    """

    *_unused, signals = _read_earthquakes_pickle(data_root)
    return np.asarray(signals[:-1])


def load_earthquakes_laplacian(data_root: str | Path | None = None) -> np.ndarray:
    _graph, laplacian, _eigenvalues, _eigenvectors, _signals = (
        _read_earthquakes_pickle(data_root)
    )
    return np.asarray(laplacian)


def load_earthquakes_adjacency(data_root: str | Path | None = None) -> np.ndarray:
    """Recover the binary earthquake graph adjacency from the shipped graph."""

    graph, *_unused = _read_earthquakes_pickle(data_root)
    return np.asarray(nx.to_numpy_array(graph), dtype=np.float64)


def load_single_cell_data(
    data_root: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load paired single-cell endpoint distributions as ``(mu0, mu4)``."""

    data_dir = _dataset_dir("single_cell", data_root)
    return np.load(data_dir / "mu0.npy"), np.load(data_dir / "mu4.npy")


def load_single_cell_eigenpairs(
    data_root: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    data_dir = _dataset_dir("single_cell", data_root)
    eigenvectors = np.load(data_dir / "L_eigenvectors.npy")
    eigenvalues = np.load(data_dir / "L_eigenvalues.npy")
    return eigenvectors, eigenvalues


def load_single_cell_true_times(data_root: str | Path | None = None) -> np.ndarray:
    data_dir = _dataset_dir("single_cell", data_root)
    return np.load(data_dir / "label.npy")


def load_single_cell_phate(data_root: str | Path | None = None) -> np.ndarray:
    data_dir = _dataset_dir("single_cell", data_root)
    return np.load(data_dir / "coord.npy")


def load_traffic_data(data_root: str | Path | None = None) -> np.ndarray:
    """Load traffic edge-feature signals.

    Mirrors upstream ``topofm.data.load_traffic_data``:
    ``PEMSD4_edge_features_matrix.npz['arr_0'].squeeze()``.
    """

    data_dir = _dataset_dir("traffic", data_root)
    return np.asarray(
        np.load(data_dir / "PEMSD4_edge_features_matrix.npz")["arr_0"].squeeze()
    )


def load_traffic_laplacian(data_root: str | Path | None = None) -> np.ndarray:
    data_dir = _dataset_dir("traffic", data_root)
    return np.asarray(np.load(data_dir / "PEMSD4_hodge_Laplacian.npz")["arr_0"])


def load_traffic_b1(data_root: str | Path | None = None) -> np.ndarray:
    data_dir = _dataset_dir("traffic", data_root)
    return np.asarray(np.load(data_dir / "PEMSD4_B1.npz")["arr_0"])


def load_ocean_eigenpairs(
    data_root: str | Path | None = None,
) -> dict[str, np.ndarray]:
    """Load the upstream ocean Hodge-basis tensor dictionary."""

    data_dir = _dataset_dir("ocean", data_root)
    basis = torch.load(
        data_dir / "ocean_hodge_basis.pt",
        map_location="cpu",
    )
    return {
        key: _as_numpy(value.to(dtype=torch.get_default_dtype()))
        for key, value in basis.items()
    }


def load_ocean_pacific_data(data_root: str | Path | None = None) -> np.ndarray:
    """Load Pacific current snapshots as samples.

    The upstream pickle stores the signal matrix as ``(features, samples)``.
    Cyreal expects a leading sample axis, so this returns ``(samples, features)``.
    """

    data_dir = _dataset_dir("ocean", data_root)
    with (data_dir / "pacific_data1.pkl").open("rb") as handle:
        _laplacian, signal_matrix, *_unused = pickle.load(handle)
    return np.asarray(signal_matrix).T


def load_array_dict(
    name: DatasetName,
    data_root: str | Path | None = None,
) -> dict[str, np.ndarray]:
    """Return sample-aligned arrays suitable for ``cyreal.sources.ArraySource``."""

    if name == "brain":
        x0, x1 = load_brain_data(data_root)
        return {"x0": x0, "x1": x1}
    if name == "earthquakes":
        return {"x1": load_earthquakes_data(data_root)}
    if name == "single_cell":
        x0, x1 = load_single_cell_data(data_root)
        return {"x0": x0, "x1": x1}
    if name == "traffic":
        return {"x1": load_traffic_data(data_root)}
    if name == "ocean_pacific":
        return {"x1": load_ocean_pacific_data(data_root)}
    raise ValueError(f"Unknown dataset: {name}")


class _BaseDataset(DatasetProtocol):
    """Indexable Cyreal-friendly view of a copied upstream dataset.

    Subclasses set ``NAME`` (and optionally ``LAPLACIANS``); construction loads
    the sample arrays for that dataset.
    """

    NAME: ClassVar[DatasetName]
    LAPLACIANS: ClassVar[tuple[str, ...]] = ()

    def __init__(
        self,
        data_root: str | Path | None = None,
        fields: tuple[str, ...] | None = None,
        *,
        split: Split | None = None,
        train_fraction: float = 0.8,
        val_fraction: float = 0.1,
    ) -> None:
        self.data_root = data_root
        arrays = load_array_dict(self.NAME, data_root)
        if fields is not None:
            missing = sorted(set(fields) - set(arrays))
            if missing:
                raise KeyError(
                    f"Dataset {self.NAME!r} has no field(s): {', '.join(missing)}"
                )
            arrays = {name: arrays[name] for name in fields}

        lengths = {name: int(array.shape[0]) for name, array in arrays.items()}
        if len(set(lengths.values())) != 1:
            raise ValueError(
                f"All fields must share a leading sample axis. Got {lengths}"
            )
        if not lengths or next(iter(lengths.values())) <= 0:
            raise ValueError(f"Dataset {self.NAME!r} has no samples.")

        if split is not None:
            start, stop = _split_bounds(
                next(iter(lengths.values())), split, train_fraction, val_fraction
            )
            arrays = {name: array[start:stop] for name, array in arrays.items()}
            if next(iter(arrays.values())).shape[0] <= 0:
                raise ValueError(
                    f"Dataset {self.NAME!r} split {split!r} is empty; adjust fractions."
                )

        self._arrays = {
            name: _to_host_jax_array(np.asarray(array))
            for name, array in arrays.items()
        }

    def __len__(self) -> int:
        first = next(iter(self._arrays.values()))
        return int(first.shape[0])

    def __getitem__(self, index: int) -> dict[str, jax.Array]:
        return {name: array[index] for name, array in self._arrays.items()}

    @property
    def sample_shape(self) -> dict[str, tuple[int, ...]]:
        return {name: tuple(array.shape[1:]) for name, array in self._arrays.items()}

    def as_array_dict(self) -> dict[str, jax.Array]:
        """Expose the full sample table as a PyTree of JAX arrays."""

        return dict(self._arrays)

    def make_source(self, ordering: Ordering = "shuffle") -> ArraySource:
        """Return the samples as a Cyreal source; compose transforms elsewhere."""

        return ArraySource(self.as_array_dict(), ordering=ordering)


class BrainDataset(_BaseDataset):
    """Brain fMRI source/target signals plus graph metadata.

    ``comb_unnorm``/``comb`` are recomputed from the binary graph; ``sym``/``rw``
    are normalizations of a weighted graph not shipped in raw form, so they are
    served from disk.
    """

    NAME: ClassVar[DatasetName] = "brain"
    LAPLACIANS: ClassVar[tuple[str, ...]] = ("comb_unnorm", "comb", "sym", "rw")

    def __init__(
        self,
        data_root: str | Path | None = None,
        fields: tuple[str, ...] | None = None,
        *,
        split: Split | None = None,
        train_fraction: float = 0.8,
        val_fraction: float = 0.1,
        spectral: bool = False,
        laplacian_kind: GraphKind = "default",
    ) -> None:
        self._spectral_eigenvectors: np.ndarray | None = None
        super().__init__(
            data_root=data_root,
            fields=fields,
            split=split,
            train_fraction=train_fraction,
            val_fraction=val_fraction,
        )
        if spectral:
            laplacian = self.laplacian(laplacian_kind)
            _eigvals, eigenvectors = np.linalg.eigh(0.5 * (laplacian + laplacian.T))
            self._spectral_eigenvectors = eigenvectors
            self._arrays = {
                name: _to_host_jax_array(np.asarray(array) @ eigenvectors)
                for name, array in self._arrays.items()
            }

    def laplacian(self, kind: GraphKind = "default") -> np.ndarray:
        if kind == "default":
            kind = "sym"
        if kind in ("comb_unnorm", "comb"):
            adjacency = adjacency_from_comb_unnorm(load_brain_comb_unnorm(self.data_root))
            return np.asarray(graph_laplacian(adjacency, kind))
        if kind in ("sym", "rw"):
            return load_brain_shipped_laplacian(kind, self.data_root)
        raise ValueError(f"brain has no Laplacian {kind!r}; available: {self.LAPLACIANS}")

    @property
    def centroids(self) -> np.ndarray:
        return load_brain_regions_centroids(self.data_root)

    def inverse_transform(self, array: np.ndarray | jax.Array) -> np.ndarray:
        if self._spectral_eigenvectors is None:
            return np.asarray(array)
        return np.asarray(array) @ self._spectral_eigenvectors.T


class EarthquakesDataset(_BaseDataset):
    """Earthquake graph signals plus graph Laplacian.

    All variants are recomputed from the binary graph adjacency. The shipped
    Laplacian is the ``sym`` variant.
    """

    NAME: ClassVar[DatasetName] = "earthquakes"
    LAPLACIANS: ClassVar[tuple[str, ...]] = ("comb_unnorm", "comb", "sym", "rw")

    def laplacian(self, kind: GraphKind = "default") -> np.ndarray:
        if kind == "default":
            kind = "sym"
        if kind not in self.LAPLACIANS:
            raise ValueError(
                f"earthquakes has no Laplacian {kind!r}; available: {self.LAPLACIANS}"
            )
        adjacency = load_earthquakes_adjacency(self.data_root)
        return np.asarray(graph_laplacian(adjacency, kind))


class OceanDataset(_BaseDataset):
    """Pacific ocean current snapshots plus Hodge-basis metadata.

    The operator is a ~19k-edge Hodge Laplacian with no shipped raw incidence;
    the usable artifact is the shipped Hodge basis exposed via ``eigenpairs``.
    """

    NAME: ClassVar[DatasetName] = "ocean_pacific"

    def laplacian(self, kind: Literal["default"] = "default") -> np.ndarray:
        raise NotImplementedError(
            "ocean ships no dense Laplacian; use OceanDataset.eigenpairs instead."
        )

    @property
    def eigenpairs(self) -> dict[str, np.ndarray]:
        return load_ocean_eigenpairs(self.data_root)


class SingleCellDataset(_BaseDataset):
    """Single-cell endpoint samples plus spectral and label metadata.

    Only a rank-truncated set of L eigenpairs is shipped (no raw graph), so the
    dense Laplacian is not reconstructed; use ``eigenpairs`` instead.
    """

    NAME: ClassVar[DatasetName] = "single_cell"

    def laplacian(self, kind: Literal["default"] = "default") -> np.ndarray:
        raise NotImplementedError(
            "single_cell ships no dense Laplacian; use SingleCellDataset.eigenpairs."
        )

    @property
    def eigenpairs(self) -> tuple[np.ndarray, np.ndarray]:
        return load_single_cell_eigenpairs(self.data_root)

    @property
    def true_times(self) -> np.ndarray:
        return load_single_cell_true_times(self.data_root)

    @property
    def phate(self) -> np.ndarray:
        return load_single_cell_phate(self.data_root)


class TrafficDataset(_BaseDataset):
    """Traffic edge-feature signals plus Hodge operators.

    ``hodge`` is the unnormalized edge Laplacian recomputed from ``B1``. The
    shipped operator is a normalized Hodge Laplacian served as ``hodge_norm``.
    """

    NAME: ClassVar[DatasetName] = "traffic"
    LAPLACIANS: ClassVar[tuple[str, ...]] = ("hodge", "hodge_norm")

    def laplacian(self, kind: TrafficKind = "default") -> np.ndarray:
        if kind == "default":
            kind = "hodge"
        if kind == "hodge":
            return np.asarray(hodge_laplacian(self.b1))
        if kind == "hodge_norm":
            return load_traffic_laplacian(self.data_root)
        raise ValueError(f"traffic has no Laplacian {kind!r}; available: {self.LAPLACIANS}")

    @property
    def b1(self) -> np.ndarray:
        return load_traffic_b1(self.data_root)
