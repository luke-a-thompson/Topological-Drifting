"""Cyreal dataset loaders for the topological drifting experiments.

Each dataset exposes its samples through ``make_loader`` and its static topology
through ``laplacian(kind)``. Where the raw graph structure is shipped, Laplacian
variants are recomputed; otherwise the shipped operator is served directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, ClassVar, Literal
import csv
import pickle

import jax
import jax.numpy as jnp
import jax.random as jr

jax.config.update("jax_enable_x64", True)

import networkx as nx
import numpy as np
import scipy.io
import torch

from cyreal.datasets.dataset_protocol import DatasetProtocol
from cyreal.datasets.utils import to_host_jax_array as _to_host_jax_array
from cyreal.sources import ArraySource, Source
from topological_drifting.topology.laplacians import (
    adjacency_from_comb_unnorm,
    graph_laplacian,
    hodge_laplacian,
    infer_self_adjoint_mass,
    symmetric_laplacian,
)


DatasetName = Literal["brain", "earthquakes", "single_cell", "traffic", "ocean"]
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


def _split_indices(
    n: int,
    split: Split,
    train_fraction: float,
    val_fraction: float,
    seed: int,
) -> np.ndarray:
    """Return a reproducible random partition of sample indices."""

    if train_fraction <= 0 or val_fraction <= 0 or train_fraction + val_fraction >= 1:
        raise ValueError("Split fractions must be positive and sum to less than one.")
    retained_fraction = train_fraction + val_fraction
    n_test = n - int(round(n * retained_fraction))
    n_retained = n - n_test
    n_val = int(n_retained * val_fraction / retained_fraction)
    n_train = n_retained - n_val
    indices = np.random.default_rng(seed).permutation(n)
    if split == "train":
        return indices[:n_train]
    if split == "val":
        return indices[n_train : n_train + n_val]
    return indices[n_train + n_val :]


@dataclass
class IndependentArraySource(Source[tuple[Any, ...]]):
    """Sample equally sized fields with independent epoch permutations."""

    data: dict[str, jax.Array]
    ordering: Ordering = "shuffle"

    def __post_init__(self) -> None:
        if not self.data:
            raise ValueError("Data dictionary must be non-empty.")
        self._sources = tuple(
            ArraySource({name: array}, ordering=self.ordering)
            for name, array in self.data.items()
        )
        lengths = {source.steps_per_epoch for source in self._sources}
        if len(lengths) != 1:
            raise ValueError("All fields must share a leading dimension.")
        self.steps_per_epoch = next(iter(lengths))

    def element_spec(self) -> dict[str, jax.ShapeDtypeStruct]:
        return {
            name: source.element_spec()[name]
            for name, source in zip(self.data, self._sources)
        }

    def init_state(self, key: jax.Array) -> tuple[Any, ...]:
        keys = jax.random.split(key, len(self._sources))
        return tuple(source.init_state(key) for source, key in zip(self._sources, keys))

    def next(
        self, state: tuple[Any, ...]
    ) -> tuple[dict[str, jax.Array], jax.Array, tuple[Any, ...]]:
        sample: dict[str, jax.Array] = {}
        next_states = []
        valid = jnp.array(True)
        for source, source_state in zip(self._sources, state):
            field, field_valid, next_state = source.next(source_state)
            sample.update(field)
            valid = valid & field_valid
            next_states.append(next_state)
        return sample, valid, tuple(next_states)


@dataclass
class SamplerSource(Source[jax.Array]):
    """IID source backed by a JAX sampler rather than a finite sample table."""

    sampler: Callable[[jax.Array, int, tuple[int, ...], jnp.dtype], jax.Array]
    steps_per_epoch: int
    sample_shape: tuple[int, ...]
    dtype: jnp.dtype = jnp.float32
    field: str = "x1"

    def element_spec(self) -> dict[str, jax.ShapeDtypeStruct]:
        return {
            self.field: jax.ShapeDtypeStruct(shape=self.sample_shape, dtype=self.dtype)
        }

    def init_state(self, key: jax.Array) -> jax.Array:
        return key

    def next(
        self, state: jax.Array
    ) -> tuple[dict[str, jax.Array], jax.Array, jax.Array]:
        next_key, sample_key = jax.random.split(state)
        sample = self.sampler(sample_key, 1, self.sample_shape, self.dtype)[0]
        return {self.field: sample}, jnp.array(True), next_key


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
        split_seed: int = 0,
    ) -> None:
        self.data_root = data_root
        self._spectral_eigenvectors: np.ndarray | None = None
        self._spectral_eigenvalues: np.ndarray | None = None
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
            indices = _split_indices(
                next(iter(lengths.values())),
                split,
                train_fraction,
                val_fraction,
                split_seed,
            )
            arrays = {name: array[indices] for name, array in arrays.items()}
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

    def _activate_spectral_frame(
        self,
        eigenvectors: np.ndarray,
        eigenvalues: np.ndarray,
        *,
        mass: np.ndarray | None = None,
    ) -> None:
        eigenvectors = np.asarray(eigenvectors, dtype=np.float64)
        eigenvalues = np.asarray(eigenvalues, dtype=np.float64)
        if eigenvectors.ndim != 2 or eigenvalues.shape != (eigenvectors.shape[1],):
            raise ValueError("spectral basis and eigenvalues have incompatible shapes.")
        ambient_size = eigenvectors.shape[0]
        for name, array in self._arrays.items():
            if array.shape[-1] != ambient_size:
                raise ValueError(
                    f"field {name!r} has size {array.shape[-1]}, expected {ambient_size}"
                )
        if mass is None:
            analysis_basis = eigenvectors
            synthesis_basis = eigenvectors
        else:
            mass = np.asarray(mass, dtype=np.float64)
            if mass.shape != (ambient_size,) or np.any(mass <= 0.0):
                raise ValueError(
                    "spectral mass must have one positive entry per ambient cell."
                )
            sqrt_mass = np.sqrt(mass)
            analysis_basis = sqrt_mass[:, None] * eigenvectors
            synthesis_basis = eigenvectors / sqrt_mass[:, None]

        self._spectral_eigenvectors = synthesis_basis
        self._spectral_eigenvalues = eigenvalues
        self._arrays = {
            name: _to_host_jax_array(np.asarray(array) @ analysis_basis)
            for name, array in self._arrays.items()
        }

    @property
    def spectral_basis(self) -> np.ndarray | None:
        return self._spectral_eigenvectors

    @property
    def spectral_eigenvalues(self) -> np.ndarray | None:
        return self._spectral_eigenvalues

    def inverse_transform(self, array: np.ndarray | jax.Array) -> np.ndarray:
        if self._spectral_eigenvectors is None:
            return np.asarray(array)
        return np.asarray(array) @ self._spectral_eigenvectors.T

    def make_source(
        self, ordering: Ordering = "shuffle", *, independent_fields: bool = False
    ) -> Source[Any]:
        """Return the samples as a Cyreal source; compose transforms elsewhere."""

        if independent_fields:
            return IndependentArraySource(self.as_array_dict(), ordering=ordering)
        return ArraySource(self.as_array_dict(), ordering=ordering)


class BrainDataset(_BaseDataset):
    """Brain fMRI source/target signals plus graph metadata.

    ``comb_unnorm``/``comb`` are recomputed from the binary graph; ``sym``/``rw``
    are normalizations of a weighted graph not shipped in raw form, so they are
    served from disk. Default split fractions reproduce the upstream two-stage
    protocol: 20% test, then 10% of the remainder for validation.
    """

    NAME: ClassVar[DatasetName] = "brain"
    LAPLACIANS: ClassVar[tuple[str, ...]] = ("comb_unnorm", "comb", "sym", "rw")

    def __init__(
        self,
        data_root: str | Path | None = None,
        fields: tuple[str, ...] | None = None,
        *,
        split: Split | None = None,
        train_fraction: float = 0.72,
        val_fraction: float = 0.08,
        split_seed: int = 0,
        spectral: bool = False,
        laplacian_kind: GraphKind = "default",
    ) -> None:
        super().__init__(
            data_root=data_root,
            fields=fields,
            split=split,
            train_fraction=train_fraction,
            val_fraction=val_fraction,
            split_seed=split_seed,
        )
        if spectral:
            laplacian = self.laplacian(laplacian_kind)
            eigenvalues, eigenvectors = np.linalg.eigh(
                0.5 * (laplacian + laplacian.T)
            )
            self._activate_spectral_frame(eigenvectors, eigenvalues)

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

class EarthquakesDataset(_BaseDataset):
    """Earthquake graph signals plus graph Laplacian.

    All variants are recomputed from the binary graph adjacency. The shipped
    Laplacian is the ``sym`` variant.
    """

    NAME: ClassVar[DatasetName] = "earthquakes"
    LAPLACIANS: ClassVar[tuple[str, ...]] = ("comb_unnorm", "comb", "sym", "rw")

    def __init__(
        self,
        data_root: str | Path | None = None,
        fields: tuple[str, ...] | None = None,
        *,
        split: Split | None = None,
        spectral: bool = False,
        laplacian_kind: GraphKind = "default",
        **_split_kwargs: Any,
    ) -> None:
        # The TFM benchmark reuses all 28 observations for train/val/test.
        super().__init__(data_root=data_root, fields=fields, split=None)
        if spectral:
            laplacian = self.laplacian(laplacian_kind)
            eigenvalues, eigenvectors = np.linalg.eigh(
                0.5 * (laplacian + laplacian.T)
            )
            self._activate_spectral_frame(eigenvectors, eigenvalues)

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
    """Analytic EdgeGP-to-EdgeGP benchmark in the shipped Hodge basis."""

    NAME: ClassVar[DatasetName] = "ocean"

    def __init__(
        self,
        data_root: str | Path | None = None,
        fields: tuple[str, ...] | None = None,
        *,
        split: Split | None = None,
        spectral: bool = True,
        split_seed: int = 0,
        **_split_kwargs: Any,
    ) -> None:
        if not spectral:
            raise ValueError("The TFM ocean task is defined in its shipped spectral basis.")
        if fields is not None and set(fields) != {"x1"}:
            raise KeyError("OceanDataset only exposes the analytic target field 'x1'.")

        self.data_root = data_root
        eigenpairs = load_ocean_eigenpairs(data_root)
        self._eigenpairs = eigenpairs
        component_order = ("grad", "curl", "harm")
        vectors = [eigenpairs[f"{name}_vecs"] for name in component_order]
        values = [eigenpairs[f"{name}_vals"] for name in component_order]
        self._spectral_eigenvectors = np.concatenate(vectors, axis=0).T.astype(
            np.float32
        )
        self._spectral_eigenvalues = np.concatenate(values).astype(np.float32)

        self._source_sampler = self._make_gp_sampler(
            harm_sigma=1e-5,
            grad_sigma=11.808,
            curl_sigma=12.6,
            harm_kappa=0.0,
            grad_kappa=10.36,
            curl_kappa=9.53,
        )
        self._target_sampler = self._make_gp_sampler(
            harm_sigma=1e-5,
            grad_sigma=1.0,
            curl_sigma=1e-5,
            harm_kappa=0.0,
            grad_kappa=10.0,
            curl_kappa=0.0,
        )
        sample_count = 25_600 if split == "train" else 512
        split_offset = {None: 0, "train": 1, "val": 2, "test": 3}[split]
        samples = self._target_sampler(
            jax.random.PRNGKey(split_seed + split_offset),
            sample_count,
            (self._spectral_eigenvalues.size,),
            jnp.float32,
        )
        self._arrays = {"x1": _to_host_jax_array(samples)}

    def _make_gp_sampler(
        self,
        *,
        harm_sigma: float,
        grad_sigma: float,
        curl_sigma: float,
        harm_kappa: float,
        grad_kappa: float,
        curl_kappa: float,
    ) -> Callable[[jax.Array, int, tuple[int, ...], jnp.dtype], jax.Array]:
        eigenpairs = self.eigenpairs
        parameters = {
            "grad": (grad_sigma, grad_kappa),
            "curl": (curl_sigma, curl_kappa),
            "harm": (harm_sigma, harm_kappa),
        }
        variances = []
        for name in ("grad", "curl", "harm"):
            sigma, kappa = parameters[name]
            eigenvalues = np.asarray(eigenpairs[f"{name}_vals"])
            variances.append(sigma * np.exp(-0.5 * kappa**2 * eigenvalues))
        std = jnp.sqrt(jnp.asarray(np.concatenate(variances), dtype=jnp.float32))

        def sampler(
            key: jax.Array,
            n_samples: int,
            sample_shape: tuple[int, ...],
            dtype: jnp.dtype,
        ) -> jax.Array:
            if sample_shape != (std.size,):
                raise ValueError(
                    f"EdgeGP sample shape {(std.size,)} does not match {sample_shape}"
                )
            return jr.normal(key, (n_samples, std.size), dtype=dtype) * std.astype(
                dtype
            )

        return sampler

    def laplacian(self, kind: Literal["default"] = "default") -> np.ndarray:
        raise NotImplementedError(
            "ocean ships no dense Laplacian; use OceanDataset.eigenpairs instead."
        )

    @property
    def eigenpairs(self) -> dict[str, np.ndarray]:
        return self._eigenpairs

    @property
    def source_sampler(
        self,
    ) -> Callable[[jax.Array, int, tuple[int, ...], jnp.dtype], jax.Array]:
        return self._source_sampler

    def make_source(
        self, ordering: Ordering = "shuffle", *, independent_fields: bool = False
    ) -> Source[Any]:
        del ordering, independent_fields
        return SamplerSource(
            self._target_sampler,
            steps_per_epoch=len(self),
            sample_shape=(self._spectral_eigenvalues.size,),
        )


class SingleCellDataset(_BaseDataset):
    """Single-cell endpoint samples plus spectral and label metadata.

    Only a rank-truncated set of L eigenpairs is shipped (no raw graph), so the
    dense Laplacian is not reconstructed; use ``eigenpairs`` instead.
    """

    NAME: ClassVar[DatasetName] = "single_cell"

    def __init__(
        self,
        data_root: str | Path | None = None,
        fields: tuple[str, ...] | None = None,
        *,
        split: Split | None = None,
        spectral: bool = True,
        **_split_kwargs: Any,
    ) -> None:
        # This task consists of one source and one target probability vector.
        super().__init__(data_root=data_root, fields=fields, split=None)
        if spectral:
            eigenvectors, eigenvalues = self.eigenpairs
            self._activate_spectral_frame(eigenvectors, eigenvalues)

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

    def __init__(
        self,
        data_root: str | Path | None = None,
        fields: tuple[str, ...] | None = None,
        *,
        split: Split | None = None,
        train_fraction: float = 0.72,
        val_fraction: float = 0.08,
        split_seed: int = 0,
        spectral: bool = False,
        laplacian_kind: TrafficKind = "default",
    ) -> None:
        super().__init__(
            data_root=data_root,
            fields=fields,
            split=split,
            train_fraction=train_fraction,
            val_fraction=val_fraction,
            split_seed=split_seed,
        )
        if spectral:
            laplacian = self.laplacian(laplacian_kind)
            mass = self.laplacian_mass(laplacian_kind)
            operator = symmetric_laplacian(laplacian, mass)
            eigenvalues, eigenvectors = np.linalg.eigh(operator)
            psd_tolerance = 1e-10 * max(1.0, float(np.max(np.abs(eigenvalues))))
            if float(eigenvalues[0]) < -psd_tolerance:
                raise ValueError("traffic Hodge operator is not positive semidefinite.")
            eigenvalues = np.maximum(eigenvalues, 0.0)
            self._activate_spectral_frame(
                eigenvectors,
                eigenvalues,
                mass=mass,
            )

    def laplacian(self, kind: TrafficKind = "default") -> np.ndarray:
        if kind == "default":
            kind = "hodge"
        if kind == "hodge":
            return np.asarray(hodge_laplacian(self.b1))
        if kind == "hodge_norm":
            return load_traffic_laplacian(self.data_root)
        raise ValueError(f"traffic has no Laplacian {kind!r}; available: {self.LAPLACIANS}")

    def laplacian_mass(self, kind: TrafficKind = "default") -> np.ndarray:
        """Return the edge mass that makes the requested operator self-adjoint."""

        if kind == "default":
            kind = "hodge"
        laplacian = self.laplacian(kind)
        if kind == "hodge":
            return np.ones(laplacian.shape[0], dtype=np.float64)
        return infer_self_adjoint_mass(laplacian)

    @property
    def b1(self) -> np.ndarray:
        return load_traffic_b1(self.data_root)
