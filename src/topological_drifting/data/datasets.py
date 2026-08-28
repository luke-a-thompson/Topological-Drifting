"""Dataset adapters for the five experiments reported in the paper."""

from __future__ import annotations

import hashlib
import pickle
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import scipy.io
import torch
from cyreal.datasets.dataset_protocol import DatasetProtocol
from cyreal.datasets.utils import to_host_jax_array as _to_host_jax_array
from cyreal.sources import ArraySource, Source

from topological_drifting.topology.laplacians import (
    infer_self_adjoint_mass,
    symmetric_laplacian,
)

DatasetName = Literal["brain", "earthquakes", "single_cell", "traffic", "ocean"]
Ordering = Literal["sequential", "shuffle"]
Split = Literal["train", "val", "test"]
SourceSampler = Callable[[jax.Array, int, tuple[int, ...], jnp.dtype], jax.Array]

__all__ = [
    "BrainDataset",
    "EarthquakesDataset",
    "OceanDataset",
    "SingleCellDataset",
    "TrafficDataset",
    "split_indices",
]


def default_data_root() -> Path:
    """Return the repository-local dataset directory."""

    repository_data = Path(__file__).resolve().parents[3] / "datasets"
    return repository_data if repository_data.exists() else Path.cwd() / "datasets"


def _dataset_dir(name: DatasetName, data_root: str | Path | None) -> Path:
    root = default_data_root() if data_root is None else Path(data_root)
    directory = root / name
    if not directory.is_dir():
        raise FileNotFoundError(f"dataset directory does not exist: {directory}")
    return directory


def split_indices(
    n: int,
    split: Split,
    *,
    train_fraction: float,
    val_fraction: float,
    seed: int,
) -> np.ndarray:
    """Return one deterministic partition from a portable NumPy permutation."""

    if n <= 0:
        raise ValueError("n must be positive")
    if train_fraction <= 0.0 or val_fraction <= 0.0:
        raise ValueError("split fractions must be positive")
    if train_fraction + val_fraction >= 1.0:
        raise ValueError("train and validation fractions must sum to less than one")

    retained_fraction = train_fraction + val_fraction
    n_test = n - int(round(n * retained_fraction))
    n_retained = n - n_test
    n_val = int(n_retained * val_fraction / retained_fraction)
    n_train = n_retained - n_val
    permutation = np.random.default_rng(seed).permutation(n)
    if split == "train":
        return permutation[:n_train]
    if split == "val":
        return permutation[n_train : n_train + n_val]
    return permutation[n_train + n_val :]


def _indices_sha256(indices: np.ndarray) -> str:
    canonical = np.asarray(indices, dtype="<i8")
    return hashlib.sha256(canonical.tobytes()).hexdigest()


@dataclass
class IndependentArraySource(Source[tuple[Any, ...]]):
    """Sample equally sized fields with independent epoch permutations."""

    data: dict[str, jax.Array]
    ordering: Ordering = "shuffle"

    def __post_init__(self) -> None:
        if not self.data:
            raise ValueError("data must contain at least one field")
        self._sources = tuple(
            ArraySource({name: array}, ordering=self.ordering)
            for name, array in self.data.items()
        )
        lengths = {source.steps_per_epoch for source in self._sources}
        if len(lengths) != 1:
            raise ValueError("all fields must have the same sample count")
        self.steps_per_epoch = next(iter(lengths))

    def element_spec(self) -> dict[str, jax.ShapeDtypeStruct]:
        return {
            name: source.element_spec()[name]
            for name, source in zip(self.data, self._sources, strict=True)
        }

    def init_state(self, key: jax.Array) -> tuple[Any, ...]:
        keys = jax.random.split(key, len(self._sources))
        return tuple(
            source.init_state(source_key)
            for source, source_key in zip(self._sources, keys, strict=True)
        )

    def next(
        self, state: tuple[Any, ...]
    ) -> tuple[dict[str, jax.Array], jax.Array, tuple[Any, ...]]:
        sample: dict[str, jax.Array] = {}
        next_states = []
        valid = jnp.array(True)
        for source, source_state in zip(self._sources, state, strict=True):
            field, field_valid, next_state = source.next(source_state)
            sample.update(field)
            valid = valid & field_valid
            next_states.append(next_state)
        return sample, valid, tuple(next_states)


@dataclass
class SamplerSource(Source[jax.Array]):
    """IID source backed by a JAX sampler rather than a stored sample table."""

    sampler: SourceSampler
    steps_per_epoch: int
    sample_shape: tuple[int, ...]
    dtype: jnp.dtype = jnp.float32
    field: str = "x1"

    def element_spec(self) -> dict[str, jax.ShapeDtypeStruct]:
        return {
            self.field: jax.ShapeDtypeStruct(
                shape=self.sample_shape,
                dtype=self.dtype,
            )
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
    """Load paired brain fMRI signals in the upstream orientation."""

    directory = _dataset_dir("brain", data_root)
    x0 = scipy.io.loadmat(directory / "liberal.mat")["Xl"].T
    x1 = scipy.io.loadmat(directory / "aligned.mat")["Xa"].T
    return np.asarray(x0), np.asarray(x1)


def load_brain_laplacian(data_root: str | Path | None = None) -> np.ndarray:
    directory = _dataset_dir("brain", data_root)
    return np.asarray(scipy.io.loadmat(directory / "lap.mat")["L"])


def _read_earthquakes_pickle(
    data_root: str | Path | None = None,
) -> tuple[object, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    directory = _dataset_dir("earthquakes", data_root)
    with (directory / "eqs.pkl").open("rb") as handle:
        graph = pickle.load(handle)
        laplacian = pickle.load(handle)
        eigenvalues = pickle.load(handle)
        eigenvectors = pickle.load(handle)
        signals = pickle.load(handle)
    return graph, laplacian, eigenvalues, eigenvectors, signals


def load_earthquake_data(data_root: str | Path | None = None) -> np.ndarray:
    """Load the 28 yearly fields used by the released benchmark."""

    *_unused, signals = _read_earthquakes_pickle(data_root)
    return np.asarray(signals[:-1])


def load_earthquake_laplacian(data_root: str | Path | None = None) -> np.ndarray:
    _graph, laplacian, _eigenvalues, _eigenvectors, _signals = _read_earthquakes_pickle(
        data_root
    )
    return np.asarray(laplacian)


def load_single_cell_data(
    data_root: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    directory = _dataset_dir("single_cell", data_root)
    return np.load(directory / "mu0.npy"), np.load(directory / "mu4.npy")


def load_single_cell_eigenpairs(
    data_root: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    directory = _dataset_dir("single_cell", data_root)
    return (
        np.load(directory / "L_eigenvectors.npy"),
        np.load(directory / "L_eigenvalues.npy"),
    )


def load_traffic_data(data_root: str | Path | None = None) -> np.ndarray:
    directory = _dataset_dir("traffic", data_root)
    return np.asarray(
        np.load(directory / "PEMSD4_edge_features_matrix.npz")["arr_0"].squeeze()
    )


def load_traffic_laplacian(data_root: str | Path | None = None) -> np.ndarray:
    directory = _dataset_dir("traffic", data_root)
    return np.asarray(np.load(directory / "PEMSD4_hodge_Laplacian.npz")["arr_0"])


def load_ocean_eigenpairs(
    data_root: str | Path | None = None,
) -> dict[str, np.ndarray]:
    directory = _dataset_dir("ocean", data_root)
    tensors = torch.load(
        directory / "ocean_hodge_basis.pt",
        map_location="cpu",
        weights_only=True,
    )
    return {name: tensor.detach().cpu().numpy() for name, tensor in tensors.items()}


def load_array_dict(
    name: DatasetName,
    data_root: str | Path | None = None,
) -> dict[str, np.ndarray]:
    if name == "brain":
        x0, x1 = load_brain_data(data_root)
        return {"x0": x0, "x1": x1}
    if name == "earthquakes":
        return {"x1": load_earthquake_data(data_root)}
    if name == "single_cell":
        x0, x1 = load_single_cell_data(data_root)
        return {"x0": x0, "x1": x1}
    if name == "traffic":
        return {"x1": load_traffic_data(data_root)}
    raise ValueError(f"{name!r} has an analytic target and no stored sample table")


class BaseDataset(DatasetProtocol):
    """Indexable Cyreal view with optional deterministic split metadata."""

    NAME: ClassVar[DatasetName]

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
                raise KeyError(f"{self.NAME} has no field(s): {', '.join(missing)}")
            arrays = {name: arrays[name] for name in fields}

        lengths = {name: int(array.shape[0]) for name, array in arrays.items()}
        if not lengths or len(set(lengths.values())) != 1:
            raise ValueError(f"sample-aligned fields required, got {lengths}")
        full_count = next(iter(lengths.values()))
        indices = np.arange(full_count, dtype=np.int64)
        if split is not None:
            indices = split_indices(
                full_count,
                split,
                train_fraction=train_fraction,
                val_fraction=val_fraction,
                seed=split_seed,
            )
            arrays = {name: array[indices] for name, array in arrays.items()}
        if not indices.size:
            raise ValueError(f"{self.NAME} split {split!r} is empty")

        self._split_metadata = {
            "split": split,
            "split_seed": split_seed if split is not None else None,
            "full_count": full_count,
            "count": int(indices.size),
            "indices_sha256": _indices_sha256(indices),
        }
        self._arrays = {
            name: _to_host_jax_array(np.asarray(array))
            for name, array in arrays.items()
        }

    def __len__(self) -> int:
        return int(next(iter(self._arrays.values())).shape[0])

    def __getitem__(self, index: int) -> dict[str, jax.Array]:
        return {name: array[index] for name, array in self._arrays.items()}

    @property
    def sample_shape(self) -> dict[str, tuple[int, ...]]:
        return {name: tuple(array.shape[1:]) for name, array in self._arrays.items()}

    @property
    def split_metadata(self) -> dict[str, Any]:
        return dict(self._split_metadata)

    def as_array_dict(self) -> dict[str, jax.Array]:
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
        if eigenvectors.ndim != 2:
            raise ValueError("eigenvectors must be a matrix")
        if eigenvalues.shape != (eigenvectors.shape[1],):
            raise ValueError("eigenvectors and eigenvalues are incompatible")
        ambient_size = eigenvectors.shape[0]
        if any(array.shape[-1] != ambient_size for array in self._arrays.values()):
            raise ValueError("spectral basis does not match the sample dimension")

        if mass is None:
            analysis_basis = eigenvectors
            synthesis_basis = eigenvectors
        else:
            mass = np.asarray(mass, dtype=np.float64)
            if mass.shape != (ambient_size,) or np.any(mass <= 0.0):
                raise ValueError("mass must contain one positive value per coordinate")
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
        self,
        ordering: Ordering = "shuffle",
        *,
        independent_fields: bool = False,
    ) -> Source[Any]:
        if independent_fields:
            return IndependentArraySource(self.as_array_dict(), ordering=ordering)
        return ArraySource(self.as_array_dict(), ordering=ordering)


class BrainDataset(BaseDataset):
    """Brain fMRI pairs and their shipped symmetric normalized Laplacian."""

    NAME: ClassVar[DatasetName] = "brain"

    def __init__(
        self,
        data_root: str | Path | None = None,
        fields: tuple[str, ...] | None = None,
        *,
        split: Split | None = None,
        split_seed: int = 0,
        spectral: bool = False,
        **_unused: Any,
    ) -> None:
        super().__init__(
            data_root,
            fields,
            split=split,
            train_fraction=0.72,
            val_fraction=0.08,
            split_seed=split_seed,
        )
        if spectral:
            eigenvalues, eigenvectors = np.linalg.eigh(
                0.5 * (self.laplacian() + self.laplacian().T)
            )
            self._activate_spectral_frame(eigenvectors, eigenvalues)

    def laplacian(self, kind: str = "default") -> np.ndarray:
        if kind not in {"default", "sym"}:
            raise ValueError("brain exposes only the shipped symmetric Laplacian")
        return load_brain_laplacian(self.data_root)


class EarthquakesDataset(BaseDataset):
    """Earthquake fields and their shipped graph Laplacian."""

    NAME: ClassVar[DatasetName] = "earthquakes"

    def __init__(
        self,
        data_root: str | Path | None = None,
        fields: tuple[str, ...] | None = None,
        *,
        split: Split | None = None,
        spectral: bool = False,
        **_unused: Any,
    ) -> None:
        super().__init__(data_root, fields, split=None)
        self._split_metadata["split"] = split
        self._split_metadata["protocol"] = "reuse_all_samples"
        if spectral:
            eigenvalues, eigenvectors = np.linalg.eigh(
                0.5 * (self.laplacian() + self.laplacian().T)
            )
            self._activate_spectral_frame(eigenvectors, eigenvalues)

    def laplacian(self, kind: str = "default") -> np.ndarray:
        if kind not in {"default", "sym"}:
            raise ValueError("earthquakes exposes only the shipped Laplacian")
        return load_earthquake_laplacian(self.data_root)


class TrafficDataset(BaseDataset):
    """Traffic edge flows and the shipped normalized Hodge Laplacian."""

    NAME: ClassVar[DatasetName] = "traffic"

    def __init__(
        self,
        data_root: str | Path | None = None,
        fields: tuple[str, ...] | None = None,
        *,
        split: Split | None = None,
        split_seed: int = 0,
        spectral: bool = False,
        **_unused: Any,
    ) -> None:
        super().__init__(
            data_root,
            fields,
            split=split,
            train_fraction=0.72,
            val_fraction=0.08,
            split_seed=split_seed,
        )
        if spectral:
            mass = self.laplacian_mass()
            operator = symmetric_laplacian(self.laplacian(), mass)
            eigenvalues, eigenvectors = np.linalg.eigh(operator)
            tolerance = 1e-10 * max(1.0, float(np.max(np.abs(eigenvalues))))
            if float(eigenvalues[0]) < -tolerance:
                raise ValueError("traffic Hodge operator is not positive semidefinite")
            self._activate_spectral_frame(
                eigenvectors,
                np.maximum(eigenvalues, 0.0),
                mass=mass,
            )

    def laplacian(self, kind: str = "default") -> np.ndarray:
        if kind not in {"default", "hodge_norm"}:
            raise ValueError(
                "traffic exposes only the shipped normalized Hodge Laplacian"
            )
        return load_traffic_laplacian(self.data_root)

    def laplacian_mass(self, kind: str = "default") -> np.ndarray:
        return infer_self_adjoint_mass(self.laplacian(kind))


class SingleCellDataset(BaseDataset):
    """Single-cell endpoint masses represented in 256 released modes."""

    NAME: ClassVar[DatasetName] = "single_cell"

    def __init__(
        self,
        data_root: str | Path | None = None,
        fields: tuple[str, ...] | None = None,
        *,
        split: Split | None = None,
        spectral: bool = True,
        **_unused: Any,
    ) -> None:
        super().__init__(data_root, fields, split=None)
        self._split_metadata["split"] = split
        self._split_metadata["protocol"] = "reuse_endpoint_pair"
        if spectral:
            eigenvectors, eigenvalues = load_single_cell_eigenpairs(data_root)
            self._activate_spectral_frame(eigenvectors, eigenvalues)

    @property
    def true_times(self) -> np.ndarray:
        directory = _dataset_dir("single_cell", self.data_root)
        return np.load(directory / "label.npy")

    @property
    def phate(self) -> np.ndarray:
        directory = _dataset_dir("single_cell", self.data_root)
        return np.load(directory / "coord.npy")


class OceanDataset(BaseDataset):
    """Analytic EdgeGP-to-EdgeGP benchmark in the released Hodge basis."""

    NAME: ClassVar[DatasetName] = "ocean"

    def __init__(
        self,
        data_root: str | Path | None = None,
        fields: tuple[str, ...] | None = None,
        *,
        split: Split | None = None,
        spectral: bool = True,
        split_seed: int = 0,
        **_unused: Any,
    ) -> None:
        if not spectral:
            raise ValueError("the ocean task is defined in its released spectral basis")
        if fields is not None and set(fields) != {"x1"}:
            raise KeyError("ocean exposes only the analytic target field x1")
        self.data_root = data_root
        self._eigenpairs = load_ocean_eigenpairs(data_root)
        component_order = ("grad", "curl", "harm")
        vectors = [self._eigenpairs[f"{name}_vecs"] for name in component_order]
        values = [self._eigenpairs[f"{name}_vals"] for name in component_order]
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
            jr.PRNGKey(split_seed + split_offset),
            sample_count,
            (self._spectral_eigenvalues.size,),
            jnp.float32,
        )
        self._arrays = {"x1": _to_host_jax_array(samples)}
        indices = np.arange(sample_count, dtype=np.int64)
        self._split_metadata = {
            "split": split,
            "split_seed": split_seed,
            "full_count": sample_count,
            "count": sample_count,
            "indices_sha256": _indices_sha256(indices),
            "protocol": "independent_analytic_draws",
        }

    def _make_gp_sampler(
        self,
        *,
        harm_sigma: float,
        grad_sigma: float,
        curl_sigma: float,
        harm_kappa: float,
        grad_kappa: float,
        curl_kappa: float,
    ) -> SourceSampler:
        parameters = {
            "grad": (grad_sigma, grad_kappa),
            "curl": (curl_sigma, curl_kappa),
            "harm": (harm_sigma, harm_kappa),
        }
        variances = []
        for name in ("grad", "curl", "harm"):
            sigma, kappa = parameters[name]
            eigenvalues = np.asarray(self._eigenpairs[f"{name}_vals"])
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
                    f"EdgeGP shape {(std.size,)} does not match {sample_shape}"
                )
            return jr.normal(key, (n_samples, std.size), dtype=dtype) * std.astype(
                dtype
            )

        return sampler

    @property
    def eigenpairs(self) -> dict[str, np.ndarray]:
        return self._eigenpairs

    @property
    def source_sampler(self) -> SourceSampler:
        return self._source_sampler

    def make_source(
        self,
        ordering: Ordering = "shuffle",
        *,
        independent_fields: bool = False,
    ) -> Source[Any]:
        del ordering, independent_fields
        return SamplerSource(
            self._target_sampler,
            steps_per_epoch=len(self),
            sample_shape=(self._spectral_eigenvalues.size,),
        )
