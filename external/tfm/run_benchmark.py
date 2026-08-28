"""Benchmark pinned I-TFM on the exact brain partition used by native runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from geomloss import SamplesLoss
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

EXTERNAL_DIR = Path(__file__).resolve().parents[1]
SOURCE_DIR = EXTERNAL_DIR / "sources" / "topological-flow-matching"
sys.path.insert(0, str(EXTERNAL_DIR))

import topofm.training as official_training  # noqa: E402
from benchmarking import (  # noqa: E402
    adapter_provenance,
    git_revision,
    runtime_metadata,
)
from topofm.cli import run as official  # noqa: E402
from topofm.control import ModelControl  # noqa: E402


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant-id", required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--suite-manifest", type=Path, required=True)
    parser.add_argument("--inference-batch-size", type=int, default=512)
    parser.add_argument("--inference-warmup", type=int, default=1)
    parser.add_argument("--inference-repeats", type=int, default=5)
    args, overrides = parser.parse_known_args()
    if args.inference_batch_size <= 0 or args.inference_repeats <= 0:
        parser.error("inference batch size and repeats must be positive")
    if args.inference_warmup < 0:
        parser.error("inference warmup must be non-negative")
    return args, overrides


def _indices_sha256(indices: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def load_partition(path: Path) -> dict[str, np.ndarray]:
    manifest = json.loads(path.read_text())
    if manifest.get("schema_version") != 1 or manifest.get("task") != "brain":
        raise ValueError("unsupported split manifest")
    count = int(manifest["num_samples"])
    seed = int(manifest["seed"])
    train_fraction = float(manifest["fractions"]["train"])
    val_fraction = float(manifest["fractions"]["validation"])
    retained_fraction = train_fraction + val_fraction
    n_test = count - int(round(count * retained_fraction))
    n_retained = count - n_test
    n_val = int(n_retained * val_fraction / retained_fraction)
    n_train = n_retained - n_val
    permutation = np.random.default_rng(seed).permutation(count)
    partition = {
        "train": permutation[:n_train],
        "val": permutation[n_train : n_train + n_val],
        "test": permutation[n_train + n_val :],
    }
    for name, indices in partition.items():
        expected = manifest["splits"][name]
        if len(indices) != int(expected["count"]):
            raise ValueError(f"{name} split count does not match its manifest")
        if _indices_sha256(indices) != expected["indices_sha256"]:
            raise ValueError(f"{name} split hash does not match its manifest")
    return partition


def subset_dataset(dataset: Any, indices: np.ndarray) -> Any:
    device = dataset.mu0.samples.device
    index = torch.as_tensor(indices, dtype=torch.long, device=device)
    return type(dataset)(dataset.mu0[index], dataset.mu1[index])


def synchronize() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def peak_memory() -> int | None:
    return torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None


def resize_batch(x: torch.Tensor, size: int) -> torch.Tensor:
    repeats = (size + x.shape[0] - 1) // x.shape[0]
    return x.repeat((repeats,) + (1,) * (x.ndim - 1))[:size]


def latency_summary(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    p95_index = max(0, min(len(ordered) - 1, int(np.ceil(0.95 * len(ordered))) - 1))
    return {
        "mean": statistics.fmean(samples),
        "median": statistics.median(samples),
        "p95": ordered[p95_index],
    }


def as_float(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.item()
    if isinstance(value, dict):
        return {key: as_float(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [as_float(item) for item in value]
    return value


def normalized_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    normalized = {}
    for key, value in as_float(metrics).items():
        if key == "W2":
            key = "sqrt_W2"
        elif key.startswith("W2_"):
            key = f"sqrt_W2_{key.removeprefix('W2_')}"
        normalized[key] = float(value)
    return normalized


def converged_wasserstein_distance(
    x0: torch.Tensor,
    x1: torch.Tensor,
    *,
    p: int = 1,
    blur: float = 0.05,
) -> torch.Tensor:
    if p == 1:
        return SamplesLoss(loss="sinkhorn", p=1, blur=blur)(x0, x1)
    if p != 2:
        raise ValueError("only p=1 and p=2 are supported")
    value = SamplesLoss(loss="sinkhorn", p=2, blur=blur, scaling=0.9)(x0, x1)
    if float(value.item()) < -1e-10:
        raise FloatingPointError(f"negative p=2 Sinkhorn divergence: {value.item()}")
    return value.clamp_min(0.0).sqrt()


def main() -> None:
    args, overrides = parse_args()
    output = args.output.expanduser().resolve()
    split_manifest = args.split_manifest.expanduser().resolve()
    suite_manifest = args.suite_manifest.expanduser().resolve()
    partition = load_partition(split_manifest)
    result: dict[str, Any] = {
        "adapter": adapter_provenance(EXTERNAL_DIR.parent),
        "baseline": "topological_flow_matching",
        "host": socket.gethostname(),
        "method": "i-tfm",
        "schema_version": 3,
        "source_revision": git_revision(SOURCE_DIR),
        "split_protocol": {
            "manifest": str(split_manifest),
            "manifest_sha256": file_sha256(split_manifest),
            "test_indices_sha256": _indices_sha256(partition["test"]),
            "train_indices_sha256": _indices_sha256(partition["train"]),
            "val_indices_sha256": _indices_sha256(partition["val"]),
        },
        "started_at": datetime.now(UTC).isoformat(),
        "status": "running",
        "suite_manifest_sha256": file_sha256(suite_manifest),
        "task": "brain",
        "variant": args.variant_id,
    }

    original = {
        "build_model": official._build_model,
        "evaluate": official._evaluate,
        "fit": official._fit,
        "split_train_test": official.split_train_test,
        "split_train_validation": official.split_train_validation,
        "training_evaluate": official_training.evaluate,
        "wasserstein": official_training.wasserstein_distance,
    }
    validation_seconds = 0.0

    def fixed_train_test(cfg: Any, dataset: Any) -> tuple[Any, Any]:
        if cfg.data.name != "brain":
            raise ValueError("the workshop baseline adapter supports only brain")
        retained = np.concatenate((partition["train"], partition["val"]))
        return subset_dataset(dataset, retained), subset_dataset(
            dataset, partition["test"]
        )

    def fixed_train_validation(cfg: Any, dataset: Any) -> tuple[Any, Any]:
        if cfg.data.name != "brain":
            raise ValueError("the workshop baseline adapter supports only brain")
        train_positions = np.arange(len(partition["train"]))
        val_positions = np.arange(len(partition["train"]), len(dataset.mu0.samples))
        return subset_dataset(dataset, train_positions), subset_dataset(
            dataset, val_positions
        )

    def measured_validation_evaluate(*call_args: Any, **kwargs: Any) -> Any:
        nonlocal validation_seconds
        synchronize()
        start = time.perf_counter()
        metrics = original["training_evaluate"](*call_args, **kwargs)
        synchronize()
        validation_seconds += time.perf_counter() - start
        return metrics

    def measured_build_model(*call_args: Any, **kwargs: Any) -> torch.nn.Module:
        model = original["build_model"](*call_args, **kwargs)
        result["parameter_count"] = sum(
            parameter.numel() for parameter in model.parameters()
        )
        return model

    def measured_fit(*call_args: Any, **kwargs: Any) -> Any:
        cfg = kwargs["cfg"]
        if cfg.data.name != "brain":
            raise ValueError("the workshop baseline adapter supports only brain")
        result["configuration"] = OmegaConf.to_container(cfg, resolve=False)
        result["metric_protocol"] = {
            "blur": 0.05,
            "debias": True,
            "dtype": "float64",
            "interpretation": "debiased Sinkhorn divergence, not exact Wasserstein distance",
            "loss": "sinkhorn",
            "p1_scaling": 0.5,
            "p2_scaling": 0.9,
        }
        result["training"] = {
            "batch_size": int(cfg.train.batch_size),
            "configured_epochs": int(cfg.train.num_epochs),
            "epoch_size": int(cfg.train.epoch_size),
            "includes_validation": bool(cfg.validation.enabled),
            "updates_per_epoch": int(cfg.train.epoch_size // cfg.train.batch_size),
        }
        synchronize()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        history = original["fit"](*call_args, **kwargs)
        synchronize()
        elapsed = time.perf_counter() - start
        completed_epochs = len(history.get("loss", []))
        result["training"].update(
            {
                "completed_epochs": completed_epochs,
                "final_metrics": {
                    key: as_float(values[-1])
                    for key, values in history.items()
                    if values
                },
                "optimizer_updates": completed_epochs
                * result["training"]["updates_per_epoch"],
                "peak_memory_bytes": peak_memory(),
                "seconds": elapsed - validation_seconds,
                "validation_seconds": validation_seconds,
                "wall_seconds_including_validation": elapsed,
            }
        )
        return history

    def measured_evaluate(*call_args: Any, **kwargs: Any) -> Any:
        cfg = kwargs["cfg"]
        model = kwargs["model"]
        ema = kwargs["ema"]
        data_loader = kwargs["data_loader"]
        solver = kwargs["sde_solver"]
        synchronize()
        start = time.perf_counter()
        metrics = original["evaluate"](*call_args, **kwargs)
        synchronize()
        result["evaluation"] = {
            "metrics": normalized_metrics(metrics),
            "seconds": time.perf_counter() - start,
        }
        x0 = resize_batch(data_loader.x0, args.inference_batch_size)
        with torch.inference_mode(), ema.average_parameters():
            model.eval()
            control = ModelControl(model)
            for _ in range(args.inference_warmup):
                solver.pushforward(x0=x0, control=control)
            synchronize()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            samples = []
            for _ in range(args.inference_repeats):
                synchronize()
                start = time.perf_counter()
                solver.pushforward(x0=x0, control=control)
                synchronize()
                samples.append(time.perf_counter() - start)
            evaluation_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
        checkpoint_path = output.with_suffix(".pt")
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": evaluation_state,
                "weights": "exponential_moving_average",
            },
            checkpoint_path,
        )
        result["checkpoint"] = {
            "path": str(checkpoint_path),
            "sha256": file_sha256(checkpoint_path),
        }
        result["inference"] = {
            "batch_size": args.inference_batch_size,
            "measurement": "end_to_end_sde_pushforward",
            "peak_memory_bytes": peak_memory(),
            "repeats": args.inference_repeats,
            "seconds": latency_summary(samples),
            "solver": cfg.sde_solver.name,
            "solver_steps": int(cfg.sde_solver.time_steps.num_steps),
            "warmup": args.inference_warmup,
        }
        return metrics

    official._build_model = measured_build_model
    official._fit = measured_fit
    official._evaluate = measured_evaluate
    official.split_train_test = fixed_train_test
    official.split_train_validation = fixed_train_validation
    official_training.evaluate = measured_validation_evaluate
    official_training.wasserstein_distance = converged_wasserstein_distance

    old_cwd = Path.cwd()
    try:
        os.chdir(SOURCE_DIR)
        with initialize_config_dir(
            config_dir=str(SOURCE_DIR / "configs"),
            version_base="1.3",
        ):
            cfg = compose(config_name="config", overrides=overrides)
        official.main.__wrapped__(cfg)
        result["status"] = "complete"
    except BaseException as error:
        result["status"] = "failed"
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        official._build_model = original["build_model"]
        official._evaluate = original["evaluate"]
        official._fit = original["fit"]
        official.split_train_test = original["split_train_test"]
        official.split_train_validation = original["split_train_validation"]
        official_training.evaluate = original["training_evaluate"]
        official_training.wasserstein_distance = original["wasserstein"]
        os.chdir(old_cwd)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        result["runtime"] = runtime_metadata(device)
        result["finished_at"] = datetime.now(UTC).isoformat()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(f"Benchmark JSON: {output}")


if __name__ == "__main__":
    main()
