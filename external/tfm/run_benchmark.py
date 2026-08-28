from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import sys
import time
from datetime import datetime, timezone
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

from benchmarking import adapter_provenance, git_revision, runtime_metadata  # noqa: E402
from topofm.cli import run as official  # noqa: E402
from topofm.control import ModelControl  # noqa: E402
import topofm.training as official_training  # noqa: E402


OUTPUT_ENV = "TFM_BENCHMARK_OUTPUT"


def infer_self_adjoint_mass(operator: np.ndarray) -> np.ndarray:
    """Recover positive diagonal M satisfying M L = L.T M."""

    operator = np.asarray(operator, dtype=np.float64)
    support = np.abs(operator) > 1e-12
    np.fill_diagonal(support, False)
    if not np.array_equal(support, support.T):
        raise ValueError("traffic operator has asymmetric off-diagonal support")

    log_mass = np.full(operator.shape[0], np.nan)
    for root in range(operator.shape[0]):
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
                    raise ValueError("traffic operator is not positively symmetrizable")
                candidate = (
                    log_mass[row]
                    + np.log(abs(forward))
                    - np.log(abs(reverse))
                )
                if not np.isfinite(log_mass[column]):
                    log_mass[column] = candidate
                    component.append(int(column))
                    stack.append(int(column))
                elif not np.isclose(
                    log_mass[column], candidate, atol=1e-12, rtol=1e-9
                ):
                    raise ValueError("traffic operator violates detailed balance")
        indices = np.asarray(component)
        log_mass[indices] -= np.max(log_mass[indices])

    mass = np.exp(log_mass)
    weighted = mass[:, None] * operator
    if not np.allclose(weighted, weighted.T, atol=1e-12, rtol=1e-9):
        raise ValueError("inferred traffic mass is not self-adjoint")
    return mass


class MassSpectralFrame:
    """Mass-orthonormal spectral frame for a diagonally self-adjoint operator."""

    def __init__(self, operator: torch.Tensor) -> None:
        array = operator.detach().cpu().numpy()
        mass = infer_self_adjoint_mass(array)
        sqrt_mass_np = np.sqrt(mass)
        symmetric_np = (
            sqrt_mass_np[:, None] * array / sqrt_mass_np[None, :]
        )
        symmetric_np = 0.5 * (symmetric_np + symmetric_np.T)
        symmetric = torch.as_tensor(
            symmetric_np, dtype=operator.dtype, device=operator.device
        )
        eigenvalues, eigenvectors = torch.linalg.eigh(symmetric)
        tolerance = 1e-10 * max(1.0, float(eigenvalues.abs().max().item()))
        if float(eigenvalues.min().item()) < -tolerance:
            raise ValueError("mass-symmetrized traffic operator is not PSD")
        self._eigenvalues = eigenvalues.clamp_min(0.0)
        self._eigenvectors = eigenvectors
        sqrt_mass = torch.as_tensor(
            sqrt_mass_np, dtype=operator.dtype, device=operator.device
        )
        self._analysis = eigenvectors.mT * sqrt_mass[None, :]
        self._synthesis = eigenvectors / sqrt_mass[:, None]

    @staticmethod
    def _apply(
        matrix: torch.Tensor, *args: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        results = tuple(torch.einsum("ij,...j->...i", matrix, x) for x in args)
        return results[0] if len(results) == 1 else results

    def transform(
        self, *args: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        return self._apply(self._analysis, *args)

    def inverse_transform(
        self, *args: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        return self._apply(self._synthesis, *args)

    @property
    def eigenvalues(self) -> torch.Tensor:
        return self._eigenvalues

    @property
    def eigenvectors(self) -> torch.Tensor:
        return self._eigenvectors


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Run an official I-TFM configuration with GPU measurements."
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--inference-batch-size", type=int, default=512)
    parser.add_argument("--inference-warmup", type=int, default=1)
    parser.add_argument("--inference-repeats", type=int, default=5)
    args, hydra_overrides = parser.parse_known_args()
    if args.output is None:
        output_value = os.environ.get(OUTPUT_ENV)
        if not output_value:
            parser.error(f"provide --output or set {OUTPUT_ENV}")
        args.output = Path(output_value)
    if args.inference_batch_size <= 0 or args.inference_repeats <= 0:
        parser.error("inference batch size and repeats must be positive")
    if args.inference_warmup < 0:
        parser.error("inference warmup must be non-negative")
    return args, hydra_overrides


def synchronize() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def peak_memory() -> int | None:
    if not torch.cuda.is_available():
        return None
    return torch.cuda.max_memory_allocated()


def resize_batch(x: torch.Tensor, size: int) -> torch.Tensor:
    repeats = (size + x.shape[0] - 1) // x.shape[0]
    return x.repeat((repeats,) + (1,) * (x.ndim - 1))[:size]


def latency_summary(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    p95_index = min(len(ordered) - 1, int(0.95 * len(ordered)))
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
    """Keep released W1, but use an accuracy-oriented p=2 Sinkhorn descent."""

    if p == 1:
        return SamplesLoss(loss="sinkhorn", p=1, blur=blur)(x0, x1)
    if p == 2:
        value = SamplesLoss(
            loss="sinkhorn", p=2, blur=blur, scaling=0.9
        )(x0, x1)
        if float(value.item()) < -1e-10:
            raise FloatingPointError(
                f"converged p=2 Sinkhorn divergence is negative: {value.item()}"
            )
        return value.clamp_min(0.0).sqrt()
    raise ValueError("Only p=1 or p=2 supported.")


def main() -> None:
    args, hydra_overrides = parse_args()
    output = args.output.expanduser().resolve()

    result: dict[str, Any] = {
        "schema_version": 2,
        "status": "running",
        "baseline": "topological_flow_matching",
        "source_revision": git_revision(SOURCE_DIR),
        "adapter": adapter_provenance(EXTERNAL_DIR.parent),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "host": socket.gethostname(),
    }

    original_build_model = official._build_model
    original_build_frame = official._build_frame
    original_fit = official._fit
    original_evaluate = official._evaluate
    original_validation_evaluate = official_training.evaluate
    original_wasserstein_distance = official_training.wasserstein_distance
    validation_seconds = 0.0
    result["metric_protocol"] = {
        "loss": "sinkhorn",
        "blur": 0.05,
        "p1_scaling": 0.5,
        "p2_scaling": 0.9,
        "dtype": "float64",
    }

    def build_frame(cfg: Any, dim: int | None = None) -> Any:
        if cfg.frame.name == "spectral" and cfg.data.name == "traffic":
            frame = MassSpectralFrame(official._build_laplacian(cfg))
            result["operator_protocol"] = {
                "laplacian": "shipped_hodge_norm",
                "frame": "mass_orthonormal",
                "self_adjoint_form": "M^(1/2) L M^(-1/2)",
            }
            print("✅ Mass-orthonormal Traffic SpectralFrame created")
            return frame
        return original_build_frame(cfg, dim=dim)

    def measured_validation_evaluate(*args: Any, **kwargs: Any) -> Any:
        nonlocal validation_seconds
        synchronize()
        start = time.perf_counter()
        metrics = original_validation_evaluate(*args, **kwargs)
        synchronize()
        validation_seconds += time.perf_counter() - start
        return metrics

    def measured_build_model(*args: Any, **kwargs: Any) -> torch.nn.Module:
        model = original_build_model(*args, **kwargs)
        result["parameter_count"] = sum(
            parameter.numel() for parameter in model.parameters()
        )
        return model

    def measured_fit(*args: Any, **kwargs: Any) -> Any:
        cfg = kwargs["cfg"]
        result["method"] = "i-tfm"
        result["task"] = cfg.data.name
        result["configuration"] = OmegaConf.to_container(cfg, resolve=False)
        result["training"] = {
            "configured_epochs": int(cfg.train.num_epochs),
            "batch_size": int(cfg.train.batch_size),
            "epoch_size": int(cfg.train.epoch_size),
            "updates_per_epoch": int(cfg.train.epoch_size // cfg.train.batch_size),
            "includes_validation": bool(cfg.validation.enabled),
        }

        synchronize()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        history = original_fit(*args, **kwargs)
        synchronize()

        elapsed = time.perf_counter() - start
        completed_epochs = len(history.get("loss", []))
        result["training"].update(
            {
                "seconds": elapsed - validation_seconds,
                "wall_seconds_including_validation": elapsed,
                "validation_seconds": validation_seconds,
                "completed_epochs": completed_epochs,
                "optimizer_updates": completed_epochs
                * result["training"]["updates_per_epoch"],
                "peak_memory_bytes": peak_memory(),
                "final_metrics": {
                    key: as_float(values[-1])
                    for key, values in history.items()
                    if values
                },
            }
        )
        return history

    def measured_evaluate(*evaluate_args: Any, **kwargs: Any) -> Any:
        cfg = kwargs["cfg"]
        model = kwargs["model"]
        ema = kwargs["ema"]
        data_loader = kwargs["data_loader"]
        solver = kwargs["sde_solver"]

        synchronize()
        evaluation_start = time.perf_counter()
        metrics = original_evaluate(*evaluate_args, **kwargs)
        synchronize()
        evaluation_seconds = time.perf_counter() - evaluation_start

        if hasattr(data_loader, "x0"):
            x0 = data_loader.x0
        else:
            x0, _ = next(iter(data_loader))
        x0 = resize_batch(x0, args.inference_batch_size)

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

        result["evaluation"] = {
            "seconds": evaluation_seconds,
            "metrics": normalized_metrics(metrics),
        }
        result["inference"] = {
            "measurement": "end_to_end_sde_pushforward",
            "batch_size": args.inference_batch_size,
            "solver": cfg.sde_solver.name,
            "solver_steps": int(cfg.sde_solver.time_steps.num_steps),
            "warmup": args.inference_warmup,
            "repeats": args.inference_repeats,
            "seconds": latency_summary(samples),
            "peak_memory_bytes": peak_memory(),
        }
        return metrics

    official._build_model = measured_build_model
    official._build_frame = build_frame
    official._fit = measured_fit
    official._evaluate = measured_evaluate
    official_training.evaluate = measured_validation_evaluate
    official_training.wasserstein_distance = converged_wasserstein_distance

    old_cwd = Path.cwd()
    try:
        os.chdir(SOURCE_DIR)
        with initialize_config_dir(
            config_dir=str(SOURCE_DIR / "configs"), version_base="1.3"
        ):
            cfg = compose(config_name="config", overrides=hydra_overrides)
        official.main.__wrapped__(cfg)
        result["status"] = "complete"
    except BaseException as error:
        result["status"] = "failed"
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        official._build_frame = original_build_frame
        official_training.wasserstein_distance = original_wasserstein_distance
        official_training.evaluate = original_validation_evaluate
        os.chdir(old_cwd)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        result["runtime"] = runtime_metadata(device)
        result["finished_at"] = datetime.now(timezone.utc).isoformat()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(f"Benchmark JSON: {output}")


if __name__ == "__main__":
    main()
