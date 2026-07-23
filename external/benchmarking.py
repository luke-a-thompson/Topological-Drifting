from __future__ import annotations

import hashlib
import math
import platform
import statistics
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch


TASK_DIMENSIONS = {
    "brain": 360,
    "earthquakes": 576,
    "traffic": 340,
    "single_cell": 256,
    "ocean": 500,
}


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")
    return device


def git_revision(source: Path) -> str:
    if not source.is_dir():
        raise FileNotFoundError(
            f"Missing official source checkout: {source}. See external/README.md."
        )
    return subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"],
        text=True,
    ).strip()


def adapter_provenance(repo: Path) -> dict[str, Any]:
    diff = subprocess.check_output(
        ["git", "-C", str(repo), "diff", "--binary", "HEAD"]
    )
    return {
        "source_revision": git_revision(repo),
        "worktree_diff_sha256": hashlib.sha256(diff).hexdigest(),
    }


def count_parameters(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def _percentile(values: list[float], percentile: float) -> float:
    index = max(0, math.ceil(percentile * len(values)) - 1)
    return sorted(values)[index]


def benchmark_forward(
    *,
    invoke: Callable[[], torch.Tensor],
    device: torch.device,
    warmup: int,
    repeats: int,
    model_evaluations: int,
) -> dict[str, Any]:
    if warmup < 0 or repeats < 1 or model_evaluations < 1:
        raise ValueError("warmup must be non-negative; repeats and evaluations positive.")

    def run_once() -> None:
        for _ in range(model_evaluations):
            invoke()

    with torch.inference_mode():
        for _ in range(warmup):
            run_once()
        _synchronize(device)

        baseline_memory = None
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            baseline_memory = torch.cuda.memory_allocated(device)

        elapsed_ms = []
        for _ in range(repeats):
            _synchronize(device)
            start = time.perf_counter()
            run_once()
            _synchronize(device)
            elapsed_ms.append((time.perf_counter() - start) * 1000.0)

    peak_memory = None
    incremental_memory = None
    if device.type == "cuda":
        peak_memory = torch.cuda.max_memory_allocated(device)
        incremental_memory = peak_memory - baseline_memory

    return {
        "latency_ms": {
            "mean": statistics.fmean(elapsed_ms),
            "median": statistics.median(elapsed_ms),
            "p95": _percentile(elapsed_ms, 0.95),
        },
        "peak_memory_bytes": peak_memory,
        "peak_incremental_memory_bytes": incremental_memory,
    }


def runtime_metadata(device: torch.device) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
    }
    if device.type == "cuda":
        metadata["gpu"] = torch.cuda.get_device_name(device)
        metadata["cuda"] = torch.version.cuda
    return metadata


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
