"""Small provenance helpers shared by the pinned external adapter."""

from __future__ import annotations

import hashlib
import platform
import subprocess
from pathlib import Path
from typing import Any

import torch


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_revision(source: Path) -> str:
    if not source.is_dir():
        raise FileNotFoundError(
            f"Missing official source checkout: {source}. See external/README.md."
        )
    return subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()


def adapter_provenance(repo: Path) -> dict[str, Any]:
    diff = subprocess.check_output(["git", "-C", str(repo), "diff", "--binary", "HEAD"])
    status = subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=all"],
        text=True,
    )
    untracked_files = sorted(
        line[3:] for line in status.splitlines() if line.startswith("?? ")
    )
    untracked_digest = hashlib.sha256()
    for relative in untracked_files:
        path = repo / relative
        if path.is_file():
            untracked_digest.update(relative.encode())
            untracked_digest.update(b"\0")
            untracked_digest.update(bytes.fromhex(file_sha256(path)))
    state_digest = hashlib.sha256()
    state_digest.update(diff)
    state_digest.update(untracked_digest.digest())
    return {
        "source_revision": git_revision(repo),
        "worktree_dirty": bool(status),
        "worktree_diff_sha256": hashlib.sha256(diff).hexdigest(),
        "untracked_files": untracked_files,
        "untracked_content_sha256": untracked_digest.hexdigest(),
        "worktree_state_sha256": state_digest.hexdigest(),
    }


def runtime_metadata(device: torch.device) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "device": str(device),
        "python": platform.python_version(),
        "torch": torch.__version__,
    }
    if device.type == "cuda":
        metadata["gpu"] = torch.cuda.get_device_name(device)
        metadata["cuda"] = torch.version.cuda
    return metadata
