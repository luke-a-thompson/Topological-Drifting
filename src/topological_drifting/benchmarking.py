"""Shared orchestration and aggregation for paper benchmark suites."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import shlex
import statistics
import subprocess
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def file_sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file without loading it all at once."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def parse_seeds(value: str) -> list[int]:
    try:
        seeds = [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise ValueError("--seeds must be a comma-separated list of integers") from exc
    if not seeds:
        raise ValueError("--seeds must contain at least one integer")
    if len(set(seeds)) != len(seeds):
        raise ValueError("--seeds must not contain duplicates")
    return seeds


def resolve_seeds(
    *,
    seeds: str | None,
    num_seeds: int | None,
    seed_start: int,
) -> list[int]:
    if (seeds is None) == (num_seeds is None):
        raise ValueError("provide exactly one of --seeds or --num-seeds")
    if seeds is not None:
        return parse_seeds(seeds)
    assert num_seeds is not None
    if num_seeds <= 0:
        raise ValueError("--num-seeds must be positive")
    return list(range(seed_start, seed_start + num_seeds))


def git_provenance(repo: Path) -> dict[str, Any]:
    revision = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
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
    lockfile = repo / "uv.lock"
    exact_tags = sorted(
        tag
        for tag in subprocess.check_output(
            ["git", "-C", str(repo), "tag", "--points-at", "HEAD"], text=True
        ).splitlines()
        if tag
    )
    return {
        "exact_tags": exact_tags,
        "source_revision": revision,
        "worktree_dirty": bool(status),
        "worktree_diff_sha256": hashlib.sha256(diff).hexdigest(),
        "untracked_files": untracked_files,
        "untracked_content_sha256": untracked_digest.hexdigest(),
        "worktree_state_sha256": state_digest.hexdigest(),
        "uv_lock_sha256": file_sha256(lockfile) if lockfile.is_file() else None,
    }


def assert_clean_worktree(repo: Path) -> None:
    provenance = git_provenance(repo)
    if provenance["worktree_dirty"]:
        raise RuntimeError(
            "paper benchmarks require a clean worktree; commit the implementation "
            "or pass --allow-dirty for a non-final run"
        )


def verify_pinned_source(
    source: Path,
    *,
    expected_revision: str,
    allow_dirty: bool,
) -> None:
    if not source.is_dir():
        raise FileNotFoundError(
            f"missing external checkout {source}; see external/README.md"
        )
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != expected_revision:
        raise RuntimeError(
            f"{source} is at {revision}, expected pinned revision {expected_revision}"
        )
    if not allow_dirty:
        status = subprocess.check_output(
            [
                "git",
                "-C",
                str(source),
                "status",
                "--porcelain",
                "--untracked-files=no",
            ],
            text=True,
        )
        if status:
            raise RuntimeError(f"external source has tracked modifications: {source}")


def run_logged(
    command: Sequence[str],
    *,
    cwd: Path,
    log_path: Path,
    env: Mapping[str, str] | None = None,
) -> int:
    print(f"$ {shlex.join(command)}", flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    process_env = os.environ.copy()
    if env is not None:
        process_env.update(env)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            list(command),
            cwd=cwd,
            env=process_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
        except BaseException:
            process.terminate()
            process.wait()
            raise
        return process.wait()


def _record_seed(record: Mapping[str, Any]) -> int:
    configuration = record["configuration"]
    if "seed" in configuration:
        return int(configuration["seed"])
    return int(configuration["run"]["seed"])


def _runtime_uses_gpu(runtime: Mapping[str, Any]) -> bool:
    if runtime.get("backend") == "gpu":
        return True
    return any(
        "cuda" in str(runtime.get(key, "")).lower()
        or "rtx" in str(runtime.get(key, "")).lower()
        for key in ("device", "gpu", "cuda")
    )


def _numeric_leaves(
    value: Mapping[str, Any],
    *,
    prefix: str,
) -> dict[str, float]:
    leaves: dict[str, float] = {}
    for key, item in value.items():
        name = f"{prefix}.{key}"
        if isinstance(item, Mapping):
            leaves.update(_numeric_leaves(item, prefix=name))
        elif isinstance(item, (int, float)) and not isinstance(item, bool):
            number = float(item)
            if not math.isfinite(number):
                raise ValueError(f"non-finite benchmark value at {name}: {number}")
            leaves[name] = number
    return leaves


def record_values(record: Mapping[str, Any]) -> dict[str, float]:
    training = record["training"]
    inference = record["inference"]
    evaluation = record.get("evaluation", {})
    parameter_count = record.get("parameter_count", record.get("parameter_count_total"))
    if parameter_count is None:
        raise ValueError("benchmark record has no parameter count")

    validation_seconds = training.get("validation_seconds")
    if validation_seconds is None:
        validation_parts = [
            training.get("loss_evaluation_seconds"),
            training.get("selection_seconds"),
        ]
        present_parts = [
            float(value) for value in validation_parts if value is not None
        ]
        validation_seconds = sum(present_parts) if present_parts else None

    values: dict[str, float] = {
        "parameter_count": float(parameter_count),
        "training.optimization_seconds": float(training["seconds"]),
        "training.wall_seconds": float(
            training.get("wall_seconds_including_validation", training["seconds"])
        ),
        "inference.median_seconds": float(inference["seconds"]["median"]),
        "inference.solver_steps": float(inference["solver_steps"]),
    }
    optional = {
        "training.validation_seconds": validation_seconds,
        "training.peak_memory_bytes": training.get("peak_memory_bytes"),
        "evaluation.seconds": evaluation.get("seconds"),
        "evaluation.best_epoch": evaluation.get("best_epoch"),
        "inference.peak_memory_bytes": inference.get("peak_memory_bytes"),
    }
    values.update(
        {key: float(value) for key, value in optional.items() if value is not None}
    )

    metrics = evaluation.get("metrics", {})
    if isinstance(metrics, Mapping):
        if "checkpoint" in metrics:
            values.update(
                _numeric_leaves(metrics["checkpoint"], prefix="metric.checkpoint")
            )
            values.update(_numeric_leaves(metrics["final"], prefix="metric.final"))
        else:
            values.update(_numeric_leaves(metrics, prefix="metric.reported"))

    for key, value in values.items():
        if not math.isfinite(value):
            raise ValueError(f"non-finite benchmark value at {key}: {value}")
    return values


def validate_record(
    path: Path,
    *,
    method: str,
    task: str,
    seed: int,
    require_gpu: bool,
    expected: Mapping[str, Any] | None = None,
    variant: str | None = None,
) -> dict[str, Any]:
    record = json.loads(path.read_text())
    if record.get("status") != "complete":
        raise ValueError(f"incomplete benchmark record: {path}")
    if record.get("method") != method or record.get("task") != task:
        raise ValueError(
            f"record identity mismatch in {path}: "
            f"{record.get('method')}/{record.get('task')}"
        )
    if variant is not None and record.get("variant") != variant:
        raise ValueError(f"record variant mismatch in {path}")
    if _record_seed(record) != seed:
        raise ValueError(f"record seed mismatch in {path}")
    if require_gpu and not _runtime_uses_gpu(record["runtime"]):
        raise ValueError(f"record did not use a GPU: {path}")
    if expected is not None:
        _validate_expected(record, expected, path="")
    record_values(record)
    return record


def _validate_expected(
    actual: Mapping[str, Any],
    expected: Mapping[str, Any],
    *,
    path: str,
) -> None:
    for key, expected_value in expected.items():
        current_path = f"{path}.{key}" if path else key
        if key not in actual:
            raise ValueError(f"benchmark record is missing {current_path}")
        actual_value = actual[key]
        if isinstance(expected_value, Mapping):
            if not isinstance(actual_value, Mapping):
                raise ValueError(f"benchmark value at {current_path} is not an object")
            _validate_expected(actual_value, expected_value, path=current_path)
        elif actual_value != expected_value:
            raise ValueError(
                f"benchmark mismatch at {current_path}: "
                f"{actual_value!r} != {expected_value!r}"
            )


def execute_suite(
    *,
    suite: dict[str, Any],
    output_dir: Path,
    cwd: Path,
    require_gpu: bool,
    resume: bool,
    overwrite: bool,
    keep_going: bool,
    env: Mapping[str, str] | None = None,
) -> None:
    write_suite_outputs(output_dir, suite)
    for run in suite["runs"]:
        record = output_dir / run["record"]
        log = output_dir / run["log"]
        if record.exists() and resume:
            try:
                validate_record(
                    record,
                    method=run["method"],
                    task=run["task"],
                    seed=run["seed"],
                    require_gpu=require_gpu,
                    expected=run.get("expected"),
                    variant=run.get("variant"),
                )
            except (KeyError, TypeError, ValueError):
                pass
            else:
                run["status"] = "complete"
                run["resumed"] = True
                write_suite_outputs(output_dir, suite)
                continue
        elif record.exists() and not overwrite:
            raise FileExistsError(f"{record} exists; pass --resume or --overwrite")

        run["status"] = "running"
        write_suite_outputs(output_dir, suite)
        return_code = run_logged(
            run["command"],
            cwd=cwd,
            log_path=log,
            env=env,
        )
        run["return_code"] = return_code
        try:
            if return_code != 0:
                raise RuntimeError(f"subprocess exited with status {return_code}")
            validate_record(
                record,
                method=run["method"],
                task=run["task"],
                seed=run["seed"],
                require_gpu=require_gpu,
                expected=run.get("expected"),
                variant=run.get("variant"),
            )
        except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
            run["status"] = "failed"
            run["error"] = f"{type(error).__name__}: {error}"
            suite["status"] = "failed"
            suite["finished_at"] = utc_now()
            write_suite_outputs(output_dir, suite)
            if not keep_going:
                raise RuntimeError(run["error"]) from error
        else:
            run["status"] = "complete"
            write_suite_outputs(output_dir, suite)

    suite["status"] = (
        "complete"
        if all(run["status"] == "complete" for run in suite["runs"])
        else "failed"
    )
    suite["finished_at"] = utc_now()
    write_suite_outputs(output_dir, suite)


def _summary(values: Sequence[float]) -> dict[str, float | int]:
    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "sample_std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }


def aggregate_runs(
    runs: Sequence[Mapping[str, Any]],
    *,
    output_dir: Path,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for run in runs:
        grouped[
            (
                str(run.get("variant") or run["method"]),
                str(run["method"]),
                str(run["task"]),
            )
        ].append(run)

    aggregates = []
    for (variant, method, task), group in sorted(grouped.items()):
        completed = [run for run in group if run["status"] == "complete"]
        values_by_name: dict[str, list[float]] = defaultdict(list)
        for run in completed:
            record = json.loads((output_dir / str(run["record"])).read_text())
            for name, value in record_values(record).items():
                values_by_name[name].append(value)
        aggregates.append(
            {
                "method": method,
                "variant": variant,
                "task": task,
                "requested_seeds": [int(run["seed"]) for run in group],
                "completed_seeds": [int(run["seed"]) for run in completed],
                "failed_seeds": [
                    int(run["seed"]) for run in group if run["status"] == "failed"
                ],
                "statistics": {
                    name: _summary(values)
                    for name, values in sorted(values_by_name.items())
                },
            }
        )
    return aggregates


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_suite_outputs(
    output_dir: Path,
    suite: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    suite["aggregates"] = aggregate_runs(suite["runs"], output_dir=output_dir)
    temporary = output_dir / ".summary.json.tmp"
    temporary.write_text(json.dumps(suite, indent=2, sort_keys=True) + "\n")
    temporary.replace(output_dir / "summary.json")

    run_rows = []
    for run in suite["runs"]:
        row: dict[str, Any] = {
            "method": run["method"],
            "variant": run.get("variant"),
            "task": run["task"],
            "seed": run["seed"],
            "status": run["status"],
            "record": run["record"],
            "log": run["log"],
        }
        if run["status"] == "complete":
            record = json.loads((output_dir / str(run["record"])).read_text())
            row.update(record_values(record))
        if "error" in run:
            row["error"] = run["error"]
        run_rows.append(row)
    _write_csv(output_dir / "runs.csv", run_rows)

    summary_rows = []
    for aggregate in suite["aggregates"]:
        row = {
            "method": aggregate["method"],
            "variant": aggregate["variant"],
            "task": aggregate["task"],
            "completed_runs": len(aggregate["completed_seeds"]),
            "failed_runs": len(aggregate["failed_seeds"]),
        }
        for name, summary in aggregate["statistics"].items():
            if name.rsplit(".", maxsplit=1)[-1].endswith("_std"):
                continue
            for statistic in ("mean", "sample_std", "median"):
                value = summary[statistic]
                row[f"{name}.{statistic}"] = value
        summary_rows.append(row)
    _write_csv(output_dir / "summary.csv", summary_rows)
