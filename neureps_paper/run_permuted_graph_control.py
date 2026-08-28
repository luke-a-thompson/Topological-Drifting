"""Run and summarize the ten-seed permuted-graph earthquake control."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WORKER = Path(__file__).resolve().with_name("train_permuted_graph.py")
DEFAULT_OUTPUT = ROOT / "paper_results" / "protocol_corrected_gcn_euclidean_earthquakes_permuted"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seeds", default=",".join(str(seed) for seed in range(45, 55)))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    seeds = [int(value) for value in args.seeds.split(",")]
    if not seeds:
        raise ValueError("--seeds must contain at least one integer")
    run_dir = args.output_dir.resolve() / "euclidean_drifting" / "earthquakes"
    run_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str | int | float]] = []

    for seed in seeds:
        record_path = run_dir / f"seed-{seed}.json"
        checkpoint_path = run_dir / f"seed-{seed}.eqx"
        log_path = run_dir / f"seed-{seed}.log"
        complete = False
        if record_path.exists() and not args.overwrite:
            existing = json.loads(record_path.read_text(encoding="utf-8"))
            configuration = existing.get("configuration", {})
            complete = (
                existing.get("status") == "complete"
                and configuration.get("graph_propagation") == "node_permuted"
                and configuration.get("graph_permutation_seed") == 10_000 + seed
                and checkpoint_path.exists()
            )
        if not complete:
            command = [
                sys.executable,
                str(WORKER),
                "earthquakes",
                "--geometry",
                "euclidean",
                "--seed",
                str(seed),
                "--benchmark-json",
                str(record_path),
                "--checkpoint-path",
                str(checkpoint_path),
                "--epochs",
                "20",
                "--model-kind",
                "gcn",
                "--no-spectral",
                "--gcn-residual-scale",
                "0.1",
                "--metric-device",
                "cuda",
            ]
            with log_path.open("w", encoding="utf-8") as log:
                subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        record = json.loads(record_path.read_text(encoding="utf-8"))
        value = float(record["evaluation"]["metrics"]["checkpoint"]["W1"])
        rows.append(
            {
                "status": record["status"],
                "baseline": record["baseline"],
                "task": record["task"],
                "seed": seed,
                "metric.checkpoint.W1": value,
                "record": str(record_path.relative_to(args.output_dir.resolve())),
                "log": str(log_path.relative_to(args.output_dir.resolve())),
            }
        )
        print(f"seed {seed}: checkpoint W1={value:.8f}", flush=True)

    with (args.output_dir.resolve() / "runs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
