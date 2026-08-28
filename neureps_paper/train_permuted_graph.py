"""Run one earthquake GCN with a node-permuted propagation operator."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from topological_drifting.cli import train as train_cli
from topological_drifting.data.datasets import EarthquakesDataset


def _argument_value(flag: str) -> str | None:
    try:
        return sys.argv[sys.argv.index(flag) + 1]
    except (ValueError, IndexError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--seed", type=int, required=True)
    args, _unknown = parser.parse_known_args()
    permutation_seed = 10_000 + args.seed
    original_laplacian = EarthquakesDataset.laplacian
    metadata: dict[str, str | int] = {}

    def permuted_laplacian(self: EarthquakesDataset, kind: str = "default") -> np.ndarray:
        operator = np.asarray(original_laplacian(self, kind))
        permutation = np.random.default_rng(permutation_seed).permutation(operator.shape[0])
        permuted = operator[np.ix_(permutation, permutation)]
        metadata.update(
            {
                "graph_propagation": "node_permuted",
                "graph_permutation_seed": permutation_seed,
                "graph_permutation_sha256": hashlib.sha256(permutation.tobytes()).hexdigest(),
                "graph_operator_sha256": hashlib.sha256(permuted.tobytes()).hexdigest(),
            }
        )
        return permuted

    EarthquakesDataset.laplacian = permuted_laplacian  # type: ignore[method-assign]
    train_cli.main()

    record_value = _argument_value("--benchmark-json")
    if record_value is not None:
        record_path = Path(record_value)
        record = json.loads(record_path.read_text(encoding="utf-8"))
        record["configuration"].update(metadata)
        record_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
