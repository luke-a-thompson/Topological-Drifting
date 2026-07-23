from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

EXTERNAL_DIR = Path(__file__).resolve().parents[1]
SOURCE_DIR = EXTERNAL_DIR / "sources" / "topological-sb-matching"
SOURCE_CODE_DIR = SOURCE_DIR / "TSBLearning" / "code"
sys.path.insert(0, str(EXTERNAL_DIR))
sys.path.insert(0, str(SOURCE_CODE_DIR))

from benchmarking import (  # noqa: E402
    TASK_DIMENSIONS,
    benchmark_forward,
    count_parameters,
    git_revision,
    resolve_device,
    runtime_metadata,
)
from models.res.ResPolicy import ResPolicy  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark the official TSBM residual policy network."
    )
    parser.add_argument("--task", choices=TASK_DIMENSIONS, default="brain")
    parser.add_argument("--data-dim", type=int)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--model-evaluations", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dim = args.data_dim or TASK_DIMENSIONS[args.task]
    device = resolve_device(args.device)
    torch.manual_seed(args.seed)

    forward_model = ResPolicy(
        data_dim=data_dim,
        hidden_dim=256,
        time_embed_dim=128,
        num_res_block=1,
    ).to(device)
    backward_model = ResPolicy(
        data_dim=data_dim,
        hidden_dim=256,
        time_embed_dim=128,
        num_res_block=1,
    ).to(device)
    forward_model.eval()
    backward_model.eval()
    x = torch.randn(args.batch_size, data_dim, device=device)
    t = torch.rand(args.batch_size, device=device)

    timing = benchmark_forward(
        invoke=lambda: forward_model(x, t),
        device=device,
        warmup=args.warmup,
        repeats=args.repeats,
        model_evaluations=args.model_evaluations,
    )
    per_direction_parameters = count_parameters(forward_model)
    result = {
        "schema_version": 1,
        "baseline": "topological_schrodinger_bridge_matching",
        "method": "tsbm",
        "task": args.task,
        "source_revision": git_revision(SOURCE_DIR),
        "measurement": "model_forward",
        "includes_sde_solver": False,
        "timed_direction": "forward",
        "model_architecture": "ResPolicy",
        "batch_size": args.batch_size,
        "data_dimension": data_dim,
        "model_evaluations": args.model_evaluations,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "device": str(device),
        "dtype": str(x.dtype).removeprefix("torch."),
        "parameter_count_per_direction": per_direction_parameters,
        "parameter_count_total": (
            per_direction_parameters + count_parameters(backward_model)
        ),
        "runtime": runtime_metadata(device),
        **timing,
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
