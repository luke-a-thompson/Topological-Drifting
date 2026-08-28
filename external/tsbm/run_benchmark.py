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
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from geomloss import SamplesLoss

EXTERNAL_DIR = Path(__file__).resolve().parents[1]
SOURCE_DIR = EXTERNAL_DIR / "sources" / "topological-sb-matching"
SOURCE_CODE_DIR = SOURCE_DIR / "TSBLearning" / "code"
sys.path.insert(0, str(EXTERNAL_DIR))
sys.path.insert(0, str(SOURCE_CODE_DIR))

from benchmarking import adapter_provenance, git_revision, runtime_metadata  # noqa: E402
import data as official_data  # noqa: E402
import sde as official_sde  # noqa: E402
from runner import Runner  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the official TSBM brain workload with GPU timing."
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument(
        "--evaluation-samples",
        type=int,
        help="Endpoint sample count (default: the full held-out brain split).",
    )
    parser.add_argument("--inference-batch-size", type=int, default=512)
    parser.add_argument("--inference-warmup", type=int, default=1)
    parser.add_argument("--inference-repeats", type=int, default=5)
    return parser.parse_args()


def make_options(args: argparse.Namespace) -> SimpleNamespace:
    checkpoint_dir = EXTERNAL_DIR / "tsbm" / "checkpoints" / "brain"
    results_dir = EXTERNAL_DIR / "tsbm" / "results" / "brain"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(
        problem_name="brain",
        seed=args.seed,
        gpu=int(args.device.split(":")[-1]),
        device=args.device,
        load=None,
        T=1.0,
        t0=0.0,
        interval=100,
        forward_net="res",
        backward_net="res",
        num_res_block=1,
        sde_type="tbm",
        sigma=1.0,
        diffu=2.0,
        sigma_max=50.0,
        sigma_min=0.01,
        beta_max=20.0,
        beta_min=0.1,
        train_method="alternate",
        use_arange_t=False,
        reuse_traj=False,
        use_corrector=True,
        train_bs_x=100,
        train_bs_t=10,
        num_stage=1,
        num_epoch=1,
        num_corrector=1,
        samp_bs=100,
        num_itr=args.iterations,
        snapshot_freq=0,
        ckpt_freq=0,
        lr=1e-4,
        lr_f=1e-4,
        lr_b=1e-4,
        lr_gamma=0.99,
        lr_step=1000,
        l2_norm=0.0,
        optimizer="AdamW",
        grad_clip=None,
        noise_type="gaussian",
        snr=0.05,
        log_tb=False,
        log_fn="brain/benchmark",
        ckpt_path=str(checkpoint_dir),
        eval_path=str(results_dir),
    )


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def peak_memory(device: torch.device) -> int | None:
    if device.type != "cuda":
        return None
    return torch.cuda.max_memory_allocated(device)


def latency_summary(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    p95_index = min(len(ordered) - 1, int(0.95 * len(ordered)))
    return {
        "mean": statistics.fmean(samples),
        "median": statistics.median(samples),
        "p95": ordered[p95_index],
    }


def endpoint_metrics(pred: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    w1 = SamplesLoss(loss="sinkhorn", p=1, blur=0.05)(pred, target)
    w2_value = SamplesLoss(
        loss="sinkhorn", p=2, blur=0.05, scaling=0.9
    )(pred.double(), target.double())
    if float(w2_value.item()) < -1e-10:
        raise FloatingPointError(
            f"converged p=2 Sinkhorn divergence is negative: {w2_value.item()}"
        )
    w2 = w2_value.clamp_min(0.0).sqrt()
    return {"W1": w1.item(), "sqrt_W2": w2.item()}


def main() -> None:
    args = parse_args()
    output = args.output.expanduser().resolve()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")
    if (
        args.iterations <= 0
        or (args.evaluation_samples is not None and args.evaluation_samples <= 0)
        or args.inference_batch_size <= 0
        or args.inference_repeats <= 0
    ):
        raise ValueError("iterations, sample counts, and repeats must be positive")
    if args.inference_warmup < 0:
        raise ValueError("inference warmup must be non-negative")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.set_default_tensor_type(torch.cuda.FloatTensor)
    torch.set_default_device(device)
    torch.set_default_dtype(torch.float32)

    opt = make_options(args)
    result: dict[str, Any] = {
        "schema_version": 2,
        "status": "running",
        "baseline": "topological_schrodinger_bridge_matching",
        "method": "tsbm-bm",
        "task": "brain",
        "source_revision": git_revision(SOURCE_DIR),
        "adapter": adapter_provenance(EXTERNAL_DIR.parent),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "configuration_status": "reconstructed",
        "configuration_note": (
            "The official release comments out brain dispatch and does not include "
            "default_brain_config.py. General paper settings and the released "
            "single-cell defaults are used; the documented complexity workload "
            "fixes one stage and 2000 iterations."
        ),
        "configuration": vars(opt),
    }

    old_cwd = Path.cwd()
    original_tqdm = official_sde.tqdm
    original_get_data_dim = official_data.get_data_dim
    try:
        os.chdir(SOURCE_CODE_DIR)
        official_sde.tqdm = lambda iterable, **_: iterable
        official_data.get_data_dim = lambda problem_name: [
            official_data.GraphDataProcessor(
                problem_name=problem_name
            ).get_data_dim
        ]
        runner = Runner(opt)
        runner.log_sb_alternate_train = lambda *_, **__: None

        forward_parameters = sum(
            parameter.numel() for parameter in runner.z_f.parameters()
        )
        backward_parameters = sum(
            parameter.numel() for parameter in runner.z_b.parameters()
        )
        result["parameter_count_per_direction"] = forward_parameters
        result["parameter_count_total"] = forward_parameters + backward_parameters

        synchronize(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        training_start = time.perf_counter()
        runner.sb_alternate_train_stage(
            opt, stage=0, epoch=1, direction="backward"
        )
        runner.sb_alternate_train_stage(
            opt, stage=0, epoch=1, direction="forward"
        )
        synchronize(device)
        result["training"] = {
            "seconds": time.perf_counter() - training_start,
            "stages": 1,
            "iterations_per_direction": args.iterations,
            "optimizer_updates": 2 * args.iterations,
            "trajectory_batch_size": opt.samp_bs,
            "train_batch_x": opt.train_bs_x,
            "train_batch_t": opt.train_bs_t,
            "peak_memory_bytes": peak_memory(device),
            "excludes_interstage_evaluation": True,
        }

        evaluation_samples = (
            len(runner.q.gs0_test)
            if args.evaluation_samples is None
            else args.evaluation_samples
        )
        if evaluation_samples > len(runner.p.gs1_test):
            raise ValueError("evaluation samples exceed the held-out brain split")
        runner.p.batch_size = evaluation_samples
        runner.q.batch_size = evaluation_samples
        runner.z_f.eval()
        runner.z_b.eval()
        synchronize(device)
        evaluation_start = time.perf_counter()
        with (
            torch.inference_mode(),
            runner.ema_f.average_parameters(),
            runner.ema_b.average_parameters(),
        ):
            forward_xs, _, _ = runner.dyn.sample_traj(
                runner.ts, runner.z_f, save_traj=True, if_seed=True
            )
            target = runner.q.sample(if_seed=True)
            metrics = endpoint_metrics(
                forward_xs[:, -1, :],
                target,
            )
        synchronize(device)
        result["evaluation"] = {
            "seconds": time.perf_counter() - evaluation_start,
            "samples": evaluation_samples,
            "direction": "forward",
            "target": "full_held_out_empirical_target",
            "metric": "forward_to_target_sinkhorn",
            "p2_scaling": 0.9,
            "metrics": metrics,
        }

        runner.p.batch_size = args.inference_batch_size
        runner.q.batch_size = args.inference_batch_size
        runner.z_f.eval()
        with torch.inference_mode(), runner.ema_f.average_parameters():
            for _ in range(args.inference_warmup):
                runner.dyn.sample_traj(
                    runner.ts, runner.z_f, save_traj=False, if_seed=False
                )
            synchronize(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            samples = []
            for _ in range(args.inference_repeats):
                synchronize(device)
                start = time.perf_counter()
                runner.dyn.sample_traj(
                    runner.ts, runner.z_f, save_traj=False, if_seed=False
                )
                synchronize(device)
                samples.append(time.perf_counter() - start)

        result["inference"] = {
            "measurement": "end_to_end_sde_sample_traj",
            "direction": "forward",
            "batch_size": args.inference_batch_size,
            "source_split": "train",
            "solver": "euler_maruyama",
            "solver_steps": opt.interval,
            "warmup": args.inference_warmup,
            "repeats": args.inference_repeats,
            "seconds": latency_summary(samples),
            "peak_memory_bytes": peak_memory(device),
        }
        result["status"] = "complete"
    except BaseException as error:
        result["status"] = "failed"
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        official_sde.tqdm = original_tqdm
        official_data.get_data_dim = original_get_data_dim
        os.chdir(old_cwd)
        result["runtime"] = runtime_metadata(device)
        result["finished_at"] = datetime.now(timezone.utc).isoformat()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(f"Benchmark JSON: {output}")


if __name__ == "__main__":
    main()
