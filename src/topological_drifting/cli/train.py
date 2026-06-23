"""Train a registered drifting experiment."""

from __future__ import annotations

import argparse
import tempfile
import time
from functools import partial
from pathlib import Path

import jax.random as jr
import optax

from topological_drifting.train import (
    drifting_loss,
    evaluate_endpoint_wasserstein,
    make_experiment_geometry,
    make_eval_loader,
    make_loader,
    train,
)
from topological_drifting.train.experiments import EXPERIMENTS, resolve_experiment


def parse_temps(value: str) -> tuple[float, ...]:
    temps = tuple(float(part.strip()) for part in value.split(",") if part.strip())
    if not temps:
        raise argparse.ArgumentTypeError("--temps must contain at least one value.")
    if any(temp <= 0.0 for temp in temps):
        raise argparse.ArgumentTypeError("--temps values must be positive.")
    return temps


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=tuple(EXPERIMENTS))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--optimizer", choices=("adamw", "adam"), default="adamw")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float)
    parser.add_argument("--width-size", type=int)
    parser.add_argument("--depth", type=int)
    parser.add_argument("--model-kind", choices=("residual_nn", "residual_map", "gcn"))
    parser.add_argument("--temp", type=float, default=1.0)
    parser.add_argument(
        "--temps",
        type=parse_temps,
        help="Comma-separated temperatures for aggregated drifting fields.",
    )
    parser.add_argument("--geometry", choices=("hodge", "euclidean"), default="hodge")
    parser.add_argument("--metric-alpha", type=float, default=0.1)
    parser.add_argument("--smooth-tau", type=float, default=0.5)
    parser.add_argument(
        "--kernel-normalization",
        choices=("joint", "y", "xy"),
        default="joint",
        help="'joint' preserves the original implementation; 'y'/'xy' use paper-style separate positive/negative softmax kernels.",
    )
    parser.add_argument("--normalize-distances", action="store_true")
    parser.add_argument("--normalize-drift", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--spectral", action="store_true")
    parser.add_argument("--metric-samples", type=int, default=512)
    parser.add_argument("--metric-repeats", type=int, default=16)
    parser.add_argument("--metric-blur", type=float, default=0.05)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.spectral and args.experiment != "brain":
        raise ValueError("--spectral is only wired for the brain experiment.")
    model_key, train_key = jr.split(jr.PRNGKey(args.seed))

    spec = EXPERIMENTS[args.experiment]
    batch_size = spec.batch_size if args.batch_size is None else args.batch_size
    grad_clip = spec.grad_clip if args.grad_clip is None else args.grad_clip
    train_ds, model, loss_kwargs = resolve_experiment(
        args.experiment,
        key=model_key,
        split="train",
        data_root=args.data_root,
        spectral=args.spectral,
        width_size=args.width_size,
        depth=args.depth,
        model_kind=args.model_kind,
    )
    dataset_type = spec.dataset
    dataset_kwargs = {"spectral": True} if args.spectral else {}
    val_ds = dataset_type(data_root=args.data_root, split="val", **dataset_kwargs)
    test_ds = dataset_type(data_root=args.data_root, split="test", **dataset_kwargs)
    geometry = make_experiment_geometry(
        args.experiment,
        train_ds,
        kind=args.geometry,
        metric_alpha=args.metric_alpha,
        smooth_tau=args.smooth_tau,
    )

    loss_fn = partial(
        drifting_loss,
        geometry=geometry,
        temp=args.temp,
        temps=args.temps,
        normalize_distances=args.normalize_distances,
        kernel_normalization=args.kernel_normalization,
        normalize_drift=args.normalize_drift,
        **loss_kwargs,
    )
    train_start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="topological-drifting-") as tmpdir:
        if args.optimizer == "adamw":
            optimizer = optax.adamw(args.lr, weight_decay=args.weight_decay)
        else:
            optimizer = optax.adam(args.lr)
        if grad_clip is not None:
            optimizer = optax.chain(optax.clip_by_global_norm(grad_clip), optimizer)

        checkpoint_model, final_model, _opt_state, history = train(
            model,
            make_loader(train_ds, batch_size),
            loss_fn,
            optimizer=optimizer,
            key=train_key,
            val_loader=make_eval_loader(val_ds, batch_size),
            test_loader=make_eval_loader(test_ds, batch_size),
            epochs=args.epochs,
            checkpoint_path=Path(tmpdir) / "best.eqx",
            progress=True,
        )
    train_time_s = time.perf_counter() - train_start
    train_key, metric_key = jr.split(train_key)
    metric_start = time.perf_counter()
    output_transform = test_ds.inverse_transform if args.spectral else None
    checkpoint_metrics = evaluate_endpoint_wasserstein(
        checkpoint_model,
        test_ds,
        key=metric_key,
        **loss_kwargs,
        n_samples=args.metric_samples,
        repeats=args.metric_repeats,
        blur=args.metric_blur,
        output_transform=output_transform,
    )
    final_metrics = evaluate_endpoint_wasserstein(
        final_model,
        test_ds,
        key=metric_key,
        **loss_kwargs,
        n_samples=args.metric_samples,
        repeats=args.metric_repeats,
        blur=args.metric_blur,
        output_transform=output_transform,
    )
    metric_time_s = time.perf_counter() - metric_start
    best_epoch = int(history["best_epoch"][0]) + 1
    print()
    print(f"Experiment: {args.experiment}")
    print(f"Frame: {'spectral' if args.spectral else 'standard'}")
    print(f"Best checkpoint epoch: {best_epoch}/{args.epochs}")
    print("Checkpoint:")
    print(f"  val loss:   {history['val'][best_epoch - 1]:.6g}")
    print(f"  test loss:  {history['test'][0]:.6g}")
    print(
        f"  W1:         {checkpoint_metrics['w1_mean']:.6g} "
        f"+/- {checkpoint_metrics['w1_std']:.6g}"
    )
    print(
        f"  sqrt-W2:    {checkpoint_metrics['sqrt_w2_mean']:.6g} "
        f"+/- {checkpoint_metrics['sqrt_w2_std']:.6g}"
    )
    print("Final epoch:")
    print(f"  train loss: {history['train'][-1]:.6g}")
    print(f"  val loss:   {history['val'][-1]:.6g}")
    print(f"  test loss:  {history['test_final'][0]:.6g}")
    print(
        f"  W1:         {final_metrics['w1_mean']:.6g} "
        f"+/- {final_metrics['w1_std']:.6g}"
    )
    print(
        f"  sqrt-W2:    {final_metrics['sqrt_w2_mean']:.6g} "
        f"+/- {final_metrics['sqrt_w2_std']:.6g}"
    )
    print("Timing:")
    print(f"  train:     {train_time_s:.3f}s")
    print(f"  inference: {metric_time_s:.3f}s")


if __name__ == "__main__":
    main()
