# Reproducible paper benchmarks

The paper workflow has two entry points:

- `paper-experiments` runs the canonical Topological Drifting configuration.
- `paper-baselines` runs pinned external I-TFM and TSBM implementations in
  their isolated uv environments.

Each task/seed is a separate process. This isolates framework state and GPU
memory accounting and leaves a per-run log if a run fails.

## Topological Drifting

Run all five registered experiments over seeds 0 through 9:

```bash
uv run paper-experiments \
  --num-seeds 10 \
  --output-dir paper_results/topological_drifting
```

The default experiment set is `brain`, `earthquakes`, `single_cell`, `traffic`,
and `ocean`. The CLI delegates to `train`, so model, optimizer, geometry,
spectral frame, and dataset defaults remain defined by the canonical experiment
registry and training CLI.

Use explicit nonconsecutive seeds or select tasks with:

```bash
uv run paper-experiments \
  --seeds 1,4,9 \
  --experiments brain traffic
```

## External baselines

First prepare the pinned official checkouts and locked environments described in
[`external/README.md`](../external/README.md). Then run:

```bash
uv run paper-baselines \
  --num-seeds 10 \
  --output-dir paper_results/baselines
```

The verified baseline matrix is:

| Method | Tasks |
|---|---|
| I-TFM | brain, earthquakes, single_cell, traffic, ocean |
| TSBM-BM | brain |

TSBM's release omits the brain configuration and comments out brain dispatch.
The adapter therefore remains explicitly labelled `reconstructed`; it uses the
paper's general settings, released model and sampler, and documented
one-stage/2,000-iteration workload. No unverified TSBM task is run silently.

The TSBM endpoint metric reproduces its released evaluation: Sinkhorn W1 and
square-rooted W2 between the forward endpoint and the target endpoint sampled
by the backward trajectory. I-TFM uses its official task configuration and
evaluation implementation. Raw records normalize the latter metric name to
`sqrt_W2` because both upstream implementations already apply the square root.

## Outputs

Each output directory contains:

- `<method>/<task>/seed-<n>.json`: complete raw metrics and provenance.
- `<method>/<task>/seed-<n>.log`: subprocess output.
- `runs.csv`: one row per seed with timings, memory, parameters, and metrics.
- `summary.csv`: mean, sample standard deviation, median, minimum, and maximum
  for each method/task.
- `summary.json`: the full run manifest, exact commands, source revisions,
  configuration, failures, and aggregate statistics.

Topological Drifting records checkpoint and final metrics separately. Paper
quality tables should use checkpoint metrics because checkpoint selection uses
the validation endpoint metric.

## Run control

Paper runs require a clean worktree and pinned external revisions. For
development-only measurements, `--allow-dirty` records the dirty provenance
instead of refusing to run.

- `--resume` reuses validated complete records and reruns incomplete ones.
- `--overwrite` reruns every selected record.
- `--keep-going` continues after a failed task/seed.
- `--dry-run` prints the exact subprocess matrix without executing it.
- `--seeds` and `--num-seeds` are mutually exclusive and one is required.

Inference defaults are batch 512, one warmup, and five synchronized repeats.
Raw inference latency is an end-to-end generation call for each method:
Topological Drifting uses one endpoint prediction, I-TFM uses its configured
1,000-step SDE solver, and TSBM uses its configured 100-step solver. These are
deployment workloads, not equal-NFE network benchmarks.
