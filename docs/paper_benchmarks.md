# Reproducible paper benchmarks

The paper workflow has two entry points:

- `paper-experiments` runs matched Topological Drifting and Euclidean Drifting
  configurations.
- `paper-baselines` runs pinned external I-TFM and TSBM implementations in
  their isolated uv environments.

Each task/seed is a separate process. This isolates framework state and GPU
memory accounting and leaves a per-run log if a run fails.

## Native drifting methods

Run both drifting methods on all five registered experiments over seeds 0
through 9:

```bash
uv run paper-experiments \
  --num-seeds 10 \
  --output-dir paper_results/drifting
```

The default experiment set is `brain`, `earthquakes`, `single_cell`, `traffic`,
and `ocean`. The default methods are:

| Method | Geometry |
|---|---|
| Topological Drifting | Hodge/Sobolev distance and heat-smoothed displacement |
| Euclidean Drifting | Euclidean distance and displacement |

Both use the released Drifting Models
[JAX loss](https://github.com/lambertae/drifting/blob/main/drift_loss.py):
joint positive/negative affinity, self-interaction handling, feature scaling,
three temperatures, per-temperature drift normalization, and a stop-gradient
target. They share the dataset, active frame, source distribution, generator,
optimizer, training loop, model selection, and endpoint evaluation. Geometry
is the only method difference.

Keeping the same active frame makes this a controlled method comparison. For
the rank-truncated single-cell and ocean tasks, the precise baseline name is
“Euclidean Drifting in the matched spectral frame”; the available data does not
define a topology-free full-rank replacement.

Use explicit nonconsecutive seeds, select tasks, or run one method with:

```bash
uv run paper-experiments \
  --seeds 1,4,9 \
  --methods euclidean_drifting \
  --experiments brain traffic
```

The corrected brain GCN+Hodge architecture ablation uses the same runner,
training geometry, endpoint protocol, and collection format:

```bash
uv run paper-experiments \
  --num-seeds 10 \
  --methods topological_drifting \
  --experiments brain \
  --model-kind gcn \
  --width-size 512 \
  --depth 4 \
  --no-spectral \
  --gcn-residual-scale 0.1 \
  --epochs 100 \
  --output-dir paper_results/protocol_corrected_gcn_hodge_brain_100epochs
```

The validated earthquake comparison uses its unchanged task-sized architecture:

```bash
uv run paper-experiments \
  --num-seeds 10 \
  --methods topological_drifting \
  --experiments earthquakes \
  --model-kind gcn \
  --no-spectral \
  --gcn-residual-scale 0.1 \
  --output-dir paper_results/protocol_corrected_gcn_hodge_earthquakes_spatial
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

The reconstructed TSBM brain endpoint metric compares the forward endpoint with
the complete held-out empirical target (238 samples). The earlier
forward-endpoint-versus-backward-endpoint diagnostic is not a target-quality
metric and is no longer used. I-TFM uses its official task configuration and
evaluation implementation. Raw records normalize upstream `W2` metric names to
`sqrt_W2` because the adapters already apply the square root.

All corrected evaluators promote endpoint arrays to double precision. W1 keeps
the GeomLoss release default (`scaling=0.5`), while p=2 uses the
accuracy-oriented `scaling=0.9`; materially negative p=2 divergences raise
instead of being silently clamped. The locked endpoint schedules are one
evaluation per seed: full held-out brain, all 28 earthquakes, 3,398 held-out
traffic samples, a fresh 512-by-512 ocean draw, and the complete single-cell
day-wise construction.

## Outputs

Each output directory contains:

- `<method>/<task>/seed-<n>.json`: complete raw metrics and provenance.
- `<method>/<task>/seed-<n>.log`: subprocess output.
- `runs.csv`: one row per seed with timings, memory, parameters, and metrics.
- `summary.csv`: mean, sample standard deviation, median, minimum, and maximum
  for each method/task.
- `summary.json`: the full run manifest, exact commands, source revisions,
  configuration, failures, and aggregate statistics.

Both native drifting methods record checkpoint and final metrics separately.
Paper quality tables should use checkpoint metrics because checkpoint selection
uses the validation endpoint metric. Native paper runs also persist the selected
`.eqx` checkpoint beside each JSON record and record its SHA-256.

## Completed corrected suites

The July 28, 2026 protocol-corrected reruns are:

- `paper_results/protocol_corrected/`: 100/100 native runs, covering both
  drifting methods, all five tasks, and ten seeds;
- `paper_results/protocol_corrected_baselines/`: 60/60 local baseline runs,
  covering I-TFM on all five tasks and reconstructed TSBM-BM on brain;
- `paper_results/protocol_corrected_gcn_hodge/`: 10/10 original spectral
  GCN+Hodge diagnostic runs;
- `paper_results/protocol_corrected_gcn_hodge_spatial/` and
  `paper_results/protocol_corrected_gcn_hodge_spatial_control/`: 10/10 selected
  spatial brain GCN+Hodge runs and 10/10 exact scale-zero controls on fresh
  seeds;
- `paper_results/protocol_corrected_gcn_hodge_brain_100epochs/` and
  `paper_results/protocol_corrected_gcn_hodge_brain_100epochs_control/`: 10/10
  long-horizon brain GCN+Hodge runs and 10/10 exact scale-zero controls,
  reaching checkpoint W1 in the 5--6 range;
- `paper_results/protocol_corrected_gcn_euclidean_brain_100epochs_2seeds/`:
  despite its historical directory suffix, the completed suite contains 10/10
  matched 100-epoch spatial GCN+Euclidean brain runs;
- `paper_results/protocol_corrected_gcn_hodge_earthquakes_spatial/` and
  `paper_results/protocol_corrected_gcn_hodge_earthquakes_spatial_control/`:
  10/10 selected spatial earthquake GCN+Hodge runs and 10/10 exact scale-zero
  controls.
- `paper_results/protocol_corrected_gcn_euclidean_earthquakes_spatial/`:
  10/10 matched spatial earthquake GCN+Euclidean runs. Euclidean and Hodge are
  statistically unresolved (`p=0.0920`), while both beat the scale-zero
  control; the improvement is therefore attributed to the GCN architecture.

The pre-diagnosis corrected and architecture-comparison directories are
packaged in `paper_results/protocol_corrected_bundle.tar.gz`; verify it with the
adjacent `.sha256` file before copying. The matched earthquake GCN+Euclidean
suite and later null-result diagnostics postdate that bundle and must be
included when the release artifact is refreshed.

The old `paper_results/main/` and `paper_results/drifting/` directories predate
the corrected p=2 metric, endpoint schedules, and weighted traffic frame; do not
mix those rows into corrected tables.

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
Topological and Euclidean Drifting use one endpoint prediction, I-TFM uses its
configured 1,000-step SDE solver, and TSBM uses its configured 100-step solver.
These are deployment workloads, not equal-NFE network benchmarks.
