# External baselines

This directory keeps the official TFM and TSBM implementations isolated from
the Topological Drifting environment. Upstream source trees are unmodified and
ignored by Git; only revisions, uv lockfiles, and thin benchmark adapters are
tracked here.

## Checkout

Run from the repository root:

```bash
git clone https://github.com/KacperWyrwal/topological-flow-matching.git \
  external/sources/topological-flow-matching
git -C external/sources/topological-flow-matching checkout \
  50fac00142595375a72b893b7fd6b40691debe21

git clone https://github.com/cookbook-ms/topological_SB_matching.git \
  external/sources/topological-sb-matching
git -C external/sources/topological-sb-matching checkout \
  80f82bb33ecdf0795b8db8f5d251478df92ee46b
```

The exact revisions and the older TSBM revision cited by TFM are recorded in
`revisions.json`.

## Environments

Each baseline has its own Python 3.11 environment:

```bash
uv sync --project external/tfm
uv sync --project external/tsbm
```

TFM is installed editable from its official checkout. TSBM is not packaged, so
its adapter adds the official code directory to `sys.path`; its dependencies
remain locked independently. The TSBM source requests PyTorch 2.0.1, whose
CUDA 11.7 wheel cannot execute on the benchmark RTX 5080 (`sm_120`). The GPU
benchmark environment therefore uses the same locked PyTorch 2.13/CUDA 13
runtime as TFM. This is a runtime compatibility override; the TSBM source is
unchanged.

The TFM wrapper also installs `scanpy>=1.9.1`, as listed in the upstream
`requirements.txt`. It is missing from the upstream package metadata even
though `topofm.__init__` imports it.

## Model benchmark

The adapters benchmark the official residual network used by the released
single-cell TSBM configuration and by the released TFM experiment configs:

```bash
uv run --project external/tfm python external/tfm/benchmark.py \
  --method i-tfm --task brain
uv run --project external/tsbm python external/tsbm/benchmark.py \
  --task brain
```

Both commands emit the same JSON schema. The reported latency is deliberately
labelled `model_forward`, not generation latency: it excludes data loading,
topological operators, SDE integration, and checkpoint loading. Set
`--model-evaluations 1000` to time the network workload of a 1000-step solver,
but do not present that as end-to-end sampling time.

The GPU end-to-end runners accept an explicit JSON output:

```bash
uv run --project external/tfm python external/tfm/run_benchmark.py \
  --output external/benchmark_results/tfm-brain.json \
  experiment=brain/itfm run.device=cuda run.use_wandb=false \
  plot.history.enabled=false plot.predictions.enabled=false

uv run --project external/tsbm python external/tsbm/run_benchmark.py \
  --output external/benchmark_results/tsbm-brain.json
```

For paper runs, use the root orchestrator so seeds, logs, source checks, and
aggregate tables are handled consistently:

```bash
uv run paper-baselines --num-seeds 10
```

The upstream TSBM environment lists `torchcfm` only for preparing single-cell
data; it is intentionally absent from the model benchmark environment.
