# Topological Drifting

This is the research artifact for *Euclidean Drifting as a Baseline for Topological Generative Modelling*. It asks a narrow question: when data are fixed-domain real-valued cochains, does Hodge--Sobolev geometry improve a strong Euclidean Drifting baseline? The tracked experiment suite contains only the five paper tasks, the matched Euclidean/Hodge comparisons, the reported GCN capacity and graph controls, and the pinned brain I-TFM comparison.

## Install

The native implementation requires Python 3.13 and [uv](https://docs.astral.sh/uv/). Create a CPU environment with `uv sync --frozen`; for NVIDIA GPU runs use `uv sync --frozen --extra cuda`. The I-TFM comparison has a separate Python 3.11 environment documented in [`external/README.md`](external/README.md).

## Verify the code

```bash
uv run --frozen ruff format --check .
uv run --frozen ruff check .
JAX_PLATFORMS=cpu uv run --frozen pytest
uv build
```

## Reproduce the paper

Preview the exact 18-variant, 10-seed matrix without running it:

```bash
uv run --frozen paper-suite --dry-run
```

After installing the CUDA and external environments, run the complete suite with `uv run --frozen --extra cuda paper-suite`. The runner refuses an uncommitted implementation by default, checks the pinned I-TFM revision, records code and lockfile provenance, verifies every result record, and writes raw outputs under the ignored `paper_results/neurips-workshop-v1/` directory. See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for the end-to-end protocol and [`paper/suite-v1.json`](paper/suite-v1.json) for the machine-readable matrix.

## Repository layout

- `src/topological_drifting/`: dataset adapters, Euclidean/Hodge geometries, MLP/GCN models, training, evaluation, and benchmark orchestration.
- `paper/`: the immutable suite and split manifests plus compact evidence exported from completed runs.
- `neureps_paper/`: LaTeX manuscript and evidence-derived tables and figures.
- `datasets/`: only files consumed by the paper suite; checksums and provenance are documented in [`datasets/README.md`](datasets/README.md).
- `external/tfm/`: the isolated adapter and lockfile for the pinned official I-TFM implementation.
- `tests/`: unit, invariant, data, CLI, and paper-protocol tests.

The code is licensed under Apache-2.0. Dataset redistribution terms are separate; consult the dataset notice before redistributing the repository.
