# Pinned external baseline

The workshop artifact compares against the official I-TFM implementation on the brain task. The upstream checkout is unmodified and ignored by Git; this directory tracks its exact revision, isolated lockfile, and the thin adapter that enforces the paper's fixed train/validation/test partition and metric protocol.

## Checkout

Run from the repository root:

```bash
git clone https://github.com/KacperWyrwal/topological-flow-matching.git external/sources/topological-flow-matching
git -C external/sources/topological-flow-matching checkout 50fac00142595375a72b893b7fd6b40691debe21
```

The machine-readable pin is in `revisions.json`.

## Environment

Create the isolated Python 3.11 environment with:

```bash
uv sync --frozen --project external/tfm
```

TFM is installed from the pinned checkout. The wrapper also declares `scanpy`, which the upstream package imports but omits from its package metadata.

## Paper run

Use the root suite runner; it validates the source revision, the repository state, every completed record, and all ten seeds:

```bash
uv run --frozen --extra cuda paper-suite
```

For a non-mutating preview of the 180 commands, run `uv run --frozen paper-suite --dry-run`. Raw logs, JSON records, and checkpoints live under the ignored `paper_results/neurips-workshop-v1/` directory; the compact evidence exported from those records is tracked under `paper/evidence/neurips-workshop-v1/`.
