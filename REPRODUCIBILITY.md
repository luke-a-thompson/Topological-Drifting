# Reproducibility

The paper is generated from one named suite, `neurips-workshop-v1`, defined in [`paper/suite-v1.json`](paper/suite-v1.json). It contains 18 variants and seeds 0--9: ten MLP Euclidean/Hodge runs over five tasks, two brain GCN Euclidean/Hodge runs, five earthquake GCN capacity, propagation, alignment, and geometry controls, and one pinned brain I-TFM run. This is the complete claim-bearing experiment set.

## 1. Verify inputs

Use `sha256sum -c datasets/SHA256SUMS` to verify all retained dataset files. The fixed brain partition is defined by [`paper/splits/brain-v1.json`](paper/splits/brain-v1.json); native and I-TFM runs independently reconstruct that partition and verify its three index hashes.

## 2. Install environments

Install the native GPU environment with:

```bash
uv sync --frozen --extra cuda --extra paper
```

Prepare the pinned external source and environment exactly as described in [`external/README.md`](external/README.md). CPU-only tests need neither the CUDA extra nor the external checkout.

## 3. Validate before measurement

```bash
uv run --frozen ruff format --check .
uv run --frozen ruff check .
JAX_PLATFORMS=cpu uv run --frozen pytest
uv run --frozen paper-suite --dry-run
uv build
```

The dry run prints 180 independent commands. Each seed is a separate process so framework state and GPU accounting cannot leak between measurements.

## 4. Tag and execute

Final measurements must start from a clean, tagged commit. Run:

```bash
uv run --frozen --extra cuda paper-suite
```

The native runner uses the selected GPU through `CUDA_VISIBLE_DEVICES`, and the suite records the Git revision, complete tracked diff hash, hashes and contents of untracked files, lockfile hash, runtime versions, split hashes, operator hash, command, seed, checkpoint hash, endpoint metrics, synchronized training time, validation time, and synchronized inference latency. I-TFM records its official source revision and the same adapter-repository state. `--resume` reuses only records that pass all identity and provenance checks; `--overwrite` reruns all records; `--keep-going` records failures and continues. `--allow-dirty` exists only for development measurements and must not be used for the paper.

## 5. Export compact evidence and build the paper

Raw JSON, logs, and checkpoints stay under `paper_results/neurips-workshop-v1/` and are not committed. After a complete suite, export the claim-bearing scalar rows and provenance, then rebuild the manuscript:

```bash
uv run --frozen --extra paper python neureps_paper/build_artifacts.py --results paper_results/neurips-workshop-v1 --export-evidence
bash neureps_paper/build.sh
```

The export refuses incomplete, mismatched, dirty-worktree, or untagged suites and verifies every archived checkpoint against its recorded hash. It writes the compact CSV and provenance manifest under `paper/evidence/neurips-workshop-v1/`, then derives the LaTeX tables, numeric macros, intervention diagnostics, and two figures from those tracked rows. Running the artifact builder with `--check` detects manual edits or stale generated files.

## 6. Archive full run state

Create the checkpoint archive only after the suite and paper checks pass:

```bash
tar --exclude='*.log' -czf paper_results/neurips-workshop-v1-checkpoints.tar.gz paper_results/neurips-workshop-v1
sha256sum paper_results/neurips-workshop-v1-checkpoints.tar.gz > paper_results/neurips-workshop-v1-checkpoints.tar.gz.sha256
```

Store this archive in the workshop artifact service or another durable release location and record the public URL and checksum in the evidence provenance file before submission. The Git repository intentionally carries only compact evidence, not model checkpoints or verbose logs.
