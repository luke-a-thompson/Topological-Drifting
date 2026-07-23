# Topological Drifting

## Paper experiments

The reproducible experiment workflow is documented in
[`docs/paper_benchmarks.md`](docs/paper_benchmarks.md).

Run every registered Topological Drifting experiment over ten seeds:

```bash
uv run paper-experiments --num-seeds 10
```

Run the pinned I-TFM and TSBM baseline workloads:

```bash
uv run paper-baselines --num-seeds 10
```

Both commands save each raw run and produce aggregate JSON and CSV tables with
endpoint metrics, training and inference times, parameter counts, memory use,
seeds, commands, runtime metadata, and source provenance.
