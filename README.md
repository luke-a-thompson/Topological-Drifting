# Topological Drifting

## Paper experiments

The reproducible experiment workflow is documented in
[`docs/paper_benchmarks.md`](docs/paper_benchmarks.md).

Run matched Topological Drifting and Euclidean Drifting experiments over ten
seeds:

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

The completed protocol-corrected suites are saved in:

- `paper_results/protocol_corrected/` (100 native runs);
- `paper_results/protocol_corrected_baselines/` (60 local baseline runs);
- `paper_results/protocol_corrected_gcn_hodge/` (10-run brain GCN+Hodge
  spectral diagnostic);
- `paper_results/protocol_corrected_gcn_hodge_spatial/` and
  `paper_results/protocol_corrected_gcn_hodge_spatial_control/` (fresh
  ten-seed spatial brain GCN+Hodge comparison);
- `paper_results/protocol_corrected_gcn_hodge_brain_100epochs/` and
  `paper_results/protocol_corrected_gcn_hodge_brain_100epochs_control/`
  (fresh ten-seed long-horizon brain comparison reaching W1 5--6);
- `paper_results/protocol_corrected_gcn_euclidean_brain_100epochs_2seeds/`
  (completed ten-seed matched Euclidean geometry suite; the suffix is
  historical);
- `paper_results/protocol_corrected_gcn_hodge_earthquakes_spatial/` and
  `paper_results/protocol_corrected_gcn_hodge_earthquakes_spatial_control/`
  (fresh ten-seed spatial earthquake GCN+Hodge comparison);
- `paper_results/protocol_corrected_gcn_euclidean_earthquakes_spatial/`
  (matched ten-seed spatial earthquake GCN+Euclidean control).

The matched brain and earthquake controls do not identify a Hodge-geometry
advantage. See `docs/topology_ablation_diagnosis.md` for the result and its
mechanistic explanation.

Use these directories for paper tables. Older result directories predate the
corrected endpoint metric, locked sample schedules, and mass-weighted traffic
frame.
