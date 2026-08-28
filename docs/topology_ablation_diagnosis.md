# Why the Hodge ablation is null

## Bottom line

The current experiments do **not** show that Hodge Drifting improves endpoint
generation over matched Euclidean Drifting. This is not a hidden implementation
failure: the Hodge operators are active, but the present construction is mainly
an invertible spectral preconditioner with the same target equilibrium as the
Euclidean objective. On the canonical tasks, the resulting optimization
directions are too similar for a reliable endpoint advantage.

The mathematical extension remains valid as a geometry-aware fixed-point
construction. What is unsupported is the stronger empirical claim that this
particular extension improves endpoint quality. That claim should be removed
unless a substantively redesigned method succeeds on fresh confirmation runs.

## Decisive matched results

Lower W1 is better.

| Dataset and matched model | Hodge Drifting | Euclidean Drifting | Conclusion |
|---|---:|---:|---|
| Brain, spatial GCN, 100 epochs, seeds 58--67 | 5.8476 +/- 0.1553 | **5.8213 +/- 0.1400** | Hodge wins 4/10; paired `p=0.6200` |
| Earthquakes, spatial GCN, 20 epochs, seeds 45--54 | 5.72539 +/- 0.00421 | **5.72437 +/- 0.00438** | Hodge wins 2/10; paired `p=0.0920` |

For earthquakes, both active GCNs decisively beat the exact graph-disabled
control (`5.75338 +/- 0.00183`). The Euclidean GCN improvement is actually
slightly larger: `-0.02901` W1 versus `-0.02799` for Hodge. Therefore the
previous 10/10 improvement is evidence for the graph architecture, not the
Hodge Drifting geometry.

The original 10-seed MLP geometry comparison is likewise null across all five
tasks. No current real-data experiment identifies a reliable Hodge-objective
advantage.

## What the implementation is doing

Ignoring finite-batch notation, the Hodge displacement filter is

\[
S=\exp(-\tau L),
\]

and the loss metric is

\[
G=I+\alpha L.
\]

When Hodge and Euclidean affinities are similar, the sample-space gradient is,
up to the per-temperature scalar normalization, approximately

\[
G S V_{\mathrm{Euc}}.
\]

In a Laplacian eigenmode with eigenvalue \(\lambda\), this multiplies the
Euclidean field by

\[
(1+\alpha\lambda)\exp(-\tau\lambda).
\]

Thus the method changes conditioning and spectral emphasis; it does not change
the desired endpoint distribution. At the canonical defaults, `G` is positive
definite and `S` is full rank on every active benchmark space. Subject to the
usual identifiability conditions, Hodge and Euclidean Drifting therefore have
the same population fixed point.

This makes a tied endpoint result after adequate optimization plausible. The
places to expect an advantage are optimization speed, finite-sample
regularization, or constrained/low-capacity settings, not a different
well-optimized asymptotic endpoint.

## Why the effective difference is small

Diagnostics on three trained brain cohorts found:

- correlation between normalized Hodge and Euclidean pairwise distances:
  `0.9999996`;
- mean cosine between the resulting sample gradients: `0.9946`;
- mean relative gradient difference: about `0.120`.

The normalized brain Laplacian has spectrum approximately `[0, 1.5028]`.
With `alpha=0.1`, the metric weights span only `[1, 1.1503]`. Roughly 69% of
the observed signal energy is already in the lowest half of the spectrum.
Distance normalization removes global metric scale, and per-temperature RMS
normalization removes global heat attenuation. What survives is a relatively
small directional anisotropy.

On earthquakes, the canonical gradient cosine is about `0.979`. Increasing
`tau` to `2` makes the field genuinely different (cosine about `0.664`) but
hurts validation W1, so the null result is not simply caused by a no-op filter.

Adaptive optimization further weakens a pure conditioning story: AdamW
normalizes parameter-gradient scales using running second moments. It does not
exactly cancel a non-diagonal graph filter, but it reduces the benefit one
would expect from a fixed preconditioner.

## Checks that did not rescue the result

### Drift normalization

Fresh matched brain seeds 68--69 were trained for 100 epochs with
per-temperature RMS drift normalization on and off.

| Setting | Hodge W1 | Euclidean W1 | Hodge minus Euclidean |
|---|---:|---:|---:|
| Normalization on | 5.7660 | 5.7906 | -0.0245 |
| Normalization off | 5.8452 | 5.8914 | -0.0462 |

Disabling normalization made both methods worse. It improved the two-seed
relative Hodge difference by only `0.0217`, which is not reliable evidence.

### Topology-sensitive endpoint metrics

The existing ten matched brain checkpoints were rescored post hoc with
Hodge-Sobolev, heat-weighted, and Dirichlet embeddings. Hodge was slightly
worse on each distributional metric. It improved the lowest-frequency band
energy mismatch but worsened the remaining spectral bands. The ambient-W1
null is therefore not hiding a clear graph-fidelity gain.

### Minimal geometry corrections

On unused earthquake development seeds 35--39:

| Validation setting | Mean validation W1 |
|---|---:|
| Full Hodge, `alpha=0.1`, `tau=0.5` | **5.73114** |
| TFM-strength smoothing, `alpha=0.1`, `tau=2` | 5.73825 |
| Heat only, `alpha=0`, `tau=0.5` | 5.73122 |

Neither copying TFM's heat coefficient nor removing the opposing Sobolev
metric improves the objective.

### Hodge-decomposed ocean rescue diagnostic

A later three-seed development experiment tested a parameter-matched generator
that separates the released ocean basis into 94 gradient and 406 curl modes.
All checkpoints were selected at epoch 4 of the same 20-epoch protocol.

| Model and training objective | Checkpoint W1 |
|---|---:|
| Euclidean MLP (648,180 parameters) | 1.68426 +/- 0.03037 |
| Euclidean GCN (649,461 parameters) | 1.68341 +/- 0.03062 |
| Hodge-decomposed GCN, Euclidean loss (648,712 parameters) | **1.68106 +/- 0.03077** |
| Hodge-decomposed GCN, component-wise Hodge loss (648,712 parameters) | 1.68441 +/- 0.03063 |

The decomposed architecture is lower than the full Euclidean GCN on all three
development seeds, but only by `0.00235` W1 and with a three-seed 95% interval
that includes zero. Component-wise Hodge training is worse than the same
decomposed architecture with Euclidean training by `0.00335` W1.

There is nevertheless a topology-specific signal: on a fixed 512-sample
component diagnostic, component-wise Hodge training reduces curl-component W1
from `0.05385` to `0.03458` (35.8%) while increasing gradient-component W1 from
`1.72848` to `1.73367` (0.3%). Thus the construction reallocates accuracy toward
the nearly curl-free target component, but does not improve ambient endpoint
quality. This can motivate a preregistered constraint-fidelity study; it does
not rescue the ambient-W1 claim.

## Why TFM and TSBM can improve while this does not

Topological Flow Matching and Topological Schrödinger Bridge Matching insert an
autonomous Laplacian drift

\[
-\kappa L X_t
\]

into a time-dependent reference process. This changes the complete conditional
bridge path, its regression targets, and the dynamics used at inference.
Their Euclidean baselines use different paths and can be much harder to learn.

The current Drifting model has no physical-time bridge. It directly learns a
one-step endpoint map and applies `exp(-tau L)` to its attraction/repulsion
displacements. Because the positive and negative coefficients have equal total
mass, any query-only autonomous drift cancels from this antisymmetric field.
The result is a filtered distribution-discrepancy direction, not the
topological reference dynamics used by TFM or TSBM.

This also explains the headline numbers. Published TFM reports brain W1 around
`11.71` for I-CFM and `6.33` for I-TFM, while matched Euclidean Drifting here is
already around `5.82` with one-step inference. Topology repairs a path-learning
problem in CFM that direct Euclidean Drifting largely avoids. There is little
remaining endpoint gap for the Hodge preconditioner to close.

## Defensible paper decisions

There are three honest directions.

1. **Reframe the result.** Present Drifting as an efficient direct generator
   for structured scientific signals. State that Hodge preconditioning is
   theoretically admissible but empirically neutral, and emphasize that
   topology-aware continuous dynamics are not necessary for these endpoint
   tasks. This is a different paper claim, not a positive topology-ablation
   claim.
2. **Redesign the method.** Introduce path- or training-progress-dependent
   Laplacian dynamics, or a discrepancy-gated autonomous heat term that
   vanishes at distributional equilibrium. This requires new fixed-point
   analysis and fresh experiments; it is not a parameter tweak.
3. **Target a setting where geometry is necessary.** Use group-valued
   cochains, constrained edge flows, cross-graph generalization, or a
   predeclared low-data/low-capacity benchmark. The current fully observed
   vector-space endpoints do not require Hodge geometry for feasibility.

What is not defensible is selecting a favorable two-seed setting, claiming the
GCN gain as a Hodge-objective gain, or continuing small hyperparameter sweeps on
held-out results.

## Artifacts

- `paper_results/protocol_corrected_gcn_hodge_brain_100epochs/`
- `paper_results/protocol_corrected_gcn_euclidean_brain_100epochs_2seeds/`
- `paper_results/protocol_corrected_gcn_hodge_earthquakes_spatial/`
- `paper_results/protocol_corrected_gcn_euclidean_earthquakes_spatial/`
- `paper_results/earthquakes_gcn_geometry_comparison.json`
- `paper_results/brain_drift_normalization_ablation_100epochs.json`
- `paper_results/brain_topology_metric_diagnostic.json`
- `paper_results/earthquakes_tau_0_5_validation/`
- `paper_results/earthquakes_tau_2_validation/`
- `paper_results/earthquakes_heat_only_validation/`
- `paper_results/ocean_hodge_decomposition_ablation_dev/comparison.json`
