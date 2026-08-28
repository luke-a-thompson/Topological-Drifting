# Findings: Laplacians, Datasets, and Comparison to Topological Flow Matching

Summary of an investigation into (1) how to provide Laplacians to our five
canonical dataloaders compute-first, (2) cleaning up the data layer, and (3) how
our drifting method relates, task-wise, to Topological Flow Matching (TFM,
ICLR 2026).

## 1. Laplacian recompute feasibility (empirically verified)

We probed every shipped artifact to decide whether each dataset's Laplacian
variants can be recomputed from raw structure or must be loaded.

| Dataset | Raw structure on disk | Compute-first? |
|---|---|---|
| brain | `lapComb_unnormalized.mat` is integer `D−A` → binary adjacency recoverable | partial (see below) |
| earthquakes | a `networkx.Graph` in `eqs.pkl` | yes, all graph variants |
| traffic | `B1` (307×340 node–edge incidence) | yes, unnormalized Hodge |
| ocean | only `L1` (19023² csr) + grad/curl eigenpairs | load-only |
| single_cell | only 256 (rank-truncated) L eigenpairs, no graph | load-only |

### Exactness of recomputed vs shipped (confirmed numerically)

- **Bit-exact** (`np.array_equal`): brain `comb_unnorm` (= `D−A`), traffic
  `hodge` (= `B1ᵀB1`).
- **Machine-epsilon** (~1e-16, differs only in last float bit): brain `comb`
  (= `comb_unnorm / λ_max`), earthquakes `sym`.
- **Literally the shipped file** (loaded, identity): brain `sym`/`rw`, traffic
  `hodge_norm`.

### Key gotcha: brain has *two* graphs

`lapComb`/`lapComb_unnorm` come from a **binary** graph
(`lapComb = lapComb_unnorm / λ_max`, exact). But `lap.mat` (sym) and
`lap_rw.mat` (rw) are normalizations of a **different, weighted** graph whose
adjacency is **not shipped** — so `sym`/`rw` cannot be recomputed and are served
from disk. Earthquakes `sym` matches the binary-graph formula once isolated
nodes (14 of them) are mapped to zero rows. Traffic's shipped Hodge Laplacian is
a *normalized* operator (≠ `B1ᵀB1`), so only the unnormalized `hodge` is
recomputed.

## 2. Implementation delivered

- **`topology/laplacians.py`** — pure, dataset-agnostic math:
  `adjacency_from_comb_unnorm`, `graph_laplacian(A, kind)` for
  `comb_unnorm | comb | sym | rw`, and `hodge_laplacian(B1)`.
- **Unified surface** on every dataset: `ds.laplacian(kind="default")` with a
  `LAPLACIANS` capability tuple and `Literal`-typed `kind`. Compute-first where
  sound, load where not, behind one identical call site. Ocean/single-cell
  advertise no dense variants and raise, pointing at `.eigenpairs`.
- **`tests/test_laplacian_recompute.py`** — the gate proving recomputed ==
  shipped (5 tests, passing).
- **No shipped files deleted.** The plan's "remove imported" step was dropped:
  brain `sym`/`rw` and the normalized traffic Hodge cannot be regenerated, so
  deleting them would be irreversible data loss.

## 3. Released TFM benchmark protocol

The released `KacperWyrwal/topological-flow-matching` implementation is the
source of truth for executable comparison details. Its ITFM experiments all use
spectral coordinates and invert predictions to the ambient frame before generic
Wasserstein evaluation.

| Dataset | TFM task | Source distribution | Active dimension | Split |
|---|---|---|---:|---|
| brain | empirical → empirical | observed `x0` | 360 | 72/8/20% |
| earthquakes | analytic → empirical | fitted diagonal Gaussian | 576 | all 28 reused |
| traffic | analytic → empirical | fitted diagonal Gaussian | 340 | 72/8/20% |
| single-cell | empirical → empirical | observed `mu0` | 256 retained modes | one pair reused |
| ocean | analytic → analytic | initial EdgeGP | 500 shipped modes | fresh analytic samples |

For earthquakes and traffic, the source is **not** the heat-Gaussian prior
previously described here. In the active spectral frame, TFM sets its
coordinatewise mean and standard deviation to those of the final training
target. PyTorch's sample standard deviation is used (`correction=1`).

Ocean uses two zero-mean EdgeGP distributions. For each Hodge component and
eigenvalue `lambda`, the coefficient variance is
`sigma * exp(-kappa^2 * lambda / 2)`. The shipped artifact contains 94 gradient,
406 curl, and zero harmonic modes, so the released experiment is 500-dimensional
even though `num_eigenvectors: 50` remains unused in its YAML.

Generic endpoint reporting is GeomLoss Sinkhorn `W1` and square-rooted `W2`
with blur 0.05 after inverse frame transformation. Single-cell instead ranks
the predicted ambient mass, uses that ranking to assign day labels, and reports
day-wise PHATE-cloud metrics; checkpoint selection uses `W2_4`. Other released
experiments select on validation `W1`.

## 4. Current implementation

- All five registered experiments now resolve in their paper spectral frame by
  default. `--no-spectral` is retained for dense ambient ablations; single-cell
  and ocean require their shipped low-rank basis.
- `SpectralHodgeCochainGeometry` applies the Sobolev metric and heat smoother
  diagonally from eigenvalues, avoiding impossible 18k/19k dense Laplacians.
- Earthquake/traffic use training-fitted diagonal Gaussian samplers. Ocean uses
  independent analytic initial/terminal EdgeGP samplers. Empirical matching
  fields are independently resampled during training.
- Dataset split rules, the normalized traffic Hodge operator, inverse-frame
  endpoint evaluation, and the single-cell `W2_4` metric match the release.
- The drifting loss, checkpointed model, final model, validation loss, endpoint
  selection metric, test loss, `W1`, and square-rooted `W2` are reported
  separately so optimization loss is not mistaken for endpoint quality.

## 5. Comparison boundary

This is a task- and evaluation-aligned comparison, not an implementation of the
TFM model. TFM learns a time-dependent continuous flow and integrates an SDE/ODE;
this project retains the original one-step drifting generator and kernel drift
estimator. The released TFM defaults also use 100 epochs, batch size 512, 25,600
training draws per epoch, AdamW at `1e-4`, and EMA 0.99. Those model/training
choices are intentionally not copied into the drifting defaults because they
change the method or previously failed to improve it. They must be listed when
reporting cross-model numbers.

One released-code defect is not reproduced: the shipped normalized traffic
operator is non-symmetric (`max |L-L^T| = 0.292`), but the reference calls a
Hermitian eigensolver directly, which silently uses one triangle and returns
spurious negative eigenvalues. The shipped operator is instead exactly
self-adjoint under a positive diagonal edge mass \(M\). This implementation
diagonalizes its mass-orthonormal symmetric PSD form
\(M^{1/2}LM^{-1/2}\) and applies the matching weighted coordinate transforms.
Exact reproduction of the released TFM frame would require opting into its
lower-triangle decomposition; such results should be labeled release
reproduction rather than a self-adjoint Hodge-Laplacian benchmark.

## 6. Protocol-corrected reruns

The final corrected suites completed on July 28, 2026:

- `paper_results/protocol_corrected/`: 100/100 native runs and 100 validated
  persistent checkpoints;
- `paper_results/protocol_corrected_baselines/`: 50/50 pinned I-TFM runs and
  10/10 reconstructed TSBM brain runs;
- `paper_results/protocol_corrected_gcn_hodge/`: 10/10 corrected brain
  spectral GCN+Hodge diagnostic runs and 10 validated persistent checkpoints;
- `paper_results/protocol_corrected_gcn_hodge_spatial/` and
  `paper_results/protocol_corrected_gcn_hodge_spatial_control/`: 10/10
  validation-selected spatial GCN+Hodge runs and 10/10 exact scale-zero
  architecture controls, with all 20 persistent checkpoints validated;
- `paper_results/protocol_corrected_gcn_hodge_earthquakes_spatial/` and
  `paper_results/protocol_corrected_gcn_hodge_earthquakes_spatial_control/`:
  10/10 spatial GCN+Hodge earthquake runs and 10/10 exact scale-zero controls,
  with all 20 persistent checkpoints validated;
- `paper_results/protocol_corrected_gcn_euclidean_earthquakes_spatial/`:
  10/10 matched spatial GCN+Euclidean earthquake runs;
- no failed records.

The endpoint protocol uses one evaluation per seed, double-precision GeomLoss
inputs, the release W1 setting, and `scaling=0.9` for p=2. Traffic uses the
mass-self-adjoint frame in Topological Drifting, Euclidean Drifting, and local
I-TFM.

Checkpoint W1 means +/- sample standard deviations are:

| Task | Topological Drifting | Euclidean Drifting | Local I-TFM |
|---|---:|---:|---:|
| brain | 7.6444 +/- 0.1789 | 7.6887 +/- 0.2291 | 6.3120 +/- 0.1550 |
| earthquakes | 5.7545 +/- 0.0019 | 5.7546 +/- 0.0020 | 4.8516 +/- 0.7910 |
| traffic | 1.2707 +/- 0.0109 | 1.2703 +/- 0.0110 | 1.3111 +/- 0.0103 |
| single cell, day 4 | 0.01072 +/- 0.00091 | 0.01057 +/- 0.00093 | 0.00981 +/- 0.00093 |
| ocean | 1.6900 +/- 0.0204 | 1.6905 +/- 0.0206 | 1.8569 +/- 0.0215 |

The paired Topological-minus-Euclidean W1 95% confidence intervals all include
zero:

| Task | Mean paired difference | 95% confidence interval |
|---|---:|---:|
| brain | -0.04429 | [-0.18586, 0.09729] |
| earthquakes | -0.000144 | [-0.000597, 0.000309] |
| traffic | 0.000350 | [-0.000037, 0.000737] |
| single cell | 0.000156 | [-0.000501, 0.000814] |
| ocean | -0.000475 | [-0.001178, 0.000227] |

This does not support a consistent benefit from the default Hodge/Sobolev drift
geometry over the matched Euclidean drifting control. It does support the
efficiency claim: on brain, the mean per-seed inference median is 0.00362 s for
Topological Drifting, 1.08472 s for I-TFM, and 0.06288 s for reconstructed
TSBM, corresponding to 1, 1,000, and 100 solver steps respectively.

The original spectral GCN ablation did not help:

| Brain architecture and geometry | Checkpoint W1 | Final W1 | Parameters |
|---|---:|---:|---:|
| Residual MLP + Hodge | 7.6444 +/- 0.1789 | 7.7439 +/- 0.2829 | 2,130,280 |
| Spectral GCN + Hodge, scale 0.01 | 7.8957 +/- 1.1751 | 7.7174 +/- 0.2114 | 2,132,841 |

The paired GCN-minus-MLP checkpoint W1 difference is `+0.2513`, with 95%
confidence interval `[-0.6902, 1.1928]` and two-sided paired t-test
`p=0.5609`. Brain seed 7 is a valid but large checkpoint endpoint outlier
(`W1=11.1688`, versus final-epoch `W1=8.0219`); it is retained in the aggregate
rather than selectively rerun. Post-training decomposition showed that the
scale-0.01 graph branch contributed only 0.87% of the MLP branch's RMS output
on average, so this was not a meaningful test of an active GCN.

A validation-only screen kept the model and training protocol fixed while
moving the full-rank brain GCN into the standard brain-region frame and setting
its zero-initialized residual scale to 0.1. Five screening seeds favored this
over its exact scale-zero control by `-0.0522` validation W1; five independent
confirmation seeds favored it by `-0.1303`. Stronger residual scale, Hodge
metric weighting, Hodge smoothing, pre-readout placement, and identity graph
updates did not validate and were rejected before the held-out run.

The frozen fresh-seed result is:

| Brain model, standard frame, Hodge geometry | Checkpoint W1 | Final W1 | Parameters |
|---|---:|---:|---:|
| Scale-zero GCN control (exact MLP output) | 7.1810 +/- 0.2688 | 7.2157 +/- 0.2167 | 2,132,841 |
| Spatial GCN, scale 0.1 | **7.1061 +/- 0.2332** | **7.1574 +/- 0.2671** | 2,132,841 |

These are ten untouched held-out split seeds 20--29. The paired spatial
GCN-minus-control checkpoint difference is `-0.0749`, 95% confidence interval
`[-0.3306, 0.1807]`, and `p=0.5239`. The graph correction now contributes
7.15% of readout RMS on average. This is a reproducible positive point estimate
on both validation and held-out seeds, but not statistically resolved evidence;
the paper may say the spatial GCN recovers a modest directional benefit, not
that it proves topology improves brain generation.

The 20-epoch budget was substantially under-training brain. Without changing
the model, loss, optimizer, batch size, or data protocol, extending the frozen
configuration to 100 epochs (2,600 optimizer updates) gives:

| Brain model, standard frame, Hodge geometry, 100 epochs | Checkpoint W1 | Final W1 |
|---|---:|---:|
| Scale-zero GCN control (exact MLP output) | 5.8723 +/- 0.1429 | 6.0645 +/- 0.1966 |
| Spatial GCN, scale 0.1 | **5.8476 +/- 0.1553** | 6.1551 +/- 0.0991 |

These are ten fresh held-out split seeds 58--67, selected from validation
checkpoints at epochs 47--77 for the active GCN and 55--96 for the control.
Thus the old 20-epoch budget could not select the eventual optimum. The active
GCN wins 6/10 pairs; its paired checkpoint difference is `-0.02468`, 95%
confidence interval `[-0.13515, 0.08580]`, `p=0.6255`. The new configuration
achieves the requested 5--6 endpoint range, but most of the large
`7.1 -> 5.85` gain comes from adequate optimization rather than a statistically
resolved brain GCN advantage.

The `5.8476` point estimate is lower than the locally rerun I-TFM brain result
`6.3120`, while retaining one-step inference. This is a useful cross-model
quality result, but not an equal-budget causal comparison: I-TFM and Drifting
use different objectives, update counts, and architectures. The paired
scale-zero comparison above remains the correct measure of the GCN branch
itself.

The missing matched-geometry comparison was subsequently completed with the
same spatial GCN, seeds 58--67, and 100-epoch protocol:

| Brain GCN training geometry | Checkpoint W1 |
|---|---:|
| Hodge | 5.8476 +/- 0.1553 |
| Euclidean | **5.8213 +/- 0.1400** |

Hodge is lower on 4/10 pairs. The paired Hodge-minus-Euclidean difference is
`+0.02635`, 95% confidence interval `[-0.08971, 0.14241]`, `p=0.6200`.
Therefore the improved brain model reaches W1 about 5.8, but does not show a
Hodge advantage over matched Euclidean training. The earlier two-seed result
favoring Hodge was a small-sample fluctuation and must not be cited.

The same frozen spatial GCN-versus-scale-zero comparison gives statistically
resolved evidence for an architectural effect on earthquakes:

| Earthquake model, standard frame, Hodge geometry | Checkpoint W1 | Parameters |
|---|---:|---:|
| Scale-zero GCN control (exact MLP output) | 5.75338 +/- 0.00183 | 707,905 |
| Spatial GCN, scale 0.1 | **5.72539 +/- 0.00421** | 707,905 |

The parameter counts are identical within the paired comparison. Across fresh
evaluation seeds 45--54, the active GCN is lower on all ten seeds. The paired
GCN-minus-control difference is `-0.02799`, 95% confidence interval
`[-0.03060, -0.02538]`, and `p=1.66e-9`. The released earthquake protocol
reuses all 28 observed targets, so the independent unit here is the seeded
source/training/evaluation run rather than a new empirical target split. This
is clean evidence that activating the graph branch improves the otherwise
identical Hodge-drifting model, but it does not identify whether the gain comes
from the architecture or the Hodge objective.

The subsequently completed matched Euclidean-geometry GCN control resolves
that attribution:

| Earthquake GCN training geometry | Checkpoint W1 |
|---|---:|
| Hodge | 5.72539 +/- 0.00421 |
| Euclidean | **5.72437 +/- 0.00438** |

Across the same seeds 45--54, the paired Hodge-minus-Euclidean difference is
`+0.00103`, 95% confidence interval `[-0.00020, 0.00226]`, `p=0.0920`, with
Hodge lower on only 2/10 pairs. Both active GCNs beat the scale-zero control by
about `0.03` W1. The resolved conclusion is therefore an architectural GCN
gain, not a Hodge-geometry gain. Together with the matched brain result and the
five-task MLP ablation, no current experiment identifies a reliable endpoint
advantage from the Hodge Drifting objective. See
`docs/topology_ablation_diagnosis.md` for the mechanistic diagnosis and the
additional normalization, spectral-metric, and geometry-strength checks.
