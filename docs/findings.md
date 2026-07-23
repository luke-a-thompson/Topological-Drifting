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
spurious negative eigenvalues. This implementation explicitly diagonalizes its
symmetric part, as it does for every dense operator. Exact reproduction of the
released traffic frame would require opting into that invalid decomposition;
the resulting numbers should not be presented as satisfying the paper's
self-adjoint Hodge-Laplacian assumptions.
