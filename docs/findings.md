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

## 3. Data-layer cleanup

- Renamed `data/topological_flow_matching.py` → **`data/datasets.py`**; base
  class `_TopologicalFlowMatchingDataset` → **`_BaseDataset`**.
- Removed five boilerplate `__init__`s via a `NAME` class attribute (dropped the
  `@dataclass`).
- **Cyreal conformance:** the five are *custom domain datasets* (cyreal ships
  only MNIST/CIFAR/sunspots, not these), but they now follow cyreal conventions
  properly: declared `cyreal.datasets.DatasetProtocol`, reuse
  `cyreal.datasets.utils.to_host_jax_array` (was a byte-identical local copy).
- **Removed `make_loader`** and its default `BatchTransform` — batching is
  composed elsewhere; datasets expose only `make_source()` / `as_array_dict()`.

### Repo cruft noted

- `dist/` — stale wheel/sdist (v0.1.0, pre-refactor, git-ignored): cut.
- old `src/experiment/`, `src/models/` — already deleted on disk, only the git
  index deletion needs committing.
- `README.md` is empty.

## 4. How TFM does "generation from a prior" (ICLR 2026 paper)

Question answered: **yes, for generation tasks they sample `x0` from a prior and
integrate forward to data** (`Ẋ_t = u_t(X_t)`, `X_0 ∼ μ0`, trained so
`P_1 = μ1` = data). `x0` is sampled, not learned.

The prior `μ0` is a Gaussian over signals on the complex:
- standard `N(0, I)`, or
- topology-aware **heat Gaussian process** `N(0, exp(−κL_k))` — covariance is the
  matrix exponential of the (scaled, negated) Hodge Laplacian,
  `exp(−κL_k) = Σ_i exp(−κλ_i) φ_i φ_iᵀ`. Low-frequency (small-λ) modes get high
  variance, high-frequency damped; `κ=0` recovers the standard Gaussian.

A *separate* use of the Laplacian is the reference-process drift
`b_t(X_t) = H_t(L_k)X_t + α_t` (polynomial in `L`, naturally heat-equation), which
biases conditional paths to denoise high-frequency components. So topology enters
both via `μ0` and via the reference drift.

### TFM task split (their Table 3) — corrects an earlier assumption

| Dataset | Task | k (signal order) |
|---|---|---|
| Earthquake | Generation (prior → data) | 0 (node) |
| Traffic | Generation | 1 (edge) |
| fMRI / brain | Matching (data → data) | 0 |
| Cell | Matching | 0 |
| Ocean | Matching | 1 |

Only **earthquake + traffic** generate `x0` from a prior. **fMRI, cell, ocean
are matching** — `x0` is a real source data distribution. This reconciles our
loaders: generation datasets expose only `x1` (because `x0` is synthesized from
`L`); matching datasets (brain, single-cell) expose `x0`+`x1`. Ocean is the
oddity — matching, but our loader exposes a single `x`; worth revisiting.

## 5. Relevance to our method

- **Task-comparable by construction:** same five datasets, same operators, same
  transport objective (distribution transport on topological domains). Built for
  head-to-head benchmarking against TFM.
- **Method differs / is broader:** our `compute_drift_field` is a kernel/
  Schrödinger-bridge-style drift; our geometry is **group-valued** (Euclidean
  *and* SO(3)), generalizing beyond TFM's Euclidean signals.
- **The prior is nearly free for us:** `hodge_heat_kernel` already computes
  `exp(−τΔ)` via eigendecomposition — that *is* the heat-Gaussian covariance. To
  match TFM's generation setup, sample `z ∼ N(0,I)` and apply the sqrt-covariance
  `exp(−κL/2)` (same eigendecomp). So for earthquake/traffic, exposing only `x1`
  is correct — `x0` is synthesized from `L`.

### Open items

- Wire the model (`MLP`) to the drift field; no training loop exists yet.
- Add a heat-Gaussian `x0` sampler for the generation datasets.
- Revisit ocean: it is a matching task but only exposes a single sample field.
