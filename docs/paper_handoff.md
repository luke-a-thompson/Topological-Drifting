# Paper-Writing Handoff: Topological Drifting

This document is a self-contained technical handoff for an LLM or human writing
the Topological Drifting paper. It records what the repository currently
implements, what has been measured, what can be claimed, and what still blocks a
fully defensible comparison.

Treat this as an evidence map, not finished paper prose. The paper writer must
distinguish:

1. **Protocol-corrected native results** from the complete 100-run suite:
   two drifting methods, five tasks, and ten seeds.
2. **Protocol-corrected local baselines** from 50 pinned I-TFM runs and ten
   reconstructed TSBM brain runs.
3. **Protocol-corrected architecture evidence** from the ten-seed brain
   GCN+Hodge ablation.
4. **Historical results** in `paper_results/main/` and
   `paper_results/drifting/`, which predate the endpoint and traffic fixes.
5. **Published baseline results** copied from the TFM paper.
6. **Development diagnostics** and open mathematical questions, especially the
   converse zero-drift claim.

The repository state inspected for this handoff is:

- Branch: `main`
- Revision: `06a910bfd8e3db261f32e3e4283bbce02133f826`
- Worktree at corrected experiment launch: dirty, captured exactly by adapter
  diff SHA-256
  `cab8566e86b70ae639dd92a82676d1004130ccccc030894d1661cfcd013c15e7`
- Native suite: `paper_results/protocol_corrected/`, complete 100/100
- Local baseline suite: `paper_results/protocol_corrected_baselines/`,
  complete 60/60
- Spectral GCN+Hodge diagnostic suite:
  `paper_results/protocol_corrected_gcn_hodge/`, complete 10/10
- Validation-selected spatial GCN+Hodge suite and exact scale-zero control:
  `paper_results/protocol_corrected_gcn_hodge_spatial/` and
  `paper_results/protocol_corrected_gcn_hodge_spatial_control/`, complete 20/20
- Long-horizon brain GCN+Hodge suite and exact scale-zero control:
  `paper_results/protocol_corrected_gcn_hodge_brain_100epochs/` and
  `paper_results/protocol_corrected_gcn_hodge_brain_100epochs_control/`,
  complete 20/20
- Matched long-horizon brain GCN+Euclidean suite:
  `paper_results/protocol_corrected_gcn_euclidean_brain_100epochs_2seeds/`,
  complete 10/10 despite the historical directory suffix
- Spatial earthquake GCN+Hodge suite and exact scale-zero control:
  `paper_results/protocol_corrected_gcn_hodge_earthquakes_spatial/` and
  `paper_results/protocol_corrected_gcn_hodge_earthquakes_spatial_control/`,
  complete 20/20
- Matched spatial earthquake GCN+Euclidean suite:
  `paper_results/protocol_corrected_gcn_euclidean_earthquakes_spatial/`,
  complete 10/10
- Spectral GCN+Hodge launch worktree diff SHA-256:
  `bd067c3689d07ccefd1239be967cca2578d96e51356e35c19e1684ec5b74e8d8`
- Spatial GCN+Hodge comparison worktree diff SHA-256:
  `00ddf246cb12a273b601d7ae40bf4caff1d99fae6d2ab110d769447252d7520d`
- Spatial earthquake comparison worktree diff SHA-256:
  `30092acdb9c821038b59925a8627cbce6e38c4986e6fc726e59ee42cb45735e8`
- Long-horizon brain comparison worktree diff SHA-256:
  `09e7a01581df25c233417993f3c9744e61b43caf29cd737447e4fa62adf1667b`
- Matched GCN+Euclidean suite worktree diff SHA-256:
  `47b090b0204229f1b17bd1878af64ee030181e29ebbb9b2b5cdda5938687812f`
- Hardware: NVIDIA GeForce RTX 5080
- Model precision: JAX `float32`; endpoint metrics: PyTorch `float64`
- Python: 3.13.9
- JAX: 0.10.0

The `paper_results/` directory is ignored by Git. It must be archived,
checksummed, and included in the eventual reproducibility artifact. All 100
selected Equinox checkpoints from the corrected native suite are persistent and
their recorded SHA-256 values validate, as do all 80 checkpoints from the
spectral diagnostic and spatial GCN+Hodge comparisons.

---

## 1. Executive Summary

### 1.1 The proposed method

Topological Drifting is a topology-aware extension of **Drifting Models** for
generating graph and simplicial cochains. It retains the defining Drifting
Models structure:

- the generator is a direct map from a source distribution to the target space;
- the generator's pushforward evolves during training under an anti-symmetric
  attraction-minus-repulsion field;
- the drift target is stop-gradient;
- inference is one generator evaluation, with no learned-time ODE or SDE solve.

Topology enters the training drift through a Hodge/spectral metric and heat
smoothing. For a Hodge operator with active eigenpairs
\((U,\lambda)\), the canonical implementation trains in spectral coordinates
with

\[
G = \operatorname{diag}(1+\alpha\lambda_i^+), \qquad
S = \operatorname{diag}(\exp(-\tau_s\lambda_i^+)),
\]

where \(\lambda_i^+=\max(\lambda_i,0)\), \(\alpha=0.1\), and
\(\tau_s=0.5\). Pairwise distances use \(G\), while the displacement vectors
inside the drift are transformed by \(S\).

The canonical model is deliberately simple: a residual MLP in the active
spectral coordinates. The topology is in the training geometry, not in a
topology-specific neural architecture. The corrected GCN+Hodge brain ablation
is reported separately from the canonical five-task model.

### 1.2 Main empirical conclusion

The protocol-corrected checkpoint 1-Sinkhorn results are:

| Task | Topological Drifting | Euclidean Drifting | Local I-TFM |
|---|---:|---:|---:|
| Brain | 7.6444 +/- 0.1789 | 7.6887 +/- 0.2291 | **6.3120 +/- 0.1550** |
| Earthquakes | 5.7545 +/- 0.0019 | 5.7546 +/- 0.0020 | **4.8516 +/- 0.7910** |
| Traffic | 1.2707 +/- 0.0109 | **1.2703 +/- 0.0110** | 1.3111 +/- 0.0103 |
| Single cell, day 4 | 0.01072 +/- 0.00091 | 0.01057 +/- 0.00093 | **0.00981 +/- 0.00093** |
| Ocean | **1.6900 +/- 0.0204** | 1.6905 +/- 0.0206 | 1.8569 +/- 0.0215 |

Values are mean +/- sample standard deviation over ten seeds; lower is better.
The I-TFM row is locally rerun from its pinned release, except that traffic uses
the mathematically valid mass-self-adjoint frame shared by all compared methods.

The controlled topology ablation is the central negative result: the paired
95% confidence interval for Topological-minus-Euclidean W1 contains zero on all
five tasks. Topology is slightly lower on brain, earthquakes, and ocean, and
slightly higher on traffic and single cell, but none of these differences is
statistically resolved with ten matched seeds. The paper must not claim that
the default topological geometry consistently improves the shared MLP drifting
model.

The original spectral GCN+Hodge ablation at residual scale 0.01 did not
improve: checkpoint W1 was `7.8957 +/- 1.1751`, and its graph branch contributed
only 0.87% of readout RMS. A validation-only screen therefore corrected the
GCN's coordinate semantics without changing its layers or budget: full-rank
brain signals remain in the standard brain-region frame and the
zero-initialized graph correction uses scale 0.1.

On ten fresh held-out split seeds 20--29, this spatial GCN+Hodge model obtains
`7.1061 +/- 0.2332`, versus `7.1810 +/- 0.2688` for the exact same architecture
with graph scale zero. The paired difference is `-0.0749`, 95% CI
`[-0.3306, 0.1807]`, `p=0.5239`. The graph branch now contributes 7.15% of
readout RMS. This is a modest positive point estimate that repeated on
validation and held-out seeds, but it is not statistically resolved and must
not be described as proof of a topological gain.

The brain quality gap was primarily an optimization-budget problem. With the
same model, loss, optimizer, batch size, and data protocol but 100 rather than
20 epochs, the frozen spatial GCN+Hodge model reaches
`5.8476 +/- 0.1553` checkpoint W1 on fresh split seeds 58--67. Its exact
scale-zero control reaches `5.8723 +/- 0.1429`. The paired graph-branch effect
is only `-0.02468`, 95% CI `[-0.13515, 0.08580]`, `p=0.6255`, while selected
epochs range from 47 to 77. Therefore the paper can now report brain endpoint
quality in the requested 5--6 range, but must attribute the large improvement
over the old `~7.1` result mainly to adequate training, not topology.

The long-horizon spatial GCN+Hodge point estimate `5.8476` is lower than the
locally rerun I-TFM brain result `6.3120`, with one generator call rather than
1,000 solver steps. This is reportable cross-model endpoint and deployment
evidence, but not an equal-budget causal comparison because the objectives,
architectures, and optimizer-update counts differ. The exact scale-zero result
is the appropriate attribution control for the GCN branch.

The completed matched 100-epoch spatial-GCN geometry comparison does not favor
Hodge: Euclidean training obtains `5.8213 +/- 0.1400` versus
`5.8476 +/- 0.1553` for Hodge on seeds 58--67. The paired
Hodge-minus-Euclidean difference is `+0.02635`, 95% CI
`[-0.08971, 0.14241]`, `p=0.6200`, with Hodge lower on 4/10 seeds. The earlier
two-seed comparison favored Hodge but was not representative. The defensible
brain conclusion is improved absolute quality from longer training, not an
advantage from Hodge geometry.

On earthquakes, the frozen standard-frame GCN-versus-scale-zero comparison is
decisive for an architectural effect.
Across fresh evaluation seeds 45--54, active GCN+Hodge obtains
`5.72539 +/- 0.00421` versus `5.75338 +/- 0.00183` for the exact scale-zero
control. The active graph branch wins all ten pairs; the mean difference is
`-0.02799`, 95% CI `[-0.03060, -0.02538]`, `p=1.66e-9`. The released task
reuses all 28 earthquake observations, so these are independent seeded
training/source draws rather than disjoint empirical target splits. Within that
protocol, this is statistically resolved evidence that enabling the GCN branch
improves the otherwise identical model under Hodge training. It does not by
itself attribute that improvement to Hodge geometry.

The later matched Euclidean-geometry GCN control changes the attribution, not
the numerical GCN result. Euclidean GCN obtains `5.72437 +/- 0.00438` versus
`5.72539 +/- 0.00421` for Hodge GCN. The paired Hodge-minus-Euclidean difference
is `+0.00103`, 95% CI `[-0.00020, 0.00226]`, `p=0.0920`; Hodge is lower on only
2/10 pairs. Both active GCNs improve on the scale-zero control by about `0.03`
W1. Consequently the earthquake experiment supports the GCN architecture, not
the Hodge Drifting objective. The full null-ablation diagnosis is in
`docs/topology_ablation_diagnosis.md`.

Against locally rerun I-TFM, Topological Drifting has lower point estimates on
traffic and ocean, while I-TFM is lower on brain, earthquakes, and single cell.
The local reconstructed TSBM brain run is much worse
(`11.7765 +/- 0.3920`), but that configuration is not an official released
brain benchmark and must remain labelled reconstructed.

### 1.3 Main efficiency conclusion

The method uses one generator call at inference. The local full I-TFM brain run
uses 1,000 Euler steps, and the reconstructed TSBM brain run uses 100 steps.
On the same RTX 5080, the measured active-coordinate brain inference medians
were:

| Method | Mean per-seed inference median, batch 512 | Solver steps |
|---|---:|---:|
| Topological Drifting | 0.00362 s | 1 |
| I-TFM | 1.08472 s | 1,000 |
| Reconstructed TSBM | 0.06288 s | 100 |

The approximately 300x brain speed difference against I-TFM is real for the
measured programs, but it is primarily a structural one-call versus 1,000-step
comparison. It is not an equal-NFE neural-network microbenchmark.

### 1.4 Corrected protocol status

The three former numerical/protocol blockers are resolved:

1. Endpoint arrays are promoted to double precision. W1 retains the GeomLoss
   release default; p=2 uses `scaling=0.9`, and materially negative values now
   raise instead of being hidden. All corrected single-cell square-root W2
   values are finite and nonzero.
2. Native traffic and local I-TFM traffic both use the exact shipped normalized
   operator through \(M^{1/2}LM^{-1/2}\) and mutually inverse mass-weighted
   transforms.
3. Endpoint schedules match the released task behavior: brain uses its full
   held-out set once, earthquakes uses all 28 observations once, traffic uses
   3,398 held-out observations once, ocean uses one fresh 512-by-512 draw, and
   single cell uses the complete day-wise construction once.

The remaining paper limitations are scientific rather than rerun failures:
the default topology ablation is null, TSBM brain is reconstructed, training
budgets are not equalized, and the full converse zero-drift theorem remains
open.

---

## 2. What the Paper Is About

### 2.1 Problem

Learn efficient generative maps between probability distributions over
topological signals:

- graph node functions, or 0-cochains;
- graph/simplicial edge flows, or 1-cochains;
- large ambient signals represented in a retained spectral subspace.

The input can be empirical or analytic. The output can likewise be empirical or
analytic. The five canonical TFM tasks exercise all four combinations.

### 2.2 Proposed contribution

The paper should make three contributions:

1. **Method:** extend the anti-symmetric Drifting Models field to cochains using
   Hodge metric weighting and Hodge heat smoothing.
2. **Analysis:** show that the important forward equilibrium
   \(p=q\Rightarrow V_{p,q}=0\) survives this extension, and state precisely why
   a full converse is not yet proved.
3. **Evidence:** compare endpoint quality and inference efficiency on the five
   TFM scientific tasks, using the same released datasets and task definitions
   as far as the available artifacts permit.

### 2.3 Best defensible novelty statement

The novelty is not "a new topological neural network." It is:

> A topology-aware, training-time distribution evolution objective that
> produces a direct one-pass generator for cochain distributions.

The key contrast with TFM and TSBM is where the evolution occurs:

- Topological Drifting evolves the generator's pushforward through optimization
  iterations and performs direct inference.
- TFM learns a continuous-time vector field and numerically integrates it at
  inference.
- TSBM learns forward/backward stochastic dynamics and simulates trajectories
  at inference.

### 2.4 Claims to avoid

Do not claim any of the following:

- that zero drift has been proved to imply \(p=q\) in full generality;
- that the normalized scalar training loss estimates endpoint Wasserstein
  distance;
- that the corrected traffic frame reproduces the upstream release's invalid
  triangle-only eigendecomposition;
- that the old zero-clamped single-cell square-root W2 values are valid;
- that every published CFM, TFM, and TSBM variant has been rerun locally;
- that the method supports general Lie-group-valued data in its current neural
  parameterization;
- that the quoted GeomLoss values are exact Wasserstein distances;
- that all tasks have statistically independent train, validation, and test
  populations;
- that the baseline and proposed method use equal compute budgets.

---

## 3. Relation to the Original Drifting Models Paper

The local source dump is in `original_drifting_models_paper/`. Its exact
bibliographic metadata should be obtained before submission rather than guessed
from the source fragments.

### 3.1 Original Euclidean construction

Let \(f_\theta\) map noise \(\epsilon\sim p_\epsilon\) to a generated sample
\(x=f_\theta(\epsilon)\). Its pushforward law is
\(q_\theta=(f_\theta)_\#p_\epsilon\). The original method constructs a
distribution-dependent field

\[
V_{p,q}(x)
  = \mathbb{E}_{y\sim p}[a_{p,q}(x,y)(y-x)]
    - \mathbb{E}_{y\sim q}[b_{p,q}(x,y)(y-x)],
\]

with attraction to target samples and repulsion from generated samples.
The coefficients are built from a distance kernel such as

\[
k_\tau(x,y)=\exp\left(-\frac{\lVert x-y\rVert}{\tau}\right).
\]

The finite-sample implementation uses separate target and generated kernel
matrices, normalizes over the sample axis, and in the canonical `xy` mode also
normalizes over the source/probe axis. The attraction and repulsion weights are
cross-normalized so that exchanging \(p\) and \(q\) reverses the field.

The generator is trained against the fixed-point target

\[
\mathcal{L}(\theta)
  = \mathbb{E}_{\epsilon}
    \left[
      \left\lVert
      f_\theta(\epsilon)
      - \operatorname{sg}\left(f_\theta(\epsilon)
      + V_{p,q_\theta}(f_\theta(\epsilon))\right)
      \right\rVert^2
    \right],
\]

where `sg` denotes stop-gradient.

The original paper also normalizes pairwise distances, normalizes drift
magnitudes, and sums several temperatures. Its reported canonical temperatures
include \(0.02,0.05,0.2\).

### 3.2 Original equilibrium guarantee

The robust guarantee is anti-symmetry:

\[
V_{p,q}=-V_{q,p}.
\]

Therefore

\[
p=q \quad\Longrightarrow\quad V_{p,q}=0.
\]

This is the guarantee that carries cleanly into the topological extension.

The reverse implication is much weaker. The original theory sketches a
finite-support or finite-basis argument under full support and a generic linear
independence assumption. It is explicitly a heuristic sufficient condition,
not a general identifiability theorem. The original conclusion acknowledges
this as an open theoretical issue. The new paper must preserve that level of
certainty.

### 3.3 What is preserved exactly

The present project preserves:

- a single feed-forward generator;
- generated samples serving as the negative distribution;
- an attraction-minus-repulsion drift;
- anti-symmetry under exchanging target and generated laws;
- the stop-gradient fixed-point target;
- normalized pairwise distances;
- normalized drift fields;
- multiple temperatures;
- one-forward-pass inference.

### 3.4 What is changed

The project changes:

- Euclidean distance to a Hodge-weighted distance;
- raw displacement to heat-smoothed displacement;
- image/robotics domains to graph and simplicial cochains;
- the original image feature encoder to task-native spectral coordinates;
- the neural architecture to a compact residual MLP suitable for scientific
  vector data;
- model selection from training loss to validation endpoint quality.

The method is therefore a faithful generalization of the *Drifting objective
and inference paradigm*, but not a replication of the original architecture or
application setting.

### 3.5 Original empirical context

The local Drifting Models source reports:

- ImageNet \(256\times256\) latent generation at one NFE with FID 1.54 for its
  L/2 model;
- ImageNet \(256\times256\) pixel-space generation at one NFE with FID 1.61 for
  its L/16 model;
- robotics experiments replacing a 100-NFE Diffusion Policy generator with a
  one-pass Drifting generator.

Its ImageNet ablation also makes anti-symmetry empirically central: the
anti-symmetric field gives FID 8.46 in that ablation setting, while multiplying
only attraction by 1.5 gives 41.05, multiplying only repulsion by 1.5 gives
46.28, and attraction-only gives 177.14. These numbers motivate preserving the
balanced positive/negative construction rather than introducing asymmetric
task-specific weights.

Those results motivate the direct-generation paradigm but are not comparable to
the scientific cochain benchmark in this repository. The image implementation
uses DiT-style generators and pretrained or trained feature encoders. The
present method uses raw/spectral scientific fields and small residual MLPs.

---

## 4. Mathematical Definition of Topological Drifting

### 4.1 Active spectral frame

For a finite self-adjoint positive-semidefinite Hodge operator \(\Delta_k\),
write

\[
\Delta_k U = U\Lambda,\qquad
U^\top U=I,\qquad
\Lambda=\operatorname{diag}(\lambda_1,\ldots,\lambda_r).
\]

Signals are represented by active coefficients

\[
z=U^\top x.
\]

For full-spectrum tasks, \(r\) equals the ambient cochain dimension. For
single-cell and ocean tasks, \(r\) is a retained low-rank subspace.

The implementation protects against small numerical negative eigenvalues using

\[
\lambda_i^+ = \max(\lambda_i,0).
\]

### 4.2 Hodge metric

The canonical metric is

\[
G=\operatorname{diag}(1+\alpha\lambda_i^+)
\]

with \(\alpha=0.1\). The pairwise distance is

\[
d_G(z,z')
  = \sqrt{(z'-z)^\top G(z'-z)}.
\]

Every diagonal entry of \(G\) is at least one, so \(G\succ0\) in the active
space.

### 4.3 Heat smoothing

The active heat operator is

\[
S=\exp(-\tau_s\Lambda^+)
 =\operatorname{diag}(\exp(-\tau_s\lambda_i^+))
\]

with \(\tau_s=0.5\). A displacement \(z'-z\) is replaced by
\(S(z'-z)\).

For finite \(\tau_s\) and finite eigenvalues, every active eigenvalue of \(S\)
is strictly positive. Hence \(S\) is mathematically invertible on the active
subspace. It may be ill-conditioned for very large \(\tau_s\lambda_i\), but it
is not rank deficient in exact arithmetic at the current settings.

### 4.4 Finite-batch field

For generated probes \(z_i\), positive target samples \(y_j^+\), and negative
generated samples \(y_j^-\), form

\[
D^\pm_{ij}=d_G(z_i,y_j^\pm).
\]

The implementation divides all distances by a stop-gradient batch mean
distance. For each temperature \(t\),

\[
K^\pm_{ij}=\exp(-D^\pm_{ij}/t).
\]

This is algebraically consistent with the original paper's feature
normalization. There, distance is divided by
\(\operatorname{mean}(D)/\sqrt d\) and the effective temperature is
\(t\sqrt d\), so the exponent again becomes
\(-D/[t\,\operatorname{mean}(D)]\). The present method replaces the Euclidean
distance by \(d_G\).

The canonical `xy` kernel weight is the product of:

- a row softmax over target/generated samples \(j\); and
- a column softmax over probes \(i\).

Writing these normalized matrices again as \(K^+\) and \(K^-\), the code uses

\[
A_{ij}=K^+_{ij}\sum_\ell K^-_{i\ell},
\qquad
B_{ij}=K^-_{ij}\sum_\ell K^+_{i\ell}.
\]

The per-temperature field is

\[
V_t(z_i)
 = \sum_j A_{ij}S(y_j^+-z_i)
 - \sum_j B_{ij}S(y_j^--z_i).
\]

Each entire \(V_t\) field is divided by one stop-gradient scalar: its batch RMS
Hodge norm per active feature.
The final field is

\[
V(z_i)=\sum_{t\in\mathcal T}\widehat V_t(z_i).
\]

The training target is

\[
\operatorname{sg}(z_i+V(z_i)).
\]

The scalar loss is the mean Hodge squared distance from the generator output to
that target, normalized by active feature count.

Thus the distance and drift normalizations are direct Hodge analogues of the
original scale-normalized construction, not independently introduced
task-specific heuristics. The Hodge heat time \(\tau_s=0.5\) is separate from
the three kernel temperatures \(t\in\{0.02,0.05,0.2\}\).

### 4.5 Sampling detail

For empirical matching tasks:

- source examples are sampled to produce generator inputs;
- generated outputs form the negative field samples;
- positive target field samples are independently sampled;
- the same empirical source-target row pairing is not used as a supervised
  regression target.

This is distribution matching, not pointwise paired regression.

### 4.6 Dense mass-matrix formulation

The repository also supports a dense cochain geometry. If \(M\succ0\) and
\(\Delta\) is \(M\)-self-adjoint positive semidefinite, then the implemented
metric reduces to

\[
G
=M+\frac{\alpha}{2}(M\Delta+\Delta^\top M)
=M+\alpha M\Delta.
\]

In the \(M^{1/2}\)-conjugated basis this is positive definite. The corresponding
heat map is the mass-conjugated
\(\exp(-\tau_s\Delta)\).

The canonical five-task suite uses the diagonal spectral implementation, where
effectively \(M=I\). The dense path is mainly useful for ablations and smaller
complexes.

---

## 5. Zero-Drift Guarantees and Their Limits

### 5.1 Forward equilibrium

The following statement is defensible:

> If the positive and negative laws are equal, and both branches use the same
> metric, heat operator, normalizations, temperatures, and probe convention,
> then the population Topological Drifting field is zero.

The reason is that all transformations preserve the exchange symmetry:

- \(d_G\) is used identically for both laws;
- \(S\) is the same fixed linear map in both branches;
- distance normalization is symmetric;
- RMS normalization is invariant to changing the field's sign;
- each temperature field is anti-symmetric;
- summing anti-symmetric fields preserves anti-symmetry;
- `xy` normalization is symmetric if the same probe law and rule are used.

Thus

\[
p=q\Longrightarrow V_{p,q}=-V_{q,p}=-V_{p,q},
\]

which gives \(V_{p,p}=0\).

### 5.2 Population versus minibatch

The guarantee is about distributions or matched expectations. A finite
minibatch estimate need not be exactly zero when \(p=q\), because:

- positive and negative batches are independently sampled;
- generated negatives may include the probe samples themselves;
- empirical row and column normalizations fluctuate;
- the neural generator only approximately realizes the target law.

The paper must not present nonzero minibatch drift at equilibrium as a
contradiction.

### 5.3 Rank of the heat operator

At the canonical defaults, \(S\) is full rank in every active space:

| Task | Ambient dim. | Active dim. | Active \(\lambda_{\min}\) | Active \(\lambda_{\max}\) | Smallest eigenvalue of \(S\) | Active rank |
|---|---:|---:|---:|---:|---:|---:|
| Brain | 360 | 360 | about \(-1.65\times10^{-16}\) | 1.5028 | 0.47171 | 360 |
| Earthquakes | 576 | 576 | about \(-10^{-15}\) | 2.0000 | 0.367879 | 576 |
| Traffic | 340 | 340 | -0.01952 before clipping | 1.56044 | 0.458304 | 340 |
| Single cell | 18,203 | 256 | \(5.99\times10^{-6}\) | 1.78371 | 0.409895 | 256 |
| Ocean | 19,023 | 500 | 0.002534 | 0.515107 | 0.772940 | 500 |

No active diagonal entry underflows to zero in float32 at these settings.

The ambient maps for single cell and ocean are nevertheless rank deficient:

\[
U S U^\top
\]

has rank at most 256 of 18,203 for single cell and at most 500 of 19,023 for
ocean. Therefore those experiments identify and generate only the retained
spectral distribution.

### 5.4 Possible converse in the full active space

If:

- \(G\succ0\);
- \(S\) is invertible;
- one considers a single temperature;
- the original finite-support/full-support assumptions hold; and
- the transformed interaction vectors remain generically linearly independent,

then the topological metric is an invertible coordinate change and smoothing
introduces no new kernel. Under those assumptions, an original Drifting
identifiability argument may transfer to the active spectral coordinates.

This is a route to a proposition, not an already established theorem. The
generic linear-independence step must be proved for the transformed field.

### 5.5 Why the current multi-temperature loss complicates the converse

The trained field is a sum of separately RMS-normalized temperature fields:

\[
V=\sum_t \widehat V_t.
\]

It is possible for nonzero fields at different temperatures to cancel.
Therefore

\[
V=0
\]

does not imply

\[
\widehat V_t=0\quad\text{for every }t.
\]

Even a valid single-temperature converse would not automatically prove a
converse for the present aggregate field.

### 5.6 Correct theoretical scope for the paper

The main theorem/proposition should establish the forward fixed-point property
and active-space injectivity of the Hodge transformations under clear
assumptions. The converse should be labeled as a conditional identifiability
discussion or open problem.

The paper should not state "zero drift if and only if the distributions match"
without substantial new proof.

---

## 6. Canonical Tasks and Data

All five tasks follow the released TFM benchmark definitions as closely as the
available artifacts permit.

| Task | Distribution map | Cochain type | Ambient / active dimension | Canonical data count | Topological frame |
|---|---|---|---:|---:|---|
| Brain | empirical to empirical | graph 0-cochain | 360 / 360 | 1,190 paired rows | full spectrum of shipped normalized weighted graph Laplacian |
| Earthquakes | analytic to empirical | graph 0-cochain | 576 / 576 | 28 target fields | full symmetric normalized graph Laplacian |
| Traffic | analytic to empirical | edge 1-cochain | 340 / 340 | 16,992 target fields | full spectrum derived from shipped normalized Hodge matrix |
| Single cell | empirical to empirical | graph 0-cochain / mass vector | 18,203 / 256 | one source-target mass pair | 256 shipped eigenmodes |
| Ocean | analytic to analytic | edge 1-cochain | 19,023 / 500 | sampled on demand | 94 gradient + 406 curl shipped modes |

### 6.1 Brain

- Raw arrays: `x0.shape == x1.shape == (1190, 360)`.
- Split sizes: 857 train, 95 validation, 238 test.
- Source in the released code: `liberal.mat`.
- Target in the released code: `aligned.mat`.
- The repository follows the released code direction, liberal to aligned.
- The TFM paper prose appears to describe aligned and liberal as initial and
  final in the opposite order. This ambiguity must be explicitly noted and
  ideally confirmed with the TFM authors.
- The canonical frame uses the full eigendecomposition of the shipped symmetric
  normalized weighted Laplacian.
- The binary graph artifacts can reconstruct the combinatorial/unnormalized
  operator, but the weighted adjacency behind all normalized variants is not
  shipped. The canonical normalized operator is therefore load-only.

### 6.2 Earthquakes

- Target shape: `(28, 576)`, corresponding to 28 yearly magnitude fields.
- All 28 fields are reused for training, validation, and testing because that is
  the released benchmark structure.
- Source: a diagonal Gaussian fitted to target data in the active spectral
  frame using sample standard deviation (`ddof=1`).
- The upstream TFM constructor initially creates a standard Gaussian and then
  mutates its mean and standard deviation after the training split is prepared.
- The full symmetric normalized graph Laplacian is reconstructible from the
  shipped graph and matches the stored form to machine precision.
- The graph has 14 isolated nodes; the matched normalized construction maps
  their rows to zero.

This task does not provide held-out target years. Variation across seeds mainly
measures optimization and generated-sample variability, not population
generalization.

### 6.3 Traffic

- Target shape: `(16992, 340)`.
- Split sizes: 12,235 train, 1,359 validation, 3,398 test.
- Source: a diagonal Gaussian fitted to the training target distribution in the
  active spectral frame.
- Signal type: edge 1-cochain on a road mesh.
- The raw boundary matrix `B1` has shape `(307, 340)`.
- The unnormalized lower Hodge term `B1.T @ B1` is exactly reconstructible.
- The canonical benchmark uses a shipped normalized Hodge operator which cannot
  be reconstructed from `B1` alone.
- That shipped matrix is materially non-symmetric:
  \(\max|L-L^\top|\approx0.292\).
- It is nevertheless diagonally self-adjoint: a positive edge mass \(M\)
  recovered from detailed balance satisfies \(ML=L^\top M\).
- The mass-orthonormal operator \(M^{1/2}LM^{-1/2}\) is symmetric PSD; its
  minimum eigenvalue is approximately \(-6\times10^{-16}\), i.e. zero at
  numerical precision.
- This repository uses that operator and the corresponding weighted
  analysis/synthesis transforms without substantive eigenvalue clipping.
- The upstream TFM release invokes a Hermitian eigensolver on the non-symmetric
  array, effectively trusting one triangle rather than explicitly symmetrizing.

The operator policy is now fixed in code, but all earlier traffic records are
stale and the compared methods still require matched reruns.

### 6.4 Single cell

- One source mass vector at time \(\mu_0\) and one target mass vector at
  \(\mu_4\), each with 18,203 entries.
- Signals are projected to 256 shipped eigenmodes.
- There is no shipped raw graph or full dense Laplacian from which the complete
  18,203-dimensional operator can be reconstructed.
- The same pair is necessarily reused throughout training, validation, and test.
- The generator output layer is initialized at scale `0.03` to match the
  approximately \(10^{-2}\) endpoint norm in active coordinates.
- This scale is a task-specific initialization and is the only notable
  canonical special case. It must be disclosed and ablated.

Evaluation is not generic vector Sinkhorn. See Section 8.3.

### 6.5 Ocean

- Analytic EdgeGP source and target distributions in a 500-dimensional shipped
  spectral basis.
- Ambient edge dimension: 19,023.
- Retained subspace: 94 gradient modes, 406 curl modes, 0 harmonic modes.
- The shipped Pacific-ocean pickle also contains a large sparse
  \(19{,}023\times19{,}023\) `L1`, but the canonical loader and benchmark use
  `ocean_hodge_basis.pt`; no full dense matrix is materialized.
- Training uses 25,600 sampled pairs; the validation and test dataset objects
  each pre-generate a fixed 512-point target array.
- Component variance follows

  \[
  \sigma\exp(-\kappa^2\lambda/2).
  \]

- Source parameters:
  - harmonic: \(\sigma=10^{-5}, \kappa=0\);
  - gradient: \(\sigma=11.808, \kappa=10.36\);
  - curl: \(\sigma=12.6, \kappa=9.53\).
- Target parameters:
  - harmonic: \(\sigma=10^{-5}, \kappa=0\);
  - gradient: \(\sigma=1, \kappa=10\);
  - curl: \(\sigma=10^{-5}, \kappa=0\).

Training draws analytic targets on demand. Current endpoint evaluation draws
fresh analytic source samples but reuses the fixed validation/test target array;
this differs from TFM's fresh source-and-target endpoint batch. The experiment
tests the retained 500-mode distribution, not the unrestricted
19,023-dimensional ambient edge-flow law.

### 6.6 Split comparability

The split counts match the released TFM code, but split memberships are not
identical:

- this repository uses a NumPy permutation;
- upstream TFM uses a PyTorch permutation.

The project decision was that equal split sizes are sufficient. Consequently,
the split counts are matched but the examples are not paired identically. Do
not use paired statistical tests across methods. In both suites, the run seed
also controls the brain/traffic split, so cross-seed variability includes split
variability as well as initialization and sampling.

---

## 7. Model and Training Protocol

### 7.1 Canonical architecture

The default generator is a dense residual MLP in active spectral coordinates:

- SwiGLU nonlinearities;
- one input SwiGLU layer, followed by `depth - 1` hidden residual SwiGLU
  transforms and a linear output;
- each hidden residual sum divided by \(\sqrt{2}\);
- one direct output in the same active coordinate dimension.

The canonical generator is `ResidualNN`, not `ResidualMap`: it does not add the
input signal directly to the final output.

Canonical task sizes:

| Task | Width | Configured depth | Batch size | Updates in 20 epochs | Parameter count |
|---|---:|---:|---:|---:|---:|
| Brain | 512 | 4 | 32 | 520 | 2,130,280 |
| Earthquakes | 256 | 3 | 28 | 20 | 706,624 |
| Traffic | 256 | 3 | 512 | 460 | 525,140 |
| Single cell | 256 | 3 | 1 | 20 | 460,544 |
| Ocean | 256 | 3 | 512 | 1,000 | 648,180 |

The brain GCN option is an ambient-space ablation, not the canonical model.

### 7.2 Optimization

Canonical settings:

- optimizer: AdamW;
- learning rate: \(5\times10^{-4}\);
- weight decay: \(10^{-4}\);
- epochs: 20;
- brain gradient clipping: norm 1.0;
- no exponential moving average;
- topology weight: \(\alpha=0.1\);
- heat time: \(\tau_s=0.5\);
- drift kernel temperatures: \(0.02,0.05,0.2\);
- distance normalization: enabled;
- per-temperature RMS drift normalization: enabled;
- kernel normalization: `xy`;
- endpoint checkpoint evaluation: every epoch.

### 7.3 Checkpointing

The selected checkpoint minimizes a validation endpoint metric:

- brain, earthquakes, traffic, ocean: validation 1-Sinkhorn;
- single cell: validation day-4 square-root 2-Sinkhorn.

The scalar Drifting training/validation loss is logged but is not used to choose
the reportable checkpoint.

The loop also computes and logs the optimization test loss every epoch. It does
not use that value for checkpoint selection, but this is unnecessary repeated
access to test data. A final locked protocol should evaluate test quantities
only after model selection.

### 7.4 Why endpoint checkpointing was necessary

The normalized Drifting loss does not consistently correlate with final
endpoint quality:

- each temperature field is normalized to roughly unit RMS, removing magnitude
  information;
- the loss measures the Hodge norm of a sum of normalized update directions;
- different temperature directions can cancel;
- the loss lives in spectral/Hodge geometry while evaluation is usually ambient
  Sinkhorn;
- finite-batch field estimates add sampling noise;
- the stop-gradient target makes this an update-direction objective rather than
  a conventional distribution discrepancy.

The paper should explain this directly. Do not imply that the training loss is a
Wasserstein surrogate.

This is an empirical difference from the original Drifting Models paper, which
states that decreasing \(\lVert V\rVert^2\) correlates with improved image
generation quality. The present multi-temperature, Hodge-weighted benchmark did
not show a consistent cross-seed loss/W1 relationship. That does not contradict
the forward zero-drift equilibrium, but it does mean the original empirical
checkpoint intuition does not transfer reliably here.

---

## 8. Evaluation Protocol

### 8.1 Generic endpoint metrics

For brain, earthquakes, traffic, and ocean, active predictions and targets are
inverse transformed to ambient coordinates before endpoint evaluation.

The implementation uses GeomLoss:

```python
SamplesLoss(loss="sinkhorn", p=1, blur=0.05)
SamplesLoss(loss="sinkhorn", p=2, blur=0.05, scaling=0.9)
```

It reports:

- the \(p=1\) Sinkhorn divergence as `W1`;
- the square root of the \(p=2\) Sinkhorn divergence as `sqrt_W2`.

These are entropically regularized Sinkhorn divergences, not exact empirical
Wasserstein distances. The paper table can follow TFM's `1-Wasserstein`
terminology for comparability, but the methods section must specify the actual
estimator and blur.

Endpoint arrays are promoted to PyTorch float64. Corrected GPU runs evaluate
GeomLoss on CUDA. W1 deliberately retains the release default scaling; only p=2
uses the more conservative scaling. A materially negative p=2 divergence raises
instead of being clamped into an artificially competitive zero.

### 8.2 Repetition rules

- Empirical source-to-target brain is evaluated once on the complete test set.
  Its within-run metric standard deviation is therefore zero.
- Earthquakes uses one 28-sample generated source draw against all 28 targets.
- Traffic uses one 3,398-sample generated source draw against the complete
  held-out target split.
- Ocean uses one fresh 512-sample source draw and one fresh 512-sample target
  draw.
- Single cell is deterministic under its specialized endpoint construction.

The cross-seed standard deviations in the main table are the meaningful
uncertainty summary. Within-run standard deviations are not directly comparable
across all task types.

These are the released I-TFM task-specific loader sizes. The same rules are used
for native validation selection and final checkpoint reporting.

### 8.3 Single-cell endpoint

The evaluator reproduces the released TFM task logic:

1. inverse transform the generated active mass to 18,203 ambient entries;
2. sort generated cell masses;
3. assign day labels according to the ordering induced by the true labels;
4. construct predicted day-specific PHATE point clouds;
5. compare predicted and true clouds for days 0 through 4;
6. use the day-4 endpoint for headline quality and checkpointing.

The main quality statistic of interest is `W1_4`.

### 8.4 Corrected single-cell numerics

The former float32 p=2 path could return a slightly negative approximation that
was clamped to zero before the square root. The corrected evaluator uses
float64 and `scaling=0.9`. It refuses materially negative divergences, and all
20 corrected native single-cell runs plus all ten local I-TFM runs completed
with finite, nonzero `sqrt_W2_4`.

---

## 9. Historical pre-correction ten-seed results

This section records `paper_results/main/` for audit history. It is superseded
by the corrected suite summarized in Section 1.2 and must not supply final table
rows.

### 9.1 Provenance

The complete suite was launched through:

```bash
uv run paper-experiments --num-seeds 10
```

Defaults:

- seeds 0 through 9;
- all five tasks;
- GPU;
- 20 epochs;
- 512 metric samples where applicable;
- 16 endpoint repeats;
- GeomLoss blur 0.05;
- inference batch size 512;
- one inference warmup;
- five timed inference repeats.

The run started at 17:00:09 and finished at 17:55:35 on 23 July 2026. The output
directory contains:

- `summary.json`;
- `summary.csv`;
- `runs.csv`;
- 50 per-run JSON records;
- 50 logs;
- suite manifest and completion metadata.

### 9.2 Checkpoint endpoint quality

Values are mean +/- sample standard deviation across ten independent seeds.
The 95% intervals use a Student \(t\) interval with 9 degrees of freedom.

| Task | W1 mean | W1 SD | W1 95% CI | sqrt-W2 mean | sqrt-W2 SD | sqrt-W2 95% half-width |
|---|---:|---:|---:|---:|---:|---:|
| Brain | 6.98947 | 0.35268 | [6.73717, 7.24176] | 5.54826 | 1.41203 | 1.01011 |
| Earthquakes | 5.76279 | 0.00308 | [5.76058, 5.76499] | 4.17326 | 0.00227 | 0.00162 |
| Traffic | 1.43461 | 0.01272 | [1.42551, 1.44371] | 1.33137 | 0.00970 | 0.00694 |
| Single cell, day 4 | 0.011805 | 0.000692 | [0.011310, 0.012300] | 0.00000 | 0.00000 | 0.00000 |
| Ocean | 1.59463 | 0.03458 | [1.56989, 1.61937] | 1.26188 | 0.03051 | 0.02182 |

The single-cell square-root W2 entry is invalid/suspicious for the numerical
reason above. Do not publish it.

The remaining entries are valid measurements of the current code, but the
analytic-task values should be treated as provisional for cross-paper comparison
until the sampling schedule in Section 8.2 is aligned.

In particular, the unusually small earthquake cross-seed SD is partly a
consequence of averaging 16 evaluations with 512 generated samples against the
same 28 targets inside every seed. It cannot be compared directly with TFM's
one-evaluation-per-seed SD.

Per-seed checkpoint W1 values are:

| Seed | Brain | Earthquakes | Traffic | Single cell W1_4 | Ocean |
|---:|---:|---:|---:|---:|---:|
| 0 | 7.76983 | 5.76186 | 1.43742 | 0.012467 | 1.57090 |
| 1 | 6.92438 | 5.75783 | 1.43162 | 0.011669 | 1.58343 |
| 2 | 6.45365 | 5.76475 | 1.42279 | 0.011287 | 1.55936 |
| 3 | 7.06908 | 5.76142 | 1.43074 | 0.013069 | 1.58179 |
| 4 | 6.82890 | 5.76282 | 1.43497 | 0.011008 | 1.61310 |
| 5 | 7.20616 | 5.75878 | 1.45483 | 0.012582 | 1.68395 |
| 6 | 7.13891 | 5.76859 | 1.41224 | 0.011868 | 1.58344 |
| 7 | 6.95934 | 5.76445 | 1.42785 | 0.011064 | 1.59811 |
| 8 | 6.87819 | 5.76381 | 1.45079 | 0.011397 | 1.58042 |
| 9 | 6.66623 | 5.76356 | 1.44284 | 0.011642 | 1.59178 |

### 9.3 Training and inference cost

The following are means across ten seeds:

| Task | Best epoch | Optimization | Validation/checkpoint | Training wall | Final test metric | Inference, batch 512 | Train peak | Inference peak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Brain | 19.5 | 9.019 s | 2.984 s | 12.003 s | 0.549 s | 0.003872 s | 254.0 MiB | 254.0 MiB |
| Earthquakes | 20.0 | 2.979 s | 3.650 s | 6.629 s | 2.038 s | 0.001275 s | 217.3 MiB | 217.3 MiB |
| Traffic | 16.2 | 37.176 s | 12.926 s | 50.102 s | 15.521 s | 0.001301 s | 159.8 MiB | 159.8 MiB |
| Single cell | 15.5 | 1.665 s | 152.775 s | 154.440 s | 15.216 s | 0.001285 s | 76.1 MiB | 128.9 MiB |
| Ocean | 18.9 | 32.259 s | 16.537 s | 48.796 s | 8.833 s | 0.001516 s | 205.1 MiB | 205.1 MiB |

Important timing interpretation:

- optimization time excludes validation/checkpoint endpoint evaluation;
- total training wall includes it;
- final test metric time is measured after training and is not included in
  training wall;
- the single-cell specialized metric dominates its total wall time;
- current Topological Drifting endpoint metrics run on CPU, whereas model
  training and timed inference run on the GPU;
- inference is timed after warmup, so compilation is excluded;
- inference measures the active-coordinate generator map, excluding source
  sampling and inverse transform;
- JAX's process peak allocator is not reset after training, so the reported JAX
  inference peak is a process-lifetime peak and is not directly comparable with
  the separately reset PyTorch baseline inference peak.

### 9.4 Stability across epochs

Selected epochs:

- brain: `[20, 19, 20, 20, 19, 20, 17, 20, 20, 20]`;
- earthquakes: all 20;
- traffic: mean 16.2, range 6 to 20;
- single cell: range 11 to 19, but selection is compromised by zero W2;
- ocean: mean 18.9.

Difference between final-epoch and checkpoint W1:

- brain: mean final minus checkpoint \(+0.0147\), maximum \(+0.0885\);
- earthquakes: effectively zero because every selected epoch is 20;
- traffic: mean \(+0.00463\), maximum \(+0.01099\);
- ocean: final test W1 was better on average by \(0.0192\), indicating
  validation-selection noise rather than late divergence.

No current clean run exhibits the old catastrophic late-epoch divergence.
However, brain seed 0 has a square-root W2 value around 9.53 while the other
seeds are roughly 4.69 to 5.36. Brain W1 has cross-seed SD 0.353. Robustness is
substantially improved but not perfect.

---

## 10. Historical published quality comparison

The following baseline numbers are from Table 2 of the official TFM paper,
reported there as mean 1-Wasserstein +/- one standard deviation over ten runs.
They are not all local reruns. The Topological Drifting row is the clean local
suite under its current, not-yet-identical analytic sampling schedule.

This table is retained to preserve the original audit trail. It is superseded
for locally supported methods by the corrected results in Section 1.2.

| Method | Earthquakes | Traffic | Brain | Single cell | Ocean |
|---|---:|---:|---:|---:|---:|
| I-CFM | 8.37 +/- 0.05 | 1.72 +/- 0.01 | 11.71 +/- 0.02 | 0.022 +/- 0.001 | 1.95 +/- 0.02 |
| OT-CFM | 8.25 +/- 0.06 | 1.59 +/- 0.01 | 11.30 +/- 0.01 | 0.019 +/- 0.001 | 2.00 +/- 0.05 |
| I-TFM | **4.93 +/- 0.06** | **1.27 +/- 0.01** | 6.33 +/- 0.02 | **0.018 +/- 0.001** | **1.87 +/- 0.04** |
| OT-TFM | 5.53 +/- 0.02 | **1.27 +/- 0.00** | **5.86 +/- 0.01** | 0.019 +/- 0.001 | 1.91 +/- 0.06 |
| TSBM, best reported | 7.69 +/- 0.04 | 9.92 +/- 0.02 | 7.51 +/- 0.01 | 0.140 +/- 0.010 | 6.89 +/- 0.00 |
| **Topological Drifting** | 5.7628 +/- 0.0031 | 1.4346 +/- 0.0127 | 6.9895 +/- 0.3527 | **0.0118 +/- 0.0007** | **1.5946 +/- 0.0346** |

The TFM table omits its closed-form Gaussian topological bridge (`GTSB`) for
ocean because both boundaries are analytically specified. The TSBM row above is
the best applicable reported learned bridge result used by TFM for comparison.

Historical interpretation before the corrected reruns:

- The current Topological Drifting point estimates are lower than both Euclidean
  CFM variants on every task.
- They are lower than the best published TSBM variant on every task.
- They are lower than both TFM variants on single cell and ocean.
- It is worse than the best TFM variant on earthquakes, traffic, and brain.
- Traffic is not yet an exact operator-matched comparison.
- Single-cell W1 is promising, but must be rerun after checkpoint repair.
- The analytic-task sampling schedule must be matched before describing lower
  point estimates as definitive wins.

The paper should bold results according to the final chosen comparison policy,
not blindly reuse the bolding above. It may be clearest to separate:

- direct one-pass methods;
- ODE flow methods;
- stochastic bridge methods.

---

## 11. Baseline Methods and Local Reproduction Status

### 11.1 I-CFM and OT-CFM

Conditional Flow Matching baselines without the topological heat drift:

- I-CFM uses the independent source-target coupling.
- OT-CFM uses an optimal-transport coupling.
- Both learn a time-dependent flow and require integration at inference.

The upstream TFM repository supports them, but the root `paper-baselines` CLI
does not yet orchestrate full I-CFM or OT-CFM suites. Their current quality
numbers are only the published TFM table, and no local timing table exists.

### 11.2 I-TFM and OT-TFM

Topological Flow Matching adds a fixed Hodge heat drift to a learned
time-dependent control field:

\[
dX_t = [-\kappa \Delta_k X_t + u_\theta(t,X_t)]\,dt
\]

in its deterministic/zero-noise benchmark form. It is trained without simulating
full trajectories, but inference integrates the learned vector field.

- I-TFM uses independent endpoint coupling.
- OT-TFM uses a topology-aware OT coupling.

The pinned official checkout is unmodified. Its canonical configuration uses:

- float64;
- hidden width 256;
- time embedding width 128;
- one residual block;
- AdamW at \(10^{-4}\);
- EMA 0.99;
- batch 512, except single cell batch 1;
- epoch size 25,600, except single cell 40;
- up to 100 epochs;
- early stopping patience 10 with relative minimum delta 0.01;
- 1,000 discrete time points and Euler inference steps;
- fixed topological heat coefficient from the released configuration.

Measured parameter counts:

| Task | I-TFM parameters |
|---|---:|
| Brain | 546,920 |
| Earthquakes | 657,728 |
| Traffic | 536,660 |
| Single cell | 493,568 |
| Ocean | 618,740 |

Only one full local I-TFM result has been saved:

| Field | I-TFM brain, seed 0 |
|---|---:|
| W1 | 6.33735 |
| sqrt-W2 | 4.45663 |
| Epochs / updates | 34 / 1,700 |
| Optimization time | 10.280 s |
| Validation time | 21.207 s |
| Total training wall | 31.488 s |
| Inference median, batch 512 | 1.09857 s |
| Inference steps | 1,000 |
| Parameters | 546,920 |
| Training peak | 155.5 MiB |
| Inference peak | 143.4 MiB |
| Precision | float64 |

Its W1 is consistent with the published I-TFM mean of 6.33, which is a useful
adapter sanity check. It is not a substitute for a full local 10-seed suite.

### 11.3 TSBM

Topological Schrödinger Bridge Matching learns forward and backward stochastic
policies around a topological heat Brownian-motion reference process. Its
released method alternates forward and backward stages and simulates a
multi-step stochastic trajectory at inference.

The pinned TSBM source requested an old PyTorch/CUDA combination that is
incompatible with the RTX 5080. The isolated environment therefore uses a
modern PyTorch/CUDA build without modifying model source.

The release lacks a complete canonical brain dispatch/configuration. The local
adapter reconstructs a brain benchmark from:

- the TSBM paper's general method;
- the released model code;
- released single-cell-style defaults;
- the TFM brain data and endpoint evaluator.

The saved brain timing record used:

- one forward/backward stage;
- 2,000 iterations in each direction;
- 4,000 total updates;
- 100 inference steps.

| Field | Reconstructed TSBM brain, seed 0 |
|---|---:|
| Total parameters | 1,093,840 |
| Parameters per direction | 546,920 |
| Optimization time | 13.745 s |
| Inference median, batch 512 | 0.06060 s |
| Training peak | 164.5 MiB |
| Inference peak | 99.4 MiB |
| Precision | float32 |

The saved JSON predates the newly added endpoint evaluator and contains no
quality metric. The current adapter now follows the official generic endpoint
comparison by evaluating the terminal forward and backward trajectory arrays,
but it has not been rerun. Therefore:

- use the published TFM Table 2 number for TSBM quality;
- label local TSBM timing as reconstructed, not official canonical timing;
- do not claim a locally reproduced TSBM quality result until a new run exists.

### 11.4 Isolation and provenance

Baseline checkouts have separate Python 3.11 `uv` environments under:

- `external/tfm/`;
- `external/tsbm/`.

Pinned source revisions are recorded in `external/revisions.json`. Thin adapters
collect:

- method and task;
- seed;
- source revision and dirty state;
- device, package, and precision metadata;
- quality where implemented;
- update count;
- training, validation, and inference times;
- parameter count;
- peak allocated memory;
- solver steps.

This is the right reproducibility structure. The missing work is breadth of
completed baseline runs, not infrastructure.

---

## 12. Efficiency Comparison: What Can Be Said

### 12.1 Same-device brain evidence

Using the clean ten-seed Topological Drifting brain mean and the one local
I-TFM brain run:

| Method | W1 | Total train wall | Optimization only | Inference | Parameters |
|---|---:|---:|---:|---:|---:|
| Topological Drifting | 6.989 +/- 0.353 | 12.003 s | 9.019 s | 0.003872 s | 2,130,280 |
| I-TFM, seed 0 | 6.337 | 31.488 s | 10.280 s | 1.09857 s | 546,920 |

Consequences:

- total measured training wall is about 2.6x lower for Topological Drifting;
- optimization-only time is only about 1.14x lower;
- active-frame inference is about 284x faster;
- Topological Drifting uses about 3.9x as many brain parameters;
- I-TFM has better endpoint W1 on brain.

The large total training-wall difference partly reflects I-TFM's validation
and solver cost. The very large inference difference reflects 1 versus 1,000
steps. These are useful system-level facts, not architecture-normalized facts.

### 12.2 Required presentation

Use at least two efficiency tables:

1. **End-to-end generation:** actual configured method, including all solver
   steps. This demonstrates the practical one-pass advantage.
2. **Model complexity:** parameters, updates, precision, and optionally one
   network-forward latency. This exposes unequal architecture and training
   budgets.

Do not combine quality, end-to-end latency, and parameter efficiency into a
single unqualified superiority claim.

---

## 13. Historical Instability and What Fixed It

### 13.1 The original observed failure

A historical semi-broken standard run had:

| Measurement | Best checkpoint, epoch 1/20 | Final epoch |
|---|---:|---:|
| Validation loss | 0.112172 | 0.119981 |
| Test loss | 0.125262 | 0.130974 |
| W1 | 1.52568 +/- 0.01950 | 1.81100 +/- 0.02408 |
| sqrt-W2 | 1.24707 +/- 0.01375 | 1.42481 +/- 0.08112 |
| Train loss | not supplied | 0.008039 |

Train time was 79.271 s and inference time 6.280 s. This result predates the
matched canonical protocol and is not reportable. Its value is diagnostic:
training loss decreased while endpoint quality degraded.

### 13.2 Same-seed dirty development repeats

Three noncanonical brain development records at the same seed and dirty source
state showed:

| Repeat | Selected epoch | Checkpoint W1 | Final W1 |
|---|---:|---:|---:|
| 1 | 20 | 7.3004 | 7.3004 |
| 2 | 17 | 7.4836 | 7.8897 |
| 3 | 17 | 7.4837 | 21.5475 |

The selected checkpoint W1 mean was 7.4226 with SD 0.1058, while one final
epoch catastrophically diverged. These records demonstrate why final-epoch
reporting and fixed-seed assumptions were unsafe. They must not be mixed into
the clean main benchmark table.

### 13.3 Changes that removed the practical instability

The main fixes were:

1. **Endpoint checkpoint selection.** Select on validation endpoint quality,
   because normalized Drifting loss is not a calibrated distribution distance.
2. **Canonical separate positive/negative kernels.** Match the original
   attraction-repulsion construction rather than a legacy joint-kernel branch.
3. **`xy` kernel normalization.** Preserve both sample-axis and probe-axis
   normalization from the original method.
4. **Distance normalization.** Remove arbitrary task-scale sensitivity.
5. **Per-temperature drift RMS normalization.** Prevent one scale or temperature
   from dominating updates.
6. **Feature-count normalization.** Make loss magnitude less sensitive to active
   dimension.
7. **Independent empirical field sampling.** Train distributionally rather than
   relying on row pairing.
8. **Task-correct analytic sources, splits, and operators.**
9. **Brain gradient clipping at norm 1.0.**
10. **Single-cell output initialization scale 0.03.**
11. **Checkpoint and final metrics reported separately.**

The legacy joint-kernel branch, dead temperature option, and unused probability
normalization code were removed. No known dead alternative remains in the
canonical loss path.

### 13.4 Current stability interpretation

The clean suite shows that the catastrophic late-epoch failure is no longer
typical. Checkpoint and final W1 are close for brain and traffic. This appears to
come from both better-conditioned updates and endpoint checkpointing.

Do not claim bitwise determinism. Historical same-seed GPU repeats diverged
late despite fixed seed. The clean suite measures different seeds, not repeated
deterministic executions of one seed.

---

## 14. Loss-versus-Endpoint Evidence

Pearson correlations across the ten clean seeds are exploratory because
\(n=10\). They nevertheless show that loss is not a reliable endpoint proxy.

Columns are correlations with checkpoint endpoint W1.

| Task | Final train loss | Final val loss | Final test loss | Checkpoint val loss | Checkpoint test loss |
|---|---:|---:|---:|---:|---:|
| Brain | 0.205 | 0.549 | 0.194 | 0.596 | 0.142 |
| Earthquakes | -0.396 | -0.378 | -0.328 | -0.378 | -0.328 |
| Traffic | 0.045 | 0.197 | 0.119 | -0.088 | 0.064 |
| Single cell | -0.119 | -0.021 | -0.021 | 0.552 | 0.552 |
| Ocean | -0.076 | 0.044 | 0.562 | -0.445 | 0.552 |

Interpret cautiously:

- signs vary by task;
- magnitudes are mostly weak to moderate;
- no consistent monotone relationship appears;
- single-cell endpoint selection is numerically compromised;
- correlations across seeds do not measure within-run epochwise behavior.

Recommended paper treatment:

- one compact diagnostic plot or appendix table;
- explain the objective's normalized update-direction nature;
- justify endpoint checkpointing;
- do not oversell ten-point correlations as a statistical result.

---

## 15. Exact Comparability Audit

| Dimension | Status | Consequence |
|---|---|---|
| Dataset files | Mostly matched to TFM release | Strong basis for comparison |
| Task directions | Release code followed | Brain prose/release direction ambiguity must be disclosed |
| Split sizes | Matched | Good |
| Exact split membership | Not matched | No paired-example or paired-seed claims |
| Source distributions | Matched in active frames | Good |
| Endpoint estimator | Same GeomLoss family and blur | Call it Sinkhorn, not exact OT |
| Endpoint sample schedule | Matched in corrected suites | Good |
| Endpoint metric device | CUDA for corrected native and local I-TFM suites | Metric wall time is aligned, though frameworks differ |
| Single-cell evaluator | Logic and stable double-precision p=2 matched | Corrected values are finite and nonzero |
| Brain operator | Shipped normalized operator | Weighted graph cannot be reconstructed independently |
| Earthquake operator | Reconstructible and matched | Good |
| Traffic operator | Correct weighted PSD frame used by native and local I-TFM reruns | Old traffic records are stale; corrected records are reportable |
| Single-cell operator | Shipped truncated basis | Claims apply only in retained subspace |
| Ocean operator | Shipped truncated basis | Claims apply only in retained subspace |
| Numeric precision | Proposed method float32, TFM float64 | Acceptable if disclosed; not numerically identical |
| Seeds | Ten local runs for every supported method/task | Pair only the two native methods, which share splits and seeds |
| Training budget | Not matched | Compare canonical configurations, not equal compute |
| Checkpoint criterion | Endpoint-based in proposed method | Verify baseline selection semantics in text |
| Test access | Test loss evaluated only after training | Good |
| Baseline source | Pinned official checkouts | Good provenance |
| Full local baseline suite | Complete for I-TFM and supported reconstructed TSBM brain | TSBM remains reconstructed |
| Timing hardware | Matched on the RTX 5080 | Deployment workloads, not equal-NFE timing |

### 15.1 Traffic decision options

The canonical choice is now the mass-orthonormal form
\(M^{1/2}LM^{-1/2}\) of the exact shipped operator. Rerun all compared methods
under this frame. If space permits, report TFM's released lower-triangle
Hermitian-eigensolver behavior as a sensitivity analysis, not as the
mathematically valid main operator.

---

## 16. Experiments Still Needed

### 16.1 Completed rerun blockers

The single-cell numerical fix, weighted traffic reruns, endpoint schedule
alignment, persistent checkpoints, locked test access, full local I-TFM suite,
reconstructed TSBM brain suite, and corrected GCN+Hodge brain ablation are
complete. The corrected artifacts are:

- `paper_results/protocol_corrected/` (100 native runs);
- `paper_results/protocol_corrected_baselines/` (60 external runs);
- `paper_results/protocol_corrected_gcn_hodge/` (10 architecture-ablation
  runs);
- `paper_results/protocol_corrected_gcn_hodge_spatial/` (10 selected spatial
  GCN+Hodge runs);
- `paper_results/protocol_corrected_gcn_hodge_spatial_control/` (10 exact
  scale-zero controls);
- `paper_results/protocol_corrected_gcn_hodge_brain_100epochs/` (10
  long-horizon spatial brain GCN+Hodge runs);
- `paper_results/protocol_corrected_gcn_hodge_brain_100epochs_control/` (10
  exact long-horizon scale-zero controls);
- `paper_results/protocol_corrected_gcn_euclidean_brain_100epochs_2seeds/`
  (10 matched long-horizon GCN+Euclidean runs; suffix is historical);
- `paper_results/protocol_corrected_gcn_hodge_earthquakes_spatial/` (10
  selected spatial earthquake GCN+Hodge runs);
- `paper_results/protocol_corrected_gcn_hodge_earthquakes_spatial_control/`
  (10 exact scale-zero controls);
- `paper_results/protocol_corrected_gcn_euclidean_earthquakes_spatial/`
  (10 matched GCN+Euclidean runs);
- `paper_results/protocol_corrected_bundle.tar.gz` (1.65 GiB, 736 entries);
- `paper_results/protocol_corrected_bundle.tar.gz.sha256`, recording
  `533a1bab87753a5795645b1450feb0a1d9f92a1f34846fd5e52cb9781cc6a1a7`.

Before submission, commit or otherwise archive the exact source patch
identified by the recorded worktree diff SHA-256. The result directories must
also remain in the checksummed reproducibility bundle because `paper_results/`
is Git-ignored.

The bundle above predates the matched earthquake GCN+Euclidean and null-result
diagnostic runs. Those newer artifacts are currently preserved in their listed
result directories and must be added to a refreshed release bundle before
submission.

### 16.2 Essential method ablations

These are needed to establish that topology, rather than only the Drifting
objective or architecture, produces the gains:

| Ablation | Setting | Question answered |
|---|---|---|
| Euclidean Drifting | \(\alpha=0,\tau_s=0\) | Does topology improve the same base model? |
| Metric only | \(\alpha>0,\tau_s=0\) | Is Hodge distance useful alone? |
| Heat only | \(\alpha=0,\tau_s>0\) | Is displacement smoothing useful alone? |
| Full topology | \(\alpha>0,\tau_s>0\) | Is the combination best? |
| Single temperature | one \(t\) | Is multi-scale aggregation necessary? |
| No drift normalization | disable RMS normalization | Is conditioning responsible for stability? |
| No `xy` normalization | row-only kernel | How important is original canonical normalization? |
| Final vs checkpoint | report both | How much does endpoint model selection matter? |
| Single-cell init | default versus 0.03 output scale | Is task-specific initialization essential? |

At minimum, run the first four across all tasks or a predeclared representative
subset. Without the Euclidean Drifting control, the paper cannot isolate the
topological extension.

### 16.3 Robustness studies

- sweep \(\alpha\) and \(\tau_s\) using validation only;
- report sensitivity to retained rank for single cell and ocean;
- repeat one GPU seed several times under deterministic settings;
- report endpoint trajectories over epochs for brain and traffic;
- inspect raw per-temperature field norms and cancellation;
- compare float32 and float64 endpoint evaluation;
- test a common model width/parameter budget where feasible.

### 16.4 Baseline completeness

- run I-TFM over all five tasks and ten seeds;
- add root orchestration for I-CFM, OT-CFM, and OT-TFM if local timing is central;
- rerun TSBM brain with the new endpoint evaluator;
- decide whether reconstructed TSBM timings belong in the main text or appendix;
- do not attempt to imply official TSBM configurations for tasks absent from its
  release.

### 16.5 Theory experiments

Numerically test, but do not mistake for proof:

- \(V_{p,p}\) convergence toward zero with increasing batch size;
- effect of heat time on active condition number;
- per-temperature cancellation at converged checkpoints;
- projected-space indistinguishability for low-rank single-cell/ocean frames.

---

## 17. Current Noncanonical or Special-Case Code

### 17.1 Acceptable canonical choices

- spectral MLP rather than a GNN;
- fixed \(\alpha=0.1\) and \(\tau_s=0.5\);
- task-specific width/batch settings;
- brain gradient clipping;
- endpoint checkpoint selection;
- analytic source fitting in active coordinates;
- clipped numerical negative eigenvalues.

These are ordinary method or numerical choices if documented.

### 17.2 Special case requiring disclosure

Single-cell output initialization scale `0.03` is task specific. It fixed a
severe source/output scale mismatch and made training viable, but it should be
reported and ablated.

### 17.3 Incomplete experimental geometry

`GroupValuedZeroCochainGeometry` is not a complete group-valued generative
model. The default neural output remains an unconstrained ambient vector and is
not guaranteed to remain on a Lie group or manifold. Do not claim general
group-valued support until the parameterization, exponential/retraction map,
and endpoint evaluator are completed.

### 17.4 Removed bloat

The following were intentionally removed:

- a dead `--temp` option shadowed by `--temps`;
- the legacy joint-kernel path;
- unused `normalize_probability`.

These should not be reintroduced unless they are named, tested ablations.

---

## 18. Safe and Unsafe Paper Statements

### 18.1 Safe

- "Topological Drifting extends the anti-symmetric Drifting Models field with a
  Hodge metric and heat-smoothed displacements."
- "The equality equilibrium \(p=q\Rightarrow V_{p,q}=0\) is preserved."
- "For finite heat time, the heat operator is invertible on the retained active
  spectral subspace."
- "The method generates in one network evaluation."
- "Under the current local endpoint sampling schedule, its ten-seed point
  estimates are below published CFM and TSBM values on all five tasks."
- "Its current point estimates are below published I-TFM and OT-TFM on single
  cell and ocean, while above the best TFM values on brain, earthquakes, and
  traffic."
- "The normalized training objective is not a calibrated endpoint Wasserstein
  proxy, so checkpoints are selected using validation endpoint quality."

### 18.2 Safe only with qualification

- "Comparable to TFM": say same released tasks, split counts, and endpoint
  estimator, with explicit endpoint-sampling, traffic, and split-membership
  caveats.
- "Outperforms published baselines": use only after the endpoint schedule is
  aligned and affected tasks are rerun.
- "Wasserstein": specify entropic Sinkhorn estimator and blur.
- "Full-rank smoothing": say full rank in the active subspace.
- "Faster": identify device, batch size, included operations, solver steps, and
  whether compilation is excluded.
- "Stable": say no catastrophic divergence in the clean ten-seed suite, while
  noting brain variability and lack of a bitwise-repeat audit.
- "TSBM timing": label the local configuration reconstructed.

### 18.3 Unsafe

- "Zero drift if and only if \(p=q\)."
- "Exact Wasserstein distance."
- "Exactly the same traffic task/operator as TFM."
- "Exact reproduction of every baseline."
- "State of the art on all five tasks."
- "The loss converges with W1."
- "General manifold/Lie-group generation."
- "Full ambient-distribution recovery" for single cell or ocean.
- "Compute-matched superiority."

---

## 19. Recommended Paper Structure

### 19.1 Concise writing plan

1. **Introduction:** motivate one-pass generation for topological scientific
   data; state the training-time versus inference-time evolution distinction;
   summarize quality/efficiency without hiding the three TFM losses.
2. **Background:** define cochains, Hodge Laplacians, spectral frames, heat
   operators, and the original Euclidean Drifting field.
3. **Method:** give the Hodge metric, heat-smoothed drift, finite-batch kernel
   normalization, loss, and direct inference algorithm.
4. **Theory:** prove forward equilibrium and active-space invertibility; discuss
   why the converse and multi-temperature identifiability remain open.
5. **Experiments:** define the five tasks, exact data/operator provenance,
   models, training budget, checkpointing, and Sinkhorn estimator.
6. **Results:** present endpoint quality, topology ablations, stability, and
   practical inference cost.
7. **Limitations:** traffic operator, projected tasks, empirical validation
   reuse, non-calibrated loss, unequal budgets, and incomplete converse.
8. **Conclusion:** emphasize topology-aware direct generation, not universal
   benchmark dominance.

### 19.2 Proposed figures

1. **Method schematic:** source sample -> generator -> generated law; target and
   generated batches produce anti-symmetric Hodge drift during training; direct
   generator call at inference.
2. **Spectral geometry diagram:** Hodge eigenbasis, metric weighting, and heat
   smoothing, with retained-subspace caveat.
3. **Quality-versus-inference plot:** W1 against end-to-end inference latency,
   clearly labeling solver step counts and local versus published values.
4. **Training trajectory plot:** endpoint W1 and normalized drift loss over
   epochs for representative stable and historically unstable runs.
5. **Ablation plot:** Euclidean, metric-only, heat-only, and full method.

### 19.3 Proposed main tables

1. Task definitions, dimensions, source/target type, and operator provenance.
2. Ten-seed quality versus published CFM, TFM, and TSBM.
3. Parameters, update counts, training wall, inference wall, precision, and
   solver steps.
4. Topology ablations.

Move full W2, within-run standard deviations, all hyperparameters, rank tables,
and implementation audit details to the appendix.

### 19.4 Suggested abstract logic

Use this sequence, not necessarily these exact words:

1. Existing topological flow/bridge models incorporate Hodge structure but
   require iterative inference.
2. Introduce Topological Drifting, which puts Hodge geometry into an
   anti-symmetric training-time drift and yields a direct generator.
3. State the forward equilibrium preservation and active-subspace heat
   invertibility.
4. Report the provisional ten-seed numerical comparison, then replace it after
   the matched endpoint reruns; highlight any retained gains over CFM/TSBM and
   the two currently promising TFM comparisons, with one-pass inference.
5. End with the tradeoff: direct efficient sampling with competitive, not
   uniformly superior, endpoint quality.

---

## 20. Reproducibility Commands

### 20.1 Proposed method

Dry run:

```bash
uv run paper-experiments --num-seeds 10 --dry-run
```

Complete canonical suite:

```bash
uv run paper-experiments --num-seeds 10
```

Resume an interrupted suite:

```bash
uv run paper-experiments --num-seeds 10 --resume
```

Run selected tasks:

```bash
uv run paper-experiments \
  --num-seeds 10 \
  --experiments brain traffic ocean \
  --output-dir paper_results/selected
```

The CLI writes per-run JSON plus aggregate JSON and CSV files suitable for
confidence intervals.

### 20.2 External baselines

Dry run:

```bash
uv run paper-baselines --num-seeds 10 --dry-run
```

Pinned I-TFM suite:

```bash
uv run paper-baselines \
  --num-seeds 10 \
  --methods tfm \
  --tasks brain earthquakes single_cell traffic ocean
```

TSBM currently has a defensible adapter only for reconstructed brain:

```bash
uv run paper-baselines \
  --num-seeds 10 \
  --methods tsbm \
  --tasks brain
```

Inspect `external/README.md` before interpreting baseline outputs.

### 20.3 Verification

The protocol-corrected state has 73 passing tests, including GPU checks for the
mass-weighted traffic frame and heat-kernel self-adjointness. Whole-repository
Ruff still encounters existing intentional import-order exceptions around
configuring JAX before importing JAX-dependent modules.

---

## 21. Evidence and Source Map

### 21.1 Core method

- `src/topological_drifting/train/loss.py`: finite-batch Drifting loss.
- `src/topological_drifting/train/drift_geometries.py`: Hodge metric and heat
  operators.
- `src/topological_drifting/train/loop.py`: optimization and checkpointing.
- `src/topological_drifting/train/factory.py`: canonical model construction.
- `src/topological_drifting/models/mlp.py`: residual MLP.
- `src/topological_drifting/models/gcn.py`: noncanonical GCN ablation.

### 21.2 Tasks and evaluation

- `src/topological_drifting/data/datasets.py`: data loading, source
  distributions, spectral frames, and split construction.
- `src/topological_drifting/train/experiments.py`: task registry and defaults.
- `src/topological_drifting/train/evaluation.py`: endpoint metrics and
  single-cell special evaluator.
- `src/topological_drifting/cli/train.py`: task-level training CLI.

### 21.3 Paper benchmark infrastructure

- `src/topological_drifting/cli/paper_experiments.py`: proposed-method suite.
- `src/topological_drifting/cli/paper_baselines.py`: external baseline suite.
- `src/topological_drifting/benchmarking.py`: timing, memory, provenance, and
  aggregation.
- `external/README.md`: baseline adapter limitations.
- `external/revisions.json`: pinned upstream revisions.
- `external/benchmark_results/`: saved same-device development measurements.
- `docs/paper_benchmarks.md`: benchmark CLI documentation.

### 21.4 Existing technical notes

- `docs/findings.md`: implementation and protocol audit.
- `docs/group-valued-drifting-gap.md`: limits of group-valued support.
- `original_drifting_models_paper/`: local source fragments for the base method.
- `paper_results/main/summary.json`: canonical aggregate source of truth.
- `paper_results/main/runs.csv`: one row per canonical run.

### 21.5 Relevant source revisions

The commit sequence that established the current paper infrastructure is:

- `c864676`: align protocol, stabilize training, and add endpoint evaluation;
- `0fc2378`: add isolated external baseline benchmarks;
- `06a910b`: add reproducible multi-seed paper suites.

### 21.6 External primary references

- Kacper Wyrwal, Ismail Ilkan Ceylan, and Alexander Tong,
  [Topological Flow Matching](https://arxiv.org/abs/2606.15897), ICLR 2026.
- Maosheng Yang,
  [Topological Schrodinger Bridge Matching](https://arxiv.org/abs/2504.04799),
  ICLR 2025 Spotlight.
- Official TFM code:
  <https://github.com/KacperWyrwal/topological-flow-matching>.
- Official TSBM code:
  <https://github.com/cookbook-ms/topological_SB_matching>.

The exact citation for Drifting Models must be recovered from the complete
paper metadata; the local directory contains section sources but no master
title/author file or bibliography.

---

## 22. Instructions to the Paper-Writing Model

1. Start from the contribution and evidence hierarchy in this handoff.
2. Verify every numeric table against `paper_results/main/summary.json` before
   finalizing prose.
3. Keep published baseline numbers explicitly attributed to the TFM paper.
4. Do not merge one-seed local timing with ten-seed quality as if they have the
   same statistical status.
5. Treat the traffic and single-cell issues as blockers, not footnotes to hide.
6. Treat the analytic endpoint sampling mismatch as a blocker to final
   cross-paper performance claims.
7. Prove only the forward equilibrium result unless a new rigorous converse is
   supplied.
8. Explain the active-subspace scope whenever discussing rank or
   identifiability.
9. Include the Euclidean/metric-only/heat-only/full ablation before claiming
   that topology closes the baseline gap.
10. Use "one generator evaluation" or "one-pass inference" rather than implying
   that training itself is non-iterative.
11. Make the paper's central tradeoff explicit: stronger practical sampling
    efficiency and competitive quality, with a remaining quality gap to TFM on
    three tasks.

The paper is not ready for a frozen final results section until the three
blockers and the essential topology ablation are resolved. It is ready for
drafting the introduction, background, method, forward-equilibrium analysis,
task setup, and reproducibility sections.
