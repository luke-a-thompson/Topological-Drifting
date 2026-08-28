# Few-step topological hybrid: brain experiment

## Method

This experiment is deliberately labelled a hybrid, not a canonical Drifting
Model. It freezes a validation-selected, 100-epoch Euclidean GCN Drifting
checkpoint and learns a shared time-conditioned refiner. Four inference steps
use Strang splitting

\[
x_{j+1}
=H_{1/2}\left[
H_{1/2}x_j+\tfrac14\tanh u_\theta(H_{1/2}x_j,t_j)
\right],
\qquad
H_{1/2}=\exp\!\left(-\frac{\kappa L_0}{8}\right).
\]

Both variants use the Euclidean Drifting objective, the same frozen base, the
same refiner architecture and initialization, Adam, 100 epochs, and validation
W1 checkpoint selection. The only matched-ablation difference is
`kappa=0.5` versus `kappa=0`. The base remains bit-exact during training.

The four-step count was fixed in advance. A development sweep on seed 67 chose
`kappa=0.5` by validation W1:

| kappa | Validation W1 | Test W1 |
|---:|---:|---:|
| 0.0 | 5.85282 | 5.96001 |
| 0.1 | 5.83023 | 5.93123 |
| **0.5** | **5.80206** | **5.92080** |
| 1.0 | 5.95086 | 6.15009 |

## Locked two-seed result

Checkpoint W1, lower is better:

| Seed | Frozen one-step Euclidean GCN | Four-step Euclidean | Four-step topological | Topological minus Euclidean |
|---:|---:|---:|---:|---:|
| 58 | 5.87734 | 5.82154 | **5.78164** | -0.03990 |
| 59 | 5.63427 | 5.65933 | **5.59259** | -0.06674 |
| Mean | 5.75581 | 5.74044 | **5.68711** | **-0.05332** |

The topological variant wins both pairs and improves mean W1 by 0.0533 over
the matched few-step Euclidean control and by 0.0687 over the frozen base. With
only two seeds this is a promising point estimate, not statistically resolved
evidence. The hybrid uses five network evaluations at inference (one frozen
base plus four shared-control evaluations) and stores 4,264,145 parameters,
of which the 2,132,841-parameter base is frozen.

Raw records, checkpoints, and aggregate tables are under
`paper_results/few_step_hybrid_brain_2seeds/`. Development sweep records are
under `paper_results/few_step_hybrid_brain_dev/`.
