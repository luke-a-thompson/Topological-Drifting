# Euclidean Drifting is a Strong Topological Baseline

**Accepted at the NeurIPS 2026 Workshop on Symmetry and Geometry in Neural Representations (NeurReps), Extended Abstract Track.**
[Paper (PDF)](neureps_paper/main.pdf) · [Reproducibility](REPRODUCIBILITY.md) · [Citation](#citation)

Luke Thompson, Xiaoyu Li, Dai Shi, Andi Han, Junbin Gao — The University of Sydney

Topological flow matching and Schrödinger bridge models build the Hodge Laplacian into continuous-time dynamics. We ask whether topology helps **Drifting Models**, which generate a sample in one network evaluation, by adding it separately to the loss (a Hodge–Sobolev metric with heat-kernel smoothing) and to the predictor (graph propagation).

![Hodge-loss sweep and predictor controls](docs/key_result.png)

*Figure 1 of the paper. All panels show changes in W₁ in run-to-run standard deviations; lower is better. (a) Hodge minus Euclidean loss across the two Hodge hyperparameters (blue: Hodge better; the box marks the default; ∗: p < 0.05). (b, c) GCN predictors relative to a predictor without its graph branch. The true graph (native L) is never better than a randomly permuted one.*

## Main results

- **The Hodge loss does not help.** It never improves significantly in seven matched comparisons on five benchmarks (ten seeds each), and on traffic it is slightly but significantly worse. Sweeping its two hyperparameters finds no setting that helps consistently: effects that appear on one task reverse on another, and the largest gain (brain, MLP) disappears with the GCN.
- **The true graph does not matter.** In the predictor, a randomly permuted Laplacian works just as well as the true one, on earthquakes (p = 0.83) and on brain (p = 0.98).
- **Euclidean Drifting beats I-TFM on brain data.** With the GCN predictor it reaches W₁ = 6.06 vs. 6.41 for our I-TFM reproduction and is lower for 99 of 100 seed pairs. The same model without its graph branch does as well (5.99), so the gain needs no topology. Drifting samples with one network evaluation instead of 1,000.

## Install

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/luke-a-thompson/Topological-Drifting.git
cd Topological-Drifting
uv sync --frozen                 # CPU
uv sync --frozen --extra cuda    # NVIDIA GPU
```

The I-TFM baseline uses a separate Python 3.11 environment; see [`external/README.md`](external/README.md).

## Reproduce

```bash
uv run --frozen paper-suite --dry-run      # preview the 18-variant, 10-seed matrix
uv run --frozen --extra cuda paper-suite   # run the full suite
JAX_PLATFORMS=cpu uv run --frozen pytest   # tests
```

The runner refuses uncommitted code, records code and lockfile provenance, and writes results to `paper_results/neurips-workshop-v1/`. The camera-ready hyperparameter sweep and brain predictor controls run separately with `neureps_paper/run_sweep.py` and `neureps_paper/run_brain_controls.py`. The full protocol is in [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

## Layout

| Path | Contents |
| --- | --- |
| `src/topological_drifting/` | Datasets, Euclidean/Hodge geometries, MLP/GCN models, training, evaluation |
| `paper/` | Suite and split manifests |
| `neureps_paper/` | Manuscript, figures, and the scripts that build them |
| `datasets/` | Benchmark data with checksums and provenance |
| `external/tfm/` | Adapter for the pinned official I-TFM implementation |

## Citation

```bibtex
@inproceedings{thompson2026euclidean,
  title     = {Euclidean Drifting is a Strong Topological Baseline},
  author    = {Thompson, Luke and Li, Xiaoyu and Shi, Dai and Han, Andi and Gao, Junbin},
  booktitle = {NeurIPS Workshop on Symmetry and Geometry in Neural Representations (NeurReps), Extended Abstract Track},
  year      = {2026}
}
```

Code is released under Apache-2.0. Datasets keep their own licences; see [`datasets/README.md`](datasets/README.md) before redistributing.
