# Brain GPU benchmark

Measured on one NVIDIA GeForce RTX 5080. All methods use byte-identical
`aligned.mat`, `liberal.mat`, and symmetric normalized `lap.mat` inputs.
External baselines use Python 3.11.15 and PyTorch 2.13.0+cu130; Topological
Drifting uses Python 3.13.9, JAX 0.10.0, and float32.

| Method | Train optimization | Validation | Train wall | Inference, batch 512 | Solver steps | Parameters | Train peak | Inference peak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Topological Drifting | 9.372 s | 3.080 s | 12.453 s | 0.00357 s median | 1 | 2,130,280 | 254.0 MiB | 254.0 MiB |
| I-TFM | 10.280 s | 21.207 s | 31.488 s | 1.0986 s median | 1,000 | 546,920 | 155.5 MiB | 143.4 MiB |
| TSBM-BM | 13.745 s | excluded | 13.745 s | 0.06060 s median | 100 | 1,093,840 total | 164.5 MiB | 99.4 MiB |

Topological Drifting values are medians over three nominally identical seed-0
runs. Each run completed 20 epochs (520 optimizer updates). Checkpoint endpoint
quality was reasonably repeatable:

| Run | Best epoch | Checkpoint W1 | Checkpoint sqrt-W2 | Final W1 | Final sqrt-W2 |
|---|---:|---:|---:|---:|---:|
| 1 | 20 | 7.3004 | 6.2193 | 7.3004 | 6.2193 |
| 2 | 17 | 7.4836 | 5.2137 | 7.8897 | 10.2426 |
| 3 | 17 | 7.4837 | 5.2137 | 21.5475 | 157.5153 |

The checkpoint W1 mean was 7.4226 with a 0.1058 sample standard deviation.
The late final-epoch divergence is real despite fixed data and PRNG seeds:
checkpoint selection is still required for stable reporting.

I-TFM completed 34 epochs (1,700 optimizer updates) before released W1
early stopping. Its final test metrics were W1 6.3373 and square-rooted W2
4.4566. The I-TFM training wall time includes validation after every epoch;
the optimization-only value subtracts CUDA-synchronized validation calls.

TSBM completed the paper's documented one-stage, 2,000-iteration workload in
each direction (4,000 optimizer updates). Each direction has 546,920
parameters; both policies are needed during training, while forward inference
uses one. Interstage metric evaluation is excluded from training time.

## Comparability limits

- The official I-TFM brain config requires float64. A float32 GPU dry run
  produced a NaN training loss. TSBM uses float32.
- Raw inference latency includes the official SDE integration workload, which
  is 1,000 steps for I-TFM and 100 for TSBM, while Topological Drifting directly
  predicts the endpoint in one model call. The latency ratio is therefore not
  an equal-NFE model-speed ratio.
- Topological Drifting and I-TFM use the same split sizes and seed but different
  framework split implementations, so the source files and task match while
  individual split membership is not guaranteed to be identical.
- The TSBM release comments out brain dispatch and omits
  `default_brain_config.py`. Its model, loss, SDE, brain data, and documented
  one-stage/2,000-iteration workload are official, but remaining brain
  hyperparameters are reconstructed from the paper's general settings and the
  released defaults. The raw JSON labels this explicitly.

Raw records:

- `topological-drifting-brain-seed0-rtx5080.json`
- `topological-drifting-brain-seed0-rtx5080-repeat2.json`
- `topological-drifting-brain-seed0-rtx5080-repeat3.json`
- `tfm-itfm-brain-seed0-rtx5080.json`
- `tsbm-brain-seed0-rtx5080.json`
