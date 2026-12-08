# Whitening ablations

## Regression

Entries are mean population excess MSE on eight evaluation seeds (100–107).
For independent standard Gaussian inputs this is exactly the squared distance
between the fitted and true weight vectors. Each arm selects its learning rate
on seeds 0–3 separately for each task. The sparse and dense targets have equal
norm within each seed. Features, noise and minibatch indices are paired across
arms. The runs use the actual PyTorch optimizer with seeds stacked as independent
tensor rows.

| Scaling and gate | Sparse | Dense | Drift | Switch |
| --- | ---: | ---: | ---: | ---: |
| Original benchmark SNRAdamW | 29.67 | 24.59 | 24.37 | 15.94 |
| Adam, ungated | 34.99 | 25.93 | 38.10 | 26.34 |
| Adam, SNR gate | 29.49 | 24.65 | 24.34 | 16.51 |
| Centered Adam, ungated | 27.12 | 24.85 | 36.38 | 23.79 |
| Centered Adam, SNR gate | **18.41** | 25.18 | 24.07 | 14.59 |
| Original benchmark SNRAdamW, exact gate | | | 20.09 | **8.01** |
| Adam, exact gate | | | 19.94 | 9.72 |
| Centered Adam, exact gate | | | 19.79 | 8.76 |
| Centered Adam, exact denominator | | | 18.80 | 8.26 |
| Centered Adam, exact gate and denominator | | | **17.93** | 8.81 |

The stationary tasks are 5,000 updates on 100 examples with 200 features,
batch 32 and label noise SD 3. Sparse targets have five active coordinates.
Drift and switch reuse the existing 600-step presets, with fresh label noise and
fixed features. Drift scores every step of the last two 40-step cycles. Switch
scores every step from the change at step 300 to the end, so this measures
recovery as well as late accuracy. Exact probes use the analytic per-example
gradient of squared error and its sample variance divided by batch size.
All arms use the same minibatch gradient reduction.

The four factorial arms use matched betas of 0.95. The original benchmark arms
retain beta2 of 0.999 and the task's original beta1, gate strength and alpha.
Rates and per-seed losses are in the adjacent JSON files. The moving-task grid
was widened after several development optima reached 0.1 in the first sweep.
These are exploratory CPU studies run with PyTorch 2.15.0+cpu. Results measure statistical efficiency at
fixed steps and exclude the practical cost of computing probes on a neural net.

Centering the gated update beat the original optimizer on 7/8 sparse seeds.
On dense targets the original and centered gated means differed by 0.59, with
the original lower. Fresh estimates accounted for a bigger improvement under
drift than changing the denominator alone. After the abrupt switch the original
optimizer with a fresh gate achieved the lowest mean.

## Batch size at a fixed checkpoint

Eight fitted checkpoints per batch size, 300 observations each at fixed
parameters, then 4,096 independent next gradients per checkpoint. All batch
sizes share the same standardized noise. The oracle uses the true diagonal
covariance of the batch mean. The frozen estimate uses momentum and fixes the
denominator. The live arms let the real optimizer update its moments on each
next draw. The table gives the covariance trace across those draws.

| Batch | Oracle | Frozen centered | Live centered | Live centered + gate |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 4.002 | 0.0109 | 0.0264 | 0.0193 |
| 16 | 4.002 | 0.0109 | 0.0756 | 0.0682 |
| 64 | 4.002 | 0.0109 | 0.2734 | 0.2645 |
| 256 | 4.002 | 0.0109 | 1.0662 | 1.0495 |

The frozen mean-step norm rose from 4.05 to 32.63, close to the predicted
eightfold rise. The live ungated trace rose about 40-fold. With the fitted
denominator held fixed, incoming noise is attenuated by the momentum factor.
When it updates on the same observation, a fluctuating denominator also
rescales the accumulated mean. A frozen batch sensor misses this source of
variation. The experiment measures one update at fixed parameters.

## Rotating the noise independently of the signal

A rank-one target in a 6-by-6 quadratic stays fixed while both factors of the
gradient noise rotate. Each factor has standard-deviation multipliers 2 along
the selected axis and 0.3 orthogonal to it. Curvature is the identity.
Four development seeds select one of four rates for each angle and method.
Entries are the final 50-step mean loss over eight further seeds, 400 steps each.

| Noise angle from target | Coordinate gate | Raw-Gram basis | Centered basis |
| ---: | ---: | ---: | ---: |
| 0° | 0.2180 | 0.2096 | 0.2030 |
| 45° | **0.0543** | 0.0970 | 0.0830 |
| 90° | 0.00946 | 0.01123 | **0.00291** |

At 45°, centering improved squared alignment of the leading row axis with the
true noise axis at step 40 from 0.953 to 0.996. The coordinate gate still
achieved the lowest loss. Better estimation of noise directions and better
optimization can come apart.

## Reproduction

From the repo root with the package and development dependencies installed:

```bash
for task in sparse dense drift switch; do
    python benchmark_whitening.py "$task" --output "benchmarks/whitening/$task.json"
done
for task in batch basis; do
    python benchmark_whitening_geometry.py "$task" --output "benchmarks/whitening/$task.json"
done
```

The regression files retain the learning-rate grid, development means, selected
rate and all evaluation losses. The geometry files retain the measurements by
seed; the basis file includes every tested rate. No accelerator is required.
