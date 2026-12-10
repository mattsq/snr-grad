# Whitening ablations

Figures on this page come from `plot_whitening.py`. See
[Reproduction](#reproduction).

## What centering changes

![Mean step against gradient SNR, and the step at the end of centered warmup](centered_mechanism.png)

Each coordinate receives gradients with a fixed mean and unit-variance Gaussian
noise, and the real `SNRAdamW` takes the steps (betas of 0.95, default gate
settings, lr of 1). Adam divides by the root of the raw second moment, so its
mean step is about SNR / √(1 + SNR²) and stays below 1: 0.71 at an SNR of 1 and
0.995 at 10. The centered denominator divides by the standard deviation alone,
so the mean step tracks the SNR: 1.03 at an SNR of 1 and 10.3 at 10. Both
denominators agree when the noise dominates. The SNR gate suppresses those
low-SNR coordinates for both (0.007 against 0.10 at an SNR of 0.1).

Panel B shows the warmup switch at an SNR of 3. For the first 50 updates the
centered arms use the uncentered denominator and match Adam. At update
51 the ungated centered step rises from 0.95 to 3.1. This is the large step for
a consistent gradient that
[the optimizer guide](../../docs/optimizers.md#centered-adam-and-independent-variance-probes)
warns about.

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

![Denominator by gate interaction, relative to the original optimizer](regression_factorial.png)

The factorial arms, each divided by the original optimizer's mean on the same
task. The gate removes most of the loss on the moving targets with either
denominator. On the sparse target the two factors add: centering lowers the
ratio from 1.18 to 0.91 without a gate and from 0.99 to 0.62 with one. On the
dense target every arm is within 6% of the original.

![Per-seed loss ratios against the original optimizer](regression_paired.png)

Each dot is one evaluation seed divided by the original optimizer on the same
seed, so seed-to-seed difficulty cancels. Large markers are geometric means and
the right-hand column counts seeds below 1. Every exact-probe arm beat the
original on all eight drift seeds. After the switch the same arms won on six to
eight seeds.

![Learning curves at the selected rates](regression_curves.png)

Curves are means over the evaluation seeds at each arm's selected rate, from
`curves.json`. On the sparse target the gated Adam arm reached 26.3 near update
930 and then rose to 29.5 by the scored final step. The centered gated arm
reached 18.2 and stayed near it. On the drifting target the two gated arms
overlap the original for the whole run. After the switch the original drops
fastest at first, and the centered gated arm finishes lowest.

![Development-seed loss against learning rate](regression_lr.png)

Rate selection uses only the development seeds. Circles mark the chosen rate.
On the sparse target the centered gated arm is lowest at every rate tested.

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

Panels A and B of the figure below plot these runs. The frozen mean-step
norm rose from 4.05 to 32.63, close to the predicted eightfold rise. The live ungated trace rose about 40-fold. With the fitted
denominator held fixed, incoming noise is attenuated by the momentum factor.
When it updates on the same observation, a fluctuating denominator also
rescales the accumulated mean. A frozen batch sensor misses this source of
variation. The experiment measures one update at fixed parameters.

## Rotating the noise independently of the signal

A rank-one target in a 6-by-6 quadratic stays fixed while both factors of the
gradient noise rotate. Each factor has standard-deviation multipliers 2 along
the selected axis and 0.3 orthogonal to it. Curvature is the identity.
Four development seeds select one of six rates, from 0.003 to 1, for each angle
and method.
Entries are the final 50-step mean loss over eight further seeds, 400 steps each.

| Noise angle from target | Coordinate gate | Raw-Gram basis | Centered basis |
| ---: | ---: | ---: | ---: |
| 0° | 0.0938 | 0.0931 | 0.0927 |
| 45° | **0.0543** | 0.0970 | 0.0830 |
| 90° | 0.00946 | 0.01123 | **0.00291** |

At 45°, centering improved squared alignment of the leading row axis with the
true noise axis at step 40 from 0.953 to 0.996. The coordinate gate still
achieved the lowest loss. Better estimation of noise directions and better
optimization can come apart.

At 0° all three methods select a rate of 0.3. An earlier grid that stopped at 0.1
selected its largest rate there and reported 0° losses more than twice as high.
The 45° and 90° selections did not change.

![Batch scaling at a fixed checkpoint and rotated gradient noise](geometry.png)

Panels A and B: covariance trace and mean norm of one update by batch size.
Panels C and D: final loss and step-40 alignment by noise angle, at the rate
selected on the development seeds. Dots are single evaluation seeds. In panel D
the raw-Gram basis drops to a squared alignment near 0.95 once the noise axis
leaves the target's axis. The centered basis stays near 0.997 at every angle.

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

Then draw the figures:

```bash
python plot_whitening.py                     # reuses curves.json
python plot_whitening.py --recompute-curves  # also reruns the selected rates
```

The plotting script reads the JSON files and computes nothing for those panels.
`curves.json` holds held-out learning curves at each arm's selected rate. It is
built by rerunning only the selected rates with
`benchmark_whitening.regression(..., record_curves=True)`. The script stops if
rate selection does not match the committed results. Float32 rounding differs
between CPUs, so held-out means can differ slightly. In the last rebuild the
largest change was 0.015%. The mechanism figure runs its own synthetic
gradients in a few seconds.

The regression files retain the learning-rate grid, development means, selected
rate and all evaluation losses. The geometry files retain the measurements by
seed; the basis file includes every tested rate. No accelerator is required.
