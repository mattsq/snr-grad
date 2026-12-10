# Stopping on the gate's activity

5 seeds, 3 learning rates per optimizer, 6000 steps, evaluation every 50. Regret: test loss at the stop divided by the run's best test loss, minus one (lower is better). Steps used: the stop as a fraction of the run.

## All runs

| Rule | mean regret | median regret | worst regret | steps used |
|---|---|---|---|---|
| train patience 10 | 1.264 | 1.095 | 4.374 | 0.98 |
| train patience 20 | 1.270 | 1.110 | 4.374 | 0.99 |
| validation patience 10 | 0.145 | 0.053 | 1.041 | 0.31 |
| mean gate drop 0.5 | 0.236 | 0.142 | 1.300 | 0.07 |
| mean gate drop 0.25 | 0.556 | 0.256 | 2.914 | 0.33 |
| active fraction drop 0.5 | 0.251 | 0.069 | 2.042 | 0.06 |
| active fraction drop 0.25 | 0.217 | 0.128 | 1.099 | 0.09 |
| aggregate SNR drop 0.25 | 0.321 | 0.169 | 1.356 | 0.15 |
| aggregate SNR drop 0.1 | 0.925 | 0.615 | 3.045 | 0.66 |
| never (run to the end) | 1.258 | 1.095 | 4.374 | 1.00 |

## Mean regret by optimizer and task

| Rule | SNRAdamW, noisy_labels | SNRAdamW, noisy_labels_small | SNRAdamW, teacher_mlp | SNRMuon column, noisy_labels | SNRMuon column, noisy_labels_small | SNRMuon column, teacher_mlp |
|---|---|---|---|---|---|---|
| train patience 10 | 1.499 | 2.161 | 0.598 | 0.443 | 2.415 | 0.471 |
| train patience 20 | 1.499 | 2.161 | 0.634 | 0.443 | 2.415 | 0.471 |
| validation patience 10 | 0.082 | 0.456 | 0.132 | 0.011 | 0.132 | 0.056 |
| mean gate drop 0.5 | 0.061 | 0.306 | 0.412 | 0.067 | 0.058 | 0.511 |
| mean gate drop 0.25 | 1.499 | 0.945 | 0.336 | 0.028 | 0.226 | 0.303 |
| active fraction drop 0.5 | 0.029 | 0.196 | 0.445 | 0.094 | 0.037 | 0.703 |
| active fraction drop 0.25 | 0.056 | 0.312 | 0.325 | 0.064 | 0.071 | 0.477 |
| aggregate SNR drop 0.25 | 0.539 | 0.530 | 0.308 | 0.038 | 0.139 | 0.370 |
| aggregate SNR drop 0.1 | 1.499 | 2.161 | 0.317 | 0.444 | 0.881 | 0.252 |
| never (run to the end) | 1.499 | 2.161 | 0.563 | 0.443 | 2.415 | 0.471 |
| *overfitting by the end* | 1.499 | 2.161 | 0.563 | 0.443 | 2.415 | 0.471 |
| *median best step* | 500 | 150 | 1400 | 2000 | 400 | 2400 |

## Do the signals fall as test loss rises?

Median Spearman correlation, after each run's best test loss, between the signal and the test loss (negative: the signal falls while test loss rises).

- mean_gate: -0.20 over 85 runs
- active: 0.86 over 85 runs
- snr: -0.07 over 85 runs
