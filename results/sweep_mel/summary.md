# Encoder sweep: Model `medium`, `mel` encoding

Trained on clean audio (30 epochs, seed 0). Each setting is scored on the **validation** set: validation clips mixed with the validation part of every noise recording. Score = mean accuracy over clean, 20, 10, 5 and 0 dB, each averaged over the 5 noise types. The test set was not used to choose anything.

## Search (validation accuracy, %)

| rank | setting | clean | 20 dB | 10 dB | 5 dB | 0 dB | score | input spikes clean -> 0 dB |
|---|---|---|---|---|---|---|---|---|
| 1 | rate_gain 1, top 30 **(best)** | 92.2 | 92.1 | 74.4 | 54.6 | 36.4 | **69.9** | 195 -> 723 |
| 2 | rate_gain 0.75, top 30 | 91.4 | 90.7 | 72.9 | 51.5 | 36.7 | 68.6 | 146 -> 542 |
| 3 | rate_gain 1, top 80 (current default) | 87.7 | 79.6 | 66.0 | 55.3 | 45.2 | 66.8 | 991 -> 1,335 |
| 4 | rate_gain 0.5, top 30 | 88.2 | 87.5 | 66.8 | 46.4 | 35.5 | 64.9 | 98 -> 362 |
| 5 | rate_gain 1, top 40 | 92.9 | 87.5 | 60.6 | 42.8 | 31.5 | 63.1 | 312 -> 1,238 |
| 6 | rate_gain 0.75, top 80 | 82.8 | 74.0 | 59.9 | 51.0 | 41.2 | 61.8 | 743 -> 1,001 |
| 7 | rate_gain 0.75, top 40 | 91.8 | 85.5 | 57.4 | 41.0 | 30.1 | 61.2 | 234 -> 929 |
| 8 | rate_gain 0.5, top 40 | 89.4 | 80.9 | 56.1 | 41.9 | 33.4 | 60.3 | 156 -> 619 |
| 9 | rate_gain 0.5, top 80 | 80.5 | 66.1 | 51.4 | 43.8 | 36.4 | 55.6 | 496 -> 667 |

Best on validation: **rate_gain 1, top 30**. To confirm it on the test set, run the same sweep command again with `--confirm` added.

## Confirmation (test set, seeds 0, 1, 2)

The best setting retrained with the main grid's seeds and evaluated once on the test set, next to the main grid's runs of the same model. Mean +- s.d. over seeds.

| encoding | clean | 20 dB | 10 dB | 5 dB | 0 dB | total spikes clean -> 0 dB |
|---|---|---|---|---|---|---|
| mel, tuned (rate_gain 1, top 30) | 92.2 +- 0.6 | 91.4 +- 0.1 | 73.1 +- 1.2 | 53.8 +- 0.8 | 36.9 +- 1.6 | 1,111 -> 2,439 |
| cochlea, default settings | 86.4 +- 1.1 | 80.7 +- 1.6 | 66.6 +- 1.2 | 55.9 +- 0.8 | 44.0 +- 0.9 | 2,220 -> 784 |
| mel + Poisson (default) | 85.9 +- 0.8 | 77.5 +- 2.4 | 64.7 +- 2.7 | 56.7 +- 2.9 | 47.5 +- 2.3 | 1,967 -> 2,323 |

Only the tuned row had a tuning step; the other rows use default settings (tune another encoding the same way with `sweep.py --encoding ...`).
