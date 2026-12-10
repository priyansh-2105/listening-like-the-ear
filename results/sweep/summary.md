# Encoder sweep: Model `medium`, `cochlea` encoding

Trained on clean audio (30 epochs, seed 0). Each setting is scored on the **validation** set: validation clips mixed with the validation part of every noise recording. Score = mean accuracy over clean, 20, 10, 5 and 0 dB, each averaged over the 5 noise types. The test set was not used to choose anything.

## Search (validation accuracy, %)

| rank | setting | clean | 20 dB | 10 dB | 5 dB | 0 dB | score | input spikes clean -> 0 dB |
|---|---|---|---|---|---|---|---|---|
| 1 | delta 10, range 30 **(best)** | 93.9 | 92.9 | 88.7 | 82.2 | 69.1 | **85.4** | 483 -> 261 |
| 2 | delta 6, range 30 | 93.2 | 92.7 | 86.9 | 77.7 | 64.7 | 83.0 | 505 -> 581 |
| 3 | delta 14, range 30 | 93.2 | 91.3 | 83.6 | 71.6 | 55.2 | 79.0 | 459 -> 131 |
| 4 | delta 6, range 40 | 91.7 | 90.1 | 80.7 | 71.6 | 57.7 | 78.4 | 755 -> 618 |
| 5 | delta 10, range 40 | 92.4 | 89.8 | 78.9 | 67.9 | 51.7 | 76.1 | 696 -> 272 |
| 6 | delta 14, range 40 | 92.4 | 86.1 | 72.0 | 59.4 | 41.6 | 70.3 | 639 -> 135 |
| 7 | delta 14, range 0 | 90.5 | 81.3 | 67.4 | 54.8 | 39.6 | 66.7 | 822 -> 135 |
| 8 | delta 10, range 0 (current default) | 88.5 | 80.0 | 62.9 | 53.0 | 42.1 | 65.3 | 983 -> 273 |
| 9 | delta 6, range 0 | 84.0 | 75.7 | 63.0 | 53.7 | 42.8 | 63.8 | 1,217 -> 619 |
| ref | mel + Poisson (not tuned) | 87.7 | 79.6 | 66.0 | 55.3 | 45.2 | 66.8 | 991 -> 1,335 |

Best on validation: **delta 10, range 30**. To confirm it on the test set, run the same sweep command again with `--confirm` added.

## Confirmation (test set, seeds 0, 1, 2)

The best setting retrained with the main grid's seeds and evaluated once on the test set, next to the main grid's runs of the same model. Mean +- s.d. over seeds.

| encoding | clean | 20 dB | 10 dB | 5 dB | 0 dB | total spikes clean -> 0 dB |
|---|---|---|---|---|---|---|
| cochlea, tuned (delta 10, range 30) | 91.9 +- 0.6 | 91.9 +- 0.4 | 89.1 +- 0.2 | 82.9 +- 1.0 | 70.0 +- 1.7 | 1,536 -> 798 |
| cochlea, default settings | 86.4 +- 1.1 | 80.7 +- 1.6 | 66.6 +- 1.2 | 55.9 +- 0.8 | 44.0 +- 0.9 | 2,220 -> 784 |
| mel + Poisson (default) | 85.9 +- 0.8 | 77.5 +- 2.4 | 64.7 +- 2.7 | 56.7 +- 2.9 | 47.5 +- 2.3 | 1,967 -> 2,323 |

Only the tuned row had a tuning step; the other rows use default settings (tune another encoding the same way with `sweep.py --encoding ...`).
