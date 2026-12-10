# Results summary

Mean +- s.d. over seeds; every noisy column is the mean of the 5 noise types.

## Test accuracy (%) - multi-condition training (p=0.8)

| model | input | seeds | clean | 20 dB | 10 dB | 5 dB | 0 dB | drop clean -> worst |
|---|---|---|---|---|---|---|---|---|
| medium | cochlea | 3 | 91.9 +- 0.3 | 91.8 +- 0.2 | 91.0 +- 0.4 | 88.5 +- 0.7 | 82.3 +- 1.5 | 9.6 |
| medium | mel | 3 | 91.4 +- 0.2 | 90.6 +- 0.2 | 89.4 +- 0.2 | 84.3 +- 1.1 | 72.0 +- 1.9 | 19.4 |

## Spikes and efficiency - multi-condition training (p=0.8)

| model | input | SNR | input spikes | network spikes | total | acc per 1k spikes | SynOps |
|---|---|---|---|---|---|---|---|
| medium | cochlea | clean | 495 | 827 | 1,322 | 0.696 | 258,101 |
| medium | cochlea | 20 dB | 457 | 794 | 1,251 | 0.735 | 242,196 |
| medium | cochlea | 10 dB | 385 | 718 | 1,103 | 0.827 | 210,372 |
| medium | cochlea | 5 dB | 325 | 644 | 969 | 0.916 | 182,666 |
| medium | cochlea | 0 dB | 258 | 531 | 789 | 1.048 | 148,096 |
| medium | mel | clean | 197 | 657 | 853 | 1.072 | 147,326 |
| medium | mel | 20 dB | 199 | 654 | 853 | 1.062 | 147,889 |
| medium | mel | 10 dB | 273 | 636 | 909 | 0.986 | 169,153 |
| medium | mel | 5 dB | 445 | 613 | 1,058 | 0.807 | 221,185 |
| medium | mel | 0 dB | 742 | 558 | 1,300 | 0.565 | 308,660 |

## Model size

| model | parameters | MACs per clip (non-spiking only) |
|---|---|---|
| medium | 35,720 | - (see SynOps) |
