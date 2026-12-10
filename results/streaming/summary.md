# Results summary

Mean +- s.d. over seeds; every noisy column is the mean of the 5 noise types.

## Test accuracy (%) - clean training

| model | input | seeds | clean | 20 dB | 10 dB | 5 dB | 0 dB | drop clean -> worst |
|---|---|---|---|---|---|---|---|---|
| medium | cochlea | 3 | 89.8 +- 0.4 | 89.3 +- 0.3 | 82.5 +- 0.6 | 75.0 +- 0.2 | 62.3 +- 0.9 | 27.5 |
| medium | mel | 3 | 88.3 +- 0.6 | 86.9 +- 0.3 | 69.8 +- 0.5 | 56.8 +- 0.1 | 40.1 +- 1.4 | 48.2 |

## Spikes and efficiency - clean training

| model | input | SNR | input spikes | network spikes | total | acc per 1k spikes | SynOps |
|---|---|---|---|---|---|---|---|
| medium | cochlea | clean | 661 | 1,157 | 1,819 | 0.496 | 344,235 |
| medium | cochlea | 20 dB | 561 | 1,029 | 1,590 | 0.564 | 299,162 |
| medium | cochlea | 10 dB | 452 | 873 | 1,326 | 0.626 | 247,874 |
| medium | cochlea | 5 dB | 380 | 755 | 1,135 | 0.665 | 211,958 |
| medium | cochlea | 0 dB | 305 | 600 | 905 | 0.694 | 170,749 |
| medium | mel | clean | 462 | 941 | 1,404 | 0.632 | 263,470 |
| medium | mel | 20 dB | 726 | 1,032 | 1,758 | 0.501 | 354,008 |
| medium | mel | 10 dB | 858 | 1,056 | 1,914 | 0.383 | 397,305 |
| medium | mel | 5 dB | 1,003 | 1,014 | 2,017 | 0.299 | 434,493 |
| medium | mel | 0 dB | 1,205 | 973 | 2,178 | 0.195 | 489,703 |

## Model size

| model | parameters | MACs per clip (non-spiking only) |
|---|---|---|
| medium | 35,720 | - (see SynOps) |
