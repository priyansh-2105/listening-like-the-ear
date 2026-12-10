# Results summary

Mean +- s.d. over seeds; every noisy column is the mean of the 5 noise types.

## Test accuracy (%) - clean training

| model | input | seeds | clean | 20 dB | 10 dB | 5 dB | 0 dB | drop clean -> worst |
|---|---|---|---|---|---|---|---|---|
| cnn | mel | 3 | 98.6 +- 0.1 | 97.6 +- 0.1 | 95.4 +- 0.8 | 92.4 +- 1.9 | 85.0 +- 4.1 | 13.7 |
| deep | cochlea | 3 | 90.9 +- 0.3 | 90.5 +- 0.3 | 87.2 +- 1.1 | 79.5 +- 2.6 | 67.0 +- 4.0 | 23.8 |
| deep | mel | 3 | 91.1 +- 1.1 | 90.4 +- 0.5 | 70.5 +- 3.1 | 51.9 +- 1.9 | 35.5 +- 0.3 | 55.5 |
| lstm | mel | 3 | 97.1 +- 0.2 | 95.1 +- 0.3 | 91.5 +- 0.6 | 86.9 +- 1.0 | 77.8 +- 2.3 | 19.3 |
| medium | cochlea | 3 | 91.9 +- 0.6 | 91.9 +- 0.4 | 89.1 +- 0.2 | 82.9 +- 1.0 | 70.0 +- 1.7 | 21.8 |
| medium | mel | 3 | 92.2 +- 0.6 | 91.4 +- 0.1 | 73.1 +- 1.2 | 53.8 +- 0.8 | 36.9 +- 1.6 | 55.4 |
| medium | mel_adaptive | 3 | 90.7 +- 0.8 | 90.7 +- 0.5 | 88.0 +- 0.5 | 81.4 +- 0.9 | 67.9 +- 1.0 | 22.8 |
| shallow | cochlea | 3 | 92.1 +- 0.6 | 91.8 +- 0.3 | 88.5 +- 0.2 | 82.3 +- 0.8 | 70.0 +- 1.0 | 22.1 |
| shallow | mel | 3 | 91.1 +- 0.3 | 90.6 +- 0.5 | 72.2 +- 2.8 | 50.3 +- 1.2 | 35.8 +- 1.4 | 55.3 |

## Spikes and efficiency - clean training

| model | input | SNR | input spikes | network spikes | total | acc per 1k spikes | SynOps |
|---|---|---|---|---|---|---|---|
| deep | cochlea | clean | 495 | 1,488 | 1,983 | 0.460 | 388,884 |
| deep | cochlea | 20 dB | 457 | 1,426 | 1,883 | 0.483 | 367,913 |
| deep | cochlea | 10 dB | 385 | 1,245 | 1,629 | 0.540 | 317,649 |
| deep | cochlea | 5 dB | 325 | 1,099 | 1,424 | 0.565 | 277,313 |
| deep | cochlea | 0 dB | 258 | 897 | 1,155 | 0.592 | 226,422 |
| deep | mel | clean | 197 | 1,433 | 1,629 | 0.561 | 291,215 |
| deep | mel | 20 dB | 199 | 1,434 | 1,634 | 0.555 | 292,238 |
| deep | mel | 10 dB | 273 | 1,757 | 2,031 | 0.379 | 368,182 |
| deep | mel | 5 dB | 445 | 1,920 | 2,365 | 0.262 | 437,190 |
| deep | mel | 0 dB | 742 | 2,018 | 2,760 | 0.149 | 524,352 |
| medium | cochlea | clean | 495 | 1,041 | 1,536 | 0.599 | 276,769 |
| medium | cochlea | 20 dB | 457 | 985 | 1,442 | 0.639 | 258,666 |
| medium | cochlea | 10 dB | 385 | 828 | 1,212 | 0.737 | 218,844 |
| medium | cochlea | 5 dB | 325 | 702 | 1,027 | 0.811 | 186,150 |
| medium | cochlea | 0 dB | 258 | 540 | 798 | 0.883 | 146,982 |
| medium | mel | clean | 197 | 914 | 1,111 | 0.830 | 171,669 |
| medium | mel | 20 dB | 199 | 917 | 1,116 | 0.819 | 172,792 |
| medium | mel | 10 dB | 273 | 1,109 | 1,382 | 0.570 | 219,381 |
| medium | mel | 5 dB | 445 | 1,367 | 1,812 | 0.364 | 298,195 |
| medium | mel | 0 dB | 742 | 1,697 | 2,439 | 0.181 | 417,941 |
| medium | mel_adaptive | clean | 465 | 994 | 1,459 | 0.625 | 263,123 |
| medium | mel_adaptive | 20 dB | 427 | 956 | 1,383 | 0.660 | 247,081 |
| medium | mel_adaptive | 10 dB | 337 | 840 | 1,177 | 0.755 | 206,565 |
| medium | mel_adaptive | 5 dB | 266 | 743 | 1,009 | 0.819 | 174,024 |
| medium | mel_adaptive | 0 dB | 191 | 625 | 816 | 0.850 | 137,395 |
| shallow | cochlea | clean | 495 | 1,226 | 1,722 | 0.536 | 225,272 |
| shallow | cochlea | 20 dB | 457 | 1,172 | 1,629 | 0.564 | 213,174 |
| shallow | cochlea | 10 dB | 385 | 995 | 1,380 | 0.644 | 180,620 |
| shallow | cochlea | 5 dB | 325 | 852 | 1,177 | 0.704 | 154,051 |
| shallow | cochlea | 0 dB | 258 | 672 | 930 | 0.761 | 121,779 |
| shallow | mel | clean | 197 | 1,099 | 1,296 | 0.706 | 170,246 |
| shallow | mel | 20 dB | 199 | 1,101 | 1,300 | 0.700 | 170,824 |
| shallow | mel | 10 dB | 273 | 1,214 | 1,487 | 0.509 | 195,181 |
| shallow | mel | 5 dB | 445 | 1,468 | 1,913 | 0.321 | 250,705 |
| shallow | mel | 0 dB | 742 | 1,757 | 2,499 | 0.176 | 326,872 |

## Model size

| model | parameters | MACs per clip (non-spiking only) |
|---|---|---|
| cnn | 60,660 | 9,603,328 |
| deep | 68,744 | - (see SynOps) |
| lstm | 150,020 | 14,746,112 |
| medium | 35,720 | - (see SynOps) |
| shallow | 21,256 | - (see SynOps) |
