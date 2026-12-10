# Results summary

Mean +- s.d. over seeds; every noisy column is the mean of the 5 noise types.

## Test accuracy (%) - clean training

| model | input | seeds | clean | 20 dB | 10 dB | 5 dB | 0 dB | drop clean -> worst |
|---|---|---|---|---|---|---|---|---|
| cnn | mel | 3 | 98.6 +- 0.1 | 97.6 +- 0.1 | 95.4 +- 0.8 | 92.4 +- 1.9 | 85.0 +- 4.1 | 13.7 |
| deep | cochlea | 3 | 85.6 +- 0.7 | 76.1 +- 1.2 | 61.8 +- 0.8 | 51.6 +- 1.2 | 40.7 +- 1.5 | 44.9 |
| deep | mel | 3 | 84.1 +- 1.2 | 75.2 +- 1.0 | 63.5 +- 1.3 | 55.7 +- 1.6 | 47.3 +- 1.7 | 36.8 |
| lstm | mel | 3 | 97.1 +- 0.2 | 95.1 +- 0.3 | 91.5 +- 0.6 | 86.9 +- 1.0 | 77.8 +- 2.3 | 19.3 |
| medium | cochlea | 3 | 86.4 +- 1.1 | 80.7 +- 1.6 | 66.6 +- 1.2 | 55.9 +- 0.8 | 44.0 +- 0.9 | 42.3 |
| medium | cochlea_fixed | 3 | 90.8 +- 0.4 | 89.4 +- 0.5 | 52.2 +- 0.7 | 38.5 +- 1.3 | 26.9 +- 1.6 | 63.9 |
| medium | gammatone_rate | 3 | 85.3 +- 1.4 | 72.5 +- 1.7 | 56.2 +- 1.5 | 45.9 +- 0.9 | 37.2 +- 1.1 | 48.1 |
| medium | mel | 3 | 85.9 +- 0.8 | 77.5 +- 2.4 | 64.7 +- 2.7 | 56.7 +- 2.9 | 47.5 +- 2.3 | 38.4 |
| medium | mel_adaptive | 3 | 85.9 +- 0.3 | 80.1 +- 1.0 | 66.1 +- 2.0 | 55.8 +- 2.0 | 44.9 +- 2.9 | 41.0 |
| shallow | cochlea | 3 | 87.1 +- 0.1 | 80.5 +- 1.4 | 66.9 +- 1.1 | 56.1 +- 0.9 | 43.7 +- 1.7 | 43.4 |
| shallow | mel | 3 | 84.5 +- 0.3 | 75.8 +- 1.9 | 63.9 +- 1.8 | 55.8 +- 1.7 | 47.0 +- 1.5 | 37.5 |

## Spikes and efficiency - clean training

| model | input | SNR | input spikes | network spikes | total | acc per 1k spikes | SynOps |
|---|---|---|---|---|---|---|---|
| deep | cochlea | clean | 1,010 | 1,614 | 2,624 | 0.326 | 560,429 |
| deep | cochlea | 20 dB | 596 | 1,278 | 1,874 | 0.406 | 393,971 |
| deep | cochlea | 10 dB | 432 | 1,090 | 1,521 | 0.406 | 319,079 |
| deep | cochlea | 5 dB | 348 | 979 | 1,327 | 0.389 | 278,731 |
| deep | cochlea | 0 dB | 268 | 843 | 1,111 | 0.366 | 235,626 |
| deep | mel | clean | 988 | 1,383 | 2,371 | 0.355 | 546,388 |
| deep | mel | 20 dB | 1,091 | 1,310 | 2,401 | 0.317 | 568,924 |
| deep | mel | 10 dB | 1,169 | 1,261 | 2,429 | 0.268 | 586,008 |
| deep | mel | 5 dB | 1,239 | 1,231 | 2,470 | 0.233 | 603,803 |
| deep | mel | 0 dB | 1,336 | 1,198 | 2,534 | 0.194 | 629,274 |
| medium | cochlea | clean | 1,010 | 1,209 | 2,220 | 0.389 | 453,628 |
| medium | cochlea | 20 dB | 596 | 873 | 1,468 | 0.550 | 290,101 |
| medium | cochlea | 10 dB | 432 | 704 | 1,136 | 0.586 | 220,272 |
| medium | cochlea | 5 dB | 348 | 614 | 962 | 0.582 | 184,116 |
| medium | cochlea | 0 dB | 268 | 516 | 784 | 0.565 | 148,146 |
| medium | cochlea_fixed | clean | 534 | 933 | 1,467 | 0.620 | 281,507 |
| medium | cochlea_fixed | 20 dB | 563 | 943 | 1,506 | 0.595 | 291,722 |
| medium | cochlea_fixed | 10 dB | 1,173 | 1,481 | 2,654 | 0.239 | 538,739 |
| medium | cochlea_fixed | 5 dB | 1,900 | 1,245 | 3,146 | 0.136 | 734,818 |
| medium | cochlea_fixed | 0 dB | 2,592 | 1,058 | 3,650 | 0.076 | 929,373 |
| medium | gammatone_rate | clean | 1,004 | 906 | 1,909 | 0.447 | 431,035 |
| medium | gammatone_rate | 20 dB | 1,521 | 990 | 2,511 | 0.291 | 603,482 |
| medium | gammatone_rate | 10 dB | 1,765 | 981 | 2,747 | 0.209 | 678,687 |
| medium | gammatone_rate | 5 dB | 1,896 | 994 | 2,889 | 0.164 | 721,131 |
| medium | gammatone_rate | 0 dB | 2,031 | 1,031 | 3,062 | 0.125 | 768,596 |
| medium | mel | clean | 988 | 979 | 1,967 | 0.438 | 435,675 |
| medium | mel | 20 dB | 1,091 | 976 | 2,067 | 0.381 | 468,596 |
| medium | mel | 10 dB | 1,169 | 969 | 2,137 | 0.313 | 491,733 |
| medium | mel | 5 dB | 1,239 | 971 | 2,211 | 0.268 | 513,895 |
| medium | mel | 0 dB | 1,336 | 987 | 2,323 | 0.217 | 545,760 |
| medium | mel_adaptive | clean | 985 | 1,147 | 2,132 | 0.403 | 437,982 |
| medium | mel_adaptive | 20 dB | 522 | 866 | 1,388 | 0.578 | 264,060 |
| medium | mel_adaptive | 10 dB | 354 | 694 | 1,048 | 0.630 | 192,119 |
| medium | mel_adaptive | 5 dB | 271 | 599 | 870 | 0.643 | 155,443 |
| medium | mel_adaptive | 0 dB | 191 | 498 | 690 | 0.654 | 119,652 |
| shallow | cochlea | clean | 1,010 | 1,551 | 2,561 | 0.340 | 334,013 |
| shallow | cochlea | 20 dB | 596 | 1,292 | 1,888 | 0.427 | 246,798 |
| shallow | cochlea | 10 dB | 432 | 1,104 | 1,536 | 0.436 | 201,012 |
| shallow | cochlea | 5 dB | 348 | 990 | 1,339 | 0.421 | 175,311 |
| shallow | cochlea | 0 dB | 268 | 872 | 1,140 | 0.385 | 149,421 |
| shallow | mel | clean | 988 | 1,229 | 2,217 | 0.381 | 288,722 |
| shallow | mel | 20 dB | 1,091 | 1,079 | 2,170 | 0.351 | 282,099 |
| shallow | mel | 10 dB | 1,169 | 958 | 2,127 | 0.304 | 276,129 |
| shallow | mel | 5 dB | 1,239 | 878 | 2,118 | 0.268 | 274,573 |
| shallow | mel | 0 dB | 1,336 | 810 | 2,146 | 0.224 | 277,963 |

## Model size

| model | parameters | MACs per clip (non-spiking only) |
|---|---|---|
| cnn | 60,660 | 9,603,328 |
| deep | 68,744 | - (see SynOps) |
| lstm | 150,020 | 14,746,112 |
| medium | 35,720 | - (see SynOps) |
| shallow | 21,256 | - (see SynOps) |
