# Further analyses: `results/runs`

## Significance: is the cochlea advantage real?

Same test clips, same noise, same seeds. The difference is the first encoding's accuracy minus the second's, in percentage points: the mean of 3 seeds x 5 noise types, with a 95% bootstrap interval over the 1,655 test clips. McNemar's exact test runs on each seed x noise pair; 'k of n' counts the significant pairs after Holm correction (alpha 0.05).

| comparison | model | SNR | difference (points) | 95% CI | bootstrap p | McNemar significant |
|---|---|---|---|---|---|---|
| cochlea - mel + Poisson | shallow | clean | +2.6 | [+1.1, +4.2] | 0.001 | 3 of 3 (3 for cochlea) |
| cochlea - mel + Poisson | shallow | 20 dB | +4.7 | [+3.2, +6.2] | < 0.001 | 12 of 15 (12 for cochlea) |
| cochlea - mel + Poisson | shallow | 10 dB | +3.0 | [+1.2, +4.7] | 0.001 | 6 of 15 (5 for cochlea, 1 for mel + Poisson) |
| cochlea - mel + Poisson | shallow | 5 dB | +0.4 | [-1.4, +2.2] | 0.682 | 10 of 15 (4 for cochlea, 6 for mel + Poisson) |
| cochlea - mel + Poisson | shallow | 0 dB | -3.3 | [-4.9, -1.7] | < 0.001 | 11 of 15 (3 for cochlea, 8 for mel + Poisson) |
| cochlea - mel + Poisson | medium | clean | +0.4 | [-1.0, +2.0] | 0.546 | 0 of 3 (-) |
| cochlea - mel + Poisson | medium | 20 dB | +3.2 | [+1.8, +4.5] | < 0.001 | 6 of 15 (6 for cochlea) |
| cochlea - mel + Poisson | medium | 10 dB | +1.9 | [+0.2, +3.6] | 0.029 | 6 of 15 (4 for cochlea, 2 for mel + Poisson) |
| cochlea - mel + Poisson | medium | 5 dB | -0.8 | [-2.6, +1.1] | 0.429 | 12 of 15 (4 for cochlea, 8 for mel + Poisson) |
| cochlea - mel + Poisson | medium | 0 dB | -3.5 | [-5.3, -1.6] | < 0.001 | 13 of 15 (4 for cochlea, 9 for mel + Poisson) |
| cochlea - mel + Poisson | deep | clean | +1.5 | [-0.0, +3.0] | 0.056 | 1 of 3 (1 for cochlea) |
| cochlea - mel + Poisson | deep | 20 dB | +0.8 | [-0.6, +2.3] | 0.247 | 2 of 15 (2 for cochlea) |
| cochlea - mel + Poisson | deep | 10 dB | -1.7 | [-3.4, +0.0] | 0.056 | 7 of 15 (2 for cochlea, 5 for mel + Poisson) |
| cochlea - mel + Poisson | deep | 5 dB | -4.1 | [-5.9, -2.3] | < 0.001 | 9 of 15 (1 for cochlea, 8 for mel + Poisson) |
| cochlea - mel + Poisson | deep | 0 dB | -6.7 | [-8.3, -5.0] | < 0.001 | 12 of 15 (2 for cochlea, 10 for mel + Poisson) |

## Fresh noise: never used for any design decision

Test clips mixed with the dataset's unused sixth recording (a cat meowing) and with speech babble (6 talkers saying other Speech Commands words). Trained on clean audio. Mean +- s.d. over seeds.

**A cat meowing**

| model | input | 20 dB | 10 dB | 5 dB | 0 dB |
|---|---|---|---|---|---|
| shallow | cochlea | 82.1 +- 0.4 | 70.9 +- 0.1 | 59.6 +- 2.9 | 43.8 +- 4.7 |
| shallow | mel + Poisson | 80.1 +- 1.5 | 67.7 +- 1.6 | 60.6 +- 2.0 | 50.0 +- 1.7 |
| medium | cochlea | 82.3 +- 0.6 | 68.7 +- 0.8 | 56.9 +- 0.4 | 42.0 +- 0.6 |
| medium | mel + Poisson | 80.3 +- 2.1 | 70.5 +- 1.9 | 63.1 +- 2.6 | 52.7 +- 1.4 |
| deep | cochlea | 78.8 +- 1.5 | 65.2 +- 2.5 | 54.5 +- 1.1 | 40.3 +- 0.4 |
| deep | mel + Poisson | 79.5 +- 0.2 | 69.5 +- 0.5 | 62.8 +- 0.8 | 53.6 +- 1.5 |
| cnn | log-mel | 97.8 +- 0.2 | 95.5 +- 0.9 | 92.7 +- 2.2 | 85.9 +- 4.5 |
| lstm | log-mel | 95.3 +- 0.4 | 92.4 +- 0.6 | 88.8 +- 0.5 | 82.1 +- 1.1 |

Significance in a cat meowing (same tests as above):

| comparison | model | SNR | difference (points) | 95% CI | bootstrap p | McNemar significant |
|---|---|---|---|---|---|---|
| cochlea - mel + Poisson | shallow | 20 dB | +2.0 | [+0.3, +3.6] | 0.021 | 1 of 3 (1 for cochlea) |
| cochlea - mel + Poisson | shallow | 10 dB | +3.2 | [+1.3, +5.2] | < 0.001 | 2 of 3 (2 for cochlea) |
| cochlea - mel + Poisson | shallow | 5 dB | -0.9 | [-3.0, +1.0] | 0.345 | 0 of 3 (-) |
| cochlea - mel + Poisson | shallow | 0 dB | -6.2 | [-8.2, -4.3] | < 0.001 | 3 of 3 (3 for mel + Poisson) |
| cochlea - mel + Poisson | medium | 20 dB | +2.0 | [+0.4, +3.7] | 0.015 | 1 of 3 (1 for cochlea) |
| cochlea - mel + Poisson | medium | 10 dB | -1.8 | [-3.8, +0.1] | 0.070 | 1 of 3 (1 for mel + Poisson) |
| cochlea - mel + Poisson | medium | 5 dB | -6.2 | [-8.4, -4.0] | < 0.001 | 3 of 3 (3 for mel + Poisson) |
| cochlea - mel + Poisson | medium | 0 dB | -10.7 | [-13.1, -8.4] | < 0.001 | 3 of 3 (3 for mel + Poisson) |
| cochlea - mel + Poisson | deep | 20 dB | -0.8 | [-2.5, +0.9] | 0.371 | 0 of 3 (-) |
| cochlea - mel + Poisson | deep | 10 dB | -4.3 | [-6.2, -2.4] | < 0.001 | 2 of 3 (2 for mel + Poisson) |
| cochlea - mel + Poisson | deep | 5 dB | -8.4 | [-10.4, -6.3] | < 0.001 | 3 of 3 (3 for mel + Poisson) |
| cochlea - mel + Poisson | deep | 0 dB | -13.4 | [-15.6, -11.1] | < 0.001 | 3 of 3 (3 for mel + Poisson) |

**Speech babble**

| model | input | 20 dB | 10 dB | 5 dB | 0 dB |
|---|---|---|---|---|---|
| shallow | cochlea | 77.2 +- 1.1 | 60.6 +- 0.5 | 50.9 +- 1.6 | 42.3 +- 0.9 |
| shallow | mel + Poisson | 78.9 +- 1.8 | 70.2 +- 1.7 | 61.7 +- 1.5 | 50.0 +- 1.5 |
| medium | cochlea | 77.7 +- 1.0 | 62.3 +- 1.3 | 51.1 +- 0.2 | 42.7 +- 1.1 |
| medium | mel + Poisson | 79.5 +- 1.7 | 71.6 +- 0.9 | 61.6 +- 0.4 | 50.9 +- 0.6 |
| deep | cochlea | 75.7 +- 0.9 | 60.2 +- 1.6 | 50.0 +- 0.5 | 41.8 +- 1.6 |
| deep | mel + Poisson | 78.6 +- 0.7 | 71.5 +- 0.2 | 61.9 +- 1.1 | 49.3 +- 0.4 |
| cnn | log-mel | 97.6 +- 0.2 | 93.9 +- 0.6 | 85.7 +- 0.3 | 69.9 +- 1.4 |
| lstm | log-mel | 95.1 +- 0.2 | 90.9 +- 0.3 | 82.7 +- 1.0 | 67.7 +- 1.4 |

Significance in speech babble (same tests as above):

| comparison | model | SNR | difference (points) | 95% CI | bootstrap p | McNemar significant |
|---|---|---|---|---|---|---|
| cochlea - mel + Poisson | shallow | 20 dB | -1.6 | [-3.5, +0.3] | 0.087 | 0 of 3 (-) |
| cochlea - mel + Poisson | shallow | 10 dB | -9.6 | [-11.8, -7.4] | < 0.001 | 3 of 3 (3 for mel + Poisson) |
| cochlea - mel + Poisson | shallow | 5 dB | -10.8 | [-13.2, -8.4] | < 0.001 | 3 of 3 (3 for mel + Poisson) |
| cochlea - mel + Poisson | shallow | 0 dB | -7.7 | [-10.3, -5.1] | < 0.001 | 3 of 3 (3 for mel + Poisson) |
| cochlea - mel + Poisson | medium | 20 dB | -1.8 | [-3.7, +0.1] | 0.070 | 0 of 3 (-) |
| cochlea - mel + Poisson | medium | 10 dB | -9.2 | [-11.5, -7.0] | < 0.001 | 3 of 3 (3 for mel + Poisson) |
| cochlea - mel + Poisson | medium | 5 dB | -10.4 | [-12.8, -8.0] | < 0.001 | 3 of 3 (3 for mel + Poisson) |
| cochlea - mel + Poisson | medium | 0 dB | -8.3 | [-10.9, -5.7] | < 0.001 | 3 of 3 (3 for mel + Poisson) |
| cochlea - mel + Poisson | deep | 20 dB | -2.9 | [-4.8, -0.9] | 0.003 | 1 of 3 (1 for mel + Poisson) |
| cochlea - mel + Poisson | deep | 10 dB | -11.3 | [-13.5, -9.1] | < 0.001 | 3 of 3 (3 for mel + Poisson) |
| cochlea - mel + Poisson | deep | 5 dB | -11.9 | [-14.4, -9.5] | < 0.001 | 3 of 3 (3 for mel + Poisson) |
| cochlea - mel + Poisson | deep | 0 dB | -7.5 | [-10.2, -4.8] | < 0.001 | 3 of 3 (3 for mel + Poisson) |

## Energy per inference (estimate)

Synaptic events (SynOps) cost one accumulate, about 0.9 pJ, and each neuron's membrane update per step one multiply-accumulate, about 4.6 pJ. The non-spiking models pay 4.6 pJ per MAC. Figures are for 32-bit float arithmetic at 45 nm (Horowitz, ISSCC 2014), on event-driven hardware for the SNNs. Memory traffic and the shared front end (filterbank or mel spectrogram) are not counted, so read the ratios, not the absolute values.

| model | input | operations (clean / 0 dB) | energy clean | energy 0 dB | vs CNN (0 dB) |
|---|---|---|---|---|---|
| shallow | cochlea | 334k / 149k SynOps + 13.2k updates | 361 nJ | 195 nJ | 226x less |
| shallow | mel + Poisson | 289k / 278k SynOps + 13.2k updates | 321 nJ | 311 nJ | 142x less |
| medium | cochlea | 454k / 148k SynOps + 13.0k updates | 468 nJ | 193 nJ | 229x less |
| medium | cochlea, fixed threshold | 282k / 929k SynOps + 13.0k updates | 313 nJ | 896 nJ | 49x less |
| medium | gammatone + Poisson | 431k / 769k SynOps + 13.0k updates | 448 nJ | 752 nJ | 59x less |
| medium | mel + Poisson | 436k / 546k SynOps + 13.0k updates | 452 nJ | 551 nJ | 80x less |
| medium | mel + adaptive | 438k / 120k SynOps + 13.0k updates | 454 nJ | 167 nJ | 264x less |
| deep | cochlea | 560k / 236k SynOps + 19.4k updates | 594 nJ | 301 nJ | 147x less |
| deep | mel + Poisson | 546k / 629k SynOps + 19.4k updates | 581 nJ | 656 nJ | 67x less |
| cnn | log-mel | 9.6M MACs | 44,175 nJ | 44,175 nJ | - |
| lstm | log-mel | 14.7M MACs | 67,832 nJ | 67,832 nJ | - |

**The front end is not in this table.** Computed digitally, the mel spectrogram costs about 0.6M MACs (2,827 nJ) per clip, for the mel SNNs and the non-spiking baselines alike. A gammatone bank built from 4 biquads per channel costs about 11.8M MACs (54,170 nJ), more than the whole CNN (9.6M). With a digital front end, the cochlea path saves energy only inside the network. An end-to-end saving needs an analog or event-driven front end, such as a silicon cochlea (Chan, Liu & van Schaik 2007). This project's FFT convolution is for training speed, not an efficient implementation.

![energy](analysis/energy.png)

## Errors at 0 dB

Per-word accuracy at 0 dB (mean of the 5 standard noise types and all seeds); the full confusion matrices are in the figure.

| model | input | yes | no | up | down | most common mistake |
|---|---|---|---|---|---|---|
| shallow | cochlea | 26% | 32% | 87% | 28% | 'down' heard as 'up' (50%) |
| shallow | mel + Poisson | 69% | 20% | 84% | 13% | 'down' heard as 'up' (56%) |
| medium | cochlea | 24% | 42% | 88% | 21% | 'yes' heard as 'no' (47%) |
| medium | mel + Poisson | 81% | 25% | 72% | 10% | 'down' heard as 'up' (46%) |
| deep | cochlea | 21% | 41% | 91% | 9% | 'no' heard as 'up' (53%) |
| deep | mel + Poisson | 73% | 25% | 79% | 10% | 'down' heard as 'up' (48%) |

![confusions](analysis/confusions_0dB.png)
