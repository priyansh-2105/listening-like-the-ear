# Further analyses: `results/noise_trained/runs`

## Significance: is the cochlea advantage real?

Same test clips, same noise, same seeds. The difference is the first encoding's accuracy minus the second's, in percentage points: the mean of 3 seeds x 5 noise types, with a 95% bootstrap interval over the 1,655 test clips. McNemar's exact test runs on each seed x noise pair; 'k of n' counts the significant pairs after Holm correction (alpha 0.05).

| comparison | model | SNR | difference (points) | 95% CI | bootstrap p | McNemar significant |
|---|---|---|---|---|---|---|
| cochlea - mel + Poisson | medium | clean | +0.4 | [-0.8, +1.6] | 0.476 | 0 of 3 (-) |
| cochlea - mel + Poisson | medium | 20 dB | +1.1 | [+0.3, +2.0] | 0.008 | 0 of 15 (-) |
| cochlea - mel + Poisson | medium | 10 dB | +1.5 | [+0.7, +2.3] | < 0.001 | 2 of 15 (2 for cochlea) |
| cochlea - mel + Poisson | medium | 5 dB | +4.2 | [+3.4, +5.0] | < 0.001 | 9 of 15 (9 for cochlea) |
| cochlea - mel + Poisson | medium | 0 dB | +10.3 | [+9.2, +11.3] | < 0.001 | 13 of 15 (13 for cochlea) |

## Fresh noise: never used for any design decision

Test clips mixed with the dataset's unused sixth recording (a cat meowing) and with speech babble (6 talkers saying other Speech Commands words). Trained with noise (p = 0.8, 0-20 dB, the 5 standard recordings only). Mean +- s.d. over seeds.

**A cat meowing**

| model | input | 20 dB | 10 dB | 5 dB | 0 dB |
|---|---|---|---|---|---|
| medium | cochlea | 91.5 +- 0.2 | 87.4 +- 0.5 | 84.8 +- 0.7 | 76.8 +- 1.5 |
| medium | mel + Poisson | 90.8 +- 0.1 | 89.2 +- 0.8 | 86.4 +- 1.1 | 77.7 +- 1.1 |

Significance in a cat meowing (same tests as above):

| comparison | model | SNR | difference (points) | 95% CI | bootstrap p | McNemar significant |
|---|---|---|---|---|---|---|
| cochlea - mel + Poisson | medium | 20 dB | +0.7 | [-0.3, +1.8] | 0.188 | 0 of 3 (-) |
| cochlea - mel + Poisson | medium | 10 dB | -1.9 | [-3.2, -0.5] | 0.009 | 1 of 3 (1 for mel + Poisson) |
| cochlea - mel + Poisson | medium | 5 dB | -1.6 | [-3.1, -0.2] | 0.030 | 1 of 3 (1 for mel + Poisson) |
| cochlea - mel + Poisson | medium | 0 dB | -0.8 | [-2.8, +1.1] | 0.403 | 1 of 3 (1 for mel + Poisson) |

**Speech babble**

| model | input | 20 dB | 10 dB | 5 dB | 0 dB |
|---|---|---|---|---|---|
| medium | cochlea | 90.2 +- 0.2 | 75.3 +- 1.4 | 62.0 +- 0.4 | 49.0 +- 0.8 |
| medium | mel + Poisson | 90.9 +- 0.3 | 87.7 +- 0.7 | 72.3 +- 0.6 | 47.8 +- 1.4 |

Significance in speech babble (same tests as above):

| comparison | model | SNR | difference (points) | 95% CI | bootstrap p | McNemar significant |
|---|---|---|---|---|---|---|
| cochlea - mel + Poisson | medium | 20 dB | -0.7 | [-2.0, +0.5] | 0.235 | 0 of 3 (-) |
| cochlea - mel + Poisson | medium | 10 dB | -12.4 | [-14.3, -10.4] | < 0.001 | 3 of 3 (3 for mel + Poisson) |
| cochlea - mel + Poisson | medium | 5 dB | -10.4 | [-12.6, -8.1] | < 0.001 | 3 of 3 (3 for mel + Poisson) |
| cochlea - mel + Poisson | medium | 0 dB | +1.2 | [-1.6, +4.0] | 0.409 | 0 of 3 (-) |

## Energy per inference (estimate)

Synaptic events (SynOps) cost one accumulate, about 0.9 pJ, and each neuron's membrane update per step one multiply-accumulate, about 4.6 pJ. The non-spiking models pay 4.6 pJ per MAC. Figures are for 32-bit float arithmetic at 45 nm (Horowitz, ISSCC 2014), on event-driven hardware for the SNNs. Memory traffic and the shared front end (filterbank or mel spectrogram) are not counted, so read the ratios, not the absolute values.

| model | input | operations (clean / 0 dB) | energy clean | energy 0 dB |
|---|---|---|---|---|
| medium | cochlea | 258k / 148k SynOps + 13.0k updates | 292 nJ | 193 nJ |
| medium | mel + Poisson | 147k / 309k SynOps + 13.0k updates | 192 nJ | 338 nJ |

**The front end is not in this table.** Computed digitally, the mel spectrogram costs about 0.6M MACs (2,827 nJ) per clip, for the mel SNNs and the non-spiking baselines alike. A gammatone bank built from 4 biquads per channel costs about 11.8M MACs (54,170 nJ). With a digital front end, the cochlea path saves energy only inside the network. An end-to-end saving needs an analog or event-driven front end, such as a silicon cochlea (Chan, Liu & van Schaik 2007). This project's FFT convolution is for training speed, not an efficient implementation.

![energy](analysis/energy.png)

## Errors at 0 dB

Per-word accuracy at 0 dB (mean of the 5 standard noise types and all seeds); the full confusion matrices are in the figure.

| model | input | yes | no | up | down | most common mistake |
|---|---|---|---|---|---|---|
| medium | cochlea | 89% | 70% | 95% | 73% | 'no' heard as 'down' (15%) |
| medium | mel + Poisson | 77% | 62% | 75% | 74% | 'no' heard as 'down' (27%) |

![confusions](analysis/confusions_0dB.png)
