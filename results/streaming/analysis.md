# Further analyses: `results/streaming/runs`

## Significance: is the cochlea advantage real?

Same test clips, same noise, same seeds. The difference is the first encoding's accuracy minus the second's, in percentage points: the mean of 3 seeds x 5 noise types, with a 95% bootstrap interval over the 1,655 test clips. McNemar's exact test runs on each seed x noise pair; 'k of n' counts the significant pairs after Holm correction (alpha 0.05).

| comparison | model | SNR | difference (points) | 95% CI | bootstrap p | McNemar significant |
|---|---|---|---|---|---|---|
| cochlea - mel + Poisson | medium | clean | +1.5 | [+0.2, +2.8] | 0.026 | 0 of 3 (-) |
| cochlea - mel + Poisson | medium | 20 dB | +2.4 | [+1.2, +3.5] | < 0.001 | 8 of 15 (8 for cochlea) |
| cochlea - mel + Poisson | medium | 10 dB | +12.7 | [+11.1, +14.3] | < 0.001 | 12 of 15 (12 for cochlea) |
| cochlea - mel + Poisson | medium | 5 dB | +18.2 | [+16.5, +19.9] | < 0.001 | 12 of 15 (12 for cochlea) |
| cochlea - mel + Poisson | medium | 0 dB | +22.2 | [+20.6, +23.8] | < 0.001 | 15 of 15 (15 for cochlea) |

## Fresh noise: never used for any design decision

Test clips mixed with the dataset's unused sixth recording (a cat meowing) and with speech babble (6 talkers saying other Speech Commands words). Streaming encoders, trained on clean audio. Mean +- s.d. over seeds.

**A cat meowing**

| model | input | 20 dB | 10 dB | 5 dB | 0 dB |
|---|---|---|---|---|---|
| medium | cochlea | 87.5 +- 0.7 | 79.3 +- 0.5 | 73.8 +- 1.1 | 61.3 +- 0.3 |
| medium | mel + Poisson | 88.4 +- 0.5 | 80.4 +- 0.6 | 68.0 +- 1.2 | 52.3 +- 0.4 |

Significance in a cat meowing (same tests as above):

| comparison | model | SNR | difference (points) | 95% CI | bootstrap p | McNemar significant |
|---|---|---|---|---|---|---|
| cochlea - mel + Poisson | medium | 20 dB | -0.9 | [-2.5, +0.5] | 0.213 | 0 of 3 (-) |
| cochlea - mel + Poisson | medium | 10 dB | -1.1 | [-3.1, +0.9] | 0.274 | 0 of 3 (-) |
| cochlea - mel + Poisson | medium | 5 dB | +5.8 | [+3.7, +7.9] | < 0.001 | 3 of 3 (3 for cochlea) |
| cochlea - mel + Poisson | medium | 0 dB | +9.0 | [+7.0, +11.0] | < 0.001 | 3 of 3 (3 for cochlea) |

**Speech babble**

| model | input | 20 dB | 10 dB | 5 dB | 0 dB |
|---|---|---|---|---|---|
| medium | cochlea | 84.4 +- 1.2 | 70.3 +- 2.0 | 55.9 +- 1.0 | 45.5 +- 1.1 |
| medium | mel + Poisson | 81.8 +- 0.8 | 71.1 +- 1.0 | 59.0 +- 1.9 | 42.7 +- 2.0 |

Significance in speech babble (same tests as above):

| comparison | model | SNR | difference (points) | 95% CI | bootstrap p | McNemar significant |
|---|---|---|---|---|---|---|
| cochlea - mel + Poisson | medium | 20 dB | +2.5 | [+0.8, +4.2] | 0.004 | 2 of 3 (2 for cochlea) |
| cochlea - mel + Poisson | medium | 10 dB | -0.8 | [-3.1, +1.3] | 0.459 | 0 of 3 (-) |
| cochlea - mel + Poisson | medium | 5 dB | -3.1 | [-5.7, -0.5] | 0.018 | 1 of 3 (1 for mel + Poisson) |
| cochlea - mel + Poisson | medium | 0 dB | +2.8 | [-0.2, +5.7] | 0.067 | 0 of 3 (-) |

## Energy per inference (estimate)

Synaptic events (SynOps) cost one accumulate, about 0.9 pJ, and each neuron's membrane update per step one multiply-accumulate, about 4.6 pJ. The non-spiking models pay 4.6 pJ per MAC. Figures are for 32-bit float arithmetic at 45 nm (Horowitz, ISSCC 2014), on event-driven hardware for the SNNs. Memory traffic and the shared front end (filterbank or mel spectrogram) are not counted, so read the ratios, not the absolute values.

| model | input | operations (clean / 0 dB) | energy clean | energy 0 dB |
|---|---|---|---|---|
| medium | cochlea | 344k / 171k SynOps + 13.0k updates | 370 nJ | 213 nJ |
| medium | mel + Poisson | 263k / 490k SynOps + 13.0k updates | 297 nJ | 501 nJ |

**The front end is not in this table.** Computed digitally, the mel spectrogram costs about 0.6M MACs (2,827 nJ) per clip, for the mel SNNs and the non-spiking baselines alike. A gammatone bank built from 4 biquads per channel costs about 11.8M MACs (54,170 nJ). With a digital front end, the cochlea path saves energy only inside the network. An end-to-end saving needs an analog or event-driven front end, such as a silicon cochlea (Chan, Liu & van Schaik 2007). This project's FFT convolution is for training speed, not an efficient implementation.

![energy](analysis/energy.png)

## Errors at 0 dB

Per-word accuracy at 0 dB (mean of the 5 standard noise types and all seeds); the full confusion matrices are in the figure.

| model | input | yes | no | up | down | most common mistake |
|---|---|---|---|---|---|---|
| medium | cochlea | 77% | 55% | 93% | 22% | 'down' heard as 'up' (33%) |
| medium | mel + Poisson | 42% | 6% | 78% | 33% | 'no' heard as 'up' (64%) |

![confusions](analysis/confusions_0dB.png)
