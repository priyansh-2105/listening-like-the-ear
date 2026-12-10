# Further analyses: `results/tuned/runs`

## Significance: is the cochlea advantage real?

Same test clips, same noise, same seeds. The difference is the first encoding's accuracy minus the second's, in percentage points: the mean of 3 seeds x 5 noise types, with a 95% bootstrap interval over the 1,655 test clips. McNemar's exact test runs on each seed x noise pair; 'k of n' counts the significant pairs after Holm correction (alpha 0.05).

| comparison | model | SNR | difference (points) | 95% CI | bootstrap p | McNemar significant |
|---|---|---|---|---|---|---|
| cochlea - mel + Poisson | shallow | clean | +1.0 | [-0.2, +2.1] | 0.095 | 0 of 3 (-) |
| cochlea - mel + Poisson | shallow | 20 dB | +1.2 | [+0.3, +2.0] | 0.006 | 1 of 15 (1 for cochlea) |
| cochlea - mel + Poisson | shallow | 10 dB | +16.3 | [+15.0, +17.7] | < 0.001 | 11 of 15 (11 for cochlea) |
| cochlea - mel + Poisson | shallow | 5 dB | +32.0 | [+30.4, +33.6] | < 0.001 | 12 of 15 (12 for cochlea) |
| cochlea - mel + Poisson | shallow | 0 dB | +34.2 | [+32.5, +35.9] | < 0.001 | 15 of 15 (15 for cochlea) |
| cochlea - mel + Poisson | medium | clean | -0.4 | [-1.4, +0.6] | 0.471 | 0 of 3 (-) |
| cochlea - mel + Poisson | medium | 20 dB | +0.4 | [-0.4, +1.2] | 0.298 | 0 of 15 (-) |
| cochlea - mel + Poisson | medium | 10 dB | +16.0 | [+14.8, +17.3] | < 0.001 | 12 of 15 (12 for cochlea) |
| cochlea - mel + Poisson | medium | 5 dB | +29.1 | [+27.6, +30.6] | < 0.001 | 12 of 15 (12 for cochlea) |
| cochlea - mel + Poisson | medium | 0 dB | +33.2 | [+31.4, +34.9] | < 0.001 | 15 of 15 (15 for cochlea) |
| cochlea - mel + Poisson | deep | clean | -0.2 | [-1.4, +0.9] | 0.738 | 0 of 3 (-) |
| cochlea - mel + Poisson | deep | 20 dB | +0.1 | [-0.7, +0.9] | 0.812 | 0 of 15 (-) |
| cochlea - mel + Poisson | deep | 10 dB | +16.8 | [+15.5, +18.0] | < 0.001 | 10 of 15 (10 for cochlea) |
| cochlea - mel + Poisson | deep | 5 dB | +27.7 | [+26.1, +29.2] | < 0.001 | 13 of 15 (12 for cochlea, 1 for mel + Poisson) |
| cochlea - mel + Poisson | deep | 0 dB | +31.5 | [+29.7, +33.3] | < 0.001 | 15 of 15 (15 for cochlea) |
| cochlea - mel + adaptive | medium | clean | +1.2 | [+0.3, +2.0] | 0.007 | 1 of 3 (1 for cochlea) |
| cochlea - mel + adaptive | medium | 20 dB | +1.1 | [+0.5, +1.8] | < 0.001 | 5 of 15 (5 for cochlea) |
| cochlea - mel + adaptive | medium | 10 dB | +1.1 | [+0.6, +1.7] | < 0.001 | 0 of 15 (-) |
| cochlea - mel + adaptive | medium | 5 dB | +1.5 | [+0.8, +2.3] | < 0.001 | 2 of 15 (2 for cochlea) |
| cochlea - mel + adaptive | medium | 0 dB | +2.1 | [+1.2, +3.0] | < 0.001 | 6 of 15 (6 for cochlea) |
| mel + adaptive - mel + Poisson | medium | clean | -1.6 | [-2.6, -0.5] | 0.005 | 0 of 3 (-) |
| mel + adaptive - mel + Poisson | medium | 20 dB | -0.7 | [-1.5, +0.1] | 0.085 | 0 of 15 (-) |
| mel + adaptive - mel + Poisson | medium | 10 dB | +14.9 | [+13.6, +16.1] | < 0.001 | 11 of 15 (10 for mel + adaptive, 1 for mel + Poisson) |
| mel + adaptive - mel + Poisson | medium | 5 dB | +27.6 | [+26.1, +29.1] | < 0.001 | 13 of 15 (12 for mel + adaptive, 1 for mel + Poisson) |
| mel + adaptive - mel + Poisson | medium | 0 dB | +31.0 | [+29.2, +32.9] | < 0.001 | 15 of 15 (15 for mel + adaptive) |

## Fresh noise: never used for any design decision

Test clips mixed with the dataset's unused sixth recording (a cat meowing) and with speech babble (6 talkers saying other Speech Commands words). Trained on clean audio. Mean +- s.d. over seeds.

**A cat meowing**

| model | input | 20 dB | 10 dB | 5 dB | 0 dB |
|---|---|---|---|---|---|
| shallow | cochlea | 90.6 +- 0.3 | 83.3 +- 0.3 | 76.8 +- 0.9 | 65.9 +- 1.2 |
| shallow | mel + Poisson | 91.1 +- 0.5 | 83.2 +- 2.3 | 63.2 +- 5.1 | 38.9 +- 3.5 |
| medium | cochlea | 90.8 +- 0.1 | 81.7 +- 0.5 | 75.5 +- 0.9 | 65.2 +- 1.1 |
| medium | mel + Poisson | 90.7 +- 0.6 | 82.4 +- 1.4 | 62.5 +- 0.5 | 40.0 +- 0.8 |
| medium | mel + adaptive | 89.0 +- 0.6 | 77.1 +- 1.8 | 68.6 +- 4.4 | 57.3 +- 3.8 |
| deep | cochlea | 89.1 +- 0.9 | 79.3 +- 2.4 | 72.1 +- 2.4 | 62.1 +- 3.5 |
| deep | mel + Poisson | 90.3 +- 0.7 | 81.0 +- 2.0 | 60.6 +- 2.9 | 38.6 +- 1.6 |
| cnn | log-mel | 97.8 +- 0.2 | 95.5 +- 0.9 | 92.7 +- 2.2 | 85.9 +- 4.5 |
| lstm | log-mel | 95.3 +- 0.4 | 92.4 +- 0.6 | 88.8 +- 0.5 | 82.1 +- 1.1 |

Significance in a cat meowing (same tests as above):

| comparison | model | SNR | difference (points) | 95% CI | bootstrap p | McNemar significant |
|---|---|---|---|---|---|---|
| cochlea - mel + Poisson | shallow | 20 dB | -0.5 | [-1.7, +0.7] | 0.455 | 0 of 3 (-) |
| cochlea - mel + Poisson | shallow | 10 dB | +0.1 | [-1.6, +1.7] | 0.916 | 1 of 3 (1 for cochlea) |
| cochlea - mel + Poisson | shallow | 5 dB | +13.6 | [+11.6, +15.6] | < 0.001 | 3 of 3 (3 for cochlea) |
| cochlea - mel + Poisson | shallow | 0 dB | +27.0 | [+24.6, +29.4] | < 0.001 | 3 of 3 (3 for cochlea) |
| cochlea - mel + Poisson | medium | 20 dB | +0.1 | [-1.1, +1.4] | 0.844 | 0 of 3 (-) |
| cochlea - mel + Poisson | medium | 10 dB | -0.7 | [-2.3, +1.0] | 0.410 | 0 of 3 (-) |
| cochlea - mel + Poisson | medium | 5 dB | +13.0 | [+11.1, +14.9] | < 0.001 | 3 of 3 (3 for cochlea) |
| cochlea - mel + Poisson | medium | 0 dB | +25.2 | [+22.9, +27.5] | < 0.001 | 3 of 3 (3 for cochlea) |
| cochlea - mel + Poisson | deep | 20 dB | -1.2 | [-2.4, +0.0] | 0.059 | 0 of 3 (-) |
| cochlea - mel + Poisson | deep | 10 dB | -1.7 | [-3.4, -0.1] | 0.045 | 2 of 3 (2 for mel + Poisson) |
| cochlea - mel + Poisson | deep | 5 dB | +11.5 | [+9.4, +13.5] | < 0.001 | 3 of 3 (3 for cochlea) |
| cochlea - mel + Poisson | deep | 0 dB | +23.5 | [+21.1, +25.9] | < 0.001 | 3 of 3 (3 for cochlea) |
| cochlea - mel + adaptive | medium | 20 dB | +1.8 | [+0.9, +2.7] | < 0.001 | 1 of 3 (1 for cochlea) |
| cochlea - mel + adaptive | medium | 10 dB | +4.6 | [+3.4, +5.8] | < 0.001 | 3 of 3 (3 for cochlea) |
| cochlea - mel + adaptive | medium | 5 dB | +6.9 | [+5.6, +8.2] | < 0.001 | 3 of 3 (3 for cochlea) |
| cochlea - mel + adaptive | medium | 0 dB | +7.9 | [+6.5, +9.3] | < 0.001 | 3 of 3 (3 for cochlea) |
| mel + adaptive - mel + Poisson | medium | 20 dB | -1.7 | [-2.9, -0.4] | 0.010 | 2 of 3 (2 for mel + Poisson) |
| mel + adaptive - mel + Poisson | medium | 10 dB | -5.2 | [-6.9, -3.5] | < 0.001 | 2 of 3 (2 for mel + Poisson) |
| mel + adaptive - mel + Poisson | medium | 5 dB | +6.1 | [+4.1, +8.1] | < 0.001 | 2 of 3 (2 for mel + adaptive) |
| mel + adaptive - mel + Poisson | medium | 0 dB | +17.3 | [+14.9, +19.7] | < 0.001 | 3 of 3 (3 for mel + adaptive) |

**Speech babble**

| model | input | 20 dB | 10 dB | 5 dB | 0 dB |
|---|---|---|---|---|---|
| shallow | cochlea | 90.2 +- 0.6 | 72.6 +- 0.9 | 58.0 +- 1.4 | 46.4 +- 1.9 |
| shallow | mel + Poisson | 90.9 +- 0.6 | 81.5 +- 0.9 | 62.4 +- 3.4 | 44.7 +- 1.8 |
| medium | cochlea | 90.4 +- 0.3 | 69.9 +- 0.6 | 56.4 +- 1.2 | 45.7 +- 1.3 |
| medium | mel + Poisson | 91.6 +- 0.6 | 82.3 +- 0.5 | 63.2 +- 2.4 | 43.3 +- 1.4 |
| medium | mel + adaptive | 88.6 +- 0.7 | 66.0 +- 2.6 | 52.4 +- 1.7 | 42.6 +- 0.5 |
| deep | cochlea | 89.4 +- 1.0 | 68.5 +- 0.6 | 55.7 +- 1.6 | 45.6 +- 1.4 |
| deep | mel + Poisson | 90.6 +- 1.0 | 80.6 +- 0.3 | 59.7 +- 1.8 | 42.0 +- 1.1 |
| cnn | log-mel | 97.6 +- 0.2 | 93.9 +- 0.6 | 85.7 +- 0.3 | 69.9 +- 1.4 |
| lstm | log-mel | 95.1 +- 0.2 | 90.9 +- 0.3 | 82.7 +- 1.0 | 67.7 +- 1.4 |

Significance in speech babble (same tests as above):

| comparison | model | SNR | difference (points) | 95% CI | bootstrap p | McNemar significant |
|---|---|---|---|---|---|---|
| cochlea - mel + Poisson | shallow | 20 dB | -0.7 | [-1.9, +0.5] | 0.258 | 0 of 3 (-) |
| cochlea - mel + Poisson | shallow | 10 dB | -8.9 | [-10.9, -7.0] | < 0.001 | 3 of 3 (3 for mel + Poisson) |
| cochlea - mel + Poisson | shallow | 5 dB | -4.4 | [-6.8, -1.9] | < 0.001 | 1 of 3 (1 for mel + Poisson) |
| cochlea - mel + Poisson | shallow | 0 dB | +1.8 | [-1.1, +4.6] | 0.231 | 0 of 3 (-) |
| cochlea - mel + Poisson | medium | 20 dB | -1.2 | [-2.4, -0.0] | 0.047 | 1 of 3 (1 for mel + Poisson) |
| cochlea - mel + Poisson | medium | 10 dB | -12.4 | [-14.4, -10.4] | < 0.001 | 3 of 3 (3 for mel + Poisson) |
| cochlea - mel + Poisson | medium | 5 dB | -6.8 | [-9.1, -4.4] | < 0.001 | 3 of 3 (3 for mel + Poisson) |
| cochlea - mel + Poisson | medium | 0 dB | +2.5 | [-0.3, +5.2] | 0.074 | 0 of 3 (-) |
| cochlea - mel + Poisson | deep | 20 dB | -1.2 | [-2.4, -0.0] | 0.043 | 1 of 3 (1 for mel + Poisson) |
| cochlea - mel + Poisson | deep | 10 dB | -12.2 | [-14.1, -10.2] | < 0.001 | 3 of 3 (3 for mel + Poisson) |
| cochlea - mel + Poisson | deep | 5 dB | -4.0 | [-6.3, -1.7] | < 0.001 | 2 of 3 (2 for mel + Poisson) |
| cochlea - mel + Poisson | deep | 0 dB | +3.6 | [+1.0, +6.2] | 0.007 | 0 of 3 (-) |
| cochlea - mel + adaptive | medium | 20 dB | +1.8 | [+0.9, +2.7] | < 0.001 | 2 of 3 (2 for cochlea) |
| cochlea - mel + adaptive | medium | 10 dB | +4.0 | [+2.5, +5.5] | < 0.001 | 2 of 3 (2 for cochlea) |
| cochlea - mel + adaptive | medium | 5 dB | +3.9 | [+2.5, +5.4] | < 0.001 | 2 of 3 (2 for cochlea) |
| cochlea - mel + adaptive | medium | 0 dB | +3.1 | [+1.7, +4.5] | < 0.001 | 2 of 3 (2 for cochlea) |
| mel + adaptive - mel + Poisson | medium | 20 dB | -3.0 | [-4.3, -1.8] | < 0.001 | 3 of 3 (3 for mel + Poisson) |
| mel + adaptive - mel + Poisson | medium | 10 dB | -16.4 | [-18.3, -14.4] | < 0.001 | 3 of 3 (3 for mel + Poisson) |
| mel + adaptive - mel + Poisson | medium | 5 dB | -10.8 | [-13.2, -8.3] | < 0.001 | 3 of 3 (3 for mel + Poisson) |
| mel + adaptive - mel + Poisson | medium | 0 dB | -0.7 | [-3.5, +2.1] | 0.630 | 0 of 3 (-) |

## Energy per inference (estimate)

Synaptic events (SynOps) cost one accumulate, about 0.9 pJ, and each neuron's membrane update per step one multiply-accumulate, about 4.6 pJ. The non-spiking models pay 4.6 pJ per MAC. Figures are for 32-bit float arithmetic at 45 nm (Horowitz, ISSCC 2014), on event-driven hardware for the SNNs. Memory traffic and the shared front end (filterbank or mel spectrogram) are not counted, so read the ratios, not the absolute values.

| model | input | operations (clean / 0 dB) | energy clean | energy 0 dB | vs CNN (0 dB) |
|---|---|---|---|---|---|
| shallow | cochlea | 225k / 122k SynOps + 13.2k updates | 263 nJ | 170 nJ | 259x less |
| shallow | mel + Poisson | 170k / 327k SynOps + 13.2k updates | 214 nJ | 355 nJ | 124x less |
| medium | cochlea | 277k / 147k SynOps + 13.0k updates | 309 nJ | 192 nJ | 230x less |
| medium | mel + Poisson | 172k / 418k SynOps + 13.0k updates | 214 nJ | 436 nJ | 101x less |
| medium | mel + adaptive | 263k / 137k SynOps + 13.0k updates | 297 nJ | 183 nJ | 241x less |
| deep | cochlea | 389k / 226k SynOps + 19.4k updates | 439 nJ | 293 nJ | 151x less |
| deep | mel + Poisson | 291k / 524k SynOps + 19.4k updates | 351 nJ | 561 nJ | 79x less |
| cnn | log-mel | 9.6M MACs | 44,175 nJ | 44,175 nJ | - |
| lstm | log-mel | 14.7M MACs | 67,832 nJ | 67,832 nJ | - |

**The front end is not in this table.** Computed digitally, the mel spectrogram costs about 0.6M MACs (2,827 nJ) per clip, for the mel SNNs and the non-spiking baselines alike. A gammatone bank built from 4 biquads per channel costs about 11.8M MACs (54,170 nJ), more than the whole CNN (9.6M). With a digital front end, the cochlea path saves energy only inside the network. An end-to-end saving needs an analog or event-driven front end, such as a silicon cochlea (Chan, Liu & van Schaik 2007). This project's FFT convolution is for training speed, not an efficient implementation.

![energy](analysis/energy.png)

## Errors at 0 dB

Per-word accuracy at 0 dB (mean of the 5 standard noise types and all seeds); the full confusion matrices are in the figure.

| model | input | yes | no | up | down | most common mistake |
|---|---|---|---|---|---|---|
| shallow | cochlea | 87% | 49% | 94% | 47% | 'down' heard as 'up' (20%) |
| shallow | mel + Poisson | 84% | 6% | 21% | 31% | 'no' heard as 'yes' (64%) |
| medium | cochlea | 84% | 53% | 95% | 47% | 'down' heard as 'up' (21%) |
| medium | mel + Poisson | 81% | 6% | 24% | 36% | 'no' heard as 'yes' (57%) |
| deep | cochlea | 86% | 51% | 94% | 34% | 'down' heard as 'no' (24%) |
| deep | mel + Poisson | 80% | 9% | 19% | 34% | 'no' heard as 'yes' (58%) |

![confusions](analysis/confusions_0dB.png)

## Streaming encoder (causal, 0.5 s pre-roll)

The same trained networks, unchanged, fed by the causal version of their encoder. Every whole-clip quantity is replaced by a running estimate, and each clip gets 0.5 s of pre-roll: the same noise plus the clip's own room tone (`earkws/streaming.py`). Accuracy (%) is the mean over seeds, offline -> streaming.

| model | input | clean | 20 dB | 10 dB | 5 dB | 0 dB | input spikes clean -> 0 dB (streaming) |
|---|---|---|---|---|---|---|---|
| shallow | cochlea | 92.1 -> 83.3 | 91.8 -> 88.5 | 88.5 -> 87.8 | 82.3 -> 82.4 | 70.0 -> 70.6 | 661 -> 305 |
| shallow | mel + Poisson | 91.1 -> 67.2 | 90.6 -> 54.1 | 72.2 -> 42.4 | 50.3 -> 35.6 | 35.8 -> 31.3 | 462 -> 1,205 |
| medium | cochlea | 91.9 -> 80.1 | 91.9 -> 87.6 | 89.1 -> 88.0 | 82.9 -> 82.7 | 70.0 -> 70.7 | 661 -> 305 |
| medium | mel + Poisson | 92.2 -> 65.3 | 91.4 -> 54.5 | 73.1 -> 41.8 | 53.8 -> 34.9 | 36.9 -> 30.5 | 462 -> 1,205 |
| deep | cochlea | 90.9 -> 79.1 | 90.5 -> 85.7 | 87.2 -> 85.1 | 79.5 -> 79.0 | 67.0 -> 67.2 | 661 -> 305 |
| deep | mel + Poisson | 91.1 -> 64.6 | 90.4 -> 57.4 | 70.5 -> 39.9 | 51.9 -> 34.4 | 35.5 -> 30.2 | 462 -> 1,205 |

**Trained for streaming.** The same architecture trained from scratch with the streaming encoder (same settings, 3 seeds), against the two rows above. Mean +- s.d. over seeds.

| model | input | encoder: training -> test | clean | 20 dB | 10 dB | 5 dB | 0 dB | total spikes clean -> 0 dB |
|---|---|---|---|---|---|---|---|---|
| medium | cochlea | offline -> offline | 91.9 +- 0.6 | 91.9 +- 0.4 | 89.1 +- 0.2 | 82.9 +- 1.0 | 70.0 +- 1.7 | 1,536 -> 798 |
| | | offline -> streaming | 80.1 +- 1.4 | 87.6 +- 0.6 | 88.0 +- 0.5 | 82.7 +- 0.9 | 70.7 +- 2.0 | 1,816 -> 843 |
| | | streaming -> streaming | 89.8 +- 0.4 | 89.3 +- 0.3 | 82.5 +- 0.6 | 75.0 +- 0.2 | 62.3 +- 0.9 | 1,819 -> 905 |
| medium | mel + Poisson | offline -> offline | 92.2 +- 0.6 | 91.4 +- 0.1 | 73.1 +- 1.2 | 53.8 +- 0.8 | 36.9 +- 1.6 | 1,111 -> 2,439 |
| | | offline -> streaming | 65.3 +- 0.7 | 54.5 +- 3.3 | 41.8 +- 0.5 | 34.9 +- 0.1 | 30.5 +- 0.8 | 1,675 -> 3,252 |
| | | streaming -> streaming | 88.3 +- 0.6 | 86.9 +- 0.3 | 69.8 +- 0.5 | 56.8 +- 0.1 | 40.1 +- 1.4 | 1,404 -> 2,178 |
