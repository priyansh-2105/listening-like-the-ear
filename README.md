# Listening Like the Ear

**Does cochlea-inspired spike encoding make a spiking keyword recognizer more robust to noise, and
more spike-efficient, than a standard encoding?** (CS 525 Brain-Inspired Computing, Idea B)

> Hypothesis: the cochlea encoding holds accuracy better in noise while using fewer spikes.
> Controlled comparison: the spiking network stays fixed; only the input encoding changes.

**Result.** Both encodings were tuned the same way on the validation set. The cochlea-inspired
encoding then matches mel + Poisson on clean audio and is far more robust in noise on all three
spiking networks: 87-89% vs 70-73% at 10 dB and 67-70% vs 36-37% at 0 dB, with 2.4-3.1x fewer
spikes at 0 dB. On quiet audio it is not cheaper. The lead is statistically significant from
10 dB down. It survives training with noise (+10 points at 0 dB) and a causal, streaming version
of the encoder, and it carries over to an unseen noise (a cat meowing), but not to speech babble.
Most of the gain comes from its auditory-nerve-style spike rule: adaptation to each channel's
background plus a limited dynamic range. The gammatone filterbank adds 1-2 points. With the
untuned default settings the picture was mixed. Details and caveats are under *Results*.

```
Audio --> [Gammatone filterbank --> Spikes]  --> Spiking recurrent network --> Keyword
          (Path A, cochlea)                       (Models 1-3, identical for every encoding)
Audio --> [Mel spectrogram --> Poisson spikes]   (Path B, the standard encoding)
Audio --> Mel spectrogram --> CNN / BiLSTM        (non-spiking references)
```

## How the slides and the diagram map to the code

| Proposal / diagram | Code |
|---|---|
| Google Speech Commands v0.02, 4 words (yes / no / up / down), 1 s @ 16 kHz | `earkws/data.py`, `prepare_data.py` |
| Background noise: white, pink, running tap, dishes, exercise bike at clean / 20 / 10 / 5 / 0 dB | `NoiseBank`, `mix_at_snr` in `earkws/data.py` |
| **Path A, cochlea:** gammatone filterbank (32 ch, order 4) -> temporal binning (20 ms, 100 steps) -> HWR + threshold spikes -> (T, B, C) | `earkws/gammatone.py`, `GammatoneFrontend` + `AdaptiveThreshold` in `earkws/encoders.py` |
| **Path B, mel:** MelSpectrogram -> log + normalise [0, 1] -> Poisson rate coding -> (T, B, C) | `MelFrontend` + `PoissonRate` in `earkws/encoders.py` (torchaudio) |
| **Path C / slides baseline:** MelSpectrogram -> 2-layer BiLSTM -> linear, and a non-spiking CNN | `earkws/baselines.py` |
| **Model 1, auditory nerve (shallow):** recurrent LIF -> membrane readout -> linear | `ShallowSNN` in `earkws/snn.py` |
| **Model 2, primary cortex (medium):** reshape (B, C, T) -> spiking Conv1d + LIF -> MaxPool1d -> recurrent LIF | `MediumSNN` |
| **Model 3, cortical hierarchy (deep):** Conv1d + LIF -> MaxPool1d -> recurrent LIF 1 -> recurrent LIF 2 | `DeepSNN` |
| Surrogate-gradient training (Neftci, Mostafa & Zenke 2019) | snnTorch LIF + fast-sigmoid surrogate, BPTT, `earkws/engine.py` |
| Metrics: accuracy vs SNR, spikes per sample (input + network), accuracy per spike | `evaluate` in `earkws/engine.py`, figures in `earkws/plotting.py` |

## Setup (Windows, macOS or Linux)

```bash
python -m venv .venv
```

Activate it (`.venv\Scripts\activate` on Windows, `source .venv/bin/activate` elsewhere), then
install PyTorch for your machine. RTX 50-series GPUs need the CUDA 12.8 build; the CPU build is fine
too (see *Speed* below):

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
```

```bash
pip install -r requirements.txt
```

Download the dataset (2.3 GB) and build the 4-word cache (0.5 GB, about two minutes):

```bash
python prepare_data.py
```

Check everything works (no dataset needed, about 20 s):

```bash
python -m pytest -q
```

## Running experiments

One configuration, trained on clean audio and tested clean plus every noise type at every SNR:

```bash
python train.py --model shallow --encoding cochlea --seed 0
```

The whole grid from the proposal: 3 SNNs x {cochlea, mel}, plus CNN and BiLSTM baselines, 3 seeds
(24 runs). Finished runs are skipped, so it can be stopped and restarted:

```bash
python run_all.py --jobs 3
```

Add the ablations (see *Design decisions*) on Model 2:

```bash
python run_all.py --jobs 3 --ablations
```

Rebuild figures and tables at any time, including the encoding illustration:

```bash
python make_figures.py --example
```

Useful variations:

| Goal | Command |
|---|---|
| Quick first pass | `python run_all.py --seeds 0 --epochs 10` |
| Multi-condition training (noise in training too) | `python run_all.py --noise-aug 0.8` |
| Change any setting | `python train.py --model deep --encoding cochlea --set encoder.delta_db=12 net.hidden=256` |
| Re-test a trained model, e.g. at other SNRs | `python evaluate.py results/runs/shallow_cochlea_s0 --set "eval.snrs=[15,-5]" --out metrics_extra.json` |
| Tune the cochlea encoder on the validation set, then confirm on test | `python sweep.py --jobs 3`, then `python sweep.py --confirm --jobs 3` (see *Tuning the adaptive threshold*) |
| Re-test on two unseen noises and save per-clip predictions | `python prepare_data.py --babble`, then `python evaluate.py "results/tuned/runs/*" --noise-types white_noise pink_noise running_tap doing_the_dishes exercise_bike dude_miaowing babble --predictions` |
| Re-test with the causal (streaming) encoder | `python evaluate.py "results/tuned/runs/*" --streaming` |
| Significance tests, unseen noise, energy, errors, streaming | `python analyze.py --runs results/tuned/runs --streaming-trained results/streaming/runs` (see *Further analyses*) |
| Force CPU / GPU | `--device cpu` or `--device cuda` |

Every setting lives in `earkws/config.py`; each run saves its resolved `config.json` next to its
results.

### Pausing and resuming

Stopping never loses finished work. A run counts as done once it has written `metrics.json`;
while it trains it saves `checkpoint.pt` after every epoch.

- **Graceful pause** (no work lost): from a second terminal run the command below. The grid
  finishes the runs it has already started, starts no new ones, and exits.

  ```bash
  python run_all.py --pause
  ```

- **Immediate stop:** press Ctrl+C (or close the terminal). Each interrupted run loses only the
  epoch it was in.
- **Resume:** run the same `run_all.py` command again. Finished runs are skipped, and interrupted
  runs continue after their last finished epoch with the same random stream, so they end with the
  same result as a run that was never stopped (checked by
  `test_checkpoint_resume_matches_an_uninterrupted_run`). A single `train.py` run resumes the
  same way.

A checkpoint is only reused if the run's settings are unchanged; otherwise the run starts fresh.
Sleep is usually harmless for CPU runs, which continue when the laptop wakes. A GPU run can lose
its CUDA context over sleep: if runs fail after waking, run the same command again and they resume
from their checkpoints.

## Outputs

```
results/
  runs/<model>_<encoding>_s<seed>/   config.json, log.txt, model.pt, metrics.json (default encoders)
  figures/                           PNG (+ PDF where the machine allows it)
  summary.md, summary.csv            every number behind the figures (mean +- s.d. over seeds)
  sweep/                             cochlea threshold search (validation) + confirmation (test)
  sweep_mel/                         the same for mel + Poisson (fairness check)
  tuned/                             final comparison with both tuned encodings: runs/, figures/, summary.md
  noise_trained/                     Model 2 with both tuned encodings, trained with noise
  streaming/                         Model 2 with both tuned encodings, trained and tested streaming
  retest_logs/                       console output of the re-tests behind analysis.md
```

Each of `results/`, `tuned/`, `noise_trained/` and `streaming/` also has `analysis.md` and
`analysis/` (figures) from `analyze.py`. Re-tests add files to each run folder and never change
`metrics.json`: `metrics_extended.json` (all 7 noise types), `metrics_extended_predictions.npz`
(each clip's predicted word, for the paired tests) and `metrics_streaming.json`.

`metrics.json` holds, for every test condition (clean, and 5 noise types x 4 SNRs): accuracy,
confusion matrix, input spikes, network spikes, total spikes, spikes per layer and SynOps
(synaptic operations = spikes x fan-out, a finer energy proxy), plus the training history. The
non-spiking baselines report parameters and MACs per clip instead of spikes.

| Figure | Shows |
|---|---|
| `accuracy_vs_snr` | robustness curve per model, cochlea vs mel, with CNN / BiLSTM references |
| `spikes_per_clip` | input spikes (encoder) and network spikes vs SNR |
| `accuracy_per_spike` | accuracy per 1,000 total spikes vs SNR |
| `accuracy_vs_spikes` | the efficiency trade-off: accuracy against spike cost, clean -> 0 dB |
| `noise_types` | cochlea minus mel accuracy for every model x noise type x SNR |
| `ablation` | filterbank x spike rule (needs `--ablations`) |
| `training_curves` | validation accuracy per epoch |
| `encoding_example` | one word, clean and at 5 dB, as mel/Poisson spikes and as cochlea spikes |
| `analysis/fresh_dude_miaowing`, `analysis/fresh_babble` | accuracy vs SNR in the two noises never used for any decision |
| `analysis/energy` | estimated energy per clip, clean and 0 dB, SNNs vs CNN / BiLSTM |
| `analysis/confusions_0dB` | which words each network confuses at 0 dB |

## Experimental protocol

- **Splits:** the official `validation_list.txt` / `testing_list.txt` (speaker-disjoint):
  12,440 train, 1,530 val, 1,655 test clips. Clips shorter than 1 s are zero-padded.
- **Noise:** each background recording is cut in time, so train / val / test never share noise
  audio (60 / 20 / 20 %). SNR is measured over the whole 1 s clip.
- **Default protocol: train on clean audio, test in noise.** This isolates how robust each
  *encoding* is to noise it has never seen. `--noise-aug P` switches to multi-condition training.
- **Identical test inputs for every model:** noise offsets and Poisson draws are seeded per
  condition, so every model faces exactly the same noisy clips (and the same spikes per encoding).
- **Model selection:** the epoch with the best clean validation accuracy is kept; the test set is
  only used once, at the end.
- **Seeds:** 3 per configuration by default; figures show mean +- 1 s.d.
- **Exact reproduction:** the runs were trained and tested on the CPU, except the streaming runs
  (`results/streaming/`) and the streaming re-tests, which used the GPU. Poisson spikes come from
  the device's random generator, so re-testing a mel run on the other device gives slightly
  different numbers (about +-0.5 points). `python evaluate.py <run> --device cpu` (or `cuda` for the
  streaming runs) reproduces the stored results exactly. The cochlea encoding is deterministic.

## Design decisions (and where they differ from the diagram)

These are the places where the architecture needed a concrete choice. All of them are settings,
so the team can change them.

1. **"Temporal binning: 20 ms, 100 steps"** is read as 20 ms windows every 10 ms, which gives
   exactly 100 steps for a 1 s clip (20 ms bins without overlap would give 50).
2. **HWR before binning.** The diagram lists binning, then HWR. Averaging a band-passed signal
   first would give about zero, so the code rectifies first (inner hair cells), then takes the mean
   power in each bin, then converts to dB.
3. **The threshold adapts** (and can be tuned with `sweep.py`). A channel fires when its level is `delta_db` (10 dB) above *its own
   background level*. The background is warm-started at the clip's 20th-percentile level, then
   rises slowly while sound is present (500 ms) and drops quickly when it stops (50 ms). This
   models auditory-nerve adaptation. Steady noise raises the background and so stops producing
   spikes. A fixed threshold floods with spikes in noise (density 0.21 clean -> 0.9 at 0 dB),
   which is why the `cochlea_fixed` ablation exists.
4. **Both paths share everything but the encoding:** 32 channels (gammatone channels = mel bands),
   50 Hz to 7.6 kHz, 20 ms / 10 ms framing, 80 dB dynamic range, 100 steps. Inputs have
   identical shape and timing.
5. **Ablations separate the ingredients**: `gammatone_rate` (gammatone + Poisson),
   `mel_adaptive` (mel + adaptive threshold) and `cochlea_fixed` (gammatone, no adaptation). With
   the two main encodings, these give a filterbank x spike-rule comparison, which answers the
   obvious reviewer question: is it the gammatone filters or the spike rule?
6. **Same readout for all three SNNs:** spikes -> linear layer -> non-spiking leaky-integrator
   neurons, where the mean membrane potential over time is the class score. That is the diagram's
   "membrane potential readout -> linear classifier", also used for Models 2 and 3 so the comparison
   is fair.
7. **Both baselines:** the slides list a non-spiking CNN and the diagram has a 2-layer BiLSTM,
   so both are included. They read the same normalised log-mel features as the mel spike path,
   minus the Poisson step.
8. **LIF implementation:** neurons follow snnTorch's `Leaky` equations (subtractive reset,
   per-neuron learnable decay, fast-sigmoid surrogate). The default steps them in a lean loop
   that is 2.4x faster. The tests check it matches `snn.Leaky` exactly. Use
   `--set net.neuron_impl=snntorch` to call `snn.Leaky` itself.
9. **Speed trick:** the encoder is fixed, so for clean training its deterministic front end is
   computed once per run. Each batch then gets a random +-100 ms shift (in whole 10 ms frames,
   the same for both encodings) and fresh spikes. Noise-augmented training encodes on the fly.

## Results

The results come in four steps:
1. The main grid with **default** encoder settings.
2. Ablations, to see which ingredient matters.
3. A validation-set **sweep** that tunes both encodings fairly.
4. The **final comparison** with both tuned encodings on all three models.

The full grid: 3 SNNs x 2 encodings, plus 2 non-spiking baselines, each with 3 seeds (24 runs),
plus 9 ablation runs (below).
All were trained on clean audio and tested on the mean of the 5 noise types. Values are
mean +- s.d. over seeds. Every number is in `results/summary.md`, and the figures are in
`results/figures/`.

**Test accuracy (%)** (bold marks the better encoding where the gap exceeds the larger seed s.d.;
with 3 seeds this is a rough guide, not a significance test)

| model | input | clean | 20 dB | 10 dB | 5 dB | 0 dB |
|---|---|---|---|---|---|---|
| Model 1 (shallow) | cochlea | **87.1 +- 0.1** | **80.5 +- 1.4** | **66.9 +- 1.1** | 56.1 +- 0.9 | 43.7 +- 1.7 |
| | mel + Poisson | 84.5 +- 0.3 | 75.8 +- 1.9 | 63.9 +- 1.8 | 55.8 +- 1.7 | **47.0 +- 1.5** |
| Model 2 (medium) | cochlea | 86.4 +- 1.1 | **80.7 +- 1.6** | 66.6 +- 1.2 | 55.9 +- 0.8 | 44.0 +- 0.9 |
| | mel + Poisson | 85.9 +- 0.8 | 77.5 +- 2.4 | 64.7 +- 2.7 | 56.7 +- 2.9 | **47.5 +- 2.3** |
| Model 3 (deep) | cochlea | **85.6 +- 0.7** | 76.1 +- 1.2 | 61.8 +- 0.8 | 51.6 +- 1.2 | 40.7 +- 1.5 |
| | mel + Poisson | 84.1 +- 1.2 | 75.2 +- 1.0 | **63.5 +- 1.3** | **55.7 +- 1.6** | **47.3 +- 1.7** |
| CNN (non-spiking) | log-mel | 98.6 +- 0.1 | 97.6 +- 0.1 | 95.4 +- 0.8 | 92.4 +- 1.9 | 85.0 +- 4.1 |
| BiLSTM (non-spiking) | log-mel | 97.1 +- 0.2 | 95.1 +- 0.3 | 91.5 +- 0.6 | 86.9 +- 1.0 | 77.8 +- 2.3 |

**Spike cost** (total = input + network spikes per 1 s clip)

| model | input | total spikes, clean -> 0 dB | accuracy per 1k spikes, clean -> 0 dB | SynOps at 0 dB |
|---|---|---|---|---|
| Model 1 | cochlea | 2,561 -> 1,140 | 0.34 -> 0.39 | 149k |
| | mel + Poisson | 2,217 -> 2,146 | 0.38 -> 0.22 | 278k |
| Model 2 | cochlea | 2,220 -> 784 | 0.39 -> 0.57 | 148k |
| | mel + Poisson | 1,967 -> 2,323 | 0.44 -> 0.22 | 546k |
| Model 3 | cochlea | 2,624 -> 1,111 | 0.33 -> 0.37 | 236k |
| | mel + Poisson | 2,371 -> 2,534 | 0.36 -> 0.19 | 629k |

Input spikes alone fall from 1,010 to 268 per clip for the cochlea encoding as noise rises, and
climb from 988 to 1,336 for mel + Poisson. For scale, the CNN needs 9.6 M and the BiLSTM 14.7 M
multiply-accumulates per clip.

**What the default settings say about the hypothesis** ("the cochlea encoding holds accuracy
better in noise while using fewer spikes"). The final verdict, with both encodings tuned, is
under *Final comparison* below.

- **"Fewer spikes" holds in noise, not in clean audio.** At every noise level the cochlea
  encoding needs fewer spikes and SynOps, and gives 1.2-2.6x more accuracy per spike. At 0 dB it
  uses 2-3x fewer spikes in total and 1.9-3.7x fewer SynOps. On clean audio both encodings send
  about 1,000 input spikes, and the cochlea-fed networks spike slightly more.
- **"Holds accuracy better" holds only in mild-to-moderate noise.** Cochlea is ahead at 20 dB for
  all three models, and at 10 dB for Models 1-2. At 5 dB the two roughly tie, except Model 3,
  which is behind. At 0 dB mel + Poisson wins for every model, by 3-7 points, and the cochlea
  encoding loses more accuracy from clean to 0 dB (42-45 points vs 37-38).
- **It depends on the noise** (`noise_types` figure). Cochlea wins on running tap at every
  level (up to +11 points) and on white noise for Models 1-2. It loses on pink noise, dishes and
  exercise bike at 5 and 0 dB (down to -13 points). Per-channel adaptation copes with steady
  broadband noise. At low SNR it also suppresses much of the speech: input spikes drop to about a
  quarter of the clean level.
- **Depth does not help** (Model 1 ~ Model 2 >= Model 3). All SNNs stay well below the
  non-spiking baselines (84-87% clean vs 97-99%), which also degrade far less in noise. In
  exchange, the SNNs use roughly 15-100x fewer synaptic operations than the baselines' MACs, and
  their accumulates are cheaper than multiply-accumulates on neuromorphic hardware.

### Ablations: which ingredient does the work?

The cochlea encoding combines two changes from the standard path: a gammatone filterbank instead
of mel, and an adaptive-threshold spike rule instead of Poisson rate coding. The ablations
recombine them on Model 2 (`run_all.py --ablations`, 9 more runs, 3 seeds each):

| encoding | filterbank | spike rule | clean | 20 dB | 10 dB | 5 dB | 0 dB | input spikes, clean -> 0 dB |
|---|---|---|---|---|---|---|---|---|
| `cochlea` | gammatone | adaptive | 86.4 +- 1.1 | 80.7 +- 1.6 | 66.6 +- 1.2 | 55.9 +- 0.8 | 44.0 +- 0.9 | 1,010 -> 268 |
| `mel_adaptive` | mel | adaptive | 85.9 +- 0.3 | 80.1 +- 1.0 | 66.1 +- 2.0 | 55.8 +- 2.0 | 44.9 +- 2.9 | 985 -> 191 |
| `gammatone_rate` | gammatone | Poisson | 85.3 +- 1.4 | 72.5 +- 1.7 | 56.2 +- 1.5 | 45.9 +- 0.9 | 37.2 +- 1.1 | 1,004 -> 2,031 |
| `mel` | mel | Poisson | 85.9 +- 0.8 | 77.5 +- 2.4 | 64.7 +- 2.7 | 56.7 +- 2.9 | 47.5 +- 2.3 | 988 -> 1,336 |
| `cochlea_fixed` | gammatone | fixed threshold | 90.8 +- 0.4 | 89.4 +- 0.5 | 52.2 +- 0.7 | 38.5 +- 1.3 | 26.9 +- 1.6 | 534 -> 2,592 |

- **The spike rule does the work; the gammatone filterbank does not.** With the adaptive
  threshold, gammatone and mel give the same accuracy at every noise level (within 1 point), and
  the same falling spike counts. Under Poisson coding, the gammatone front end is 5-11 points
  *worse* than mel in noise, and its spikes double as noise rises (1,004 -> 2,031).
- **Adaptation trades clean accuracy for robustness.** With a fixed threshold, Model 2 reaches the
  best SNN accuracy on clean audio (90.8%, with half the input spikes) and at 20 dB (89.4%).
  It then collapses to chance by 0 dB (26.9%) as noise floods every channel. Adaptation costs
  4-9 points at clean and 20 dB, but wins by 14-17 points from 10 dB down.
- **For the report:** in this setup the ear-inspired benefit comes from auditory-nerve-style
  adaptation, which makes spikes sparse in noise and keeps accuracy from collapsing; the
  cochlear filterbank alone does not help the spiking networks. The fixed-threshold result also
  shows that the adaptive rule (10 dB above a background warm-started at each clip's 20th
  percentile) throws away information on clean audio. Tuning it could keep the robustness
  without that cost.

### Tuning the adaptive threshold (`sweep.py`)

The ablations suggest the adaptive rule throws away too much on clean audio. `sweep.py` searches
the threshold settings without touching the test set:

1. **Search on the validation set.** Each setting trains Model 2 on clean audio, with the main
   grid's protocol. It is then scored on the validation clips, mixed with the validation part of
   every noise recording at every SNR. Score = mean validation accuracy over clean, 20, 10, 5 and
   0 dB. A mel + Poisson run is scored the same way, for reference.
2. **Confirm on the test set.** Only the best setting is retrained, with seeds 0-2, and tested
   once. It sits next to the main grid's default cochlea and mel + Poisson runs.

```bash
python sweep.py --jobs 3
```

```bash
python sweep.py --confirm --jobs 3
```

The default grid crosses `encoder.delta_db` (6, 10, 14 dB above the background) with
`encoder.range_db` (off, 30, 40 dB). The range limit is a new option, off by default: a channel
must also be within `range_db` of the clip's peak level. That models the limited dynamic range of
a single auditory-nerve fibre. On quiet backgrounds it behaves like the fixed threshold, and in
loud noise the adapted background takes over. Any other setting can be swept with
`--grid key=v1,v2,...`. The mel fairness check below (9 settings) was run with:

```bash
python sweep.py --encoding mel --grid encoder.rate_gain=0.5,0.75,1.0 encoder.top_db=30,40,80 --out results/sweep_mel
```

The sweep writes `results/sweep/summary.md`, `sweep.png` (the search) and `confirm.png` (the test
set). It pauses and resumes like `run_all.py`.

**Search result** (Model 2, seed 0, validation accuracy %, `results/sweep/summary.md`):

| setting | clean | 20 dB | 10 dB | 5 dB | 0 dB | score | input spikes clean -> 0 dB |
|---|---|---|---|---|---|---|---|
| **delta 10, range 30 (best)** | **93.9** | **92.9** | **88.7** | **82.2** | **69.1** | **85.4** | 483 -> 261 |
| delta 6, range 30 | 93.2 | 92.7 | 86.9 | 77.7 | 64.7 | 83.0 | 505 -> 581 |
| delta 14, range 30 | 93.2 | 91.3 | 83.6 | 71.6 | 55.2 | 79.0 | 459 -> 131 |
| delta 10, range 0 (default) | 88.5 | 80.0 | 62.9 | 53.0 | 42.1 | 65.3 | 983 -> 273 |
| mel + Poisson (reference, default) | 87.7 | 79.6 | 66.0 | 55.3 | 45.2 | 66.8 | 991 -> 1,335 |

All three 30 dB-range settings rank first to third. A 40 dB range helps less, and with no range
limit no threshold value gets close.

**Confirmed on the test set** (best setting retrained with seeds 0-2, tested once; mean +- s.d.):

| Model 2 | clean | 20 dB | 10 dB | 5 dB | 0 dB | total spikes clean -> 0 dB |
|---|---|---|---|---|---|---|
| cochlea, tuned (delta 10, range 30) | **91.9 +- 0.6** | **91.9 +- 0.4** | **89.1 +- 0.2** | **82.9 +- 1.0** | **70.0 +- 1.7** | 1,536 -> 798 |
| cochlea, default | 86.4 +- 1.1 | 80.7 +- 1.6 | 66.6 +- 1.2 | 55.9 +- 0.8 | 44.0 +- 0.9 | 2,220 -> 784 |
| mel + Poisson, default | 85.9 +- 0.8 | 77.5 +- 2.4 | 64.7 +- 2.7 | 56.7 +- 2.9 | 47.5 +- 2.3 | 1,967 -> 2,323 |

The test numbers match validation, so the setting is not overfitted to the validation set.

**Fairness check: mel got the same tuning budget.** Mel was given 9 settings too, on the same
protocol (`results/sweep_mel/`): Poisson rate gain (0.5, 0.75, 1.0) x its dynamic range
(`encoder.top_db` 30, 40, 80 dB, the counterpart of the cochlea's range limit). Its best,
gain 1.0 with a 30 dB range, scores 69.9 on validation (default 66.8): 92.2% clean but only
36.4% at 0 dB. For mel's Poisson code, a narrower range helps on clean audio and in mild noise but
hurts in heavy noise. For the cochlea's adaptive threshold it helps at every noise level. The
final comparison below uses both tuned encodings.

### Final comparison: both encodings tuned (`results/tuned/`)

Both encodings use their validation-selected settings: cochlea with delta 10 and range 30, mel +
Poisson with gain 1.0 and a 30 dB range. All three SNNs, seeds 0-2, trained on clean audio and
tested once. The non-spiking baselines (default log-mel features) are shown for reference.
Reproduce with:

```bash
python run_all.py --baselines --jobs 3 --encoding-set cochlea:encoder.delta_db=10 cochlea:encoder.range_db=30 mel:encoder.rate_gain=1.0 mel:encoder.top_db=30 --set out_dir=results/tuned/runs --figure-note "Tuned encoders (settings chosen on the validation set)."
```

`--baselines` with no names trains no baselines. The CNN and BiLSTM runs in `results/tuned/runs`
are copies of the main grid's, since their input does not change. Model 2's tuned cochlea runs are
the sweep's confirmation runs, which have the same settings. The `mel_adaptive` runs (under *What
does the work*) come from:

```bash
python run_all.py --models medium --encodings mel_adaptive --baselines --jobs 3 --encoding-set mel_adaptive:encoder.delta_db=10 mel_adaptive:encoder.range_db=30 --set out_dir=results/tuned/runs
```

**Test accuracy (%)** (bold: the better encoding where the gap exceeds the larger seed s.d.)

| model | input | clean | 20 dB | 10 dB | 5 dB | 0 dB |
|---|---|---|---|---|---|---|
| Model 1 (shallow) | cochlea, tuned | **92.1 +- 0.6** | **91.8 +- 0.3** | **88.5 +- 0.2** | **82.3 +- 0.8** | **70.0 +- 1.0** |
| | mel + Poisson, tuned | 91.1 +- 0.3 | 90.6 +- 0.5 | 72.2 +- 2.8 | 50.3 +- 1.2 | 35.8 +- 1.4 |
| Model 2 (medium) | cochlea, tuned | 91.9 +- 0.6 | **91.9 +- 0.4** | **89.1 +- 0.2** | **82.9 +- 1.0** | **70.0 +- 1.7** |
| | mel + Poisson, tuned | 92.2 +- 0.6 | 91.4 +- 0.1 | 73.1 +- 1.2 | 53.8 +- 0.8 | 36.9 +- 1.6 |
| Model 3 (deep) | cochlea, tuned | 90.9 +- 0.3 | 90.5 +- 0.3 | **87.2 +- 1.1** | **79.5 +- 2.6** | **67.0 +- 4.0** |
| | mel + Poisson, tuned | 91.1 +- 1.1 | 90.4 +- 0.5 | 70.5 +- 3.1 | 51.9 +- 1.9 | 35.5 +- 0.3 |
| CNN (non-spiking) | log-mel | 98.6 +- 0.1 | 97.6 +- 0.1 | 95.4 +- 0.8 | 92.4 +- 1.9 | 85.0 +- 4.1 |
| BiLSTM (non-spiking) | log-mel | 97.1 +- 0.2 | 95.1 +- 0.3 | 91.5 +- 0.6 | 86.9 +- 1.0 | 77.8 +- 2.3 |

**Spike cost** (total spikes per 1 s clip, input + network)

| model | cochlea, tuned: clean -> 10 dB -> 0 dB | mel + Poisson, tuned: clean -> 10 dB -> 0 dB | accuracy per 1k spikes at 0 dB |
|---|---|---|---|
| Model 1 | 1,722 -> 1,380 -> 930 | 1,296 -> 1,487 -> 2,499 | 0.76 vs 0.18 |
| Model 2 | 1,536 -> 1,212 -> 798 | 1,111 -> 1,382 -> 2,439 | 0.88 vs 0.18 |
| Model 3 | 1,983 -> 1,629 -> 1,155 | 1,629 -> 2,031 -> 2,760 | 0.59 vs 0.15 |

**Final verdict on the hypothesis** ("the cochlea encoding holds accuracy better in noise while
using fewer spikes"):

- **Accuracy in noise: strongly supported.** With both encodings tuned the same way, they are
  within about 1 point on clean audio and at 20 dB. In more noise the cochlea encoding is ahead
  on all three networks, by 16-17 points at 10 dB, 28-32 at 5 dB and 31-34 at 0 dB (70% vs 36%
  for Model 1). From clean to 0 dB it loses 22-24 points; mel + Poisson loses 55.
- **Fewer spikes: supported in noise, not in quiet.** From 10 dB down the cochlea encoding needs
  fewer total spikes. At 0 dB it uses 2.4-3.1x fewer, and gets 4.0-4.9x more accuracy per spike.
  On clean audio and at 20 dB the tuned mel code is sparser (about 200 input spikes per clip vs
  about 500), so the cochlea-fed networks spend 15-38% more spikes there.
- **What does the work.** On Model 2, the mel filterbank with the same tuned spike rule
  (`mel_adaptive`, delta 10, range 30) scores 90.7 / 88.0 / 67.9% (clean / 10 dB / 0 dB); the
  gammatone version scores 91.9 / 89.1 / 70.0%. About 31 of the 33-point lead at 0 dB comes from
  the auditory-nerve-style spike rule: adaptation to each channel's background, plus a limited
  dynamic range below the loudest sound. The gammatone filterbank adds a small, consistent
  1-2 points at every noise level.
- **Versus non-spiking baselines.** The tuned cochlea SNNs close much of the gap: 87-89% at
  10 dB vs 91.5% for the BiLSTM, and 67-70% at 0 dB vs 78% (BiLSTM) and 85% (CNN). They use
  0.12-0.39 M synaptic operations (accumulates) per clip, against the baselines' 9.6-14.7 M MACs.
- **Caveats.**
  - The settings were chosen on Model 2 with one seed and applied unchanged to Models 1 and 3.
    Validation and test agree closely.
  - The main grids trained on clean audio; a noise-trained check is under *Further analyses*.
  - The baselines use default features and were not tuned.

### Further analyses (`analyze.py`)

These checks test the final result further. Most re-test the saved models without retraining: they
use per-clip predictions for paired tests, two noises never used before, and a causal encoder. Two
are new training runs of Model 2: one trained with noise (`results/noise_trained/`), one trained
with the streaming encoder (`results/streaming/`). Every table is in each folder's `analysis.md`.
The numbers below are for the tuned encoders (`results/tuned/analysis.md`) unless stated.

```bash
python prepare_data.py --babble
```

```bash
python evaluate.py "results/tuned/runs/*" --noise-types white_noise pink_noise running_tap doing_the_dishes exercise_bike dude_miaowing babble --predictions --device cpu
```

```bash
python evaluate.py "results/tuned/runs/*" --streaming
```

```bash
python analyze.py --runs results/tuned/runs --streaming-trained results/streaming/runs
```

The other folders are re-tested and analysed the same way: `results/runs`,
`results/noise_trained/runs` and `results/streaming/runs`. Re-test the streaming runs with
`--device cuda`, the device they were trained on.

**1. Is the cochlea lead statistically real?** Every network hears exactly the same noisy clips,
so the encodings can be compared clip by clip. Each value below is cochlea minus mel + Poisson
accuracy in percentage points. It is the mean over 3 seeds x 5 noise types, with a 95% bootstrap
interval over the 1,655 test clips.

| cochlea - mel + Poisson | clean | 20 dB | 10 dB | 5 dB | 0 dB |
|---|---|---|---|---|---|
| Model 1 | +1.0 [-0.2, +2.1] | +1.2 [+0.3, +2.0] | +16.3 [+15.0, +17.7] | +32.0 [+30.4, +33.6] | +34.2 [+32.5, +35.9] |
| Model 2 | -0.4 [-1.4, +0.6] | +0.4 [-0.4, +1.2] | +16.0 [+14.8, +17.3] | +29.1 [+27.6, +30.6] | +33.2 [+31.4, +34.9] |
| Model 3 | -0.2 [-1.4, +0.9] | +0.1 [-0.7, +0.9] | +16.8 [+15.5, +18.0] | +27.7 [+26.1, +29.2] | +31.5 [+29.7, +33.3] |

- From 10 dB down the lead is far beyond chance on every network. McNemar's exact test was run on
  each seed x noise pair, with Holm correction. It is significant for 33 of 45 pairs at 10 dB, 37
  of 45 at 5 dB (one of them favours mel) and all 45 at 0 dB. On clean audio and at 20 dB, 1 of
  54 pairs is significant.
- The gammatone filterbank's own share (cochlea minus mel + adaptive, Model 2) is small but real:
  +1.1 to +2.1 points at every noise level, with intervals that exclude zero.
- With the untuned default settings (`results/analysis.md`), the tests confirm the mixed picture.
  The cochlea encoding is significantly ahead at 20 dB on Models 1-2 (+4.7 and +3.2 points).
  Mel + Poisson is significantly ahead at 0 dB on all three (+3.3 to +6.7). Per noise type the
  significant pairs split both ways (at 0 dB, 9 favour the cochlea and 27 mel).

**2. Two noises never used for any decision.** The dataset's sixth noise recording, a cat meowing
(`dude_miaowing`), was held back until now. `prepare_data.py --babble` also builds speech babble:
6 overlapping talkers saying 20 other Speech Commands words. Both are split 60 / 20 / 20 like the
other noises, and only the test part is used. Model 2, trained on clean audio (Models 1 and 3
behave the same; mean over 3 seeds):

| Model 2 | cat, 10 dB | cat, 5 dB | cat, 0 dB | babble, 10 dB | babble, 5 dB | babble, 0 dB |
|---|---|---|---|---|---|---|
| cochlea | 81.7 | **75.5** | **65.2** | 69.9 | 56.4 | 45.7 |
| mel + Poisson | 82.4 | 62.5 | 40.0 | **82.3** | **63.2** | 43.3 |
| mel + adaptive | 77.1 | 68.6 | 57.3 | 66.0 | 52.4 | 42.6 |
| CNN (non-spiking) | 95.5 | 92.7 | 85.9 | 93.9 | 85.7 | 69.9 |

- **Cat: the advantage carries over.** The cochlea encoding leads on all three networks, by
  11.5-13.6 points at 5 dB and 23.5-27.0 at 0 dB, significant for every seed. At 20 and 10 dB the
  two encodings are level.
- **Babble: it does not.** Mel + Poisson leads by 9-12 points at 10 dB and 4-7 at 5 dB; at 0 dB
  they are level. Babble is itself speech, with the same onsets and modulations as the keywords,
  so a threshold that adapts to a slowly changing background lets it through as foreground.
  Separating voices takes more than an auditory-nerve model: pitch, location, attention.
- The gammatone filterbank matters more on these noises than on the standard five. The cochlea
  encoding beats mel + adaptive by 5-8 points in the cat noise and 3-4 in babble, from 10 dB down.
- With the untuned default settings, the cochlea encoding is behind on both unseen noises at
  0 dB, by 6-13 points.

**3. Training with noise** (`results/noise_trained/`). Model 2 with both tuned encodings was
retrained with `--noise-aug 0.8`. Each training clip gets, with probability 0.8, the training part
of one of the 5 standard noises at a uniform 0-20 dB SNR. 3 seeds, same test as before:

```bash
python run_all.py --models medium --baselines --noise-aug 0.8 --jobs 3 --encoding-set cochlea:encoder.delta_db=10 cochlea:encoder.range_db=30 mel:encoder.rate_gain=1.0 mel:encoder.top_db=30 --set out_dir=results/noise_trained/runs
```

| Model 2, trained with noise | clean | 20 dB | 10 dB | 5 dB | 0 dB | total spikes clean -> 0 dB |
|---|---|---|---|---|---|---|
| cochlea, tuned | 91.9 +- 0.3 | 91.8 +- 0.2 | 91.0 +- 0.4 | **88.5 +- 0.7** | **82.3 +- 1.5** | 1,322 -> 789 |
| mel + Poisson, tuned | 91.4 +- 0.2 | 90.6 +- 0.2 | 89.4 +- 0.2 | 84.3 +- 1.1 | 72.0 +- 1.9 | 853 -> 1,300 |

- Noise training helps both encodings, mel the most. At 0 dB mel + Poisson rises from 36.9 to
  72.0%, and the cochlea from 70.0 to 82.3%. The cochlea lead shrinks but stays significant: +1.5
  points at 10 dB, +4.2 at 5 dB and +10.3 [+9.2, +11.3] at 0 dB (13 of 15 pairs). At 0 dB the
  cochlea network still uses 1.6x fewer spikes and 2.1x fewer SynOps.
- On the two unseen noises the lead is gone. The cat noise is level (within 2 points), and in
  babble mel + Poisson is 10-12 points ahead at 10 and 5 dB. After noise training, what remains of
  the advantage is specific to the noise types seen in training.

**4. A causal (streaming) encoder.** The offline encoders use three whole-clip quantities: the
20th-percentile warm start of the background, the clip's peak for the range limit, and mel's
min-max normalisation. A real-time keyword spotter cannot look ahead, so `earkws/streaming.py`
replaces each with a running estimate. These are a peak that decays by 0.05 dB per step, a running
floor and a running min / max. Each clip also gets 0.5 s of pre-roll: the same noise plus the
clip's own room tone, so the trackers settle before the word starts. The streaming-trained runs
come from:

```bash
python run_all.py --models medium --baselines --jobs 2 --device cuda --encoding-set cochlea:encoder.delta_db=10 cochlea:encoder.range_db=30 cochlea:encoder.streaming=True mel:encoder.rate_gain=1.0 mel:encoder.top_db=30 mel:encoder.streaming=True --set out_dir=results/streaming/runs
```

Model 2 (all three models in `analysis.md`):

| Model 2 | encoder: training -> test | clean | 10 dB | 5 dB | 0 dB | total spikes clean -> 0 dB |
|---|---|---|---|---|---|---|
| cochlea | offline -> offline | 91.9 +- 0.6 | 89.1 +- 0.2 | 82.9 +- 1.0 | 70.0 +- 1.7 | 1,536 -> 798 |
| | offline -> streaming | 80.1 +- 1.4 | 88.0 +- 0.5 | 82.7 +- 0.9 | 70.7 +- 2.0 | 1,816 -> 843 |
| | streaming -> streaming | 89.8 +- 0.4 | 82.5 +- 0.6 | 75.0 +- 0.2 | 62.3 +- 0.9 | 1,819 -> 905 |
| mel + Poisson | offline -> offline | 92.2 +- 0.6 | 73.1 +- 1.2 | 53.8 +- 0.8 | 36.9 +- 1.6 | 1,111 -> 2,439 |
| | offline -> streaming | 65.3 +- 0.7 | 41.8 +- 0.5 | 34.9 +- 0.1 | 30.5 +- 0.8 | 1,675 -> 3,252 |
| | streaming -> streaming | 88.3 +- 0.6 | 69.8 +- 0.5 | 56.8 +- 0.1 | 40.1 +- 1.4 | 1,404 -> 2,178 |

- **Same networks, causal encoder.** All three cochlea networks keep their noise robustness: from
  10 dB down they stay within about 2 points of offline. They lose 9-12 points on clean audio and
  3-5 at 20 dB. Mel + Poisson loses 24-37 points on clean audio and at 20 and 10 dB, because
  running normalisation gives a different code from the one its network learned.
- **Retrained with the streaming encoder** (3 seeds, GPU). Clean accuracy comes back: 89.8% for
  the cochlea, 88.3% for mel + Poisson. The cochlea stays well ahead in noise: +12.7 points at
  10 dB and +22.2 at 0 dB. In heavy noise, though, the offline-trained cochlea network run
  causally does better (70.7% vs 62.3% at 0 dB). One possible reason: the best epoch is chosen on
  clean validation clips, which rewards clean accuracy.
- The streaming-trained lead is significant from 20 dB down (+2.4 to +22.2 points, 15 of 15
  pairs at 0 dB; `results/streaming/analysis.md`). On the unseen noises it is +5.8 and +9.0
  points at 5 and 0 dB in the cat noise, and level in babble (within 3 points). At 0 dB the
  cochlea network needs 213 nJ per clip against 501 nJ for mel + Poisson.

**5. Energy per inference (estimate).** Operations are converted to energy with standard 45 nm
figures (Horowitz 2014). An accumulate costs 0.9 pJ: the SNNs pay one per synaptic event. A
multiply-accumulate costs 4.6 pJ: the SNNs pay one per membrane update, the baselines one per MAC.
Memory traffic is not counted.

| tuned | cochlea, clean -> 0 dB | mel + Poisson, clean -> 0 dB |
|---|---|---|
| Model 1 | 263 -> 170 nJ | 214 -> 355 nJ |
| Model 2 | 309 -> 192 nJ | 214 -> 436 nJ |
| Model 3 | 439 -> 293 nJ | 351 -> 561 nJ |
| CNN / BiLSTM (non-spiking) | 44,175 / 67,832 nJ | |

- Inside the network, the SNNs need 79-259x less energy than the CNN at 0 dB. At 0 dB the cochlea
  networks need about half as much as mel + Poisson; on clean audio they need 23-44% more.
- **The front end changes the end-to-end picture.** Computed digitally, a mel spectrogram costs
  about 0.6 M MACs (about 2,800 nJ) per clip. That is more than the SNN itself, but the CNN and
  BiLSTM need it too. A gammatone bank of 4 biquads per channel (Slaney 1993) costs about 11.8 M
  MACs (about 54,000 nJ), more than the whole CNN. With a digital front end, the cochlea path
  saves energy only inside the network. An end-to-end saving needs an analog or event-driven
  front end, such as a silicon cochlea (Chan, Liu & van Schaik 2007).

**6. What goes wrong at 0 dB** (mean of the 5 standard noises and all seeds;
`results/tuned/analysis/confusions_0dB.png`).
- The mel + Poisson networks collapse towards "yes". They label 53-64% of "no", "up" and "down"
  clips as "yes", and recognise only 6-9% of "no" clips. A likely reason: loud noise fills the
  high-frequency channels, which on clean audio only the /s/ of "yes" does.
- The cochlea networks keep "yes" and "up" at 84-95%. They lose most on "no" and "down"
  (34-53%), with the errors spread over the other words.

**Worth trying next.** These all fit the existing commands, but tune on the validation set, not
the test set:
- choose the best epoch on noisy validation clips, not clean ones (it matters most for the
  streaming and noise-trained runs);
- add a stage that tells one voice from many, for babble. For example, filter by modulation rate:
  babble from 6 talkers has weaker syllable-rate modulation than a single word;
- tune SNN training (epochs, width, readout) to narrow the gap to the CNN.

## Speed

The networks are small (21k-68k parameters), so the 100-step time loop dominates and a GPU helps
less than usual. On a Ryzen AI 9 HX 370 CPU with `--jobs 3`, an SNN epoch takes 8-23 s and a
30-epoch run 4-9 minutes. The full 24-run grid took about an hour. Streaming training cannot
cache the front end (the encoder runs on every batch), so it used the GPU: about 13 minutes per
Model 2 run, two at a time. Re-testing a run on all 7 noise types takes 10 s (mel) to 2 minutes
(cochlea) on the CPU.

## Troubleshooting

- **`CUDA error: unknown error`, or PyTorch suddenly finds no GPU:** on hybrid-graphics laptops
  the NVIDIA GPU can be switched off (e.g. an Eco / Optimized GPU mode, or a power-source change).
  Plug in, set the vendor GPU mode to Standard / dGPU, or restart; or just run with `--device cpu`.
- **"PDF export unavailable":** Windows Smart App Control can block a compiled fontTools
  module that matplotlib uses for PDFs; figures are then saved as PNG only.
- **`torchaudio.load` / torchcodec / FFmpeg errors:** not used here. WAVs are read with scipy, and
  torchaudio is only used for `MelSpectrogram`.

## Sharing and submitting

The project itself is about 36 MB: code, plus results with 18 MB of model weights and 4 MB of
per-clip predictions. Leave out `.venv/` (4.7 GB) and `data/` (2.8 GB); anyone can recreate them
with the *Setup* steps (add `python prepare_data.py --babble` for the babble noise). Saved run
configs store folder paths relative to the project, so the `results/` folder works on any
machine. `evaluate.py`, `run_all.py` and `sweep.py` recognise the finished runs there without
retraining. `.gitignore` already excludes the virtual environment, the data, and the model weights
(remove the `model.pt` line from it to share trained models through Git).

## Project layout

```
earkws/          config.py  data.py  gammatone.py  encoders.py  streaming.py  snn.py  baselines.py
                 models.py  engine.py  experiment.py  runner.py  plotting.py
prepare_data.py  train.py  run_all.py  sweep.py  evaluate.py  analyze.py  make_figures.py
Project_Guide.pdf  22-page guide: what was built, how it works, every result, how to run it
tests/           test_pipeline.py (35 tests on synthetic audio: filters, encoders, SNR mixing, models,
                 snnTorch equivalence, checkpoint resume, streaming causality, paired statistics)
```

| File | Role |
|---|---|
| `earkws/streaming.py` | causal encoder (running estimates instead of whole-clip ones), pre-roll, streaming test suite |
| `earkws/runner.py` | runs a list of configurations in parallel subprocesses, with pause, resume and a settings check |
| `sweep.py` | validation-set search over encoder settings, then a single confirmation on the test set |
| `evaluate.py` | re-tests saved models: other SNRs or noises, per-clip predictions, streaming |
| `analyze.py` | significance tests, unseen noise, energy estimate, error analysis, streaming tables |

## References

- Warden (2018), Speech Commands: a dataset for limited-vocabulary speech recognition.
- Patterson et al. (1992), Complex sounds and auditory images (gammatone filters).
- Glasberg & Moore (1990), Derivation of auditory filter shapes from notched-noise data (ERB scale).
- Cramer et al. (2020), The Heidelberg spiking data sets for the systematic evaluation of SNNs.
- Neftci, Mostafa & Zenke (2019), Surrogate gradient learning in spiking neural networks.
- Yin, Corradi & Bohte (2021), Accurate and efficient time-domain classification with adaptive SRNNs.
- Slaney (1993), An efficient implementation of the Patterson-Holdsworth auditory filter bank.
- Chan, Liu & van Schaik (2007), AER EAR: a matched silicon cochlea pair with address event
  representation interface.
- Horowitz (2014), Computing's energy problem (and what we can do about it), ISSCC.
- McNemar (1947), Note on the sampling error of the difference between correlated proportions or
  percentages.
- Holm (1979), A simple sequentially rejective multiple test procedure.
