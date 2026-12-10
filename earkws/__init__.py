"""Listening Like the Ear: does cochlea-inspired spike encoding make keyword spotting robust to noise?

CS 525 Brain-Inspired Computing, Idea B. Modules:

- ``config``    every setting of a run, overridable from the command line
- ``data``      Speech Commands 4-word subset, background noise bank, SNR mixing
- ``gammatone`` ERB-spaced 4th-order gammatone filterbank (cochlear frequency analysis)
- ``encoders``  Path A (cochlea spikes), Path B (mel + Poisson spikes) and ablations
- ``snn``       Models 1-3: shallow / medium / deep spiking recurrent networks (snnTorch)
- ``baselines`` non-spiking CNN and BiLSTM references
- ``engine``    training and evaluation loops, spike / SynOp accounting
- ``experiment`` one complete run: train, test at every SNR, save metrics
- ``plotting``  figures for the report
"""

__version__ = "0.1.0"
