"""Gammatone filterbank: the classic model of cochlear frequency analysis (Patterson et al., 1992).

Each channel models one place on the basilar membrane, with impulse response

    g(t) = t^(n-1) * exp(-2*pi*b*t) * cos(2*pi*fc*t),    t >= 0,   n = 4,   b = 1.019 * ERB(fc)

where ERB(f) = 24.7 * (4.37 f / 1000 + 1) Hz is the equivalent rectangular bandwidth of the human
auditory filter (Glasberg & Moore, 1990). Centre frequencies are evenly spaced on the ERB-rate scale,
so channels are dense and narrow at low frequencies and sparse and wide at high ones, as in the ear.
With 32 channels between 50 Hz and 7.6 kHz the spacing is almost exactly one ERB.

The filters are applied as a single FFT convolution for all channels at once, which is fast on a GPU.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.fft import next_fast_len


def erb(f):
    """Equivalent rectangular bandwidth (Hz) of the auditory filter centred at ``f`` Hz."""
    return 24.7 * (4.37e-3 * np.asarray(f, dtype=np.float64) + 1.0)


def hz_to_erb_rate(f):
    """Number of ERBs below ``f`` Hz (the ERB-rate scale)."""
    return 21.4 * np.log10(4.37e-3 * np.asarray(f, dtype=np.float64) + 1.0)


def erb_rate_to_hz(e):
    return (10.0 ** (np.asarray(e, dtype=np.float64) / 21.4) - 1.0) / 4.37e-3


def erb_space(f_min: float, f_max: float, n: int) -> np.ndarray:
    """``n`` centre frequencies evenly spaced on the ERB-rate scale, from low to high."""
    return erb_rate_to_hz(np.linspace(hz_to_erb_rate(f_min), hz_to_erb_rate(f_max), n))


def gammatone_impulse_responses(cfs, sample_rate: int, order: int = 4, duration_s: float = 0.128) -> np.ndarray:
    """FIR versions (C, L) of the gammatone filters, each scaled to 0 dB gain at its centre frequency."""
    cfs = np.asarray(cfs, dtype=np.float64)
    t = np.arange(int(round(duration_s * sample_rate))) / sample_rate
    b = 1.019 * erb(cfs)
    envelope = t[None, :] ** (order - 1) * np.exp(-2.0 * np.pi * b[:, None] * t[None, :])
    ir = envelope * np.cos(2.0 * np.pi * cfs[:, None] * t[None, :])
    gain_at_cf = np.abs(np.sum(ir * np.exp(-2j * np.pi * cfs[:, None] * t[None, :]), axis=1))
    return ir / gain_at_cf[:, None]


class GammatoneFilterbank(torch.nn.Module):
    """waveform (B, N) -> basilar-membrane motion (B, C, N), one causal filter per channel."""

    def __init__(self, sample_rate: int = 16000, n_channels: int = 32, f_min: float = 50.0,
                 f_max: float = 7600.0, order: int = 4, duration_s: float = 0.128):
        super().__init__()
        cfs = erb_space(f_min, f_max, n_channels)
        ir = gammatone_impulse_responses(cfs, sample_rate, order, duration_s)
        self.sample_rate = sample_rate
        self.register_buffer("cfs", torch.tensor(cfs, dtype=torch.float32), persistent=False)
        self.register_buffer("ir", torch.tensor(ir, dtype=torch.float32), persistent=False)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        n = wav.shape[-1]
        n_fft = next_fast_len(n + self.ir.shape[-1] - 1, real=True)      # linear (not circular) convolution
        spectrum = torch.fft.rfft(wav, n=n_fft)[:, None, :] * torch.fft.rfft(self.ir, n=n_fft)
        return torch.fft.irfft(spectrum, n=n_fft)[..., :n]
