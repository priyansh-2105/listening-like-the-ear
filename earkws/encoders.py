"""Input encodings: waveform (B, 16000) -> spikes (T, B, C) = (100, B, 32).

Path A, "cochlea" (the ear-inspired encoding)
    gammatone filterbank, 32 ch, order 4      basilar membrane: frequency analysis
    -> half-wave rectification                inner hair cells respond to one direction of motion
    -> temporal binning                       mean power in 20 ms windows every 10 ms = 100 steps
    -> log compression (dB)
    -> threshold spikes with adaptation       auditory nerve: every channel tracks its own background
                                              level and fires only when the sound rises above it

Path B, "mel" (the standard encoding)
    mel spectrogram, 32 bands, 20 ms / 10 ms  -> log + normalise to [0, 1] per clip
    -> Poisson rate coding                    one Bernoulli draw per step with p = intensity

Both paths share channel count, frequency range, window, hop, dynamic range and number of steps, so
the network sees inputs of identical shape and timing: only the encoding differs. The ablations in
``RECIPES`` recombine the parts (front end x spike rule) to show which ingredient matters.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

from .config import ENCODINGS, EncoderConfig
from .gammatone import GammatoneFilterbank

# name -> (front end, spike rule)
RECIPES = {
    "cochlea": ("gammatone", "adaptive"),        # Path A
    "mel": ("mel", "poisson"),                   # Path B
    "gammatone_rate": ("gammatone", "poisson"),  # ablation: is it the filterbank ...
    "mel_adaptive": ("mel", "adaptive"),         # ... or the spike rule?
    "cochlea_fixed": ("gammatone", "fixed"),     # ablation: is it the adaptation?
}
assert set(RECIPES) == set(ENCODINGS)


# --------------------------------------------------------------------------- helpers
def power_to_db(power: torch.Tensor, top_db: float = 80.0, amin: float = 1e-10) -> torch.Tensor:
    """Power (B, C, T) -> dB, floored at ``top_db`` below each clip's loudest bin."""
    db = 10.0 * torch.log10(power.clamp_min(amin))
    peak = db.amax(dim=(-2, -1), keepdim=True)
    return torch.maximum(db, peak - top_db)


def normalise01(level: torch.Tensor) -> torch.Tensor:
    """Per-clip min-max normalisation of a (B, C, T) level map to [0, 1]."""
    lo = level.amin(dim=(-2, -1), keepdim=True)
    hi = level.amax(dim=(-2, -1), keepdim=True)
    return (level - lo) / (hi - lo).clamp_min(1e-6)


def fit_steps(x: torch.Tensor, num_steps: int) -> torch.Tensor:
    """Crop or zero-pad the time axis (last) to exactly ``num_steps``."""
    t = x.shape[-1]
    return x[..., :num_steps] if t >= num_steps else F.pad(x, (0, num_steps - t))


# --------------------------------------------------------------------------- front ends
class GammatoneFrontend(nn.Module):
    """Cochleagram: waveform (B, N) -> level in dB per channel and 10 ms step (B, C, T)."""

    def __init__(self, cfg: EncoderConfig, sample_rate: int = 16000, chunk: int = 64):
        super().__init__()
        self.filterbank = GammatoneFilterbank(sample_rate, cfg.n_channels, cfg.f_min, cfg.f_max,
                                              cfg.gt_order, cfg.gt_ir_ms / 1000.0)
        win = round(cfg.win_ms * sample_rate / 1000)
        self.hop = round(cfg.hop_ms * sample_rate / 1000)
        w = torch.hann_window(win, periodic=True)
        self.register_buffer("window", (w / w.sum()).view(1, 1, -1), persistent=False)
        self.num_steps, self.top_db, self.chunk = cfg.num_steps, cfg.top_db, chunk

    def center_frequencies(self) -> np.ndarray:
        return self.filterbank.cfs.cpu().numpy()

    def power(self, wav: torch.Tensor) -> torch.Tensor:
        """Framed power (B, C, frames) for a waveform of any length, before the dB conversion."""
        half = self.window.shape[-1] // 2
        frames = []
        for part in wav.split(self.chunk):                  # bounded GPU memory for big batches
            motion = self.filterbank(part)                  # basilar membrane (b, C, N)
            hair_cell = torch.relu(motion)                  # half-wave rectification
            b, c, n = hair_cell.shape
            power = hair_cell.square().reshape(b * c, 1, n)
            # temporal binning: Hann-weighted mean power, windows centred every hop samples
            binned = F.conv1d(F.pad(power, (half, half)), self.window, stride=self.hop)
            frames.append(binned.reshape(b, c, -1))
        return torch.cat(frames)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        return power_to_db(fit_steps(self.power(wav), self.num_steps), self.top_db)


class MelFrontend(nn.Module):
    """Log-mel spectrogram (torchaudio): waveform (B, N) -> level in dB (B, C, T)."""

    def __init__(self, cfg: EncoderConfig, sample_rate: int = 16000):
        super().__init__()
        win = round(cfg.win_ms * sample_rate / 1000)
        hop = round(cfg.hop_ms * sample_rate / 1000)
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate, n_fft=cfg.n_fft, win_length=win, hop_length=hop,
            f_min=cfg.f_min, f_max=cfg.f_max, n_mels=cfg.n_channels, power=2.0, center=True)
        self.num_steps, self.top_db = cfg.num_steps, cfg.top_db
        self._f = (cfg.f_min, cfg.f_max, cfg.n_channels)

    def center_frequencies(self) -> np.ndarray:
        f_min, f_max, n = self._f
        to_mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)       # HTK scale, torchaudio default
        to_hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
        return to_hz(np.linspace(to_mel(f_min), to_mel(f_max), n + 2)[1:-1])

    def power(self, wav: torch.Tensor) -> torch.Tensor:
        """Mel power (B, C, frames) for a waveform of any length, before the dB conversion."""
        return self.mel(wav)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        return power_to_db(fit_steps(self.power(wav), self.num_steps), self.top_db)


# --------------------------------------------------------------------------- spike rules
class PoissonRate(nn.Module):
    """Path B rule: level -> [0, 1] intensity (per-clip min-max) -> one Bernoulli draw per step.

    Equivalent to ``snntorch.spikegen.rate(x, time_var_input=True)``, but takes an optional
    generator so evaluation draws are reproducible and identical for every model.
    """

    def __init__(self, gain: float = 1.0):
        super().__init__()
        self.gain = gain

    def forward(self, level: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        p = (normalise01(level) * self.gain).clamp(0.0, 1.0)
        return torch.bernoulli(p, generator=generator)


class AdaptiveThreshold(nn.Module):
    """Path A rule: auditory-nerve-like threshold spikes with per-channel adaptation.

    Each channel keeps an estimate of its own background level (dB). It is warm-started at a low
    quantile of the clip, as if the ear had already been listening to the background, then updated
    causally: it creeps up slowly while sound is present (tau_rise) and drops quickly when the level
    falls (tau_fall). A channel spikes at step t when its level exceeds background + delta_db.
    Steady noise raises the background, so it stops causing spikes; speech that rises above it still
    does. Deterministic: the same sound always produces the same spikes.

    With ``range_db > 0`` a channel must also be within ``range_db`` of the clip's peak level (a
    limited dynamic range, like a single auditory-nerve fibre). On quiet backgrounds that limit
    decides; in loud noise the adapted background does.
    """

    def __init__(self, delta_db: float = 10.0, floor_quantile: float = 0.2,
                 tau_rise_ms: float = 500.0, tau_fall_ms: float = 50.0, hop_ms: float = 10.0,
                 range_db: float = 0.0):
        super().__init__()
        self.delta_db, self.quantile, self.range_db = delta_db, floor_quantile, range_db
        self.a_rise = 1.0 - math.exp(-hop_ms / tau_rise_ms)
        self.a_fall = 1.0 - math.exp(-hop_ms / tau_fall_ms)

    def track(self, level: torch.Tensor, keep_background: bool = False):
        """Return spikes (B, C, T) and, if asked, the background trace (B, C, T) for plots."""
        background = torch.quantile(level, self.quantile, dim=-1)        # (B, C) warm start
        floor = None
        if self.range_db > 0:                                            # (B, 1): peak - range_db
            floor = level.amax(dim=(-2, -1))[:, None] - self.range_db
        spikes, trace = [], []
        for x in level.permute(2, 0, 1):                                 # one 10 ms step at a time
            if keep_background:
                trace.append(background)
            excess = x - background
            fire = excess > self.delta_db
            spikes.append(fire if floor is None else fire & (x > floor))
            # slow rise while the level is above the background, fast fall when it is below
            background = background + torch.where(excess > 0, excess * self.a_rise, excess * self.a_fall)
        spikes = torch.stack(spikes, dim=-1).to(level.dtype)
        return (spikes, torch.stack(trace, dim=-1)) if keep_background else (spikes, None)

    def forward(self, level: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        return self.track(level)[0]


class FixedThreshold(nn.Module):
    """Ablation rule: one threshold per clip (peak - fixed_db), no per-channel adaptation."""

    def __init__(self, range_db: float = 30.0):
        super().__init__()
        self.range_db = range_db

    def forward(self, level: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        peak = level.amax(dim=(-2, -1), keepdim=True)
        return (level > peak - self.range_db).to(level.dtype)


# --------------------------------------------------------------------------- encoder
class SpikeEncoder(nn.Module):
    """Front end + spike rule. Nothing here is learned: only the network behind it is trained."""

    def __init__(self, name: str, cfg: EncoderConfig, sample_rate: int = 16000):
        super().__init__()
        if name not in RECIPES:
            raise ValueError(f"unknown encoding {name!r}; choose from {list(RECIPES)}")
        frontend, rule = RECIPES[name]
        self.name, self.frontend_name, self.rule_name = name, frontend, rule
        self.frontend = (GammatoneFrontend(cfg, sample_rate) if frontend == "gammatone"
                         else MelFrontend(cfg, sample_rate))
        if rule == "adaptive":
            self.rule = AdaptiveThreshold(cfg.delta_db, cfg.floor_quantile, cfg.tau_rise_ms,
                                          cfg.tau_fall_ms, cfg.hop_ms, cfg.range_db)
        elif rule == "poisson":
            self.rule = PoissonRate(cfg.rate_gain)
        else:
            self.rule = FixedThreshold(cfg.fixed_db)
        self.n_channels, self.num_steps, self.top_db = cfg.n_channels, cfg.num_steps, cfg.top_db

    # The encoder is split in two stages so the (deterministic, costly) front end can be computed once
    # per clip and cached, while the spike rule (stochastic for Poisson) runs on every batch.
    @torch.no_grad()
    def level(self, wav: torch.Tensor) -> torch.Tensor:
        """Stage 1: (B, C, T) level in dB before spiking (cochleagram or log-mel spectrogram)."""
        return self.frontend(wav)

    def silence_level(self, level: torch.Tensor) -> torch.Tensor:
        """(B, 1, 1) level of digital silence for each clip (its floor, top_db below its peak)."""
        return level.amax(dim=(-2, -1), keepdim=True) - self.top_db

    @torch.no_grad()
    def spikes_from_level(self, level: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        """Stage 2: level (B, C, T) -> spikes (T, B, C), the diagram's reshape."""
        return self.rule(level, generator).permute(2, 0, 1).contiguous()

    @torch.no_grad()
    def features_from_level(self, level: torch.Tensor) -> torch.Tensor:
        """Non-spiking input for the CNN / LSTM baselines: (B, C, T) normalised to [0, 1]."""
        return normalise01(level)

    def features(self, wav: torch.Tensor) -> torch.Tensor:
        return self.features_from_level(self.level(wav))

    def forward(self, wav: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        return self.spikes_from_level(self.level(wav), generator)      # (T, B, C)


def build_encoder(name: str, cfg: EncoderConfig, sample_rate: int = 16000) -> SpikeEncoder:
    return SpikeEncoder(name, cfg, sample_rate)
