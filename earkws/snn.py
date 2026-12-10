"""Spiking networks: LIF neurons (snnTorch) trained with surrogate gradients through time.

All three models take spikes shaped (T, B, C) and end in the same readout: a linear layer into
non-spiking leaky-integrator neurons whose membrane potential is the class score. Every model also
reports per-clip spike counts and synaptic operations (SynOps = spikes x fan-out), the energy
proxies used in the report. The networks are the same for every encoding.

    Model 1, auditory nerve (shallow):   spikes -> recurrent LIF -> membrane readout -> class
    Model 2, primary cortex (medium):    spikes -> Conv1d + LIF -> MaxPool1d -> recurrent LIF -> readout
    Model 3, cortical hierarchy (deep):  spikes -> Conv1d + LIF -> MaxPool1d -> recurrent LIF x 2 -> readout

The Conv1d runs over time with the 32 frequency channels as input channels, i.e. each unit has a
spectro-temporal receptive field (32 channels x 50 ms), like neurons in primary auditory cortex.
It is causal, so the whole network could run on a live audio stream.
"""
from __future__ import annotations

import snntorch as snn
import torch
import torch.nn as nn
import torch.nn.functional as F
from snntorch import surrogate

from .config import NetConfig


class LIF(nn.Module):
    """A population of leaky integrate-and-fire neurons, with snnTorch's ``Leaky`` dynamics:

        U[t] = beta * U[t-1] + I[t] - S[t-1] * threshold        (reset by subtraction, one step late)
        S[t] = Heaviside(U[t] - threshold)                       (fast-sigmoid surrogate gradient)

    ``beta`` is per neuron, clamped to [0, 1] and learnable. ``impl="snntorch"`` calls
    ``snntorch.Leaky`` every step; ``impl="fast"`` runs the same equations with snnTorch's surrogate
    in a leaner loop, giving identical outputs about 2.4x faster (checked in tests/test_pipeline.py).
    With ``reset="none"`` the neurons only integrate (used by the readout).
    """

    def __init__(self, n: int, cfg: NetConfig, reset: str = "subtract"):
        super().__init__()
        self.impl, self.threshold, self.reset = cfg.neuron_impl, cfg.threshold, reset
        spike_grad = surrogate.fast_sigmoid(slope=cfg.surrogate_slope)
        beta = torch.full((n,), cfg.beta)
        if self.impl == "snntorch":
            self.leaky = snn.Leaky(beta=beta, learn_beta=cfg.learn_beta, threshold=cfg.threshold,
                                   spike_grad=spike_grad, reset_mechanism=reset)
        else:
            self.spike_grad = spike_grad
            if cfg.learn_beta:
                self.beta = nn.Parameter(beta)
            else:
                self.register_buffer("beta", beta)

    def step(self, current: torch.Tensor, mem: torch.Tensor, spk: torch.Tensor):
        """One time step: (current, previous membrane, previous spikes) -> (spikes, membrane)."""
        if self.impl == "snntorch":
            return self.leaky(current, mem)
        mem = self.beta.clamp(0, 1) * mem + current
        if self.reset == "subtract":
            mem = mem - spk.detach() * self.threshold
        return self.spike_grad(mem - self.threshold), mem

    def forward(self, current: torch.Tensor) -> torch.Tensor:
        """Drive the population with input current (T, B, N); return spikes (T, B, N)."""
        mem = torch.zeros_like(current[0])
        spk = torch.zeros_like(current[0])
        out = []
        for t in range(current.shape[0]):
            spk, mem = self.step(current[t], mem, spk)
            out.append(spk)
        return torch.stack(out)

    def membrane(self, current: torch.Tensor) -> torch.Tensor:
        """Membrane trace (T, B, N) for the same input (used by the non-spiking readout)."""
        mem = torch.zeros_like(current[0])
        spk = torch.zeros_like(current[0])
        trace = []
        for t in range(current.shape[0]):
            spk, mem = self.step(current[t], mem, spk)
            trace.append(mem)
        return torch.stack(trace)


def count(spikes: torch.Tensor) -> torch.Tensor:
    """Spikes per clip: (T, B, N) -> (B,)."""
    return spikes.sum(dim=(0, 2))


def time_maxpool(spikes: torch.Tensor, k: int) -> torch.Tensor:
    """MaxPool1d over time: (T, B, C) -> (T // k, B, C); a unit is on if it spiked in the window."""
    if k <= 1:
        return spikes
    return F.max_pool1d(spikes.permute(1, 2, 0), k).permute(2, 0, 1).contiguous()


class RecurrentLIF(nn.Module):
    """Recurrent LIF layer: I[t] = W x[t] + V S[t-1]."""

    def __init__(self, n_in: int, n_hidden: int, cfg: NetConfig):
        super().__init__()
        self.fc = nn.Linear(n_in, n_hidden)
        self.rec = nn.Linear(n_hidden, n_hidden, bias=False)
        self.lif = LIF(n_hidden, cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        current = self.fc(x)                       # feed-forward drive for all steps at once
        mem = torch.zeros_like(current[0])
        spk = torch.zeros_like(current[0])
        out = []
        for t in range(current.shape[0]):
            spk, mem = self.lif.step(current[t] + self.rec(spk), mem, spk)
            out.append(spk)
        return torch.stack(out)


class ConvLIF(nn.Module):
    """Spiking Conv1d + LIF: reshape (T, B, C) -> (B, C, T), causal temporal conv, LIF per step."""

    def __init__(self, n_in: int, n_out: int, kernel: int, cfg: NetConfig):
        super().__init__()
        self.conv = nn.Conv1d(n_in, n_out, kernel)
        self.kernel = kernel
        self.lif = LIF(n_out, cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = x.permute(1, 2, 0)                                   # (B, C, T)
        z = self.conv(F.pad(z, (self.kernel - 1, 0)))            # step t sees steps t-k+1 .. t
        return self.lif(z.permute(2, 0, 1).contiguous())


class SpikeDropout(nn.Module):
    """Dropout on spike trains with one mask per clip, shared across all time steps."""

    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p <= 0:
            return s
        keep = torch.bernoulli(torch.full_like(s[0], 1.0 - self.p))
        return s * keep / (1.0 - self.p)


class LIReadout(nn.Module):
    """Linear classifier into non-spiking leaky integrators; the membrane potential is the score."""

    def __init__(self, n_in: int, n_classes: int, cfg: NetConfig):
        super().__init__()
        self.fc = nn.Linear(n_in, n_classes)
        self.li = LIF(n_classes, cfg, reset="none")              # integrates, never resets
        self.mode = cfg.readout

    def membrane(self, s: torch.Tensor) -> torch.Tensor:
        return self.li.membrane(self.fc(s))                      # (T, B, K)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        trace = self.membrane(s)
        if self.mode == "max":
            return trace.max(dim=0).values
        if self.mode == "last":
            return trace[-1]
        return trace.mean(dim=0)


def _stats(layers: dict, synops: torch.Tensor, spikes: list) -> dict:
    return {
        "network_spikes": sum(layers.values()),                   # (B,)
        "synops": synops,                                         # (B,)
        "layers": layers,                                         # name -> (B,)
        "rate": torch.stack([s.mean() for s in spikes]).mean(),   # mean firing probability
    }


class ShallowSNN(nn.Module):
    """Model 1, auditory nerve (shallow): spiking input -> recurrent LIF -> membrane readout."""

    def __init__(self, n_in: int, n_classes: int, cfg: NetConfig):
        super().__init__()
        h = cfg.hidden
        self.rec = RecurrentLIF(n_in, h, cfg)
        self.drop = SpikeDropout(cfg.dropout)
        self.readout = LIReadout(h, n_classes, cfg)
        self.fan_in_layer, self.fan_rec = h, h + n_classes

    def forward(self, x: torch.Tensor):
        s = self.rec(x)
        logits = self.readout(self.drop(s))
        layers = {"rec": count(s)}
        synops = count(x) * self.fan_in_layer + layers["rec"] * self.fan_rec
        return logits, _stats(layers, synops, [s])


class MediumSNN(nn.Module):
    """Model 2, primary cortex (medium): Conv1d + LIF -> MaxPool1d -> recurrent LIF -> readout."""

    def __init__(self, n_in: int, n_classes: int, cfg: NetConfig):
        super().__init__()
        c, k, h = cfg.conv_channels, cfg.conv_kernel, cfg.hidden
        self.conv = ConvLIF(n_in, c, k, cfg)
        self.pool = cfg.pool
        self.rec = RecurrentLIF(c, h, cfg)
        self.drop = SpikeDropout(cfg.dropout)
        self.readout = LIReadout(h, n_classes, cfg)
        self.fan_input, self.fan_pooled, self.fan_rec = c * k, h, h + n_classes

    def forward(self, x: torch.Tensor):
        s1 = self.conv(x)
        p1 = time_maxpool(s1, self.pool)
        s2 = self.rec(p1)
        logits = self.readout(self.drop(s2))
        layers = {"conv": count(s1), "rec": count(s2)}
        synops = count(x) * self.fan_input + count(p1) * self.fan_pooled + layers["rec"] * self.fan_rec
        return logits, _stats(layers, synops, [s1, s2])


class DeepSNN(nn.Module):
    """Model 3, cortical hierarchy (deep): Conv1d + LIF -> MaxPool1d -> recurrent LIF 1 -> 2 -> readout."""

    def __init__(self, n_in: int, n_classes: int, cfg: NetConfig):
        super().__init__()
        c, k, h = cfg.conv_channels, cfg.conv_kernel, cfg.hidden
        self.conv = ConvLIF(n_in, c, k, cfg)
        self.pool = cfg.pool
        self.rec1 = RecurrentLIF(c, h, cfg)
        self.rec2 = RecurrentLIF(h, h, cfg)
        self.drop1 = SpikeDropout(cfg.dropout)
        self.drop2 = SpikeDropout(cfg.dropout)
        self.readout = LIReadout(h, n_classes, cfg)
        self.fan_input, self.fan_pooled = c * k, h
        self.fan_rec1, self.fan_rec2 = h + h, h + n_classes        # recurrent + next layer

    def forward(self, x: torch.Tensor):
        s1 = self.conv(x)
        p1 = time_maxpool(s1, self.pool)
        s2 = self.rec1(p1)
        s3 = self.rec2(self.drop1(s2))
        logits = self.readout(self.drop2(s3))
        layers = {"conv": count(s1), "rec1": count(s2), "rec2": count(s3)}
        synops = (count(x) * self.fan_input + count(p1) * self.fan_pooled
                  + layers["rec1"] * self.fan_rec1 + layers["rec2"] * self.fan_rec2)
        return logits, _stats(layers, synops, [s1, s2, s3])
