"""Streaming (causal) spike encoders, for an always-listening keyword detector.

The offline encoders look at a whole 1 s clip. The dB floor and the cochlea's range limit use the
clip's peak level, the cochlea background is warm-started at the clip's 20th-percentile level, and
mel's normalisation uses the clip's minimum and maximum. A device that is always listening cannot
see the future, so here each of those is a running estimate that only uses the past:

    peak[t]          = max(peak[t-1] - decay, loudest channel at t)    (slowly decaying peak hold)
    level floor      = peak[t] - top_db
    cochlea          background tracker started on the first pre-roll frame; range limit vs peak[t]
    mel + Poisson    intensity = (level - floor) / (peak - floor), floor = max(running min, peak - top_db)

Each clip is preceded by a 0.5 s pre-roll: the same background noise plus the clip's own room
tone, like the audio such a device would have heard just before the word. The network still sees
the same 100 steps of 10 ms. The analysis window centred on each step looks 10 ms ahead, the usual
frame latency.
"""
from __future__ import annotations

import torch

from .config import Config
from .data import NoiseBank, SpeechCommands
from .encoders import AdaptiveThreshold, PoissonRate, SpikeEncoder, fit_steps


def room_tone(clean: torch.Tensor, n: int, window: int = 1600, quantile: float = 0.2) -> torch.Tensor:
    """(B, N) clips -> (B, n) pre-roll of each clip's background, mirror-tiled.

    The background is the 100 ms window at the ``quantile`` of the clip's window energies (the
    same statistic the offline encoder warm-starts from). The quietest window can be near-silent
    and would make the background estimate start far too low.
    """
    b, length = clean.shape
    frames = clean[:, : (length // window) * window].reshape(b, -1, window)
    energy = frames.pow(2).mean(dim=-1)                                        # (B, windows)
    rank = int(round(quantile * (energy.shape[1] - 1)))
    pick = energy.argsort(dim=1)[:, rank]
    w = frames[torch.arange(b, device=clean.device), pick]
    tile = torch.cat([w, w.flip(-1)], dim=-1)                  # mirroring avoids clicks at the seams
    reps = -(-n // tile.shape[-1])
    return tile.repeat(1, reps)[:, :n]


class StreamingEncoder:
    """Causal version of a SpikeEncoder: running estimates only, over pre-roll + clip."""

    def __init__(self, encoder: SpikeEncoder, preroll_frames: int, peak_decay_db: float = 0.05):
        self.encoder, self.preroll, self.decay = encoder, preroll_frames, peak_decay_db

    @torch.no_grad()
    def __call__(self, wav: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        """(B, pre-roll + clip samples) -> spikes (T, B, C) for the clip's T steps."""
        enc, rule = self.encoder, self.encoder.rule
        steps = self.preroll + enc.num_steps
        level = 10.0 * torch.log10(fit_steps(enc.frontend.power(wav), steps).clamp_min(1e-10))
        peak = level[..., 0].amax(dim=1)                                  # (B,)
        background = run_min = None
        out = []
        for t in range(steps):
            x = level[..., t]                                             # (B, C)
            peak = torch.maximum(peak - self.decay, x.amax(dim=1))
            x = torch.maximum(x, (peak - enc.top_db)[:, None])            # running dB floor
            if isinstance(rule, AdaptiveThreshold):
                if background is None:
                    background = x.clone()
                excess = x - background
                fire = excess > rule.delta_db
                if rule.range_db > 0:
                    fire = fire & (x > (peak - rule.range_db)[:, None])
                background = background + torch.where(excess > 0, excess * rule.a_rise, excess * rule.a_fall)
                spikes = fire.to(level.dtype)
            elif isinstance(rule, PoissonRate):
                low = x.amin(dim=1)
                run_min = low if run_min is None else torch.minimum(run_min, low)
                floor = torch.maximum(run_min, peak - enc.top_db)
                p = ((x - floor[:, None]) / (peak - floor).clamp_min(1e-6)[:, None] * rule.gain).clamp(0, 1)
                spikes = torch.bernoulli(p, generator=generator)
            else:                                                         # FixedThreshold
                spikes = (x > (peak - rule.range_db)[:, None]).to(level.dtype)
            if t >= self.preroll:
                out.append(spikes)
        return torch.stack(out)                                           # (T, B, C)


def preroll_samples(cfg: Config) -> int:
    """Pre-roll length in samples, rounded to whole 10 ms frames."""
    hop = round(cfg.encoder.hop_ms * cfg.data.sample_rate / 1000)
    return int(round(cfg.encoder.preroll_ms / cfg.encoder.hop_ms)) * hop


def make_streaming_encoder(cfg: Config, encoder: SpikeEncoder) -> StreamingEncoder:
    return StreamingEncoder(encoder, int(round(cfg.encoder.preroll_ms / cfg.encoder.hop_ms)))


def with_preroll(clean: torch.Tensor, n_pre: int) -> torch.Tensor:
    """Clean clips (B, N) -> (B, n_pre + N): room-tone pre-roll followed by the clip."""
    return torch.cat([room_tone(clean, n_pre), clean], dim=1)


@torch.no_grad()
def evaluate_streaming_suite(cfg: Config, pipe, data: SpeechCommands, bank: NoiseBank | None,
                             split: str | None = None, keep_predictions: bool = False,
                             clean_only: bool = False) -> list[dict]:
    """The usual suite (clean + every noise type x SNR), with causal encoding and a pre-roll.

    SNR is measured on the 1 s clip; the same noise gain carries on into the pre-roll.
    """
    from .engine import device_of
    split = split or cfg.eval.split
    device = device_of(pipe)
    pipe.eval()
    n_pre = preroll_samples(cfg)
    enc = make_streaming_encoder(cfg, pipe.encoder)
    x, y = data.x[split], data.y[split]
    bs, n, k_classes = cfg.eval.batch_size, x.shape[1], len(cfg.data.words)
    conditions = [("none", "clean", None)]
    if not clean_only:
        conditions += [(t, snr, k) for k, t in enumerate(cfg.data.noise_types) for snr in cfg.eval.snrs]
    segments, rows = {}, []
    for noise, snr, k in conditions:
        if k is not None and noise not in segments:
            segments[noise] = bank.fixed(split, noise, len(y), n_pre + n, seed=cfg.eval.seed + k)
        seed = cfg.eval.seed if k is None else cfg.eval.seed + 1000 * (k + 1) + int(snr)
        gen = torch.Generator(device=device).manual_seed(seed)
        conf = torch.zeros(k_classes, k_classes, dtype=torch.long, device=device)
        sums = {"input_spikes": 0.0, "network_spikes": 0.0, "synops": 0.0}
        preds = []
        for i in range(0, len(y), bs):
            clean = x[i:i + bs].to(device).float() / 32768.0
            wav = torch.cat([room_tone(clean, n_pre), clean], dim=1)
            if k is not None:
                seg = segments[noise][i:i + bs].to(device)
                p_signal = clean.pow(2).mean(dim=-1, keepdim=True)
                p_noise = seg[:, n_pre:].pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-12)
                wav = wav + torch.sqrt(p_signal / (p_noise * 10.0 ** (float(snr) / 10.0))) * seg
            spikes = enc(wav, gen)
            logits, stats = pipe.net(spikes)
            target = y[i:i + bs].to(device)
            conf += torch.bincount(target * k_classes + logits.argmax(1),
                                   minlength=k_classes * k_classes).view(k_classes, k_classes)
            sums["input_spikes"] += float(spikes.sum())
            sums["network_spikes"] += float(stats["network_spikes"].sum())
            sums["synops"] += float(stats["synops"].sum())
            if keep_predictions:
                preds.append(logits.argmax(1).to(torch.int8).cpu())
        m = len(y)
        row = {"snr": snr, "noise": noise, "acc": conf.diag().sum().item() / m,
               **{key: v / m for key, v in sums.items()}, "confusion": conf.tolist()}
        row["total_spikes"] = row["input_spikes"] + row["network_spikes"]
        if keep_predictions:
            row["predictions"] = torch.cat(preds).numpy()
        rows.append(row)
    return rows
