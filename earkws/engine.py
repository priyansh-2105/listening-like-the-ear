"""Training and evaluation loops shared by every model, spiking or not.

The encoder runs in two stages: a deterministic front end (gammatone or mel -> level in dB) and a
spike rule. For clean training the front end of every training clip is computed once and cached;
each batch then gets a random time shift (in whole 10 ms frames) and fresh spikes from the rule.
With noise augmentation the front end runs on every batch, since the noise changes it.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Config
from .data import (NoiseBank, SpeechCommands, add_training_noise, mix_at_snr, random_frame_shift,
                   random_time_shift)
from .encoders import SpikeEncoder

STAT_KEYS = ("input_spikes", "network_spikes", "total_spikes", "synops")


class Logger:
    """Print and append to a log file."""

    def __init__(self, path: Path | None = None, quiet: bool = False):
        self.path, self.quiet = (Path(path) if path else None), quiet

    def __call__(self, msg: str = "") -> None:
        if not self.quiet:
            print(msg, flush=True)
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(msg + "\n")


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Pipeline(nn.Module):
    """Fixed (untrained) encoder + trainable network: waveform (B, N) -> (logits, stats)."""

    def __init__(self, encoder: SpikeEncoder, net: nn.Module, spiking: bool):
        super().__init__()
        self.encoder, self.net, self.spiking = encoder, net, spiking

    def network_input(self, level: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        """Spikes (T, B, C) for the SNNs, or normalised features (B, C, T) for the baselines."""
        if self.spiking:
            return self.encoder.spikes_from_level(level, generator)
        return self.encoder.features_from_level(level)

    def forward_level(self, level: torch.Tensor, generator: torch.Generator | None = None):
        x = self.network_input(level, generator)
        logits, stats = self.net(x)
        if self.spiking:
            stats["input_spikes"] = x.sum(dim=(0, 2))
        return logits, stats

    def forward(self, wav: torch.Tensor, generator: torch.Generator | None = None):
        return self.forward_level(self.encoder.level(wav), generator)

    def encode(self, wav: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        return self.network_input(self.encoder.level(wav), generator)


def device_of(pipe: Pipeline) -> torch.device:
    return next(pipe.net.parameters()).device


@torch.no_grad()
def compute_levels(pipe: Pipeline, x: torch.Tensor, batch_size: int = 256,
                   noise: torch.Tensor | None = None, snr_db: float | None = None) -> torch.Tensor:
    """Front-end output (N, C, T) of int16 clips ``x``, optionally mixed with ``noise`` at ``snr_db``."""
    device = device_of(pipe)
    out = []
    for i in range(0, len(x), batch_size):
        wav = x[i:i + batch_size].to(device).float() / 32768.0
        if noise is not None:
            wav = mix_at_snr(wav, noise[i:i + batch_size].to(device), snr_db)
        out.append(pipe.encoder.level(wav))
    return torch.cat(out)


@torch.no_grad()
def evaluate(pipe: Pipeline, levels: torch.Tensor, y: torch.Tensor, batch_size: int = 256,
             seed: int | None = None, keep_predictions: bool = False) -> dict:
    """Accuracy, confusion matrix and mean spikes / SynOps per clip, from front-end levels (N, C, T).

    ``seed`` fixes the Poisson draws, so every model with the same encoding sees the same spikes.
    With ``keep_predictions`` the result also holds each clip's predicted class (for paired tests).
    """
    pipe.eval()
    device = device_of(pipe)
    gen = torch.Generator(device=device).manual_seed(int(seed)) if seed is not None else None
    conf, sums, layer_sums = None, {}, {}
    preds = []
    for i in range(0, len(y), batch_size):
        logits, stats = pipe.forward_level(levels[i:i + batch_size].to(device), generator=gen)
        target = y[i:i + batch_size].to(device)
        if keep_predictions:
            preds.append(logits.argmax(1).to(torch.int8).cpu())
        k = logits.shape[1]
        if conf is None:
            conf = torch.zeros(k, k, dtype=torch.long, device=device)
        conf += torch.bincount(target * k + logits.argmax(1), minlength=k * k).view(k, k)
        for key in ("input_spikes", "network_spikes", "synops"):
            if key in stats:
                sums[key] = sums.get(key, 0.0) + stats[key].sum()
        for key, v in stats.get("layers", {}).items():
            layer_sums[key] = layer_sums.get(key, 0.0) + v.sum()
    n = len(y)
    out = {"acc": conf.diag().sum().item() / n}
    out.update({key: float(v) / n for key, v in sums.items()})
    if "input_spikes" in out:
        out["total_spikes"] = out["input_spikes"] + out["network_spikes"]
    if layer_sums:
        out["layer_spikes"] = {key: float(v) / n for key, v in layer_sums.items()}
    out["confusion"] = conf.tolist()
    if keep_predictions:
        out["predictions"] = torch.cat(preds).numpy()
    return out


def evaluate_waveforms(pipe: Pipeline, x: torch.Tensor, y: torch.Tensor, batch_size: int = 256,
                       noise: torch.Tensor | None = None, snr_db: float | None = None,
                       seed: int | None = None) -> dict:
    """``evaluate`` for int16 clips (optionally with noise)."""
    return evaluate(pipe, compute_levels(pipe, x, batch_size, noise, snr_db), y, batch_size, seed)


def save_atomic(obj, path: Path) -> None:
    """torch.save via a temporary file, so a stop mid-write never leaves a corrupt file behind."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def config_fingerprint(cfg: Config) -> str:
    """Hash of every setting that affects training (not device / threads / folder locations)."""
    d = cfg.to_dict()
    d.pop("out_dir", None)
    d.pop("run_name", None)
    d["data"] = {k: v for k, v in d["data"].items() if k != "root"}
    d["train"] = {k: v for k, v in d["train"].items() if k not in ("device", "threads")}
    return hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()


def _rng_state() -> dict:
    state = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng(state: dict) -> None:
    torch.set_rng_state(state["cpu"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def fit(cfg: Config, pipe: Pipeline, data: SpeechCommands, bank: NoiseBank, log=print,
        checkpoint: Path | None = None) -> dict:
    """Train with AdamW + one-cycle LR; keep the weights of the best (clean) validation epoch.

    With ``checkpoint``, the whole training state (weights, optimizer, LR schedule, best epoch so
    far, history and random-number state) is saved after every epoch. A run that was stopped then
    resumes after its last finished epoch and continues with the same random stream, so it ends
    with the same result as an uninterrupted run.
    """
    tc = cfg.train
    device = device_of(pipe)
    y_tr = data.y["train"].to(device)
    n, bs = len(y_tr), tc.batch_size
    steps = math.ceil(n / bs)
    params = [p for p in pipe.net.parameters() if p.requires_grad]
    groups = [{"params": [p for p in params if p.ndim >= 2], "weight_decay": tc.weight_decay},
              {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0}]   # no decay on biases / betas
    opt = torch.optim.AdamW(groups, lr=tc.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tc.lr, total_steps=tc.epochs * steps, pct_start=0.1)
    shift_frames = round(tc.time_shift_ms / cfg.encoder.hop_ms)

    streaming = cfg.encoder.streaming
    if streaming and tc.noise_aug_prob > 0:
        raise NotImplementedError("streaming training with noise augmentation is not implemented")
    cached = tc.noise_aug_prob <= 0 and not streaming
    t0 = time.time()
    if cached:
        levels_tr = compute_levels(pipe, data.x["train"], cfg.eval.batch_size)
    else:
        x_tr = data.x["train"].to(device)
    if streaming:                         # causal encoder on pre-roll + clip, every batch
        from .streaming import evaluate_streaming_suite, make_streaming_encoder, preroll_samples, with_preroll
        senc, n_pre = make_streaming_encoder(cfg, pipe.encoder), preroll_samples(cfg)
        max_shift = round(tc.time_shift_ms * cfg.data.sample_rate / 1000)
    else:
        levels_va = compute_levels(pipe, data.x["val"], cfg.eval.batch_size)
    y_va = data.y["val"].to(device)
    log(f"front end computed for {'train + ' if cached else ''}val in {time.time() - t0:.1f}s")

    best_acc, best_epoch, best_state, history, start = -1.0, 0, None, [], 1
    fingerprint = config_fingerprint(cfg)
    if checkpoint is not None and Path(checkpoint).exists():
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        same = state.get("fingerprint") == fingerprint
        if not same and "config" in state:     # settings compared with today's defaults for newer fields
            same = config_fingerprint(Config.from_dict(state["config"])) == fingerprint
        if same:
            pipe.net.load_state_dict(state["net"])
            opt.load_state_dict(state["opt"])
            sched.load_state_dict(state["sched"])
            best_acc, best_epoch, best_state = state["best_acc"], state["best_epoch"], state["best_state"]
            history, start = state["history"], state["epoch"] + 1
            _restore_rng(state["rng"])
            log(f"resumed from checkpoint: epochs 1-{state['epoch']} already done")
        else:
            log("found a checkpoint from different settings; ignoring it and starting fresh")

    t_start = time.time() - sum(h["seconds"] for h in history)
    for epoch in range(start, tc.epochs + 1):
        pipe.train()
        t0 = time.time()
        perm = torch.randperm(n, device=device)
        loss_sum = torch.zeros((), device=device)
        correct = torch.zeros((), device=device)
        for i in range(steps):
            idx = perm[i * bs:(i + 1) * bs]
            if streaming:
                x_in = senc(with_preroll(random_time_shift(x_tr[idx].float() / 32768.0, max_shift), n_pre))
                logits, stats = pipe.net(x_in)
                stats["input_spikes"] = x_in.sum(dim=(0, 2))
            else:
                if cached:
                    level = levels_tr[idx]
                else:
                    wav = add_training_noise(x_tr[idx].float() / 32768.0, bank, tc.noise_aug_prob, tc.noise_aug_snr)
                    level = pipe.encoder.level(wav)
                level = random_frame_shift(level, shift_frames, pipe.encoder.silence_level(level))
                logits, stats = pipe.forward_level(level)
            loss = F.cross_entropy(logits, y_tr[idx])
            if tc.spike_reg > 0 and "rate" in stats:
                loss = loss + tc.spike_reg * stats["rate"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if tc.grad_clip > 0:
                nn.utils.clip_grad_norm_(params, tc.grad_clip)
            opt.step()
            sched.step()
            loss_sum += loss.detach() * len(idx)
            correct += (logits.argmax(1) == y_tr[idx]).sum()

        if streaming:
            val = evaluate_streaming_suite(cfg, pipe, data, None, split="val", clean_only=True)[0]
        else:
            val = evaluate(pipe, levels_va, y_va, cfg.eval.batch_size, seed=cfg.eval.seed)
        rec = {"epoch": epoch, "loss": loss_sum.item() / n, "train_acc": correct.item() / n,
               "val_acc": val["acc"], "seconds": time.time() - t0}
        spikes = ""
        if "input_spikes" in val:
            rec.update(val_input_spikes=val["input_spikes"], val_network_spikes=val["network_spikes"])
            spikes = f" | spikes/clip in {val['input_spikes']:5.0f} net {val['network_spikes']:6.0f}"
        history.append(rec)
        if val["acc"] > best_acc:
            best_acc, best_epoch = val["acc"], epoch
            best_state = copy.deepcopy(pipe.net.state_dict())
        if checkpoint is not None:
            save_atomic({"fingerprint": fingerprint, "config": cfg.to_dict(), "epoch": epoch,
                         "net": pipe.net.state_dict(),
                         "opt": opt.state_dict(), "sched": sched.state_dict(), "best_acc": best_acc,
                         "best_epoch": best_epoch, "best_state": best_state, "history": history,
                         "rng": _rng_state()}, checkpoint)
        log(f"epoch {epoch:3d}/{tc.epochs} | loss {rec['loss']:.4f} | train {rec['train_acc']:.3f} | "
            f"val {val['acc']:.3f}{spikes} | {rec['seconds']:.1f}s")

    pipe.net.load_state_dict(best_state)
    return {"best_epoch": best_epoch, "best_val_acc": best_acc, "seconds": time.time() - t_start,
            "history": history}


def evaluate_test_suite(cfg: Config, pipe: Pipeline, data: SpeechCommands, bank: NoiseBank,
                        split: str | None = None, keep_predictions: bool = False) -> list[dict]:
    """A split's clips clean, then mixed with that split's part of every noise type at every SNR.

    ``split`` defaults to ``cfg.eval.split``: "test" for reported results, "val" for tuning, so a
    sweep never sees test clips or test noise. Noise offsets and Poisson draws are seeded per
    condition, so all models face identical inputs.
    """
    split = split or cfg.eval.split
    bs = cfg.eval.batch_size
    x, y = data.x[split], data.y[split]
    rows = [{"snr": "clean", "noise": "none",
             **evaluate(pipe, compute_levels(pipe, x, bs), y, bs, seed=cfg.eval.seed,
                        keep_predictions=keep_predictions)}]
    for k, noise_type in enumerate(cfg.data.noise_types):
        segments = bank.fixed(split, noise_type, len(y), x.shape[1], seed=cfg.eval.seed + k)
        for snr in cfg.eval.snrs:
            levels = compute_levels(pipe, x, bs, noise=segments, snr_db=float(snr))
            r = evaluate(pipe, levels, y, bs, seed=cfg.eval.seed + 1000 * (k + 1) + int(snr),
                         keep_predictions=keep_predictions)
            rows.append({"snr": snr, "noise": noise_type, **r})
    return rows


def summarize_by_snr(rows: list[dict]) -> list[dict]:
    """Average the test rows over noise types: one entry per SNR level (clean first)."""
    levels = ["clean"] + sorted({r["snr"] for r in rows if r["snr"] != "clean"}, reverse=True)
    out = []
    for snr in levels:
        sel = [r for r in rows if r["snr"] == snr]
        entry = {"snr": snr, "acc": float(np.mean([r["acc"] for r in sel]))}
        for key in STAT_KEYS:
            if key in sel[0]:
                entry[key] = float(np.mean([r[key] for r in sel]))
        out.append(entry)
    return out


def format_summary(summary: list[dict]) -> str:
    spiking = "total_spikes" in summary[0]
    head = f"{'SNR':>6s} {'acc':>7s}"
    if spiking:
        head += f" {'in spk':>8s} {'net spk':>8s} {'acc/1k spk':>11s} {'SynOps':>10s}"
    lines = [head]
    for e in summary:
        snr = "clean" if e["snr"] == "clean" else f"{e['snr']} dB"
        line = f"{snr:>6s} {e['acc']:7.4f}"
        if spiking:
            line += (f" {e['input_spikes']:8.0f} {e['network_spikes']:8.0f} "
                     f"{1000 * e['acc'] / max(e['total_spikes'], 1e-9):11.3f} {e['synops']:10.0f}")
        lines.append(line)
    return "\n".join(lines)
