"""One complete run: build the pipeline, train, test at every SNR and noise type, save everything.

Output folder ``results/runs/<run name>/``:
    config.json   resolved settings        log.txt       training log
    model.pt      best network weights      metrics.json  test results for every condition
    checkpoint.pt (only while training)    lets a stopped run resume after its last finished epoch
"""
from __future__ import annotations

import json
import os
import platform
from pathlib import Path

import torch

from .baselines import count_macs
from .config import Config
from .data import NoiseBank, SpeechCommands, load_speech_commands
from .encoders import build_encoder
from .engine import (Logger, Pipeline, evaluate_test_suite, fit, format_summary, pick_device,
                     save_atomic, set_seed, summarize_by_snr)
from .models import DESCRIPTIONS, build_model, count_params


def build_pipeline(cfg: Config, n_classes: int) -> Pipeline:
    encoder = build_encoder(cfg.encoding, cfg.encoder, cfg.data.sample_rate)
    net = build_model(cfg.model, cfg.encoder.n_channels, n_classes, cfg.net)
    return Pipeline(encoder, net, cfg.spiking)


def load_run(run_dir: Path | str, device: str = "auto") -> tuple[Config, Pipeline]:
    """Rebuild a trained pipeline from its run folder."""
    run_dir = Path(run_dir)
    cfg = Config.load(run_dir / "config.json")
    dev = pick_device(device)
    pipe = build_pipeline(cfg, len(cfg.data.words)).to(dev)
    pipe.net.load_state_dict(torch.load(run_dir / "model.pt", map_location=dev))
    pipe.eval()
    return cfg, pipe


def run_experiment(cfg: Config, data: SpeechCommands | None = None, quiet: bool = False) -> dict:
    cfg.validate()
    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = run_dir / "checkpoint.pt"
    if not checkpoint.exists():
        (run_dir / "log.txt").unlink(missing_ok=True)       # fresh run, fresh log; a resumed run appends
    log = Logger(run_dir / "log.txt", quiet)
    cfg.save(run_dir / "config.json")

    device = pick_device(cfg.train.device)
    if cfg.train.threads > 0:
        torch.set_num_threads(cfg.train.threads)
    set_seed(cfg.seed)
    data = data or load_speech_commands(cfg.data)
    bank = NoiseBank(data.noise, cfg.data.noise_types, cfg.data.noise_split, device)
    pipe = build_pipeline(cfg, len(data.words)).to(device)
    n_params = count_params(pipe.net)
    macs = None if cfg.spiking else count_macs(pipe.net, cfg.encoder.n_channels, cfg.encoder.num_steps)

    protocol = ("clean training" if cfg.train.noise_aug_prob == 0
                else f"multi-condition training (p={cfg.train.noise_aug_prob}, SNR {cfg.train.noise_aug_snr} dB)")
    log(f"=== {cfg.name}: {DESCRIPTIONS[cfg.model]} | input '{cfg.encoding}' | {n_params:,} params"
        + (f" | {macs:,} MACs/clip" if macs else ""))
    log(f"    {protocol} | {cfg.train.epochs} epochs | device {device}"
        + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""))

    train_info = fit(cfg, pipe, data, bank, log, checkpoint=checkpoint)
    save_atomic(pipe.net.state_dict(), run_dir / "model.pt")
    split = cfg.eval.split
    log(f"best epoch {train_info['best_epoch']} (val acc {train_info['best_val_acc']:.4f}), "
        f"trained in {train_info['seconds'] / 60:.1f} min; evaluating on the {split} set at every "
        "SNR / noise type ...")

    if cfg.encoder.streaming:
        from .streaming import evaluate_streaming_suite
        rows = evaluate_streaming_suite(cfg, pipe, data, bank, split)
    else:
        rows = evaluate_test_suite(cfg, pipe, data, bank, split)
    summary = summarize_by_snr(rows)
    metrics = {
        "run": cfg.name, "model": cfg.model, "encoding": cfg.encoding, "seed": cfg.seed,
        "spiking": cfg.spiking, "noise_aug": cfg.train.noise_aug_prob,
        "params": n_params, "macs": macs, "train": train_info, "summary": summary,
        "eval_split": split, split: rows,
        "env": {"device": str(device), "torch": torch.__version__, "python": platform.python_version()},
    }
    tmp = run_dir / "metrics.json.tmp"                       # atomic: a run is "done" only when complete
    tmp.write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    os.replace(tmp, run_dir / "metrics.json")
    checkpoint.unlink(missing_ok=True)
    log(f"{split} results (mean over noise types):\n" + format_summary(summary))
    return metrics
