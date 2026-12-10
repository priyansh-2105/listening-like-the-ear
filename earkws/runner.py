"""Run a list of configurations one after another, or several at once as train.py subprocesses.

Shared by run_all.py and sweep.py. A run counts as finished once it has written metrics.json, and
an interrupted run resumes from its checkpoint, so a list can be stopped and restarted any time.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

from .config import PROJECT_ROOT, Config
from .engine import config_fingerprint


def is_done(cfg: Config) -> bool:
    return (cfg.run_dir / "metrics.json").exists()


def settings_changed(cfg: Config) -> bool:
    """True if a finished run in cfg's folder was trained with different settings."""
    saved = cfg.run_dir / "config.json"
    if not is_done(cfg) or not saved.exists():
        return False
    return config_fingerprint(Config.load(saved)) != config_fingerprint(cfg)


def check_unchanged(configs: list[Config], force: bool) -> bool:
    """Refuse (return False) when finished runs were made with other settings, unless forced."""
    changed = [c for c in configs if settings_changed(c)]
    if changed and not force:
        print(f"{len(changed)} finished run(s) in {Path(changed[0].out_dir)} were trained with different "
              f"settings, e.g. {changed[0].name}.\nUse a separate folder (--set out_dir=...) to keep them, "
              "or --force to retrain and overwrite them.")
        return False
    return True


def summary_line(cfg: Config) -> str:
    m = json.loads((cfg.run_dir / "metrics.json").read_text(encoding="utf-8"))
    acc = {str(e["snr"]): e["acc"] for e in m["summary"]}
    worst = [k for k in acc if k != "clean"][-1]
    split = m.get("eval_split", "test")
    tag = "" if split == "test" else f"{split}: "
    return f"{tag}clean {100 * acc['clean']:.1f}% | {worst} dB {100 * acc[worst]:.1f}%"


def run_configs(todo: list[Config], jobs: int = 1, pause_file: Path | None = None, log=print):
    """Train and evaluate every config in ``todo``; returns (failures, paused).

    With jobs > 1 each run is a ``train.py --config`` subprocess and the CPU threads are split
    between them. If ``pause_file`` appears, no new run starts and the running ones finish.
    Ctrl+C terminates running subprocesses (they resume from their checkpoints next time) and
    re-raises KeyboardInterrupt.
    """
    failures, paused, running = [], False, {}
    try:
        if jobs <= 1:
            from .data import load_speech_commands
            from .experiment import run_experiment
            data = None
            for i, cfg in enumerate(todo, 1):
                if pause_file is not None and pause_file.exists():
                    paused = True
                    break
                data = data or load_speech_commands(cfg.data)
                t0 = time.time()
                log(f"\n[{i}/{len(todo)}] {cfg.name}")
                try:
                    run_experiment(cfg, data=data)
                    log(f"[{i}/{len(todo)}] done {cfg.name}: {summary_line(cfg)} "
                        f"({(time.time() - t0) / 60:.1f} min)")
                except Exception as err:  # keep going; report at the end
                    failures.append((cfg.name, repr(err)))
                    log(f"[{i}/{len(todo)}] FAILED {cfg.name}: {err!r}")
        else:
            threads = max(1, torch.get_num_threads() // jobs)
            pending, done = list(todo), 0
            while running or (pending and not paused):
                if not paused and pause_file is not None and pause_file.exists():
                    paused = True
                    log(f"pause requested: starting no new runs, waiting for {len(running)} to finish")
                while not paused and pending and len(running) < jobs:
                    cfg = pending.pop(0)
                    cfg.run_dir.mkdir(parents=True, exist_ok=True)
                    cfg_file = cfg.run_dir / "config.json"
                    cfg.save(cfg_file)                      # the subprocess loads exactly this config
                    out = open(cfg.run_dir / "stdout.txt", "a", encoding="utf-8")
                    cmd = [sys.executable, str(PROJECT_ROOT / "train.py"), "--config", str(cfg_file),
                           "--set", f"train.threads={threads}"]
                    proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, cwd=PROJECT_ROOT,
                                            env={**os.environ, "PYTHONIOENCODING": "utf-8"})
                    running[proc] = (cfg, out, time.time())
                    log(f"started {cfg.name} ({threads} CPU threads)")
                time.sleep(5)
                for proc in [p for p in running if p.poll() is not None]:
                    cfg, out, t0 = running.pop(proc)
                    out.close()
                    done += 1
                    if proc.returncode == 0:
                        log(f"[{done}/{len(todo)}] done {cfg.name}: {summary_line(cfg)} "
                            f"({(time.time() - t0) / 60:.1f} min)")
                    else:
                        failures.append((cfg.name, f"exit code {proc.returncode}, see {cfg.run_dir / 'stdout.txt'}"))
                        log(f"[{done}/{len(todo)}] FAILED {cfg.name} (see {cfg.run_dir / 'stdout.txt'})")
    except KeyboardInterrupt:
        for proc in running:
            proc.terminate()
        raise
    return failures, paused
