"""Run the experiment grid from the proposal, skipping runs that already finished, then make figures.

    python run_all.py                          # 3 SNNs x {cochlea, mel} + CNN / BiLSTM baselines, seeds 0 1 2
    python run_all.py --seeds 0 --epochs 10    # quick first pass
    python run_all.py --ablations              # + gammatone_rate, mel_adaptive, cochlea_fixed on Model 2
    python run_all.py --jobs 3                 # train 3 runs at once (CPU threads are split between them)
    python run_all.py --noise-aug 0.8          # multi-condition training instead of clean training
    python run_all.py --dry-run                # list what would run
    python run_all.py --baselines --encoding-set cochlea:encoder.range_db=30 --set out_dir=results/tuned/runs
                                               # per-encoding settings, in a separate folder

Pausing and resuming:
    python run_all.py --pause                  # (from a second terminal) finish current runs, then stop
    Ctrl+C                                     # stop now; each run resumes from its last finished epoch
    python run_all.py --jobs 3                 # run the same command again to continue

Each run writes results/runs/<name>/metrics.json when it is complete, and checkpoint.pt after every
epoch while it trains. Finished runs are skipped and interrupted runs resume, so the grid can be
stopped and restarted at any time. If finished runs in the folder were made with other settings,
the grid stops and says so instead of mixing them. Figures and tables are rebuilt at the end.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from earkws.config import BASELINE_MODELS, ENCODINGS, SPIKING_MODELS, Config
from earkws.runner import check_unchanged, is_done, run_configs

ABLATIONS = ("gammatone_rate", "mel_adaptive", "cochlea_fixed")


def build_jobs(args) -> list[Config]:
    jobs = []
    per_encoding: dict[str, list[str]] = {}
    for item in args.encoding_set:
        enc, sep, assignment = item.partition(":")
        if not sep or enc not in ENCODINGS or "=" not in assignment:
            raise SystemExit(f"--encoding-set expects ENCODING:KEY=VALUE, got {item!r}")
        per_encoding.setdefault(enc, []).append(assignment)

    def add(model, encoding, seed):
        cfg = Config(model=model, encoding=encoding, seed=seed)
        if args.epochs:
            cfg.train.epochs = args.epochs
        if args.noise_aug:
            cfg.train.noise_aug_prob = args.noise_aug
        if args.device:
            cfg.train.device = args.device
        cfg.override(list(args.set) + per_encoding.get(encoding, []))
        jobs.append(cfg.validate())

    for seed in args.seeds:
        for model in args.models:
            for enc in args.encodings:
                add(model, enc, seed)
        for model in args.baselines:
            add(model, args.baseline_input, seed)
        if args.ablations:
            for enc in ABLATIONS:
                add(args.ablation_model, enc, seed)
    return jobs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=list(SPIKING_MODELS), choices=SPIKING_MODELS)
    p.add_argument("--encodings", nargs="+", default=["cochlea", "mel"], choices=ENCODINGS)
    p.add_argument("--baselines", nargs="*", default=list(BASELINE_MODELS), choices=BASELINE_MODELS)
    p.add_argument("--baseline-input", default="mel", choices=ENCODINGS,
                   help="front end the non-spiking baselines read (default: mel, as in the proposal)")
    p.add_argument("--ablations", action="store_true", help=f"also run {', '.join(ABLATIONS)}")
    p.add_argument("--ablation-model", default="medium", choices=SPIKING_MODELS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--epochs", type=int, help="override training epochs (default 30)")
    p.add_argument("--noise-aug", type=float, default=0.0, metavar="P",
                   help="multi-condition training: mix training noise into a fraction P of clips")
    p.add_argument("--device", help="auto | cuda | cpu (default auto)")
    p.add_argument("--jobs", type=int, default=1, help="runs to train in parallel (default 1)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides for every run")
    p.add_argument("--encoding-set", nargs="*", default=[], metavar="ENCODING:KEY=VALUE",
                   help="override a setting only for runs with that encoding (baselines use their "
                        "input's), e.g. cochlea:encoder.range_db=30 mel:encoder.rate_gain=0.75")
    p.add_argument("--figure-note", default="", help="text prefixed to every figure subtitle")
    p.add_argument("--force", action="store_true", help="re-run even if metrics.json exists")
    p.add_argument("--pause", action="store_true",
                   help="ask a grid that is already running to finish its current runs and stop")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-figures", action="store_true")
    args = p.parse_args()

    jobs = build_jobs(args)
    runs_dir = Path(jobs[0].out_dir)
    pause = runs_dir / "PAUSE"
    if args.pause:
        runs_dir.mkdir(parents=True, exist_ok=True)
        pause.touch()
        print(f"pause requested: the running grid finishes the runs it has started, then stops "
              f"(flag file {pause}).\nRun your run_all.py command again to continue.")
        return
    pause.unlink(missing_ok=True)             # starting again clears an old pause request
    if not check_unchanged(jobs, args.force):
        sys.exit(1)

    todo = [c for c in jobs if args.force or not is_done(c)]
    print(f"{len(jobs)} runs in the grid, {len(jobs) - len(todo)} already done, {len(todo)} to train "
          f"({args.jobs} at a time)")
    for c in todo:
        resume = " (resumes from its checkpoint)" if (c.run_dir / "checkpoint.pt").exists() and not args.force else ""
        print(f"  - {c.name}{resume}")
    if args.dry_run or not todo:
        if not todo and not args.no_figures and not args.dry_run:
            make_figures(runs_dir, args.figure_note)
        return
    if args.force:
        for c in todo:
            (c.run_dir / "checkpoint.pt").unlink(missing_ok=True)

    t_grid = time.time()
    try:
        failures, paused = run_configs(todo, args.jobs, pause)
    except KeyboardInterrupt:
        print("\nstopped. Finished runs are kept and interrupted runs resume from their last finished "
              "epoch: run the same command again to continue.")
        return

    left = sum(not is_done(c) for c in jobs)
    minutes = (time.time() - t_grid) / 60
    if paused:
        pause.unlink(missing_ok=True)
        print(f"\npaused after {minutes:.1f} min with {left} of {len(jobs)} runs left; "
              "run the same command again to continue.")
    else:
        print(f"\ngrid finished in {minutes:.1f} min")
    for name, why in failures:
        print(f"  FAILED {name}: {why}")
    if not args.no_figures:
        make_figures(runs_dir, args.figure_note)


def make_figures(runs: Path, note: str = "") -> None:
    from earkws.plotting import make_all
    out = runs.parent / "figures"
    make_all(runs, out, note=note)
    print(f"figures -> {out}\ntables  -> {out.parent / 'summary.md'}")


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    main()
