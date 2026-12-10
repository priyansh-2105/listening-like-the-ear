"""Build every figure and the summary tables from finished runs.

    python make_figures.py              # results/figures/*.png|pdf + results/summary.md|csv
    python make_figures.py --example    # also the encoding illustration (needs the data cache)
    python make_figures.py --example --word down --noise white_noise --snr 0

Figures: accuracy_vs_snr, spikes_per_clip, accuracy_per_spike, accuracy_vs_spikes, noise_types,
ablation (if ablation runs exist), training_curves, encoding_example.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from earkws.config import PROJECT_ROOT, Config


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default=str(PROJECT_ROOT / "results" / "runs"))
    p.add_argument("--out", default=str(PROJECT_ROOT / "results" / "figures"))
    p.add_argument("--example", action="store_true", help="draw the clean-vs-noisy encoding illustration")
    p.add_argument("--word", default="yes")
    p.add_argument("--noise", default="running_tap")
    p.add_argument("--snr", type=float, default=5.0)
    p.add_argument("--note", default="", help="text prefixed to every figure subtitle")
    args = p.parse_args()
    out = Path(args.out)

    from earkws import plotting
    plotting.apply_style()
    if args.example:
        from earkws.data import load_speech_commands
        cfg = Config()
        plotting.fig_encoding_example(cfg, load_speech_commands(cfg.data), out, noise_type=args.noise,
                                      snr=args.snr, word=args.word)
        print(f"wrote {out / 'encoding_example.png'}")
    if any(Path(args.runs).glob("*/metrics.json")):
        plotting.make_all(Path(args.runs), out, note=args.note)
        print(f"figures -> {out}\ntables  -> {out.parent / 'summary.md'}")
    elif not args.example:
        print(f"no finished runs under {args.runs} yet")


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    main()
