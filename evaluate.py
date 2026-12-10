"""Re-test trained runs without retraining: other SNRs or noises, per-clip predictions, streaming.

    python evaluate.py results/runs/shallow_cochlea_s0
    python evaluate.py "results/runs/*_s0" --set "eval.snrs=[15,-5]" --out metrics_extra.json
    python evaluate.py "results/tuned/runs/*" --noise-types white_noise pink_noise running_tap \\
        doing_the_dishes exercise_bike dude_miaowing babble --predictions --device cpu
    python evaluate.py "results/tuned/runs/*" --streaming --device cpu

--noise-types   test on these recordings (the 5 standard ones first keep their exact conditions;
                dude_miaowing and babble are fresh noises; babble needs `prepare_data.py --babble`)
--predictions   also save each clip's predicted class (<out>_predictions.npz) for analyze.py
--streaming     causal encoder with a 0.5 s pre-roll (spiking runs only), see earkws/streaming.py

Results go to a new file in each run folder (metrics_extended.json / metrics_streaming.json by
default); the reported metrics.json is only replaced by a plain re-test.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

from earkws.config import Config
from earkws.data import NoiseBank, load_speech_commands
from earkws.engine import evaluate_test_suite, format_summary, pick_device, summarize_by_snr
from earkws.experiment import build_pipeline


def condition_key(row: dict) -> str:
    return "clean" if row["snr"] == "clean" else f"{row['noise']}_{row['snr']}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="run folders (glob patterns allowed)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    p.add_argument("--noise-types", nargs="+", help="noise recordings to test on")
    p.add_argument("--predictions", action="store_true", help="save per-clip predictions")
    p.add_argument("--streaming", action="store_true", help="causal encoder with a 0.5 s pre-roll")
    p.add_argument("--out", help="file name written inside each run folder")
    p.add_argument("--device", default="auto")
    p.add_argument("--threads", type=int, default=0, help="CPU threads (0 = PyTorch default)")
    args = p.parse_args()
    extended = bool(args.noise_types or args.predictions)
    out_name = args.out or ("metrics_streaming.json" if args.streaming
                            else "metrics_extended.json" if extended else "metrics.json")
    if out_name == "metrics.json" and (args.streaming or args.noise_types):
        sys.exit("refusing to overwrite the reported metrics.json with a different test; pick --out")
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    run_dirs = sorted({Path(m) for pattern in args.runs for m in (glob.glob(pattern) or [pattern])
                       if (Path(m) / "model.pt").exists()})
    device = pick_device(args.device)
    data = None
    for run_dir in run_dirs:
        cfg = Config.load(run_dir / "config.json").override(args.set)
        if args.noise_types:
            cfg.data.noise_types = tuple(args.noise_types)
        cfg.validate()
        if args.streaming and not cfg.spiking:
            print(f"=== {run_dir.name}: skipped (streaming applies to spiking encoders only)")
            continue
        data = data or load_speech_commands(cfg.data)
        pipe = build_pipeline(cfg, len(data.words)).to(device)
        pipe.net.load_state_dict(torch.load(run_dir / "model.pt", map_location=device))
        bank = NoiseBank(data.noise, cfg.data.noise_types, cfg.data.noise_split, device)
        split = cfg.eval.split
        if args.streaming or cfg.encoder.streaming:
            from earkws.streaming import evaluate_streaming_suite
            rows = evaluate_streaming_suite(cfg, pipe, data, bank, split, keep_predictions=args.predictions)
        else:
            rows = evaluate_test_suite(cfg, pipe, data, bank, split, keep_predictions=args.predictions)
        if args.predictions:
            preds = {condition_key(r): r.pop("predictions") for r in rows}
            np.savez(run_dir / f"{Path(out_name).stem}_predictions.npz",
                     labels=data.y[split].numpy().astype(np.int8), **preds)
        summary = summarize_by_snr(rows)
        base = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        base.update({split: rows, "summary": summary, "eval_split": split, "eval_overrides": args.set,
                     "eval_mode": "streaming" if args.streaming else ("extended" if extended else "standard"),
                     "noise_types": list(cfg.data.noise_types)})
        (run_dir / out_name).write_text(json.dumps(base, indent=1), encoding="utf-8")
        print(f"=== {run_dir.name} -> {out_name}\n{format_summary(summary)}\n", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    main()
