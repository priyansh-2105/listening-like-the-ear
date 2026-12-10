"""Train one configuration, then test it clean and in noise at every SNR.

    python train.py --model shallow --encoding cochlea --seed 0
    python train.py --model medium  --encoding mel
    python train.py --model cnn     --encoding mel        # non-spiking CNN baseline on log-mel
    python train.py --model deep --encoding cochlea --epochs 10 --set net.hidden=256 encoder.delta_db=12
    python train.py --model shallow --encoding mel --noise-aug 0.8   # multi-condition training
    python train.py --config results/runs/medium_mel_s0/config.json  # exactly a saved config

Results go to results/runs/<model>_<encoding>_s<seed>/ : config.json, log.txt, model.pt, metrics.json.
Run the same command again after a stop and the run resumes after its last finished epoch.
"""
from __future__ import annotations

import argparse
import sys

from earkws.config import Config, add_config_args, config_from_args
from earkws.experiment import run_experiment


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="start from a saved config.json (other options override it)")
    add_config_args(p)
    args = p.parse_args()
    base = Config.load(args.config) if args.config else None
    run_experiment(config_from_args(args, base))


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    main()
