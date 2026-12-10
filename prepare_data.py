"""Download Google Speech Commands v0.02 and build the 4-word cache used by every experiment.

    python prepare_data.py                       # download (2.3 GB) if needed, then build the cache
    python prepare_data.py --archive path.tar.gz # use an archive you already downloaded

The cache (data/cache/*.npz, ~0.5 GB) holds the yes / no / up / down clips split with the official
validation / testing lists, plus the dataset's background-noise recordings. After it is built the
archive in data/raw/ can be deleted.
"""
from __future__ import annotations

import argparse
import sys
import time

from earkws.config import DataConfig
from earkws.data import (archive_path, build_babble, build_cache, cache_path, download_archive,
                         extra_noise_path, load_speech_commands)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--archive", help="path to speech_commands_v0.02.tar.gz (default: data/raw/)")
    p.add_argument("--root", help="data folder (default: ./data)")
    p.add_argument("--words", nargs="+", help="keywords to keep (default: yes no up down)")
    p.add_argument("--force", action="store_true", help="rebuild the cache even if it exists")
    p.add_argument("--babble", action="store_true",
                   help="also build speech babble from other words (an extra test noise)")
    args = p.parse_args()

    cfg = DataConfig()
    if args.root:
        cfg.root = args.root
    if args.words:
        cfg.words = tuple(args.words)

    out = cache_path(cfg)
    if out.exists() and not args.force:
        print(f"cache already exists: {out}")
    else:
        archive = args.archive or download_archive(archive_path(cfg))
        print(f"building cache from {archive} (one pass over the archive, a minute or two)...")
        t0 = time.time()
        out = build_cache(cfg, archive)
        print(f"wrote {out} ({out.stat().st_size / 1e6:.0f} MB) in {time.time() - t0:.0f} s")
    if args.babble and not extra_noise_path(cfg).exists():
        archive = args.archive or download_archive(archive_path(cfg))
        print("building speech babble from other words (one more pass over the archive)...")
        print(f"wrote {build_babble(cfg, archive)}")
    print(load_speech_commands(cfg).summary())


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    main()
