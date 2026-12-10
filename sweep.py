"""Tune the cochlea encoder's adaptive threshold on the VALIDATION set, then confirm on the test set.

1. Search (the test set is never used):
       python sweep.py --jobs 3
       python sweep.py --grid encoder.delta_db=6,10,14 encoder.range_db=0,30,40 --jobs 3   # = default grid
   Every setting trains Model 2 on clean audio (the main grid's protocol) and is scored on the
   validation clips mixed with the validation part of every noise recording at every SNR:
       score = mean validation accuracy over clean, 20, 10, 5 and 0 dB (each the mean of 5 noise types)
   A mel + Poisson reference run is scored the same way, for context.

2. Confirm (the number to report):
       python sweep.py --confirm --jobs 3
   retrains the best setting with seeds 0, 1, 2 and evaluates it once on the test set, next to the
   default cochlea encoding and mel + Poisson from the main grid (results/runs).

Outputs in results/sweep/: summary.md, sweep.png, best.json, confirm.png, runs/, confirm/.
Pause and resume like run_all.py: Ctrl+C, or `python sweep.py --pause` from a second terminal, then
run the same command again. Any setting can be swept, e.g. to give mel the same tuning chance:
       python sweep.py --encoding mel --grid encoder.rate_gain=0.5,0.75,1.0 --out results/sweep_mel
"""
from __future__ import annotations

import argparse
import ast
import itertools
import json
import sys
from pathlib import Path

import numpy as np

from earkws.config import ENCODINGS, PROJECT_ROOT, SPIKING_MODELS, Config
from earkws.runner import check_unchanged, is_done, run_configs

DEFAULT_GRID = ["encoder.delta_db=6,10,14", "encoder.range_db=0,30,40"]


# --------------------------------------------------------------------------- grid helpers
def parse_grid(items: list[str]) -> list[tuple[str, list]]:
    grid = []
    for item in items:
        key, sep, raw = item.partition("=")
        if not sep or not raw:
            raise ValueError(f"--grid expects key=v1,v2,..., got {item!r}")
        grid.append((key.strip(), [_literal(v) for v in raw.split(",")]))
    return grid


def _literal(text: str):
    try:
        return ast.literal_eval(text.strip())
    except (ValueError, SyntaxError):
        return text.strip()


def expand(grid) -> list[dict]:
    keys = [k for k, _ in grid]
    return [dict(zip(keys, combo)) for combo in itertools.product(*[values for _, values in grid])]


def short(key: str) -> str:
    name = key.split(".")[-1]
    for suffix in ("_db", "_ms"):
        name = name.removesuffix(suffix)
    return name.removeprefix("floor_")


def _fmt(v) -> str:
    return f"{v:g}" if isinstance(v, (int, float)) else str(v)


def label(setting: dict) -> str:
    return "_".join(f"{short(k)}{_fmt(v)}" for k, v in setting.items())


def describe(setting: dict) -> str:
    return ", ".join(f"{short(k)} {_fmt(v)}" for k, v in setting.items())


def is_default(setting: dict) -> bool:
    cfg = Config()
    for key, value in setting.items():
        obj = cfg
        *path, leaf = key.split(".")
        for part in path:
            obj = getattr(obj, part)
        if getattr(obj, leaf) != value:
            return False
    return True


def make_config(args, model, encoding, seed, setting, out_dir, run_name, split) -> Config:
    cfg = Config(model=model, encoding=encoding, seed=seed, run_name=run_name, out_dir=str(out_dir))
    if args.epochs:
        cfg.train.epochs = args.epochs
    if args.device:
        cfg.train.device = args.device
    cfg.eval.split = split
    cfg.override([f"{k}={v}" for k, v in setting.items()] + list(args.set))
    return cfg.validate()


# --------------------------------------------------------------------------- scoring
def read_summary(run_dir: Path) -> dict:
    m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    return {str(e["snr"]): e for e in m["summary"]}


def aggregate(dirs: list[Path]) -> dict:
    """Mean and s.d. over seeds of accuracy and spikes at each SNR level (clean first)."""
    per = [read_summary(d) for d in dirs]
    levels = list(per[0])
    out = {"levels": levels, "n": len(per)}
    for key in ("acc", "input_spikes", "total_spikes"):
        vals = np.array([[p[lv].get(key, np.nan) for lv in levels] for p in per], dtype=float)
        out[key] = vals.mean(axis=0)
        out[key + "_sd"] = vals.std(axis=0, ddof=1) if len(per) > 1 else np.zeros(len(levels))
    out["score"] = float(np.mean(out["acc"]))
    return out


def search_items(args, settings, out):
    runs = out / "runs"
    items = []
    for seed in args.seeds:
        for s in settings:
            items.append((label(s), s, make_config(args, args.model, args.encoding, seed, s, runs,
                                                   f"{args.model}_{args.encoding}_{label(s)}_s{seed}", "val")))
        if not args.no_reference and args.encoding != "mel":
            items.append(("reference", {}, make_config(args, args.model, "mel", seed, {}, runs,
                                                       f"{args.model}_mel_reference_s{seed}", "val")))
    return items


def search_results(items):
    """Aggregate every completed setting; returns (ranked candidates, reference or None)."""
    groups: dict[str, tuple[dict, list]] = {}
    for name, setting, cfg in items:
        groups.setdefault(name, (setting, []))[1].append(cfg)
    rows = []
    for name, (setting, cfgs) in groups.items():
        if all(is_done(c) for c in cfgs):
            rows.append({"name": name, "setting": setting, **aggregate([c.run_dir for c in cfgs])})
    candidates = [r for r in rows if r["name"] != "reference"]
    # best validation score first; near-ties (0.1 point) go to the setting with fewer spikes
    candidates.sort(key=lambda r: (-round(100 * r["score"], 1), float(np.nanmean(r["total_spikes"]))))
    reference = next((r for r in rows if r["name"] == "reference"), None)
    return candidates, reference


def confirm_configs(args, best, out) -> list[Config]:
    runs = out / "confirm" / "runs"
    return [make_config(args, best["model"], best["encoding"], seed, best["setting"], runs,
                        f"{best['model']}_{best['encoding']}_{best['label']}_s{seed}", "test")
            for seed in args.confirm_seeds]


# --------------------------------------------------------------------------- reporting
def _pct(values, sds=None) -> list[str]:
    if sds is None:
        return [f"{100 * v:.1f}" for v in values]
    return [f"{100 * v:.1f} +- {100 * s:.1f}" for v, s in zip(values, sds)]


def search_markdown(args, candidates, reference, n_settings, out) -> str:
    seeds = ", ".join(str(s) for s in args.seeds)
    epochs = args.epochs or Config().train.epochs
    lines = [f"# Encoder sweep: Model `{args.model}`, `{args.encoding}` encoding", "",
             f"Trained on clean audio ({epochs} epoch{'s' if epochs != 1 else ''}, "
             f"seed{'s' if len(args.seeds) > 1 else ''} {seeds}). Each setting is scored on the "
             "**validation** set: validation clips mixed with the validation part of every noise "
             "recording. Score = mean accuracy over clean, 20, 10, 5 and 0 dB, each averaged over the "
             "5 noise types. The test set was not used to choose anything.", ""]
    if len(candidates) < n_settings:
        lines += [f"*{len(candidates)} of {n_settings} settings finished so far.*", ""]
    levels = candidates[0]["levels"]
    lines += ["## Search (validation accuracy, %)", "",
              "| rank | setting | " + " | ".join(_tick(lv) for lv in levels) + " | score | input spikes clean -> 0 dB |",
              "|---|---|" + "---|" * (len(levels) + 2)]
    for i, r in enumerate(candidates, 1):
        tag = " **(best)**" if i == 1 else (" (current default)" if is_default(r["setting"]) else "")
        if i == 1 and is_default(r["setting"]):
            tag = " **(best = current default)**"
        lines.append(f"| {i} | {describe(r['setting'])}{tag} | " + " | ".join(_pct(r["acc"])) +
                     (f" | **{100 * r['score']:.1f}**" if i == 1 else f" | {100 * r['score']:.1f}") +
                     f" | {r['input_spikes'][0]:,.0f} -> {r['input_spikes'][-1]:,.0f} |")
    if reference is not None:
        lines.append("| ref | mel + Poisson (not tuned) | " + " | ".join(_pct(reference["acc"])) +
                     f" | {100 * reference['score']:.1f} | {reference['input_spikes'][0]:,.0f} -> "
                     f"{reference['input_spikes'][-1]:,.0f} |")
    best = candidates[0]
    lines += ["", f"Best on validation: **{describe(best['setting'])}**. To confirm it on the test set, run "
              "the same sweep command again with `--confirm` added.", ""]
    return "\n".join(lines)


def confirm_markdown(best, tuned, refs, seeds) -> str:
    levels = tuned["levels"]
    lines = [f"## Confirmation (test set, seed{'s' if len(seeds) > 1 else ''} {', '.join(str(s) for s in seeds)})", "",
             "The best setting retrained with the main grid's seeds and evaluated once on the test set, "
             "next to the main grid's runs of the same model. Mean +- s.d. over seeds.", "",
             "| encoding | " + " | ".join(_tick(lv) for lv in levels) + " | total spikes clean -> 0 dB |",
             "|---|" + "---|" * (len(levels) + 1)]
    rows = [(f"{best['encoding']}, tuned ({describe(best['setting'])})", tuned)] + list(refs.values())
    for title, agg in rows:
        lines.append(f"| {title} | " + " | ".join(_pct(agg["acc"], agg["acc_sd"] if agg["n"] > 1 else None)) +
                     f" | {agg['total_spikes'][0]:,.0f} -> {agg['total_spikes'][-1]:,.0f} |")
    lines += ["", f"Only the tuned row had a tuning step; the other rows use default settings "
              f"(tune another encoding the same way with `sweep.py --encoding ...`).", ""]
    return "\n".join(lines)


def _tick(level: str) -> str:
    return "clean" if level == "clean" else f"{level} dB"


def plot_search(candidates, reference, out) -> None:
    import matplotlib.pyplot as plt
    from earkws.plotting import INK, INK2, SEQ_BLUE, SURFACE, apply_style, save
    apply_style()
    table = candidates + ([reference] if reference is not None else [])
    levels = table[0]["levels"]
    data = np.array([list(100 * r["acc"]) + [100 * r["score"]] for r in table])
    names = []
    for i, r in enumerate(table):
        if r is reference:
            names.append("mel + Poisson (reference)")
        else:
            tag = " (best)" if i == 0 else (" (current default)" if is_default(r["setting"]) else "")
            names.append(describe(r["setting"]) + tag)
    lo, hi = np.nanmin(data, axis=0), np.nanmax(data, axis=0)
    shade = (data - lo) / np.maximum(hi - lo, 1e-9)                # rank within each column
    fig, ax = plt.subplots(figsize=(8.2, 0.42 * len(table) + 1.4))
    ax.imshow(0.15 + 0.85 * shade, cmap=SEQ_BLUE, vmin=0, vmax=1, aspect="auto")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, f"{data[i, j]:.1f}", ha="center", va="center", fontsize=8.5,
                    color="#ffffff" if shade[i, j] > 0.6 else INK, fontweight="semibold" if j == data.shape[1] - 1 else None)
    ax.set_xticks(range(data.shape[1]))
    ax.set_xticklabels([_tick(lv) for lv in levels] + ["score"])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(table)))
    ax.set_yticklabels(names)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.axvline(len(levels) - 0.5, color=SURFACE, lw=4)               # gap before the score column
    if reference is not None:
        ax.axhline(len(table) - 1.5, color=SURFACE, lw=4)             # gap before the reference row
    h = fig.get_figheight()
    fig.text(0.01, 1 + 0.34 / h, "Adaptive-threshold sweep, validation accuracy (%)", fontsize=12.5,
             fontweight="semibold", ha="left", va="bottom", color=INK)
    fig.text(0.01, 1 + 0.08 / h, "Sorted by score (mean over clean and 4 SNRs); shading ranks the settings within "
             "each column. Test set not used.", fontsize=9, color=INK2, ha="left", va="bottom")
    save(fig, out / "sweep")


def plot_confirm(best, tuned, refs, out) -> None:
    import matplotlib.pyplot as plt
    from earkws.plotting import ENC_COLORS, ENC_MARKERS, INK, INK2, MODEL_TITLES, MUTED, _line, _snr_axis, apply_style, save
    apply_style()
    series = [(f"{best['encoding']}, tuned ({describe(best['setting'])})", tuned,
               ENC_COLORS.get(best["encoding"], ENC_COLORS["cochlea"]), "o")]
    for enc, (title, agg) in refs.items():
        same = enc == best["encoding"]
        series.append((title, agg, MUTED if same else ENC_COLORS[enc], "D" if same else ENC_MARKERS[enc]))
    levels = tuned["levels"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    fig.subplots_adjust(wspace=0.3)
    for title, agg, color, marker in series:
        x = np.arange(len(levels))
        _line(axes[0], x, 100 * agg["acc"], 100 * agg["acc_sd"], color, marker, title)
        _line(axes[1], x, agg["total_spikes"], agg["total_spikes_sd"], color, marker, title)
    axes[0].set_ylabel("Test accuracy (%)")
    axes[0].set_title("Accuracy")
    axes[1].set_ylabel("Total spikes per clip")
    axes[1].set_title("Spikes (input + network)")
    axes[1].set_ylim(bottom=0)
    for ax in axes:
        _snr_axis(ax, levels)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower left", ncol=3, bbox_to_anchor=(0.01, 1.0), borderaxespad=0.2)
    fig.text(0.01, 1.13, "Validation-selected setting, confirmed once on the test set", fontsize=12.5,
             fontweight="semibold", ha="left", va="bottom", color=INK)
    fig.text(0.01, 1.085, f"{MODEL_TITLES[best['model']]}, trained on clean audio; mean of 5 noise types, line = mean "
             "over seeds, band = +-1 s.d.", fontsize=9, color=INK2, ha="left", va="bottom")
    save(fig, out / "confirm")


def report(args, items, n_settings, out) -> dict | None:
    """Rebuild summary.md, best.json and the figures from whatever has finished."""
    candidates, reference = search_results(items)
    if not candidates:
        return None
    best_row = candidates[0]
    best = {"model": args.model, "encoding": args.encoding, "setting": best_row["setting"],
            "label": label(best_row["setting"]), "val_score": best_row["score"],
            "val_acc": dict(zip(best_row["levels"], map(float, best_row["acc"]))),
            "complete": len(candidates) == n_settings}
    (out / "best.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
    text = search_markdown(args, candidates, reference, n_settings, out)
    plot_search(candidates, reference, out)
    confirm_cfgs = confirm_configs(args, best, out)
    if all(is_done(c) for c in confirm_cfgs):
        tuned = aggregate([c.run_dir for c in confirm_cfgs])
        refs = {}
        for enc, title in (("cochlea", "cochlea, default settings"), ("mel", "mel + Poisson (default)")):
            dirs = [Path(args.main_runs) / f"{best['model']}_{enc}_s{s}" for s in args.confirm_seeds]
            dirs = [d for d in dirs if (d / "metrics.json").exists()]
            if dirs:
                refs[enc] = (title, aggregate(dirs))
        text += "\n" + confirm_markdown(best, tuned, refs, args.confirm_seeds)
        plot_confirm(best, tuned, refs, out)
    (out / "summary.md").write_text(text, encoding="utf-8")
    return best


# --------------------------------------------------------------------------- main
DEFAULT_OUT = PROJECT_ROOT / "results" / "sweep"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--grid", nargs="+", default=DEFAULT_GRID, metavar="KEY=V1,V2",
                   help=f"settings to try (default: {' '.join(DEFAULT_GRID)})")
    p.add_argument("--model", default="medium", choices=SPIKING_MODELS)
    p.add_argument("--encoding", default="cochlea", choices=ENCODINGS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0], help="seeds per setting in the search")
    p.add_argument("--confirm", action="store_true", help="retrain the best setting and test it once")
    p.add_argument("--confirm-seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--no-reference", action="store_true", help="skip the mel + Poisson reference run")
    p.add_argument("--epochs", type=int)
    p.add_argument("--device")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="overrides for every run")
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--main-runs", default=str(PROJECT_ROOT / "results" / "runs"),
                   help="main-grid runs to compare against in --confirm")
    p.add_argument("--force", action="store_true")
    p.add_argument("--pause", action="store_true", help="ask a running sweep to finish current runs and stop")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    out = Path(args.out)

    settings = expand(parse_grid(args.grid))
    items = search_items(args, settings, out)
    pause_files = [out / "runs" / "PAUSE", out / "confirm" / "runs" / "PAUSE"]
    if args.pause:
        for f in pause_files:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.touch()
        print("pause requested: the running sweep finishes the runs it has started, then stops.")
        return

    if args.confirm:
        candidates, _ = search_results(items)
        if len(candidates) < len(settings):
            print(f"the search is not finished ({len(candidates)} of {len(settings)} settings): "
                  "run it first without --confirm")
            sys.exit(1)
        best = report(args, items, len(settings), out)
        stage, pause = confirm_configs(args, best, out), pause_files[1]
        print(f"best validation setting: {describe(best['setting'])} (score {100 * best['val_score']:.1f}); "
              f"confirming with seeds {args.confirm_seeds} on the test set")
    else:
        stage, pause = [c for _, _, c in items], pause_files[0]
    pause.unlink(missing_ok=True)
    if not check_unchanged(stage, args.force):
        sys.exit(1)
    todo = [c for c in stage if args.force or not is_done(c)]
    print(f"{len(stage)} runs, {len(stage) - len(todo)} already done, {len(todo)} to train ({args.jobs} at a time)")
    for c in todo:
        print(f"  - {c.name}")
    if args.dry_run:
        return
    if todo:
        if args.force:
            for c in todo:
                (c.run_dir / "checkpoint.pt").unlink(missing_ok=True)
        try:
            failures, paused = run_configs(todo, args.jobs, pause)
        except KeyboardInterrupt:
            print("\nstopped; run the same command again to continue.")
            return
        for name, why in failures:
            print(f"  FAILED {name}: {why}")
        if paused:
            pause.unlink(missing_ok=True)
            print("paused; run the same command again to continue.")

    best = report(args, items, len(settings), out)
    if best is not None:
        print(f"\nbest on validation so far: {describe(best['setting'])} (score {100 * best['val_score']:.1f})"
              f"\nsummary -> {out / 'summary.md'}\nfigure  -> {out / 'sweep.png'}")
        if (out / "confirm.png").exists() and args.confirm:
            print(f"confirm -> {out / 'confirm.png'}")


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    main()
