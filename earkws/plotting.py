"""Figures and tables for the report and slides.

Style: categorical colours in a fixed, colour-blind-validated order (cochlea = blue, mel = orange,
ablations = aqua / yellow / magenta), non-spiking baselines in gray as references, 1.5 pt lines,
markers with a surface-coloured ring, hairline grids, a legend on every multi-series chart plus
selective end labels, and text in ink colours (never in series colours). Every chart has a table
twin in results/summary.md.
"""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
ENC_COLORS = {"cochlea": "#2a78d6", "mel": "#eb6834", "gammatone_rate": "#1baf7a",
              "mel_adaptive": "#eda100", "cochlea_fixed": "#e87ba4"}
ENC_MARKERS = {"cochlea": "o", "mel": "s", "gammatone_rate": "^", "mel_adaptive": "v", "cochlea_fixed": "D"}
ENC_NAMES = {"cochlea": "Cochlea spikes", "mel": "Mel + Poisson spikes",
             "gammatone_rate": "Gammatone + Poisson", "mel_adaptive": "Mel + adaptive threshold",
             "cochlea_fixed": "Gammatone + fixed threshold"}
BASELINES = {"cnn": dict(color=INK2, marker="P", name="CNN (non-spiking)"),
             "lstm": dict(color=MUTED, marker="X", name="BiLSTM (non-spiking)")}
SNN_MODELS = ("shallow", "medium", "deep")
MODEL_TITLES = {"shallow": "Model 1 - auditory nerve (shallow)", "medium": "Model 2 - primary cortex (medium)",
                "deep": "Model 3 - cortical hierarchy (deep)", "cnn": "CNN baseline", "lstm": "BiLSTM baseline"}
METRICS = ["acc", "input_spikes", "network_spikes", "total_spikes", "synops", "acc_per_kspike"]
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", [SURFACE, "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
DIVERGING = LinearSegmentedColormap.from_list(                    # mel better <- gray -> cochlea better
    "orange_gray_blue", [ENC_COLORS["mel"], "#f0efec", ENC_COLORS["cochlea"]])


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 10, "axes.titlesize": 10.5, "axes.titleweight": "semibold", "axes.titlelocation": "left",
        "axes.titlepad": 8, "axes.labelsize": 9.5, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "text.color": INK, "legend.frameon": False, "legend.fontsize": 9, "legend.handlelength": 2.2,
        "lines.linewidth": 1.5, "lines.markersize": 6.5, "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round", "savefig.dpi": 200, "savefig.bbox": "tight",
    })


_PDF_OK = True


def save(fig, path: Path) -> None:
    """PNG always (slides); PDF too when the machine allows it (vector, for a LaTeX report)."""
    global _PDF_OK
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"))
    if _PDF_OK:
        try:
            fig.savefig(path.with_suffix(".pdf"))
        except (ImportError, OSError) as err:   # e.g. Windows Smart App Control blocking fontTools' DLL
            _PDF_OK = False
            path.with_suffix(".pdf").unlink(missing_ok=True)
            print(f"note: PDF export unavailable on this machine ({type(err).__name__}); saving PNG only")
    plt.close(fig)


# --------------------------------------------------------------------------- loading + aggregation
def load_results(runs_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per (run, SNR, noise type) from every metrics.json, plus the training histories."""
    rows, hist = [], []
    for path in sorted(Path(runs_dir).glob("*/metrics.json")):
        m = json.loads(path.read_text(encoding="utf-8"))
        if "test" not in m:              # tuning runs scored on the validation set (sweep.py)
            continue
        base = {k: m.get(k) for k in ("run", "model", "encoding", "seed", "spiking", "noise_aug", "params", "macs")}
        for r in m["test"]:
            row = {**base, "snr": str(r["snr"]), "noise": r["noise"], "acc": r["acc"]}
            for k in METRICS[1:-1]:
                row[k] = r.get(k, np.nan)
            rows.append(row)
        for h in m["train"]["history"]:
            hist.append({**base, **{k: h.get(k, np.nan) for k in ("epoch", "loss", "train_acc", "val_acc")}})
    df = pd.DataFrame(rows)
    if df.empty:
        return df, pd.DataFrame(hist)
    levels = snr_levels(df)
    df["snr_pos"] = df["snr"].map({s: i for i, s in enumerate(levels)})
    df["acc_per_kspike"] = 1000.0 * df["acc"] / df["total_spikes"]
    return df, pd.DataFrame(hist)


def snr_levels(df: pd.DataFrame) -> list[str]:
    numeric = sorted({float(s) for s in df["snr"] if s != "clean"}, reverse=True)
    return ["clean"] + [f"{v:g}" for v in numeric]


def snr_tick(s: str) -> str:
    return "clean" if s == "clean" else f"{s} dB"


def seed_stats(df: pd.DataFrame, by=("model", "encoding", "snr", "snr_pos")) -> pd.DataFrame:
    """Average over noise types within each run, then mean / s.d. over seeds."""
    by = list(by)
    per_run = df.groupby(["run", "seed"] + by, as_index=False)[METRICS].mean(numeric_only=True)
    g = per_run.groupby(by)
    out = pd.concat([g[METRICS].mean().add_suffix("_mean"), g[METRICS].std(ddof=1).fillna(0.0).add_suffix("_std"),
                     g.size().rename("n_seeds")], axis=1).reset_index()
    return out.sort_values(by)


# --------------------------------------------------------------------------- chart helpers
def _line(ax, x, y, err, color, marker, label, lw=1.5, z=3):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ax.plot(x, y, color=color, marker=marker, lw=lw, markeredgecolor=SURFACE, markeredgewidth=1.4,
            label=label, zorder=z)
    if err is not None:
        err = np.asarray(err, float)
        if np.any(err > 0):
            ax.fill_between(x, y - err, y + err, color=color, alpha=0.12, linewidth=0, zorder=z - 1)


def _end_labels(ax, items, min_gap_frac=0.07):
    """Direct-label line ends (name + value) only if the labels do not collide; else the legend carries it."""
    if not items:
        return
    lo, hi = ax.get_ylim()
    ys = sorted(y for _, y, _ in items)
    if len(ys) > 1 and min(np.diff(ys)) < min_gap_frac * (hi - lo):
        return
    for x, y, text in items:
        ax.annotate(text, (x, y), xytext=(7, 0), textcoords="offset points", va="center", ha="left",
                    fontsize=8.5, color=INK2, annotation_clip=False)


def _snr_axis(ax, levels, room=0.0):
    ax.set_xticks(range(len(levels)))
    ax.set_xticklabels([snr_tick(s) for s in levels])
    ax.set_xlim(-0.3, len(levels) - 0.7 + room)
    ax.set_xlabel("Noise level (SNR)")


def _legend(fig, axes, ncol=4, y=1.0):
    seen, handles, labels = set(), [], []
    for ax in np.ravel(axes):
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in seen:
                seen.add(lab)
                handles.append(h)
                labels.append(lab)
    fig.legend(handles, labels, loc="lower left", ncol=ncol, bbox_to_anchor=(0.01, y), borderaxespad=0.2)


_NOTE = ""          # optional prefix for every subtitle, set by make_all(note=...)


def _header(fig, title, subtitle, y=1.12):
    if _NOTE:
        subtitle = f"{_NOTE} {subtitle}"
    width = fig.get_figwidth()                      # wrap to the figure: about 9 / 12.5 characters per inch
    title = textwrap.fill(title, max(32, int(9 * width)))
    subtitle = textwrap.fill(subtitle, max(45, int(12.5 * width)))
    lift = subtitle.count("\n") * 1.3 * 9.5 / 72 / fig.get_figheight()   # extra subtitle lines push the title up
    fig.text(0.01, y + 0.06 + lift, title, fontsize=13, fontweight="semibold", color=INK, ha="left", va="bottom")
    fig.text(0.01, y + 0.015, subtitle, fontsize=9.5, color=INK2, ha="left", va="bottom")


def _panels(n, w=4.1, h=3.5, sharey=True):
    fig, axes = plt.subplots(1, n, figsize=(w * n, h), sharey=sharey, squeeze=False)
    fig.subplots_adjust(wspace=0.18 if sharey else 0.28)
    return fig, axes[0]


def _subtitle(stats, protocol):
    n = int(stats["n_seeds"].max()) if len(stats) else 0
    prot = "trained on clean audio" if protocol == 0 else f"multi-condition training (p={protocol:g})"
    return f"Google Speech Commands (yes / no / up / down), {prot}; mean of 5 noise types, " \
           f"line = mean over {n} seed{'s' if n != 1 else ''}, band = +-1 s.d."


# --------------------------------------------------------------------------- figures
def fig_accuracy_vs_snr(stats, levels, out, protocol=0, n_classes=4, encodings=("cochlea", "mel"),
                        name=None, title="Keyword accuracy as background noise rises", subtitle=None):
    models = [m for m in SNN_MODELS if m in set(stats["model"])]
    if not models:
        return
    fig, axes = _panels(len(models))
    for ax, model in zip(axes, models):
        items = []
        for enc in encodings:
            s = stats[(stats.model == model) & (stats.encoding == enc)].sort_values("snr_pos")
            if s.empty:
                continue
            _line(ax, s.snr_pos, 100 * s.acc_mean, 100 * s.acc_std, ENC_COLORS[enc], ENC_MARKERS[enc], ENC_NAMES[enc])
            items.append((s.snr_pos.iloc[-1], 100 * s.acc_mean.iloc[-1], f"{100 * s.acc_mean.iloc[-1]:.0f}%"))
        for b, st in BASELINES.items():
            s = stats[(stats.model == b) & (stats.encoding == "mel")].sort_values("snr_pos")
            if not s.empty:
                _line(ax, s.snr_pos, 100 * s.acc_mean, None, st["color"], st["marker"], st["name"], lw=1.2, z=2)
        ax.axhline(100 / n_classes, color=AXIS, lw=0.9, zorder=1)
        ax.annotate("chance", (-0.25, 100 / n_classes), xytext=(0, 3), textcoords="offset points",
                    fontsize=8, color=MUTED, va="bottom")
        ax.set_ylim(max(0, min(20, ax.get_ylim()[0])), 100)
        _snr_axis(ax, levels, room=0.45)
        _end_labels(ax, items)
        ax.set_title(MODEL_TITLES[model])
    axes[0].set_ylabel("Test accuracy (%)")
    _legend(fig, axes, ncol=4)
    _header(fig, title, subtitle or _subtitle(stats, protocol))
    save(fig, out / (name or f"accuracy_vs_snr{_suffix(protocol)}"))


def fig_spikes(stats, levels, out, protocol=0, encodings=("cochlea", "mel")):
    models = [m for m in SNN_MODELS if m in set(stats["model"])]
    if not models:
        return
    fig, axes = _panels(len(models) + 1, w=3.6, sharey=False)
    first = models[0]
    for enc in encodings:
        s = stats[(stats.model == first) & (stats.encoding == enc)].sort_values("snr_pos")
        if not s.empty:
            _line(axes[0], s.snr_pos, s.input_spikes_mean, None, ENC_COLORS[enc], ENC_MARKERS[enc], ENC_NAMES[enc])
    axes[0].set_title("Input spikes (encoder)")
    for ax, model in zip(axes[1:], models):
        for enc in encodings:
            s = stats[(stats.model == model) & (stats.encoding == enc)].sort_values("snr_pos")
            if not s.empty:
                _line(ax, s.snr_pos, s.network_spikes_mean, s.network_spikes_std, ENC_COLORS[enc],
                      ENC_MARKERS[enc], ENC_NAMES[enc])
        ax.set_title(f"Network spikes - {model}")
    for ax in axes:
        _snr_axis(ax, levels)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    axes[0].set_ylabel("Spikes per 1 s clip")
    _legend(fig, axes, ncol=2)
    _header(fig, "Spikes per clip: input from the encoder, plus spikes inside each network",
            "Energy proxy from the proposal (input + network spikes); lower is cheaper. Mean of 5 noise types "
            "and all seeds; network panels show +-1 s.d. across seeds.")
    save(fig, out / f"spikes_per_clip{_suffix(protocol)}")


def fig_accuracy_per_spike(stats, levels, out, protocol=0, encodings=("cochlea", "mel")):
    models = [m for m in SNN_MODELS if m in set(stats["model"])]
    if not models:
        return
    fig, axes = _panels(len(models))
    labels = {}
    for ax, model in zip(axes, models):                  # draw every panel first: the y-axis is shared
        labels[model] = []
        for enc in encodings:
            s = stats[(stats.model == model) & (stats.encoding == enc)].sort_values("snr_pos")
            if s.empty:
                continue
            _line(ax, s.snr_pos, s.acc_per_kspike_mean, s.acc_per_kspike_std, ENC_COLORS[enc], ENC_MARKERS[enc],
                  ENC_NAMES[enc])
            labels[model].append((s.snr_pos.iloc[-1], s.acc_per_kspike_mean.iloc[-1],
                                  f"{s.acc_per_kspike_mean.iloc[-1]:.2f}"))
    axes[0].set_ylim(bottom=0)                           # ... then fix the shared limits once
    for ax, model in zip(axes, models):
        _snr_axis(ax, levels, room=0.35)
        _end_labels(ax, labels[model])
        ax.set_title(MODEL_TITLES[model])
    axes[0].set_ylabel("Accuracy per 1,000 spikes")
    _legend(fig, axes, ncol=2)
    _header(fig, "Efficiency: accuracy delivered per 1,000 spikes (input + network)",
            "Higher is better. " + _subtitle(stats, protocol))
    save(fig, out / f"accuracy_per_spike{_suffix(protocol)}")


def fig_tradeoff(stats, levels, out, protocol=0, encodings=("cochlea", "mel")):
    models = [m for m in SNN_MODELS if m in set(stats["model"])]
    if not models:
        return
    fig, axes = _panels(len(models), sharey=True)
    for ax, model in zip(axes, models):
        for enc in encodings:
            s = stats[(stats.model == model) & (stats.encoding == enc)].sort_values("snr_pos")
            if s.empty:
                continue
            x, y = s.total_spikes_mean.to_numpy(), 100 * s.acc_mean.to_numpy()
            _line(ax, x, y, None, ENC_COLORS[enc], ENC_MARKERS[enc], ENC_NAMES[enc])
            for i in (0, len(x) - 1):
                ax.annotate(snr_tick(s.snr.iloc[i]), (x[i], y[i]), xytext=(6, 4), textcoords="offset points",
                            fontsize=8, color=INK2)
        ax.grid(True, axis="both")
        ax.set_xlim(left=0)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_xlabel("Total spikes per clip (input + network)")
        ax.set_title(MODEL_TITLES[model])
    axes[0].set_ylabel("Test accuracy (%)")
    _legend(fig, axes, ncol=2)
    _header(fig, "Accuracy vs. spike cost as noise rises (each line runs clean -> 0 dB)",
            "Up and to the left is better: more accurate for fewer spikes. " + _subtitle(stats, protocol))
    save(fig, out / f"accuracy_vs_spikes{_suffix(protocol)}")


def fig_noise_types(df, out, protocol=0):
    """Cochlea minus mel accuracy (percentage points) for each model, noise type and SNR."""
    d = df[(df.noise != "none") & df.model.isin(SNN_MODELS) & df.encoding.isin(["cochlea", "mel"])]
    if d.empty or d.encoding.nunique() < 2:
        return
    per = d.groupby(["model", "encoding", "noise", "snr"], as_index=False)["acc"].mean()
    wide = per.pivot_table(index=["model", "noise", "snr"], columns="encoding", values="acc").dropna()
    wide["diff"] = 100 * (wide["cochlea"] - wide["mel"])
    wide = wide.reset_index()
    models = [m for m in SNN_MODELS if m in set(wide.model)]
    noises = sorted(set(wide.noise))
    snrs = sorted(set(wide.snr), key=float, reverse=True)
    lim = max(5.0, float(np.ceil(wide["diff"].abs().max() / 5) * 5))
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)
    fig, axes = plt.subplots(1, len(snrs), figsize=(3.3 * len(snrs), 0.55 * len(models) + 2.3), squeeze=False)
    axes = axes[0]
    for ax, snr in zip(axes, snrs):
        grid = np.full((len(models), len(noises)), np.nan)
        for i, m in enumerate(models):
            for j, nz in enumerate(noises):
                v = wide[(wide.model == m) & (wide.noise == nz) & (wide.snr == snr)]["diff"]
                if len(v):
                    grid[i, j] = v.iloc[0]
        im = ax.imshow(grid, cmap=DIVERGING, norm=norm, aspect="auto")
        for i in range(len(models)):
            for j in range(len(noises)):
                if np.isfinite(grid[i, j]):
                    v = round(float(grid[i, j]))
                    strong = abs(grid[i, j]) >= 0.6 * lim          # near a pole: white on the full fill
                    ax.text(j, i, "0" if v == 0 else f"{v:+d}", ha="center", va="center", fontsize=8.5,
                            color="#ffffff" if strong else INK)
        ax.set_xticks(range(len(noises)))
        ax.set_xticklabels([n.replace("_", " ").replace("doing the ", "") for n in noises], rotation=35, ha="right")
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels(models if ax is axes[0] else [])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"{snr} dB")
    cb = fig.colorbar(im, ax=list(axes), fraction=0.025, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label("Cochlea minus mel accuracy (points)", color=INK2)
    _header(fig, "Where the cochlea encoding wins (blue) or loses (orange), by noise type",
            "Test accuracy difference in percentage points, mean over seeds; same network on both inputs.", y=1.0)
    save(fig, out / f"noise_types{_suffix(protocol)}")


def fig_ablation(stats, levels, out, protocol=0):
    """Front end x spike rule: which ingredient of the cochlea encoding carries the effect?"""
    counts = stats.groupby("model")["encoding"].nunique()
    candidates = [m for m in SNN_MODELS if m in counts.index and counts[m] >= 3]
    if not candidates:
        return
    model = candidates[0]
    encs = [e for e in ENC_COLORS if e in set(stats[stats.model == model].encoding)]
    fig, axes = _panels(2, w=4.8, sharey=False)
    for enc in encs:
        s = stats[(stats.model == model) & (stats.encoding == enc)].sort_values("snr_pos")
        _line(axes[0], s.snr_pos, 100 * s.acc_mean, 100 * s.acc_std, ENC_COLORS[enc], ENC_MARKERS[enc], ENC_NAMES[enc])
        _line(axes[1], s.snr_pos, s.input_spikes_mean, None, ENC_COLORS[enc], ENC_MARKERS[enc], ENC_NAMES[enc])
    axes[0].set_ylabel("Test accuracy (%)")
    axes[0].set_title(f"Accuracy - {MODEL_TITLES[model]}")
    axes[1].set_ylabel("Input spikes per clip")
    axes[1].set_title("Input spikes from each encoding")
    axes[1].set_ylim(bottom=0)
    axes[1].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    for ax in axes:
        _snr_axis(ax, levels)
    _legend(fig, axes, ncol=3)
    _header(fig, "Ablation: filterbank (gammatone vs mel) x spike rule (adaptive threshold vs Poisson)",
            "Values for every line are in summary.md next to the figures folder. " + _subtitle(stats, protocol), y=1.2)
    save(fig, out / f"ablation{_suffix(protocol)}")


def fig_training(hist, out, protocol=0):
    h = hist[hist.noise_aug == protocol]
    if h.empty:
        return
    models = [m for m in list(SNN_MODELS) + list(BASELINES) if m in set(h.model)]
    fig, axes = _panels(len(models), w=3.2)
    for ax, model in zip(axes, models):
        for enc in [e for e in ENC_COLORS if e in set(h[h.model == model].encoding)]:
            g = h[(h.model == model) & (h.encoding == enc)].groupby("epoch")["val_acc"]
            m, s = 100 * g.mean(), 100 * g.std(ddof=1).fillna(0)
            color = BASELINES[model]["color"] if model in BASELINES else ENC_COLORS[enc]
            ax.plot(m.index, m.values, color=color, label=ENC_NAMES[enc] if model in SNN_MODELS else None)
            ax.fill_between(m.index, m - s, m + s, color=color, alpha=0.12, linewidth=0)
        ax.set_title(MODEL_TITLES[model].split(" (")[0])
        ax.set_xlabel("Epoch")
    axes[0].set_ylabel("Validation accuracy (%, clean)")
    _legend(fig, axes, ncol=2)
    _header(fig, "Training curves", "Clean validation accuracy per epoch, mean +- 1 s.d. over seeds.")
    save(fig, out / f"training_curves{_suffix(protocol)}")


def _suffix(protocol) -> str:
    return "" if protocol == 0 else f"_aug{protocol:g}"


# --------------------------------------------------------------------------- encoding illustration
def fig_encoding_example(cfg, data, out, index=None, noise_type="running_tap", snr=5.0, word="yes"):
    """The slide-7 illustration with real data: one clip, clean and in noise, both encodings."""
    import torch

    from .data import NoiseBank, mix_at_snr
    from .encoders import build_encoder, normalise01

    words = list(data.words)
    if index is None:
        index = int(np.flatnonzero(data.y["test"].numpy() == words.index(word))[0])
    clean = data.x["test"][index:index + 1].float() / 32768.0
    bank = NoiseBank(data.noise, cfg.data.noise_types, cfg.data.noise_split)
    noise = bank.fixed("test", noise_type, 1, clean.shape[1], seed=0)
    noisy = mix_at_snr(clean, noise, snr)
    encs = {name: build_encoder(name, cfg.encoder) for name in ("mel", "cochlea")}
    cf = {name: e.frontend.center_frequencies() for name, e in encs.items()}
    rows = [("Clean", clean), (f"{snr:g} dB SNR ({noise_type.replace('_', ' ')})", noisy)]
    fig, axes = plt.subplots(2, 4, figsize=(15, 5.6), squeeze=False)
    fig.subplots_adjust(hspace=0.45, wspace=0.24)
    for r, (label, wav) in enumerate(rows):
        with torch.no_grad():
            panels = []
            for name in ("mel", "cochlea"):
                level = encs[name].level(wav)
                spikes = encs[name](wav, torch.Generator().manual_seed(0))[:, 0].T   # (C, T)
                panels.append((name, normalise01(level)[0].numpy(), spikes.numpy()))
        for c, (name, img, spk) in enumerate(panels):
            ax_img, ax_spk = axes[r, 2 * c], axes[r, 2 * c + 1]
            front = "Log-mel spectrogram" if name == "mel" else "Cochleagram (gammatone)"
            ax_img.imshow(img, origin="lower", aspect="auto", cmap=SEQ_BLUE, extent=[0, 1, 0, img.shape[0]],
                          interpolation="nearest", vmin=0, vmax=1)
            cmap = ListedColormap([SURFACE, ENC_COLORS[name]])
            ax_spk.imshow(spk, origin="lower", aspect="auto", cmap=cmap, extent=[0, 1, 0, spk.shape[0]],
                          interpolation="nearest", vmin=0, vmax=1)
            rule = "Poisson rate spikes" if name == "mel" else "Adaptive-threshold spikes"
            ax_img.set_title(f"{front}", fontsize=9.5)
            ax_spk.set_title(f"{rule} - {int(spk.sum()):,} spikes", fontsize=9.5)
            for ax in (ax_img, ax_spk):
                ax.grid(False)
                ticks = [i for i, f in enumerate(cf[name]) if i % 8 == 0] + [len(cf[name]) - 1]
                ax.set_yticks([t + 0.5 for t in ticks])
                ax.set_yticklabels([f"{cf[name][t] / 1000:.1f}k" if cf[name][t] >= 1000 else f"{cf[name][t]:.0f}"
                                    for t in ticks] if ax is ax_img else [])
                ax.set_xticks([0, 0.5, 1.0])
                ax.set_xticklabels(["0", "0.5", "1 s"] if r == 1 else [])
                for sp in ax.spines.values():
                    sp.set_visible(False)
        axes[r, 0].set_ylabel(f"{label}\nchannel CF (Hz)", color=INK2)
    fig.text(0.01, 0.985, f'Same spoken word ("{words[int(data.y["test"][index])]}"), two encodings, clean and in noise',
             fontsize=13, fontweight="semibold", ha="left", va="bottom")
    fig.text(0.01, 0.955, f"Test clip {data.files['test'][index]}; 32 channels x 100 steps of 10 ms. "
             "Left pair: Path B (mel). Right pair: Path A (cochlea).", fontsize=9.5, color=INK2, ha="left", va="bottom")
    save(fig, out / "encoding_example")


# --------------------------------------------------------------------------- tables
def write_tables(df: pd.DataFrame, out_md: Path, out_csv: Path) -> None:
    stats = seed_stats(df, by=("noise_aug", "model", "encoding", "snr", "snr_pos"))
    stats.to_csv(out_csv, index=False)
    lines = ["# Results summary", "",
             "Mean +- s.d. over seeds; every noisy column is the mean of the 5 noise types.", ""]
    for protocol in sorted(stats.noise_aug.unique()):
        s = stats[stats.noise_aug == protocol]
        levels = [lv for lv in snr_levels(df) if lv in set(s.snr)]
        title = "clean training" if protocol == 0 else f"multi-condition training (p={protocol:g})"
        lines += [f"## Test accuracy (%) - {title}", "",
                  "| model | input | seeds | " + " | ".join(snr_tick(lv) for lv in levels) + " | drop clean -> worst |",
                  "|---|---|---|" + "---|" * (len(levels) + 1)]
        for (model, enc), g in s.groupby(["model", "encoding"], sort=False):
            g = g.set_index("snr")
            cells = [f"{100 * g.loc[lv, 'acc_mean']:.1f} +- {100 * g.loc[lv, 'acc_std']:.1f}" for lv in levels]
            drop = 100 * (g.loc[levels[0], "acc_mean"] - g.loc[levels[-1], "acc_mean"])
            lines.append(f"| {model} | {enc} | {int(g['n_seeds'].iloc[0])} | " + " | ".join(cells) + f" | {drop:.1f} |")
        sp = s[s.model.isin(SNN_MODELS)]
        if not sp.empty:
            lines += ["", f"## Spikes and efficiency - {title}", "",
                      "| model | input | SNR | input spikes | network spikes | total | acc per 1k spikes | SynOps |",
                      "|---|---|---|---|---|---|---|---|"]
            for _, r in sp.sort_values(["model", "encoding", "snr_pos"]).iterrows():
                lines.append(f"| {r.model} | {r.encoding} | {snr_tick(r.snr)} | {r.input_spikes_mean:,.0f} | "
                             f"{r.network_spikes_mean:,.0f} | {r.total_spikes_mean:,.0f} | "
                             f"{r.acc_per_kspike_mean:.3f} | {r.synops_mean:,.0f} |")
        lines.append("")
    sizes = df.drop_duplicates("model")[["model", "params", "macs"]]
    lines += ["## Model size", "", "| model | parameters | MACs per clip (non-spiking only) |", "|---|---|---|"]
    for _, r in sizes.iterrows():
        macs = f"{int(r.macs):,}" if pd.notna(r.macs) else "- (see SynOps)"
        lines.append(f"| {r.model} | {int(r.params):,} | {macs} |")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_all(runs_dir: Path, out_dir: Path, note: str = "") -> list[str]:
    """Every results figure + the summary tables. Returns the protocols found.

    ``note`` is prefixed to every figure subtitle, e.g. "Tuned encoders (chosen on validation)."
    """
    global _NOTE
    _NOTE = note
    apply_style()
    df, hist = load_results(runs_dir)
    if df.empty:
        raise FileNotFoundError(f"no metrics.json under {runs_dir}; train something first")
    out_dir.mkdir(parents=True, exist_ok=True)
    write_tables(df, out_dir.parent / "summary.md", out_dir.parent / "summary.csv")
    levels = snr_levels(df)
    protocols = sorted(df.noise_aug.unique())
    for protocol in protocols:
        d = df[df.noise_aug == protocol]
        stats = seed_stats(d)
        fig_accuracy_vs_snr(stats, levels, out_dir, protocol)
        fig_spikes(stats, levels, out_dir, protocol)
        fig_accuracy_per_spike(stats, levels, out_dir, protocol)
        fig_tradeoff(stats, levels, out_dir, protocol)
        fig_noise_types(d, out_dir, protocol)
        fig_ablation(stats, levels, out_dir, protocol)
        fig_training(hist, out_dir, protocol)
    return [str(p) for p in protocols]
