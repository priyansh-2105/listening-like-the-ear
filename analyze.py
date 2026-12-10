"""Extra analyses for a results folder: significance, fresh noise, energy, errors, streaming.

First re-test the saved models (no retraining), then analyse:

    python evaluate.py "results/tuned/runs/*" --noise-types white_noise pink_noise running_tap \\
        doing_the_dishes exercise_bike dude_miaowing babble --predictions --device cpu
    python evaluate.py "results/tuned/runs/*" --streaming --device cpu
    python analyze.py --runs results/tuned/runs

Writes <folder>/analysis.md and figures in <folder>/analysis/. Each section is skipped when its
inputs are missing:

1. Significance: cochlea vs mel on the same clips, from per-clip predictions. Gives the mean
   difference with a 95% bootstrap interval over test clips, and McNemar's exact test for each
   seed x noise type (Holm-corrected).
2. Fresh noise: the dataset's unused sixth recording (a cat meowing) and speech babble built from
   other words. No design decision ever saw either.
3. Energy: SynOps and MACs converted to energy per inference, using standard 45 nm figures.
4. Errors: which words fail at 0 dB, for each encoding.
5. Streaming: the causal encoder with a 0.5 s pre-roll, against the offline encoder.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from earkws import plotting
from earkws.config import SPIKING_MODELS, Config

STANDARD = ("white_noise", "pink_noise", "running_tap", "doing_the_dishes", "exercise_bike")
FRESH = {"dude_miaowing": "a cat meowing", "babble": "speech babble"}
PAIRS = (("cochlea", "mel"), ("cochlea", "mel_adaptive"), ("mel_adaptive", "mel"))
E_AC, E_MAC = 0.9e-12, 4.6e-12      # J per 32-bit float accumulate / multiply-accumulate, 45 nm (Horowitz 2014)
LEVELS = ["clean", "20", "10", "5", "0"]
NAMES = {"cochlea": "cochlea", "mel": "mel + Poisson", "mel_adaptive": "mel + adaptive",
         "gammatone_rate": "gammatone + Poisson", "cochlea_fixed": "cochlea, fixed threshold",
         "cnn": "CNN", "lstm": "BiLSTM"}


def label(model: str, enc: str) -> str:
    """Input name for tables: the non-spiking baselines read features, not spikes."""
    if model in ("cnn", "lstm"):
        return "log-mel" if enc == "mel" else f"{enc} features"
    return NAMES.get(enc, enc)


# --------------------------------------------------------------------------- loading
def load_runs(runs_dir: Path) -> list[dict]:
    runs = []
    for d in sorted(p for p in Path(runs_dir).iterdir() if (p / "metrics.json").exists()):
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        if "test" not in m:
            continue
        run = {"dir": d, "model": m["model"], "encoding": m["encoding"], "seed": m["seed"],
               "spiking": m["spiking"], "macs": m.get("macs"), "metrics": m, "cfg": Config.load(d / "config.json")}
        for key, name in (("extended", "metrics_extended.json"), ("streaming", "metrics_streaming.json")):
            f = d / name
            run[key] = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
        f = d / "metrics_extended_predictions.npz"
        run["pred"] = dict(np.load(f)) if f.exists() else None
        runs.append(run)
    return runs


def rows_of(metrics: dict) -> list[dict]:
    return metrics.get(metrics.get("eval_split", "test"), metrics.get("test", []))


def level_acc(rows: list[dict], noises) -> dict:
    """Accuracy per level: clean, and each SNR averaged over the given noise types."""
    out = {"clean": next(r["acc"] for r in rows if r["snr"] == "clean")}
    for lv in LEVELS[1:]:
        vals = [r["acc"] for r in rows if str(r["snr"]) == lv and r["noise"] in noises]
        if vals:
            out[lv] = float(np.mean(vals))
    return out


def groups(runs, spiking_only=False):
    out: dict[tuple, list] = {}
    for r in runs:
        if spiking_only and not r["spiking"]:
            continue
        out.setdefault((r["model"], r["encoding"]), []).append(r)
    order = {m: i for i, m in enumerate(list(SPIKING_MODELS) + ["cnn", "lstm"])}
    return dict(sorted(out.items(), key=lambda kv: (order.get(kv[0][0], 9), kv[0][1])))


def fmt(mean, sd=None):
    return f"{100 * mean:.1f}" if sd is None else f"{100 * mean:.1f} +- {100 * sd:.1f}"


def training_note(runs) -> str:
    """How the runs were trained, for figure subtitles."""
    cfgs = [r["cfg"] for r in runs]
    t = cfgs[0].train
    note = (f"Trained with noise (p = {t.noise_aug_prob:g}, {t.noise_aug_snr[0]:g}-{t.noise_aug_snr[1]:g} dB, "
            "the 5 standard recordings only)" if all(c.train.noise_aug_prob > 0 for c in cfgs)
            else "Trained on clean audio")
    return f"Streaming encoders, {note[0].lower()}{note[1:]}" if all(c.encoder.streaming for c in cfgs) else note


# --------------------------------------------------------------------------- 1. significance
def holm(pvals, alpha=0.05) -> np.ndarray:
    p = np.asarray(pvals)
    reject = np.zeros(len(p), dtype=bool)
    for rank, idx in enumerate(np.argsort(p)):
        if p[idx] > alpha / (len(p) - rank):
            break
        reject[idx] = True
    return reject


def mcnemar_p(a_correct: np.ndarray, b_correct: np.ndarray) -> float:
    """Exact two-sided McNemar test on paired per-clip correctness."""
    only_a = int((a_correct & ~b_correct).sum())
    only_b = int((~a_correct & b_correct).sum())
    if only_a + only_b == 0:
        return 1.0
    return float(binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue)


def bootstrap_diff(a_correct: np.ndarray, b_correct: np.ndarray, reps=10_000, seed=0):
    """Paired bootstrap over clips of the accuracy difference (inputs: (..., N) bool, N = clips)."""
    d = a_correct.reshape(-1, a_correct.shape[-1]).mean(0) - b_correct.reshape(-1, b_correct.shape[-1]).mean(0)
    rng = np.random.default_rng(seed)
    means = np.concatenate([d[rng.integers(0, len(d), size=(1000, len(d)))].mean(axis=1)
                            for _ in range(reps // 1000)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = max(2 * min((means <= 0).mean(), (means >= 0).mean()), 1 / len(means))
    return float(d.mean()), float(lo), float(hi), float(p)


def paired_test(runs, a, b, model, level, noises):
    A = {r["seed"]: r["pred"] for r in runs if r["model"] == model and r["encoding"] == a and r["pred"]}
    B = {r["seed"]: r["pred"] for r in runs if r["model"] == model and r["encoding"] == b and r["pred"]}
    seeds = sorted(set(A) & set(B))
    keys = ["clean"] if level == "clean" else [f"{n}_{level}" for n in noises]
    keys = [k for k in keys if seeds and all(k in A[s] and k in B[s] for s in seeds)]
    if not seeds or not keys:
        return None
    labels = A[seeds[0]]["labels"]
    ca = np.stack([[A[s][k] == labels for k in keys] for s in seeds])      # (seeds, conditions, clips)
    cb = np.stack([[B[s][k] == labels for k in keys] for s in seeds])
    diff, lo, hi, p = bootstrap_diff(ca, cb)
    pvals = [mcnemar_p(ca[i, j], cb[i, j]) for i in range(len(seeds)) for j in range(len(keys))]
    sig = holm(pvals)
    favour_a = sum(1 for i in range(len(seeds)) for j in range(len(keys))
                   if sig[i * len(keys) + j] and ca[i, j].mean() > cb[i, j].mean())
    return {"diff": diff, "lo": lo, "hi": hi, "p": p, "n_sig": int(sig.sum()), "n_a": favour_a,
            "n_tests": len(pvals)}


def significance_section(runs, noises, title, note) -> str:
    lines = []
    for a, b in PAIRS:
        for model in SPIKING_MODELS:
            results = [(lv, paired_test(runs, a, b, model, lv, noises)) for lv in LEVELS]
            results = [(lv, r) for lv, r in results if r]
            if not results:
                continue
            if not lines:
                lines += [f"## {title}", "", note, "",
                          "| comparison | model | SNR | difference (points) | 95% CI | bootstrap p | McNemar significant |",
                          "|---|---|---|---|---|---|---|"]
            for lv, r in results:
                p = "< 0.001" if r["p"] < 0.001 else f"{r['p']:.3f}"
                parts = ([f"{r['n_a']} for {NAMES[a]}"] if r["n_a"] else []) + \
                        ([f"{r['n_sig'] - r['n_a']} for {NAMES[b]}"] if r["n_sig"] > r["n_a"] else [])
                side = ", ".join(parts) or "-"
                lines.append(f"| {NAMES[a]} - {NAMES[b]} | {model} | {plotting.snr_tick(lv)} | "
                             f"{100 * r['diff']:+.1f} | [{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}] | {p} | "
                             f"{r['n_sig']} of {r['n_tests']} ({side}) |")
    return "\n".join(lines + [""]) if lines else ""


# --------------------------------------------------------------------------- 2. fresh noise
def fresh_section(runs, out: Path, note: str) -> str:
    have = [r for r in runs if r["extended"]]
    noises = [n for n in FRESH if any(n in r["extended"].get("noise_types", []) for r in have)]
    if not noises:
        return ""
    lines = ["## Fresh noise: never used for any design decision", "",
             "Test clips mixed with the dataset's unused sixth recording (a cat meowing) and with speech "
             f"babble (6 talkers saying other Speech Commands words). {training_note(have)}. Mean +- s.d. over "
             "seeds.", ""]
    for noise in noises:
        lines += [f"**{FRESH[noise].capitalize()}**", "",
                  "| model | input | " + " | ".join(plotting.snr_tick(lv) for lv in LEVELS[1:]) + " |",
                  "|---|---|" + "---|" * (len(LEVELS) - 1)]
        rows_df = []
        for (model, enc), rs in groups(have).items():
            accs = [level_acc(rows_of(r["extended"]), (noise,)) for r in rs]
            cells = [fmt(np.mean([a[lv] for a in accs]), np.std([a[lv] for a in accs], ddof=1) if len(accs) > 1 else None)
                     for lv in LEVELS[1:]]
            lines.append(f"| {model} | {label(model, enc)} | " + " | ".join(cells) + " |")
            for r in rs:
                for row in rows_of(r["extended"]):
                    if row["snr"] == "clean" or row["noise"] == noise:
                        rows_df.append({"run": r["dir"].name, "model": model, "encoding": enc, "seed": r["seed"],
                                        "snr": str(row["snr"]), "noise": row["noise"], "acc": row["acc"],
                                        **{k: row.get(k, np.nan) for k in plotting.METRICS[1:-1]}})
        lines.append("")
        df = pd.DataFrame(rows_df)
        df["snr_pos"] = df["snr"].map({s: i for i, s in enumerate(LEVELS)})
        df["acc_per_kspike"] = 1000.0 * df["acc"] / df["total_spikes"]
        stats = plotting.seed_stats(df)
        plotting.fig_accuracy_vs_snr(stats, LEVELS, out, name=f"fresh_{noise}",
                                     title=f"Accuracy in {FRESH[noise]}, a noise never used for any design decision",
                                     subtitle=f"{note}{training_note(have)}; line = mean over seeds, band = +-1 s.d.")
        sig = significance_section(runs, (noise,), "", "")
        if sig:
            body = [ln for ln in sig.splitlines()
                    if ln.startswith("| ") and "comparison" not in ln and "| clean |" not in ln]
            lines += [f"Significance in {FRESH[noise]} (same tests as above):", "",
                      "| comparison | model | SNR | difference (points) | 95% CI | bootstrap p | McNemar significant |",
                      "|---|---|---|---|---|---|---|"] + body + [""]
    return "\n".join(lines)


# --------------------------------------------------------------------------- 3. energy
def neuron_updates(model: str, cfg: Config) -> int:
    """Membrane updates per clip (one multiply-accumulate each) for a spiking model."""
    net, steps, k = cfg.net, cfg.encoder.num_steps, len(cfg.data.words)
    if model == "shallow":
        return (net.hidden + k) * steps
    pooled = steps // net.pool
    if model == "medium":
        return net.conv_channels * steps + (net.hidden + k) * pooled
    return net.conv_channels * steps + (2 * net.hidden + k) * pooled


FRONTEND = {"cochlea": "gammatone", "gammatone_rate": "gammatone", "cochlea_fixed": "gammatone",
            "mel": "mel", "mel_adaptive": "mel"}


def frontend_macs(frontend: str, cfg: Config) -> float:
    """Multiply-accumulates per 1 s clip if the front end is computed digitally (not in the network energy)."""
    e, sr = cfg.encoder, cfg.data.sample_rate
    if frontend == "gammatone":      # order-4 gammatone = 4 biquads (5 MACs each); + square and frame-window (3)
        return float(e.n_channels * sr * (e.gt_order * 5 + 3))
    n = e.n_fft                      # per frame: FFT (~N log2 N), window, power, triangular mel weights
    return float(e.num_steps * (n * np.log2(n) + 2 * n + 2 * (n // 2 + 1)))


def energy_section(runs, out: Path) -> str:
    rows, cnn = [], None
    for (model, enc), rs in groups(runs).items():
        if rs[0]["spiking"]:
            per = []
            for r in rs:
                test = rows_of(r["metrics"])
                clean = next(x for x in test if x["snr"] == "clean")["synops"]
                worst = np.mean([x["synops"] for x in test if str(x["snr"]) == "0" and x["noise"] in STANDARD])
                per.append((clean, worst))
            syn_clean, syn_worst = np.mean(per, axis=0)
            upd = neuron_updates(model, rs[0]["cfg"])
            e_clean, e_worst = syn_clean * E_AC + upd * E_MAC, syn_worst * E_AC + upd * E_MAC
            rows.append((model, enc, f"{syn_clean / 1e3:,.0f}k / {syn_worst / 1e3:,.0f}k SynOps + {upd / 1e3:.1f}k updates",
                         e_clean, e_worst))
        else:
            e = rs[0]["macs"] * E_MAC
            rows.append((model, enc, f"{rs[0]['macs'] / 1e6:.1f}M MACs", e, e))
            if model == "cnn":
                cnn = e
    if not rows:
        return ""
    lines = ["## Energy per inference (estimate)", "",
             "Synaptic events (SynOps) cost one accumulate, about 0.9 pJ, and each neuron's membrane update "
             "per step one multiply-accumulate, about 4.6 pJ. The non-spiking models pay 4.6 pJ per MAC. Figures "
             "are for 32-bit float arithmetic at 45 nm (Horowitz, ISSCC 2014), on event-driven hardware for "
             "the SNNs. Memory traffic and the shared front end (filterbank or mel spectrogram) are not "
             "counted, so read the ratios, not the absolute values.", "",
             "| model | input | operations (clean / 0 dB) | energy clean | energy 0 dB |" + (" vs CNN (0 dB) |" if cnn else ""),
             "|---|---|---|---|---|" + ("---|" if cnn else "")]
    for model, enc, ops, e_clean, e_worst in rows:
        ratio = (f" {cnn / e_worst:,.0f}x less |" if e_worst < cnn else " - |") if cnn else ""
        lines.append(f"| {model} | {label(model, enc)} | {ops} | {e_clean * 1e9:,.0f} nJ | {e_worst * 1e9:,.0f} nJ |{ratio}")
    fe = {}
    for r in runs:
        kind = FRONTEND.get(r["encoding"], "mel")
        fe.setdefault(kind, frontend_macs(kind, r["cfg"]))
    if "gammatone" in fe and "mel" in fe:
        cnn_macs = next((r["macs"] for r in runs if r["model"] == "cnn" and r["macs"]), None)
        vs = f", more than the whole CNN ({cnn_macs / 1e6:.1f}M)" if cnn_macs and fe["gammatone"] > cnn_macs else ""
        lines += ["", f"**The front end is not in this table.** Computed digitally, the mel spectrogram costs about "
                  f"{fe['mel'] / 1e6:.1f}M MACs ({fe['mel'] * E_MAC * 1e9:,.0f} nJ) per clip, for the mel SNNs and the "
                  f"non-spiking baselines alike. A gammatone bank built from 4 biquads per channel costs about "
                  f"{fe['gammatone'] / 1e6:.1f}M MACs ({fe['gammatone'] * E_MAC * 1e9:,.0f} nJ){vs}. With a digital front "
                  "end, the cochlea path saves energy only inside the network. An end-to-end saving needs an analog "
                  "or event-driven front end, such as a silicon cochlea (Chan, Liu & van Schaik 2007). This project's "
                  "FFT convolution is for training speed, not an efficient implementation."]
    plot_energy(rows, out)
    return "\n".join(lines + ["", "![energy](analysis/energy.png)", ""])


def plot_energy(rows, out: Path) -> None:
    import matplotlib.pyplot as plt
    plotting.apply_style()
    labels = [f"{NAMES.get(m, m) if m in plotting.BASELINES else m} - {label(m, e)}" for m, e, *_ in rows]
    fig, ax = plt.subplots(figsize=(7.6, 0.36 * len(rows) + 1.3))
    for i, (model, enc, _, e_clean, e_worst) in enumerate(rows):
        if model in plotting.BASELINES:                      # references in gray, like every other chart
            color = plotting.BASELINES[model]["color"]
        else:
            color = plotting.ENC_COLORS.get(enc, plotting.INK2)
        ax.plot([e_clean * 1e9, e_worst * 1e9], [i, i], color=color, lw=1.5, zorder=2)
        ax.plot(e_clean * 1e9, i, "o", color=plotting.SURFACE, markeredgecolor=color, markeredgewidth=1.6,
                markersize=7, zorder=3, label="clean" if i == 0 else None)
        ax.plot(e_worst * 1e9, i, "o", color=color, markeredgecolor=plotting.SURFACE, markeredgewidth=1.4,
                markersize=7, zorder=3, label="0 dB" if i == 0 else None)
    ax.set_xscale("log")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    ax.set_xlabel("Estimated energy per 1 s clip (nJ, log scale)")
    handles = [plt.Line2D([], [], marker="o", ls="", color=plotting.SURFACE, markeredgecolor=plotting.INK2,
                          markersize=7, label="clean"),
               plt.Line2D([], [], marker="o", ls="", color=plotting.INK2, markersize=7, label="0 dB")]
    ax.legend(handles=handles, loc="upper right")
    plotting._header(fig, "Estimated energy per inference",
                     "SNNs: SynOps x 0.9 pJ + membrane updates x 4.6 pJ; non-spiking: MACs x 4.6 pJ (45 nm). "
                     "Ratios matter more than absolute values.", y=0.965)
    plotting.save(fig, out / "energy")


# --------------------------------------------------------------------------- 4. errors
def errors_section(runs, out: Path) -> str:
    words = None
    mats = {}
    for (model, enc), rs in groups(runs, spiking_only=True).items():
        if enc not in ("cochlea", "mel"):
            continue
        total = None
        for r in rs:
            words = words or list(r["cfg"].data.words)
            for x in rows_of(r["metrics"]):
                if str(x["snr"]) == "0" and x["noise"] in STANDARD:
                    c = np.array(x["confusion"], dtype=float)
                    total = c if total is None else total + c
        if total is not None:
            mats[(model, enc)] = total / total.sum(axis=1, keepdims=True)
    if not mats:
        return ""
    lines = ["## Errors at 0 dB", "",
             "Per-word accuracy at 0 dB (mean of the 5 standard noise types and all seeds); the full "
             "confusion matrices are in the figure.", "",
             "| model | input | " + " | ".join(words) + " | most common mistake |", "|---|---|" + "---|" * (len(words) + 1)]
    for (model, enc), m in mats.items():
        off = m.copy()
        np.fill_diagonal(off, 0)
        i, j = np.unravel_index(off.argmax(), off.shape)
        lines.append(f"| {model} | {NAMES[enc]} | " + " | ".join(f"{100 * m[k, k]:.0f}%" for k in range(len(words)))
                     + f" | '{words[i]}' heard as '{words[j]}' ({100 * off[i, j]:.0f}%) |")
    plot_confusions(mats, words, out)
    return "\n".join(lines + ["", "![confusions](analysis/confusions_0dB.png)", ""])


def plot_confusions(mats, words, out: Path) -> None:
    import matplotlib.pyplot as plt
    plotting.apply_style()
    models = [m for m in SPIKING_MODELS if any(k[0] == m for k in mats)]
    encs = [e for e in ("cochlea", "mel") if any(k[1] == e for k in mats)]
    # one row per encoding and one column per model; a single model gets its encodings side by side
    grid = [[(m, e) for m in models] for e in encs] if len(models) > 1 else [[(models[0], e) for e in encs]]
    n_rows, n_cols = len(grid), len(grid[0])
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.1 * n_cols, 3.0 * n_rows), squeeze=False)
    fig.subplots_adjust(wspace=0.35, hspace=0.45)
    for i, row in enumerate(grid):
        for j, (model, enc) in enumerate(row):
            ax = axes[i, j]
            ax.grid(False)
            m = mats.get((model, enc))
            if m is None:
                ax.axis("off")
                continue
            ax.imshow(m, cmap=plotting.SEQ_BLUE, vmin=0, vmax=1)
            for a in range(len(words)):
                for b in range(len(words)):
                    ax.text(b, a, f"{100 * m[a, b]:.0f}", ha="center", va="center", fontsize=8.5,
                            color="#ffffff" if m[a, b] > 0.6 else plotting.INK)
            ax.set_xticks(range(len(words)))
            ax.set_xticklabels(words)
            ax.set_yticks(range(len(words)))
            ax.set_yticklabels(words)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(f"{plotting.MODEL_TITLES[model].split(' - ')[0]}, {NAMES[enc]}", fontsize=9.5)
            if j == 0:
                ax.set_ylabel("true word")
            if i == n_rows - 1:
                ax.set_xlabel("predicted word")
    plotting._header(fig, "What each network hears at 0 dB (% of each true word)",
                     "Mean of the 5 standard noise types and all seeds; each row sums to 100%.",
                     y=0.93 if n_rows > 1 else 0.96)
    plotting.save(fig, out / "confusions_0dB")


# --------------------------------------------------------------------------- 5. streaming
def streaming_section(runs, trained=None) -> str:
    """Offline vs streaming encoder for the same networks; with `trained`, also networks trained streaming."""
    have = groups([r for r in runs if r["streaming"]], spiking_only=True)
    if not have:
        return ""
    lines = ["## Streaming encoder (causal, 0.5 s pre-roll)", "",
             "The same trained networks, unchanged, fed by the causal version of their encoder. Every "
             "whole-clip quantity is replaced by a running estimate, and each clip gets 0.5 s of "
             "pre-roll: the same noise plus the clip's own room tone (`earkws/streaming.py`). Accuracy (%) is "
             "the mean over seeds, offline -> streaming.", "",
             "| model | input | " + " | ".join(plotting.snr_tick(lv) for lv in LEVELS) + " | input spikes clean -> 0 dB (streaming) |",
             "|---|---|" + "---|" * (len(LEVELS) + 1)]
    for (model, enc), rs in have.items():
        off = [level_acc(rows_of(r["metrics"]), STANDARD) for r in rs]
        on = [level_acc(rows_of(r["streaming"]), STANDARD) for r in rs]
        cells = [f"{100 * np.mean([o[lv] for o in off]):.1f} -> {100 * np.mean([s[lv] for s in on]):.1f}" for lv in LEVELS]
        sp = [rows_of(r["streaming"]) for r in rs]
        in_clean = np.mean([next(x for x in s if x["snr"] == "clean")["input_spikes"] for s in sp])
        in_worst = np.mean([np.mean([x["input_spikes"] for x in s if str(x["snr"]) == "0"]) for s in sp])
        lines.append(f"| {model} | {NAMES.get(enc, enc)} | " + " | ".join(cells) + f" | {in_clean:,.0f} -> {in_worst:,.0f} |")
    both = [(key, rs) for key, rs in groups(trained or [], spiking_only=True).items() if key in have]
    if both:
        n_seeds = max(len(rs) for _, rs in both)
        lines += ["", "**Trained for streaming.** The same architecture trained from scratch with the streaming "
                  f"encoder (same settings, {n_seeds} seeds), against the two rows above. Mean +- s.d. over seeds.", "",
                  "| model | input | encoder: training -> test | " + " | ".join(plotting.snr_tick(lv) for lv in LEVELS)
                  + " | total spikes clean -> 0 dB |", "|---|---|---|" + "---|" * (len(LEVELS) + 1)]
        for (model, enc), rs_trained in both:
            variants = (("offline -> offline", [rows_of(r["metrics"]) for r in have[(model, enc)]]),
                        ("offline -> streaming", [rows_of(r["streaming"]) for r in have[(model, enc)]]),
                        ("streaming -> streaming", [rows_of(r["metrics"]) for r in rs_trained]))
            for i, (name, rowsets) in enumerate(variants):
                accs = [level_acc(rows, STANDARD) for rows in rowsets]
                cells = [fmt(np.mean([a[lv] for a in accs]), np.std([a[lv] for a in accs], ddof=1) if len(accs) > 1 else None)
                         for lv in LEVELS]
                clean = np.mean([next(x for x in rows if x["snr"] == "clean")["total_spikes"] for rows in rowsets])
                worst = np.mean([np.mean([x["total_spikes"] for x in rows if str(x["snr"]) == "0" and x["noise"] in STANDARD])
                                 for rows in rowsets])
                head = f"| {model} | {NAMES.get(enc, enc)} |" if i == 0 else "| | |"
                lines.append(f"{head} {name} | " + " | ".join(cells) + f" | {clean:,.0f} -> {worst:,.0f} |")
    return "\n".join(lines + [""])


# --------------------------------------------------------------------------- main
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", required=True, help="folder of run folders, e.g. results/tuned/runs")
    p.add_argument("--note", default="", help="text prefixed to figure subtitles")
    p.add_argument("--streaming-trained", metavar="FOLDER",
                   help="runs trained with the streaming encoder (e.g. results/streaming/runs), compared in section 5")
    args = p.parse_args()
    runs_dir = Path(args.runs)
    out = runs_dir.parent / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    plotting.apply_style()
    runs = load_runs(runs_dir)
    if not runs:
        sys.exit(f"no finished runs in {runs_dir}")
    note = f"{args.note} " if args.note else ""
    sections = [
        significance_section(
            runs, STANDARD, "Significance: is the cochlea advantage real?",
            "Same test clips, same noise, same seeds. The difference is the first encoding's accuracy minus "
            "the second's, in percentage points: the mean of 3 seeds x 5 noise types, with a 95% bootstrap "
            "interval over the 1,655 test clips. McNemar's exact test runs on each seed x noise pair; "
            "'k of n' counts the significant pairs after Holm correction (alpha 0.05)."),
        fresh_section(runs, out, note),
        energy_section(runs, out),
        errors_section(runs, out),
        streaming_section(runs, load_runs(Path(args.streaming_trained)) if args.streaming_trained else None),
    ]
    sections = [s for s in sections if s]
    if not any(r["pred"] for r in runs):
        sections.insert(0, "*No per-clip predictions yet: run `evaluate.py ... --predictions` for the "
                           "significance tests.*\n")
    text = f"# Further analyses: `{runs_dir.as_posix()}`\n\n" + "\n".join(sections)
    (runs_dir.parent / "analysis.md").write_text(text, encoding="utf-8")
    print(f"analysis -> {runs_dir.parent / 'analysis.md'}\nfigures  -> {out}")


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    main()
