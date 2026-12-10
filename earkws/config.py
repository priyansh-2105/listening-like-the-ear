"""Experiment configuration.

One nested dataclass (`Config`) describes a run. Defaults live here; any field can be changed from
the command line with ``--set section.field=value``, for example::

    python train.py --model deep --encoding mel --set encoder.rate_gain=0.5 train.lr=1e-3

The resolved config is written to ``<run_dir>/config.json`` so every number in the report can be
traced back to the exact settings that produced it.
"""
from __future__ import annotations

import argparse
import ast
import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SPIKING_MODELS = ("shallow", "medium", "deep")   # Models 1-3 of the architecture diagram
BASELINE_MODELS = ("cnn", "lstm")                 # non-spiking references (slides: CNN, diagram: BiLSTM)
ENCODINGS = (
    "cochlea",         # Path A: gammatone filterbank + adaptive threshold spikes  (main comparison)
    "mel",             # Path B: mel spectrogram + Poisson rate spikes             (main comparison)
    "gammatone_rate",  # ablation: gammatone front end with Path B's Poisson spikes
    "mel_adaptive",    # ablation: mel front end with Path A's adaptive threshold spikes
    "cochlea_fixed",   # ablation: gammatone with one global threshold (no adaptation)
)


@dataclass
class DataConfig:
    root: str = str(PROJECT_ROOT / "data")
    words: tuple = ("yes", "no", "up", "down")
    sample_rate: int = 16000
    clip_samples: int = 16000                 # 1 s clips
    # The dataset's own background recordings listed in the proposal (dude_miaowing.wav is unused).
    noise_types: tuple = ("white_noise", "pink_noise", "running_tap", "doing_the_dishes", "exercise_bike")
    # Each noise file is cut in time, so train / val / test never share noise audio:
    # [0, 0.6) -> train, [0.6, 0.8) -> val, [0.8, 1.0] -> test.
    noise_split: tuple = (0.6, 0.8)


@dataclass
class EncoderConfig:
    # --- Shared analysis settings: identical for both paths, so only the encoding differs.
    n_channels: int = 32          # gammatone channels == mel bands
    f_min: float = 50.0           # Hz
    f_max: float = 7600.0         # Hz (just below the 8 kHz Nyquist limit)
    win_ms: float = 20.0          # "temporal binning: 20 ms" analysis window ...
    hop_ms: float = 10.0          # ... every 10 ms  ->  1 s clip = 100 time steps
    num_steps: int = 100
    top_db: float = 80.0          # keep at most 80 dB of dynamic range below each clip's peak
    # --- Path A: cochlea
    gt_order: int = 4             # gammatone filter order
    gt_ir_ms: float = 128.0       # FIR length; long enough for the slow 50 Hz channel to decay
    delta_db: float = 10.0        # a channel fires when it is this many dB above its background
    floor_quantile: float = 0.2   # warm start of each channel's background (per clip quantile)
    tau_rise_ms: float = 500.0    # the background estimate creeps up slowly while sound is on ...
    tau_fall_ms: float = 50.0     # ... and drops quickly when it stops (auditory adaptation)
    fixed_db: float = 30.0        # 'cochlea_fixed' ablation: fire when within this many dB of the peak
    # Adaptive rule only: a channel must also be within range_db of the clip's peak level, like the
    # limited dynamic range of an auditory-nerve fibre. 0 = off (the default; used by all main runs).
    range_db: float = 0.0
    # --- Path B: mel spectrogram
    n_fft: int = 512
    rate_gain: float = 1.0        # Poisson spike probability = gain * normalised intensity
    # --- Streaming: causal encoder with running estimates and a pre-roll (earkws/streaming.py),
    # used for training and testing when True. False = the offline encoder (all main results).
    streaming: bool = False
    preroll_ms: float = 500.0


@dataclass
class NetConfig:
    # Spiking networks (snnTorch LIF neurons, surrogate-gradient BPTT)
    hidden: int = 128             # recurrent LIF layer width
    conv_channels: int = 64       # Models 2-3: Conv1d output channels
    conv_kernel: int = 5          # 5 steps = 50 ms temporal receptive field
    pool: int = 2                 # MaxPool1d over time (100 -> 50 steps)
    beta: float = 0.9             # membrane decay per 10 ms step (tau ~ 95 ms); learnable per neuron
    learn_beta: bool = True
    threshold: float = 1.0
    surrogate_slope: float = 25.0  # fast-sigmoid surrogate gradient (SuperSpike, Neftci et al. 2019)
    readout: str = "mean"         # how the readout membrane trace becomes logits: mean | max | last
    dropout: float = 0.1          # dropout on hidden spikes (mask shared across time)
    # "fast": snnTorch's Leaky equations + surrogate, stepped in one lean loop (~2.4x faster);
    # "snntorch": call snn.Leaky every step. Both give identical outputs (see tests).
    neuron_impl: str = "fast"
    # Non-spiking baselines
    cnn_channels: tuple = (16, 32, 64, 64)
    lstm_hidden: int = 64
    lstm_layers: int = 2
    baseline_dropout: float = 0.2


@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 128
    lr: float = 2e-3
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    time_shift_ms: float = 100.0  # random +-100 ms shift (standard Speech Commands augmentation)
    # 0.0 = train on clean audio only and test in noise (default: isolates encoding robustness).
    # e.g. 0.8 = multi-condition training: mix training noise into 80% of training clips.
    noise_aug_prob: float = 0.0
    noise_aug_snr: tuple = (0.0, 20.0)  # dB range sampled uniformly when noise_aug_prob > 0
    spike_reg: float = 0.0        # optional penalty on network firing rate (same for every encoding)
    device: str = "auto"          # auto | cuda | cpu
    threads: int = 0              # CPU threads for this run (0 = PyTorch default); see run_all.py --jobs


@dataclass
class EvalConfig:
    snrs: tuple = (20, 10, 5, 0)  # plus "clean"
    seed: int = 1234              # fixes noise offsets and Poisson draws, identical for every model
    batch_size: int = 256
    split: str = "test"           # "test" for reported results; "val" while tuning (sweep.py)


@dataclass
class Config:
    model: str = "shallow"        # shallow | medium | deep | cnn | lstm
    encoding: str = "cochlea"     # see ENCODINGS; baselines use the encoding's front end without spikes
    seed: int = 0
    run_name: str = ""            # default: <model>_<encoding>_s<seed>[_aug]
    out_dir: str = str(PROJECT_ROOT / "results" / "runs")
    data: DataConfig = field(default_factory=DataConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    net: NetConfig = field(default_factory=NetConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    @property
    def spiking(self) -> bool:
        return self.model in SPIKING_MODELS

    @property
    def name(self) -> str:
        if self.run_name:
            return self.run_name
        name = f"{self.model}_{self.encoding}_s{self.seed}"
        return name + ("_aug" if self.train.noise_aug_prob > 0 else "")

    @property
    def run_dir(self) -> Path:
        return Path(self.out_dir) / self.name

    def validate(self) -> "Config":
        if self.model not in SPIKING_MODELS + BASELINE_MODELS:
            raise ValueError(f"unknown model {self.model!r}; choose from {SPIKING_MODELS + BASELINE_MODELS}")
        if self.encoding not in ENCODINGS:
            raise ValueError(f"unknown encoding {self.encoding!r}; choose from {ENCODINGS}")
        if self.net.readout not in ("mean", "max", "last"):
            raise ValueError("net.readout must be mean, max or last")
        if self.net.neuron_impl not in ("fast", "snntorch"):
            raise ValueError("net.neuron_impl must be fast or snntorch")
        if self.eval.split not in ("val", "test"):
            raise ValueError("eval.split must be val or test")
        return self

    # ------------------------------------------------------------------ (de)serialisation
    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: Path) -> None:
        """Write JSON with folder paths relative to the project, so results move between machines."""
        d = self.to_dict()
        d["out_dir"] = _portable(d["out_dir"])
        d["data"]["root"] = _portable(d["data"]["root"])
        path.write_text(json.dumps(d, indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        return _from_dict(cls, d)

    @classmethod
    def load(cls, path: Path) -> "Config":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if "out_dir" in d:
            d["out_dir"] = _resolve(d["out_dir"])
        if "root" in d.get("data", {}):
            root = _resolve(d["data"]["root"])
            # a config written on another machine may point at a folder that does not exist here
            d["data"]["root"] = root if Path(root).exists() else DataConfig().root
        return cls.from_dict(d)

    def override(self, assignments: list[str] | None) -> "Config":
        """Apply ``section.field=value`` strings (values parsed as Python literals when possible)."""
        for item in assignments or []:
            if "=" not in item:
                raise ValueError(f"--set expects key=value, got {item!r}")
            key, raw = item.split("=", 1)
            *path, leaf = key.strip().split(".")
            obj: Any = self
            for part in path:
                obj = getattr(obj, part)
            if not hasattr(obj, leaf):
                raise ValueError(f"unknown config key {key!r}")
            setattr(obj, leaf, _coerce(raw.strip(), getattr(obj, leaf)))
        return self


def _portable(path: str) -> str:
    """Inside the project -> relative POSIX path ("results/runs"); anywhere else -> unchanged."""
    p = Path(path)
    try:
        return p.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def _resolve(path: str) -> str:
    return str(PROJECT_ROOT / path) if not Path(path).is_absolute() else str(path)


def _coerce(raw: str, current: Any) -> Any:
    try:
        value = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        value = raw                                   # plain string, e.g. encoding=mel
    if isinstance(current, bool):
        return value.lower() in ("1", "true", "yes", "on") if isinstance(value, str) else bool(value)
    if isinstance(current, float) and isinstance(value, (int, float)):
        return float(value)
    if isinstance(current, int) and isinstance(value, (int, float)):
        return int(value)
    if isinstance(current, tuple):
        return tuple(value) if isinstance(value, (list, tuple)) else (value,)
    return value


def _from_dict(cls, d: dict):
    defaults = cls()
    kwargs = {}
    for f in fields(cls):
        if f.name not in d:
            continue
        value, default = d[f.name], getattr(defaults, f.name)
        if is_dataclass(default):
            value = _from_dict(type(default), value)
        elif isinstance(default, tuple) and isinstance(value, list):
            value = tuple(value)
        kwargs[f.name] = value
    return cls(**kwargs)


# ---------------------------------------------------------------------- command line helpers
def add_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", choices=SPIKING_MODELS + BASELINE_MODELS, help="network (default: shallow)")
    parser.add_argument("--encoding", choices=ENCODINGS, help="input encoding (default: cochlea)")
    parser.add_argument("--seed", type=int, help="training seed (default: 0)")
    parser.add_argument("--epochs", type=int, help="training epochs (default: 30)")
    parser.add_argument("--noise-aug", type=float, metavar="P",
                        help="multi-condition training: mix training noise into a fraction P of clips")
    parser.add_argument("--device", help="auto | cuda | cpu")
    parser.add_argument("--run-name", help="output folder name under results/runs")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="override any config field, e.g. --set encoder.delta_db=8 net.hidden=256")


def config_from_args(args: argparse.Namespace, base: Config | None = None) -> Config:
    cfg = base or Config()
    if getattr(args, "model", None):
        cfg.model = args.model
    if getattr(args, "encoding", None):
        cfg.encoding = args.encoding
    if getattr(args, "seed", None) is not None:
        cfg.seed = args.seed
    if getattr(args, "epochs", None) is not None:
        cfg.train.epochs = args.epochs
    if getattr(args, "noise_aug", None) is not None:
        cfg.train.noise_aug_prob = args.noise_aug
    if getattr(args, "device", None):
        cfg.train.device = args.device
    if getattr(args, "run_name", None):
        cfg.run_name = args.run_name
    cfg.override(getattr(args, "set", []))
    return cfg.validate()
