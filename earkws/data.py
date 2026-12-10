"""Google Speech Commands v0.02 (Warden, 2018): download, 4-word subset, background noise, mixing.

The 2.3 GB archive is read once, as a stream, keeping only the clips of the chosen words and the
``_background_noise_`` recordings. Everything is stored in one ``.npz`` cache (~0.5 GB), so training
never touches thousands of small files and never needs torchaudio's audio I/O backends.
The official ``validation_list.txt`` / ``testing_list.txt`` define the (speaker-disjoint) splits.
"""
from __future__ import annotations

import io
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly
from tqdm import tqdm

from .config import DataConfig

ARCHIVE_NAME = "speech_commands_v0.02.tar.gz"
ARCHIVE_URLS = (
    "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz",
    "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz",
)
ARCHIVE_BYTES = 2_428_923_189
NOISE_DIR = "_background_noise_"
SPLITS = ("train", "val", "test")


def archive_path(cfg: DataConfig) -> Path:
    return Path(cfg.root) / "raw" / ARCHIVE_NAME


def cache_path(cfg: DataConfig) -> Path:
    return Path(cfg.root) / "cache" / f"speech_commands_v0.02_{'-'.join(cfg.words)}.npz"


# --------------------------------------------------------------------------- download + cache
def download_archive(dest: Path) -> Path:
    """Download the archive to ``dest`` unless it is already there."""
    if dest.exists():
        if dest.stat().st_size != ARCHIVE_BYTES:
            print(f"warning: {dest} has {dest.stat().st_size} bytes (expected {ARCHIVE_BYTES}); "
                  "delete it if reading fails")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    last_err: Exception | None = None
    for url in ARCHIVE_URLS:
        try:
            with urllib.request.urlopen(url) as resp, open(tmp, "wb") as f:
                total = int(resp.headers.get("Content-Length", 0)) or None
                with tqdm(total=total, unit="B", unit_scale=True, desc="downloading") as bar:
                    while chunk := resp.read(1 << 20):
                        f.write(chunk)
                        bar.update(len(chunk))
            tmp.replace(dest)
            return dest
        except OSError as err:
            last_err = err
            print(f"download from {url} failed: {err}")
    raise RuntimeError(f"could not download Speech Commands: {last_err}")


def _decode_wav(raw: bytes, target_sr: int) -> np.ndarray:
    """WAV bytes -> float32 mono waveform in [-1, 1] at ``target_sr``."""
    sr, x = wavfile.read(io.BytesIO(raw))
    if x.dtype == np.int16:
        x = x.astype(np.float32) / 32768.0
    elif x.dtype == np.int32:
        x = x.astype(np.float32) / 2147483648.0
    elif x.dtype == np.uint8:
        x = (x.astype(np.float32) - 128.0) / 128.0
    else:
        x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != target_sr:
        g = np.gcd(sr, target_sr)
        x = resample_poly(x, target_sr // g, sr // g).astype(np.float32)
    return x


def _to_clip(x: np.ndarray, n: int) -> np.ndarray:
    """float waveform -> int16 clip of exactly ``n`` samples (zero-padded at the end)."""
    out = np.zeros(n, dtype=np.int16)
    x = np.clip(np.round(x[:n] * 32768.0), -32768, 32767).astype(np.int16)
    out[: len(x)] = x
    return out


def build_cache(cfg: DataConfig, archive: Path | None = None) -> Path:
    """Stream through the archive once and write the subset cache."""
    archive = Path(archive) if archive else archive_path(cfg)
    words = list(cfg.words)
    clips: dict[str, np.ndarray] = {}
    noise: dict[str, np.ndarray] = {}
    lists: dict[str, set[str]] = {}
    with tarfile.open(archive, mode="r|gz") as tar:
        for member in tqdm(tar, desc="reading archive", unit=" files", mininterval=2.0):
            if not member.isfile():
                continue
            name = member.name[2:] if member.name.startswith("./") else member.name
            folder, _, fname = name.rpartition("/")
            if name in ("validation_list.txt", "testing_list.txt"):
                lists[name] = set(tar.extractfile(member).read().decode("utf-8").split())
            elif folder in words and fname.endswith(".wav"):
                wav = _decode_wav(tar.extractfile(member).read(), cfg.sample_rate)
                clips[name] = _to_clip(wav, cfg.clip_samples)
            elif folder == NOISE_DIR and fname.endswith(".wav"):
                noise[fname[:-4]] = _decode_wav(tar.extractfile(member).read(), cfg.sample_rate)

    if len(lists) != 2 or not clips or not noise:
        raise RuntimeError("archive incomplete: split lists, word clips or background noise missing")

    def split_of(name: str) -> str:
        if name in lists["validation_list.txt"]:
            return "val"
        if name in lists["testing_list.txt"]:
            return "test"
        return "train"

    arrays: dict[str, np.ndarray] = {"words": np.array(words)}
    for split in SPLITS:
        names = sorted(n for n in clips if split_of(n) == split)
        arrays[f"x_{split}"] = np.stack([clips[n] for n in names])
        arrays[f"y_{split}"] = np.array([words.index(n.split("/")[0]) for n in names], dtype=np.int64)
        arrays[f"files_{split}"] = np.array(names)
    for key, wav in noise.items():
        arrays[f"noise_{key}"] = wav
    path = cache_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    return path


# --------------------------------------------------------------------------- extra test noise
# Other Speech Commands words (never the keywords), used to build speech babble: a fresh, hard,
# non-stationary test noise that no design decision ever saw.
BABBLE_WORDS = ("bed", "bird", "cat", "dog", "eight", "five", "four", "happy", "house", "marvin",
                "nine", "one", "seven", "sheila", "six", "three", "tree", "two", "wow", "zero")


def extra_noise_path(cfg: DataConfig) -> Path:
    return Path(cfg.root) / "cache" / "extra_noise.npz"


def _trim(x: np.ndarray, top_db: float = 35.0, frame: int = 320) -> np.ndarray:
    """Keep the part of a clip within top_db of its loudest 20 ms frame (drops silence at the ends)."""
    n = len(x) // frame
    if n == 0:
        return x
    db = 10 * np.log10((x[: n * frame].reshape(n, frame) ** 2).mean(axis=1) + 1e-12)
    keep = np.flatnonzero(db > db.max() - top_db)
    return x[keep[0] * frame: (keep[-1] + 1) * frame]


def build_babble(cfg: DataConfig, archive: Path | None = None, words=BABBLE_WORDS, talkers: int = 6,
                 seconds: float = 100.0, per_word: int = 60, seed: int = 0) -> Path:
    """Speech babble: ``talkers`` streams of other words' clips (trimmed, equal loudness), summed.

    Saved to data/cache/extra_noise.npz; ``load_speech_commands`` adds it to the noise recordings.
    """
    archive = Path(archive) if archive else archive_path(cfg)
    clips: dict[str, list] = {w: [] for w in words if w not in cfg.words}
    with tarfile.open(archive, mode="r|gz") as tar:
        for member in tqdm(tar, desc="reading archive", unit=" files", mininterval=2.0):
            if not member.isfile():
                continue
            name = member.name[2:] if member.name.startswith("./") else member.name
            folder, _, fname = name.rpartition("/")
            if folder in clips and fname.endswith(".wav") and len(clips[folder]) < per_word:
                clips[folder].append(_trim(_decode_wav(tar.extractfile(member).read(), cfg.sample_rate)))
    pool = [c for cs in clips.values() for c in cs if len(c) >= 1600]
    if not pool:
        raise RuntimeError("no clips found for babble")
    rng = np.random.default_rng(seed)
    n = int(seconds * cfg.sample_rate)
    babble = np.zeros(n, dtype=np.float64)
    for _ in range(talkers):
        stream, total = [], 0
        while total < n:
            c = pool[int(rng.integers(len(pool)))]
            stream.append(c / (np.sqrt(np.mean(c ** 2)) + 1e-8))
            total += len(c)
        babble += np.concatenate(stream)[:n]
    babble /= np.sqrt(np.mean(babble ** 2)) + 1e-8
    path = extra_noise_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, babble=babble.astype(np.float32))
    return path


# --------------------------------------------------------------------------- loading
@dataclass
class SpeechCommands:
    words: tuple
    x: dict          # split -> (N, 16000) int16 waveforms (torch)
    y: dict          # split -> (N,) int64 labels (torch)
    files: dict      # split -> relative file names (numpy str)
    noise: dict      # recording name -> float32 waveform (numpy), full length

    def summary(self) -> str:
        lines = [f"words: {', '.join(self.words)}"]
        for split in SPLITS:
            counts = torch.bincount(self.y[split], minlength=len(self.words)).tolist()
            per_word = ", ".join(f"{w}={c}" for w, c in zip(self.words, counts))
            lines.append(f"{split:5s}: {len(self.y[split]):6d} clips ({per_word})")
        for name, wav in sorted(self.noise.items()):
            lines.append(f"noise: {name:18s} {len(wav) / 16000:6.1f} s")
        return "\n".join(lines)


def load_speech_commands(cfg: DataConfig) -> SpeechCommands:
    path = cache_path(cfg)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `python prepare_data.py` first")
    with np.load(path) as z:
        words = tuple(str(w) for w in z["words"])
        if words != tuple(cfg.words):
            raise ValueError(f"cache has words {words}, config asks for {tuple(cfg.words)}")
        x = {s: torch.from_numpy(z[f"x_{s}"]) for s in SPLITS}
        y = {s: torch.from_numpy(z[f"y_{s}"]) for s in SPLITS}
        files = {s: z[f"files_{s}"] for s in SPLITS}
        noise = {k[len("noise_"):]: z[k] for k in z.files if k.startswith("noise_")}
    extra = extra_noise_path(cfg)
    if extra.exists():                       # e.g. speech babble from `prepare_data.py --babble`
        with np.load(extra) as z:
            noise.update({k: z[k] for k in z.files})
    return SpeechCommands(words, x, y, files, noise)


# --------------------------------------------------------------------------- noise
class NoiseBank:
    """The background recordings, each cut in time into disjoint train / val / test portions.

    All portions of one split are concatenated into one tensor on the target device, so drawing a
    batch of segments is a single gather.
    """

    def __init__(self, recordings: dict, types, split=(0.6, 0.8), device="cpu"):
        missing = [t for t in types if t not in recordings]
        if missing:
            raise KeyError(f"noise recordings {missing} not found; available: {sorted(recordings)}")
        self.types = tuple(types)
        self.device = torch.device(device)
        a, b = split
        self._flat, self._start, self._len = {}, {}, {}
        for s in SPLITS:
            parts = []
            for t in self.types:
                n = len(recordings[t])
                lo, hi = {"train": (0, int(a * n)), "val": (int(a * n), int(b * n)), "test": (int(b * n), n)}[s]
                parts.append(torch.as_tensor(recordings[t][lo:hi], dtype=torch.float32))
            lengths = torch.tensor([len(p) for p in parts])
            self._flat[s] = torch.cat(parts).to(self.device)
            self._len[s] = lengths.to(self.device)
            self._start[s] = (torch.cumsum(lengths, 0) - lengths).to(self.device)

    def segments(self, split: str, type_idx: torch.Tensor, offsets: torch.Tensor, length: int) -> torch.Tensor:
        idx = (self._start[split][type_idx] + offsets)[:, None] + torch.arange(length, device=self.device)
        return self._flat[split][idx]

    def random(self, split: str, n: int, length: int) -> torch.Tensor:
        """Random noise type and offset per clip (training augmentation)."""
        t = torch.randint(len(self.types), (n,), device=self.device)
        room = self._len[split][t] - length + 1
        offsets = (torch.rand(n, device=self.device) * room).long()
        return self.segments(split, t, offsets, length)

    def fixed(self, split: str, noise_type: str, n: int, length: int, seed: int) -> torch.Tensor:
        """Deterministic segments of one noise type: identical for every model that is evaluated."""
        k = self.types.index(noise_type)
        room = int(self._len[split][k]) - length + 1
        if room <= 0:
            raise ValueError(f"the {split} part of '{noise_type}' is shorter than one clip")
        offsets = np.random.default_rng(seed).integers(0, room, size=n)
        t = torch.full((n,), k, device=self.device, dtype=torch.long)
        return self.segments(split, t, torch.as_tensor(offsets, device=self.device), length)


def mix_at_snr(clean: torch.Tensor, noise: torch.Tensor, snr_db) -> torch.Tensor:
    """Add ``noise`` scaled so that 10*log10(P_clean / P_noise) = snr_db for every clip.

    Power is measured over the whole 1 s clip (the usual convention); ``snr_db`` is a number or a
    (B,) tensor.
    """
    p_signal = clean.pow(2).mean(dim=-1, keepdim=True)
    p_noise = noise.pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-12)
    snr = torch.as_tensor(snr_db, dtype=clean.dtype, device=clean.device)
    if snr.ndim == 1:
        snr = snr[:, None]
    gain = torch.sqrt(p_signal / (p_noise * 10.0 ** (snr / 10.0)))
    return clean + gain * noise


def add_training_noise(wav: torch.Tensor, bank: NoiseBank, prob: float, snr_range) -> torch.Tensor:
    """Multi-condition training: mix train-split noise into a random fraction ``prob`` of clips."""
    b, n = wav.shape
    use = torch.rand(b, device=wav.device) < prob
    if not bool(use.any()):
        return wav
    snr = torch.empty(b, device=wav.device).uniform_(float(snr_range[0]), float(snr_range[1]))
    noisy = mix_at_snr(wav, bank.random("train", b, n), snr)
    return torch.where(use[:, None], noisy, wav)


def random_frame_shift(level: torch.Tensor, max_frames: int, fill: torch.Tensor) -> torch.Tensor:
    """Time-shift augmentation on front-end output: move each clip's (B, C, T) level map by a random
    whole number of 10 ms frames in [-max_frames, max_frames]; vacated frames get ``fill`` (B, 1, 1),
    the clip's silence level. Equivalent to shifting the waveform and zero-filling, to 10 ms precision.
    """
    if max_frames <= 0:
        return level
    b, c, t = level.shape
    shift = torch.randint(-max_frames, max_frames + 1, (b, 1, 1), device=level.device)
    src = torch.arange(t, device=level.device).view(1, 1, t) - shift
    valid = (src >= 0) & (src < t)
    moved = torch.gather(level, 2, src.clamp(0, t - 1).expand(b, c, t))
    return torch.where(valid, moved, fill)


def random_time_shift(wav: torch.Tensor, max_shift: int) -> torch.Tensor:
    """Shift every clip by a random number of samples in [-max_shift, max_shift], zero-filling."""
    if max_shift <= 0:
        return wav
    b, n = wav.shape
    shift = torch.randint(-max_shift, max_shift + 1, (b, 1), device=wav.device)
    src = torch.arange(n, device=wav.device)[None, :] - shift
    valid = (src >= 0) & (src < n)
    return torch.gather(wav, 1, src.clamp(0, n - 1)) * valid
