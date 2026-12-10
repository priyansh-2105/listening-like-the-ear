"""Fast checks that need no dataset (synthetic audio). Run:  python -m pytest -q"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from earkws.config import ENCODINGS, Config                      # noqa: E402
from earkws.data import NoiseBank, mix_at_snr, random_frame_shift, random_time_shift  # noqa: E402
from earkws.encoders import AdaptiveThreshold, build_encoder      # noqa: E402
from earkws.engine import Pipeline, evaluate_waveforms            # noqa: E402
from earkws.gammatone import erb_space, gammatone_impulse_responses  # noqa: E402
from earkws.models import build_model                             # noqa: E402

SR = 16000


def tone_word(freqs, n=SR, seed=0):
    """A fake 'word': a few harmonic tone bursts in the middle of a quiet 1 s clip."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / SR
    x = 1e-3 * rng.standard_normal(n)
    env = np.exp(-0.5 * ((t - 0.5) / 0.12) ** 2)
    for f in freqs:
        x += 0.2 * env * np.sin(2 * np.pi * f * t)
    return torch.tensor(x, dtype=torch.float32)


def test_gammatone_peaks_at_centre_frequencies():
    cfs = erb_space(50, 7600, 32)
    ir = gammatone_impulse_responses(cfs, SR)
    spec = np.abs(np.fft.rfft(ir, n=1 << 16, axis=1))
    freqs = np.fft.rfftfreq(1 << 16, 1 / SR)
    peak = freqs[spec.argmax(1)]
    assert np.all(np.diff(cfs) > 0)
    assert np.allclose(peak[:-1], cfs[:-1], rtol=0.02)            # top channel is bent by Nyquist
    assert np.allclose(spec.max(1)[:-1], 1.0, atol=0.05)          # ~0 dB at the centre frequency


@pytest.mark.parametrize("name", ENCODINGS)
def test_encoders_give_binary_spikes_of_the_right_shape(name):
    cfg = Config().encoder
    enc = build_encoder(name, cfg)
    wav = torch.stack([tone_word([300, 900]), tone_word([2000, 4000], seed=1)])
    s = enc(wav, torch.Generator().manual_seed(0))
    assert s.shape == (cfg.num_steps, 2, cfg.n_channels)
    assert set(torch.unique(s).tolist()) <= {0.0, 1.0}
    assert 0 < s.mean() < 1
    f = enc.features(wav)
    assert f.shape == (2, cfg.n_channels, cfg.num_steps) and f.min() >= 0 and f.max() <= 1


def test_cochlea_spikes_land_in_the_right_channels():
    enc = build_encoder("cochlea", Config().encoder)
    s = enc(tone_word([500])[None])[:, 0]                           # (T, C)
    cf = enc.frontend.center_frequencies()
    best = int(s.sum(0).argmax())
    assert abs(np.log2(cf[best] / 500)) < 0.5                       # within half an octave of 500 Hz


def test_adaptation_silences_steady_noise():
    """A steady level well above the background should stop spiking once adapted."""
    rule = AdaptiveThreshold(delta_db=10, floor_quantile=0.0, tau_rise_ms=100, tau_fall_ms=20)
    level = torch.full((1, 1, 100), -60.0)
    level[..., 20:] = -20.0                                          # a 40 dB step that stays on
    spikes, background = rule.track(level, keep_background=True)
    assert spikes[0, 0, 20] == 1                                     # onset is signalled
    assert spikes[0, 0, -10:].sum() == 0                             # sustained part adapted away
    assert background[0, 0, -1] > -30


def test_mix_at_snr_hits_the_target():
    clean = torch.randn(4, SR) * 0.1
    noise = torch.randn(4, SR)
    for snr in (20.0, 5.0, 0.0):
        noisy = mix_at_snr(clean, noise, snr)
        measured = 10 * torch.log10(clean.pow(2).mean(1) / (noisy - clean).pow(2).mean(1))
        assert torch.allclose(measured, torch.full_like(measured, snr), atol=1e-3)


def test_noise_bank_splits_do_not_overlap():
    rec = {"white_noise": np.arange(100_000, dtype=np.float32)}
    bank = NoiseBank(rec, ["white_noise"], (0.6, 0.8))
    tr = bank.random("train", 50, 1000)
    te = bank.fixed("test", "white_noise", 50, 1000, seed=0)
    assert tr.max() < 60_000 and te.min() >= 80_000
    assert torch.equal(te, bank.fixed("test", "white_noise", 50, 1000, seed=0))   # reproducible


def test_time_shift_moves_and_zero_fills():
    wav = torch.arange(1, 11, dtype=torch.float32).repeat(64, 1)
    out = random_time_shift(wav, 3)
    for row in out:
        nz = row[row != 0]
        assert len(nz) >= 7 and torch.all(nz[1:] - nz[:-1] == 1)


def test_frame_shift_matches_shifting_the_waveform():
    """Shifting the cached front end by k frames == encoding a waveform shifted by k * 10 ms."""
    enc = build_encoder("cochlea", Config().encoder)
    wav = tone_word([400, 1200])[None]
    level = enc.level(wav)
    torch.manual_seed(3)
    shifted = random_frame_shift(level, 10, enc.silence_level(level))
    torch.manual_seed(3)
    k = int(torch.randint(-10, 11, (1, 1, 1)))
    direct = enc.level(torch.roll(wav, k * 160, dims=1) * (torch.arange(SR) - k * 160 >= 0)
                       * (torch.arange(SR) - k * 160 < SR))
    inner = slice(max(k, 0) + 2, 100 + min(k, 0) - 2)              # ignore the frames at the seam
    assert torch.allclose(shifted[..., inner], direct[..., inner], atol=0.5)


@pytest.mark.parametrize("model", ["shallow", "medium", "deep"])
def test_fast_lif_matches_snntorch_leaky(model):
    """The lean loop must reproduce snntorch.Leaky exactly (forward values and gradients)."""
    torch.manual_seed(0)
    cfg_fast, cfg_ref = Config().net, Config().net
    cfg_ref.neuron_impl = "snntorch"
    fast = build_model(model, 32, 4, cfg_fast).eval()
    ref = build_model(model, 32, 4, cfg_ref).eval()
    state = {k.replace("lif.leaky.", "lif.").replace("li.leaky.", "li."): v
             for k, v in ref.state_dict().items()}
    fast.load_state_dict({k: v for k, v in state.items() if k in fast.state_dict()}, strict=True)
    x = (torch.rand(100, 3, 32) < 0.3).float()
    out_f, st_f = fast(x)
    out_r, st_r = ref(x)
    assert torch.allclose(out_f, out_r, atol=1e-5)
    assert torch.equal(st_f["network_spikes"], st_r["network_spikes"])
    out_f.sum().backward()
    out_r.sum().backward()
    g_f = fast.readout.fc.weight.grad
    g_r = ref.readout.fc.weight.grad
    assert torch.allclose(g_f, g_r, atol=1e-4)


@pytest.mark.parametrize("model", ["shallow", "medium", "deep", "cnn", "lstm"])
def test_models_learn_a_toy_task(model):
    """A few steps on two synthetic 'words' must cut the loss: gradients flow end to end."""
    torch.manual_seed(0)
    cfg = Config(model=model, encoding="cochlea" if model in ("shallow", "medium", "deep") else "mel")
    enc = build_encoder(cfg.encoding, cfg.encoder)
    net = build_model(model, 32, 2, cfg.net)
    pipe = Pipeline(enc, net, cfg.spiking)
    wav = torch.stack([tone_word([300, 600], seed=i) if i % 2 == 0 else tone_word([3000, 5000], seed=i)
                       for i in range(16)])
    y = torch.tensor([i % 2 for i in range(16)])
    opt = torch.optim.Adam(net.parameters(), lr=5e-3)
    losses = []
    for _ in range(60):          # enough steps for BatchNorm running statistics (CNN) to settle
        logits, stats = pipe(wav)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0]
    res = evaluate_waveforms(pipe, (wav * 32768).round().to(torch.int16), y, batch_size=8, seed=0)
    assert res["acc"] > 0.9
    if cfg.spiking:
        assert res["input_spikes"] > 0 and res["network_spikes"] > 0 and res["synops"] > 0


def _toy_speech_data(n_train=32, n_val=16):
    from earkws.data import SpeechCommands

    def clips(n, seed):
        wav = torch.stack([tone_word([300, 600] if i % 2 == 0 else [3000, 5000], seed=seed + i) for i in range(n)])
        return (wav * 32768).round().clamp(-32768, 32767).to(torch.int16), torch.tensor([i % 2 for i in range(n)])

    x_tr, y_tr = clips(n_train, 0)
    x_va, y_va = clips(n_val, 1000)
    return SpeechCommands(("low", "high"), {"train": x_tr, "val": x_va, "test": x_va},
                          {"train": y_tr, "val": y_va, "test": y_va}, {}, {})


def test_checkpoint_resume_matches_an_uninterrupted_run(tmp_path):
    """Stop after epoch 1 (simulated Ctrl+C), resume, and end exactly where a non-stop run ends."""
    from earkws.engine import fit
    from earkws.experiment import build_pipeline
    data = _toy_speech_data()

    def run(checkpoint=None, stop_after=None):
        cfg = Config(model="shallow", encoding="mel")          # Poisson spikes: exercises the RNG restore
        cfg.train.epochs, cfg.train.batch_size, cfg.train.device = 3, 8, "cpu"
        cfg.eval.batch_size = 16
        torch.manual_seed(0)
        pipe = build_pipeline(cfg, 2)
        seen = []

        def log(msg):
            if msg.startswith("epoch"):
                seen.append(msg)
                if stop_after is not None and len(seen) == stop_after:
                    raise KeyboardInterrupt
        return fit(cfg, pipe, data, bank=None, log=log, checkpoint=checkpoint), pipe

    full, pipe_full = run()
    ckpt = tmp_path / "checkpoint.pt"
    with pytest.raises(KeyboardInterrupt):
        run(ckpt, stop_after=1)
    assert ckpt.exists()
    resumed, pipe_resumed = run(ckpt)
    assert [h["epoch"] for h in resumed["history"]] == [1, 2, 3]
    for a, b in zip(full["history"], resumed["history"]):
        assert a["val_acc"] == b["val_acc"] and abs(a["loss"] - b["loss"]) < 1e-6
    for name, value in pipe_full.net.state_dict().items():
        assert torch.allclose(value, pipe_resumed.net.state_dict()[name], atol=1e-6), name


def test_range_limit_drops_weak_sounds_on_a_quiet_background():
    """range_db: on a quiet background, only sounds within range_db of the clip's peak fire."""
    level = torch.full((1, 1, 60), -80.0)
    level[..., 10:20] = 0.0                                           # the loud part (peak)
    level[..., 40:50] = -50.0                                         # a weak sound, 30 dB above floor
    plain = AdaptiveThreshold(delta_db=10, floor_quantile=0.2, tau_rise_ms=1e9, tau_fall_ms=50)
    limited = AdaptiveThreshold(delta_db=10, floor_quantile=0.2, tau_rise_ms=1e9, tau_fall_ms=50, range_db=40)
    assert plain(level)[0, 0, 40:50].sum() == 10                      # adaptive alone: weak sound fires
    assert limited(level)[0, 0, 40:50].sum() == 0                     # 50 dB below the peak: silenced
    assert limited(level)[0, 0, 10:20].sum() == 10                    # the loud part still fires


def test_validation_suite_uses_validation_clips_and_noise():
    from earkws.engine import evaluate_test_suite
    from earkws.experiment import build_pipeline
    data = _toy_speech_data(n_train=8, n_val=12)
    data.x["test"], data.y["test"] = data.x["val"][:4], data.y["val"][:4]   # make the splits differ
    rng = np.random.default_rng(0)
    cfg = Config(model="shallow", encoding="cochlea")
    data.noise = {t: rng.standard_normal(120_000).astype(np.float32) for t in cfg.data.noise_types}
    bank = NoiseBank(data.noise, cfg.data.noise_types, cfg.data.noise_split)
    pipe = build_pipeline(cfg, 2)
    rows = evaluate_test_suite(cfg.override(["eval.split=val"]), pipe, data, bank)
    assert len(rows) == 1 + len(cfg.data.noise_types) * len(cfg.eval.snrs)
    assert all(sum(map(sum, r["confusion"])) == 12 for r in rows)    # 12 validation clips, not 4 test


def test_runner_refuses_results_made_with_other_settings(tmp_path):
    from earkws.runner import check_unchanged, settings_changed
    cfg = Config(model="shallow", encoding="cochlea", out_dir=str(tmp_path))
    cfg.run_dir.mkdir(parents=True)
    cfg.save(cfg.run_dir / "config.json")
    (cfg.run_dir / "metrics.json").write_text("{}", encoding="utf-8")
    same = Config(model="shallow", encoding="cochlea", out_dir=str(tmp_path)).override(["train.threads=4"])
    other = Config(model="shallow", encoding="cochlea", out_dir=str(tmp_path)).override(["train.epochs=5"])
    assert not settings_changed(same)                                  # threads / device do not matter
    assert settings_changed(other)
    assert check_unchanged([same], force=False) and not check_unchanged([other], force=False)


def test_sweep_grid_expands_and_labels():
    import sweep
    grid = sweep.parse_grid(["encoder.delta_db=6,10", "encoder.range_db=0,30"])
    settings = sweep.expand(grid)
    assert len(settings) == 4 and settings[0] == {"encoder.delta_db": 6, "encoder.range_db": 0}
    assert sweep.label(settings[1]) == "delta6_range30"
    assert sweep.is_default({"encoder.delta_db": 10, "encoder.range_db": 0})
    assert not sweep.is_default(settings[0])


def test_babble_is_built_from_other_words_only(tmp_path):
    import io
    import tarfile
    from scipy.io import wavfile
    from earkws.config import DataConfig
    from earkws.data import build_babble
    archive = tmp_path / "sc.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for folder, freq in (("bed", 300), ("cat", 900), ("yes", 5000)):       # 'yes' is a keyword
            for i in range(3):
                buf = io.BytesIO()
                wavfile.write(buf, SR, (tone_word([freq], seed=i).numpy() * 32767).astype(np.int16))
                info = tarfile.TarInfo(f"./{folder}/clip{i}.wav")
                info.size = buf.getbuffer().nbytes
                buf.seek(0)
                tar.addfile(info, buf)
    cfg = DataConfig(root=str(tmp_path))
    path = build_babble(cfg, archive, words=("bed", "cat", "yes"), talkers=2, seconds=2.0, per_word=3)
    babble = np.load(path)["babble"]
    assert len(babble) == 2 * SR and abs(np.sqrt(np.mean(babble ** 2)) - 1) < 1e-3
    spectrum = np.abs(np.fft.rfft(babble))
    freqs = np.fft.rfftfreq(len(babble), 1 / SR)
    assert spectrum[(freqs > 4500) & (freqs < 5500)].max() < 0.05 * spectrum.max()   # no keyword audio


def test_evaluate_can_return_per_clip_predictions():
    from earkws.engine import compute_levels, evaluate
    cfg = Config(model="shallow", encoding="cochlea")
    pipe = Pipeline(build_encoder("cochlea", cfg.encoder), build_model("shallow", 32, 2, cfg.net), True)
    data = _toy_speech_data(n_train=4, n_val=10)
    levels = compute_levels(pipe, data.x["val"], 4)
    res = evaluate(pipe, levels, data.y["val"], batch_size=4, keep_predictions=True)
    assert res["predictions"].shape == (10,)
    assert np.isclose((res["predictions"] == data.y["val"].numpy()).mean(), res["acc"])


def test_paired_statistics():
    import analyze
    rng = np.random.default_rng(0)
    a = rng.random(400) < 0.8
    assert analyze.mcnemar_p(a, a) == 1.0
    assert analyze.mcnemar_p(np.ones(60, bool), np.zeros(60, bool)) < 1e-10
    diff, lo, hi, p = analyze.bootstrap_diff(np.ones((2, 300), bool), rng.random((2, 300)) < 0.5)
    assert 0.4 < diff < 0.6 and lo > 0.3 and p < 0.01
    assert list(analyze.holm([0.001, 0.02, 0.04, 0.5])) == [True, False, False, False]
    assert list(analyze.holm([0.001, 0.01, 0.012])) == [True, True, True]


def test_front_end_cost_estimates():
    import analyze
    cfg = Config()
    # 32 channels x 16,000 samples x (4 biquads x 5 MACs + 3 for squaring and framing)
    assert analyze.frontend_macs("gammatone", cfg) == 32 * 16000 * 23
    # 100 frames x (512-point FFT ~ 512 x 9, window + power 2 x 512, mel weights 2 x 257)
    assert analyze.frontend_macs("mel", cfg) == 100 * (512 * 9 + 1024 + 514)


def test_room_tone_uses_the_20th_percentile_window():
    from earkws.streaming import room_tone
    gen = torch.Generator().manual_seed(0)
    levels = torch.tensor([0.07, 0.01, 0.10, 0.03, 0.05, 0.02, 0.09, 0.04, 0.08, 0.06])   # 10 windows
    clip = torch.cat([lv * torch.randn(1, 1600, generator=gen) for lv in levels], dim=1)
    pre = room_tone(clip, 8000)
    assert pre.shape == (1, 8000)
    # rank round(0.2 * 9) = 2 of the sorted energies -> the window with level 0.03, not the quietest
    assert abs(float(pre.pow(2).mean().sqrt()) - 0.03) < 0.005


@pytest.mark.parametrize("name,extra", [("cochlea", ["encoder.range_db=30"]), ("mel", ["encoder.top_db=30"])])
def test_streaming_encoder_is_causal(name, extra):
    """Changing audio after some instant must not change any spike before it."""
    from earkws.streaming import StreamingEncoder
    cfg = Config().override(extra)
    enc = StreamingEncoder(build_encoder(name, cfg.encoder), preroll_frames=10)
    wav = torch.cat([1e-3 * torch.randn(1, 1600), tone_word([400, 1500])[None]], dim=1)   # pre-roll + clip
    changed = wav.clone()
    changed[:, 9600:] += 0.5 * torch.randn(1, wav.shape[1] - 9600)                     # loud noise later on
    s1 = enc(wav, torch.Generator().manual_seed(0))
    s2 = enc(changed, torch.Generator().manual_seed(0))
    assert s1.shape == (100, 1, 32)
    assert torch.equal(s1[:45], s2[:45])                         # everything before the change is identical
    assert not torch.equal(s1[60:], s2[60:])


def test_streaming_training_runs_end_to_end():
    from earkws.engine import fit
    from earkws.experiment import build_pipeline
    data = _toy_speech_data(n_train=16, n_val=8)
    cfg = Config(model="shallow", encoding="cochlea").override(
        ["encoder.streaming=True", "encoder.range_db=30", "train.epochs=1", "train.batch_size=8",
         "train.device=cpu", "eval.batch_size=8"])
    torch.manual_seed(0)
    pipe = build_pipeline(cfg, 2)
    info = fit(cfg, pipe, data, bank=None, log=lambda *_: None)
    assert len(info["history"]) == 1 and 0 <= info["best_val_acc"] <= 1
    assert info["history"][0]["val_input_spikes"] > 0


def test_saved_configs_are_portable(tmp_path):
    """Folders are stored relative to the project; a config saved on another PC still loads here."""
    import json
    from earkws.engine import config_fingerprint
    cfg = Config()
    path = tmp_path / "config.json"
    cfg.save(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["data"]["root"] == "data" and raw["out_dir"] == "results/runs"
    assert Config.load(path) == cfg
    raw["data"]["root"] = "Z:/another/machine/listening-like-the-ear/data"
    raw["out_dir"] = "Z:/another/machine/listening-like-the-ear/results/runs"
    path.write_text(json.dumps(raw), encoding="utf-8")
    other = Config.load(path)
    assert other.data.root == cfg.data.root                        # falls back to this project's data
    assert config_fingerprint(other) == config_fingerprint(cfg)    # folder locations are not settings


def test_config_override_and_roundtrip(tmp_path):
    cfg = Config().override(["encoder.delta_db=12", "net.hidden=64", "data.words=['yes','no']",
                             "train.noise_aug_prob=0.5", "model=deep"])
    assert cfg.encoder.delta_db == 12.0 and cfg.net.hidden == 64 and cfg.data.words == ("yes", "no")
    assert cfg.name == "deep_cochlea_s0_aug"
    cfg.save(tmp_path / "c.json")
    assert Config.load(tmp_path / "c.json") == cfg
