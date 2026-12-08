"""S2 (docs/impl-notes/qwen3-asr-e2e-plan.md): the generic audio front end (src/audio, lk::audio).

- AudioSpec JSON: defaults, round trip, unknown keys / unsupported values rejected;
- log-mel: the default spec == the speech layer's extractor; the variants (HTK scale, no area norm, natural log,
  magnitude, Hamming / symmetric window, no centering, zero padding, no normalization) == transformers.audio_utils;
- streaming log-mel == batch after every push, bit for bit, for many push patterns (incl. inputs < min_samples);
- streaming resampler == one-shot, bit for bit, for common rates and push patterns;
- file decoding (WAV / FLAC / m4a / mp3, mono / stereo) vs ffmpeg's decode.
The older front-end tests (resampler vs torchaudio, mel vs HF, WAV reader) stay in test_speech_frontend.py.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lokinfer import _lokinfer as C  # noqa: E402

A = C.audio


def _speech(seconds, seed=0, rate=16000):
    """Deterministic speech-like test signal: a few harmonics with a slow envelope plus noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * rate)) / rate
    f0 = 120 + 30 * np.sin(2 * np.pi * 0.7 * t)
    x = sum(np.sin(2 * np.pi * k * np.cumsum(f0) / rate) / k for k in range(1, 6))
    x *= 0.3 * (0.5 + 0.5 * np.sin(2 * np.pi * 1.3 * t)) ** 2
    return (x + 0.01 * rng.standard_normal(len(t))).astype(np.float32)


# ---- spec ---------------------------------------------------------------------------------------------------------------

def test_spec_defaults_and_round_trip():
    full = json.loads(A.spec_normalize("{}"))
    assert full["sample_rate"] == 16000 and full["tokens"] == "qwen3_asr" and full["encoder_window_frames"] == 800
    m = full["mel"]
    assert (m["n_mels"], m["n_fft"], m["hop_length"], m["min_samples"], m["pad_frames"]) == (128, 400, 160, 8000, 100)
    assert m["mel_scale"] == "slaney" and m["normalize"] == "whisper" and m["log"] == "log10"
    assert json.loads(A.spec_normalize(json.dumps(full))) == full


@pytest.mark.parametrize("bad, msg", [
    ({"samplerate": 16000}, "unknown key 'samplerate'"),
    ({"mel": {"nmels": 80}}, "unknown key 'nmels'"),
    ({"features": "kaldi_fbank"}, "unsupported value"),
    ({"mel": {"window": "povey"}}, "unsupported value"),
    ({"mel": {"n_mels": 80.5}}, "expected an integer"),
    ({"mel": {"f_max": 9000}}, "f_max"),
])
def test_spec_rejects(bad, msg):
    with pytest.raises(RuntimeError, match=msg):
        A.spec_normalize(json.dumps(bad))


# ---- log-mel --------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("seconds", [0.3, 1.0, 8.0, 8.08, 31.7])
def test_default_spec_is_the_speech_extractor(seconds):
    x = _speech(seconds, seed=int(seconds * 10))
    f1, a = A.log_mel(x)
    f2, b = C.speech.log_mel(x)
    assert f1 == f2 and np.array_equal(a, b)


VARIANTS = [
    {"mel_scale": "htk", "mel_norm": "none", "log": "ln", "normalize": "none"},
    {"power": 1.0, "normalize": "none"},
    {"window": "hamming", "periodic": False, "normalize": "none"},
    {"center": False, "normalize": "none", "drop_last_frame": False},
    {"pad_mode": "constant", "normalize": "none", "drop_last_frame": False},
    {"n_mels": 80, "f_min": 20.0, "f_max": 7600.0, "normalize": "none"},
]


@pytest.mark.parametrize("v", VARIANTS, ids=lambda v: ",".join(f"{k}={x}" for k, x in v.items()))
def test_variants_match_transformers(v):
    au = pytest.importorskip("transformers.audio_utils")
    x = _speech(3.3, seed=3)
    spec = {"mel": {"pad_frames": 1, "min_samples": 0, **v}}
    full = json.loads(A.spec_normalize(json.dumps(spec)))["mel"]
    F, ours = A.log_mel(x, json.dumps(spec))
    ours = ours[:, :, 0].T  # [n_mels, F] (pad_frames 1: one frame per chunk)
    n_fft = full["n_fft"]
    win = au.window_function(n_fft, full["window"], periodic=full["periodic"])
    fb = au.mel_filter_bank(n_fft // 2 + 1, full["n_mels"], full["f_min"], full["f_max"] or 8000.0, 16000,
                            norm="slaney" if full["mel_norm"] == "slaney" else None, mel_scale=full["mel_scale"])
    ref = au.spectrogram(x.astype(np.float64), win, n_fft, full["hop_length"], power=full["power"],
                         center=full["center"], pad_mode=full["pad_mode"], mel_filters=fb, mel_floor=full["log_floor"],
                         log_mel={"log10": "log10", "ln": "log", "none": None}[full["log"]], dtype=np.float64)
    if full["center"] and full["drop_last_frame"]:
        ref = ref[:, :-1]
    assert ref.shape == ours.shape == (full["n_mels"], F)
    if full["log"] == "none":
        np.testing.assert_allclose(ours, ref, rtol=2e-4, atol=1e-6)
    else:
        np.testing.assert_allclose(ours, ref, rtol=1e-4, atol=2e-4)  # f32 vs f64 on near-zero energies


# ---- streaming log-mel ------------------------------------------------------------------------------------------------------

PUSHES = {
    "one-sample": [1] * 300 + [7690, 9, 1, 159, 160, 161],
    "mic-10ms": [160] * 120,
    "mic-odd": [441, 470, 512, 4096, 333] * 9,
    "chunks-1s": [16000] * 3,
    "chunks-2s": [32000] * 2,
    "short-then-long": [4000, 3999, 2, 50000],
}


@pytest.mark.parametrize("name", PUSHES)
def test_streaming_mel_equals_batch_after_every_push(name):
    x = _speech(7.3, seed=5)
    checks = A.log_mel_stream(x, PUSHES[name])
    bad = [(n, cached) for n, same, cached in checks if not same]
    assert not bad, f"stream != batch at samples {bad[:5]}"
    assert checks[-1][2] > 0  # rows were cached (not everything recomputed)


def test_streaming_mel_loud_late_sample_moves_the_clamp():
    x = _speech(6.0, seed=7) * 0.01
    x[80000] = 0.99  # a click after 5 s raises the whole-input max: the earlier rows' clamp floor moves
    checks = A.log_mel_stream(x, [16000] * 6)
    assert all(same for _, same, _ in checks)


# ---- streaming resampler ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("rate", [48000, 44100, 22050, 24000, 8000, 32000])
@pytest.mark.parametrize("pushes", [[480] * 200, [1, 2, 3, 4095, 17] * 60, [10**6]])
def test_stream_resampler_equals_one_shot(rate, pushes):
    x = _speech(2.1, seed=rate % 97, rate=rate)
    one = C.speech.resample(x, rate, 16000)
    st = A.resample_stream(x, rate, 16000, pushes)
    assert st.shape == one.shape and np.array_equal(st, one)


# ---- file decoding ----------------------------------------------------------------------------------------------------------

FFMPEG = shutil.which("ffmpeg")


def _ffmpeg_decode(path, channels):
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", str(path), "-f", "f32le", "-acodec", "pcm_f32le", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, channels)


@pytest.mark.skipif(not FFMPEG, reason="needs ffmpeg")
@pytest.mark.parametrize("ext, codec, tol", [
    ("wav", ["-c:a", "pcm_s16le"], 0.0),
    ("flac", ["-c:a", "flac"], 0.0),
    ("m4a", ["-c:a", "aac", "-b:a", "128k", "-aac_pns", "0"], 1e-6),  # no noise substitution: see below
    ("mp3", ["-c:a", "libmp3lame", "-b:a", "128k"], 1e-4),
])
@pytest.mark.parametrize("channels", [1, 2])
def test_read_audio_file_matches_ffmpeg(tmp_path, ext, codec, tol, channels):
    x = _speech(3.2, seed=11, rate=44100)
    pcm = np.stack([x, 0.5 * x[::-1]], axis=1)[:, :channels] if channels == 2 else x[:, None]
    src = tmp_path / "src.f32"
    src.write_bytes(np.ascontiguousarray(pcm, np.float32).tobytes())
    out = tmp_path / f"a.{ext}"
    subprocess.run([FFMPEG, "-v", "error", "-f", "f32le", "-ar", "44100", "-ac", str(channels), "-i", str(src),
                    *codec, str(out)], check=True)
    rate, ours = C.speech.read_audio_file(str(out))
    ref = _ffmpeg_decode(out, channels)
    assert rate == 44100 and ours.shape == ref.shape, (ours.shape, ref.shape)
    if ext == "m4a":
        # AAC decoders are not bit-identical: measured 2026-12-08 (ffmpeg's encoder): same length and offsets; with
        # perceptual noise substitution on (ffmpeg's default) every decoder draws its own noise (~5 % rms apart in
        # stereo), so it is off here; then Apple's and ffmpeg's decoders still differ in the first ~0.4 s and agree
        # to ~1e-7 after. Apple-encoded AAC (what the apps record) agrees everywhere (test below).
        skip = rate // 2
        assert np.max(np.abs(ours[skip:] - ref[skip:])) <= tol
        assert np.max(np.abs(ours[:skip] - ref[:skip])) <= 0.05
    else:
        assert np.max(np.abs(ours - ref)) <= tol


@pytest.mark.skipif(not FFMPEG or not shutil.which("afconvert"), reason="needs ffmpeg + afconvert")
@pytest.mark.parametrize("channels", [1, 2])
def test_read_apple_aac_matches_ffmpeg_everywhere(tmp_path, channels):
    x = _speech(3.2, seed=12, rate=44100)
    pcm = np.stack([x, 0.5 * x[::-1]], axis=1)[:, :channels] if channels == 2 else x[:, None]
    (tmp_path / "s.f32").write_bytes(np.ascontiguousarray(pcm, np.float32).tobytes())
    subprocess.run([FFMPEG, "-v", "error", "-f", "f32le", "-ar", "44100", "-ac", str(channels), "-i",
                    str(tmp_path / "s.f32"), str(tmp_path / "s.wav")], check=True)
    subprocess.run(["afconvert", "-f", "m4af", "-d", "aac", str(tmp_path / "s.wav"), str(tmp_path / "a.m4a")],
                   check=True)
    rate, ours = C.speech.read_audio_file(str(tmp_path / "a.m4a"))
    ref = _ffmpeg_decode(tmp_path / "a.m4a", channels)
    assert rate == 44100 and ours.shape == ref.shape
    assert np.max(np.abs(ours - ref)) <= 1e-6


def test_read_audio_file_errors(tmp_path):
    p = tmp_path / "x.m4a"
    p.write_bytes(b"not audio at all")
    with pytest.raises(RuntimeError, match="not a readable audio file"):
        C.speech.read_audio_file(str(p))
