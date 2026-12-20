"""wav2vec2-base-960h CTC on lokinfer, model level (waveform -> frame logits / log-probs), vs the float64 PyTorch
truth on the true weights (docs/impl-notes/wav2vec2-port-plan.md W2V.5 "Correctness rule"; the f32 oracle's own error
is ~3e-3 on the same scale). Per fixture:
- shape exactly [T, 32], T = 1 + (N - 400) // 320 (no padding of valid samples, no extra frame); every value finite;
  per-frame logsumexp of the log-probs |lse| <= 1e-5 (natural log, contiguous f32);
- logits rel L2 <= 1e-2, max abs <= 1.0, cosine >= 0.99995 on real speech (synthetic signals: <= 2e-3 / 0.05,
  cosine >= 0.99998);
- log-probs max abs <= 1.0 over frames / classes whose truth log-prob > -10 (what an aligner uses);
- argmax: disagreements only where the truth's top-2 gap < 1.0 (synthetic: 0.5); none with truth top-1 probability
  >= 0.9;
  non-blank agreement (frames where either argmax is not `<pad>`) >= 98 %.
The real-speech bounds are calibrated for the opt graph's f16 attention inputs (f32 accumulation and softmax, as
attention kernels do in general; 2026-12-20): measured max over the LibriSpeech slices and 12 local windows rel L2
0.0078, max abs 0.87, cosine >= 0.99997, log-prob max abs 0.71, non-blank agreement >= 0.985, disagreement gap
<= 0.84, no high-confidence disagreement, all inside the PyTorch fp16 model's own error on the same clips (rel L2 up
to 0.018, max abs 3.2, log-prob max abs 3.5, non-blank agreement 0.98, disagreement gap 0.99;
reference.forward(..., "float16", device="mps")).
Fixtures: silence, low amplitude (PCM16-quantized), impulse, seeded noise, tone, LibriSpeech speech (s10 / s30 slices:
1 / 5 / 10 / 30 s), lengths around the 400 / 320 frame boundaries and uneven lengths; local real recordings only from
$LOKINFER_W2V_AUDIO_DIR (any .m4a / .wav, decoded to 16 kHz mono PCM16 with ffmpeg into ~/.cache, never committed;
skipped when unset). Plus: repeated / changing-length calls on one model, invalid inputs, the vocabulary order and
the per-waveform normalization. The float64 truth is cached in ~/.cache/lokinfer/wav2vec2/ref/ (keyed by the
samples' hash)."""
import glob
import hashlib
import json
import os
import subprocess

import numpy as np
import pytest

from models.qwen3_asr import clips
from models.wav2vec2 import model as M
from models.wav2vec2 import reference as R

pytestmark = pytest.mark.skipif(not R.SNAPSHOT.exists(), reason="wav2vec2-base-960h snapshot not in the HF cache")
slow = pytest.mark.slow
CACHE = os.path.expanduser("~/.cache/lokinfer/wav2vec2")
SR = R.SR
BLANK = 0


@pytest.fixture(scope="module")
def model():
    return M.Wav2Vec2Ctc.load()


def truth(x: np.ndarray) -> np.ndarray:
    """float64 logits on the true weights (cached on disk)."""
    key = hashlib.sha1(x.tobytes()).hexdigest()[:20]
    path = os.path.join(CACHE, "ref", f"{key}.npy")
    if os.path.exists(path):
        return np.load(path)
    lg = R.forward(x, "float64").astype(np.float64)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, lg)
    return lg


def _lsm(a):
    m = a.max(-1, keepdims=True)
    return a - (m + np.log(np.exp(a - m).sum(-1, keepdims=True)))


def metrics(lg, lp, ref) -> dict:
    lg, lp = lg.astype(np.float64), lp.astype(np.float64)
    rlp = _lsm(ref)
    d = lg - ref
    top2 = np.sort(ref, -1)[:, -2:]
    gap = top2[:, 1] - top2[:, 0]
    conf = np.exp(rlp.max(-1))
    a, b = lg.argmax(-1), ref.argmax(-1)
    dis = a != b
    nb = (a != BLANK) | (b != BLANK)
    use = rlp > -10
    return {
        "frames": lg.shape[0],
        "max_abs": float(np.abs(d).max()),
        "rel_l2": float(np.linalg.norm(d) / max(np.linalg.norm(ref), 1e-30)),
        "cosine": float((lg * ref).sum() / max(np.linalg.norm(lg) * np.linalg.norm(ref), 1e-30)),
        "lse": float(np.abs(np.log(np.exp(lp).sum(-1))).max()),
        "logp_max_abs": float(np.abs(lp - rlp)[use].max()),
        "argmax_agree": float(1 - dis.mean()),
        "disagree_gap_max": float(gap[dis].max()) if dis.any() else 0.0,
        "high_conf_disagree": int((dis & (conf >= 0.9)).sum()),
        "nonblank_agree": float((~dis[nb]).mean()) if nb.any() else 1.0,
    }


def check_rule(x, lg, lp, synthetic: bool, what: str) -> dict:
    t = R.frames(x.shape[0])
    assert lg.shape == (t, R.VOCAB) and lp.shape == (t, R.VOCAB), (what, lg.shape, lp.shape, t)
    assert lg.dtype == np.float32 and lp.dtype == np.float32 and lp.flags.c_contiguous
    assert np.isfinite(lg).all() and np.isfinite(lp).all(), what
    m = metrics(lg, lp, truth(x))
    print(f"\n{what}: " + json.dumps({k: (round(v, 7) if isinstance(v, float) else v) for k, v in m.items()}))
    rel, mx, cos = (2e-3, 0.05, 0.99998) if synthetic else (1e-2, 1.0, 0.99995)
    assert m["lse"] <= 1e-5, (what, m)
    assert m["rel_l2"] <= rel and m["max_abs"] <= mx and m["cosine"] >= cos, (what, m)
    assert m["logp_max_abs"] <= (0.5 if synthetic else 1.0), (what, m)
    assert m["disagree_gap_max"] < (0.5 if synthetic else 1.0) and m["high_conf_disagree"] == 0, (what, m)
    assert m["nonblank_agree"] >= (0.99 if synthetic else 0.98), (what, m)
    return m


# ---- fixtures ------------------------------------------------------------------------------------------------------

def _pcm16(x):
    return (np.clip(np.round(x * 32768), -32768, 32767) / 32768).astype(np.float32)


def synthetic(name: str) -> np.ndarray:
    r = np.random.default_rng(1234)
    t = np.arange(2 * SR) / SR
    return {
        "silence": np.zeros(SR, np.float32),
        "low_amplitude": _pcm16(r.standard_normal(2 * SR) * 1e-4),
        "impulse": np.where(np.arange(SR) == SR // 2, 0.5, 0.0).astype(np.float32),
        "noise": _pcm16(r.standard_normal(5 * SR) * 0.1),
        "tone": _pcm16(0.3 * np.sin(2 * np.pi * 440 * t)),
    }[name]


def speech(name: str) -> np.ndarray:
    """LibriSpeech slices: s10 (the 10 s clip), sN = the first N seconds of s60 (exactly N s), lN = the first N samples
    of s10."""
    if name == "s10":
        return clips.load("s10").astype(np.float32)
    if name.startswith("l"):
        return np.ascontiguousarray(clips.load("s10").astype(np.float32)[: int(name[1:])])
    x = clips.load("s60").astype(np.float32)[: int(name[1:]) * SR]
    assert x.size == int(name[1:]) * SR
    return np.ascontiguousarray(x)


SYNTH = ["silence", "low_amplitude", "impulse", "noise", "tone"]
# lengths: one frame (400), 719 / 720 / 721 (the second frame), 16319 / 16320 / 16321 (a stride boundary), uneven
LENGTHS = ["l400", "l719", "l720", "l721", "l16319", "l16320", "l16321", "l12345", "l77777"]
DEFAULT_SPEECH = ["s1", "s10", "s30"] + LENGTHS
SLOW_SPEECH = ["s5", "s20"]


@pytest.mark.parametrize("name", SYNTH)
def test_synthetic(model, name):
    x = synthetic(name)
    lg, lp = model(x)
    check_rule(x, lg, lp, True, name)


@pytest.mark.parametrize("name", DEFAULT_SPEECH + [pytest.param(n, marks=slow) for n in SLOW_SPEECH])
def test_speech(model, name):
    x = speech(name)
    lg, lp = model(x)
    check_rule(x, lg, lp, False, name)


def _local_fixtures():
    d = os.environ.get("LOKINFER_W2V_AUDIO_DIR")
    if not d:
        return []
    return sorted(glob.glob(os.path.join(d, "*.m4a")) + glob.glob(os.path.join(d, "*.wav")))


def local_audio(path: str) -> np.ndarray:
    """ffmpeg -> mono 16 kHz PCM16 (cached under ~/.cache), as PCM16 / 32768 f32."""
    key = hashlib.sha1(os.path.abspath(path).encode()).hexdigest()[:16]
    out = os.path.join(CACHE, "local", f"{key}.s16le")
    if not os.path.exists(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "s16le",
                        "-acodec", "pcm_s16le", out + ".tmp"], check=True)
        os.replace(out + ".tmp", out)
    return np.fromfile(out, np.int16).astype(np.float32) / 32768


@slow
@pytest.mark.local_only
@pytest.mark.parametrize("idx", range(8))
def test_local_recordings(model, idx):
    """Real recordings ($LOKINFER_W2V_AUDIO_DIR): a 30 s window at 60 s (or the start) and a 10 s window at the middle
    of each file (file names are never printed)."""
    files = _local_fixtures()
    if idx >= len(files):
        pytest.skip("no local recording at this index ($LOKINFER_W2V_AUDIO_DIR)")
    a = local_audio(files[idx])
    starts = [(min(60 * SR, max(0, a.size - 30 * SR)), 30 * SR), (max(0, a.size // 2 - 5 * SR), 10 * SR)]
    for i, (s, n) in enumerate(starts):
        x = np.ascontiguousarray(a[s: s + n])
        if x.size < R.FIELD:
            continue
        lg, lp = model(x)
        check_rule(x, lg, lp, False, f"local{idx}.{i} ({x.size / SR:.1f} s)")


# ---- the call contract ----------------------------------------------------------------------------------------------

def test_repeated_and_changing_lengths(model):
    """One model, calls of different lengths in any order: each result is bit-identical to the first call of that
    input (no state leaks between calls, outputs are copies)."""
    long, short, odd = speech("s30"), speech("s1"), speech("l12345")
    first = {k: model(v) for k, v in (("long", long), ("short", short), ("odd", odd))}
    for k, v in (("odd", odd), ("long", long), ("short", short), ("long", long), ("odd", odd)):
        lg, lp = model(v)
        assert np.array_equal(lg, first[k][0]) and np.array_equal(lp, first[k][1]), k
    lg, _ = model(short)
    lg[:] = 0  # the caller owns the returned arrays
    assert np.array_equal(model(short)[0], first["short"][0])


@pytest.mark.parametrize("bad,match", [
    (np.zeros(0, np.float32), "400 samples"),
    (np.zeros(399, np.float32), "400 samples"),
    (np.zeros(M.MAX_SAMPLES + 1, np.float32), "longer than 30 s"),
    (np.zeros((2, 16000), np.float32), "1-D"),
    (np.zeros(16000, np.float64), "float32"),
    (np.full(16000, np.nan, np.float32), "NaN"),
])
def test_invalid_inputs(model, bad, match):
    with pytest.raises(ValueError, match=match):
        model(bad)


def test_length_limits(model):
    """400 samples = 1 frame; 30 s = 1499 frames (the longest accepted input)."""
    assert model(speech("l400"))[0].shape == (1, 32)
    assert model(speech("s30"))[0].shape == (1499, 32)


def test_normalization_once(model):
    """The processor's per-waveform normalization is part of the graph: an affine change of the input level gives
    the same output (to rounding noise: the f16 attention inputs round differently, measured max 0.18 / rel 2.3e-3;
    a missing or doubled normalization moves the logits by whole units), and the output still matches the truth on
    the raw samples (above)."""
    x = speech("s10")
    a, _ = model(x)
    b, _ = model((x * 7.5 + 0.01).astype(np.float32))
    assert np.abs(a - b).max() < 0.5 and np.linalg.norm(a - b) / np.linalg.norm(a) < 1e-2


def test_vocabulary_order(model):
    """Column v = vocab.json id v (0 `<pad>` = blank, 4 `|`): the greedy CTC decode with the checkpoint's own tokenizer
    is the f32 oracle's transcript, and the blank dominates silence."""
    tok = R._processor().tokenizer
    vocab = tok.get_vocab()
    assert vocab["<pad>"] == 0 and vocab["|"] == 4 and len(vocab) == 32
    x = speech("s10")
    lg, _ = model(x)
    want = tok.decode(R.oracle(x)[0].argmax(-1))
    assert tok.decode(lg.argmax(-1)) == want and len(want) > 20
    assert (model(synthetic("silence"))[0].argmax(-1) == BLANK).all()


# ---- the package (models/wav2vec2/export.py) ------------------------------------------------------------------------

@pytest.fixture(scope="module")
def package(tmp_path_factory):
    from models.wav2vec2 import export
    return export.export(tmp_path_factory.mktemp("w2v_pkg") / "wav2vec2-base-960h")


def test_package_manifest(package):
    m = json.loads((package / "manifest.json").read_text())
    assert m["format"] == "lokinfer-ctc/1" and m["sample_rate"] == SR and m["blank"] == BLANK
    assert m["min_samples"] == 400 and m["max_samples"] == M.MAX_SAMPLES
    assert m["vocab"][0] == "<pad>" and m["vocab"][4] == "|" and len(m["vocab"]) == 32
    g = m["graphs"]["forward.gpu"]
    assert (package / g["skeleton"]).exists() and all((package / c).exists() for c in g["constants"])
    assert (package / ".complete").exists()


def test_package_matches_model(model, package):
    """The packaged graph is the in-memory opt graph: bit-identical outputs."""
    pkg = M.Wav2Vec2Ctc.from_package(package)
    for name in ("s1", "l12345", "s30"):
        x = speech(name)
        a, b = model(x), pkg(x)
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]), name


def test_package_incomplete(package, tmp_path):
    """A folder without `.complete` (an interrupted export) is refused."""
    import shutil
    d = tmp_path / "half"
    shutil.copytree(package, d, ignore=shutil.ignore_patterns(".complete"))
    with pytest.raises(FileNotFoundError):
        M.Wav2Vec2Ctc.from_package(d)


# ---- the C++ entry point + CLI (tools/lokinfer_wav2vec2.cpp) --------------------------------------------------------

CLI = os.path.join(os.environ.get("LOKINFER_BUILD_DIR", os.path.join(os.path.dirname(__file__), "..", "..", "build")),
                   "lokinfer-wav2vec2")


def _wav(path, x):
    import wave
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(SR)
        w.writeframes(np.round(x * 32768).astype("<i2").tobytes())


@pytest.mark.skipif(not os.path.exists(CLI), reason="lokinfer-wav2vec2 not built")
def test_cli_manifest(package, tmp_path):
    """One process, one load, many chunks (whole files and windows of one file, in any order): every chunk's
    log-probs / logits are bit-identical to the Python model on the same samples; a chunk outside 400 samples .. 30 s
    prints an error line (never split) and the exit code is 1."""
    s30, s1, odd = speech("s30"), speech("s1"), speech("l12345")
    for n, x in (("a.wav", s30), ("b.wav", s1), ("c.wav", odd)):
        _wav(tmp_path / n, x)
    (tmp_path / "m.txt").write_text("a.wav\nb.wav  # whole file\na.wav 2.5 9.75\nc.wav\na.wav 1 1.01\nb.wav\n")
    r = subprocess.run([CLI, "--model", str(package), "--manifest", str(tmp_path / "m.txt"), "--out",
                        str(tmp_path / "out"), "--logits"], capture_output=True, text=True, timeout=300)
    lines = [json.loads(s) for s in r.stdout.splitlines()]
    assert r.returncode == 1 and len(lines) == 6, r.stderr
    want = [s30, s1, s30[40000:156000], odd, None, s1]
    pkg = M.Wav2Vec2Ctc.from_package(package)
    for line, x in zip(lines, want):
        if x is None:
            assert "400 samples" in line["error"]
            continue
        lg, lp = pkg(x)
        assert line["frames"] == lp.shape[0] and line["samples"] == x.size
        assert np.array_equal(np.load(line["logprobs"]), lp) and np.array_equal(np.load(line["logits"]), lg)
    assert lines[1]["text"] == "OUT IN THE"


@pytest.mark.skipif(not os.path.exists(CLI), reason="lokinfer-wav2vec2 not built")
def test_cli_refuses(package, tmp_path):
    """No package -> a clear error; a file over 30 s is refused, not split."""
    _wav(tmp_path / "long.wav", np.zeros(M.MAX_SAMPLES + 1, np.float32))
    r = subprocess.run([CLI, "--model", str(tmp_path / "none"), str(tmp_path / "long.wav")], capture_output=True,
                       text=True, timeout=60)
    assert r.returncode == 1 and ".complete" in r.stderr
    r = subprocess.run([CLI, "--model", str(package), str(tmp_path / "long.wav")], capture_output=True, text=True, timeout=120)
    assert r.returncode == 1 and "longer than 30 s" in json.loads(r.stdout)["error"]
