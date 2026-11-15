"""Phase 3 F5: the speech-to-text CLI (tools/speech_to_text.cpp). Needs the built binary and the exported model folder."""
import json
import os
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
BIN = Path(os.environ.get("LOKINFER_BUILD_DIR", ROOT / "build")) / "speech-to-text"
MODEL = Path.home() / ".cache" / "lokinfer" / "models" / "qwen3-asr-1.7b"


def _run(*args, stdin=None):
    if not BIN.exists():
        pytest.skip(f"{BIN} not built")
    return subprocess.run([str(BIN), *map(str, args)], input=stdin, capture_output=True)


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    from models.qwen3_asr import clips
    from models.qwen3_asr import reference as R
    if not (MODEL / "manifest.json").exists():
        pytest.skip("no model folder (python -m models.qwen3_asr.export)")
    x = clips.load("s5").astype(np.float32)
    p = tmp_path_factory.mktemp("cli") / "s5.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes(np.clip(np.round(x * 32768), -32768, 32767).astype("<i2").tobytes())
    q = np.frombuffer(p.read_bytes()[44:], "<i2").astype(np.float32) / 32768  # what the CLI reads back
    want = R.processor().decode(np.array([[int(t) for t in R.load_ref("s5")["tokens"]]]),
                                return_format="transcription_only")[0]
    return p, q, want


def test_wav_to_text(clip):
    p, _, want = clip
    r = _run("--quiet", p)
    assert r.returncode == 0, r.stderr.decode()
    assert r.stdout.decode() == want + "\n"


def test_json_and_timings(clip):
    p, _, want = clip
    r = _run("--quiet", "--format", "json", "--timings", p, p)
    assert r.returncode == 0, r.stderr.decode()
    out = json.loads(r.stdout)
    assert [o["text"] for o in out] == [want, want]
    assert out[0]["passes"][0]["stop"] == "eos" and out[0]["timings_ms"]["decode_steps"] > 0
    assert b"RTF" in r.stderr


def test_raw_f32_stdin_48k_stereo(clip):
    from lokinfer import _lokinfer as C
    _, q, want = clip
    up = C.speech.resample(q, 16000, 48000)
    st = np.stack([up, up], axis=1).astype("<f4")
    r = _run("--quiet", "--raw-f32", "--rate", 48000, "--channels", 2, "-", stdin=st.tobytes())
    assert r.returncode == 0, r.stderr.decode()
    assert r.stdout.decode().strip() == want


def test_errors(tmp_path):
    assert _run().returncode == 2
    assert _run("--format", "xml", "x.wav").returncode != 0
    r = _run("--model", tmp_path / "nope", "x.wav")
    assert r.returncode == 1 and b"manifest.json" in r.stderr
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not audio at all")
    if (MODEL / "manifest.json").exists():
        r = _run("--quiet", bad)
        assert r.returncode == 1 and b"convert it first" in r.stderr
