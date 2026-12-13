"""S4 (docs/impl-notes/qwen3-asr-e2e-plan.md): the lokinfer-transcribe CLI (tools/lokinfer_transcribe.cpp), checked
against the reference goldens (per-clip default requests and the S1 offline goldens: context, detected language).
Needs the built binary and the exported lokinfer-text/1 Qwen3-ASR folder."""
import json
import os
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

# Mac-local (in-process lk::speech / Mac binaries, no remote graph): never run in a --device=iphone / serve run, where
# it only duplicates Mac GPU work and, next to a parallel Mac suite, hit GPU timeouts (2026-12-12).
pytestmark = pytest.mark.local_only

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
BIN = Path(os.environ.get("LOKINFER_BUILD_DIR", ROOT / "build")) / "lokinfer-transcribe"
MODEL = Path.home() / ".cache" / "lokinfer" / "models" / "qwen3-asr-1.7b"
GOLD = ROOT / "tests" / "data" / "audio" / "qwen3_asr"


def _run(*args, stdin=None):
    if not BIN.exists():
        pytest.skip(f"{BIN} not built")
    return subprocess.run([str(BIN), "--model", str(MODEL), *map(str, args)], input=stdin, capture_output=True)


def _wav(path, x, rate=16000):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes(np.clip(np.round(x * 32768), -32768, 32767).astype("<i2").tobytes())
    return path


@pytest.fixture(scope="module")
def tmp(tmp_path_factory):
    if not (MODEL / "manifest.json").exists():
        pytest.skip("no model folder (python -m models.qwen3_asr.export)")
    return tmp_path_factory.mktemp("transcribe")


@pytest.fixture(scope="module")
def s5(tmp):
    from models.qwen3_asr import clips
    from models.qwen3_asr import reference as R
    p = _wav(tmp / "s5.wav", clips.load("s5").astype(np.float32))
    want = R.processor().decode(np.array([[int(t) for t in R.load_ref("s5")["tokens"]]]),
                                return_format="transcription_only")[0]
    return p, want


def _golden(tmp, name):
    """An S1 offline golden: (wav path, CLI args for its request, expected text, expected language)."""
    from models.qwen3_asr import clips
    from models.qwen3_asr import pipeline_reference as PR
    g = json.loads((GOLD / f"{name}.json").read_text())
    _, clip, kw = PR.golden_cases()[name]
    p = tmp / f"{clip}.wav"
    if not p.exists():
        _wav(p, clips.load(clip).astype(np.float32))
    args = ["--language", kw.get("language") or "auto"]
    if kw.get("context"):
        args += ["--context", kw["context"]]
    return p, args, g["text"], g["language"]


def test_txt(s5):
    p, want = s5
    r = _run("--quiet", p)
    assert r.returncode == 0, r.stderr.decode()
    assert r.stdout.decode() == want + "\n"


def test_verbose_json_and_stats(s5, tmp):
    p, want = s5
    stats = tmp / "stats.json"
    r = _run("--quiet", "--format", "verbose_json", "--stats-json", stats, "--timings", p, p)
    assert r.returncode == 0, r.stderr.decode()
    outs = [json.loads(line) for line in r.stdout.decode().splitlines()]
    assert len(outs) == 2
    for o in outs:
        assert o["task"] == "transcribe" and o["language"] == "English" and o["text"] == want
        with wave.open(str(p)) as w:
            seconds = w.getnframes() / w.getframerate()
        assert abs(o["duration"] - seconds) < 2e-3
        seg = o["segments"]
        assert seg[0]["id"] == 0 and seg[0]["start"] == 0 and abs(seg[-1]["end"] - seconds) < 2e-3
    st = json.loads(stats.read_text())
    assert len(st) == 2
    for s in st:
        assert 0 < s["ttft_ms"] < s["total_ms"] and s["tpot_ms"] > 0 and s["rtfx"] > 1
        assert s["generated_tokens"] > 0 and s["stages_ms"]["encoder"] > 0
    assert b"TTFT" in r.stderr


def test_json_and_stdin(s5):
    p, want = s5
    r = _run("--quiet", "--format", "json", "-", stdin=p.read_bytes())
    assert r.returncode == 0, r.stderr.decode()
    assert json.loads(r.stdout) == {"text": want}


@pytest.mark.parametrize("name", ["off_s2_auto_lang", "off_s10_auto_lang", "off_s10_ctx_short", "off_s10_ctx_long"])
def test_offline_goldens(tmp, name):
    """Detected language and context requests: the text and language the reference produced."""
    p, args, text, language = _golden(tmp, name)
    r = _run("--quiet", "--format", "verbose_json", *args, p)
    assert r.returncode == 0, r.stderr.decode()
    o = json.loads(r.stdout)
    assert o["text"] == text
    assert o["language"] == (language or "English")


def test_context_file_and_prompt_alias(tmp):
    p, args, text, _ = _golden(tmp, "off_s10_ctx_short")
    ctx = args[args.index("--context") + 1]
    f = tmp / "ctx.txt"
    f.write_text(ctx)
    for extra in (["--context-file", f], ["--prompt", ctx]):
        r = _run("--quiet", "--language", "English", *extra, p)
        assert r.returncode == 0, r.stderr.decode()
        assert r.stdout.decode().strip() == text


@pytest.mark.skipif(shutil.which("afconvert") is None, reason="needs afconvert")
def test_m4a_input(s5, tmp):
    p, want = s5
    m4a = tmp / "s5.m4a"
    subprocess.run(["afconvert", "-f", "m4af", "-d", "aac", str(p), str(m4a)], check=True)
    r = _run("--quiet", m4a)
    assert r.returncode == 0, r.stderr.decode()
    assert r.stdout.decode().strip()  # lossy: the words may differ a little from the WAV's


def test_errors(tmp):
    assert _run().returncode == 2  # no input
    assert _run("--format", "xml", "x.wav").returncode == 2
    assert _run("--bogus", "x.wav").returncode == 2
    assert _run("--context-file", tmp / "missing.txt", "x.wav").returncode == 2
    bad = tmp / "bad.wav"
    bad.write_bytes(b"not audio at all")
    r = _run("--quiet", bad, tmp / "missing.wav")
    assert r.returncode == 1 and r.stderr.decode().count("lokinfer-transcribe:") == 2


# --- S8: --live (StreamingTranscriber) ---------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def s10_f32(tmp):
    from models.qwen3_asr import clips
    p = tmp / "s10.f32"
    p.write_bytes(np.ascontiguousarray(clips.load("s10"), dtype="<f4").tobytes())
    return p


def test_live_equals_streaming_reference(s10_f32, tmp):
    """Unpaced (--live-speed 0): one JSON line per update; the texts are the S1 streaming trace's."""
    g = json.loads((GOLD / "st_s10_2s.json").read_text())
    stats = tmp / "live_stats.json"
    r = _run("--quiet", "--live", "--live-speed", "0", "--format", "json", "--raw-f32", "--rate", "16000",
             "--channels", "1", "--stats-json", stats, s10_f32)
    assert r.returncode == 0, r.stderr.decode()
    ups = [json.loads(line) for line in r.stdout.decode().splitlines()]
    assert [u["text"] for u in ups] == [u["text"] for u in g["updates"]]
    assert ups[-1]["final"] and not any(u["final"] for u in ups[:-1])
    assert all(u["text"] == u["stable"] + u["volatile"] for u in ups)
    st = json.loads(stats.read_text())[0]
    assert st["live"] and st["updates"] == len(ups) and st["update_max_ms"] > 0


def test_live_paced_and_stdin_stream(s10_f32):
    """Played at 4x (2.5 s) and piped raw through stdin: same final text as the unpaced run."""
    g = json.loads((GOLD / "st_s10_2s.json").read_text())
    r = _run("--quiet", "--live", "--live-speed", "4", "--timings", "--raw-f32", "--rate", "16000", "--channels", "1",
             s10_f32)
    assert r.returncode == 0, r.stderr.decode()
    assert r.stdout.decode() == g["text"] + "\n"
    assert b"max lag" in r.stderr
    r = _run("--quiet", "--live", "--raw-f32", "--rate", "16000", "--channels", "1", "-", stdin=s10_f32.read_bytes())
    assert r.returncode == 0, r.stderr.decode()
    assert r.stdout.decode() == g["text"] + "\n"


def test_live_options(s10_f32):
    r = _run("--quiet", "--live", "--chunk-s", "1", "--unfixed-chunks", "4", "--format", "json", "--live-speed", "0",
             "--raw-f32", "--rate", "16000", "--channels", "1", s10_f32)
    assert r.returncode == 0, r.stderr.decode()
    g = json.loads((GOLD / "st_s10_1s.json").read_text())
    assert [json.loads(x)["text"] for x in r.stdout.decode().splitlines()] == [u["text"] for u in g["updates"]]
    assert _run("--live", "--format", "verbose_json", s10_f32).returncode == 2
    assert _run("--live", "--chunk-s", "0", "--raw-f32", "--rate", "16000", "--channels", "1", s10_f32).returncode == 2
