"""S8: real-time streams on the device (server feature "stt_stream": STT_STREAM runs speech::StreamingTranscriber on the
loaded pipeline's TextModel), every update checked against the S1 streaming traces as test_speech_streaming.py does
in-process, and the live gate (paced at 1x: every update under the chunk duration). Runs only with --device iphone /
serve (uploads the model folder to the device's blob store once)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
MODEL = Path.home() / ".cache" / "lokinfer" / "models" / "qwen3-asr-1.7b"
GOLD = ROOT / "tests" / "data" / "audio" / "qwen3_asr"
NEAR_TIE = 0.05
TRACES = ["st_s10_2s", "st_s10_1s", "st_s10_2s_auto_lang", "st_s10_2s_ctx_short",
          pytest.param("st_s30_2s", marks=pytest.mark.slow), pytest.param("st_s111_2s", marks=pytest.mark.slow)]


@pytest.fixture(scope="module")
def pipe(pytestconfig, remote_device):
    if pytestconfig.getoption("--device") not in ("iphone", "serve"):
        pytest.skip("remote streams: run with --device iphone or --device serve")
    man = MODEL / "manifest.json"
    if not man.exists() or json.loads(man.read_text()).get("format") != "lokinfer-text/1":
        pytest.skip(f"no lokinfer-text/1 Qwen3-ASR folder at {MODEL}")
    if not remote_device.supports("stt_stream"):
        pytest.fail("the device's server predates STT_STREAM: redeploy it")
    pid, ms = remote_device.load_pipeline(MODEL, ctx_size=4096, pipeline_depth=1, warmup=False)
    print(f"\nloaded the pipeline in {ms:.0f} ms", flush=True)
    yield remote_device, pid
    remote_device.free_pipeline(pid)


def _audio(clip):
    from models.qwen3_asr import clips
    return np.ascontiguousarray(clips.load(clip), dtype=np.float32)


def _stream(pipe, g, **kw):
    dev, pid = pipe
    k = g["kwargs"]
    lang = k.get("language", "English")
    return dev.stt_stream(pid, _audio(g["clip"]), chunk_s=k["chunk_s"], unfixed_chunks=k["unfixed_chunks"],
                          unfixed_tokens=k["unfixed_tokens"], language=lang or "auto", context=k.get("context", ""),
                          keep_token_ids=True, **kw)


def _compare(name, ups, g):
    assert len(ups) == len(g["updates"]), f"{name}: {len(ups)} updates vs {len(g['updates'])}"
    for i, (u, r) in enumerate(zip(ups, g["updates"])):
        where = f"{name} update {i}"
        assert (u["samples"], u["final"], u["prefix"]) == (r["samples"], r["final"], r["prefix"]), where
        assert u["prompt_ids"] == [int(v) for v in r["prompt_ids"]], f"{where}: prompt ids"
        toks, ref = u["tokens"], [int(v) for v in r["tokens"]]
        if toks != ref:
            k = next((j for j, (a, b) in enumerate(zip(toks, ref)) if a != b), min(len(toks), len(ref)))
            assert k < len(r["margins"]) and float(r["margins"][k]) < NEAR_TIE, f"{where}: first difference at {k}"
            return i
        assert (u["raw"], u["text"], u["language"]) == (r["raw"], r["text"], r["language"]), where
    return len(ups)


@pytest.mark.parametrize("name", TRACES)
def test_device_stream_equals_reference(pipe, name):
    g = json.loads((GOLD / f"{name}.json").read_text())
    r = _stream(pipe, g, speed=0)  # unpaced: correctness only
    if _compare(name, r["updates"], g) == len(r["updates"]):
        assert (r["text"], r["language"]) == (g["text"], g["language"])


@pytest.mark.slow
def test_device_live_2min_keeps_up(pipe):
    """The S8 gate on the device: live-2min (s111) paced at 1x, every update under the 2 s chunk."""
    g = json.loads((GOLD / "st_s111_2s.json").read_text())
    r = _stream(pipe, g, speed=1.0)
    _compare("st_s111_2s", r["updates"], g)
    worst = max(u["ms"] for u in r["updates"])
    print(f"\nlive-2min on the device: max update {worst:.0f} ms, max lag "
          f"{max(u['lag_ms'] for u in r['updates']):.0f} ms, wall {r['wall_ms'] / 1e3:.1f} s for "
          f"{r['audio_ms'] / 1e3:.1f} s of audio", flush=True)
    assert worst < 2000, f"an update took {worst:.0f} ms (> the 2 s chunk)"
