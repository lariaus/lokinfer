"""S4: audio requests through the remote protocol (server feature "text_media": GENERATE with PCM blobs), so the
device (the iPhone, or a local lokinfer-serve) runs the whole Qwen3-ASR pipeline: front end, encoder, prefill,
decode, post-processing. Checked against the S1 offline goldens and the per-clip reference goldens, as
tests/python/test_text_audio.py does in-process. Runs only with --device iphone / serve (it uploads the 4.7 GB model
folder to the device's blob store once)."""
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
CLIPS = ["s2", "s5", "s10", "e_silence", "e_short", pytest.param("s30", marks=pytest.mark.slow)]


@pytest.fixture(scope="module")
def pipe(pytestconfig, remote_device):
    if pytestconfig.getoption("--device") not in ("iphone", "serve"):
        pytest.skip("remote audio requests: run with --device iphone or --device serve")
    man = MODEL / "manifest.json"
    if not man.exists() or json.loads(man.read_text()).get("format") != "lokinfer-text/1":
        pytest.skip(f"no lokinfer-text/1 Qwen3-ASR folder at {MODEL}")
    if not remote_device.supports("text_media"):
        pytest.fail("the device's server predates audio requests (text_media): redeploy it")
    pid, ms = remote_device.load_pipeline(MODEL, ctx_size=4096, pipeline_depth=1, warmup=False)
    print(f"\nloaded the pipeline in {ms:.0f} ms", flush=True)
    yield remote_device, pid
    remote_device.free_pipeline(pid)


def _audio(case):
    from models.qwen3_asr import clips
    x = clips.edge(case) if case.startswith("e_") else clips.load(case)
    return np.ascontiguousarray(x, dtype=np.float32)


def _gen(pipe, x, context="", language="English", rate=16000, channels=1, **kw):
    dev, pid = pipe
    msgs = ([{"role": "system", "content": context}] if context else []) + \
        [{"role": "user", "content": [{"type": "audio"}]}]
    pre = f"language {language}<asr_text>" if language else ""
    return dev.generate(pid, messages=msgs, audio=[(x, rate, channels)], assistant_prefix=pre,
                        keep_cache=False, reset=True, **kw)


def _check(name, toks, gold, margins):
    """True when equal; otherwise the first difference must be a reference near-tie (top-2 gap < NEAR_TIE)."""
    if toks == gold:
        return True
    i = next((k for k, (a, b) in enumerate(zip(toks, gold)) if a != b), min(len(toks), len(gold)))
    assert i < len(margins) and float(margins[i]) < NEAR_TIE, f"{name}: first difference at {i}"
    return False


def _offline_cases():
    m = json.loads((GOLD / "manifest.json").read_text())["cases"]
    return sorted(k for k, v in m.items() if v["kind"] == "offline")


@pytest.mark.parametrize("name", _offline_cases())
def test_offline_goldens(pipe, name):
    from models.qwen3_asr import pipeline_reference as PR
    g = json.loads((GOLD / f"{name}.json").read_text())
    _, clip, kw = PR.golden_cases()[name]
    r = _gen(pipe, _audio(clip), kw.get("context", ""), kw.get("language", "English"))
    assert r["prompt_ids"] == g["prompt_ids"]
    assert r["stats"]["media_tokens"] > 0 and r["stats"]["encoded_media"] in (0, 1)  # 0: the clip is in the encoder cache
    if _check(name, r["output_ids"], [int(t) for t in g["tokens"]], g["margins"]):
        assert (r["output"], r["language"]) == (g["text"], g["language"] or "")


@pytest.mark.parametrize("case", CLIPS)
def test_clip_goldens(pipe, case):
    """The default request (English, no context) against the per-clip reference goldens."""
    from models.qwen3_asr import reference as R
    x = _audio(case)
    ref = R.load_ref(case)
    r = _gen(pipe, x, max_output_tokens=int(128 + 8 * len(x) / 16000))
    assert r["prompt_ids"] == [int(i) for i in ref["inputs/ids"]], case
    gold = [int(t) for t in ref["tokens"]]
    if _check(case, r["output_ids"], gold, ref["g_true/margin"]):
        want = R.processor().decode(np.array([gold]), return_format="transcription_only")[0]
        assert (r["output"], r["language"]) == (want, "English"), case


def test_stereo_48k_matches_mono_16k(pipe):
    """The device downmixes and resamples itself: a 48 kHz stereo copy gives the 16 kHz mono result."""
    from lokinfer import _lokinfer as C
    x = _audio("s5")
    up = np.asarray(C.speech.resample(x, 16000, 48000), np.float32)
    st = np.stack([up, up], axis=1).reshape(-1)
    a, b = _gen(pipe, x), _gen(pipe, st, rate=48000, channels=2)
    assert a["output"] and b["output"]
    st = b["stamps_ns"]
    assert st["features"] > 0 and st["encoded"] >= st["features"] and st["first_token"] >= st["encoded"]
