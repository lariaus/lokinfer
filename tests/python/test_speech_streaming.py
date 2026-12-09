"""S8: StreamingTranscriber (src/speech/streaming.cpp) against the S1 streaming traces (qwen-asr 0.0.6's algorithm on
transformers, models/qwen3_asr/pipeline_reference.py; goldens tests/data/audio/qwen3_asr/st_*.json).

Per update: the fed-back prefix and the prompt ids equal the reference's; the generated ids equal it, or the first
difference is at a reference near-tie (top-2 logit gap < 0.05), after which the rest of that stream can't be compared
(its later prefixes depend on the tied token) and is only checked to run; text / raw equality when the ids are equal.
Needs the exported model folder (python -m models.qwen3_asr.export) and the GPU."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lokinfer import _lokinfer as C  # noqa: E402

S = C.speech
MODEL = Path.home() / ".cache" / "lokinfer" / "models" / "qwen3-asr-1.7b"
GOLD = ROOT / "tests" / "data" / "audio" / "qwen3_asr"
NEAR_TIE = 0.05
slow = pytest.mark.slow
CASES = ["st_s10_2s", "st_s10_1s", "st_s10_2s_auto_lang", "st_s10_2s_ctx_short",
         pytest.param("st_s30_2s", marks=slow), pytest.param("st_s30_1s", marks=slow),
         pytest.param("st_s111_2s", marks=slow), pytest.param("st_s111_1s", marks=slow)]


@pytest.fixture(scope="module")
def stt():
    if not (MODEL / "manifest.json").exists():
        pytest.skip(f"no model folder at {MODEL} (run: python -m models.qwen3_asr.export)")
    s = S.SpeechToText.load(str(MODEL), "gpu")
    if not s.uses_gpu:
        pytest.skip("streaming needs the GPU text pipeline")
    return s


def _gold(name):
    p = GOLD / f"{name}.json"
    if not p.exists():
        pytest.skip(f"no golden {p.name} (python -m models.qwen3_asr.pipeline_reference)")
    return json.loads(p.read_text())


def _audio(clip):
    from models.qwen3_asr import clips
    try:
        return np.ascontiguousarray(clips.load(clip), dtype=np.float32)
    except Exception as e:  # noqa: BLE001 - local data
        pytest.skip(f"no audio for {clip}: {e}")


def _transcriber(stt, kw):
    lang = kw.get("language", "English")  # None: detected
    return S.StreamingTranscriber(stt, chunk_s=kw.get("chunk_s", 2.0), unfixed_chunks=kw.get("unfixed_chunks", 2),
                                  unfixed_tokens=kw.get("unfixed_tokens", 5), language=lang or "auto",
                                  context=kw.get("context", ""), keep_token_ids=True)


def _run(stt, g, pushes=None):
    x = _audio(g["clip"])
    t = _transcriber(stt, g["kwargs"])
    ups = []
    if pushes is None:
        ups += t.push(x)
    else:
        at = 0
        while at < len(x):
            ups += t.push(x[at:at + pushes])
            at += pushes
    ups += t.finish()
    return t, ups


def _compare(name, ups, gold):
    """Returns the index of the first near-tie divergence (len when none)."""
    assert len(ups) == len(gold["updates"]), f"{name}: {len(ups)} updates, reference {len(gold['updates'])}"
    for i, (u, r) in enumerate(zip(ups, gold["updates"])):
        where = f"{name} update {i}"
        assert (u.chunk, u.samples, u.final) == (r["chunk"], r["samples"], r["final"]), where
        assert u.prefix == r["prefix"], where
        assert list(u.prompt_ids) == [int(v) for v in r["prompt_ids"]], f"{where}: prompt ids"
        toks, ref = list(u.tokens), [int(v) for v in r["tokens"]]
        if toks != ref:
            k = next((j for j, (a, b) in enumerate(zip(toks, ref)) if a != b), min(len(toks), len(ref)))
            margin = float(r["margins"][k]) if k < len(ref) else float("inf")
            assert margin < NEAR_TIE, f"{where}: first difference at token {k}, reference top-2 gap {margin:.3f}"
            return i
        assert u.raw == r["raw"], where
        assert (u.language, u.text) == (r["language"], r["text"]), where
        assert u.text == u.stable_text + u.volatile_text, where
    return len(ups)


@pytest.mark.parametrize("name", CASES)
def test_streaming_equals_reference(stt, name):
    g = _gold(name)
    t, ups = _run(stt, g)
    if _compare(name, ups, g) == len(ups):
        assert (t.text, t.language) == (g["text"], g["language"])


def test_push_sizes_do_not_matter(stt):
    g = _gold("st_s10_2s")
    _, a = _run(stt, g)
    _, b = _run(stt, g, pushes=5923)  # ~0.37 s, never a chunk boundary
    assert [(u.prefix, list(u.tokens), u.text) for u in a] == [(u.prefix, list(u.tokens), u.text) for u in b]


@pytest.mark.parametrize("name", ["st_s10_2s", "st_s10_1s"])
def test_levers_off_same_updates(stt, name):
    """The S8 levers are exact: with them off (the reference's uncached update) the updates are the same (ids up to a
    reference near-tie: the reused KV / per-window encoder may change the summation order)."""
    g = _gold(name)
    x = _audio(g["clip"])
    kw = g["kwargs"]
    runs = {}
    for inc, win in ((True, True), (True, False), (False, False)):
        t = S.StreamingTranscriber(stt, chunk_s=kw["chunk_s"], unfixed_chunks=kw["unfixed_chunks"],
                                   unfixed_tokens=kw["unfixed_tokens"], keep_token_ids=True, incremental_mel=inc,
                                   window_reuse=win)
        runs[(inc, win)] = t.push(x) + t.finish()
    key = lambda ups: [(u.prefix, list(u.prompt_ids), list(u.tokens), u.text) for u in ups]  # noqa: E731
    assert key(runs[(True, False)]) == key(runs[(False, False)])  # incremental mel: bit-identical features
    _compare(name, runs[(True, True)], g)
    on = runs[(True, True)]
    assert all(abs(u.windows - u.samples / 128000) <= 1 for u in on)  # 8 s windows
    assert any(u.cached_tokens > 0 for u in on), "no KV reuse happened"


@slow
def test_window_reuse_long(stt):
    """A 111 s stream: after the first windows, an update encodes at most the windows that changed (the open one, or
    all after a louder frame raised the mel clamp) and reuses the KV of the finished ones."""
    g = _gold("st_s111_2s")
    x = _audio("s111")
    t = S.StreamingTranscriber(stt, keep_token_ids=True)
    ups = t.push(x) + t.finish()
    _compare("st_s111_2s", ups, g)
    late = ups[len(ups) // 2:]
    assert sum(u.encoded_windows <= 2 for u in late) >= len(late) - 2
    # a clamp raise re-encodes every window (encoded_windows == windows) and rebuilds the KV from the template
    reused = [u for u in late if u.encoded_windows < u.windows]
    assert len(reused) >= len(late) - 2 and all(u.cached_tokens > 100 for u in reused)


def test_resampled_input_runs(stt):
    x = _audio("s10")
    x48 = np.repeat(x, 3).astype(np.float32)  # 48 kHz-ish (a crude upsample; only the path is checked)
    t = S.StreamingTranscriber(stt)
    ups = t.push(x48, rate=48000) + t.finish()
    assert ups and ups[-1].final and t.text
    assert abs(t.samples - len(x)) <= 2


def test_misuse_fails_cleanly(stt):
    t = S.StreamingTranscriber(stt)
    assert t.finish() == []  # nothing pushed: no update
    with pytest.raises(Exception):
        t.push(np.zeros(160, np.float32))
    t = S.StreamingTranscriber(stt)
    t.push(np.zeros(160, np.float32))
    with pytest.raises(Exception):
        t.push(np.zeros(480, np.float32), rate=48000)
