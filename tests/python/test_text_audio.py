"""S3 (docs/impl-notes/qwen3-asr-e2e-plan.md "S3 design"): audio input through the generic text pipeline (lk::text):
the model's chat template renders one placeholder per audio item, the pipeline expands it to N rows (the AudioSpec
token formula), runs the front end + the encoder and splices the rows in the prefill. Checked against the S1 goldens
(tests/data/audio/qwen3_asr: offline requests with a context / detected language) and the per-clip reference goldens
(default request; the near-tie rule of tests/python/test_speech_stt.py). Needs the exported Qwen3-ASR folder
(lokinfer-text/1: python -m models.qwen3_asr.export [--text-only])."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

# Mac-local (in-process lk::speech / Mac binaries, no remote graph): never run in a --device=iphone / serve run, where
# it only duplicates Mac GPU work and, next to a parallel Mac suite, hit GPU timeouts (2026-12-12).
pytestmark = pytest.mark.local_only

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lokinfer import _lokinfer as C  # noqa: E402

T = C.text
MODEL = Path.home() / ".cache" / "lokinfer" / "models" / "qwen3-asr-1.7b"
GOLD = ROOT / "tests" / "data" / "audio" / "qwen3_asr"
NEAR_TIE = 0.05
slow, long = pytest.mark.slow, pytest.mark.long
CLIP_CASES = ["s2", "s5", "s10", "s30", "e_1s", "e_noise", "e_short", "e_silence", "e_tone", "e_window", "e_window1",
              pytest.param("s60", marks=slow), pytest.param("s111", marks=slow), pytest.param("s300", marks=slow),
              pytest.param("s1200", marks=long)]


@pytest.fixture(scope="module")
def model():
    man = MODEL / "manifest.json"
    if not man.exists() or json.loads(man.read_text()).get("format") != "lokinfer-text/1":
        pytest.skip(f"no lokinfer-text/1 Qwen3-ASR folder at {MODEL} (python -m models.qwen3_asr.export --text-only)")
    return T.TextModel.load(str(MODEL), 25_600, 1, True)  # 25,600 positions: one 20 min pass (the s1200 clip)


@pytest.fixture(scope="module")
def session(model):
    return T.Session(model)


def _audio(case):
    from models.qwen3_asr import clips
    try:
        x = clips.edge(case) if case.startswith("e_") else clips.load(case)
    except Exception as e:  # noqa: BLE001 - local data
        pytest.skip(f"no audio for {case}: {e}")
    return np.ascontiguousarray(x, dtype=np.float32)


def _request(session, x, context="", language="English", **kw):
    msgs = ([{"role": "system", "content": context}] if context else []) + \
        [{"role": "user", "content": [{"type": "audio"}]}]
    pre = f"language {language}<asr_text>" if language else ""
    return session.generate(json.dumps(msgs), audio=[x.tolist()], audio_rates=[16000], assistant_prefix=pre, **kw)


def _offline_cases():
    m = json.loads((GOLD / "manifest.json").read_text())["cases"]
    return sorted(k for k, v in m.items() if v["kind"] == "offline")


@pytest.mark.parametrize("name", _offline_cases())
def test_offline_goldens(session, name):
    """S1 goldens (transformers native Qwen3-ASR, f16 MPS): the prompt ids and the generated ids, exactly."""
    from models.qwen3_asr import pipeline_reference as PR
    g = json.loads((GOLD / f"{name}.json").read_text())
    _, clip, kw = PR.golden_cases()[name]
    r = _request(session, _audio(clip), kw.get("context", ""), kw.get("language", "English"), keep_cache=False)
    want = json.loads(g["prompt_ids"]) if isinstance(g["prompt_ids"], str) else g["prompt_ids"]
    assert r["prompt_ids"] == want
    toks, gold = r["output_ids"], [int(t) for t in g["tokens"]]
    if toks == gold:  # the post-processed output (manifest post_process "qwen3_asr") == the reference's parse
        assert (r["output"], r["language"]) == (g["text"], g["language"] or "")
    else:
        margins = json.loads(g["margins"]) if isinstance(g["margins"], str) else g["margins"]
        i = next((k for k, (a, b) in enumerate(zip(toks, gold)) if a != b), min(len(toks), len(gold)))
        assert i < len(margins) and margins[i] < NEAR_TIE, f"{name}: first difference at {i}"


@pytest.mark.parametrize("case", CLIP_CASES)
def test_clip_goldens(session, case):
    """The per-clip reference goldens (default request: English forced, no context, max_new = 128 + 8 s)."""
    from models.qwen3_asr import reference as R
    x = _audio(case)
    try:
        ref = R.load_ref(case)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no golden data for {case}: {e}")
    r = _request(session, x, max_output_tokens=int(128 + 8 * len(x) / 16000), keep_cache=False)
    assert r["prompt_ids"] == [int(i) for i in ref["inputs/ids"]], case
    toks, gold = r["output_ids"], [int(t) for t in ref["tokens"]]
    if toks == gold:
        want = R.processor().decode(np.array([gold]), return_format="transcription_only")[0]
        assert r["output"] == want and r["language"] == "English", case
        return
    i = next((k for k, (a, b) in enumerate(zip(toks, gold)) if a != b), min(len(toks), len(gold)))
    margin = float(ref["g_true/margin"][i]) if i < len(gold) else float("inf")
    assert margin < NEAR_TIE, f"{case}: first difference at token {i}, reference top-2 gap {margin:.3f}"


def test_prefix_reuse_is_keyed_by_media(session):
    """Same placeholder ids, different audio: no K/V reuse past the audio start (vLLM #51374 class of bug); the same
    audio again: the whole prompt but its last token comes from the cache, the encoder is skipped (encoder cache)."""
    a, b = _audio("s5"), _audio("s10")[: len(_audio("s5"))]
    session.reset()
    r1 = _request(session, a, max_output_tokens=8)
    r2 = _request(session, b, max_output_tokens=8)
    start = r1["prompt_ids"].index(151676)
    assert r2["prompt_ids"][: len(r1["prompt_ids"])].count(151676) == r1["prompt_ids"].count(151676)  # same length
    assert r2["stats"]["cached_tokens"] == start
    r3 = _request(session, b, max_output_tokens=8)
    assert r3["stats"]["cached_tokens"] == len(r3["prompt_ids"]) - 1
    assert r3["stats"]["encoded_media"] == 0
    assert r3["output_ids"] == r2["output_ids"]


def test_two_audio_items(session):
    """Two placeholders: rows concatenated in prompt order; each expands to its own count."""
    a, b = _audio("s2"), _audio("e_short")
    msgs = [{"role": "user", "content": [{"type": "audio"}, {"type": "audio"}]}]
    r = session.generate(json.dumps(msgs), audio=[a.tolist(), b.tolist()], audio_rates=[16000, 16000],
                         assistant_prefix="language English<asr_text>", max_output_tokens=16, keep_cache=False)
    one = _request(session, a, max_output_tokens=1, keep_cache=False)["stats"]["media_tokens"]
    two = _request(session, b, max_output_tokens=1, keep_cache=False)["stats"]["media_tokens"]
    assert r["stats"]["media_tokens"] == one + two
    assert r["prompt_ids"].count(151676) == one + two


def test_resampled_input_matches_16k(session):
    """A 48 kHz input goes through the model's resampler (AudioSpec kaiser_best) before the features."""
    from scipy.signal import resample_poly
    x = _audio("s5")
    up = resample_poly(x, 3, 1).astype(np.float32)
    r = session.generate(json.dumps([{"role": "user", "content": [{"type": "audio"}]}]), audio=[up.tolist()],
                         audio_rates=[48000], assistant_prefix="language English<asr_text>", max_output_tokens=60,
                         keep_cache=False)
    base = _request(session, x, max_output_tokens=60, keep_cache=False)
    assert r["stats"]["media_tokens"] == base["stats"]["media_tokens"]
    assert r["text"] == base["text"]


def test_errors(session):
    msgs = json.dumps([{"role": "user", "content": [{"type": "audio"}]}])
    with pytest.raises(RuntimeError, match="1 audio placeholder"):
        session.generate(msgs, max_output_tokens=4)  # no media for the placeholder
    with pytest.raises(RuntimeError, match="0 audio placeholder"):
        session.generate(json.dumps([{"role": "user", "content": "hi"}]), audio=[[0.0] * 16000], max_output_tokens=4)
    with pytest.raises(RuntimeError, match="no audio"):
        session.generate(msgs, audio=[[]], max_output_tokens=4)


def test_text_only_request_still_works(session):
    """A request without audio on an audio model: the prefill graph gets the dummy media row."""
    r = session.generate(raw_text="<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n", raw=True,
                         max_output_tokens=4, keep_cache=False)
    assert r["stats"]["media_tokens"] == 0 and len(r["output_ids"]) >= 1


# ---- S5: equivalent paths give the same ids ---------------------------------------------------------------------------

def test_cached_and_uncached_paths_same_ids(session):
    """Encoder cache hit, encoder cache off, KV prefix reuse (same audio, after another request) and a fresh session:
    every path gives the same generated ids."""
    x, other = _audio("s10"), _audio("s5")
    session.reset()
    base = _request(session, x, keep_cache=False, media_cache=False)["output_ids"]
    r_hit = _request(session, x, keep_cache=False)          # fills the encoder cache
    r_hit2 = _request(session, x, keep_cache=False)         # encoder cache hit
    assert r_hit2["stats"]["encoded_media"] == 0
    _request(session, other, keep_cache=True)                # a different clip in the KV cache first
    r_kv1 = _request(session, x, keep_cache=True)            # same clip: prefix up to the audio start only
    r_kv2 = _request(session, x, keep_cache=True)            # same clip again: whole prompt from the KV cache
    assert r_kv2["stats"]["cached_tokens"] == len(r_kv2["prompt_ids"]) - 1
    for r in (r_hit, r_hit2, r_kv1, r_kv2):
        assert r["output_ids"] == base


@pytest.mark.parametrize("pass_seconds", [8.0, 12.0])
def test_split_passes_equal_one_pass_per_segment(pass_seconds):
    """A forced split (max_pass_seconds) is N independent one-pass requests: each pass's ids == that segment alone."""
    from models.qwen3_asr import clips  # noqa: F401  (skip early without the data)
    S = C.speech
    stt = S.SpeechToText.load(str(MODEL), "gpu")
    x = _audio("s30")
    t = stt.transcribe(x, max_pass_seconds=pass_seconds, keep_token_ids=True)
    assert len(t.passes) >= 3
    for p in t.passes:
        a = int(round(p.start_seconds * 16000))
        seg = x[a: a + int(round(p.seconds * 16000))]
        one = stt.transcribe(np.ascontiguousarray(seg), keep_token_ids=True)
        assert len(one.passes) == 1 and list(one.passes[0].tokens) == list(p.tokens), p.start_seconds
