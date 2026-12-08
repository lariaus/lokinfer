"""S1 (docs/impl-notes/qwen3-asr-e2e-plan.md): the Python reference of the Qwen3-ASR E2E pipeline, without the model.

Checks the port of qwen-asr 0.0.6's streaming algorithm (prefix rollback, the UTF-8 cut rule, finish's different
rollback, chunking independent of push sizes) with a fake engine and the real tokenizer, and that the request builder
gives the caller contract's prompt (reference.prepare) for the default request. Needs the HF processor files (cache).
"""
import numpy as np
import pytest

R = pytest.importorskip("models.qwen3_asr.reference")
P = pytest.importorskip("models.qwen3_asr.pipeline_reference")

try:
    TOK = R.processor().tokenizer
except Exception as e:  # no HF cache
    pytest.skip(f"no Qwen3-ASR processor: {e}", allow_module_level=True)


def fake_engine(texts):
    """Returns texts[i] for the i-th call and records the requests."""
    calls = []

    def run(audio, context, language, prefix, max_new):
        calls.append({"samples": len(audio), "prefix": prefix, "context": context, "language": language})
        t = texts[min(len(calls) - 1, len(texts) - 1)]
        return P.Generation([], TOK.encode(t), [], t)
    run.calls = calls
    return run


def test_prompt_text_matches_qwen_asr():
    assert P.prompt_text() == ("<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|>"
                               "<|audio_end|><|im_end|>\n<|im_start|>assistant\nlanguage English<asr_text>")
    assert P.prompt_text("hot words", None, "Hi").endswith("<|im_start|>assistant\nHi")
    assert "<|im_start|>system\nhot words<|im_end|>" in P.prompt_text("hot words")


def test_default_request_is_the_caller_contract():
    a = np.random.default_rng(0).standard_normal(16000 * 3).astype(np.float32) * 0.1
    p, q = P.prepare(a), R.prepare(a)
    assert p.ids.tolist() == q.ids.tolist()
    assert np.array_equal(p.features, q.features)


def test_prefix_rollback():
    raw = "the quick brown fox jumps over the lazy dog"
    ids = TOK.encode(raw)
    assert P.stream_prefix(raw, 1, 2, 5, False) == ""  # unfixed chunks: no prefix
    assert P.stream_prefix(raw, 2, 2, 5, False) == TOK.decode(ids[:-5])
    assert P.stream_prefix("a b", 2, 2, 5, False) == ""  # fewer tokens than the rollback
    assert P.stream_prefix("a b", 2, 2, 5, True) == TOK.decode(TOK.encode("a b")[:1])  # finish keeps >= 1 token


def test_prefix_never_cuts_a_character():
    raw = "ok " + "🦜" * 6
    ids = TOK.encode(raw)
    cut = TOK.decode(ids[:len(ids) - 5])
    if "�" not in cut:
        pytest.skip("the tokenizer does not split this character across tokens")
    pre = P.stream_prefix(raw, 3, 2, 5, False)
    assert "�" not in pre and raw.startswith(pre)


def test_stream_state_machine():
    a = np.zeros(int(16000 * 5.5), np.float32)
    eng = fake_engine(["one", "one two", "one two three", "one two three four"])
    st = P.stream(eng, a, chunk_s=2.0, unfixed_chunks=2, unfixed_tokens=1)
    assert [c["samples"] for c in eng.calls] == [32000, 64000, 88000]  # 2 full chunks re-fed from 0, then the tail
    assert [u["final"] for u in st.updates] == [False, False, True]
    assert eng.calls[0]["prefix"] == eng.calls[1]["prefix"] == ""
    # finish: rollback of 1 token from "one two" -> "one", then the engine's text is appended
    assert eng.calls[2]["prefix"] == "one" and st.raw == "one" + "one two three"


def test_push_sizes_do_not_matter():
    a = np.random.default_rng(1).standard_normal(16000 * 7).astype(np.float32)
    texts = ["a", "a b", "a b c", "a b c d", "a b c d e"]
    whole = P.stream(fake_engine(texts), a, chunk_s=2.0)
    eng = fake_engine(texts)
    st = P.StreamState(chunk_s=2.0)
    for s in range(0, len(a), 3001):
        P.stream_push(eng, st, a[s:s + 3001])
    P.stream_finish(eng, st)
    assert [(u["samples"], u["prefix"], u["raw"]) for u in st.updates] == \
        [(u["samples"], u["prefix"], u["raw"]) for u in whole.updates]


def test_no_finish_update_on_exact_chunks():
    st = P.stream(fake_engine(["x"]), np.zeros(32000 * 2, np.float32), chunk_s=2.0)
    assert len(st.updates) == 2 and not st.updates[-1]["final"]


def test_parse():
    assert P.parse("  hello there ", "English") == ("English", "hello there")
    assert P.parse("language English<asr_text>hello", None) == ("English", "hello")
    assert P.parse("", None) == ("", "")
