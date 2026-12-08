"""S3: the text pipeline's output post-processor "qwen3_asr" (src/text/postprocess.cpp) vs transformers' Qwen3-ASR
parser (processing_qwen3_asr._parse_single_output; forced language: strip + _detect_and_fix_repetitions, as qwen-asr's
parse_asr_output and models/qwen3_asr/pipeline_reference.parse). No model needed."""
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lokinfer import _lokinfer as C  # noqa: E402

P = pytest.importorskip("transformers.models.qwen3_asr.processing_qwen3_asr")

CASES = [
    "", "   ", "language English<asr_text>Hello there.", "language None<asr_text>", "language none<asr_text> x ",
    "LANGUAGE French<asr_text>Bonjour", "\n\nlanguage German\n<asr_text>Hallo", "Chinese<asr_text>你好",
    "language <asr_text>empty lang", "no marker at all  ", "assistant\nlanguage English<asr_text>after role",
    "language English<asr_text>" + "ha" * 40, "language English<asr_text>" + "a" * 50 + " end",
    "language English<asr_text>one<asr_text>two", "  language Japanese<asr_text>  こんにちは  \n",
    "language English\nsecond line<asr_text>text", "　language English<asr_text>　wide space　",
]


def _hf(text):
    o = P._parse_single_output(text)
    return o["transcription"], o["language"] or ""


@pytest.mark.parametrize("text", CASES)
def test_detected_language_matches_hf(text):
    assert tuple(C.text.post_process("qwen3_asr", "", text)) == _hf(text)


@pytest.mark.parametrize("text", [c.split("<asr_text>", 1)[-1] for c in CASES])
def test_forced_language_matches_reference(text):
    got = C.text.post_process("qwen3_asr", "language English<asr_text>", text)
    want = P._detect_and_fix_repetitions(text.strip()) if text.strip() else ""  # pipeline_reference.parse (forced)
    assert tuple(got) == (want, "English")


def test_fuzz_against_hf():
    rng = random.Random(5)
    alphabet = ["a", "b", " ", "\n", "language ", "English", "<asr_text>", "ab", "é", "你", "assistant\n", "None"]
    for _ in range(3000):
        s = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))
        if rng.random() < 0.2:
            s += rng.choice(["x", "xy", "abc"]) * rng.randint(15, 45)
        assert tuple(C.text.post_process("qwen3_asr", "", s)) == _hf(s), repr(s)


def test_unknown_name_fails():
    with pytest.raises(RuntimeError, match="unknown post_process"):
        C.text.post_process("nope", "", "x")
