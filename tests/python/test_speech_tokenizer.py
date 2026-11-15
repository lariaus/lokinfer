"""Phase 3 F2: the text layer (src/speech/tokenizer*.cpp, asr_text.cpp) against the reference (HF `tokenizers` via the
pinned Qwen3-ASR processor, transformers' transcription_only parsing). docs/impl-notes/phase3-plan.md."""
import random
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lokinfer import _lokinfer as C  # noqa: E402

S = C.speech
GOLDEN = ["s2", "s5", "s10", "s30", "s60", "s111", "s300", "s1200", "e_1s", "e_noise", "e_short", "e_silence", "e_tone",
          "e_window", "e_window1"]


@pytest.fixture(scope="module")
def ref():
    from models.qwen3_asr import reference as R
    try:
        proc = R.processor()
    except Exception as e:  # noqa: BLE001 - the HF snapshot is a local download
        pytest.skip(f"no Qwen3-ASR processor: {e}")
    return R, proc


@pytest.fixture(scope="module")
def tok(ref, tmp_path_factory):
    from huggingface_hub import hf_hub_download
    from lokinfer.speech import convert_tokenizer
    R, _ = ref
    src = hf_hub_download(R.HF_ID, "tokenizer.json", revision=R.HF_REV)
    out = convert_tokenizer(src, tmp_path_factory.mktemp("tok") / "qwen3asr.lktok")
    return S.Tokenizer.load(str(out))


def test_every_single_id_decodes_like_hf(ref, tok):
    _, proc = ref
    for skip in (True, False):
        for i in range(151936):  # the logits rows: ids past the vocabulary decode to ""
            assert tok.decode([i], skip) == proc.tokenizer.decode([i], skip_special_tokens=skip), (i, skip)


def test_random_id_runs_and_partial_utf8(ref, tok):
    _, proc = ref
    rng = random.Random(0)
    for _ in range(5000):
        ids = [rng.randrange(0, 151936) for _ in range(rng.randrange(1, 16))]
        assert tok.decode(ids) == proc.tokenizer.decode(ids, skip_special_tokens=True), ids


@pytest.mark.parametrize("raw", [b"ok", b"\xff", b"a\xc3", b"\xe2\x82", b"\xe2\x82\xac", b"\xf0\x9f\x98", b"\xed\xa0\x80",
                                 b"\xc0\xaf", b"\xf4\x90\x80\x80", b"x\x80\x80y", b"\xe0\x80\x80"])
def test_utf8_lossy_matches_maximal_subpart_replacement(raw):
    assert S.utf8_lossy(raw) == raw.decode("utf-8", errors="replace")


def test_stream_decode_equals_full_decode(ref, tok):
    R, _ = ref
    rng = random.Random(1)
    runs = [[rng.randrange(0, 151936) for _ in range(rng.randrange(1, 40))] for _ in range(500)]
    for case in GOLDEN:
        try:
            runs.append([int(t) for t in R.load_ref(case)["tokens"]])
        except Exception:  # noqa: BLE001 - golden data is a local capture
            pass
    for ids in runs:
        assert "".join(tok.decode_stream(ids)) == tok.decode(ids)


def test_golden_transcriptions(ref, tok):
    R, proc = ref
    seen = 0
    for case in GOLDEN:
        try:
            toks = [int(t) for t in R.load_ref(case)["tokens"]]
        except Exception:  # noqa: BLE001
            continue
        seen += 1
        want = proc.decode(np.array([toks]), return_format="transcription_only")[0]
        assert S.transcription_only(tok.decode(toks)) == want, case
    if not seen:
        pytest.skip("no golden token streams")


def test_transcription_only_and_repetition_fix(ref):
    from transformers.models.qwen3_asr.processing_qwen3_asr import _detect_and_fix_repetitions, _parse_single_output
    rng = random.Random(2)
    cases = ["", "   ", "plain text", "  language English<asr_text> hello  ", "language None<asr_text>",
             "x\nassistant\nlanguage English<asr_text>after", "ha" * 30, "a" * 21 + "b" * 20, "abc" * 25 + " end",
             "no no no " * 25, "tail " + "xy" * 40 + " and " + "z" * 50, "😀" * 30, "日本" * 25, "　 trimmed  ",
             "\x1cpy-space\x1f"]
    pieces = ["a", "b", "ab", " ", "the ", "日", "😀", "-", "\n", "x"]
    cases += ["".join(rng.choice(pieces) * rng.randrange(1, 45) for _ in range(rng.randrange(1, 6))) for _ in range(400)]
    for t in cases:
        assert S.fix_repetitions(t) == _detect_and_fix_repetitions(t), t
        assert S.transcription_only(t) == _parse_single_output(t)["transcription"], t


HARD = ["Hello world", "I'm here. You've got it, they'll go; we'd see", "it's IT'S It'S 'ſ 'Ss", "  lead  and   trail   ",
        "a\n\nb\r\n c \n", "tab\there", "123 4567 89.5", "émigré café naïve", "é composed?", "日本語のテキスト",
        "😀🎉 emoji", "x  y", " nbsp　ideographic", "many\n\n\n\nnewlines   \n", "<|im_start|>system\nhi<|im_end|>",
        "<asr_text>text", "'s alone", "don't", "O'Neil's", "٣٤ arabic ١٢", "𝔘𝔫𝔦𝔠𝔬𝔡𝔢", "ǅ title", "Ⅻ roman",
        "a​b zero width", "", " ", "\n", "  \n  x", "end with space ", "...!!!", "'ll've're"]


def test_encode_hard_cases(ref, tok):
    _, proc = ref
    for s in HARD:
        assert tok.encode(s) == proc.tokenizer.encode(s, add_special_tokens=False), repr(s)


def test_encode_fuzz(ref, tok):
    _, proc = ref
    # code points <= Unicode 9.0 (see docs/todo-lower-priority.md L3 for later additions), incl. combining marks
    alph = [chr(c) for c in list(range(32, 127)) + [9, 10, 13, 0xA0, 0x2000, 0x3000, 0x85, 0x17F, 0x2028] +
            list(range(0xC0, 0x180)) + list(range(0x300, 0x370)) + list(range(0x4E00, 0x4E40)) + list(range(0x660, 0x66A)) +
            [0x1F600, 0x1F389, 0x200B]]
    rng = random.Random(3)
    for _ in range(4000):
        s = "".join(rng.choice(alph) for _ in range(rng.randrange(1, 48)))
        assert tok.encode(s) == proc.tokenizer.encode(s, add_special_tokens=False), repr(s)


def test_context_prompt_prefix(ref, tok):
    # the context (hotwords) system prompt: our encode of the rendered prefix = the processor's ids
    R, proc = ref
    audio = np.zeros(16000, np.float32)
    for ctx in ["Kubernetes, kubectl, etcd", "  names: Ngozi Okonjo-Iweala\n", "café menu"]:
        ids = proc.apply_transcription_request(audio=audio, language="English", prompt=ctx)["input_ids"][0].tolist()
        start = ids.index(151669) + 1  # after <|audio_start|>
        prefix = tok.encode(f"<|im_start|>system\n{ctx}<|im_end|>\n<|im_start|>user\n<|audio_start|>")
        assert ids[:start] == prefix, ctx
