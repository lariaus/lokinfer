"""Qwen3.8 tokenizer (byte-level BPE, NFC, the Qwen3.5 split regex: combining marks join letter runs) vs Hugging Face
(docs/impl-notes/qwen38-27b-e2e-plan.md Q38E.2; details doc "The Tokenizer").

Default tier: the committed goldens (tests/data/text/qwen38/*.json), a seeded 200-strings-per-generator fuzz against HF
`tokenizers` (encode, and decode of the result; mark-heavy generators), repetitive inputs in linear-ish time; slow:
4,000 per generator. The Python and C++ converters write byte-identical .lktok files.
"""
import json
import os
import random
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tests" / "data" / "text" / "qwen38"


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import sys
    sys.path.insert(0, str(ROOT))
    try:
        from models.qwen38 import files as F
        tj = os.path.join(F.snapshot(), "tokenizer.json")
        assert os.path.exists(tj)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"Qwen3.8 tokenizer not in the HF cache: {e}")
    from lokinfer.text import convert_tokenizer
    out = tmp_path_factory.mktemp("tok") / "qwen38.lktok"
    convert_tokenizer(tj, out)
    return tj, out


@pytest.fixture(scope="module")
def tok(files):
    from lokinfer import _lokinfer as C
    return C.text.Tokenizer.load(str(files[1]))


@pytest.fixture(scope="module")
def hf(files):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(files[0])


def test_converters_identical(files):
    from lokinfer import _lokinfer as C
    assert bytes(C.text.convert_tokenizer_json(files[0])) == Path(files[1]).read_bytes()


def test_flags(tok, hf):
    assert tok.flags == 0b100011  # NFC + Qwen2-family split + marks
    assert len(tok) >= 248077 and tok.id_of("<|im_end|>") == 248046 and tok.is_special(248046)
    assert tok.id_of("<think>") == hf.token_to_id("<think>")


def test_seed_goldens(tok):
    g = json.loads((DATA / "tokenizer.json").read_text())
    for c in g["cases"]:
        assert tok.encode(c["text"], c["parse_special"]) == c["ids"], (c["text"], c["parse_special"])
        assert tok.decode(c["ids"], False) == c["decoded"], c["text"]
        assert tok.decode(c["ids"], True) == c["decoded_skip"], c["text"]
        assert "".join(tok.decode_stream(c["ids"], False)) == c["decoded"], c["text"]


def test_prompt_goldens(tok):
    for c in json.loads((DATA / "template_27b.json").read_text())["cases"]:
        assert tok.encode(c["text"]) == c["ids"], c["name"]
    for c in json.loads((DATA / "greedy_27b.json").read_text())["cases"]:
        assert tok.encode(c["rendered"]) == c["prompt_ids"]
        assert tok.decode(c["gen_ids"]) == c["gen_text"]


def _generators(tok, hf, rng):
    n = hf.get_vocab_size()
    vocab = [s for s in (tok.decode([i], False) for i in range(0, 248000, 7)) if s and "�" not in s]
    added = [hf.id_to_token(i) for i in range(248044, n) if hf.id_to_token(i)]
    ws = [" ", "  ", "\n", "\n\n", "\t", "\r\n", "\u00a0", "\u3000", "\u2009", "\u0085"]
    marks = ["\u0301", "\u0308", "\u0327", "\u094d", "\u093f", "\u0e31", "\u05b7", "\u20dd", "\ufe0f", "\u0652"]

    def uni(k):
        # code points assigned in the Unicode version of src/text/unicode_tables.inc (Python's unicodedata, 16.0):
        # HF's regex engine knows newer assignments (U+1ADA is a combining mark there), a documented limitation of the
        # hand-coded split (details doc "The Tokenizer"; 3 of 4,000 random strings hit one, 2026-12-19)
        import unicodedata
        out = []
        while len(out) < k:
            r = rng.random()
            cp = (rng.randint(0x20, 0x7E) if r < 0.5 else rng.randint(0xA0, 0x2FFF) if r < 0.8
                  else rng.randint(0x3000, 0xD7FF) if r < 0.95 else rng.randint(0x10000, 0x10FFFF))
            if unicodedata.category(chr(cp)) != "Cn":
                out.append(chr(cp))
        return "".join(out)
    return {
        "vocab_words": lambda: "".join(rng.choice(vocab) for _ in range(rng.randint(1, 12))),
        "vocab_ws": lambda: "".join(rng.choice(vocab) + rng.choice(ws + [""] * 5) for _ in range(rng.randint(1, 10))),
        "unicodes": lambda: uni(rng.randint(1, 40)),
        "marks": lambda: "".join(rng.choice([rng.choice(marks), rng.choice("ae !'1\n"), rng.choice(vocab),
                                             rng.choice(ws)]) for _ in range(rng.randint(1, 20))),
        "ascii_ws": lambda: "".join(rng.choice("ab 1'\n\t.,!?-_\"") for _ in range(rng.randint(1, 40))),
        "digits": lambda: "".join(rng.choice("0123456789 ,.٣४") for _ in range(rng.randint(1, 30))),
        "added": lambda: "".join(rng.choice([rng.choice(added), rng.choice(vocab), rng.choice(ws)])
                                 for _ in range(rng.randint(1, 8))),
        "paragraph": lambda: " ".join(rng.choice(vocab).strip() for _ in range(rng.randint(20, 120))),
    }


def _fuzz(tok, hf, n):
    rng = random.Random(20261219)
    bad = []
    import unicodedata
    skipped = 0
    for name, gen in _generators(tok, hf, rng).items():
        for _ in range(n):
            s = gen()
            # HF's NFC tables and Unicode 16 (ours, Python's) disagree on a few mark orders (U+089F U+1ABF): skip
            if hf.normalizer.normalize_str(s) != unicodedata.normalize("NFC", s):
                skipped += 1
                continue
            want = hf.encode(s, add_special_tokens=False).ids
            got = tok.encode(s, True)
            if got != want:
                bad.append((name, True, s))
            elif tok.decode(got, False) != hf.decode(want, skip_special_tokens=False):
                bad.append((name, "decode", s))
            hf.encode_special_tokens = True
            want_plain = hf.encode(s, add_special_tokens=False).ids
            hf.encode_special_tokens = False
            if tok.encode(s, False) != want_plain:
                bad.append((name, False, s))
    assert not bad, f"{len(bad)} mismatches, first: {bad[:3]}"
    assert skipped <= n // 100, f"{skipped} strings where HF's NFC differs from Unicode 16"


def test_fuzz_vs_hf(tok, hf):
    _fuzz(tok, hf, 200)


@pytest.mark.slow
def test_fuzz_vs_hf_large(tok, hf):
    _fuzz(tok, hf, 4000)


def test_repetitive_inputs_linear(tok, hf):
    import time
    for s in ("a" * 100000, "\n" * 50000, " " * 50000, "1" * 30000, "ab" * 40000, "e\u0301" * 20000, "🦙" * 20000):
        t0 = time.perf_counter()
        ids = tok.encode(s)
        assert time.perf_counter() - t0 < 1.0, "catastrophic-repetition input must encode in linear-ish time"
        assert ids == hf.encode(s, add_special_tokens=False).ids


def test_hangul_lv_plus_trailing_jamo_composes(tok, hf):
    """NFC composes a precomposed LV syllable + a trailing jamo (CoreFoundation alone does not)."""
    for w in ("\ucd24\u11b1", "x\uac00\u11a8y", "\uac00\u11c2\u11a8", "\u1100\u1161\u11a8"):
        assert tok.encode(w) == hf.encode(w, add_special_tokens=False).ids, [hex(ord(c)) for c in w]


def test_marks_join_letter_runs(tok, hf):
    """The split difference from Qwen2: a combining mark stays in the word (NFC leaves no precomposed form here)."""
    for s in ("x\u20dd y", "\u0915\u094d\u0937\u093f", "a!\u0301b", "\u0301", " \u0301\u0301x", "...\u0301"):
        assert tok.encode(s) == hf.encode(s, add_special_tokens=False).ids, repr(s)
