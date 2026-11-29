"""Text-layer tokenizer vs Hugging Face (docs/impl-notes/llama3-e2e-plan.md L2; details doc "The Tokenizer" tests).

Default tier: the committed goldens (tests/data/text/llama3/*.json: seed strings in both special-token modes, every
template / greedy prompt) and a seeded 200-strings-per-generator fuzz against HF `tokenizers`; slow: 4,000 per
generator. Also: the Python and C++ converters write byte-identical .lktok files.
"""
import json
import os
import random
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tests" / "data" / "text" / "llama3"
LLAMA = ("meta-llama/Llama-3.2-1B-Instruct", "9213176726f574b556790deb65791e0c5aa438b6")


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from huggingface_hub import hf_hub_download
    try:
        tj = hf_hub_download(LLAMA[0], "tokenizer.json", revision=LLAMA[1])
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"Llama 3 tokenizer not in the HF cache: {e}")
    from lokinfer.text import convert_tokenizer
    out = tmp_path_factory.mktemp("tok") / "llama3.lktok"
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


def test_flags(tok):
    assert tok.flags == 0b1110  # Qwen2-family split, \p{N}{1,3}, ignore_merges, no NFC
    assert len(tok) == 128256 and tok.is_special(128009) and tok.id_of("<|eot_id|>") == 128009


def test_seed_goldens(tok):
    g = json.loads((DATA / "tokenizer.json").read_text())
    for c in g["cases"]:
        assert tok.encode(c["text"], c["parse_special"]) == c["ids"], (c["text"], c["parse_special"])
        assert tok.decode(c["ids"], False) == c["decoded"]
        assert tok.decode(c["ids"], True) == c["decoded_skip"]
        assert "".join(tok.decode_stream(c["ids"], False)) == c["decoded"]


@pytest.mark.parametrize("size", ["1b", "8b"])
def test_prompt_goldens(tok, size):
    for c in json.loads((DATA / f"template_{size}.json").read_text())["cases"]:
        assert tok.encode(c["text"]) == c["ids"], c["name"]
    for c in json.loads((DATA / f"greedy_{size}.json").read_text())["cases"]:
        assert tok.encode(c["rendered"]) == c["prompt_ids"]
        assert tok.decode(c["gen_ids"]) == c["gen_text"]


def _generators(tok, rng):
    vocab = [s for s in (tok.decode([i], False) for i in range(0, 128000, 7)) if "�" not in s]
    added = [tok.decode([i], False) for i in range(128000, 128256)]
    ws = [" ", "  ", "\n", "\n\n", "\t", "\r\n", " ", "　", " ", "\u0085"]

    def uni(n):
        out = []
        for _ in range(n):
            r = rng.random()
            cp = (rng.randint(0x20, 0x7E) if r < 0.5 else rng.randint(0xA0, 0x2FFF) if r < 0.8
                  else rng.randint(0x3000, 0xD7FF) if r < 0.95 else rng.randint(0x10000, 0x10FFFF))
            out.append(chr(cp))
        return "".join(out)
    return {
        "vocab_words": lambda: "".join(rng.choice(vocab) for _ in range(rng.randint(1, 12))),
        "vocab_ws": lambda: "".join(rng.choice(vocab) + rng.choice(ws + [""] * 5) for _ in range(rng.randint(1, 10))),
        "unicodes": lambda: uni(rng.randint(1, 40)),
        "ascii_ws": lambda: "".join(rng.choice("ab 1'\n\t.,!?-_\"") for _ in range(rng.randint(1, 40))),
        "digits": lambda: "".join(rng.choice("0123456789 ,.٣४") for _ in range(rng.randint(1, 30))),
        "added": lambda: "".join(rng.choice([rng.choice(added), rng.choice(vocab), rng.choice(ws)])
                                 for _ in range(rng.randint(1, 8))),
        "apostrophe": lambda: "".join(rng.choice(["'s", "'T", "'re", "'VE", "'m", "'Ll", "'d", "'", "ſ", "x", " "])
                                      for _ in range(rng.randint(1, 12))),
    }


def _fuzz(tok, hf, n):
    rng = random.Random(20261129)
    bad = []
    for name, gen in _generators(tok, rng).items():
        for _ in range(n):
            s = gen()
            want = hf.encode(s, add_special_tokens=False).ids
            if tok.encode(s, True) != want:
                bad.append((name, True, s))
            hf.encode_special_tokens = True
            want_plain = hf.encode(s, add_special_tokens=False).ids
            hf.encode_special_tokens = False
            if tok.encode(s, False) != want_plain:
                bad.append((name, False, s))
    assert not bad, f"{len(bad)} mismatches, first: {bad[:3]}"


def test_fuzz_vs_hf(tok, hf):
    _fuzz(tok, hf, 200)


@pytest.mark.slow
def test_fuzz_vs_hf_large(tok, hf):
    _fuzz(tok, hf, 4000)


def test_repetitive_inputs_linear(tok, hf):
    import time
    for s in ("a" * 100000, "\n" * 50000, " " * 50000, "1" * 30000, "ab" * 40000):
        t0 = time.perf_counter()
        ids = tok.encode(s)
        assert time.perf_counter() - t0 < 1.0, "catastrophic-repetition input must encode in linear-ish time"
        assert ids == hf.encode(s, add_special_tokens=False).ids


def test_stream_partial_tail(tok):
    ids = tok.encode("ok 🙂")  # the emoji is two tokens: a stream cut after the first must not emit U+FFFD mid-way
    pieces = tok.decode_stream(ids[:-1], False, False)
    assert "�" not in "".join(pieces)
    assert "".join(tok.decode_stream(ids[:-1], False, True)) == tok.decode(ids[:-1], False)
