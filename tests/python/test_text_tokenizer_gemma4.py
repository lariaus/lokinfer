"""Gemma 4 tokenizer (SentencePiece-style BPE: byte_fallback, " " -> U+2581, no pre-split) vs Hugging Face
(docs/impl-notes/gemma4-31b-e2e-plan.md G31E.2; details doc "The Tokenizer").

Default tier: the committed goldens (tests/data/text/gemma4/*.json: seed strings in both special-token modes, every
template / greedy prompt), a seeded 200-strings-per-generator fuzz against HF `tokenizers` (encode, and decode of the
result), repetitive inputs in linear-ish time; slow: 4,000 per generator. The Python and C++ converters write
byte-identical .lktok files.
"""
import json
import os
import random
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tests" / "data" / "text" / "gemma4"
GEMMA = ("google/gemma-4-31B-it", "842da3794eaa0b77d5f08bae87a17459d91ff475")


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from huggingface_hub import hf_hub_download
    try:
        tj = hf_hub_download(GEMMA[0], "tokenizer.json", revision=GEMMA[1])
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"Gemma 4 tokenizer not in the HF cache: {e}")
    from lokinfer.text import convert_tokenizer
    out = tmp_path_factory.mktemp("tok") / "gemma4.lktok"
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


GEMMA_26B = ("google/gemma-4-26B-A4B-it", "4d7ae4984b7db7de8f8457170b3f1a419ee76d52")


def test_26b_ships_the_same_tokenizer_files(files):
    """G26E.2: the 26B-A4B's tokenizer.json / tokenizer_config.json / chat template / generation_config are the 31B's
    bytes, so every Gemma 4 tokenizer and template golden here covers it too."""
    import hashlib
    from huggingface_hub import hf_hub_download
    for n in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
        try:
            a = hf_hub_download(GEMMA_26B[0], n, revision=GEMMA_26B[1])
        except Exception as e:  # noqa: BLE001
            pytest.skip(f"Gemma 4 26B-A4B files not in the HF cache: {e}")
        b = hf_hub_download(GEMMA[0], n, revision=GEMMA[1])
        assert hashlib.sha256(Path(a).read_bytes()).digest() == hashlib.sha256(Path(b).read_bytes()).digest(), n


def test_converters_identical(files):
    from lokinfer import _lokinfer as C
    assert bytes(C.text.convert_tokenizer_json(files[0])) == Path(files[1]).read_bytes()


def test_flags(tok, hf):
    assert tok.flags == 0b10000  # SPM BPE only
    assert len(tok) == 262144 and tok.is_special(106) and tok.id_of("<turn|>") == 106 and tok.id_of("<bos>") == 2
    assert tok.id_of(" ") == hf.token_to_id("\u2581")  # rows are stored decoded: U+2581 -> " "
    assert not tok.is_added(hf.token_to_id("<0x41>"))  # a byte-fallback row is not an added token


def test_seed_goldens(tok):
    g = json.loads((DATA / "tokenizer.json").read_text())
    for c in g["cases"]:
        assert tok.encode(c["text"], c["parse_special"]) == c["ids"], (c["text"], c["parse_special"])
        assert tok.decode(c["ids"], False) == c["decoded"], c["text"]
        assert tok.decode(c["ids"], True) == c["decoded_skip"], c["text"]
        assert "".join(tok.decode_stream(c["ids"], False)) == c["decoded"], c["text"]


def test_prompt_goldens(tok):
    for c in json.loads((DATA / "template_31b.json").read_text())["cases"]:
        assert tok.encode(c["text"]) == c["ids"], c["name"]
    for c in json.loads((DATA / "greedy_31b.json").read_text())["cases"]:
        assert tok.encode(c["rendered"]) == c["prompt_ids"]
        assert tok.decode(c["gen_ids"]) == c["gen_text"]


def _generators(tok, rng):
    vocab = [s for s in (tok.decode([i], False) for i in range(256, 262144, 11)) if s and "�" not in s]
    added = ["<pad>", "<eos>", "<bos>", "<unk>", "<mask>", "<|tool>", "<tool|>", "<|tool_call>", "<tool_call|>",
             "<|tool_response>", "<tool_response|>", '<|"|>', "<|think|>", "<|channel>", "<channel|>", "<|turn>",
             "<turn|>", "<|image>", "<|audio>", "<|image|>", "<|audio|>", "<image|>", "<audio|>", "<|video|>"]
    ws = [" ", "  ", "\n", "\n\n", "\t", "\r\n", " ", "　", " ", "\u0085", "▁", "▁▁"]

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
        "ascii_ws": lambda: "".join(rng.choice("ab 1'\n\t.,!?-_\"▁") for _ in range(rng.randint(1, 40))),
        "digits": lambda: "".join(rng.choice("0123456789 ,.٣४") for _ in range(rng.randint(1, 30))),
        "added": lambda: "".join(rng.choice([rng.choice(added), rng.choice(vocab), rng.choice(ws)])
                                 for _ in range(rng.randint(1, 8))),
        "paragraph": lambda: " ".join(rng.choice(vocab).strip() for _ in range(rng.randint(20, 120))),
    }


def _fuzz(tok, hf, n):
    rng = random.Random(20261219)
    bad = []
    for name, gen in _generators(tok, rng).items():
        for _ in range(n):
            s = gen()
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


def test_fuzz_vs_hf(tok, hf):
    _fuzz(tok, hf, 200)


@pytest.mark.slow
def test_fuzz_vs_hf_large(tok, hf):
    _fuzz(tok, hf, 4000)


def test_repetitive_inputs_linear(tok, hf):
    import time
    for s in ("a" * 100000, "\n" * 50000, " " * 50000, "1" * 30000, "ab" * 40000, "▁" * 20000, "🦙" * 20000):
        t0 = time.perf_counter()
        ids = tok.encode(s)
        assert time.perf_counter() - t0 < 1.0, "catastrophic-repetition input must encode in linear-ish time"
        assert ids == hf.encode(s, add_special_tokens=False).ids


def test_byte_fallback_stream(tok):
    ids = tok.encode("x \U000e0041 y")  # a character without a row: 4 byte-fallback ids, streamed without U+FFFD
    assert len(ids) >= 6
    pieces = tok.decode_stream(ids, False)
    assert "".join(pieces) == "x \U000e0041 y" and "�" not in "".join(pieces)
