"""Mistral 5 Nano tokenizer (byte-level BPE from the GGUF's tokenizer.ggml.* metadata, the tekken-num3 pre-tokenizer:
case-split words, digits in right-aligned groups of 3, ignore_merges) vs llama.cpp (docs/todo.md MN5.16).

Default tier: the committed goldens (tests/data/text/mn5/tokenizer.json: llama-tokenize -f --no-escape on the GGUF
vocabulary, BOS stripped) and, when llama.cpp's llama-tokenize is built, a seeded 200-string fuzz against it. Skips
when the MN5 GGUF is not on disk.
"""
import ast
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tests" / "data" / "text" / "mn5"
BIN = Path(os.environ.get("LOKINFER_MN5_LLAMACPP_BIN",
                          Path.home() / "i" / "lokinfer-baselines" / "llama.cpp-mn5" / "build" / "bin")) / "llama-tokenize"


@pytest.fixture(scope="module")
def gguf_path():
    sys.path.insert(0, str(ROOT))
    from models.mn5 import reference_gguf as R
    try:
        p = R.path()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"MN5 GGUF not on disk: {e}")
    if not os.path.exists(p):
        pytest.skip("MN5 GGUF not on disk")
    return p


@pytest.fixture(scope="module")
def tok(gguf_path, tmp_path_factory):
    from lokinfer import _lokinfer as C
    from lokinfer.text import convert_tokenizer_gguf
    from models.llama3 import gguf
    out = tmp_path_factory.mktemp("tok") / "mn5.lktok"
    convert_tokenizer_gguf(gguf.read(gguf_path).meta, out)
    return C.text.Tokenizer.load(str(out))


def test_flags(tok):
    assert tok.flags == 0b1001010  # split marker + ignore_merges + tekken-num3
    assert len(tok) == 262144
    assert tok.id_of("[INST]") is not None and tok.is_special(tok.id_of("[INST]"))
    assert tok.is_special(1) and tok.is_special(2)  # <s>, </s>


def test_goldens(tok):
    g = json.loads((DATA / "tokenizer.json").read_text())
    bad = [(c["text"], list(tok.encode(c["text"])), c["ids"]) for c in g["cases"] if list(tok.encode(c["text"])) != c["ids"]]
    assert not bad, f"{len(bad)} / {len(g['cases'])} differ, first: {bad[0]}"


def test_fuzz_vs_llamacpp(tok, gguf_path, tmp_path):
    if not BIN.exists():
        pytest.skip("llama.cpp llama-tokenize not built")
    chars = list("aAbBzZ 0123456789\n\r\t.,;:!?'\"/\\-_()[]{}<>@#$%^&*+=~`|") + \
        ["é", "É", "ß", "ǅ", "ʰ", "日", "語", "\u0301", "😀", "٣", "①", "\u00a0", "Ω", "ω"]
    rng = random.Random(2)
    f = tmp_path / "in.txt"
    bad = []
    for _ in range(200):
        s = "".join(rng.choice(chars) for _ in range(rng.randint(1, 48)))
        f.write_text(s, encoding="utf-8", newline="")
        r = subprocess.run([str(BIN), "-m", gguf_path, "-f", str(f), "--ids", "--log-disable", "--no-escape"],
                           capture_output=True, text=True)
        ref = ast.literal_eval(r.stdout.strip().splitlines()[-1])
        ref = ref[1:] if ref and ref[0] == 1 else ref
        if list(tok.encode(s)) != ref:
            bad.append((s, list(tok.encode(s)), ref))
    assert not bad, f"{len(bad)} / 200 differ, first: {bad[0]}"
