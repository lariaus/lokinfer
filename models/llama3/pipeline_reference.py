"""Llama 3 E2E text pipeline reference (docs/impl-notes/llama3-e2e-plan.md L1): HF `tokenizers` / `transformers` at the
pinned revisions, the chat template rendered with a pinned date, and the text-level goldens the C++ pipeline is tested
against. Does not import lokinfer.

    .venv/bin/python -m models.llama3.pipeline_reference            # writes tests/data/text/llama3/*.json

Goldens (each file carries a manifest: repo, revision, file sha256s, library versions, date):
  tokenizer.json   text -> ids (special-token parsing on and off) for the seed strings below; one tokenizer for every
                   Llama 3.x size (tokenizer.json is byte-identical between 3.1-8B and 3.2-1B: checked here)
  template_<size>.json   conversations x options -> rendered text + ids (add_special_tokens=False)
  greedy_<size>.json     the forward-pass goldens' cases (~/.cache/lokinfer/llama3/ref/<size>_<case>.npz) at the text
                   level: messages, the date their prompt was rendered with, rendered text, prompt ids, torch f16 greedy
                   ids + text. The near-tie data (f64 argmax + top-2 gap per decode row) stays in the .npz.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "tests" / "data" / "text" / "llama3"
REF = Path.home() / ".cache" / "lokinfer" / "llama3" / "ref"

MODELS = {  # the forward-pass port's pins (models/llama3/reference.py)
    "8b": ("meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659"),
    "1b": ("meta-llama/Llama-3.2-1B-Instruct", "9213176726f574b556790deb65791e0c5aa438b6"),
}
# The dates the forward-pass goldens' prompts were rendered with (decoded from their ids, 2026-11-29): 3.2's template
# calls strftime_now (the day the goldens were made); 3.1's falls back to its fixed date.
GOLDEN_DATES = {"1b": "15 Nov 2026", "8b": "26 Jul 2024"}
FIXED_DATE = "26 Jul 2024"  # tests and benchmarks (details doc "Date pinning")
EOS = (128001, 128008, 128009)

# Seed strings: llama.cpp's CHK_TXT (convert_hf_to_gguf_update.py, the string whose ids pick the pre-tokenizer) split
# into its parts, plus the details doc's additions (Tokenizer "Tests", testing section "Seed strings").
SEEDS = [
    "", " ", "  ", "\t", "\n", "\n\n", "\n\n\n", "\t\n", "Hello world", " Hello world", "Hello World", "HELLO WORLD",
    " this is 🦙.cpp", "w048 7tuijk dsdfhu", "нещо на Български", "កាន់តែពិសេសអាចខលចេញ", "🚀 (normal) 😶‍🌫️ (multiple emojis concatenated) ✅ (only emoji that has its own token)",
    "Hello", " Hello", "  Hello", "   Hello", "    Hello", "    Hello\n    Hello", " (", "\n =", "' era",
    "Hello, y'all! How are you 😁 ?我想在apple工作1314151天～", "!!!!!!", "3", "33", "333", "3333", "33333", "333333",
    "3333333", "33333333", "333333333", "3.3", "3..3", "3...3", "------======= нещо на Български ''''''```````\"\"\"\"......!!!!!!??????",
    "I've been 'told he's there, 'RE you sure? 'M not sure I'll make it, 'D you like some tea? We'Ve a'lL",
    "don't", "DON'T", "'ſ", "12345", "CamelCase", "a/b\n", "  hello", "\n\n  x", "a  \n", "a \n\nb", "x   ",
    "a\r\nb", "a b", "a b", "﻿bom", "nul\u0000inside", "é", "é", "नमस्ते दुनिया", "สวัสดีครับ",
    "မင်္ဂလာပါ", "𝕳𝖊𝖑𝖑𝖔 𠜎", "def f(x):\n\treturn {\"a\": [1, 2.5, None]}\n", "<|begin_of_text|>hi", "Hello <|eot_id|> there",
    "<|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>", "<|eot_id", "<|reserved_special_token_5|>", "<s>a",
    "a </s> b", " " * 40 + "x", "\n" * 30, "a" * 300, "我很感谢你的热情", "こんにちは！私の名前はAI", "🇫🇷👍🏽👨‍👩‍👧",
    "a ,b", "3 3", "Pneumonoultramicroscopicsilicovolcanoconiosis", " pipeline", " pipe" + "line",
]

# Template matrix: conversations x options (details doc "Testing templates against HF").
CONVS = {
    "one_turn": [{"role": "user", "content": "Hi"}],
    "system": [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "Hi"}],
    "two_turns": [{"role": "user", "content": "What is 2+2?"}, {"role": "assistant", "content": "2+2 = 4."},
                  {"role": "user", "content": "And 3+3?"}],
    "five_turns": [{"role": "system", "content": "Be brief."}] + [
        m for i in range(4) for m in ({"role": "user", "content": f"Question {i}: name a colour."},
                                      {"role": "assistant", "content": f"Colour {i}: blue."})] + [
        {"role": "user", "content": "And one more?"}],
    "whitespace": [{"role": "user", "content": "  padded  \n\n"}],
    "empty": [{"role": "user", "content": ""}],
    "unicode": [{"role": "user", "content": "नमस्ते 🦙 我很感谢 é"}],
    "quotes_specials": [{"role": "user", "content": "Quote: <|eot_id|> and <|begin_of_text|> end."}],
    "assistant_last": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}],
    "system_not_first": [{"role": "user", "content": "Hi"}, {"role": "system", "content": "Late system."},
                         {"role": "user", "content": "Again"}],
}


def tokenizer(size: str):
    from transformers import AutoTokenizer
    hf_id, rev = MODELS[size]
    return AutoTokenizer.from_pretrained(hf_id, revision=rev, clean_up_tokenization_spaces=False)


def model_file(size: str, name: str) -> str:
    from huggingface_hub import hf_hub_download
    hf_id, rev = MODELS[size]
    return hf_hub_download(hf_id, name, revision=rev)


def render(size: str, messages, date: str = FIXED_DATE, add_generation_prompt: bool = True, **kwargs) -> str:
    """The rendered prompt text (HF apply_chat_template, tokenize=False) with the date pinned (date_string)."""
    return tokenizer(size).apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt,
                                               date_string=date, **kwargs)


def encode(size: str, text: str, parse_special: bool = True) -> list[int]:
    """Rendered text -> ids, without the post-processor's BOS (the template already starts with it).
    parse_special=False: added-token strings are plain text (HF split_special_tokens=True)."""
    t = tokenizer(size)
    if parse_special:
        return list(t(text, add_special_tokens=False)["input_ids"])
    return list(t(text, add_special_tokens=False, split_special_tokens=True)["input_ids"])


def sanitized_ids(size: str, messages, date: str, add_generation_prompt: bool) -> list[int]:
    """Chat-mode ids: control-token strings inside message content stay plain text (transformers 5.x
    sanitize_control_tokens=True; details doc "Special-token injection policy")."""
    ids = tokenizer(size).apply_chat_template(messages, tokenize=True, add_generation_prompt=add_generation_prompt,
                                              date_string=date, sanitize_control_tokens=True)
    if isinstance(ids, dict) or hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    return [int(x) for x in ids]


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def manifest(size: str, **extra) -> dict:
    import tokenizers
    import transformers
    hf_id, rev = MODELS[size]
    return {"repo": hf_id, "revision": rev,
            "tokenizer_json_sha256": sha256(model_file(size, "tokenizer.json")),
            "tokenizer_config_sha256": sha256(model_file(size, "tokenizer_config.json")),
            "generation_config_sha256": sha256(model_file(size, "generation_config.json")),
            "transformers": transformers.__version__, "tokenizers": tokenizers.__version__,
            "script": "models/llama3/pipeline_reference.py", **extra}


def tokenizer_golden() -> dict:
    a, b = sha256(model_file("1b", "tokenizer.json")), sha256(model_file("8b", "tokenizer.json"))
    assert a == b, "Llama 3.1-8B and 3.2-1B tokenizer.json differ: goldens must become per size"
    t = tokenizer("1b")
    cases = []
    for s in SEEDS:
        for ps in (True, False):
            ids = encode("1b", s, ps)
            cases.append({"text": s, "parse_special": ps, "ids": ids,
                          "decoded": t.decode(ids, skip_special_tokens=False),
                          "decoded_skip": t.decode(ids, skip_special_tokens=True)})
    return {"manifest": manifest("1b", sizes=["1b", "8b"]), "cases": cases}


def template_golden(size: str) -> dict:
    cases = []
    for name, msgs in CONVS.items():
        for agp in (True, False):
            if name == "assistant_last" and agp:
                continue
            text = render(size, msgs, FIXED_DATE, add_generation_prompt=agp)
            cases.append({"name": name, "messages": msgs, "add_generation_prompt": agp, "date": FIXED_DATE,
                          "text": text, "ids": encode(size, text, True),
                          "ids_sanitized": sanitized_ids(size, msgs, FIXED_DATE, agp)})
    return {"manifest": manifest(size, date=FIXED_DATE), "cases": cases}


def greedy_golden(size: str) -> dict:
    import numpy as np
    t = tokenizer(size)
    out = []
    for case in ("short", "medium", "long", "xlong"):
        p = REF / f"{size}_{case}.npz"
        if not p.exists():
            continue
        d = np.load(p)
        prompt = [int(x) for x in d["prompt"]]
        text = t.decode(prompt, skip_special_tokens=False)
        user = text.split("<|start_header_id|>user<|end_header_id|>\n\n", 1)[1].rsplit("<|eot_id|>", 1)[0]
        msgs = [{"role": "user", "content": user}]
        rendered = render(size, msgs, GOLDEN_DATES[size])
        assert rendered == text and encode(size, rendered) == prompt, f"{size} {case}: re-render differs from the golden"
        gen = [int(x) for x in d["tokens"]]
        out.append({"case": case, "messages": msgs, "date": GOLDEN_DATES[size], "rendered": rendered,
                    "prompt_ids": prompt, "gen_ids": gen, "gen_text": t.decode(gen, skip_special_tokens=True),
                    "min_gap_f64": float(d["g_true_margin"].min()), "npz": f"~/.cache/lokinfer/llama3/ref/{p.name}"})
    return {"manifest": manifest(size, date=GOLDEN_DATES[size], source="forward-pass goldens (torch f16 greedy)"),
            "eos": list(EOS), "cases": out}


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    def dump(name, obj):
        (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n")
        print(f"wrote {OUT / name}")

    dump("tokenizer.json", tokenizer_golden())
    for size in MODELS:
        dump(f"template_{size}.json", template_golden(size))
        dump(f"greedy_{size}.json", greedy_golden(size))


if __name__ == "__main__":
    main()
