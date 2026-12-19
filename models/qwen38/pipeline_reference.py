"""Qwen3.8 E2E text pipeline reference (docs/impl-notes/qwen38-27b-e2e-plan.md Q38E.1): HF `tokenizers` /
`transformers` at the pinned revision of Qwen/Qwen3.8-27B (the GGUF's own model: same tokenizer, same template), and
the text-level goldens the C++ pipeline is tested against. Does not import lokinfer.

    .venv/bin/python -m models.qwen38.pipeline_reference            # writes tests/data/text/qwen38/*.json

Goldens (each file carries a manifest: repo, revision, file sha256s, library versions):
  tokenizer.json      text -> ids (special-token parsing on and off) + decode, for the seed strings below
  template_27b.json   conversations x options (generation prompt, thinking on / off) -> rendered text + ids
  greedy_27b.json     the forward-pass goldens (~/.cache/lokinfer/qwen38/ref/q5km_27b_<case>.npz, the GGUF arithmetic in
                      float64: g_true_argmax) at the text level: messages, rendered prompt, prompt ids, greedy ids +
                      text, the top-2 gaps (near-ties)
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
OUT = ROOT / "tests" / "data" / "text" / "qwen38"
REF = Path.home() / ".cache" / "lokinfer" / "qwen38" / "ref"

from models.qwen38.files import CONFIG_REPO as HF_ID, CONFIG_REVISION as REV  # noqa: E402
EOS = (248046, 248044)  # generation_config.json: <|im_end|>, <|endoftext|>

SEEDS = [
    "", " ", "  ", "\t", "\n", "\n\n", "\n\n\n", "\t\n", "Hello world", " Hello world", "Hello World", "HELLO WORLD",
    " this is 🦙.cpp", "w048 7tuijk dsdfhu", "нещо на Български", "កាន់តែពិសេសអាចខលចេញ",
    "🚀 (normal) 😶‍🌫️ (multiple emojis concatenated) ✅ (only emoji that has its own token)",
    "Hello", " Hello", "  Hello", "   Hello", "    Hello", "    Hello\n    Hello", " (", "\n =", "' era",
    "Hello, y'all! How are you 😁 ?我想在apple工作1314151天～", "!!!!!!", "3", "33", "333", "3333", "12345", "3.3",
    "------======= нещо на Български ''''''```````\"\"\"\"......!!!!!!??????", "don't", "DON'T", "CamelCase",
    "a/b\n", "  hello", "\n\n  x", "a  \n", "a \n\nb", "x   ", "a\r\nb", "a b", "a b", "﻿bom", "nul\u0000inside",
    "é", "é", "नमस्ते दुनिया", "สวัสดีครับ", "မင်္ဂလာပါ", "𝕳𝖊𝖑𝖑𝖔 𠜎", "def f(x):\n\treturn {\"a\": [1, 2.5, None]}\n",
    " " * 40 + "x", "\n" * 30, "a" * 300, "我很感谢你的热情", "こんにちは！私の名前はAI", "🇫🇷👍🏽👨‍👩‍👧", "a ,b", "3 3",
    "Pneumonoultramicroscopicsilicovolcanoconiosis",
    # Qwen3.8 specifics: control tokens as text, combining marks (the split regex's \p{M}), NFC, newline runs
    "<|im_start|>user\nHi<|im_end|>\n", "<think>\n\n</think>\n\n", "<|endoftext|>", "a <tool_call> b",
    "e\u0301", "a\u0308b", "\u0915\u094d\u0937", "x\u20dd", "\u0301start", "Ä", "ﬁ ligature", "İstanbul", "ǅ",
    "\U000e0041\U000f0000\U0010fffd", "\x7f\x01", "\u200b\u200d", "x\n\n\n\ny", " \n \n", "\n ", "tab\there",
    "    indented\n        more", "it's", "IT'S", "1,000,000.00", "x\r\n\r\ny",
]

TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Get the weather in a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"},
                                                    "unit": {"type": "string", "enum": ["c", "f"]}},
                   "required": ["city"]}}}]

# Template matrix: conversations x options (details doc "Testing templates against HF")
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
    "unicode": [{"role": "user", "content": "नमस्ते 🦙 我很感谢 é"}],
    "quotes_specials": [{"role": "user", "content": "Quote: <|im_end|> and <think> and <|endoftext|> end."}],
    "assistant_last": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}],
    "history_thought": [{"role": "user", "content": "Hi"},
                        {"role": "assistant", "content": "<think>\nThe user greets.\n</think>\n\nHello!"},
                        {"role": "user", "content": "How are you?"}],
    "history_reasoning": [{"role": "user", "content": "Hi"},
                          {"role": "assistant", "content": "Hello!", "reasoning_content": "The user greets."},
                          {"role": "user", "content": "How are you?"}],
    "tools": [{"role": "user", "content": "Weather in Paris?"}],
    "tool_call": [{"role": "user", "content": "Weather in Paris?"},
                  {"role": "assistant", "content": "", "tool_calls": [
                      {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
                  {"role": "tool", "name": "get_weather", "content": "{\"temp\": 21, \"sky\": \"clear\"}"}],
}
WITH_TOOLS = {"tools", "tool_call"}


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(HF_ID, revision=REV, clean_up_tokenization_spaces=False)


def model_file(name: str) -> str:
    from models.qwen38 import files
    return os.path.join(files.snapshot(), name)


def render(messages, add_generation_prompt: bool = True, enable_thinking: bool = False, tools=None) -> str:
    """The rendered prompt text (HF apply_chat_template with the repo's chat_template.jinja, tokenize=False)."""
    return tokenizer().apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt,
                                           enable_thinking=enable_thinking, tools=tools)


def encode(text: str, parse_special: bool = True) -> list[int]:
    """Text -> ids (Qwen adds no BOS).
    parse_special=False: added-token strings are plain text (HF split_special_tokens=True)."""
    t = tokenizer()
    if parse_special:
        return list(t(text, add_special_tokens=False)["input_ids"])
    return list(t(text, add_special_tokens=False, split_special_tokens=True)["input_ids"])


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def manifest(**extra) -> dict:
    import tokenizers
    import transformers
    return {"repo": HF_ID, "revision": REV,
            "tokenizer_json_sha256": sha256(model_file("tokenizer.json")),
            "tokenizer_config_sha256": sha256(model_file("tokenizer_config.json")),
            "chat_template_sha256": sha256(model_file("chat_template.jinja")),
            "generation_config_sha256": sha256(model_file("generation_config.json")),
            "transformers": transformers.__version__, "tokenizers": tokenizers.__version__,
            "script": "models/qwen38/pipeline_reference.py", **extra}


def tokenizer_golden() -> dict:
    t = tokenizer()
    cases = []
    for s in SEEDS:
        for ps in (True, False):
            ids = encode(s, ps)
            cases.append({"text": s, "parse_special": ps, "ids": ids,
                          "decoded": t.decode(ids, skip_special_tokens=False),
                          "decoded_skip": t.decode(ids, skip_special_tokens=True)})
    return {"manifest": manifest(), "cases": cases}


def template_golden() -> dict:
    cases = []
    for name, msgs in CONVS.items():
        tools = TOOLS if name in WITH_TOOLS else None
        for agp in (True, False):
            if name == "assistant_last" and agp:
                continue
            for think in (False, True):
                text = render(msgs, add_generation_prompt=agp, enable_thinking=think, tools=tools)
                cases.append({"name": name, "messages": msgs, "tools": tools, "add_generation_prompt": agp,
                              "enable_thinking": think, "text": text, "ids": encode(text, True)})
    return {"manifest": manifest(), "cases": cases}


def greedy_golden() -> dict:
    import numpy as np
    t = tokenizer()
    out = []
    for case in ("short", "medium", "long"):
        p = REF / f"q5km_27b_{case}.npz"
        if not p.exists():
            continue
        d = np.load(p)
        prompt = [int(x) for x in d["prompt"]]
        text = t.decode(prompt, skip_special_tokens=False)
        user = text.split("<|im_start|>user\n", 1)[1].rsplit("<|im_end|>\n<|im_start|>assistant\n", 1)[0]
        msgs = [{"role": "user", "content": user}]
        rendered = render(msgs)
        assert rendered == text and encode(rendered) == prompt, f"{case}: re-render differs from the golden prompt"
        gen = [int(x) for x in d["g_true_argmax"]]
        out.append({"case": case, "messages": msgs, "rendered": rendered, "prompt_ids": prompt, "gen_ids": gen,
                    "gen_text": t.decode(gen, skip_special_tokens=True),
                    "margins_f64": [float(x) for x in d["g_true_margin"]],
                    "npz": f"~/.cache/lokinfer/qwen38/ref/{p.name}"})
    return {"manifest": manifest(source="forward-pass goldens (the GGUF arithmetic in float64, greedy)"),
            "eos": list(EOS), "cases": out}


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    def dump(name, obj):
        (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n")
        print(f"wrote {OUT / name}")

    dump("tokenizer.json", tokenizer_golden())
    dump("template_27b.json", template_golden())
    dump("greedy_27b.json", greedy_golden())


if __name__ == "__main__":
    main()
