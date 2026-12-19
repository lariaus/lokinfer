"""Gemma 4 E2E text pipeline reference (docs/impl-notes/gemma4-31b-e2e-plan.md G31E.1): HF `tokenizers` /
`transformers` at the pinned revision of google/gemma-4-31B-it (the GGUF's own model: same tokenizer, same template),
and the text-level goldens the C++ pipeline is tested against. Does not import lokinfer.

    .venv/bin/python -m models.gemma4.pipeline_reference            # writes tests/data/text/gemma4/*.json

Goldens (each file carries a manifest: repo, revision, file sha256s, library versions):
  tokenizer.json      text -> ids (special-token parsing on and off) + decode, for the seed strings below
  template_31b.json   conversations x options (generation prompt, thinking on / off) -> rendered text + ids
  greedy_31b.json     the forward-pass goldens (~/.cache/lokinfer/gemma4/ref/q4_0_31b_<case>.npz, the GGUF arithmetic in
                      float64: g_true_argmax) at the text level: messages, rendered prompt, prompt ids, greedy ids +
                      text, the smallest top-2 gap (near-ties)
  greedy_26b.json     the same for the 26B-A4B (~/.cache/lokinfer/gemma4moe/ref/q4_0_26b_<case>.npz) + router gaps
The 26B-A4B ships byte-identical tokenizer.json / chat_template.jinja (checked here when its files are cached), so
these goldens serve G26E too.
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
OUT = ROOT / "tests" / "data" / "text" / "gemma4"
REF = Path.home() / ".cache" / "lokinfer" / "gemma4" / "ref"
REF_26B = Path.home() / ".cache" / "lokinfer" / "gemma4moe" / "ref"

HF_ID, REV = "google/gemma-4-31B-it", "842da3794eaa0b77d5f08bae87a17459d91ff475"
HF_26B, REV_26B = "google/gemma-4-26B-A4B-it", "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
EOS = (1, 106, 50)  # generation_config.json: <eos>, <turn|>, <|tool_response>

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
    # Gemma 4 specifics: control tokens as text, the metaspace character itself, byte fallback, newline runs
    "<bos>hi", "<eos>", "<|turn>user\nHi<turn|>\n", "<|channel>thought\n<channel|>", "<|think|>", "a </s> b", "<s>a",
    "<start_of_image>", "▁", "▁▁x", "a▁b", "\U000e0041\U000f0000\U0010fffd", "\x7f\x01", "\u200b\u200d", "x\n\n\n\ny",
    " \n \n", "\n ", "tab\there", "    indented\n        more", "ﬁ ligature", "İstanbul", "ǅ",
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
    "developer": [{"role": "developer", "content": "Answer in French."}, {"role": "user", "content": "Hi"}],
    "two_turns": [{"role": "user", "content": "What is 2+2?"}, {"role": "assistant", "content": "2+2 = 4."},
                  {"role": "user", "content": "And 3+3?"}],
    "five_turns": [{"role": "system", "content": "Be brief."}] + [
        m for i in range(4) for m in ({"role": "user", "content": f"Question {i}: name a colour."},
                                      {"role": "assistant", "content": f"Colour {i}: blue."})] + [
        {"role": "user", "content": "And one more?"}],
    "whitespace": [{"role": "user", "content": "  padded  \n\n"}],
    "empty": [{"role": "user", "content": ""}],
    "unicode": [{"role": "user", "content": "नमस्ते 🦙 我很感谢 é"}],
    "quotes_specials": [{"role": "user", "content": "Quote: <turn|> and <bos> and <|channel> end."}],
    "assistant_last": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}],
    "system_not_first": [{"role": "user", "content": "Hi"}, {"role": "system", "content": "Late system."},
                         {"role": "user", "content": "Again"}],
    "history_thought": [{"role": "user", "content": "Hi"},
                        {"role": "assistant", "content": "<|channel>thought\nThe user greets.<channel|>Hello!"},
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
    from huggingface_hub import hf_hub_download
    return hf_hub_download(HF_ID, name, revision=REV)


def render(messages, add_generation_prompt: bool = True, enable_thinking: bool = False, tools=None) -> str:
    """The rendered prompt text (HF apply_chat_template with the repo's chat_template.jinja, tokenize=False)."""
    return tokenizer().apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt,
                                           enable_thinking=enable_thinking, tools=tools)


def encode(text: str, parse_special: bool = True) -> list[int]:
    """Text -> ids without a post-processor BOS (Gemma 4's adds none; the template writes <bos> itself).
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
            "script": "models/gemma4/pipeline_reference.py", **extra}


def same_as_26b() -> bool | None:
    """True when the 26B-A4B's tokenizer.json, tokenizer_config.json, chat_template.jinja and generation_config.json
    are byte-identical to the 31B's (None: not cached)."""
    from huggingface_hub import hf_hub_download
    try:
        return all(sha256(hf_hub_download(HF_26B, n, revision=REV_26B)) == sha256(model_file(n))
                   for n in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"))
    except Exception:
        return None


def tokenizer_golden() -> dict:
    t = tokenizer()
    cases = []
    for s in SEEDS:
        for ps in (True, False):
            ids = encode(s, ps)
            cases.append({"text": s, "parse_special": ps, "ids": ids,
                          "decoded": t.decode(ids, skip_special_tokens=False),
                          "decoded_skip": t.decode(ids, skip_special_tokens=True)})
    return {"manifest": manifest(same_as_26b=same_as_26b()), "cases": cases}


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


def greedy_golden(size: str = "31b") -> dict:
    """size "26b": the 26B-A4B's goldens (models/gemma4moe/goldens.py; same tokenizer + template), plus per decode
    position the f64 router gap (the smallest 8th-vs-9th expert logit gap over the layers: a router near-tie)."""
    import numpy as np
    t = tokenizer()
    out = []
    ref = REF if size == "31b" else REF_26B
    for case in ("short", "medium", "long"):
        p = ref / f"q4_0_{size}_{case}.npz"
        if not p.exists():
            continue
        d = np.load(p)
        prompt = [int(x) for x in d["prompt"]]
        text = t.decode(prompt, skip_special_tokens=False)
        user = text.split("<|turn>user\n", 1)[1].rsplit("<turn|>\n<|turn>model\n", 1)[0]
        msgs = [{"role": "user", "content": user}]
        rendered = render(msgs)
        assert rendered == text and encode(rendered) == prompt, f"{case}: re-render differs from the golden prompt"
        # the sequence every reference row is teacher-forced on (torch f16's greedy tokens) + the f64 argmax after the
        # last one; the 31B's equals its f64 argmax sequence, the 26B's leaves it at near-ties (long: 17, 22), so the
        # f64 argmax per position is kept apart (argmax_f64)
        am = [int(x) for x in d["g_true_argmax"]]
        gen = [int(x) for x in d["tokens"]] + am[len(d["tokens"]):]
        row = {"case": case, "messages": msgs, "rendered": rendered, "prompt_ids": prompt, "gen_ids": gen,
               "gen_text": t.decode(gen, skip_special_tokens=True),
               "margins_f64": [float(x) for x in d["g_true_margin"]], "argmax_f64": am,
               "npz": f"~/.cache/lokinfer/{'gemma4' if size == '31b' else 'gemma4moe'}/ref/{p.name}"}
        if "g_true_router_gap" in d.files:
            at = {int(r): i for i, r in enumerate(d["rows"])}
            row["router_gaps_f64"] = [float(d["g_true_router_gap"][at[len(prompt) - 1 + j]]) for j in range(len(gen))]
        out.append(row)
    extra = {"files_identical_to": {"repo": HF_26B, "revision": REV_26B, "same": same_as_26b()}} if size == "26b" else {}
    return {"manifest": manifest(source="forward-pass goldens (the GGUF arithmetic in float64, greedy)", **extra),
            "eos": list(EOS), "cases": out}


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    def dump(name, obj):
        (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n")
        print(f"wrote {OUT / name}")

    dump("tokenizer.json", tokenizer_golden())
    dump("template_31b.json", template_golden())
    dump("greedy_31b.json", greedy_golden())
    dump("greedy_26b.json", greedy_golden("26b"))


if __name__ == "__main__":
    main()
