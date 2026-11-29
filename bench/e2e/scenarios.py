"""E2E benchmark scenarios (docs/how-to-port-transformer-model-details.md "E2E Text Models results Dashboard" ->
"Scenarios"; plan docs/impl-notes/llama3-e2e-plan.md L6).

    .venv/bin/python -m bench.e2e.scenarios build llama-3.2-1b-instruct llama-3.1-8b-instruct

A handful of fixed ISL / OSL pairs, each chosen for what it stresses, plus one warm multi-turn scenario. ISL counts the
full rendered prompt (template included: that is what every engine prefills), with the date pinned. Prompts are real
text frozen in bench/e2e/prompts/ (excerpts of lokinfer's own docs: no licensing question, and a later doc edit never
shifts a scenario); built once, committed, never regenerated at bench time. Each scenario file stores the messages, the
template kwargs, ISL / OSL and the expected prompt ids (every engine's render + tokenize must give exactly these ids
before it is timed).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
HERE = Path(__file__).resolve().parent
PROMPTS = HERE / "prompts"
OUT = HERE / "scenarios"
DATE = "26 Jul 2024"  # the pinned template date (details doc "Date pinning")

# id: (ISL, OSL, source document, instruction, devices, what it stresses)
SCENARIOS = {
    "chat-short": (128, 256, "story.txt", "Continue this story in the same style:\n\n", "all",
                   "latency floor: template, tokenize, small prefill; short-context decode"),
    "answer-long": (256, 1024, "story.txt", "Retell this passage as a detailed essay:\n\n", "all",
                    "sustained decode, KV growth, thermals (phone)"),
    "balanced": (1024, 512, "runtime.txt", "Explain the following technical notes to a new engineer:\n\n", "all",
                 "middle of the distribution"),
    "prompt-long": (2048, 128, "benchmarking.txt", "Summarize the following document in a few sentences:\n\n", "all",
                    "prefill throughput (TTFT dominated by prefill)"),
    "prompt-xl": (8192, 128, "long.txt", "Summarize the following document in a few sentences:\n\n", "all",
                  "long-context prefill + attention; decode at a deep KV"),
}
# The warm multi-turn scenario: turns 1-3 (user messages + assistant answers stored here, identical for every engine of
# a model) are prefilled untimed through the engine's chat request path; turn 4 is timed.
MULTITURN = {
    "id": "multiturn-warm", "osl": 256, "devices": "all",
    "turns": [
        "I'm writing a guide for engineers joining a team that builds an ML inference engine for Macs and iPhones. "
        "What topics should the first chapter cover?",
        "Good. Now write the opening paragraph of the chapter about how a single decode step works on the GPU.",
        "Make it more concrete: walk through what happens between reading one token and producing the next.",
        "Now write a short checklist the reader can use to find out where time goes in a slow decode step. Include "
        "how to measure each item and what a healthy number looks like on a laptop GPU.",
    ],
    "answer_tokens": 360,  # each stored answer: the model's own greedy answer, cut at this many tokens
}


def _sha(ids) -> str:
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def _hf(model: str):
    from models.llama3 import pipeline_reference as PR
    size = {"llama-3.2-1b-instruct": "1b", "llama-3.1-8b-instruct": "8b"}[model]
    return size, PR


def _fit(model: str, isl: int, instruction: str, doc: str) -> dict:
    """The longest prefix of `doc` (cut on a token boundary, round-tripped through text) such that the rendered
    one-message prompt is exactly `isl` tokens."""
    size, PR = _hf(model)
    tok = PR.tokenizer(size)
    doc_ids = tok(doc, add_special_tokens=False)["input_ids"]

    def ids_for(k: int):
        content = instruction + tok.decode(doc_ids[:k])
        msgs = [{"role": "user", "content": content}]
        return msgs, PR.encode(size, PR.render(size, msgs, DATE))
    lo, hi = 0, len(doc_ids)
    assert len(ids_for(hi)[1]) >= isl, f"{model}: the source document is too short for ISL {isl}"
    while lo < hi:  # largest k with len <= isl
        mid = (lo + hi + 1) // 2
        if len(ids_for(mid)[1]) <= isl:
            lo = mid
        else:
            hi = mid - 1
    for k in range(lo, max(lo - 64, 0), -1):  # decode/re-encode can merge across the cut: step back until exact
        msgs, ids = ids_for(k)
        if len(ids) == isl:
            return {"messages": msgs, "prompt_ids": ids}
    raise RuntimeError(f"{model}: no cut gives exactly {isl} tokens")


def _multiturn(model: str) -> dict:
    """Turn answers = lokinfer's greedy answers of this model (stored once; every engine then sees the same history)."""
    from lokinfer import _lokinfer as C
    size, PR = _hf(model)
    m = C.text.TextModel.load(str(Path.home() / ".cache" / "lokinfer" / "models" / model))
    s = C.text.Session(m)
    msgs = []
    for q in MULTITURN["turns"][:-1]:
        msgs.append({"role": "user", "content": q})
        ids = PR.encode(size, PR.render(size, msgs, DATE))
        r = s.generate(prompt_ids=ids, max_output_tokens=MULTITURN["answer_tokens"], ignore_eos=True)
        msgs.append({"role": "assistant", "content": r["text"].strip()})
    history = PR.encode(size, PR.render(size, msgs, DATE, add_generation_prompt=False))
    msgs.append({"role": "user", "content": MULTITURN["turns"][-1]})
    ids = PR.encode(size, PR.render(size, msgs, DATE))
    lcp = 0
    while lcp < min(len(history), len(ids)) and history[lcp] == ids[lcp]:
        lcp += 1
    return {"messages": msgs, "prompt_ids": ids, "history_ids": history, "expected_cached": lcp}


def build(models: list[str]) -> None:
    for model in models:
        out = OUT / model
        out.mkdir(parents=True, exist_ok=True)
        for sid, (isl, osl, src, instr, devices, why) in SCENARIOS.items():
            doc = (PROMPTS / src).read_text()
            f = _fit(model, isl, instr, doc)
            rec = {"id": sid, "model": model, "isl": isl, "osl": osl, "devices": devices, "stresses": why,
                   "kwargs": {"date_string": DATE}, "source": f"bench/e2e/prompts/{src}", **f,
                   "prompt_ids_sha256": _sha(f["prompt_ids"])}
            (out / f"{sid}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n")
            print(f"{model} {sid}: ISL {len(f['prompt_ids'])} OSL {osl}")
        mt = _multiturn(model)
        rec = {"id": MULTITURN["id"], "model": model, "isl": len(mt["prompt_ids"]), "osl": MULTITURN["osl"],
               "devices": MULTITURN["devices"], "stresses": "prefix reuse: TTFT should scale with the new tokens",
               "kwargs": {"date_string": DATE}, **mt, "prompt_ids_sha256": _sha(mt["prompt_ids"])}
        (out / f"{MULTITURN['id']}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n")
        print(f"{model} {MULTITURN['id']}: ISL {rec['isl']} (cached {mt['expected_cached']}, new "
              f"{rec['isl'] - mt['expected_cached']}) OSL {rec['osl']}")


def load(model: str) -> list[dict]:
    """Every scenario of a model, in dashboard order."""
    order = list(SCENARIOS) + [MULTITURN["id"]]
    return [json.loads((OUT / model / f"{sid}.json").read_text()) for sid in order]


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] != "build":
        sys.exit(__doc__)
    build(sys.argv[2:])
