"""E2E benchmark scenarios (docs/how-to-port-transformer-model-details.md "E2E Text Models results Dashboard" ->
"Scenarios"; plan docs/impl-notes/llama3-e2e-plan.md L6).

    .venv/bin/python -m bench.e2e.scenarios build llama-3.2-1b-instruct llama-3.1-8b-instruct
    .venv/bin/python -m bench.e2e.scenarios build qwen3-asr-1.7b      # audio scenarios (S7)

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


class _Ref:
    """A model's reference render + tokenize (HF), with the scenario's template kwargs pinned: Llama 3 = the date;
    Gemma 4 / Qwen3.8 = thinking off (the benchmark rule) and no date in their templates."""

    def __init__(self, model: str):
        import functools
        if model.startswith("llama-"):
            from models.llama3 import pipeline_reference as PR
            size = {"llama-3.2-1b-instruct": "1b", "llama-3.1-8b-instruct": "8b"}[model]
            self.tok = PR.tokenizer(size)
            self.kwargs = {"date_string": DATE}
            self._render = lambda msgs, agp: PR.render(size, msgs, DATE, add_generation_prompt=agp)
        elif model.startswith("gemma-4-31b") or model.startswith("gemma-4-26b"):  # one tokenizer + template
            from models.gemma4 import pipeline_reference as PR
            self.tok = PR.tokenizer()
            self.kwargs = {"enable_thinking": False}
            self._render = lambda msgs, agp: self.tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=agp, enable_thinking=False)
        elif model.startswith("qwen3.8-27b"):
            from models.qwen38 import pipeline_reference as PR
            self.tok = PR.tokenizer()
            self.kwargs = {"enable_thinking": False}
            self._render = lambda msgs, agp: self.tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=agp, enable_thinking=False)
        elif model == "mn5":  # MN5 L3 (2026-12-21): the GGUF's template + its vocabulary (lokinfer's converted
            # tokenizer = llama-tokenize on 1016 / 1016 cases, tests/python/test_text_tokenizer_mn5.py); no date in the
            # template, reasoning effort = the template's default (no thinking-off switch: models/mn5/e2e_options.json)
            from models.mn5.pipeline import Pipeline
            p = Pipeline()

            class _Tok:
                def __call__(self, text, add_special_tokens=False):
                    return {"input_ids": p.tok.encode(text, False)}

                def decode(self, ids):
                    return p.tok.decode(list(ids), False)
            self.tok = _Tok()
            self.kwargs = {}
            self._render = None
            self.ids = lambda msgs, add_generation_prompt=True: [int(t) for t in p.encode(msgs)]
            self.encode = None
            return
        else:
            raise KeyError(f"no reference adapter for {model}")
        self.encode = functools.lru_cache(maxsize=None)(
            lambda text: tuple(self.tok(text, add_special_tokens=False)["input_ids"]))

    def ids(self, msgs, add_generation_prompt: bool = True) -> list[int]:
        return list(self.encode(self._render(msgs, add_generation_prompt)))


def _fit(model: str, isl: int, instruction: str, doc: str) -> dict:
    """The longest prefix of `doc` (cut on a token boundary, round-tripped through text) such that the rendered
    one-message prompt is exactly `isl` tokens. A template that trims the content (Gemma 4) skips the lengths of cuts
    ending in whitespace; when no cut fits, the excerpt starts a few tokens later (the next start that fits)."""
    ref = _Ref(model)
    tok = ref.tok
    all_ids = tok(doc, add_special_tokens=False)["input_ids"]
    for start in range(0, 64):
        doc_ids = all_ids[start:]

        def ids_for(k: int):
            text = tok.decode(doc_ids[:k])
            content = instruction + (text.lstrip() if start else text)
            msgs = [{"role": "user", "content": content}]
            return msgs, ref.ids(msgs)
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
            if len(ids) < isl - 4:
                break
    raise RuntimeError(f"{model}: no cut gives exactly {isl} tokens")


def _multiturn(model: str) -> dict:
    """Turn answers = lokinfer's greedy answers of this model (stored once; every engine then sees the same history)."""
    from lokinfer import _lokinfer as C
    ref = _Ref(model)
    if model == "mn5":  # the Python pipeline (no C++ TextModel); answers stored as plain text (no [THINK] markers)
        from models.mn5.pipeline import Pipeline
        pm = Pipeline(mode="chat")

        def answer(ids):
            r = pm.generate(prompt_ids=ids, max_new=MULTITURN["answer_tokens"], ignore_eos=True, reuse=False)
            return (r.content.strip() or r.reasoning.strip())
    else:
        m = C.text.TextModel.load(str(Path.home() / ".cache" / "lokinfer" / "models" / model))
        s = C.text.Session(m)

        def answer(ids):
            return s.generate(prompt_ids=ids, max_output_tokens=MULTITURN["answer_tokens"], ignore_eos=True)["text"].strip()
    msgs = []
    for q in MULTITURN["turns"][:-1]:
        msgs.append({"role": "user", "content": q})
        ids = ref.ids(msgs)
        msgs.append({"role": "assistant", "content": answer(ids)})
    if model == "mn5":
        pm.close()
    history = ref.ids(msgs, add_generation_prompt=False)
    msgs.append({"role": "user", "content": MULTITURN["turns"][-1]})
    ids = ref.ids(msgs)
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
                   "kwargs": _Ref(model).kwargs, "source": f"bench/e2e/prompts/{src}", **f,
                   "prompt_ids_sha256": _sha(f["prompt_ids"])}
            (out / f"{sid}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n")
            print(f"{model} {sid}: ISL {len(f['prompt_ids'])} OSL {osl}")
        mt = _multiturn(model)
        rec = {"id": MULTITURN["id"], "model": model, "isl": len(mt["prompt_ids"]), "osl": MULTITURN["osl"],
               "devices": MULTITURN["devices"], "stresses": "prefix reuse: TTFT should scale with the new tokens",
               "kwargs": _Ref(model).kwargs, **mt, "prompt_ids_sha256": _sha(mt["prompt_ids"])}
        (out / f"{MULTITURN['id']}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n")
        print(f"{model} {MULTITURN['id']}: ISL {rec['isl']} (cached {mt['expected_cached']}, new "
              f"{rec['isl'] - mt['expected_cached']}) OSL {rec['osl']}")


# ---- audio input (Qwen3-ASR E2E plan S7; scenario table: docs/impl-notes/qwen3-asr-e2e-plan.md "E2E scenarios") ------
# One request per run: PCM 16 kHz f32 in memory -> text; forced English unless "language" is None (auto), the context
# as the system message, greedy, natural EOS, max_new = 128 + 8 s (the reference rule, every engine). The reference
# (transformers native Qwen3-ASR) output ids + top-2 margins are stored: an engine's ids must equal them or first
# differ at a near-tie (< 0.05), as the E2E correctness test (S5).
AUDIO_MODELS = ("qwen3-asr-1.7b",)
# id: (audio source, context key, language, devices, what it stresses, reference golden)
AUDIO_SCENARIOS = {
    "clip-2s": ("s2", "", "English", "all", "latency floor: front end + tiny encoder + short decode", "clip:s2"),
    "clip-5s": ("s5", "", "English", "all", "short dictation", "clip:s5"),
    "clip-10s": ("s10", "", "English", "all", "one dictation turn (1 encoder window + a bit)", "clip:s10"),
    "clip-30s": ("s30", "", "English", "all", "encoder windows x 4, ~90 tokens out", "clip:s30"),
    "clip-2min": ("s111", "", "English", "all", "long prefill (1455 audio rows), ~350 tokens", "clip:s111"),
    "clip-5min": ("s300", "", "English", "all", "the iPhone's one-pass limit: deep KV decode", "clip:s300"),
    "clip-20min": ("s1200", "", "English", "mac-gpu", "one 20 min pass (qwen-asr's split limit)", "clip:s1200"),
    "ctx-short": ("s10", "short", "English", "all", "+76-token context in the prefill", "golden:off_s10_ctx_short"),
    "ctx-long": ("s10", "long", "English", "all", "+1018-token context in the prefill", "golden:off_s10_ctx_long"),
    "auto-lang": ("s10", "", None, "all", "language detected (the tag is generated)", "golden:off_s10_auto_lang"),
    "tts-dictation": ("file:audio/tts-dictation.wav", "", "English", "all",
                      "17.6 s Kokoro dictation paragraph (the app's own TTS voice)", "compute"),
}
# Real time (S8; plan "E2E scenarios"): the clip pushed at 1x in 100 ms blocks through the engine's streaming API (2 s
# updates, qwen-asr's rollback), every update gated against the S1 streaming trace (prefix, prompt ids, ids up to a
# near-tie). id: (audio source, trace, devices, what it stresses)
# Growing dictation (user, 2026-12-09: "add dictation-growing"): an app that re-transcribes the whole recording as it
# grows sends ordinary cold requests on prefixes of one take. Each step is a normal audio request with its own
# reference; the card shows the median step TTFT / TPOT and the last step's time to final. Live streaming (pacing,
# per-update latency) is profiled separately with bench/e2e/live.py, never on the results page.
GROWING_SCENARIOS = {
    "dictation-growing": ("file:audio/tts-dictation.wav", (2, 4, 6, 8, 10, 12, 14, 16, None), "English", "all",
                          "the tts-dictation take re-sent as it grows: 2, 4 .. 16 s, then all 17.6 s"),
}

LIVE_SCENARIOS = {
    "live-10s": ("s10", "st_s10_2s", "all", "one dictation turn live: 5 updates + finish"),
    "live-30s": ("s30", "st_s30_2s", "all", "15 updates: the first encoder windows finish"),
    "live-2min": ("s111", "st_s111_2s", "all", "56 updates: every update must stay under the 2 s chunk"),
}
GOLD = ROOT / "tests" / "data" / "audio" / "qwen3_asr"


def audio_pcm(model: str, src: str):
    """The scenario's 16 kHz mono float32 PCM."""
    import numpy as np
    if src.startswith("file:"):
        import wave
        with wave.open(str(OUT / model / src[5:])) as w:
            assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2
            return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
    from models.qwen3_asr import clips
    return np.ascontiguousarray(clips.load(src), dtype=np.float32)


def audio_file(model: str, sc: dict):
    """A cached raw f32 copy of the scenario's PCM (what workers read, untimed): ~/.cache/lokinfer/bench-audio/."""
    import numpy as np
    d = Path.home() / ".cache" / "lokinfer" / "bench-audio"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{sc['audio_sha256']}.f32"
    if not p.exists():
        x = audio_pcm(model, sc["audio"])
        if sc.get("audio_samples"):
            x = x[:sc["audio_samples"]]
        assert hashlib.sha256(x.tobytes()).hexdigest() == sc["audio_sha256"], sc["id"]
        p.write_bytes(x.astype("<f4").tobytes())
    return p


def build_audio(model: str, only=None) -> None:
    import numpy as np
    from models.qwen3_asr import pipeline_reference as PR
    from models.qwen3_asr import reference as R
    out = OUT / model
    out.mkdir(parents=True, exist_ok=True)
    ctx = json.loads((GOLD / "contexts.json").read_text())
    engine = None
    for sid, (src, ckey, lang, devices, why, gold) in AUDIO_SCENARIOS.items():
        if only and sid not in only:
            continue
        x = audio_pcm(model, src)
        context = ctx[ckey] if ckey else ""
        if gold.startswith("clip:"):
            ref = R.load_ref(gold[5:])
            prompt_ids = [int(i) for i in ref["inputs/ids"]]
            toks = [int(t) for t in ref["tokens"]]
            margins = [round(float(m), 4) for m in ref["g_true/margin"]]
            text = R.processor().decode(np.array([toks]), return_format="transcription_only")[0]
            language = "English"
        elif gold.startswith("golden:"):
            g = json.loads((GOLD / f"{gold[7:]}.json").read_text())
            prompt_ids, toks = g["prompt_ids"], [int(t) for t in g["tokens"]]
            margins, text, language = [round(float(m), 4) for m in g["margins"]], g["text"], g["language"]
        else:
            if engine is None:
                import torch
                engine = PR.hf_engine(R.load_model(torch.float16, "mps"))
            o = PR.offline(engine, x, context, lang)
            prompt_ids, toks, text, language = o["prompt_ids"], o["tokens"], o["text"], o["language"]
            margins = [round(float(m), 4) for m in o["margins"]]
        msgs = ([{"role": "system", "content": context}] if context else []) + \
            [{"role": "user", "content": [{"type": "audio"}]}]
        rec = {"id": sid, "model": model, "kind": "audio", "devices": devices, "stresses": why,
               "audio": src, "seconds": round(len(x) / 16000, 3),
               "audio_sha256": hashlib.sha256(x.astype(np.float32).tobytes()).hexdigest(),
               "messages": msgs, "kwargs": {}, "language": lang, "context_key": ckey,
               "assistant_prefix": f"language {lang}<asr_text>" if lang else "",
               "max_new": int(128 + 8 * len(x) / 16000),
               "isl": len(prompt_ids), "osl": len(toks), "prompt_ids": prompt_ids,
               "prompt_ids_sha256": _sha(prompt_ids), "ref_output_ids": toks, "ref_margins": margins,
               "ref_text": text, "ref_language": language or "", "reference": gold}
        (out / f"{sid}.json").write_text(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"{model} {sid}: {rec['seconds']} s, prompt {rec['isl']} tokens, reference {rec['osl']} out: {text[:70]!r}")


def build_growing(model: str, only=None) -> None:
    """dictation-growing: per step, the prefix's PCM and the reference's offline output (PR.offline, like tts-dictation)."""
    import numpy as np
    import torch
    from models.qwen3_asr import pipeline_reference as PR
    from models.qwen3_asr import reference as R
    out = OUT / model
    out.mkdir(parents=True, exist_ok=True)
    engine = None
    for sid, (src, cuts, lang, devices, why) in GROWING_SCENARIOS.items():
        if only and sid not in only:
            continue
        full = audio_pcm(model, src)
        if engine is None:
            engine = PR.hf_engine(R.load_model(torch.float16, "mps"))
        steps = []
        for c in cuts:
            n = len(full) if c is None else int(c * 16000)
            x = np.ascontiguousarray(full[:n], dtype=np.float32)
            o = PR.offline(engine, x, "", lang)
            steps.append({"seconds": round(n / 16000, 3), "audio_samples": n,
                          "audio_sha256": hashlib.sha256(x.tobytes()).hexdigest(),
                          "max_new": int(128 + 8 * n / 16000), "prompt_ids": o["prompt_ids"],
                          "isl": len(o["prompt_ids"]), "osl": len(o["tokens"]), "ref_output_ids": o["tokens"],
                          "ref_margins": [round(float(m), 4) for m in o["margins"]], "ref_text": o["text"]})
            print(f"  {sid} {steps[-1]['seconds']:5.1f} s: prompt {steps[-1]['isl']}, out {steps[-1]['osl']}: "
                  f"{o['text'][:60]!r}")
        last = steps[-1]
        rec = {"id": sid, "model": model, "kind": "audio", "devices": devices, "stresses": why, "audio": src,
               "messages": [{"role": "user", "content": [{"type": "audio"}]}], "kwargs": {}, "language": lang,
               "context_key": "", "assistant_prefix": f"language {lang}<asr_text>" if lang else "",
               **last, "audio_samples": last["audio_samples"], "prompt_ids_sha256": _sha(last["prompt_ids"]),
               "ref_language": lang or "", "reference": "compute", "steps": steps}
        (out / f"{sid}.json").write_text(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"{model} {sid}: {len(steps)} steps, last {last['seconds']} s")


def build_live(model: str, only=None) -> None:
    """The live-* records: audio + the S1 trace (per update: samples, final, prefix, prompt ids, ids, margins, text)."""
    import numpy as np
    out = OUT / model
    out.mkdir(parents=True, exist_ok=True)
    for sid, (src, trace, devices, why) in LIVE_SCENARIOS.items():
        if only and sid not in only:
            continue
        x = audio_pcm(model, src)
        g = json.loads((GOLD / f"{trace}.json").read_text())
        kw = g["kwargs"]
        ups = [{"chunk": u["chunk"], "samples": u["samples"], "final": u["final"], "prefix": u["prefix"],
                "prompt_ids_sha256": _sha(u["prompt_ids"]), "isl": len(u["prompt_ids"]),
                "ids": [int(t) for t in u["tokens"]], "margins": [round(float(m), 4) for m in u["margins"]],
                "text": u["text"]} for u in g["updates"]]
        rec = {"id": sid, "model": model, "kind": "live", "devices": devices, "stresses": why, "audio": src,
               "seconds": round(len(x) / 16000, 3),
               "audio_sha256": hashlib.sha256(x.astype(np.float32).tobytes()).hexdigest(),
               "chunk_s": kw["chunk_s"], "unfixed_chunks": kw["unfixed_chunks"],
               "unfixed_tokens": kw["unfixed_tokens"], "language": kw.get("language", "English"),
               "context": kw.get("context", ""), "max_new": 4096, "block_ms": 100,
               "isl": ups[-1]["isl"], "osl": len(ups),  # the page's ISL / OSL: last prompt length / update count
               "ref_updates": ups, "ref_text": g["text"], "ref_language": g["language"], "reference": f"trace:{trace}"}
        (out / f"{sid}.json").write_text(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"{model} {sid}: {rec['seconds']} s, {len(ups)} updates, final {g['text'][:70]!r}")


def load(model: str) -> list[dict]:
    """Every scenario of a model, in dashboard order."""
    if model in AUDIO_MODELS:
        return [json.loads((OUT / model / f"{sid}.json").read_text()) for sid in
                (*AUDIO_SCENARIOS, *GROWING_SCENARIOS, *LIVE_SCENARIOS)
                if (OUT / model / f"{sid}.json").exists()]
    order = list(SCENARIOS) + [MULTITURN["id"]]
    return [json.loads((OUT / model / f"{sid}.json").read_text()) for sid in order]


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] != "build":
        sys.exit(__doc__)
    for m in sys.argv[2:]:
        if m in AUDIO_MODELS:
            build_audio(m)
            build_growing(m)
            build_live(m)
        else:
            build([m])
