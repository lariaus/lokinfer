"""Qwen3-ASR E2E reference (plan docs/impl-notes/qwen3-asr-e2e-plan.md, S1): the Python model lokinfer's audio
pipeline is checked against (user, 2026-12-08: "we have a python reference model, use that as the reference").

- `offline()`: one request (PCM 16 kHz -> text) with an optional context (the system message) and a forced or detected
  language, greedy, on transformers' native Qwen3-ASR (the path english-practice runs: f16 on MPS).
- `stream()`: the official real-time algorithm of the `qwen-asr` package (0.0.6, `inference/qwen3_asr.py`:
  `init_streaming_state`, `streaming_transcribe`, `finish_streaming_transcribe`), ported line for line. qwen-asr runs it
  on vLLM only; here the engine is the same transformers model (vLLM does not run on Apple GPUs). Per full chunk it
  re-feeds ALL audio so far, with the previous raw output minus its last `unfixed_tokens` tokens as a fixed assistant
  prefix (none for the first `unfixed_chunks` chunks); the tail shorter than a chunk is flushed by `finish`, whose
  rollback differs (no UTF-8 loop, keeps >= 1 token): both quirks kept on purpose.
- `build_goldens()`: tests/data/audio/qwen3_asr/ (offline variants + streaming traces), with a manifest.

The encoder's 8 s window mask: transformers' native model applies it on every attention path (sdpa / eager split by
`cu_seqlens`); qwen-asr's own copy of the model does not on sdpa / eager (QwenLM/Qwen3-ASR issue #213), so it is not
used here.

    .venv/bin/python -m models.qwen3_asr.pipeline_reference --goldens [--only s10_2s ...]

Does not import lokinfer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import reference as R

QWEN_ASR_VERSION = "0.0.6"  # the package whose streaming algorithm this ports (PyPI, 2026-12-08)
STREAM_MAX_NEW = 4096       # qwen-asr's Qwen3ASRModel.LLM default max_new_tokens (the library's streaming default)
GOLDEN_DIR = Path(__file__).resolve().parents[2] / "tests" / "data" / "audio" / "qwen3_asr"
ROOT = Path(__file__).resolve().parents[2]


# --- prompt ----------------------------------------------------------------------------------------------------------

def prompt_text(context: str = "", language: str | None = "English", assistant_prefix: str = "") -> str:
    """qwen-asr's `_build_text_prompt` (+ the streaming prefix): the chat template with a system message holding the
    context and one audio placeholder, the generation prompt, then `language X<asr_text>` when the language is
    forced, then the fixed prefix text."""
    msgs = [{"role": "system", "content": context or ""},
            {"role": "user", "content": [{"type": "audio", "audio": ""}]}]
    base = R.processor().apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    expect = ("<|im_start|>system\n" + (context or "") + "<|im_end|>\n<|im_start|>user\n"
              "<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n")
    assert base == expect, repr(base)
    if language:
        base += f"language {language}<asr_text>"
    return base + assistant_prefix


def prepare(audio: np.ndarray, context: str = "", language: str | None = "English",
            assistant_prefix: str = "") -> R.Prepared:
    """The processor's inputs for one request (audio placeholders expanded to N_a), as a reference.Prepared so the
    caller-contract loop (`R.manual_generate`) runs it."""
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    inp = R.processor()(text=[prompt_text(context, language, assistant_prefix)], audio=[audio], return_tensors="pt")
    feats = inp["input_features"][0].numpy()
    n = feats.shape[1] // 100
    chunks = np.ascontiguousarray(feats.reshape(128, n, 100).transpose(1, 0, 2))
    ids = inp["input_ids"][0].numpy().astype(np.int64)
    n_audio = int((ids == R.AUDIO_PAD).sum())
    assert n_audio == R.n_audio_tokens(int(inp["input_features_mask"][0].sum())), n_audio
    hf = {k: inp[k] for k in ("input_features", "input_features_mask")}
    return R.Prepared(chunks, n_audio, ids, len(audio) / R.SR, hf)


# --- output parsing (qwen-asr parse_asr_output == transformers _parse_single_output for these inputs) -----------------

def parse(raw: str, forced_language: str | None) -> tuple[str, str]:
    """(language, text) of a raw decoded string, as qwen-asr's `parse_asr_output`: strip, repetition fix, then the
    `<asr_text>` split unless the language was forced."""
    from transformers.models.qwen3_asr import processing_qwen3_asr as P

    s = (raw or "").strip()
    if not s:
        return "", ""
    if forced_language:
        return forced_language, P._detect_and_fix_repetitions(s)
    out = P._parse_single_output(s)
    return out["language"] or "", out["transcription"]


# --- engine ------------------------------------------------------------------------------------------------------------

@dataclass
class Generation:
    prompt_ids: list[int]
    tokens: list[int]        # generated ids (incl. the eos when reached)
    margins: list[float]     # top-1 minus top-2 logit at every generated position (the near-tie rule)
    text: str                # tokenizer.decode(tokens, skip_special_tokens=True) (vLLM's output text)
    ms: float = 0.0


Engine = Callable[[np.ndarray, str, str | None, str, int], Generation]


def hf_engine(model) -> Engine:
    """Greedy generation on the transformers model through the caller contract's loop (== HF generate)."""
    tok = R.processor().tokenizer

    def run(audio, context, language, prefix, max_new):
        t0 = time.perf_counter()
        prep = prepare(audio, context, language, prefix)
        toks, logits = R.manual_generate(model, prep, max_new=max_new, return_logits=True)
        top2 = np.sort(logits, axis=-1)[:, -2:]
        text = tok.decode(toks, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return Generation(prep.ids.tolist(), [int(t) for t in toks], (top2[:, 1] - top2[:, 0]).tolist(), text,
                          (time.perf_counter() - t0) * 1e3)
    return run


# --- offline -----------------------------------------------------------------------------------------------------------

def offline(engine: Engine, audio: np.ndarray, context: str = "", language: str | None = "English",
            max_new: int | None = None) -> dict:
    max_new = int(128 + 8 * len(audio) / R.SR) if max_new is None else max_new
    g = engine(audio, context, language, "", max_new)
    lang, text = parse(g.text, language)
    return {"prompt_ids": g.prompt_ids, "tokens": g.tokens, "margins": g.margins, "raw": g.text,
            "language": lang, "text": text, "ms": g.ms}


# --- streaming (qwen-asr 0.0.6 streaming_transcribe / finish_streaming_transcribe) -------------------------------------

def stream_prefix(raw: str, chunk_id: int, unfixed_chunks: int, unfixed_tokens: int, final: bool) -> str:
    """The fixed prefix fed back before an update. Per chunk: drop the last k tokens of the re-encoded raw output,
    k growing while the cut leaves U+FFFD (a split UTF-8 character). finish: drop k but keep >= 1 token, no loop."""
    if chunk_id < unfixed_chunks:
        return ""
    tok = R.processor().tokenizer
    cur = tok.encode(raw)
    if final:
        return tok.decode(cur[:max(1, len(cur) - int(unfixed_tokens))])
    k = int(unfixed_tokens)
    while True:
        end = max(0, len(cur) - k)
        prefix = tok.decode(cur[:end]) if end > 0 else ""
        if "�" not in prefix:
            return prefix
        if end == 0:
            return ""
        k += 1


@dataclass
class StreamState:
    chunk_s: float = 2.0
    unfixed_chunks: int = 2
    unfixed_tokens: int = 5
    context: str = ""
    language: str | None = "English"
    max_new: int = STREAM_MAX_NEW
    chunk_samples: int = 0
    chunk_id: int = 0
    buffer: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    accum: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    raw: str = ""
    text: str = ""
    lang: str = ""
    updates: list = field(default_factory=list)

    def __post_init__(self):
        if self.chunk_s <= 0:
            raise ValueError("chunk_s must be > 0")
        self.chunk_samples = max(1, int(round(self.chunk_s * R.SR)))


def _update(engine: Engine, st: StreamState, final: bool):
    prefix = stream_prefix(st.raw, st.chunk_id, st.unfixed_chunks, st.unfixed_tokens, final)
    g = engine(st.accum, st.context, st.language, prefix, st.max_new)
    st.raw = prefix + g.text
    st.lang, st.text = parse(st.raw, st.language)
    st.updates.append({"chunk": st.chunk_id, "samples": int(st.accum.shape[0]), "final": final, "prefix": prefix,
                       "prompt_ids": g.prompt_ids, "tokens": g.tokens, "margins": g.margins, "raw": st.raw,
                       "language": st.lang, "text": st.text, "ms": g.ms})
    st.chunk_id += 1


def stream_push(engine: Engine, st: StreamState, pcm16k: np.ndarray) -> StreamState:
    """streaming_transcribe: buffer, then one update per full chunk."""
    x = np.asarray(pcm16k).reshape(-1)
    x = x.astype(np.float32) / 32768.0 if x.dtype == np.int16 else x.astype(np.float32, copy=False)
    if x.shape[0]:
        st.buffer = np.concatenate([st.buffer, x])
    while st.buffer.shape[0] >= st.chunk_samples:
        chunk, st.buffer = st.buffer[:st.chunk_samples], st.buffer[st.chunk_samples:]
        st.accum = chunk if st.accum.shape[0] == 0 else np.concatenate([st.accum, chunk])
        _update(engine, st, final=False)
    return st


def stream_finish(engine: Engine, st: StreamState) -> StreamState:
    """finish_streaming_transcribe: flush the tail (< one chunk) with the finish rollback; nothing when empty."""
    if st.buffer.shape[0] == 0:
        return st
    tail, st.buffer = st.buffer, np.zeros(0, np.float32)
    st.accum = tail if st.accum.shape[0] == 0 else np.concatenate([st.accum, tail])
    _update(engine, st, final=True)
    return st


def stream(engine: Engine, audio: np.ndarray, **kw) -> StreamState:
    """The whole audio pushed, then finish. The result depends only on the audio and the chunk size, not on how the
    pushes are cut (the buffer consumes full chunks)."""
    st = StreamState(**kw)
    stream_push(engine, st, audio)
    return stream_finish(engine, st)


# --- goldens -----------------------------------------------------------------------------------------------------------

def contexts() -> dict:
    return json.loads((GOLDEN_DIR / "contexts.json").read_text())


def golden_cases() -> dict:
    """name -> (kind, clip, kwargs). Offline: the E2E scenario variants that the existing per-clip goldens (reference.py
    `ref/<clip>/inputs.npz` tokens) do not cover. Streaming: the library defaults (2 s, 2 unfixed chunks, 5 tokens)
    and the browser demo's (1 s, 4, 5)."""
    ctx = contexts()
    cases = {
        "off_s10_ctx_short": ("offline", "s10", {"context": ctx["short"]}),
        "off_s10_ctx_long": ("offline", "s10", {"context": ctx["long"]}),
        "off_s10_auto_lang": ("offline", "s10", {"language": None}),
        "off_s2_auto_lang": ("offline", "s2", {"language": None}),
    }
    for clip in ("s10", "s30", "s111"):
        cases[f"st_{clip}_2s"] = ("stream", clip, {"chunk_s": 2.0, "unfixed_chunks": 2, "unfixed_tokens": 5})
        cases[f"st_{clip}_1s"] = ("stream", clip, {"chunk_s": 1.0, "unfixed_chunks": 4, "unfixed_tokens": 5})
    cases["st_s10_2s_auto_lang"] = ("stream", "s10", {"chunk_s": 2.0, "unfixed_chunks": 2, "unfixed_tokens": 5,
                                                       "language": None})
    cases["st_s10_2s_ctx_short"] = ("stream", "s10", {"chunk_s": 2.0, "unfixed_chunks": 2, "unfixed_tokens": 5,
                                                       "context": ctx["short"]})
    return cases


def _versions() -> dict:
    import torch
    import transformers
    return {"transformers": transformers.__version__, "torch": torch.__version__, "qwen_asr_algorithm": QWEN_ASR_VERSION,
            "model": f"{R.HF_ID}@{R.HF_REV}"}


def build_goldens(only: list[str] | None = None, device: str = "mps"):
    import torch

    from . import clips

    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    R.memory_guard(5.0, "pipeline_reference goldens")
    model = R.load_model(torch.float16, device)
    engine = hf_engine(model)
    man_path = GOLDEN_DIR / "manifest.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {"cases": {}}
    manifest.update({"precision": f"f16 {device}", "versions": _versions(),
                     "contexts_sha256": hashlib.sha256((GOLDEN_DIR / "contexts.json").read_bytes()).hexdigest()})
    for name, (kind, clip, kw) in golden_cases().items():
        if only and name not in only:
            continue
        audio = clips.load(clip)
        t0 = time.perf_counter()
        if kind == "offline":
            out = {"kind": kind, "clip": clip, "kwargs": kw, **offline(engine, audio, **kw)}
        else:
            st = stream(engine, audio, **kw)
            out = {"kind": kind, "clip": clip, "kwargs": kw, "updates": st.updates, "text": st.text,
                   "language": st.lang}
        path = GOLDEN_DIR / f"{name}.json"
        path.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")) + "\n")
        dt = time.perf_counter() - t0
        manifest["cases"][name] = {"kind": kind, "clip": clip, "audio_sha256": hashlib.sha256(audio.tobytes()).hexdigest(),
                                   "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "seconds": round(dt, 1)}
        man_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
        n = len(out["updates"]) if kind == "stream" else 1
        print(f"{name}: {n} generation(s), {dt:.1f} s: {out['text'][:90]!r}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--goldens", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--device", default="mps")
    a = ap.parse_args(argv)
    if a.goldens:
        build_goldens(a.only, a.device)
    else:
        ap.print_help()


if __name__ == "__main__":
    sys.exit(main())
