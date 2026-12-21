"""Mistral 5 Nano end-to-end text pipeline (docs/todo.md MN5.16 step 3): chat messages -> the GGUF's chat template
(lokinfer's Jinja engine) -> lokinfer's tokenizer (converted from the GGUF vocabulary) -> chunked prefill + decode
loop on models/mn5/model.py (experts streamed from the SSD) -> sampled tokens -> text split into reasoning and content.

    .venv/bin/python -m models.mn5.pipeline "Why is the sky blue?" [--max-new 256] [--effort high] [--temperature 0]

Why Python: the C++ text pipeline (src/text/pipeline.cpp) runs exported whole-model graphs; MN5 runs out of core
with a per-layer Python forward pass (expert cache, prefetch), so its generation loop lives next to that forward.
It reuses the C++ pieces: Tokenizer, ChatTemplate, sample_token.

Prompt encoding: the template's literal segments (<s>, [INST], [MODEL_SETTINGS] ...) are encoded with special tokens
parsed; message text (the render's "user" segments) is encoded with special tokens NOT parsed, so a "[INST]" typed
by a user stays text. No BOS is added: the template writes its own <s>.

Output parsing (the reference engine's Mistral 3 family parser): the model opens [THINK] itself (the template has no
generation prompt); reasoning runs until [/THINK] (or [TOOL_CALLS]), the content follows. Generation stops at the
EOS id (</s>) or a stop string.
"""
from __future__ import annotations

import argparse
import codecs
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CACHE = Path.home() / ".cache" / "lokinfer" / "mn5"
EFFORTS = ("low", "high", "max")


@dataclass
class Result:
    tokens: list[int]
    text: str                  # the decoded output, special tokens kept
    reasoning: str             # inside [THINK] ... [/THINK]
    content: str               # after [/THINK] (or the whole output when the model did not think)
    finish: str                # "eos" | "stop" | "length"
    prompt_tokens: int
    prefill_s: float
    decode_s: float
    stats: dict = field(default_factory=dict)


def split_reasoning(text: str) -> tuple[str, str]:
    """[THINK]reasoning[/THINK]content -> (reasoning, content). An unclosed block is all reasoning; a block ended by
    [TOOL_CALLS] keeps the tool calls in the content."""
    s = text.lstrip()
    if not s.startswith("[THINK]"):
        return "", text
    s = s[len("[THINK]"):]
    ends = [(i, tag) for tag in ("[/THINK]", "[TOOL_CALLS]") if (i := s.find(tag)) >= 0]
    if not ends:
        return s, ""
    i, tag = min(ends)
    return s[:i], s[i + len(tag):] if tag == "[/THINK]" else s[i:]


class Pipeline:
    def __init__(self, model=None, gguf_meta: dict | None = None, **model_kw):
        """model: an Mn5 instance (built lazily on first generate() when None). gguf_meta: the GGUF metadata (read
        from the MN5 GGUF when None)."""
        from lokinfer import _lokinfer as C
        self.C = C
        if gguf_meta is None:
            from models.llama3 import gguf
            from models.mn5 import reference_gguf as R
            gguf_meta = gguf.read(R.path()).meta
        toks = gguf_meta["tokenizer.ggml.tokens"]
        self.bos, self.eos = toks[gguf_meta["tokenizer.ggml.bos_token_id"]], toks[gguf_meta["tokenizer.ggml.eos_token_id"]]
        self.eos_id = int(gguf_meta["tokenizer.ggml.eos_token_id"])
        self.tok = C.text.Tokenizer.load(str(self._tokenizer_file(gguf_meta)))
        self.template = C.text.ChatTemplate.parse(gguf_meta["tokenizer.chat_template"])
        self._model, self._model_kw = model, model_kw

    @staticmethod
    def _tokenizer_file(meta) -> Path:
        out = CACHE / "tokenizer.lktok"
        if not out.exists():
            from lokinfer.text import convert_tokenizer_gguf
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".tmp")
            convert_tokenizer_gguf(meta, tmp)
            tmp.replace(out)
        return out

    @property
    def model(self):
        if self._model is None:
            from models.mn5.model import Mn5
            self._model = Mn5(**self._model_kw)
        return self._model

    def render(self, messages: list[dict], effort: str | None = None, tools: list | None = None) -> list[tuple[str, bool]]:
        kw = {}
        if effort is not None:
            if effort not in EFFORTS:
                raise ValueError(f"reasoning effort must be one of {EFFORTS}, got {effort!r}")
            kw["reasoning_effort"] = effort
        if tools:
            kw["tools"] = tools
        # no generation prompt: the template has none (the model opens [THINK] itself)
        return self.template.render(json.dumps(messages), False, json.dumps(kw), self.bos, self.eos, int(time.time()))

    def encode(self, messages: list[dict], **render_kw) -> list[int]:
        ids: list[int] = []
        for text, user in self.render(messages, **render_kw):
            ids.extend(self.tok.encode(text, not user))
        return ids

    def generate(self, messages: list[dict] | None = None, *, prompt_ids=None, max_new: int = 512,
                 temperature: float = 0.0, top_k: int = 0, top_p: float = 1.0, min_p: float = 0.0,
                 repetition_penalty: float = 1.0, seed: int = 0, stop: tuple[str, ...] = (),
                 ignore_eos: bool = False, chunk: int = 1024, on_text=None, **render_kw) -> Result:
        """Greedy when temperature == 0. on_text(piece) streams the decoded output (special tokens included)."""
        ids = list(prompt_ids) if prompt_ids is not None else self.encode(messages, **render_kw)
        m = self.model
        if len(ids) + max_new > m.capacity:
            raise ValueError(f"prompt {len(ids)} + max_new {max_new} > context capacity {m.capacity}")
        m.reset()
        t0 = time.perf_counter()
        arr = np.asarray(ids, np.int64)
        logits = None
        for s in range(0, len(arr), chunk):
            logits = m.forward(arr[s:s + chunk], s)
        t1 = time.perf_counter()
        utf8 = codecs.getincrementaldecoder("utf-8")("replace")
        out, text, pos, finish = [], "", len(ids), "length"
        while len(out) < max_new:
            row = logits[-1]
            if temperature == 0.0 and repetition_penalty == 1.0:
                t = int(np.argmax(row))
            else:
                t = int(self.C.text.sample_token(row.tolist(), temperature, top_k, top_p, min_p, repetition_penalty,
                                                 seed, len(out), ids + out))
            out.append(t)
            if t == self.eos_id and not ignore_eos:
                finish = "eos"
                break
            piece = utf8.decode(self.tok.token_bytes(t, False))
            text += piece
            if on_text and piece:
                on_text(piece)
            hit = min((i for s in stop if (i := text.find(s)) >= 0), default=-1)
            if hit >= 0:
                text, finish = text[:hit], "stop"
                break
            if len(out) == max_new:
                break
            logits = m.forward(np.array([t], np.int64), pos)
            pos += 1
        tail = utf8.decode(b"", final=True)
        if finish != "stop":
            text += tail
        t2 = time.perf_counter()
        reasoning, content = split_reasoning(text)
        n_dec = max(len(out) - 1, 0)  # forward passes after the prefill
        return Result(tokens=out, text=text, reasoning=reasoning, content=content, finish=finish,
                      prompt_tokens=len(ids), prefill_s=t1 - t0, decode_s=t2 - t1,
                      stats={"prefill_tok_s": len(ids) / max(t1 - t0, 1e-9),
                             "decode_tok_s": n_dec / max(t2 - t1, 1e-9) if n_dec else 0.0})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("prompt")
    ap.add_argument("--system")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--effort", choices=EFFORTS)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    msgs = ([{"role": "system", "content": a.system}] if a.system else []) + [{"role": "user", "content": a.prompt}]
    p = Pipeline()
    r = p.generate(msgs, max_new=a.max_new, effort=a.effort, temperature=a.temperature, top_p=a.top_p, seed=a.seed,
                   on_text=lambda s: (sys.stdout.write(s), sys.stdout.flush()))
    print(f"\n-- {r.finish}: prompt {r.prompt_tokens} tok in {r.prefill_s:.1f} s "
          f"({r.stats['prefill_tok_s']:.1f} tok/s), {len(r.tokens)} tok generated in {r.decode_s:.1f} s "
          f"({r.stats['decode_tok_s']:.2f} tok/s)", file=sys.stderr)


if __name__ == "__main__":
    main()
