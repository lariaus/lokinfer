"""Mistral 5 Nano end-to-end text pipeline (docs/todo.md MN5.16 step 3): chat messages -> the GGUF's chat template
(lokinfer's Jinja engine) -> lokinfer's tokenizer (converted from the GGUF vocabulary) -> chunked prefill + decode
loop on models/mn5/model.py (experts streamed from the SSD) -> sampled tokens -> text split into reasoning and content.

    lokinfer-decode -m mn5 -p "Why is the sky blue?" [--reasoning-effort low] [--dump-stats]   (models/mn5/cli.py)

Why Python: the C++ text pipeline (src/text/pipeline.cpp) runs exported whole-model graphs; MN5 runs out of core
with a per-layer Python forward pass (expert cache, prefetch), so its generation loop lives next to that forward.
It reuses the C++ pieces: Tokenizer, ChatTemplate, sample_token, and E2EConfig (step 4, "configurable pipeline"):
the knob registry and layering of the CLI tools (built-in < models/mn5/e2e_options.json < config file < environment
LOKINFER_E2E_<KEY> < explicit overrides), validated once, with a config hash. Load knobs: ctx.size, prefill.chunk,
moe.gpu_cache_gb / moe.host_cache_gb / moe.prefetch. Session: template.reasoning_effort. Request: sampler.*,
gen.max_output_tokens, stop.ignore_eos (a generate() argument overrides its knob for that call).

Prompt encoding: the template's literal segments (<s>, [INST], [MODEL_SETTINGS] ...) are encoded with special tokens
parsed; message text (the render's "user" segments) is encoded with special tokens NOT parsed, so a "[INST]" typed
by a user stays text. No BOS is added: the template writes its own <s>.

Output parsing (the reference engine's Mistral 3 family parser): the model opens [THINK] itself (the template has no
generation prompt); reasoning runs until [/THINK] (or [TOOL_CALLS]), the content follows. Generation stops at the
EOS id (</s>) or a stop string.
"""
from __future__ import annotations

import codecs
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CACHE = Path.home() / ".cache" / "lokinfer" / "mn5"
E2E_OPTIONS = Path(__file__).with_name("e2e_options.json")
EFFORTS = ("low", "high", "max")


@dataclass
class Result:
    tokens: list[int]
    text: str                  # the decoded output, special tokens kept
    reasoning: str             # inside [THINK] ... [/THINK]
    content: str               # after [/THINK] (or the whole output when the model did not think)
    finish: str                # "eos" | "stop" | "length" | "cancelled"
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
    def __init__(self, model=None, gguf_meta: dict | None = None, *, device: str = "mac-gpu", mode: str = "chat",
                 config_file: str | None = None, overrides: dict | None = None, **model_kw):
        """model: an Mn5 instance (built lazily on first generate() when None). gguf_meta: the GGUF metadata (read
        from the MN5 GGUF when None). overrides: {knob: value}, the top layer (the CLI's flags). model_kw: extra Mn5
        arguments (e.g. options=)."""
        from lokinfer import _lokinfer as C
        self.C = C
        self.config = C.text.E2EConfig(device, mode)
        self.config.apply_model_defaults(E2E_OPTIONS.read_text())
        if config_file:
            self.config.apply_file(str(config_file))
        self.config.apply_env()
        for k, v in (overrides or {}).items():
            v = ("true" if v else "false") if isinstance(v, bool) else str(v)
            self.config.set_cli(k, v, f"override {k}")
        self.warnings = self.config.resolve()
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
        # prefix reuse (kv.prefix_reuse, chat): the ids whose state the model holds, and a recurrent-state snapshot at
        # the last prompt's end (the GDP state cannot be rolled back; the DSA KV is positional)
        self._hist: list[int] = []
        self._snap: tuple[int, dict, np.ndarray] | None = None  # (rows, recurrent state, the prompt-end logits)

    def close(self):
        """Release the model (see Mn5.close)."""
        if self._model is not None and hasattr(self._model, "close"):
            self._model.close()
        self._model = None
        self.clear()

    def clear(self):
        """Forget the cached prefix (the next request prefills from position 0)."""
        self._hist, self._snap = [], None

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
            g = self.knob
            kw = dict(capacity=int(g("ctx.size")), prefetch=g("moe.prefetch") == "true",
                      host_gb=float(g("moe.host_cache_gb")))
            if float(g("moe.gpu_cache_gb")) > 0:
                kw["cache_gb"] = float(g("moe.gpu_cache_gb"))
            self._model = Mn5(**(kw | self._model_kw))
        return self._model

    def knob(self, key: str) -> str:
        return self.config.get(key)

    def render(self, messages: list[dict], effort: str | None = None, tools: list | None = None,
               template_kwargs: dict | None = None) -> list[tuple[str, bool]]:
        kw = dict(template_kwargs or {})
        effort = effort or kw.pop("reasoning_effort", None) or self.knob("template.reasoning_effort") or None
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

    def generate(self, messages: list[dict] | None = None, *, prompt_ids=None, max_new: int | None = None,
                 temperature: float | None = None, top_k: int | None = None, top_p: float | None = None,
                 min_p: float | None = None, repetition_penalty: float | None = None, seed: int | None = None,
                 stop: tuple[str, ...] = (), ignore_eos: bool | None = None, on_text=None, raw_text: str | None = None,
                 cancel=None, reuse: bool | None = None, **render_kw) -> Result:
        """Greedy when temperature == 0. on_text(piece) streams the decoded output (special tokens included). An
        argument left at None takes its knob's resolved value (max_new: gen.max_output_tokens, -1 = up to the
        context). raw_text: no template, tokenized as is (special tokens parsed). cancel(): checked once per token and
        between prefill chunks. stats["t"]: the CLI's measurement points in ns from submit (lokinfer-decode's
        "lokinfer.e2e.stats/1" timestamps). reuse (default kv.prefix_reuse): continue from the previous request's
        state when the new ids extend it (exact), else from the snapshot at the previous prompt's end when the new ids
        extend that prompt, else from 0; stats["cached_tokens"] counts the reused rows."""
        clock = time.perf_counter_ns
        m = self.model  # loaded on the first call, before the request starts (as the CLI loads before submit)
        t_submit = clock()
        g = self.knob
        temperature = float(g("sampler.temperature")) if temperature is None else temperature
        top_k = int(g("sampler.top_k")) if top_k is None else top_k
        top_p = float(g("sampler.top_p")) if top_p is None else top_p
        min_p = float(g("sampler.min_p")) if min_p is None else min_p
        repetition_penalty = float(g("sampler.repeat_penalty")) if repetition_penalty is None else repetition_penalty
        seed = int(g("sampler.seed")) if seed is None else seed
        ignore_eos = g("stop.ignore_eos") == "true" if ignore_eos is None else ignore_eos
        reuse = g("kv.prefix_reuse") == "true" if reuse is None else reuse
        chunk = int(g("prefill.chunk")) or 1024
        if prompt_ids is not None:
            ids = list(prompt_ids)
        elif raw_text is not None:
            ids = self.tok.encode(raw_text, True)
        else:
            ids = self.encode(messages, **render_kw)
        t_tok = clock()
        if max_new is None:
            max_new = int(g("gen.max_output_tokens"))
            if max_new < 0:
                max_new = m.capacity - len(ids)
        if len(ids) + max_new > m.capacity:
            raise ValueError(f"prompt {len(ids)} + max_new {max_new} > context capacity {m.capacity}")
        start = 0
        if reuse and self._hist and len(ids) > len(self._hist) and ids[:len(self._hist)] == self._hist:
            start = len(self._hist)  # the state already holds exactly these rows
        elif reuse and self._snap and len(ids) >= self._snap[0] and ids[:self._snap[0]] == self._hist[:self._snap[0]]:
            start = self._snap[0]  # == len(ids): a regenerate, sampled from the stored prompt-end logits
            m.restore(self._snap[1])
        else:
            m.reset()
        snap = self._snap
        self._hist, self._snap = [], None  # invalid until this request's prefill completes
        arr = np.asarray(ids, np.int64)
        logits = snap[2] if start == len(ids) and snap else None
        n_chunks = 0
        out, text, pos, finish = [], "", len(ids), "length"
        t_first = t_first_emit = t_last_emit = 0
        if start < len(arr):
            if cancel and cancel():
                finish = "cancelled"
            else:  # layer-major over the chunks (Mn5.prefill: each block's experts read once per prompt, MN5 L3.7)
                logits = m.prefill(arr[start:], start, chunk)
                n_chunks = -(-(len(arr) - start) // chunk)
        t_prefill = clock()
        if finish != "cancelled" and reuse:
            self._snap = (len(ids), m.snapshot(), logits)
            self._hist = list(ids)
        utf8 = codecs.getincrementaldecoder("utf-8")("replace")
        while finish != "cancelled" and len(out) < max_new:
            row = logits[-1]
            if temperature == 0.0 and repetition_penalty == 1.0:
                t = int(np.argmax(row))
            else:
                t = int(self.C.text.sample_token(row.tolist(), temperature, top_k, top_p, min_p, repetition_penalty,
                                                 seed, len(out), ids + out))
            out.append(t)
            if not t_first:
                t_first = clock()
            if t == self.eos_id and not ignore_eos:
                finish = "eos"
                break
            piece = utf8.decode(self.tok.token_bytes(t, False))
            text += piece
            if piece:
                t_last_emit = clock()
                t_first_emit = t_first_emit or t_last_emit
                if on_text:
                    on_text(piece)
            hit = min((i for s in stop if (i := text.find(s)) >= 0), default=-1)
            if hit >= 0:
                text, finish = text[:hit], "stop"
                break
            if len(out) == max_new:
                break
            if cancel and cancel():
                finish = "cancelled"
                break
            logits = m.forward(np.array([t], np.int64), pos)
            pos += 1
        tail = utf8.decode(b"", final=True)
        if finish != "stop":
            text += tail
        t_done = clock()
        if reuse and self._snap:
            self._hist = list(ids) + out[:-1]  # the last sampled token was never fed to the model
        reasoning, content = split_reasoning(text)
        n_dec = max(len(out) - 1, 0)  # forward passes after the prefill
        prefill_s, decode_s = (t_prefill - t_tok) / 1e9, (t_done - t_prefill) / 1e9
        rel = lambda t: t - t_submit if t else 0  # noqa: E731
        ttft = (t_first_emit - t_submit) / 1e6 if t_first_emit else -1.0
        tpot = (t_last_emit - t_first_emit) / 1e6 / (len(out) - 1) if t_first_emit and len(out) > 1 else -1.0
        return Result(tokens=out, text=text, reasoning=reasoning, content=content, finish=finish,
                      prompt_tokens=len(ids), prefill_s=prefill_s, decode_s=decode_s,
                      stats={"prefill_tok_s": (len(ids) - start) / max(prefill_s, 1e-9),
                             "decode_tok_s": n_dec / max(decode_s, 1e-9) if n_dec else 0.0,
                             "ttft_ms": ttft, "tpot_ms": tpot, "prefill_chunks": n_chunks, "cached_tokens": start,
                             "t": {"submit": 0, "rendered": rel(t_tok), "tokenized": rel(t_tok),
                                   "prefill_done": rel(t_prefill), "first_token": rel(t_first),
                                   "first_emit": rel(t_first_emit), "last_emit": rel(t_last_emit),
                                   "done": rel(t_done)}})

