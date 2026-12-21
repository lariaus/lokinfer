"""lokinfer E2E worker (bench/e2e/README.md protocol): the C++ text pipeline in-process. Stamps are the pipeline's own
CLOCK_UPTIME_RAW stamps (submit before the template, first / last non-empty delta). Audio requests (S7): "audio" = a raw
16 kHz f32 file, read before the request (untimed); the timed span starts at the pipeline's submit stamp (front end,
encoder, prefill, decode, post-processing inside)."""
import json
import os
import sys
import time
from pathlib import Path

# The protocol owns the original stdout; anything else written to fd 1 (the editable install's rebuild log, library
# prints) goes to stderr so it can never corrupt the JSON stream.
PROTO = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)


class PyModel:
    """A "lokinfer-python/1" model folder (manifest format; MN5 L3.2, 2026-12-21): the model's Python pipeline
    (models/<model>/pipeline.py: lokinfer's template + tokenizer + its GPU graphs) in this process. Stamps: the
    pipeline's own (perf_counter_ns = mach_absolute_time on macOS, CLOCK_UPTIME_RAW's clock), relative to its submit,
    rebased on CLOCK_UPTIME_RAW read just before the request."""

    def __init__(self, manifest: dict, knobs: dict):
        import importlib
        sys.path.insert(0, manifest["root"])
        P = importlib.import_module(f"models.{manifest['model']}.pipeline")
        ov = {k: v for k, v in knobs.get("settings", {}).items()}
        if knobs.get("ctx_size"):
            ov.setdefault("ctx.size", int(knobs["ctx_size"]))
        self.p = P.Pipeline(mode="chat", overrides=ov)
        self.p.model  # load now (untimed), not inside the first request

    def ids(self, messages, kwargs):
        return [int(t) for t in self.p.encode(messages, template_kwargs=kwargs or None)]

    def prime(self, messages, kwargs):
        self.p.clear()
        self.p.generate(messages, max_new=1, ignore_eos=True, reuse=True, template_kwargs=kwargs or None)
        return len(self.p._hist)

    def run(self, messages, kwargs, osl, cold):
        if cold:
            self.p.clear()
        t0 = time.clock_gettime_ns(time.CLOCK_UPTIME_RAW)
        r = self.p.generate(messages, max_new=int(osl), ignore_eos=True, reuse=not cold, template_kwargs=kwargs or None)
        t = r.stats["t"]
        return {"t_submit": t0 + t["submit"], "t_first_emit": t0 + t["first_emit"], "t_last_emit": t0 + t["last_emit"],
                "n_out": len(r.tokens), "output_ids": [int(x) for x in r.tokens],
                "cached_tokens": r.stats["cached_tokens"], "prefilled_tokens": r.prompt_tokens - r.stats["cached_tokens"],
                "text": r.text, "finish": r.finish}


def main():
    from lokinfer import _lokinfer as C
    m = s = stt = None
    py = None
    model_dir = None
    for line in sys.stdin:
        q = json.loads(line)
        try:
            cmd = q["cmd"]
            if cmd == "quit":
                return
            if cmd == "load" and (Path.home() / ".cache" / "lokinfer" / "models" / q["model"] / "manifest.json").exists():
                man = json.loads((Path.home() / ".cache" / "lokinfer" / "models" / q["model"] / "manifest.json")
                                 .read_text())
                if man.get("format") == "lokinfer-python/1":
                    t0 = time.perf_counter()
                    knobs = q.get("knobs", {})
                    py = PyModel(man, knobs)
                    model_dir = None
                    out = {"ok": True, "engine": "lokinfer", "version": _version(), "knobs": knobs,
                           "load_ms": (time.perf_counter() - t0) * 1e3}
                    PROTO.write(json.dumps(out) + "\n")
                    PROTO.flush()
                    continue
            if py is not None and cmd in ("ids", "prime", "run"):
                if cmd == "ids":
                    out = {"ids": py.ids(q["messages"], q.get("kwargs", {}))}
                elif cmd == "prime":
                    out = {"ok": True, "cached_tokens": py.prime(q["messages"], q.get("kwargs", {}))}
                else:
                    out = py.run(q["messages"], q.get("kwargs", {}), q["osl"], q.get("cold", True))
                PROTO.write(json.dumps(out) + "\n")
                PROTO.flush()
                continue
            if cmd == "load":
                knobs = q.get("knobs", {})
                t0 = time.perf_counter()
                model_dir = str(Path.home() / ".cache" / "lokinfer" / "models" / q["model"])
                stt = None
                m = C.text.TextModel.load(model_dir,
                                          ctx_size=int(knobs.get("ctx_size", 0)),
                                          pipeline_depth=int(knobs.get("pipeline_depth", 1)),
                                          settings={k: str(v) for k, v in knobs.get("settings", {}).items()})
                s = C.text.Session(m)
                out = {"ok": True, "engine": "lokinfer", "version": _version(), "knobs": knobs,
                       "load_ms": (time.perf_counter() - t0) * 1e3}
            elif cmd == "live":
                # S8: the clip pushed in block_ms blocks at `speed` x real time through StreamingTranscriber (on the
                # loaded TextModel: no second copy of the weights); per update: device-side ms, arrival of its
                # audio and end (ms from the first push), ids for the gates
                if stt is None:
                    stt = C.speech.SpeechToText.load(model_dir, "gpu", warmup=0, text_model=m)
                x = _pcm(q["audio"])
                tr = C.speech.StreamingTranscriber(
                    stt, chunk_s=float(q["chunk_s"]), unfixed_chunks=int(q["unfixed_chunks"]),
                    unfixed_tokens=int(q["unfixed_tokens"]), language=q.get("language") or "auto",
                    context=q.get("context", ""), max_new_tokens=int(q.get("max_new", 4096)), keep_token_ids=True,
                    incremental_mel=bool(q.get("incremental_mel", True)), window_reuse=bool(q.get("window_reuse", True)))
                speed = float(q.get("speed", 1.0))
                blk = max(1, int(16000 * float(q.get("block_ms", 100)) / 1000))
                ups = []
                t0 = time.perf_counter()

                def rec(us, fallback):
                    for u in us:
                        done = (time.perf_counter() - t0) * 1e3
                        arrived = u.samples / 16.0 / speed if speed > 0 else fallback
                        ups.append({"chunk": u.chunk, "samples": u.samples, "final": u.final, "prefix": u.prefix,
                                    "prompt_ids": list(u.prompt_ids), "ids": list(u.tokens), "text": u.text,
                                    "ms": u.ms, "mel_ms": u.mel_ms, "windows": u.windows,
                                    "encoded_windows": u.encoded_windows, "cached_tokens": u.cached_tokens,
                                    "arrived_ms": arrived, "done_ms": done})
                for at in range(0, len(x), blk):
                    b = x[at:at + blk]
                    if speed > 0:
                        due = (at + len(b)) / 16.0 / speed
                        now = (time.perf_counter() - t0) * 1e3
                        if due > now:
                            time.sleep((due - now) / 1e3)
                    rec(tr.push(b), (time.perf_counter() - t0) * 1e3)
                end = (time.perf_counter() - t0) * 1e3
                rec(tr.finish(), end)
                out = {"updates": ups, "text": tr.text, "language": tr.language,
                       "wall_ms": (time.perf_counter() - t0) * 1e3,
                       "audio_end_ms": len(x) / 16.0 / speed if speed > 0 else end}
            elif cmd == "ids" and q.get("audio"):
                s.reset()
                r = s.generate(messages=json.dumps(q["messages"]), audio=[_pcm(q["audio"])], audio_rates=[16000],
                               assistant_prefix=q.get("assistant_prefix", ""), max_output_tokens=0, keep_cache=False,
                               media_cache=False)
                out = {"ids": list(r["prompt_ids"])}
            elif cmd == "run" and q.get("audio"):
                x = _pcm(q["audio"])
                s.reset()
                r = s.generate(messages=json.dumps(q["messages"]), audio=[x], audio_rates=[16000],
                               assistant_prefix=q.get("assistant_prefix", ""), max_output_tokens=int(q["max_new"]),
                               keep_cache=False, media_cache=False)
                st = r["stats"]
                t = st["stamps_ns"]
                out = {"t_submit": t["submit"], "t_first_emit": t["first_emit"], "t_last_emit": t["last_emit"],
                       "t_done": t["done"], "stages": {k: t[k] for k in ("features", "encoded", "prefill_done",
                                                                          "first_token")},
                       "n_out": st["output_tokens"], "output_ids": list(r["output_ids"]),
                       "cached_tokens": st["cached_tokens"], "prefilled_tokens": st["prefilled_tokens"],
                       "text": r["output"], "language": r["language"], "finish": r["finish"]}
            elif cmd == "ids":
                out = {"ids": list(m.render_ids(json.dumps(q["messages"]), json.dumps(q.get("kwargs", {})),
                                                q.get("add_generation_prompt", True), False))}
            elif cmd == "prime":
                s.reset()
                r = s.generate(messages=json.dumps(q["messages"]), kwargs=json.dumps(q.get("kwargs", {})),
                               max_output_tokens=1, add_generation_prompt=False)
                out = {"ok": True, "cached_tokens": len(s.cached_ids)}
            elif cmd == "run":
                if q.get("cold", True):
                    s.reset()
                r = s.generate(messages=json.dumps(q["messages"]), kwargs=json.dumps(q.get("kwargs", {})),
                               max_output_tokens=int(q["osl"]), ignore_eos=True)
                st = r["stats"]
                t = st["stamps_ns"]
                out = {"t_submit": t["submit"], "t_first_emit": t["first_emit"], "t_last_emit": t["last_emit"],
                       "n_out": st["output_tokens"], "output_ids": list(r["output_ids"]),
                       "cached_tokens": st["cached_tokens"], "prefilled_tokens": st["prefilled_tokens"],
                       "text": r["text"], "finish": r["finish"]}
            else:
                out = {"error": f"unknown cmd {cmd}"}
        except Exception as e:  # noqa: BLE001
            out = {"error": f"{type(e).__name__}: {e}"}
        PROTO.write(json.dumps(out) + "\n")
        PROTO.flush()


_PCM = {}


def _pcm(path):
    """The scenario PCM (cached per path: read once, untimed)."""
    if path not in _PCM:
        import numpy as np
        _PCM.clear()
        _PCM[path] = np.fromfile(path, "<f4")
    return _PCM[path]


def _version():
    import subprocess
    root = Path(__file__).resolve().parents[3]
    try:
        sha = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True).stdout.strip()
        return sha + ("+dirty" if dirty else "")
    except OSError:
        return "unknown"


if __name__ == "__main__":
    main()
