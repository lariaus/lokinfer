"""lokinfer E2E worker (bench/e2e/README.md protocol): the C++ text pipeline in-process. Stamps are the pipeline's own
CLOCK_UPTIME_RAW stamps (submit before the template, first / last non-empty delta)."""
import json
import os
import sys
import time
from pathlib import Path

# The protocol owns the original stdout; anything else written to fd 1 (the editable install's rebuild log, library
# prints) goes to stderr so it can never corrupt the JSON stream.
PROTO = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)


def main():
    from lokinfer import _lokinfer as C
    m = s = None
    for line in sys.stdin:
        q = json.loads(line)
        try:
            cmd = q["cmd"]
            if cmd == "quit":
                return
            if cmd == "load":
                knobs = q.get("knobs", {})
                t0 = time.perf_counter()
                m = C.text.TextModel.load(str(Path.home() / ".cache" / "lokinfer" / "models" / q["model"]),
                                          ctx_size=int(knobs.get("ctx_size", 0)),
                                          pipeline_depth=int(knobs.get("pipeline_depth", 1)),
                                          settings={k: str(v) for k, v in knobs.get("settings", {}).items()})
                s = C.text.Session(m)
                out = {"ok": True, "engine": "lokinfer", "version": _version(), "knobs": knobs,
                       "load_ms": (time.perf_counter() - t0) * 1e3}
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
