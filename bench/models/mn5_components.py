"""MN5 L3.10 component table: every E2E component outside the forward pass, lokinfer vs llama.cpp, from one session per
engine (fresh process each, engines alternated by round):

  load -> R1 answer-long (cold KV, cold expert cache) -> R2 multiturn-warm (prime the history, then the warm turn: prefix
  reuse) -> R3 answer-long again (cold KV, WARM expert cache: carry-over vs R1)

Per request, host time by component:
- lokinfer: template + tokenize (Pipeline.encode), prefix reuse (snapshot restore), prefill, decode forward calls split
  into graph calls (encode + submit + GPU + completion wait), cache.begin (host bookkeeping), cache.finish (exposed expert
  read wait), plus reader-thread time by kind (SSD reads, host-level -> GPU copies, demotions); detokenize; sampling +
  loop = decode wall - forward - detokenize; state save (snapshot).
- llama.cpp (bench/e2e/workers/llamacpp/worker.cpp "components"): render (template + tokenize), reuse (KV seq_rm),
  prefill, sampling, detokenize, decode calls (forward + expert I/O + host); MoE cache stats at exit (whole session).
GPU busy per decode token comes from a Metal trace (mn5_stage_compare --trace), not from here.

    PYTHONPATH=. scripts/lk-lock /tmp/lokinfer-bigmodel.lock .venv/bin/python -u -m bench.models.mn5_components \
        --rounds 2 --out /tmp/components.jsonl
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bench.e2e.run import knobs_for  # noqa: E402

SCN = ROOT / "bench/e2e/scenarios/mn5"


def scen(name: str) -> dict:
    return json.loads((SCN / f"{name}.json").read_text())


def llamacpp() -> list[dict]:
    eng = json.loads((ROOT / "bench/e2e/workers/engines.json").read_text())["llamacpp"]
    env = {**os.environ, **eng.get("env_by_model", {}).get("mn5", {})}
    out = []
    with tempfile.TemporaryFile("w+") as err:
        p = subprocess.Popen(eng["cmd"], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True,
                             env=env, bufsize=1)

        def call(**q):
            p.stdin.write(json.dumps(q) + "\n")
            p.stdin.flush()
            r = json.loads(p.stdout.readline())
            if "error" in r:
                raise RuntimeError(r["error"])
            return r
        t0 = time.perf_counter()
        ld = call(cmd="load", model="mn5", knobs=knobs_for("llamacpp", "mn5", "mac-gpu"))
        out.append({"req": "load", "wall_ms": (time.perf_counter() - t0) * 1e3, "load_ms": ld.get("load_ms")})
        a, mt = scen("answer-long"), scen("multiturn-warm")
        for tag, s, cold in (("R1 answer-long cold", a, True), ("R2 multiturn-warm", mt, False),
                             ("R3 answer-long warm-cache", a, True)):
            if tag.startswith("R2"):
                call(cmd="prime", messages=s["messages"][:-1], kwargs=s["kwargs"])
            r = call(cmd="run", messages=s["messages"], kwargs=s["kwargs"], osl=s["osl"], cold=cold)
            n = r["n_out"]
            c = r["components"]
            out.append({"req": tag, "ttft_ms": (r["t_first_emit"] - r["t_submit"]) / 1e6,
                        "tpot_ms": (r["t_last_emit"] - r["t_first_emit"]) / 1e6 / (n - 1),
                        "cached_tokens": r.get("cached_tokens"), "prefilled_tokens": r.get("prefilled_tokens"),
                        "render_ms": c["render_ms"], "reuse_ms": c["reuse_ms"], "prefill_ms": c["prefill_ms"],
                        "sample_us_tok": c["sample_ms"] * 1e3 / n, "detok_us_tok": c["detok_ms"] * 1e3 / n,
                        "decode_call_ms_tok": c["decode_calls_ms"] / (n - 1),
                        "gpu_wait_ms_tok": c.get("sync_ms", 0) / (n - 1)})
        p.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
        p.stdin.flush()
        p.wait(timeout=120)
        err.seek(0)
        log = err.read()
    m = re.search(r"ubatch <= 8: hits = (\d+), misses = (\d+).*?uploaded = ([\d.]+) MiB", log)
    io = re.search(r"direct I/O: ([\d.]+) MiB read", log)
    out.append({"req": "session moe_cache", "decode_hits": int(m.group(1)) if m else None,
                "decode_misses": int(m.group(2)) if m else None,
                "decode_uploaded_GB": float(m.group(3)) * 1.048576e-3 if m else None,
                "direct_io_GB": float(io.group(1)) * 1.048576e-3 if io else None})
    return out


class Timers:
    def __init__(self):
        self.t: dict = {}

    def wrap(self, obj, name: str, key: str | None = None):
        f = getattr(obj, name)
        key = key or name

        def w(*a, **k):
            t0 = time.perf_counter_ns()
            try:
                return f(*a, **k)
            finally:
                self.t[key] = self.t.get(key, 0) + time.perf_counter_ns() - t0
        setattr(obj, name, w)

    def take(self) -> dict:
        t, self.t = self.t, {}
        return t


def lokinfer(kw: dict | None = None) -> list[dict]:
    from models.mn5 import pipeline as P
    out = []
    t0 = time.perf_counter()
    p = P.Pipeline(mode="chat", overrides={"ctx.size": "8448"})
    p._model_kw = dict(getattr(p, "_model_kw", {}) or {}) | (kw or {})
    m = p.model
    out.append({"req": "load", "wall_ms": (time.perf_counter() - t0) * 1e3})
    c = m.cache
    T = Timers()
    for name in ("forward", "snapshot", "restore", "reset"):
        T.wrap(m, name)
    pre = {}  # every timer's share spent inside prefill (prefill calls forward, the graphs and the cache too)
    f_pre = m.prefill

    def prefill(*a, **k):
        b = dict(T.t)
        t0 = time.perf_counter_ns()
        try:
            return f_pre(*a, **k)
        finally:
            T.t["prefill"] = T.t.get("prefill", 0) + time.perf_counter_ns() - t0
            for key, v in T.t.items():
                if key != "prefill":
                    pre[key] = pre.get(key, 0) + v - b.get(key, 0)
    m.prefill = prefill
    T.wrap(c, "begin", "cache_begin")
    T.wrap(c, "finish", "cache_finish_wait")
    T.wrap(c, "prefetch", "cache_prefetch")
    T.wrap(p, "encode")
    class Tok:  # the C++ tokenizer takes no attributes: a proxy times token_bytes (detokenize)
        def __init__(s, t): s._t = t
        def __getattr__(s, n): return getattr(s._t, n)
        def token_bytes(s, *a):
            t0 = time.perf_counter_ns()
            try:
                return s._t.token_bytes(*a)
            finally:
                T.t["detok"] = T.t.get("detok", 0) + time.perf_counter_ns() - t0
    p.tok = Tok(p.tok)
    for k in list(m._exe):  # every compiled graph call: encode + submit + GPU + completion wait
        f = m._exe[k]
        m._exe[k] = (lambda f: lambda *a, **kw_: _timed(T, "graph_calls", f, a, kw_))(f)
    job = c._job
    kinds = {"ssd_read": 0, "host_copy": 0, "demote_copy": 0}

    def tjob(s, demote, src):  # reader-thread time by kind (not exposed time: that is cache_finish_wait)
        import numpy as np
        if demote is not None:
            for f in (demote[1] if isinstance(demote[1], tuple) else (demote[1],)):
                if f is not None:
                    f.result()
            t1 = time.perf_counter_ns()
            np.copyto(c.l2[demote[0]], c.l1[s])
            kinds["demote_copy"] += time.perf_counter_ns() - t1
            demote = None
        t1 = time.perf_counter_ns()
        r = job(s, demote, src)
        kinds["host_copy" if src[0] == "host" else "ssd_read"] += time.perf_counter_ns() - t1
        return r
    c._job = tjob
    a, mt = scen("answer-long"), scen("multiturn-warm")
    reqs = (("R1 answer-long cold", a, False, None), ("R2 multiturn-warm", mt, True, mt["messages"][:-1]),
            ("R3 answer-long warm-cache", a, False, None))
    for tag, s, reuse, prime in reqs:
        if prime is not None:
            p.generate(messages=prime, max_new=1, temperature=0, ignore_eos=True, reuse=True, **s["kwargs"])
        T.take()
        pre.clear()
        for k in kinds:
            kinds[k] = 0
        ssd0, host0 = c.ssd_loads, c.host_loads
        tw = time.perf_counter_ns()
        r = p.generate(messages=s["messages"], max_new=s["osl"], temperature=0, ignore_eos=True, reuse=reuse,
                       **s["kwargs"])
        wall = time.perf_counter_ns() - tw
        t = T.take()
        t = {k: v - pre.get(k, 0) if k != "prefill" else v for k, v in t.items()}  # decode-only except prefill
        n = len(r.tokens)
        nd = max(n - 1, 1)
        dec_wall = r.decode_s * 1e9
        out.append({"req": tag, "ttft_ms": r.stats["ttft_ms"], "tpot_ms": r.stats["tpot_ms"],
                    "cached_tokens": r.stats.get("cached_tokens"), "wall_ms": wall / 1e6,
                    "render_ms": t.get("encode", 0) / 1e6, "reuse_ms": (t.get("restore", 0) + t.get("reset", 0)) / 1e6,
                    "prefill_ms": t.get("prefill", 0) / 1e6, "state_save_ms": t.get("snapshot", 0) / 1e6,
                    "decode_call_ms_tok": t.get("forward", 0) / 1e6 / nd,
                    "detok_us_tok": t.get("detok", 0) / 1e3 / n,
                    "sample_loop_us_tok": (dec_wall - t.get("forward", 0) - t.get("detok", 0)) / 1e3 / n,
                    "graph_calls_ms_tok": t.get("graph_calls", 0) / 1e6 / nd,
                    "cache_begin_ms_tok": t.get("cache_begin", 0) / 1e6 / nd,
                    "cache_prefetch_ms_tok": t.get("cache_prefetch", 0) / 1e6 / nd,
                    "cache_wait_ms_tok": t.get("cache_finish_wait", 0) / 1e6 / nd,
                    "prefill_graph_calls_ms": pre.get("graph_calls", 0) / 1e6,
                    "prefill_cache_wait_ms": pre.get("cache_finish_wait", 0) / 1e6,
                    "prefill_cache_begin_ms": pre.get("cache_begin", 0) / 1e6,
                    "reader_ssd_ms": kinds["ssd_read"] / 1e6, "reader_host_copy_ms": kinds["host_copy"] / 1e6,
                    "reader_demote_ms": kinds["demote_copy"] / 1e6,
                    "ssd_loads": c.ssd_loads - ssd0, "host_loads": c.host_loads - host0,
                    "ids_sha": __import__("hashlib").sha256(str(r.tokens).encode()).hexdigest()[:12]})
    m.close()
    return out


def cpp() -> list[dict]:
    """The C++ driver (MN5 L3.8: lokinfer-text/1 folder with the moe_stream runner, models/mn5/export_text.py): the same
    session as lokinfer(), timed from the pipeline's own stamps + the runner's counters (reset per request)."""
    from lokinfer import _lokinfer as C
    t0 = time.perf_counter()
    m = C.text.TextModel.load(str(Path.home() / ".cache/lokinfer/models/mn5-mxfp4"), ctx_size=8448, warmup=False)
    out = [{"req": "load", "load_ms": (time.perf_counter() - t0) * 1e3}]
    s = C.text.Session(m)
    a, mt = scen("answer-long"), scen("multiturn-warm")
    reqs = (("R1 answer-long cold", a, False, None), ("R2 multiturn-warm", mt, True, mt["messages"][:-1]),
            ("R3 answer-long warm-cache", a, False, None))
    for tag, sc, reuse, prime in reqs:
        kw = json.dumps(sc["kwargs"])
        if prime is not None:
            s.generate(messages=json.dumps(prime), kwargs=kw, max_output_tokens=1, ignore_eos=True, keep_cache=True)
        m.runner_stats(True)
        r = s.generate(messages=json.dumps(sc["messages"]), kwargs=kw, max_output_tokens=sc["osl"], temperature=0,
                       ignore_eos=True, keep_cache=reuse)
        st, ts = r["stats"], r["stats"]["stamps_ns"]
        rs = json.loads(m.runner_stats(True))
        n = len(r["output_ids"])
        nd = max(n - 1, 1)
        out.append({"req": tag, "ttft_ms": st["ttft_ms"], "tpot_ms": st["tpot_ms"], "cached_tokens": st["cached_tokens"],
                    "render_ms": (ts["rendered"] - ts["submit"]) / 1e6,
                    "tokenize_ms": (ts["tokenized"] - ts["rendered"]) / 1e6,
                    "prefill_ms": (ts["prefill_done"] - ts["tokenized"]) / 1e6,
                    "prefill_cache_wait_ms": rs["prefill_wait_ms"], "prefill_graph_calls_ms": rs["prefill_graph_ms"],
                    "prefill_ssd_loads": rs["prefill_ssd_loads"], "prefill_host_loads": rs["prefill_host_loads"],
                    "cache_wait_ms_tok": (rs["wait_ms"] - rs["prefill_wait_ms"]) / nd,
                    "graph_calls_ms_tok": (rs["graph_ms"] - rs["prefill_graph_ms"]) / nd,
                    "cache_bookkeeping_ms_tok": rs["cache_ms"] / max(rs["forwards"], 1),
                    "ssd_loads_tok": (rs["ssd_loads"] - rs["prefill_ssd_loads"]) / nd,
                    "host_loads_tok": (rs["host_loads"] - rs["prefill_host_loads"]) / nd,
                    "pf_wasted": rs["pf_wasted"], "graph_calls_tok": rs["graph_calls"] / max(rs["forwards"], 1),
                    "state_restores": st["state_restores"], "state_snapshots": st["state_snapshots"],
                    "ids_sha": __import__("hashlib").sha256(str(list(r["output_ids"])).encode()).hexdigest()[:12]})
    return out


def _timed(T, key, f, a, k):
    t0 = time.perf_counter_ns()
    try:
        return f(*a, **k)
    finally:
        T.t[key] = T.t.get(key, 0) + time.perf_counter_ns() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--engines", default="lokinfer,llamacpp")
    ap.add_argument("--kw", default="{}")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    engines = a.engines.split(",")
    for rnd in range(a.rounds):
        for eng in (engines if rnd % 2 == 0 else engines[::-1]):
            if eng == "lokinfer":  # a child process: one model in memory at a time
                ch = subprocess.run([sys.executable, "-c", "import json,sys;sys.path.insert(0,'.');"
                                     "from bench.models.mn5_components import lokinfer;"
                                     f"print('RESULT'+json.dumps(lokinfer(json.loads({a.kw!r}))))"],
                                    cwd=ROOT, capture_output=True, text=True)
                if "RESULT" not in ch.stdout:
                    print(ch.stderr[-3000:], file=sys.stderr)
                    raise SystemExit("lokinfer session failed")
                res = json.loads(ch.stdout.split("RESULT")[-1])
            elif eng == "cpp":
                ch = subprocess.run([sys.executable, "-c", "import json,sys;sys.path.insert(0,'.');"
                                     "from bench.models.mn5_components import cpp;"
                                     "print('RESULT'+json.dumps(cpp()))"], cwd=ROOT, capture_output=True, text=True)
                if "RESULT" not in ch.stdout:
                    print(ch.stderr[-3000:], file=sys.stderr)
                    raise SystemExit("cpp session failed")
                res = json.loads(ch.stdout.split("RESULT")[-1])
            else:
                res = llamacpp()
            for row in res:
                line = json.dumps({"round": rnd, "engine": eng, **{k: round(v, 3) if isinstance(v, float) else v
                                                                     for k, v in row.items()}})
                print(line, flush=True)
                if a.out:
                    with open(a.out, "a") as f:
                        f.write(line + "\n")


if __name__ == "__main__" and sys.argv[1:2] != ["--table"]:
    main()


def table(path: str) -> None:
    """Median per (engine, request, field) over the rounds of a --out file, side by side."""
    import statistics
    rows = [json.loads(x) for x in open(path)]
    keys: dict = {}
    for r in rows:
        for k, v in r.items():
            if isinstance(v, (int, float)) and k != "round":
                keys.setdefault((r["req"], k), {}).setdefault(r["engine"], []).append(v)
    for (req, k), d in sorted(keys.items()):
        cell = {e: statistics.median(v) for e, v in d.items()}
        print(f"{req:28s} {k:28s} " + "  ".join(f"{e} {cell[e]:.3f}" for e in sorted(cell)))


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[1] == "--table":
    table(sys.argv[2])
