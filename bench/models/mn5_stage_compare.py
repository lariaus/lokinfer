"""MN5 L3.10: one pipeline stage at a time, lokinfer vs llama.cpp on the IDENTICAL request (fresh load each, one
request, engines alternated). Stage `decode-reads`: SSD expert reads per decode token from each engine's own counters
(llama.cpp: llama_moe_cache "ubatch <= 8" misses + uploaded MiB, logged when the worker exits; lokinfer: ExpertCache
loads by source while decoding, wasted prefetches).

    PYTHONPATH=. scripts/lk-lock /tmp/lokinfer-bigmodel.lock .venv/bin/python -u -m bench.models.mn5_stage_compare \
        --scenario answer-long --rounds 2
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bench.e2e.run import knobs_for  # noqa: E402


TRACE = {"delay": 0.0, "dir": None}


def trace_later(pid: int, name: str, tag: str) -> threading.Thread:
    """--trace: Metal System Trace of the engine's process for 10 s, TRACE['delay'] s after the request starts (inside
    decode), summarized by prof-lokinfer (stages 3-5: GPU busy, command buffers, gaps)."""
    def go():
        time.sleep(TRACE["delay"])
        r = subprocess.run(["sh", "tools/prof-lokinfer", "trace", f"pid:{pid}:{name}", "-t", "metal", "--time-limit", "10s"],
                           cwd=ROOT, capture_output=True, text=True)
        (Path(TRACE["dir"]) / f"{tag}.txt").write_text(r.stdout + r.stderr)
    t = threading.Thread(target=go)
    t.start()
    return t


def llamacpp(sc: dict, lkw: dict | None = None) -> dict:
    eng = json.loads((ROOT / "bench/e2e/workers/engines.json").read_text())["llamacpp"]
    env = {**os.environ, **eng.get("env_by_model", {}).get("mn5", {})}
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
        call(cmd="load", model="mn5", knobs=knobs_for("llamacpp", "mn5", "mac-gpu") | (lkw or {}))
        th = trace_later(p.pid, "", "llamacpp") if TRACE["dir"] else None
        r = call(cmd="run", messages=sc["messages"], kwargs=sc["kwargs"], osl=sc["osl"], cold=True)
        if th:
            th.join()
        p.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
        p.stdin.flush()
        p.wait(timeout=120)
        err.seek(0)
        log = err.read()
    m = re.search(r"ubatch <= 8: hits = (\d+), misses = (\d+).*?uploaded = ([\d.]+) MiB", log)
    io = re.search(r"direct I/O: ([\d.]+) MiB read", log)
    cp = re.search(r"large batches: (\d+) experts copied from the cache, ([\d.]+) MiB", log)
    hits, miss, up = int(m.group(1)), int(m.group(2)), float(m.group(3))
    n = sc["osl"] - 1  # decode steps after the first token (the prefill ubatches are > 8 rows)
    ttft = (r["t_first_emit"] - r["t_submit"]) / 1e6
    tpot = (r["t_last_emit"] - r["t_first_emit"]) / 1e6 / (r["n_out"] - 1)
    return {"engine": "llamacpp", "ttft_ms": ttft, "tpot_ms": tpot,
            "decode_hit_pct": 100 * hits / (hits + miss), "ssd_reads_per_tok": miss / n,
            "decode_MB_per_tok": up * 1.048576 / n, "direct_io_GB": float(io.group(1)) * 1.048576e-3 if io else None,
            # prefill (batches > 8 rows) = everything the direct I/O read minus the decode uploads
            "prefill_ssd_GB": (float(io.group(1)) - up) * 1.048576e-3 if io else None,
            "prefill_cache_copies": int(cp.group(1)) if cp else None}


def lokinfer(sc: dict, kw: dict | None = None) -> dict:
    from models.mn5 import pipeline as P
    p = P.Pipeline(mode="chat", overrides={"ctx.size": "8448"})
    p._model_kw = dict(getattr(p, "_model_kw", {}) or {}) | (kw or {})
    m = p.model
    c = m.cache
    st = {"mode": "prefill", "ssd": {"prefill": 0, "decode": 0}, "host": {"prefill": 0, "decode": 0},
          "pf": {"prefill": 0, "decode": 0}, "dec_calls": 0, "uniq": 0}
    begin = c.begin

    snap = [c.ssd_loads, c.host_loads, c.pf_reads]

    def credit():  # every load since the last begin() (demand, prefetch or ring) goes to the mode of that block
        for i, key in enumerate(("ssd", "host", "pf")):
            v = (c.ssd_loads, c.host_loads, c.pf_reads)[i]
            st[key][st["mode"]] += v - snap[i]
            snap[i] = v

    def b(mi, ids):
        credit()
        st["mode"] = "decode" if ids.ndim == 2 and ids.shape[0] == 1 else "prefill"
        if st["mode"] == "decode":
            st["dec_calls"] += 1
            st["uniq"] += len(set(ids.ravel().tolist()))
        return begin(mi, ids)

    c.begin = b
    w0 = c.pf_wasted
    r = p.generate(prompt_ids=sc["prompt_ids"], max_new=sc["osl"], temperature=0, ignore_eos=True, reuse=False)
    credit()
    n = st["dec_calls"] / len(m.moe_index)  # decode tokens that reached the MoE blocks
    out = {"engine": "lokinfer", "ttft_ms": r.stats["ttft_ms"], "tpot_ms": r.stats["tpot_ms"],
           "ssd_reads_per_tok": st["ssd"]["decode"] / n, "host_copies_per_tok": st["host"]["decode"] / n,
           "prefetches_per_tok": st["pf"]["decode"] / n, "wasted_pf_total": c.pf_wasted - w0,
           "experts_used_per_tok": st["uniq"] / n, "decode_MB_per_tok": st["ssd"]["decode"] / n * 3.342336,
           "prefill_ssd_reads": st["ssd"]["prefill"], "prefill_ssd_GB": st["ssd"]["prefill"] * 3.342336e-3, "prefill_host_copies": st["host"]["prefill"],
           "ids_sha": __import__("hashlib").sha256(str(r.tokens).encode()).hexdigest()[:12]}
    m.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="answer-long")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--engines", default="lokinfer,llamacpp")
    ap.add_argument("--trace", type=float, default=0.0, help="Metal System Trace 10 s from this many s into the request")
    ap.add_argument("--out", default="")
    ap.add_argument("--lkw", default="{}", help="llama.cpp knob overrides as JSON (e.g. '{\"moe_cache_cpu_share\": 0.2}')")
    ap.add_argument("--kw", default="{}", help="lokinfer Mn5 kwargs as JSON (A/B arms, e.g. '{\"prefetch\": false}')")
    a = ap.parse_args()
    if a.trace:
        TRACE.update(delay=a.trace, dir=a.out or tempfile.mkdtemp())
        print("traces ->", TRACE["dir"], flush=True)
    sc = json.loads((ROOT / f"bench/e2e/scenarios/mn5/{a.scenario}.json").read_text())
    engines = a.engines.split(",")
    for rnd in range(a.rounds):
        for eng in (engines if rnd % 2 == 0 else engines[::-1]):
            if eng == "lokinfer":  # in a child process: one model in memory at a time
                ch = subprocess.Popen([sys.executable, "-c", f"import json,sys;sys.path.insert(0,'.');"
                                       f"from bench.models.mn5_stage_compare import lokinfer;"
                                       f"print('READY',flush=True);"
                                       f"print('RESULT'+json.dumps(lokinfer(json.load(open('"
                                       f"bench/e2e/scenarios/mn5/{a.scenario}.json')), {a.kw!r} and json.loads({a.kw!r}))))"],
                                      cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
                th = None
                if TRACE["dir"]:  # the model loads first (~12 s): start the clock at the request
                    TRACE["delay"] = a.trace + 15
                    th = trace_later(ch.pid, "", "lokinfer")
                res = json.loads(ch.communicate()[0].split("RESULT")[-1])
                TRACE["delay"] = a.trace
                if th:
                    th.join()
            else:
                res = llamacpp(sc, json.loads(a.lkw))
            print(time.strftime("%T"), a.scenario, a.kw if eng == "lokinfer" else a.lkw, json.dumps({k: round(v, 2) if isinstance(v, float) else v
                                                               for k, v in res.items()}), flush=True)


if __name__ == "__main__":
    main()
