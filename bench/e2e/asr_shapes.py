"""Every kernel shape the Qwen3-ASR E2E scenarios run (S10 / S11 scorecards: "every E2E shape, never hand-picked").

Trace-driven, not derived by hand: each scenario runs once through the same lokinfer worker and requests as
bench/e2e/run.py (offline: every step of a growing scenario, cold; live: the StreamingTranscriber schedule pushed
without real-time pacing, which yields the same chunk schedule since push() computes each update synchronously) with
LOKINFER_PROFILE=2, which prints per exec call one row per kernel name + its int args (shapes + int attributes).
The rows are summed per scenario: op key -> calls. Shape frequency is kept because a shape's weight in the scorecard
is how often the E2E runs it (method: trace-driven kernel benchmarks, e.g. arXiv 2607.14541 "440 hot shapes from
production traces"; the guide's Llama 3 lesson: prefill chunks with their cached position, every decode position).

Decode positions are runtime values (not kernel int args): every decode step of a scenario shares one key. They are
added per scenario from the scenario files: "decode" = [first, last] KV position per request (isl .. isl + osl - 1;
one range per step of a growing scenario). Live: the per-update tail prefills show up as their own row counts.

Times in the trace are serialized-profile times (commit + wait per GPU kernel): ignored here, shapes only.
Run on a quiet machine is not needed for correctness, but it uses the GPU: never during a recorded run.

    PYTHONPATH=python:. .venv/bin/python bench/e2e/asr_shapes.py [--scenarios a,b] [--out perf/qwen3-asr-shapes.json]

Text models too (2026-12-19, G26X.2): --model <text model id> traces the text scenarios the same way bench/e2e/run.py
times them (cold runs with ignore_eos + osl; multiturn-warm primes the history first, then the timed turn reuses it):
    .venv/bin/python bench/e2e/asr_shapes.py --model gemma-4-26b-a4b-it-qat-q4_0 --out perf/gemma4-26b-e2e-shapes.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bench.e2e import scenarios as S  # noqa: E402
from bench.e2e.run import ProcWorker, engines_registry, knobs_for  # noqa: E402

MODEL = "qwen3-asr-1.7b"
DECODE_MARK = " [decode]"  # text models: rows of the decode-step graph (counts scaled to osl - 1 steps)
ROW = re.compile(r"^\s+[\d.]+ ms\s+[\d.]+%\s+x(\d+)\s+(.+)$")


def trace(s: dict, kn: dict, log: Path, model: str = MODEL, decode_scale: int = 0) -> Counter:
    reg = engines_registry()["lokinfer"]
    cmd = [c.replace("{python}", sys.executable) for c in reg["cmd"]]
    err = open(log, "w")
    w = ProcWorker.__new__(ProcWorker)  # ProcWorker's protocol, stderr (the profile rows) to the log
    w.name = "lokinfer"
    w.p = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True,
                           env={**os.environ, **(reg.get("env") or {}), "LOKINFER_PROFILE": "2"}, bufsize=1)
    try:
        w.call(cmd="load", model=model, knobs=kn)
        if not s.get("audio") and s.get("kind") != "live":  # text: one short warm-up so the trace skips first-call setup
            w.call(cmd="run", messages=s["messages"], kwargs=s.get("kwargs", {}), osl=2, cold=True)
        err.flush()
        mark = os.path.getsize(log)
        if not s.get("audio") and s.get("kind") != "live":  # text scenario (bench/e2e/run.py timed_run)
            if s["id"] == "multiturn-warm":
                w.call(cmd="prime", messages=s["messages"][:-1], kwargs=s.get("kwargs", {}))
                err.flush()
                mark = os.path.getsize(log)  # the primed history is not part of the timed turn
            # osl 2 = the prefill + ONE decode step: every decode step runs the same kernel shapes (only the KV
            # position changes, a runtime value added from the scenario as "decode"); under LOKINFER_PROFILE=2 a
            # step takes ~1.5 s (26B), so the full osl would take ~1 h for nothing. main() scales the T = 1 rows.
            w.call(cmd="run", messages=s["messages"], kwargs=s.get("kwargs", {}), osl=2,
                   cold=s["id"] != "multiturn-warm")
        elif s.get("kind") == "live":
            w.call(cmd="live", audio=s["_audio_path"], chunk_s=s["chunk_s"], unfixed_chunks=s["unfixed_chunks"],
                   unfixed_tokens=s["unfixed_tokens"], language=s["language"], context=s["context"],
                   max_new=s["max_new"], block_ms=s["block_ms"], speed=0.0)
        else:
            for q in ([{**s, **st} for st in s["steps"]] if s.get("steps") else [s]):
                w.call(cmd="run", audio=q["_audio_path"], messages=q["messages"],
                       assistant_prefix=q["assistant_prefix"], max_new=q["max_new"], cold=True)
    finally:
        w.close()
        err.close()
    blocks: list[Counter] = []  # one Counter per exec call ("lokinfer profile: call ..." header, then its rows)
    with open(log) as f:
        f.seek(mark)  # skip the load / warm-up calls
        for line in f:
            if line.startswith("lokinfer profile: call"):
                blocks.append(Counter())
                continue
            m = ROW.match(line)
            if m:
                if not blocks:
                    blocks.append(Counter())
                blocks[-1][m.group(2).strip()] += int(m.group(1))
    c = Counter()
    if decode_scale and len(blocks) > 1:  # text, osl 2: the last exec call is the one decode step
        for b in blocks[:-1]:
            c.update(b)
        for k, v in blocks[-1].items():
            c[k + DECODE_MARK] += v * decode_scale
    else:
        for b in blocks:
            c.update(b)
    return c


def decode_ranges(s: dict) -> list[list[int]]:
    """[first, last] KV position of the decode steps of each request of the scenario (offline only)."""
    if s.get("kind") == "live":
        return []
    return [[q["isl"], q["isl"] + q["osl"] - 1] for q in (s["steps"] if s.get("steps") else [s])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--scenarios", default="")
    ap.add_argument("--device", default="mac-gpu")
    ap.add_argument("--out", default="perf/qwen3-asr-shapes.json")
    ap.add_argument("--logdir", default="perf/e2e-raw/shapes")
    ap.add_argument("--annotate", action="store_true", help="only add the decode ranges to the existing file")
    a = ap.parse_args()
    want = set(filter(None, a.scenarios.split(",")))
    model = a.model
    scen = [s for s in S.load(model) if (not want or s["id"] in want)
            and (s.get("devices") == "all" or a.device in str(s.get("devices")))]
    kn = knobs_for("lokinfer", model, a.device)
    logdir = ROOT / a.logdir
    logdir.mkdir(parents=True, exist_ok=True)
    out_path = ROOT / a.out
    res = json.loads(out_path.read_text()) if out_path.exists() else {"model": model, "scenarios": {}}
    if a.annotate:
        for s in scen:
            if s["id"] in res["scenarios"]:
                res["scenarios"][s["id"]]["decode"] = decode_ranges(s)
        out_path.write_text(json.dumps(res, indent=1))
        print(f"annotated {len(scen)} scenarios -> {a.out}")
        return
    for s in scen:
        if s.get("audio") or s.get("kind") == "live":
            s["_audio_path"] = str(S.audio_file(model, s))
            for st in s.get("steps", []):
                st["_audio_path"] = str(S.audio_file(model, {"id": s["id"], "audio": s["audio"], **st}))
        t0 = time.time()
        text = not s.get("audio") and s.get("kind") != "live"
        c = trace(s, kn, logdir / f"{model}_{s['id']}.log", model, decode_scale=s["osl"] - 1 if text else 0)
        res["scenarios"][s["id"]] = {"kind": s.get("kind"), "device": a.device, "ops": dict(sorted(c.items())),
                                     "kernel_calls": sum(c.values()), "distinct": len(c),
                                     "decode": decode_ranges(s)}
        print(f"{s['id']}: {len(c)} distinct op shapes, {sum(c.values())} calls ({time.time() - t0:.0f} s)",
              flush=True)
        res["updated"] = time.strftime("%Y-%m-%dT%H:%M")
        out_path.write_text(json.dumps(res, indent=1))
    union = Counter()
    for v in res["scenarios"].values():
        union.update(v["ops"])
    res["union"] = {"distinct": len(union), "ops": dict(union.most_common())}
    out_path.write_text(json.dumps(res, indent=1))
    print(f"union: {len(union)} distinct op shapes over {len(res['scenarios'])} scenarios -> {a.out}")


if __name__ == "__main__":
    main()
