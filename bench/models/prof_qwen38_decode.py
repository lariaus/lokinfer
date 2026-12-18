"""Qwen3.8 27B L2 diagnosis (2026-12-18): where does one forward pass spend its time? For each case:

  e2e / busy / buffers / cb gaps   lokinfer.prof.overhead.measure (no per-kernel timestamps: the clean numbers)
  counts                           gpu_counts() over one call: commits, dispatches, barriers
  kernels                          profile level 1: per-kernel GPU [start, end]; sum vs span, GPU time per op name
                                   (top N), the largest GPU gaps between consecutive kernels

    scripts/lk-lock /tmp/lokinfer-bigmodel.lock .venv/bin/python bench/models/prof_qwen38_decode.py
        [--case "decode C=1024" "prefill 16" ...] [--opts '{"key": "value"}'] [--top 25]
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "bench"), str(ROOT / "bench" / "models")]
from bench_qwen38_baselines import golden  # noqa: E402

from lokinfer import _lokinfer as C  # noqa: E402
from lokinfer.prof.overhead import measure, summarize  # noqa: E402


def profile(mod, call, iters=3):
    exe = mod._exe
    exe.take_profile()
    exe.set_profile(1, False)
    for _ in range(iters):
        call()
    exe.set_profile(0)
    raw = json.loads(exe.take_profile())
    names = {o[0]: o[1] for o in raw["ops"]}
    c = raw["calls"][-1]
    ks = sorted(c["kernels"], key=lambda k: k[3])
    per = collections.defaultdict(lambda: [0, 0.0])
    for k in ks:
        p = per[names.get(k[0], "?")]
        p[0] += 1
        p[1] += (k[4] - k[3]) / 1e3
    ksum = sum(k[4] - k[3] for k in ks) / 1e3
    span = (ks[-1][4] - ks[0][3]) / 1e3
    gaps = sorted((((ks[i + 1][3] - ks[i][4]) / 1e3, names.get(ks[i][0]), names.get(ks[i + 1][0]))
                   for i in range(len(ks) - 1)), reverse=True)
    # host side: encode time per kernel (cpu_t1 - cpu_t0), host gaps between consecutive encodes, events
    kc = sorted(c["kernels"], key=lambda k: k[1])
    enc = sum(k[2] - k[1] for k in kc) / 1e3
    waits = sum(k[6] for k in kc if len(k) > 6 and k[6] and k[6] > 0) / 1e3
    hgaps = sorted((((kc[i + 1][1] - kc[i][2]) / 1e3, names.get(kc[i][0]), names.get(kc[i + 1][0]))
                    for i in range(len(kc) - 1)), reverse=True)
    ev = collections.Counter(e[1] for e in c.get("events", []))
    evt = collections.defaultdict(float)
    for e in c.get("events", []):
        evt[e[1]] += (e[3] - e[2]) / 1e3
    host = {"encode_us": enc, "wait_us": waits, "first_us": kc[0][1] / 1e3, "last_us": kc[-1][2] / 1e3,
            "hgaps": hgaps, "events": dict(ev), "event_us": dict(evt)}
    return {"host": host, "kernels": len(ks), "sum_us": ksum, "span_us": span, "per_op": per, "gaps": gaps,
            "gap_sum_us": sum(max(g[0], 0) for g in gaps), "total_ns": c.get("total_ns")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", nargs="+", default=["decode C=1024"])
    ap.add_argument("--opts", default="{}")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--series", type=int, default=0, help="per-call wall / GPU / heat / paging for N calls")
    ap.add_argument("--settle", type=float, default=0.0, help="idle seconds after the untimed prefill")
    ap.add_argument("--quiet", action="store_true", help="series back to back (no sensor reads between calls), walls "
                    "printed at the end")
    ap.add_argument("--tail", type=int, default=0, help="--quiet: also the median of the last N calls (the capped "
                    "steady state: the GPU clock drops after ~1 s of back-to-back decode)")
    ap.add_argument("--gaps", default="0", help="--quiet: comma list of idle ms between calls, one series each")
    ap.add_argument("--plain", action="store_true", help="series without command-buffer time recording (wall only)")
    ap.add_argument("--series-only", action="store_true", help="the series right after the prefill (+ settle), nothing else")
    a = ap.parse_args()
    from models.qwen38 import model as M
    long_ids = golden("long")["prompt"].astype(np.int64)
    ids_of = lambda n: np.ascontiguousarray(np.resize(long_ids, n))  # noqa: E731
    sd = M.load_weights()
    opts = {**M.runtime_options("mac-gpu"), **json.loads(a.opts)}
    gen = M.build_generate(sd, "opt", options=opts)
    sd.clear()  # the graph holds the GPU copies: no second (memory-mapped) host copy of the weights
    for case in a.case:
        kind, arg = case.split(" ")
        if kind == "prefill":
            ids = ids_of(int(arg))
            st = M.state(len(ids))
            call = lambda: M.forward_logits(gen, ids, 0, st)  # noqa: E731
        else:
            n = int(arg.split("=")[1])
            ids = ids_of(n)
            st = M.state(n + 1)
            for s in range(0, n, M.PREFILL_CHUNK):
                M.forward_logits(gen, ids[s:s + M.PREFILL_CHUNK], s, st)
            tok = np.array([1234], np.int64)
            call = lambda: M.forward_logits(gen, tok, n, st)  # noqa: E731
        import statistics
        import time
        if a.settle > 0:
            time.sleep(a.settle)
        for _ in range(0 if a.series_only else 5):
            call()

        def wall(n=15, rec=False):
            if rec:
                C.gpu_record_cb_times(True)
            ts = []
            for _ in range(n):
                t = time.perf_counter()
                call()
                ts.append(time.perf_counter() - t)
            if rec:
                C.gpu_take_cb_times()
                C.gpu_record_cb_times(False)
            return statistics.median(ts) * 1e3
        if not a.series_only:
            print(f"{case}: wall median plain {wall():.2f} ms, cb-recording {wall(rec=True):.2f} ms, "
                  f"plain {wall():.2f} ms", flush=True)
        if a.series:  # per call: wall, GPU busy, die temperature (is the slowdown heat?)
            sys.path.insert(0, str(ROOT / "scripts"))
            from mac_soc_temp import die_max, pressure_level
            C.gpu_record_cb_times(not a.plain)
            C.gpu_take_cb_times()
            for gap in (float(g) for g in a.gaps.split(",")) if a.quiet else ():
                ws = []
                for i in range(a.series):
                    t = time.perf_counter()
                    call()
                    ws.append((time.perf_counter() - t) * 1e3)
                    if gap > 0:
                        time.sleep(gap / 1e3)
                tail = f", tail{a.tail} {statistics.median(ws[-a.tail:]):.1f} ms" if a.tail else ""
                print(f"  gap {gap} ms: median {statistics.median(ws):.1f} ms{tail}", flush=True)
                for i in range(0, a.series, 10):
                    print(f"  calls {i:3d}+: " + " ".join(f"{w:5.1f}" for w in ws[i:i + 10]), flush=True)
            for i in range(0 if a.quiet else a.series):
                t = time.perf_counter()
                call()
                w = (time.perf_counter() - t) * 1e3
                cbs = C.gpu_take_cb_times()
                busy = sum(c[1] - c[0] for c in cbs) * 1e3
                if i % 5 == 0 or i == a.series - 1:
                    print(f"  call {i:3d}: wall {w:6.2f} ms, gpu {busy:6.2f} ms, die {die_max():5.1f} C, "
                          f"pressure {pressure_level()}", flush=True)
            C.gpu_record_cb_times(False)
        if a.series_only:
            continue
        s = summarize(measure(call, 10, C.host_time, C.gpu_record_cb_times, C.gpu_take_cb_times))
        c0 = C.gpu_counts()
        call()
        c1 = C.gpu_counts()
        commits, residency, dispatches, barriers = (b - x for x, b in zip(c0, c1))
        p = profile(gen, call)
        print(f"{case}: e2e {s['e2e'] * 1e3:.2f} ms, cb busy {s['busy'] * 1e3:.2f} ms, buffers {s.get('buffers')}, "
              f"cb gaps {s['gaps'] * 1e3:.2f} ms", flush=True)
        print(f"  counts: {commits} commits, {dispatches} dispatches, {barriers} barriers, {residency} residency commits")
        print(f"  profiled call: {p['kernels']} kernels, sum {p['sum_us'] / 1e3:.2f} ms, span {p['span_us'] / 1e3:.2f} ms, "
              f"gaps between kernels {p['gap_sum_us'] / 1e3:.2f} ms")
        print(f"  largest gaps: " + "; ".join(f"{g:.0f} us {x} -> {y}" for g, x, y in p["gaps"][:5]))
        h = p["host"]
        print(f"  host: call {p['total_ns'] / 1e6:.2f} ms, first encode at {h['first_us'] / 1e3:.2f} ms, last encode end "
              f"{h['last_us'] / 1e3:.2f} ms, encode sum {h['encode_us'] / 1e3:.2f} ms, cpu waits {h['wait_us'] / 1e3:.2f} ms, "
              f"events {h['events']} ({', '.join(f'{k} {v / 1e3:.2f} ms' for k, v in h['event_us'].items())})")
        print(f"  largest host gaps: " + "; ".join(f"{g:.0f} us {x} -> {y}" for g, x, y in h["hgaps"][:5]))
        print(f"  GPU time per op (top {a.top}):")
        for name, (cnt, us) in sorted(p["per_op"].items(), key=lambda kv: -kv[1][1])[:a.top]:
            print(f"    {us / 1e3:8.2f} ms  {100 * us / p['sum_us']:5.1f} %  x{cnt:<4d} {name}")
        del st


if __name__ == "__main__":
    main()
