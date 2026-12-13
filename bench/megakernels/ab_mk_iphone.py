"""Llama-3.2-1B decode step on the iPhone GPU: the megakernel vs lokinfer's per-op decode graph, A/B in ONE LokiHost
session (docs/megakernels/llama3-1b-iphone-plan.md section 6, the fast loop; the method of bench/external/iphone_tune.py
for whole decode steps).

Both arms are the token-in / token-out step (the certified LM head after the layers) over the SAME device KV cache
(synthetic rows, no prefill: every call rewrites row C with the same bits). Per context, R rounds run the arms back to
back in rotated order (A B, B A, ...), each a device-timed RUN2 window (warm-up + iterations: no cable in the
measurement); reported: per arm the median of the round medians, and the median per-round ratio megakernel / graph.

    scripts/lk-lock /tmp/lokinfer-phone.lock .venv/bin/python bench/megakernels/ab_mk_iphone.py [--contexts 128 1536 8320]
        [--rounds 5] [--iters 40] [--warm 20] [--opt key=value ...] [--out perf/megakernels/<file>.jsonl] [--label v0]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "megakernels"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contexts", nargs="+", type=int, default=[128, 1536, 8320])
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--warm", type=int, default=20)
    ap.add_argument("--opt", nargs="*", action="extend", default=[], help="runtime option overrides for the megakernel arm key=value")
    ap.add_argument("--out", default=None)
    ap.add_argument("--label", default="v0")
    ap.add_argument("--no-check", action="store_true", help="skip the token check (diagnosis settings, e.g. mk.skip_phases)")
    ap.add_argument("--normed", action="store_true",
                    help="diagnosis: the megakernel arm stops at the final normed row (no LM head: the certified head's "
                         "cost depends on the data, so garbage rows from mk.skip_phases would time the head); implies "
                         "--no-check")
    a = ap.parse_args()
    if os.path.exists("/tmp/lokinfer-phone-disabled"):
        raise SystemExit("iPhone disabled by the user: " + open("/tmp/lokinfer-phone-disabled").read().strip())
    from lokinfer import localconfig
    from lokinfer.megakernels import llama3_1b as MK1
    from lokinfer.remote import RemoteDevice
    from models.llama3 import model as M
    from test_mk_llama3_1b_step import _kv

    sd = M.load_weights("1b")
    opts = M.runtime_options("iphone-gpu")
    c = M._consts(sd, "gpu")
    dev = RemoteDevice.connect(f"{localconfig.require('iphone_udid')}.coredevice.local", timeout=900.0)
    t0 = time.time()
    arms = {"graph": dev.load(M.build_generate(sd, "1b", "gpu", "opt", options=opts, token_io=True)),
            "mk": dev.load(MK1.build_decode(c, dict(opts, **dict(o.split("=", 1) for o in a.opt)),
                                           out="normed" if a.normed else "token"))}
    a.no_check = a.no_check or a.normed
    print(f"loaded both arms ({time.time() - t0:.0f} s); device {dev.state()}", flush=True)
    rows = []
    for ctx in a.contexts:
        kv = dev.alloc_tensor(np.float16, (16, 2, ctx + 1, 512))
        dev.write_tensor(kv, _kv(ctx, seed=ctx))
        ins = [np.array([9906], np.int64), np.array([ctx], np.int64), kv]
        toks = {k: int(np.asarray(dev.run2(m, ins)[0][0]).reshape(-1)[0]) for k, m in arms.items()} if not a.no_check else {}
        assert a.no_check or toks["mk"] == toks["graph"], f"C={ctx}: token {toks['mk']} != {toks['graph']}"
        per = {k: [] for k in arms}
        ratios = []
        for r in range(a.rounds):
            order = list(arms) if r % 2 == 0 else list(reversed(arms))
            got = {}
            for k in order:
                _, _, times = dev.run2(arms[k], ins, return_outputs=False, warmup=a.warm, iters=a.iters)
                got[k] = float(np.median(np.asarray(times) / 1e6))
                per[k].append(got[k])
            ratios.append(got["mk"] / got["graph"])
            print(f"  C={ctx} round {r}: graph {got['graph']:.3f} ms  mk {got['mk']:.3f} ms  "
                  f"x{got['graph'] / got['mk']:.3f}  ({dev.state().get('thermal')})", flush=True)
        dev.free_tensor(kv)
        row = {"label": a.label, "context": ctx, "graph_ms": statistics.median(per["graph"]),
               "mk_ms": statistics.median(per["mk"]), "ratio_mk_over_graph": statistics.median(ratios),
               "spread": max(ratios) - min(ratios), "rounds": a.rounds, "iters": a.iters,
               "thermal": dev.state().get("thermal"), "opts": a.opt, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        rows.append(row)
        print(f"C={ctx}: graph {row['graph_ms']:.3f} ms, megakernel {row['mk_ms']:.3f} ms, speedup "
              f"x{1 / row['ratio_mk_over_graph']:.3f} (per-round ratio spread {row['spread']:.3f})", flush=True)
    for m in arms.values():
        dev.free_model(m)
    dev.close()
    if a.out:
        with open(a.out, "a") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
