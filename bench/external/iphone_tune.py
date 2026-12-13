"""iPhone kernel tuner: many option arms x many cases in ONE LokiHost session, our kernels only (no MLX app swap).

Per case the float inputs are generated on the phone (remote.Generated, seeded: no upload), one module is compiled + loaded per arm,
then R rounds run every arm back to back in rotated order (A B C, B C A, ...) with short time-based windows, so heat and
clock drift hit all arms alike. Reports per arm the median ms and the median per-round ratio vs arm 0 (the baseline).
With --ref sweep.jsonl (bench/l1/run_iphone.py rows) it also prints the estimated ratio vs MLX:
(arm ms, this session) / (MLX's BEST recorded ms of that cell over nominal / fair rows) -- MLX is not re-run. 2026-12-10:
was (arm / baseline) x (recorded median ratio), which carried the recorded rows' thermal noise (a hot "ours" row made a
1.0x arm read 1.5x vs MLX); throttling only slows a run, so the best row is the cleanest. Confirm flips with
run_iphone.py on the flipped cells only.

    scripts/lk-lock /tmp/lokinfer-phone.lock .venv/bin/python bench/external/iphone_tune.py \
        --arms '[{}, {"f16.attn_tensor_variant": "blkpqf"}]' [--rounds 5] [--ref OUT.jsonl] case [case ...]

Cases and the base options are bench/external/iphone_kernel_race.py's (build / options_for); an arm's keys override them.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench" / "external"))
import iphone_kernel_race as R  # noqa: E402
import lokinfer as lk  # noqa: E402
from lokinfer import localconfig  # noqa: E402
from lokinfer.remote import Generated, RemoteDevice  # noqa: E402

OK = ("nominal", "fair")


def ref_ratios(path):
    out = {}
    if path and Path(path).exists():
        for ln in Path(path).read_text().splitlines():
            if ln.strip():
                r = json.loads(ln)
                if r.get("mlx_ms") and all(t in ("nominal", "fair") for t in (r.get("thermal") or ["nominal"])):
                    out.setdefault(r["icase"], []).append(r["mlx_ms"])
    return {k: min(v) for k, v in out.items()}


def tune_case(dev, case, arms, rounds, window_s, refs):
    fn, a, warm, iters, *ty = R.build(case)
    ty = ty[0] if ty else [None] * len(a)
    types = [t_ or R.T(v) for v, t_ in zip(a, ty)]
    # float inputs are generated ON the phone from a seed (remote.Generated: nothing crosses the cable; normal with the
    # same mean / std as the Mac-side array, so softmax statistics stay realistic); ints (ids, positions) are tiny and
    # sent as is; mutable inputs (KV caches) must be device tensors (written once)
    ins, owned = [], []
    for j, (v, t_) in enumerate(zip(a, ty)):
        v = np.ascontiguousarray(v)
        if isinstance(t_, lk.MutableType):
            t = dev.alloc_tensor(v.dtype, v.shape)
            dev.write_tensor(t, v)
            ins.append(t)
            owned.append(t)
        elif v.dtype.kind == "f" and v.size >= 4096:
            x = v.astype(np.float32)
            ins.append(R.gen_input(v, j))
        else:
            ins.append(v)
    mids = []
    for arm in arms:
        o = dict(R.options_for(case))
        # scoped arm keys apply to their graph's cases (as options_for resolves the json's): encoder: / generate: (LM)
        g = "encoder:" if case.startswith(("qenc", "qenk", "qwattn")) else "generate:"
        o.update({k: v for k, v in arm.items() if ":" not in k})
        o.update({k.split(":", 1)[1]: v for k, v in arm.items() if k.startswith(g)})
        mids.append(dev.load(lk.compile(fn, input_types=types, options=o)))
    # probe on arm 0 -> per-window call counts (the same for every arm: equal GPU work per window)
    _, _, probe = dev.run2(mids[0], ins, return_outputs=False, warmup=2, iters=3)
    t = max(float(np.median(np.asarray(probe) / 1e9)), 1e-5)
    n = max(10, int(np.ceil(window_s / t)))
    for m in mids:  # warm-up: >= 1 s total, every arm (also compiles pipelines)
        dev.run2(m, ins, return_outputs=False, warmup=max(2, int(np.ceil(1.0 / t / len(mids)))), iters=1)
    ms = [[] for _ in arms]
    hot = 0
    for r in range(rounds):
        tw = time.time()
        while dev.state().get("thermal") not in OK and time.time() - tw < 120:
            hot += 1
            time.sleep(3)
        order = [(r + j) % len(arms) for j in range(len(arms))]
        for j in order:
            _, _, times = dev.run2(mids[j], ins, return_outputs=False, warmup=max(2, n // 10), iters=n)
            ms[j].append(float(np.median(np.asarray(times) / 1e6)))
    for m in mids:
        dev.free_model(m)
    for t_ in owned:
        dev.free_tensor(t_)
    base = ms[0]
    ref = refs.get(case)
    for j, arm in enumerate(arms):
        rr = [x / b for x, b in zip(ms[j], base)]
        rel = statistics.median(rr)
        spread = (max(rr) - min(rr)) / 2 if len(rr) > 1 else 0.0
        est = f"  est vs MLX {statistics.median(ms[j]) / ref:.3f}" if ref else ""
        print(f"tune {case:22s} arm{j} {statistics.median(ms[j]):8.3f} ms  x{rel:.3f} +-{spread:.3f}{est}  "
              f"{json.dumps(arm) if arm else '(baseline)'}", flush=True)
    if hot:
        print(f"  ({hot} thermal waits)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="[{}]", help="JSON list of option dicts; arm 0 = baseline")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--window", type=float, default=0.4, help="seconds of timed calls per arm per round")
    ap.add_argument("--ref", default=None, help="run_iphone.py rows (ours / MLX ratios) for estimated MLX ratios")
    ap.add_argument("cases", nargs="+")
    a = ap.parse_args()
    arms = json.loads(a.arms)
    refs = ref_ratios(a.ref)
    host = f"{localconfig.require('iphone_udid')}.coredevice.local"

    def connect():
        try:
            return RemoteDevice.connect(host, timeout=600.0, retries=1)
        except Exception:  # noqa: BLE001 - LokiHost not running: start it
            import subprocess
            subprocess.run([sys.executable, str(ROOT / "scripts" / "iphone_wait_nominal.py")], cwd=ROOT, check=True)
            return RemoteDevice.connect(host, timeout=600.0)
    dev = connect()
    print("device:", {k: dev.state().get(k) for k in ("device", "thermal", "build")}, flush=True)
    t0 = time.time()
    for case in a.cases:
        try:
            tune_case(dev, case, arms, a.rounds, a.window, refs)
        except Exception as e:  # noqa: BLE001 - 2026-12-10: a dropped connection ("Operation timed out") made every later
            import traceback  # case fail: reconnect, retry once
            fr = [f"{x.name}:{x.lineno}" for x in traceback.extract_tb(e.__traceback__)[-4:]]
            print(f"tune-error {case} {type(e).__name__}: {str(e)[:200]} at {' < '.join(reversed(fr))} "
                  f"({time.strftime('%H:%M:%S')})", flush=True)
            try:
                dev = connect()
                tune_case(dev, case, arms, a.rounds, a.window, refs)
            except Exception as e2:  # noqa: BLE001
                print(f"tune-error {case} (retry) {type(e2).__name__}: {str(e2)[:200]}", flush=True)
                try:
                    dev = connect()
                except Exception:  # noqa: BLE001
                    pass
    print(f"done: {len(a.cases)} cases x {len(arms)} arms in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
