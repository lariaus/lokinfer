"""S10 L1 race (Qwen3-ASR Mac): the LM prefill GEMMs at mid M, scored in time AND energy.

The four LM layer GEMMs exactly as the model runs them (weights f16 [N, K], plain f16, no w12):
  qkv   rmsnorm_gemm_nk_opt          K 2048 -> N 4096 (q 2048 + k 1024 + v 1024)
  o     gemm_add_nk_opt              K 2048 -> N 2048 (+ residual)
  gu    rmsnorm_gemm_swiglu_nk_opt   K 2048 -> 2 x 6144 (gate ; up) -> N 6144
  down  gemm_add_nk_opt              K 6144 -> N 2048 (+ residual)
at M in {150, 250, 400} (prefill rows of the E2E scenarios: clip-10s .. clip-30s, ctx-short, tts-dictation, the
dictation-growing steps), for runtime-option arms (tiles, split-K, double buffer: research-asr-e2e/s10-prefill-mid-m.md).

Why energy: our prefill is fast but hot (38 W); the firmware averages GPU power over ~300 ms, so the next request of a
back-to-back pair runs two DVFS states lower (1398 -> 1236 MHz) and loses TTFT to a cooler engine (diary
qwen3-asr-f16-mac-gpu.md 2026-12-09). A tile that costs +2 % time but -15 % J can win E2E.

One process per (arm, case, M) under `prof-lokinfer power` (an in-process sweep of several big graphs can slow every
variant: docs/how-to-port-model-details.md step 14), Mac warm-up >= 1 s, >= 30 runs / >= 2 s, median; R chained calls
per graph so a call is >= ~5 ms (sustained clock). J per GEMM = busy GPU W x ms. scripts/mac_wait_cool.py once per
(case, M), 8 s idle before every child (~96 cells: ~30 min). Run under /tmp/lokinfer-macbench.lock with a quiet Mac.

  PYTHONPATH=python:. .venv/bin/python bench/kernels/race_qwen_prefill_gemm.py [--m 150,250,400]
      [--cases qkv,o,gu,down] [--arms base,mlx64,...] [--out perf/s10-prefill-gemm-race.json]
  child: ... race_qwen_prefill_gemm.py --child --arm NAME --case CASE --m M
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QWEN_MAC = json.loads((ROOT / "models" / "qwen3_asr" / "runtime_options.json").read_text())["mac-gpu"]

# Arms = runtime settings on top of the model's tuned Mac settings (its LM sections: no "encoder:" keys).
BASE = {k: v for k, v in QWEN_MAC.items() if not k.startswith(("_", "encoder:"))}
ARMS = {
    "base": {},                                                     # 32x32x32_2x2 below 1536 rows + split-K 1024
    "nosplitk": {"f16.steel_splitk": "0"},
    "small_32x32x16": {"f16.steel_small": "32x32x16_2x2"},
    "small_64x32x32": {"f16.steel_small": "64x32x32_2x2"},
    "small_64x64x16": {"f16.steel_small": "64x64x16_2x2"},        # MLX's 's'-class tile
    "small_64x64x32": {"f16.steel_small": "64x64x32_2x2"},
    "big64_db": {"f16.steel_big_min_rows": "128", "f16.gemm_db": "1"},  # double-buffered 64x64 K loop
    "own_48x48": {"f16.gemm_own": "1", "f16.gemm_own_tile": "48x48", "f16.steel_big_min_rows": "128"},
    # split-K takes over when K >= its threshold (down: K 6144) and ignores f16.steel_small, so on down the small_*
    # arms above equal base (race 2026-12-09: all 0.869 ms at M 247); these turn split-K off to test the tiles there
    "splitk512": {"f16.steel_splitk": "512"},                      # split only when the 32x32 grid < 512 tgs
    "nsk_32x32x16": {"f16.steel_splitk": "0", "f16.steel_small": "32x32x16_2x2"},
    "nsk_64x32x32": {"f16.steel_splitk": "0", "f16.steel_small": "64x32x32_2x2"},
    "nsk_64x64x16": {"f16.steel_splitk": "0", "f16.steel_small": "64x64x16_2x2"},
    "nsk_64x64x32": {"f16.steel_splitk": "0", "f16.steel_small": "64x64x32_2x2"},
}
CASES = {"qkv": (2048, 4096), "o": (2048, 2048), "gu": (2048, 6144), "down": (6144, 2048)}


def child(arm: str, case: str, m: int) -> None:
    import numpy as np
    sys.path.insert(0, str(ROOT / "bench" / "models"))
    from bench_kokoro import timeit  # noqa: E402
    import lokinfer as lk
    from lokinfer.ops import f16_gpu as F
    k, n = CASES[case]
    r = np.random.default_rng(0)
    f16 = lk.f16
    x = (r.standard_normal((m, k)) * 1.0).astype(np.float16)
    g = (1 + 0.1 * r.standard_normal(k)).astype(np.float16)
    nw = 2 * n if case == "gu" else n
    w = (r.standard_normal((nw, k)) / np.sqrt(k)).astype(np.float16)
    res = r.standard_normal((m, n)).astype(np.float16)
    if case == "qkv":
        fn, ins = (lambda x, g, w: F.rmsnorm_gemm_nk_opt_f16_gpu(x, g, w)), [x, g, w]
    elif case == "gu":
        fn, ins = (lambda x, g, w: F.rmsnorm_gemm_swiglu_nk_opt_f16_gpu(x, g, w)), [x, g, w]
    else:
        fn, ins = (lambda x, w, r_: F.gemm_add_nk_opt_f16_gpu(x, w, r_)), [x, w, res]
    types = [lk.TensorType(f16, list(a.shape)) for a in ins]
    opts = {**BASE, **ARMS[arm]}

    def build(reps):
        def wrapped(*xs):
            gx = [lk.ops.to_gpu(a) for a in xs]
            outs = [fn(*gx) for _ in range(reps)]
            return tuple(lk.ops.to_cpu(o) for o in outs)
        return lk.compile(wrapped, input_types=types, options=opts)

    li = [lk.from_numpy(a) for a in ins]
    t1 = timeit(lambda: build(1)(*li), min_warm_s=0.3, min_run_s=0.5)["median_ms"]
    reps = int(min(8, max(1, np.ceil(5.0 / t1))))
    mdl = build(reps)
    t = timeit(lambda: mdl(*li), min_warm_s=1.0, min_run_s=2.0)["median_ms"] / reps
    print(f"RESULT {json.dumps({'arm': arm, 'case': case, 'm': m, 'ms': round(t, 4), 'reps': reps})}", flush=True)


def parse_power(text: str) -> dict:
    """prof-lokinfer power's 'busy' line: state, MHz, active %, W, ... (first numeric fields)."""
    for line in text.splitlines():
        if line.strip().startswith("busy"):
            f = line.split()
            try:
                return {"mhz": float(f[1]), "active_pct": float(f[2].rstrip("%")), "w": float(f[3])}
            except (IndexError, ValueError):
                pass
    return {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--arm", default="base")
    ap.add_argument("--case", default="qkv")
    ap.add_argument("--m", default="150,250,400")
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--out", default=str(ROOT / "perf" / "s10-prefill-gemm-race.json"))
    a = ap.parse_args()
    if a.child:
        child(a.arm, a.case, int(a.m))
        return
    rows = []
    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'python'}:{ROOT}"}
    for m in [int(x) for x in a.m.split(",")]:
        for case in a.cases.split(","):
            subprocess.run([sys.executable, str(ROOT / "scripts" / "mac_wait_cool.py")], stdout=subprocess.DEVNULL)
            for arm in a.arms.split(","):
                time.sleep(8)  # the 8 s idle that recovers the sustained-load slowdown (LOKINFER_BENCH_COOL_S, I4.48)
                t0 = time.time()
                p = subprocess.run(["prof-lokinfer", "power", "--", sys.executable, __file__, "--child", "--arm", arm,
                                    "--case", case, "--m", str(m)], capture_output=True, text=True, env=env)
                out = p.stdout + p.stderr
                mres = re.search(r"RESULT (\{.*\})", out)
                if not mres:
                    print(f"M={m} {case:5s} {arm:16s} FAILED: {out.strip().splitlines()[-1:] }", flush=True)
                    rows.append({"arm": arm, "case": case, "m": m, "error": out[-400:]})
                    continue
                row = {**json.loads(mres.group(1)), **parse_power(out)}
                if "w" in row:
                    row["mj"] = round(row["w"] * row["ms"], 3)  # W x ms = mJ per GEMM
                rows.append(row)
                print(f"M={m} {case:5s} {arm:16s} {row['ms']:8.4f} ms  {row.get('w', float('nan')):6.2f} W  "
                      f"{row.get('mj', float('nan')):7.2f} mJ  {row.get('mhz', 0):5.0f} MHz  ({time.time() - t0:.0f} s)",
                      flush=True)
    Path(a.out).write_text(json.dumps({"date": time.strftime("%Y-%m-%dT%H:%M"), "base_options": BASE, "arms": ARMS,
                                       "rows": rows}, indent=1) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
