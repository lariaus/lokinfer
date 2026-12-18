"""Qwen3.8 27B UD-Q5_K_M baselines on the Mac GPU (docs/impl-notes/qwen38-27b-port-plan.md Q38.6): llama.cpp (master)
on the GGUF itself, MLX (mlx-lm qwen3_5) on bench/models/gguf_qwen38_to_mlx.py's checkpoint (Q8_0 / Q5_K / Q4_K exact
up to f16 scales; Q6_K and IQ4 requantized at the same bits, MLX has no group 16 / codebooks).

Cases (bench/perfdb.py DEFAULT_META "Qwen3.8-27B-UD-Q5_K_M"): "prefill T" = a T-token prompt at position 0, the
last row's logits; "decode C=n" = one greedy step at context n (the cache trimmed back to n after every timed step).
Each engine runs the way its own generate loop does:
  llama.cpp   llama-bench (pp T; tg 16 at depth n, ms per token), flash attention auto, -ngl 99
  MLX         mlx-lm: prefill = the faster of one call over the prompt and mlx-lm's two-pass generate_step; decode =
              model(token) + argmax (attention caches trimmed back; the GDN state has a fixed size)
Before timing, every engine must reproduce the golden greedy tokens' start on the short prompt.

    scripts/lk-lock /tmp/lokinfer-bigmodel.lock .venv/bin/python bench/models/bench_qwen38_baselines.py \\
        [--impl llama.cpp MLX] [--case ...] [--record]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
from lokinfer import localconfig  # noqa: E402

BASE = Path(localconfig.get("baselines_dir") or ".")
MODEL = "Qwen3.8-27B-UD-Q5_K_M"
GGUF = BASE / "models" / "qwen38" / "Qwen3.8-27B-UD-Q5_K_M.gguf"
MLXDIR = BASE / "models" / "qwen38" / "mlx-Qwen3.8-27B-UD-Q5_K_M"
LLAMACPP = BASE / os.environ.get("LOKINFER_LLAMACPP_DIR", "llama.cpp-master") / "build" / "bin"
REF = Path.home() / ".cache" / "lokinfer" / "qwen38" / "ref"
CASES = ["prefill 16", "prefill 128", "prefill 512", "prefill 2048", "decode C=128", "decode C=1024",
         "decode C=4096", "decode C=16384"]
EOS = (248046, 248044)
CHECK = 8  # golden tokens every engine must reproduce first (the rest may leave at an f16 near-tie)


def golden(case):
    return dict(np.load(REF / f"q5km_27b_{case}.npz"))


MLX_WORKER = r'''
import json, sys, time, statistics, os
import numpy as np
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
path, case_list, gold = sys.argv[1], json.loads(sys.argv[2]), json.loads(sys.argv[3])
model, tok = load(path)
long_ids = np.array(gold["long"], np.int64)
def ids_of(n): return mx.array(np.resize(long_ids, n).astype(np.int32))
def greedy(prompt, n):
    cache = make_prompt_cache(model)
    y = mx.array(np.array(prompt, np.int32))
    while y.size > 1:
        k = min(2048, y.size - 1)
        model(y[:k][None], cache=cache); mx.eval([c.state for c in cache]); y = y[k:]
    out = []
    for _ in range(n):
        t = mx.argmax(model(y[None], cache=cache)[:, -1, :], axis=-1); mx.eval(t)
        out.append(int(t.item())); y = t
        if out[-1] in (248046, 248044): break
    return out
got = greedy(gold["prompt"], len(gold["tokens"]))
same = next((i for i, (a, b) in enumerate(zip(got, gold["tokens"])) if a != b), min(len(got), len(gold["tokens"])))
print(f"CHECK MLX greedy = golden for {same} / {len(gold['tokens'])} tokens", flush=True)
assert same >= gold["check"], ("MLX: tokens differ from the golden", got[:16], gold["tokens"][:16])
def timeit(fn, after=lambda: None):
    t = time.perf_counter(); fn(); first = time.perf_counter() - t; after()
    w0 = time.perf_counter(); n = 1
    warm = float(os.environ.get('LOKINFER_BENCH_WARM_S', '1.0'))  # see bench_qwen3asr_baselines.timeit
    while n < 2 or time.perf_counter() - w0 < warm: fn(); after(); n += 1
    ts = []; t0 = time.perf_counter()
    while len(ts) < 7 or (len(ts) < 30 and time.perf_counter() - t0 < 2.0) or (first > 10 and len(ts) < 3):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t); after()
        if first > 10 and len(ts) >= 3: break
    return {"median_ms": statistics.median(ts) * 1e3, "min_ms": min(ts) * 1e3, "runs": len(ts)}
for c in case_list:
    kind, arg = c.split(" ")
    mx.clear_cache()
    if kind == "prefill":
        y = ids_of(int(arg))
        def two_pass():
            cache = make_prompt_cache(model); r = y
            while r.size > 1:
                k = min(2048, r.size - 1); model(r[:k][None], cache=cache); mx.eval([cc.state for cc in cache]); r = r[k:]
            t = mx.argmax(model(r[None], cache=cache)[:, -1, :], axis=-1); mx.eval(t)
        def one_pass():
            cache = make_prompt_cache(model)
            t = mx.argmax(model(y[None], cache=cache)[:, -1, :], axis=-1); mx.eval(t)
        a, b = timeit(two_pass), timeit(one_pass)
        res = min(a, b, key=lambda r: r["median_ms"])
        res["mode"] = "one pass" if res is b else "mlx-lm two pass"
    else:
        n = int(arg.split("=")[1]); y = ids_of(n)
        cache = make_prompt_cache(model)
        for s in range(0, n, 2048):
            model(y[s:s + 2048][None], cache=cache); mx.eval([cc.state for cc in cache])
        t1 = mx.array([[1234]], dtype=mx.int32)
        def fn():
            t = mx.argmax(model(t1, cache=cache)[:, -1, :], axis=-1); mx.eval(t)
        def after():
            for cc in cache:
                if cc.is_trimmable(): cc.trim(1)
        res = timeit(fn, after)
        del cache
    print("RESULT " + json.dumps({"case": c, **res}), flush=True)
'''


BOX = None


def _box_window():
    """EXPERIMENTAL (LOKINFER_BOX_STAMP=1): scripts/mac_box_state.Window started now, closed at the case's RESULT."""
    global BOX
    if os.environ.get("LOKINFER_BOX_STAMP") != "1":
        return None
    if BOX is None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
        import mac_box_state as BOX_
        BOX = BOX_
    return BOX.Window().__enter__()


def run_mlx(case_list):
    py = str(BASE / os.environ.get("LOKINFER_MLX_VENV", ".venv-mlx") / "bin" / "python")
    g = golden("short")
    gold = {"prompt": g["prompt"].tolist(), "tokens": g["tokens"].tolist(), "check": CHECK,
            "long": golden("long")["prompt"].tolist()}
    p = subprocess.Popen([py, "-c", MLX_WORKER, str(MLXDIR), json.dumps(case_list), json.dumps(gold)],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    out = {}
    win = _box_window()
    for line in p.stdout:
        if line.startswith("CHECK"):
            print("  " + line.strip(), flush=True)
        if line.startswith("RESULT "):
            r = json.loads(line[7:])
            out[r.pop("case")] = r
            print(f"  MLX {list(out)[-1]}: {r['median_ms']:.2f} ms", flush=True)
            if win:  # EXPERIMENTAL box stamp: the machine state during this case's window (swap-in, heat, busy procs)
                win.__exit__(); r["box"] = win.stamp
                print(f"    box: {BOX.line(win.stamp)}", flush=True)
                win = _box_window()
    if p.wait():
        raise RuntimeError("MLX worker failed: " + p.stderr.read()[-2000:])
    return out


def run_llamacpp(case_list):
    from models.qwen38 import reference_gguf as G
    g = golden("short")
    tok = G.tokenizer()
    want = tok.decode(g["tokens"][:CHECK].tolist(), skip_special_tokens=True).strip()
    prompt = tok.decode(g["prompt"].tolist())  # the chat-template text (Qwen adds no BOS)
    p = subprocess.run([str(LLAMACPP / "llama-simple"), "-m", str(GGUF), "-n", str(len(g["tokens"])), "-ngl", "99",
                        prompt], capture_output=True, text=True, timeout=900)
    got = (p.stdout or "")[len(prompt):] if (p.stdout or "").startswith(prompt) else (p.stdout or "")
    ok = " ".join(want.split()) in " ".join(got.split())
    print(f"  llama.cpp check (greedy text starts like the golden's first {CHECK} tokens): {'OK' if ok else 'MISMATCH'}",
          flush=True)
    if not ok:
        print("   want", repr(want), "\n   got ", repr(got[:400]), flush=True)
    out = {}
    pre = [int(c.split()[1]) for c in case_list if c.startswith("prefill")]
    dec = [int(c.split("=")[1]) for c in case_list if c.startswith("decode")]
    runs = []
    if pre:
        runs.append(["-p", ",".join(map(str, pre)), "-n", "0"])
    if dec:
        runs.append(["-p", "0", "-n", "16", "-d", ",".join(map(str, dec))])
    for extra in runs:
        p = subprocess.run([str(LLAMACPP / "llama-bench"), "-m", str(GGUF), "-o", "json", "-r", "5", "-ngl", "99",
                            *extra], capture_output=True, text=True, timeout=7200)
        if p.returncode:
            raise RuntimeError("llama-bench failed: " + p.stderr[-2000:])
        for r in json.loads(p.stdout):
            ns = statistics.median(r["samples_ns"]) if r.get("samples_ns") else r["avg_ns"]
            if r["n_prompt"] > 0:
                c, ms = f"prefill {r['n_prompt']}", ns / 1e6
            else:
                c, ms = f"decode C={r['n_depth']}", ns / 1e6 / r["n_gen"]
            out[c] = {"median_ms": ms, "stddev_ms": r["stddev_ns"] / 1e6, "runs": len(r.get("samples_ns", [])),
                      "build": r.get("build_commit")}
            print(f"  llama.cpp {c}: {ms:.2f} ms", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", nargs="+", default=["llama.cpp", "MLX"])
    ap.add_argument("--case", nargs="+", default=None)
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args()
    import perfdb
    case_list = a.case or CASES
    state = perfdb.machine_state()
    for impl in a.impl:
        print(f"== {impl} ({MODEL}, Mac GPU)", flush=True)
        res = {"llama.cpp": run_llamacpp, "MLX": run_mlx}[impl](case_list)
        if a.record:
            for c, r in res.items():
                if r.get("box") and BOX.reasons(r["box"]):
                    print(f"  NOT recorded {impl} {c}: noisy box ({'; '.join(BOX.reasons(r['box']))})", flush=True)
                    continue
                perfdb.record(MODEL, "Mac GPU", c, impl, r["median_ms"], state=state,
                              notes="bench/models/bench_qwen38_baselines.py"
                              + (f" (llama.cpp {r['build']})" if r.get("build") else ""))


if __name__ == "__main__":
    main()
