"""Gemma 4 QAT UD-Q4_K_XL (all Q4_0) baselines on the Mac GPU: 31B dense (--model gemma4, the default;
docs/impl-notes/gemma4-31b-port-plan.md G4.6) and 26B-A4B MoE (--model gemma4moe; gemma4-26b-port-plan.md G26.6):
llama.cpp (master) on the GGUF itself, MLX (mlx-lm) on bench/models/gguf_q40_to_mlx.py's checkpoint (the same weights:
affine 4-bit, group 32, scale d, bias -8 d; the MoE router stays F32).

Cases (bench/perfdb.py DEFAULT_META "Gemma-4-31B-it-QAT-Q4_0" / "Gemma-4-26B-A4B-it-QAT-Q4_0"): "prefill T" = a T-token prompt at position 0, the
last row's logits; "decode C=n" = one greedy step at context n (the cache trimmed back to n after every timed step);
"prefill T@P" (G26X.6 L2, 2026-12-19) = a T-token chunk over P cached tokens (llama-bench pp T @ d P; MLX / ours: the
cache filled to P untimed, restored to P after every timed call), the last row's logits.
Each engine runs the way its own generate loop does:
  llama.cpp   llama-bench (pp T; tg 16 at depth n, ms per token), flash attention auto, -ngl 99, prefill best of -ub 512 / 2048
  MLX         mlx-lm (MoE: its own router convention, f16 + 8-bit router.proj): prefill = the faster of one call over the prompt and mlx-lm's two-pass generate_step; decode =
              model(token) + argmax
Before timing, every engine must reproduce the golden greedy tokens' start on the short prompt.

    scripts/lk-lock /tmp/lokinfer-bigmodel.lock .venv/bin/python bench/models/bench_gemma4_baselines.py \\
        [--model gemma4moe] [--impl llama.cpp MLX] [--case ...] [--record]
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
MODELS = {  # --model: (perfdb model, GGUF, MLX checkpoint, golden file prefix)
    "gemma4": ("Gemma-4-31B-it-QAT-Q4_0", BASE / "models" / "gemma4" / "gemma-4-31B-it-qat-UD-Q4_K_XL.gguf",
               BASE / "models" / "gemma4" / "mlx-gemma-4-31B-it-qat-Q4_0", "q4_0_31b"),
    "gemma4moe": ("Gemma-4-26B-A4B-it-QAT-Q4_0",
                  BASE / "models" / "gemma4moe" / "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf",
                  BASE / "models" / "gemma4moe" / "mlx-gemma-4-26B-A4B-it-qat-Q4_0", "q4_0_26b"),
}
MODEL, GGUF, MLXDIR, GOLD = MODELS["gemma4"]
LLAMACPP = BASE / os.environ.get("LOKINFER_LLAMACPP_DIR", "llama.cpp-master") / "build" / "bin"
REF_ROOT = Path.home() / ".cache" / "lokinfer"
REF = REF_ROOT / "gemma4" / "ref"
CASES = ["prefill 16", "prefill 128", "prefill 512", "prefill 2048", "decode C=128", "decode C=1024",
         "decode C=4096", "decode C=16384"]
# G26X.6 Level 2: the 26B E2E shapes (docs/impl-notes/gemma4-26b-e2e-l1-scorecard.md: prefill chunks T@P, decode positions)
E2E_CASES = ["prefill 51@1180", "prefill 128@0", "prefill 256@0", "prefill 1024@0", "prefill 1024@1024",
             "prefill 1024@3072", "prefill 1024@5120", "prefill 1024@7168", "decode C=128", "decode C=383",
             "decode C=1023", "decode C=1535", "decode C=2175", "decode C=8319"]
EOS = (1, 106, 50)
CHECK = 8  # golden tokens every engine must reproduce first (the rest may leave at an f16 near-tie)


def golden(case):
    return dict(np.load(REF / f"{GOLD}_{case}.npz"))


MLX_WORKER = r'''
import json, sys, time, statistics, os
import numpy as np
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
path, case_list, gold = sys.argv[1], json.loads(sys.argv[2]), json.loads(sys.argv[3])
model, tok = load(path)
# MoE (26B): MLX at its best = mlx-lm's own router convention (router f16, router.proj 8-bit group 64: its
# quant_predicate for gemma4). The exact checkpoint keeps the router F32, which promotes MLX's whole residual stream to
# f32 (decode C=128 41 ms vs 14.8 ms); the greedy check below still runs on the converted model.
import mlx.nn as nn
_routers = [l.router for l in model.language_model.model.layers if getattr(l, "router", None) is not None]
for r in _routers:
    r.proj.weight = r.proj.weight.astype(mx.float16)
    r.scale, r.per_expert_scale = r.scale.astype(mx.float16), r.per_expert_scale.astype(mx.float16)
if _routers:
    nn.quantize(model, group_size=64, bits=8, class_predicate=lambda p, m: p.endswith("router.proj"))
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
        if out[-1] in (1, 106, 50): break
    return out
got = greedy(gold["prompt"], len(gold["tokens"]))
same = next((i for i, (a, b) in enumerate(zip(got, gold["tokens"])) if a != b), min(len(got), len(gold["tokens"])))
print(f"CHECK MLX greedy = golden for {same} / {len(gold['tokens'])} tokens", flush=True)
assert same >= gold["check"], ("MLX: tokens differ from the golden", got[:16], gold["tokens"][:16])
def timeit(fn, after=lambda: None):
    t = time.perf_counter(); fn(); first = time.perf_counter() - t; after()
    w0 = time.perf_counter(); n = 1; warm = float(os.environ.get("LOKINFER_BENCH_WARM_S", "1.0") or 1.0)
    while n < 2 or time.perf_counter() - w0 < warm: fn(); after(); n += 1  # see bench_qwen3asr_baselines.timeit
    ts = []; t0 = time.perf_counter()
    while len(ts) < 7 or (len(ts) < 30 and time.perf_counter() - t0 < 2.0) or (first > 10 and len(ts) < 3):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t); after()
        if first > 10 and len(ts) >= 3: break
    return {"median_ms": statistics.median(ts) * 1e3, "min_ms": min(ts) * 1e3, "runs": len(ts)}
for c in case_list:
    kind, arg = c.split(" ")
    mx.clear_cache()
    if kind == "prefill" and "@" in arg:
        T, P = map(int, arg.split("@")); y = ids_of(P + T)
        cache = make_prompt_cache(model)
        for s in range(0, P, 2048):
            model(y[s:min(s + 2048, P)][None], cache=cache); mx.eval([cc.state for cc in cache])
        snap = [{k: (mx.array(v) if isinstance(v, mx.array) else v) for k, v in vars(cc).items()} for cc in cache]
        chunk = y[P:][None]
        def fn():
            t = mx.argmax(model(chunk, cache=cache)[:, -1, :], axis=-1); mx.eval(t)
        def after():
            for cc, sn in zip(cache, snap):
                cc.__dict__.update({k: (mx.array(v) if isinstance(v, mx.array) else v) for k, v in sn.items()})
        res = timeit(fn, after)
        del cache, snap
    elif kind == "prefill":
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
            for cc in cache: cc.trim(1)
        res = timeit(fn, after)
        del cache
    print("RESULT " + json.dumps({"case": c, **res}), flush=True)
'''


def run_mlx(case_list):
    py = str(BASE / os.environ.get("LOKINFER_MLX_VENV", ".venv-mlx") / "bin" / "python")
    g = golden("short")
    gold = {"prompt": g["prompt"].tolist(), "tokens": g["tokens"].tolist(), "check": CHECK,
            "long": golden("long")["prompt"].tolist()}
    p = subprocess.Popen([py, "-c", MLX_WORKER, str(MLXDIR), json.dumps(case_list), json.dumps(gold)],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    out = {}
    for line in p.stdout:
        if line.startswith("CHECK"):
            print("  " + line.strip(), flush=True)
        if line.startswith("RESULT "):
            r = json.loads(line[7:])
            out[r.pop("case")] = r
            print(f"  MLX {list(out)[-1]}: {r['median_ms']:.2f} ms", flush=True)
    if p.wait():
        raise RuntimeError("MLX worker failed: " + p.stderr.read()[-2000:])
    return out


def run_llamacpp(case_list):
    from models.gemma4 import reference_gguf as G
    g = golden("short")
    tok = G.tokenizer()
    want = tok.decode(g["tokens"][:CHECK].tolist(), skip_special_tokens=True).strip()
    prompt = tok.decode(g["prompt"].tolist()[1:])  # the chat-template text after <bos> (llama.cpp adds its own BOS)
    p = subprocess.run([str(LLAMACPP / "llama-simple"), "-m", str(GGUF), "-n", str(len(g["tokens"])), "-ngl", "99",
                        prompt], capture_output=True, text=True, timeout=900)
    got = (p.stdout or "")[len(prompt):] if (p.stdout or "").startswith(prompt) else (p.stdout or "")
    ok = " ".join(want.split()) in " ".join(got.split())
    print(f"  llama.cpp check (greedy text starts like the golden's first {CHECK} tokens): {'OK' if ok else 'MISMATCH'}",
          flush=True)
    if not ok:
        print("   want", repr(want), "\n   got ", repr(got[:400]), flush=True)
    out = {}
    pre = [int(c.split()[1]) for c in case_list if c.startswith("prefill") and "@" not in c]
    at = {}  # depth -> chunk sizes (prefill T@P)
    for c in case_list:
        if c.startswith("prefill") and "@" in c:
            T, P = map(int, c.split()[1].split("@"))
            at.setdefault(P, []).append(T)
    dec = [int(c.split("=")[1]) for c in case_list if c.startswith("decode")]
    runs = []
    if pre:
        # best ubatch per cell: the default 512 loses ~10 % at pp2048 to -ub 2048 (MoE expert GEMMs see more rows)
        runs.append(["-p", ",".join(map(str, pre)), "-n", "0", "-b", "2048", "-ub", "512,2048"])
    if dec:
        runs.append(["-p", "0", "-n", "16", "-d", ",".join(map(str, dec))])
    for P, Ts in sorted(at.items()):
        runs.append(["-p", ",".join(map(str, Ts)), "-n", "0", "-d", str(P), "-b", "2048", "-ub", "512,2048"])
    # Matched clock state (G26X.6, 2026-12-19 22:35): with LOKINFER_BENCH_WARM_S = W, the samples of a test count only
    # after W s of its back-to-back reps (as our / MLX's timeit: W s of calls, then >= 2 s timed). The M2 Max GPU holds
    # its fast state ~4-6 s into sustained work, then slows ~20 % (Metal System Trace, prefill 128@0: llama.cpp 167 ms
    # GPU per rep for 36 reps, then 195-203; ours 146 for 30 calls, then 175-183). -r 5 finished inside the fast state
    # while our timed window sat after the 6 s warm-up: an unmatched race (1.063 "loss" at 128@0). A first -r 5 pass
    # sizes the reps; the depth state is filled once and restored per rep by llama-bench itself (no fill heat per rep).
    warm = float(os.environ.get("LOKINFER_BENCH_WARM_S", "0"))

    def bench(extra, reps):
        p = subprocess.run([str(LLAMACPP / "llama-bench"), "-m", str(GGUF), "-o", "json", "-r", str(reps), "-ngl", "99",
                            *extra], capture_output=True, text=True, timeout=7200)
        if p.returncode:
            raise RuntimeError("llama-bench failed: " + p.stderr[-2000:])
        return json.loads(p.stdout)

    def after_warm(sm):
        acc, keep = 0.0, []
        for v in sm:
            if acc >= warm * 1e9:
                keep.append(v)
            acc += v
        return keep
    for extra in runs:
        rs = bench(extra, 5)
        if warm > 0:
            t_max = max(statistics.median(r["samples_ns"]) for r in rs if r.get("samples_ns")) / 1e9
            t_min = min(statistics.median(r["samples_ns"]) for r in rs if r.get("samples_ns")) / 1e9
            reps = min(2000, max(5, int((warm + 2.0) / t_min) + 2, int(warm / t_max) + 4))
            rs = bench(extra, reps)
            for r in rs:
                r["samples_ns"] = after_warm(r["samples_ns"]) or r["samples_ns"][-1:]
        for r in rs:
            ns = statistics.median(r["samples_ns"]) if r.get("samples_ns") else r["avg_ns"]
            if r["n_prompt"] > 0 and any(x == f"prefill {r['n_prompt']}@{r['n_depth']}" for x in case_list):
                c, ms = f"prefill {r['n_prompt']}@{r['n_depth']}", ns / 1e6
            elif r["n_prompt"] > 0:
                c, ms = f"prefill {r['n_prompt']}", ns / 1e6
            else:
                c, ms = f"decode C={r['n_depth']}", ns / 1e6 / r["n_gen"]
            if c in out and out[c]["median_ms"] <= ms:
                continue
            out[c] = {"median_ms": ms, "n_ubatch": r.get("n_ubatch"), "stddev_ms": r["stddev_ns"] / 1e6, "runs": len(r.get("samples_ns", [])),
                      "warm_s": warm,
                      "build": r.get("build_commit")}
            print(f"  llama.cpp {c} ub {r.get('n_ubatch')}: {ms:.2f} ms", flush=True)
    return out


def main():
    global MODEL, GGUF, MLXDIR, GOLD, REF
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemma4", choices=list(MODELS))
    ap.add_argument("--impl", nargs="+", default=["llama.cpp", "MLX"])
    ap.add_argument("--case", nargs="+", default=None)
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args()
    MODEL, GGUF, MLXDIR, GOLD = MODELS[a.model]
    REF = REF_ROOT / a.model / "ref"
    import perfdb
    case_list = E2E_CASES if a.case == ["e2e"] else a.case or CASES
    state = perfdb.machine_state()
    for impl in a.impl:
        print(f"== {impl} ({MODEL}, Mac GPU)", flush=True)
        res = {"llama.cpp": run_llamacpp, "MLX": run_mlx}[impl](case_list)
        if a.record:
            for c, r in res.items():
                perfdb.record(MODEL, "Mac GPU", c, impl, r["median_ms"], state=state,
                              notes="bench/models/bench_gemma4_baselines.py"
                              + (f" (llama.cpp {r['build']})" if r.get("build") else ""))


if __name__ == "__main__":
    main()
