"""Llama 3 f16 baselines on the Mac GPU (docs/impl-notes/llama3-f16-port-plan.md, L6): llama.cpp, MLX, torch MPS.

Cases (bench/perfdb.py DEFAULT_META): "prefill T" = a T-token prompt at position 0, the last row's logits;
"decode C=n" = one greedy step at context n (the cache trimmed back to n after every timed step). Each engine runs the
way its own generate loop does:
  llama.cpp   llama-bench on the GGUF F16 (pp T; tg 16 at depth n, ms per token), flash attention auto
  MLX         mlx-lm on the MLX f16 copy: prefill = prompt[:-1] in 2048-token chunks evaluating only the cache, then
              the last token with logits (mlx-lm generate_step); decode = model(token) + argmax
  torch MPS   transformers f16, eager attention (the reference): prefill = model.model over the prompt + the head on
              the last row (generate's logits_to_keep=1); decode = one step + argmax
Before timing, every engine must reproduce the reference's greedy tokens on the short golden prompt (llama.cpp: the
first 24 words of its text).

    scripts/lk-lock /tmp/lokinfer-bigmodel.lock scripts/lk-lock /tmp/lokinfer-macbench.lock \\
        .venv/bin/python bench/models/bench_llama3_baselines.py --size 8b|1b [--impl llama.cpp MLX "torch MPS"] [--record]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "bench" / "models"))
from lokinfer import localconfig  # noqa: E402

BASE = Path(localconfig.get("baselines_dir") or ".")  # lokinfer.local.json "baselines_dir" (env LOKINFER_BASELINES)
MODELS = {"8b": "Llama-3.1-8B-Instruct", "1b": "Llama-3.2-1B-Instruct"}
GGUF = {k: BASE / "models" / "llama3" / f"{v}-f16.gguf" for k, v in MODELS.items()}
MLXDIR = {k: BASE / "models" / "llama3" / f"mlx-{v}-f16" for k, v in MODELS.items()}
REF = Path.home() / ".cache" / "lokinfer" / "llama3" / "ref"
# The 8-bit port (docs/impl-notes/llama3-q8-port-plan.md): MLX on the mlx-community 8-bit checkpoint itself,
# llama.cpp on its own Q8_0 GGUF of the same model (convert_hf_to_gguf --outtype q8_0: same 8.5 bits / weight,
# symmetric blocks of 32 instead of affine groups of 64). Not torch (not a top candidate).
MODELS["8b-q8"] = "Llama-3.1-8B-Instruct-8bit"
MODELS["3b-q8"] = "Llama-3.2-3B-Instruct-8bit"  # the iPhone model of the 8-bit port
GGUF["8b-q8"] = BASE / "models" / "llama3" / "Llama-3.1-8B-Instruct-Q8_0.gguf"
GGUF["3b-q8"] = BASE / "models" / "llama3" / "Llama-3.2-3B-Instruct-Q8_0.gguf"
# The 4-bit port (docs/impl-notes/llama3-q4-port-plan.md): MLX on the mlx-community 4-bit checkpoints, llama.cpp on
# Q4_0 GGUFs (llama-quantize from the f16 GGUF: 4.5 bits / weight like MLX's 4-bit group 64, symmetric blocks of 32;
# the fastest 4-bit type on Metal).
MODELS["8b-q4"] = "Llama-3.1-8B-Instruct-4bit"
MODELS["3b-q4"] = "Llama-3.2-3B-Instruct-4bit"
GGUF["8b-q4"] = BASE / "models" / "llama3" / "Llama-3.1-8B-Instruct-Q4_0.gguf"
GGUF["3b-q4"] = BASE / "models" / "llama3" / "Llama-3.2-3B-Instruct-Q4_0.gguf"
# The GGUF ports (docs/impl-notes/llama3-gguf-port-plan.md): llama.cpp on the bartowski files themselves (the Q8_0
# ones are byte-identical to the Q8_0 GGUFs above), MLX / MLX Swift on gguf_q80_to_mlx.py's conversion (the same
# weights as MLX affine 8-bit group 32).
MODELS["8b-q8_0"] = "Llama-3.1-8B-Instruct-Q8_0"
MODELS["3b-q8_0"] = "Llama-3.2-3B-Instruct-Q8_0"
GGUF["8b-q8_0"] = BASE / "models" / "llama3" / "gguf-bartowski" / "Meta-Llama-3.1-8B-Instruct-Q8_0.gguf"
GGUF["3b-q8_0"] = BASE / "models" / "llama3" / "gguf-bartowski" / "Llama-3.2-3B-Instruct-Q8_0.gguf"
MLXDIR["8b-q8_0"] = BASE / "models" / "llama3" / "mlx-Llama-3.1-8B-Instruct-Q8_0"
MLXDIR["3b-q8_0"] = BASE / "models" / "llama3" / "mlx-Llama-3.2-3B-Instruct-Q8_0"
MODELS["8b-q4_k_m"] = "Llama-3.1-8B-Instruct-Q4_K_M"
MODELS["3b-q4_k_m"] = "Llama-3.2-3B-Instruct-Q4_K_M"
GGUF["8b-q4_k_m"] = BASE / "models" / "llama3" / "gguf-bartowski" / "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
GGUF["3b-q4_k_m"] = BASE / "models" / "llama3" / "gguf-bartowski" / "Llama-3.2-3B-Instruct-Q4_K_M.gguf"
GGUF_SIZES = ("8b-q8_0", "3b-q8_0", "8b-q4_k_m", "3b-q4_k_m")
# The MX ports (docs/impl-notes/llama3-mx-port-plan.md): mlx_lm.convert -q --q-mode mxfp8 / mxfp4 of the 3B, iPhone only
# (MLX Swift main on the checkpoint itself; llama.cpp on a lossless MXFP4 GGUF repack for mxfp4)
MODELS["3b-mxfp8"] = "Llama-3.2-3B-Instruct-MXFP8"
MODELS["3b-mxfp4"] = "Llama-3.2-3B-Instruct-MXFP4"
MX_SIZES = ("3b-mxfp8", "3b-mxfp4")
BASE_SIZE = {"8b": "8b", "1b": "1b", "8b-q8": "8b", "3b-q8": "3b", "8b-q4": "8b", "3b-q4": "3b",
             "8b-q8_0": "8b", "3b-q8_0": "3b", "8b-q4_k_m": "8b", "3b-q4_k_m": "3b",
             "3b-mxfp8": "3b", "3b-mxfp4": "3b"}  # tokenizer / f16 golden
Q8_SIZES = ("8b-q8", "3b-q8", "8b-q4", "3b-q4")  # quantized MLX checkpoints (8 or 4 bits)


def mlx_dir(size):
    if size in Q8_SIZES:
        from models.llama3 import reference_q8
        return Path(reference_q8.snapshot(size if size.endswith("-q4") else BASE_SIZE[size]))
    return MLXDIR[size]


def golden_of(size, case="short"):
    if size in GGUF_SIZES or size in MX_SIZES:
        return dict(np.load(REF / f"{size.split('-', 1)[1]}_{BASE_SIZE[size]}_{case}.npz"))
    if size in Q8_SIZES:
        return dict(np.load(REF / f"{size.split('-')[1]}_{BASE_SIZE[size]}_{case}.npz"))
    return dict(np.load(REF / f"{size}_{case}.npz"))


def cases(size):
    import perfdb
    return perfdb.DEFAULT_META["models"][MODELS[size]]["cases"]


def _ids(n: int) -> np.ndarray:
    """n prompt ids: the long golden prompt (real text), repeated if shorter."""
    d = np.load(REF / "1b_xlong.npz")  # same tokenizer for both sizes
    p = d["prompt"]
    return np.resize(p, n).astype(np.int64)


# ---- torch MPS -------------------------------------------------------------------------------------------------------

def run_torch(size, case_list, golden):
    import torch
    from models.llama3 import reference as R
    from bench_qwen3asr_baselines import timeit
    from transformers import AutoModelForCausalLM
    hf_id, rev = R.MODELS[size]
    m = AutoModelForCausalLM.from_pretrained(hf_id, revision=rev, dtype=torch.float16, attn_implementation="sdpa").to("mps").eval()
    sync = torch.mps.synchronize
    toks = R.greedy(m, golden["prompt"], len(golden["tokens"]))
    if toks != golden["tokens"].tolist():  # SDPA rounds differently from the eager reference: near-ties only
        i = next(k for k, (x, y) in enumerate(zip(toks, golden["tokens"].tolist())) if x != y)
        assert golden["g_true_margin"][i] < 0.05, f"torch MPS (sdpa): differs at {i}, f64 gap {golden['g_true_margin'][i]:.3f}"
    from transformers import DynamicCache
    out = {}
    for c in case_list:
        kind, arg = c.split(" ")
        if kind == "prefill":
            ids = torch.from_numpy(_ids(int(arg))).to("mps")[None]

            def fn():
                with torch.inference_mode():
                    cache = DynamicCache(config=m.config)
                    h = m.model(input_ids=ids, past_key_values=cache, use_cache=True).last_hidden_state
                    m.lm_head(h[:, -1:]).argmax(-1)
            out[c] = timeit(fn, sync)
        else:
            n = int(arg.split("=")[1])
            ids = torch.from_numpy(_ids(n)).to("mps")[None]
            cache = DynamicCache(config=m.config)
            with torch.no_grad():
                for s in range(0, n, 2048):
                    m.model(input_ids=ids[:, s:s + 2048], past_key_values=cache, use_cache=True)
            sync()
            tok = torch.tensor([[1234]], device="mps")
            pos = torch.tensor([[n]], device="mps")

            def fn():
                with torch.inference_mode():
                    h = m.model(input_ids=tok, past_key_values=cache, use_cache=True, position_ids=pos).last_hidden_state
                    m.lm_head(h[:, -1:]).argmax(-1)
            out[c] = timeit(fn, sync, after=lambda: cache.crop(-1))
            del cache
            torch.mps.empty_cache()
        print(f"  torch MPS {c}: {out[c]['median_ms']:.2f} ms", flush=True)
    return out


# ---- MLX (in its own venv) -------------------------------------------------------------------------------------------

MLX_WORKER = r'''
import json, sys, time, statistics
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
        if out[-1] in (128001, 128008, 128009): break
    return out
got = greedy(gold["prompt"], len(gold["tokens"]))
assert got == gold["tokens"], ("MLX: tokens differ from the golden", got[:10], gold["tokens"][:10])
import os
COOL = float(os.environ.get("LOKINFER_BENCH_COOL_S", "0") or 0)
def timeit(fn, after=lambda: None):
    if COOL > 0: time.sleep(COOL)  # the A/B cool-down protocol (bench_qwen3asr_baselines.timeit)
    t = time.perf_counter(); fn(); first = time.perf_counter() - t; after()
    w0 = time.perf_counter(); n = 1
    while n < 2 or time.perf_counter() - w0 < 1.0: fn(); after(); n += 1
    ts = []; t0 = time.perf_counter()
    while len(ts) < 7 or (len(ts) < 30 and time.perf_counter() - t0 < 2.0) or (first > 10 and len(ts) < 3):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t); after()
        if first > 10 and len(ts) >= 3: break
    return {"median_ms": statistics.median(ts) * 1e3, "min_ms": min(ts) * 1e3, "runs": len(ts)}
for c in case_list:
    kind, arg = c.split(" ")
    mx.clear_cache()
    if kind == "prefill" and "@" in arg:  # "prefill T@P": a T-token chunk over a P-token cache (trimmed back after each call)
        t_, p_ = (int(v) for v in arg.split("@")); y = ids_of(p_ + t_)
        cache = make_prompt_cache(model)
        for s in range(0, p_, 2048):
            model(y[s:min(p_, s + 2048)][None], cache=cache); mx.eval([cc.state for cc in cache])
        yc = y[p_:p_ + t_]
        def fn():
            t = mx.argmax(model(yc[None], cache=cache)[:, -1, :], axis=-1); mx.eval(t)
        def after():
            for cc in cache: cc.trim(t_)
        res = timeit(fn, after)
        del cache
    elif kind == "prefill":
        y = ids_of(int(arg))
        def two_pass():  # mlx-lm generate_step: prompt[:-1] cache-only in chunks, then the last token with logits
            cache = make_prompt_cache(model); r = y
            while r.size > 1:
                k = min(2048, r.size - 1); model(r[:k][None], cache=cache); mx.eval([cc.state for cc in cache]); r = r[k:]
            t = mx.argmax(model(r[None], cache=cache)[:, -1, :], axis=-1); mx.eval(t)
        def one_pass():  # one call over the prompt (logits of every row computed, the last one used)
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


def run_mlx(size, case_list, golden):
    # LOKINFER_MLX_VENV: another MLX environment under the baselines dir (e.g. .venv-mlx-main: MLX built from main)
    py = str(BASE / os.environ.get("LOKINFER_MLX_VENV", ".venv-mlx") / "bin" / "python")
    gold = {"prompt": golden["prompt"].tolist(), "tokens": golden["tokens"].tolist(),
            "long": np.load(REF / "1b_xlong.npz")["prompt"].tolist()}
    p = subprocess.run([py, "-c", MLX_WORKER, str(mlx_dir(size)), json.dumps(case_list), json.dumps(gold)],
                       capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError("MLX worker failed: " + p.stderr[-2000:])
    out = {}
    for line in p.stdout.splitlines():
        if line.startswith("RESULT "):
            r = json.loads(line[7:])
            out[r.pop("case")] = r
            print(f"  MLX {list(out)[-1]}: {r['median_ms']:.2f} ms", flush=True)
    return out


# ---- llama.cpp -------------------------------------------------------------------------------------------------------

def run_llamacpp(size, case_list, golden):
    from models.llama3 import reference as R
    bench = BASE / "llama.cpp" / "build" / "bin"
    # correctness: greedy text from the same prompt (the chat-template text, special tokens parsed)
    # the same user message through llama-cli's single-turn chat (the GGUF's chat template), greedy
    user = "Explain in three sentences how a bicycle stays upright."
    # Q8_0 is another quantization of the model: its greedy text may leave MLX's 8-bit path after a few tokens
    # (mlx-lm's 8-bit shared 13 tokens with the f16 model), so its check is the f16 reference's first 8 words
    # (Q4_0 vs MLX 4-bit: the same rule, on the f16 reference of the size)
    nw, ref = (8, golden_of(BASE_SIZE[size])) if size in ("8b-q8", "8b-q4") else (20, golden)
    want = " ".join(R.tokenizer(BASE_SIZE[size]).decode(ref["tokens"].tolist(), skip_special_tokens=True).split()[:nw])
    p = subprocess.run([str(bench / "llama-cli"), "-m", str(GGUF[size]), "-p", user, "-st", "-n", str(len(golden["tokens"])),
                        "--temp", "0", "--no-warmup", "-ngl", "99"], capture_output=True, text=True, timeout=600)
    got = " ".join((p.stdout or "").split())
    ok = want in got
    print(f"  llama.cpp check (greedy text = the reference's first {nw} words): {'OK' if ok else 'MISMATCH'}", flush=True)
    if not ok:
        print("   want", want, "\n   got ", got[:400], flush=True)
    out = {}
    pre = [int(c.split()[1]) for c in case_list if c.startswith("prefill") and "@" not in c]
    at = [tuple(int(v) for v in c.split()[1].split("@")) for c in case_list if c.startswith("prefill") and "@" in c]
    dec = [int(c.split("=")[1]) for c in case_list if c.startswith("decode")]
    runs = []
    if pre:
        runs.append(["-p", ",".join(map(str, pre)), "-n", "0"])
    if dec:
        runs.append(["-p", "0", "-n", "16", "-d", ",".join(map(str, dec))])
    for t_, p_ in at:  # "prefill T@P": llama-bench pp T at depth P
        runs.append(["-p", str(t_), "-n", "0", "-d", str(p_)])
    for extra in runs:
        # the same idle before every case as lokinfer / MLX (LOKINFER_BENCH_COOL_S): llama-bench --delay between its
        # tests (2026-12-06: without it, prefill 256 ran right after the hot 2048 case: 499 vs 415 ms when cooled)
        cool = float(os.environ.get("LOKINFER_BENCH_COOL_S", "0") or 0)
        delay = ["--delay", str(int(cool))] if cool > 0 else []
        p = subprocess.run([str(bench / "llama-bench"), "-m", str(GGUF[size]), "-o", "json", "-r", "5", "-ngl", "99",
                            *delay, *extra], capture_output=True, text=True, timeout=7200)
        for r in json.loads(p.stdout):
            # median of the samples, as the other engines report (avg_ns = the mean)
            ns = statistics.median(r["samples_ns"]) if r.get("samples_ns") else r["avg_ns"]
            if r["n_prompt"] > 0 and r.get("n_depth", 0) > 0:
                c, ms = f"prefill {r['n_prompt']}@{r['n_depth']}", ns / 1e6
            elif r["n_prompt"] > 0:
                c, ms = f"prefill {r['n_prompt']}", ns / 1e6
            else:
                c, ms = f"decode C={r['n_depth']}", ns / 1e6 / r["n_gen"]
            out[c] = {"median_ms": ms, "stddev_ms": r["stddev_ns"] / 1e6, "runs": len(r.get("samples_ns", []))}
            print(f"  llama.cpp {c}: {ms:.2f} ms", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", required=True, choices=["8b", "1b", "8b-q8", "3b-q8", "8b-q4", "3b-q4", "8b-q8_0", "3b-q8_0", "8b-q4_k_m", "3b-q4_k_m"])
    ap.add_argument("--impl", nargs="+", default=["llama.cpp", "MLX", "torch MPS"])
    ap.add_argument("--case", nargs="+", default=None)
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args()
    import perfdb
    case_list = a.case or cases(a.size)
    golden = golden_of(a.size)
    state = perfdb.machine_state()
    for impl in a.impl:
        print(f"== {impl} ({MODELS[a.size]}, Mac GPU)", flush=True)
        res = {"llama.cpp": run_llamacpp, "MLX": run_mlx, "torch MPS": run_torch}[impl](a.size, case_list, golden)
        if a.record:
            for c, r in res.items():
                # LOKINFER_MLX_LABEL: the dashboard name of a non-default MLX build (e.g. "MLX main")
                label = os.environ.get("LOKINFER_MLX_LABEL", impl) if impl == "MLX" else impl
                perfdb.record(MODELS[a.size], "Mac GPU", c, label, r["median_ms"], state=state,
                              notes="bench/models/bench_llama3_baselines.py"
                              + (f" ({os.path.basename(os.environ['LOKINFER_MLX_VENV'].rstrip('/'))})"  # the venv's name only: no machine paths in the public results
                                 if impl == "MLX" and os.environ.get("LOKINFER_MLX_VENV") else ""))


if __name__ == "__main__":
    main()
