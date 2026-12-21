"""MN5 Level 2 (MN5.14): the forward pass of the layer-truncated Mistral 5 Nano GGUF (first 8 blocks + head,
bench/models/mn5_truncate_gguf.py) on lokinfer vs llama.cpp on the same file, every expert of the kept blocks
resident on both sides (ours: Mn5(n_blocks=8) + preload_experts(), no SSD read while timing; llama.cpp: -ngl 99).

  prefill T     one call: a T-token prompt at position 0 into fresh state, the last row's logits
  prefill T@P   a T-token chunk over P cached tokens (prefilled in 1024-row chunks, untimed); every timed call runs rows
                P .. P + T - 1 again (the GDP recurrent state moves on, the work per call is the same)
  decode C=n    one step at context n (prefilled untimed); every timed call runs row n again

Timing: bench_qwen3asr_baselines.timeit (LOKINFER_BENCH_WARM_S of back-to-back calls, then >= 2 s timed, median);
llama.cpp: llama-bench with the same warm handling as bench_gemma4_baselines.run_llamacpp. The thermal pressure of the
machine is recorded per row, never gated on.

    scripts/lk-lock /tmp/lokinfer-bigmodel.lock .venv/bin/python bench/models/bench_mn5.py --engine ours|ref|check
        [--case "decode C=128" ...] [--record]

--engine check: correctness on the truncated file: llama.cpp's greedy continuation of a chat prompt (llama-server,
temperature 0), then ours teacher-forced on the same ids: the argmax at every step vs llama.cpp's token, with our top-2
gap where they differ (a near tie on a truncated model is not an error; a run of differences is).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "bench" / "models"))

MODEL = "NemoChonk-Nano-95B-A7B-MXFP4 (8 blocks)"
N_BLOCKS = 8
GGUF = Path.home() / ".cache" / "lokinfer" / "mn5" / "l2" / f"nemochonk-{N_BLOCKS}blk.gguf"
CHUNK = 1024
CASES = ["prefill 512", "prefill 1024", "prefill 1024@1024", "prefill 1024@3072",
         "decode C=128", "decode C=1024", "decode C=4000"]


def llama_bin() -> Path:
    from models.mn5 import goldens
    return goldens.LLAMA_BIN


def prompt_ids(n: int) -> np.ndarray:
    """n ids from the long golden-style document prompt (tokenized by llama.cpp's tokenizer), repeated if short."""
    from models.mn5 import goldens
    ids = goldens.tokenize(goldens.chat_text(goldens._document(4096)))
    return np.ascontiguousarray(np.resize(ids, n)).astype(np.int64)


def build_ours(opts: dict | None = None):
    from models.mn5.model import Mn5
    t = time.time()
    m = Mn5(n_blocks=N_BLOCKS, options=opts)
    m.preload_experts()
    n = len(m.moe) * 512 if m.resident else m.cache.n
    print(f"  ours: built + preloaded {n} experts ({'resident, one graph' if m.resident else 'slot cache'}) in "
          f"{time.time() - t:.1f} s", flush=True)
    return m


def fill(m, ids, n):
    m.reset()
    for s in range(0, n, CHUNK):
        m.forward(ids[s:min(s + CHUNK, n)], s)


def run_ours(cases, record=False, opts=None):
    import perfdb
    from bench_qwen3asr_baselines import timeit
    m = build_ours(opts)
    ids = prompt_ids(4096)
    out = {}
    for c in cases:
        kind, arg = c.split(" ")
        if kind == "prefill" and "@" in arg:
            T, P = map(int, arg.split("@"))
            fill(m, ids, P)
            res = timeit(lambda: m.forward(ids[P:P + T], P))
        elif kind == "prefill":
            T = int(arg)
            m.reset()
            res = timeit(lambda: m.forward(ids[:T], 0))
        else:
            n = int(arg.split("=")[1])
            fill(m, ids, n)
            tok = ids[n:n + 1]
            res = timeit(lambda: m.forward(tok, n))
        assert m.resident or m.cache.misses == 0, "an expert read from the SSD during timing"
        st = perfdb.machine_state()
        print(f"  lokinfer mn5 {c}: {res['median_ms']:.2f} ms  (pressure {st.get('thermal', '?')})",
              flush=True)
        out[c] = res
        if record:
            perfdb.record(MODEL, "Mac GPU", c, "lokinfer", res["median_ms"], state=st, notes="bench/models/bench_mn5.py")
    m.close()
    return out


def run_ref(cases, record=False):
    """llama-bench on the truncated GGUF (all layers on the GPU), the gemma4 runner's matched warm handling."""
    import perfdb
    warm = float(os.environ.get("LOKINFER_BENCH_WARM_S", "1.0") or 1.0)
    pre = [int(c.split()[1]) for c in cases if c.startswith("prefill") and "@" not in c]
    at: dict = {}
    for c in cases:
        if c.startswith("prefill") and "@" in c:
            T, P = map(int, c.split()[1].split("@"))
            at.setdefault(P, []).append(T)
    dec = [int(c.split("=")[1]) for c in cases if c.startswith("decode")]
    runs = []
    if pre:
        runs.append(["-p", ",".join(map(str, pre)), "-n", "0", "-b", "2048", "-ub", "512,1024,2048"])
    if dec:
        runs.append(["-p", "0", "-n", "16", "-d", ",".join(map(str, dec))])
    for P, Ts in sorted(at.items()):
        runs.append(["-p", ",".join(map(str, Ts)), "-n", "0", "-d", str(P), "-b", "2048", "-ub", "512,1024,2048"])

    def bench(extra, reps):
        p = subprocess.run([str(llama_bin() / "llama-bench"), "-m", str(GGUF), "-o", "json", "-r", str(reps),
                            "-ngl", "99", "-fa", "1", *extra], capture_output=True, text=True, timeout=7200)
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
    out = {}
    for extra in runs:
        rs = bench(extra, 5)
        t_max = max(statistics.median(r["samples_ns"]) for r in rs) / 1e9
        t_min = min(statistics.median(r["samples_ns"]) for r in rs) / 1e9
        reps = min(2000, max(5, int((warm + 2.0) / t_min) + 2, int(warm / t_max) + 4))
        rs = bench(extra, reps)
        st = perfdb.machine_state()
        for r in rs:
            sm = after_warm(r["samples_ns"]) or r["samples_ns"][-1:]
            ns = statistics.median(sm)
            if r["n_prompt"] > 0 and r["n_depth"] > 0:
                c, ms = f"prefill {r['n_prompt']}@{r['n_depth']}", ns / 1e6
            elif r["n_prompt"] > 0:
                c, ms = f"prefill {r['n_prompt']}", ns / 1e6
            else:
                c, ms = f"decode C={r['n_depth']}", ns / 1e6 / r["n_gen"]
            print(f"  llama.cpp {c} ub {r.get('n_ubatch')}: {ms:.2f} ms  (pressure "
                  f"{st.get('thermal', '?')})", flush=True)
            if c in out and out[c]["median_ms"] <= ms:
                continue
            out[c] = {"median_ms": ms, "n_ubatch": r.get("n_ubatch"), "runs": len(sm), "build": r.get("build_commit")}
    if record:
        for c, v in out.items():
            perfdb.record(MODEL, "Mac GPU", c, "llama.cpp", v["median_ms"], state=st,
                          notes=f"bench/models/bench_mn5.py; best ubatch {v['n_ubatch']}")
    return out


def check(n_prompt: int = 300, n_gen: int = 48, port: int = 8198) -> bool:
    """llama.cpp greedy on the truncated file, then ours teacher-forced on the same ids."""
    ids = prompt_ids(n_prompt)
    cmd = [str(llama_bin() / "llama-server"), "-m", str(GGUF), "-ngl", "99", "-c", "4096", "-np", "1",
           "--port", str(port), "--host", "127.0.0.1", "--no-warmup", "-fa", "on"]
    srv = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(600):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if b"ok" in r.read():
                        break
            except OSError:
                pass
            if srv.poll() is not None:
                raise RuntimeError(f"llama-server exited ({srv.returncode})")
            time.sleep(1)
        body = json.dumps({"prompt": ids.tolist(), "n_predict": n_gen, "temperature": 0, "top_k": 1,
                           "return_tokens": True, "cache_prompt": False, "ignore_eos": True}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            ref = np.array(json.loads(r.read())["tokens"], np.int64)
    finally:
        srv.terminate()
        srv.wait()
    m = build_ours()
    m.reset()
    lg = None
    for s in range(0, len(ids), CHUNK):
        lg = m.forward(ids[s:s + CHUNK], s)
    agree, diffs = 0, []
    for i, t in enumerate(ref):
        row = np.asarray(lg[0], np.float32)
        top = np.argsort(row)[-2:][::-1]
        if top[0] == t:
            agree += 1
        else:
            diffs.append((i, int(t), int(top[0]), float(row[top[0]] - row[t])))
        lg = m.forward(np.array([t], np.int64), len(ids) + i)
    m.close()
    print(f"  check: {agree} / {len(ref)} teacher-forced argmax agree with llama.cpp's greedy tokens", flush=True)
    for d in diffs:
        print(f"   step {d[0]}: llama.cpp {d[1]}, ours {d[2]} (our logit gap to llama.cpp's token {d[3]:.3f})", flush=True)
    return agree >= len(ref) - 2 and all(d[3] < 0.5 for d in diffs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["ours", "ref", "check"], default=None,
                    help="default: ours, or ref when --impl is given (bench/l2/qwen38_fwd.py balanced rounds)")
    ap.add_argument("--case", nargs="+", default=None)
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--opts", default="", help="JSON runtime options over MN5_OPTIONS (A/B)")
    ap.add_argument("--impl", default="llama.cpp", choices=["llama.cpp"], help="the reference (bench/l2/qwen38_fwd.py)")
    a = ap.parse_args()
    a.engine = a.engine or ("ref" if "--impl" in sys.argv else "ours")
    if a.engine == "check":
        sys.exit(0 if check() else 1)
    if a.engine == "ours":
        run_ours(a.case or CASES, a.record, json.loads(a.opts) if a.opts else None)
    else:
        run_ref(a.case or CASES, a.record)


if __name__ == "__main__":
    main()
