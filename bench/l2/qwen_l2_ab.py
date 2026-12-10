"""S11 Level 2, the fast way (2026-12-10, user: "you need to benchmark things faster"): lokinfer vs MLX (mlx-audio)
forward passes in ONE process, both models loaded once, the engines ALTERNATED call by call (A B A B ...) so clocks,
heat and background load hit both equally -- the in-process interleaving of bench/external/ab_gpu_time.py applied to
whole forward passes (docs/benchmarking.md "How Mac GPU benchmarks are done for real": warm-up, alternate, >= 5 reps).

Cells: the qwen_fwd.py syntax (enc:<clip>, prefill:<clip>[~T][@P], decode:<clip>[~T]@C). The MLX side is the exact code
of bench/models/runners/qwen3asr_mlx.py (loaded as a module with no jobs); ours = bench_qwen3asr.py's Lk graphs (the
E2E's token-out prefill / token_io decode). Per cell: setup untimed, 1 warm-up call each, then alternating timed calls
until each side has >= 5 samples and >= 1 s, or >= 3 samples for calls > 1 s; median per side. Rows go to OUT in
qwen_fwd.py's format (score with qwen_fwd.py OUT --score).

    PYTHONPATH=python:. <mlxvenv>/bin/python bench/l2/qwen_l2_ab.py OUT cell[,cell...]
"""
from __future__ import annotations

import json
import runpy
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "bench" / "models"), str(ROOT / "bench" / "l2")]
import bench_qwen3asr as O  # noqa: E402
import bench_qwen3asr_baselines as B  # noqa: E402
from qwen_fwd import BUSY_CPU, other_cpu  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts"))
from mac_soc_temp import thermal_state  # noqa: E402


def parse(cell):
    kind, rest = cell.split(":", 1)
    clip, _, at = rest.partition("@")
    return kind, clip, int(at) if at else None


def mlx_runtime(clips):
    """Load the mlx-audio runner as a module (empty job list): its model + functions, on inputs for `clips`."""
    arrays = {}
    for c in clips:
        base, _, tlen = c.partition("~")
        pr, r = B.prep(base), B.ref(base)
        ids = O.pad_ids(pr.ids, int(tlen)) if tlen else pr.ids
        arrays.update({f"feats_{c}": pr.hf["input_features"].numpy(), f"mask_{c}": pr.hf["input_features_mask"].numpy().astype(np.int32),
                       f"ids_{c}": ids, f"ref_{c}": np.array(r["tokens"], np.int64), f"maxnew_{c}": np.array(pr.max_new, np.int64)})
    d = tempfile.mkdtemp()
    np.savez(f"{d}/in.npz", **arrays)
    argv = sys.argv
    sys.argv = ["runner", str(B.mlx_model_dir()), f"{d}/in.npz", "[]"]
    g = runpy.run_path(str(ROOT / "bench/models/runners/qwen3asr_mlx.py"))
    sys.argv = argv
    return g


def mlx_case(g, kind, c, C):
    """-> (call, after) on the MLX side, setup done (the runner's job code)."""
    mx = g["mx"]
    feats, mask, ids, a0, na = g["inputs"](c)
    audio = g["encoder"](feats, mask)
    if kind == "enc":
        return (lambda: g["encoder"](feats, mask)), (lambda: None)
    if kind == "prefill" and C:
        e = g["embed_prompt"](ids, a0, na, audio)
        cache = g["model"].make_cache()
        mx.eval(g["lm"](inputs_embeds=e[:, :C], cache=cache))
        tail = int(e.shape[1]) - C
        return (lambda: g["prefill_embeds"](e[:, C:], cache)), (lambda: [kc.trim(tail) for kc in cache])
    if kind == "prefill":
        return (lambda: g["prefill"](ids, a0, na, audio)), (lambda: None)
    ref = [int(t) for t in g["D"][f"ref_{c}"]]
    T = int(ids.shape[0])
    n_tf = C - 1 - T
    tf = (ref * ((n_tf + 1) // len(ref) + 1))[: n_tf + 1]
    e = g["embed_prompt"](ids, a0, na, audio)
    if n_tf:
        e = mx.concatenate([e, g["emb_table"](mx.array([tf[:n_tf]]))], axis=1)
    cache = g["model"].make_cache()
    g["prefill_embeds"](e, cache)
    return (lambda: g["step"](tf[n_tf], cache)), (lambda: [kc.trim(1) for kc in cache])


def ours_case(lk, kind, c, C, clip_cache):
    """-> (call, after) on our side (bench_qwen3asr.run_case's setups, the E2E graphs)."""
    if c not in clip_cache:
        base, _, tlen = c.partition("~")
        clip_cache[c] = O.Clip(base)
        if tlen:
            clip_cache[c].ids = O.pad_ids(clip_cache[c].ids, int(tlen))
    cl = clip_cache[c]
    if kind == "enc":
        return (lambda: lk.encode(cl)), (lambda: None)
    audio = lk.encode(cl)
    if kind == "prefill":
        kv = lk.kv(len(cl.ids))
        if C:
            O.prefill(lk.gen, cl.ids, audio, cl.n_audio, kv, upto=C)
            return (lambda: O.prefill_from(lk.ptok, cl.ids, audio, cl.n_audio, kv, C)), (lambda: None)
        return (lambda: O.prefill(lk.ptok, cl.ids, audio, cl.n_audio, kv)), (lambda: None)
    full = np.concatenate([cl.ids, np.array(cl.tokens[:-1], np.int64)])
    seq = full[:C]
    kv = lk.kv(len(seq))
    O.prefill(lk.gen, seq, audio, cl.n_audio, kv, upto=len(seq) - 1)
    tok, pos = seq[-1:].copy(), np.array([len(seq) - 1], np.int64)
    return (lambda: lk.dec(tok, pos, kv).numpy()), (lambda: None)


def lean_lk():
    """Our side with only the graphs the cells need (2026-12-10: bench_qwen3asr.Lk builds 3 LM graphs, each holding its
    own 4 GB weight copy; with MLX's model + two 20 min caches the GPU working set overflowed 26.8 GB): encoder,
    token-out prefill (also fills the cache) and token-out decode."""
    from models.qwen3_asr import model as M

    class L:
        pass
    lk = L()
    sd = M.load_weights_opt()
    opts = M.runtime_options("mac-gpu")
    enc = M.build_encoder(sd, "gpu", variant="opt", options=opts)
    lk.ptok = M.build_generate(sd, "gpu", variant="opt", options=opts, tok_out=True)
    lk.dec = M.build_generate(sd, "gpu", variant="opt", options=opts, token_io=True)
    lk.gen = lk.ptok  # cache fills go through the token-out prefill (same KV writes)
    del sd
    lk._kv = {}
    lk.encode = lambda c: enc(c.features, np.array([c.n_audio], np.int64)).numpy()

    def kv(capacity):
        cap = min(M.MAX_CAP["mac"], -(-capacity // 1024) * 1024)
        have = next(iter(lk._kv), 0)
        if have < cap:
            lk._kv.clear()
            import gc
            gc.collect()
            lk._kv[cap] = M.kv_cache(cap, "gpu")
            have = cap
        return lk._kv[have]
    lk.kv = kv
    return lk


def race(fa, aa, fb, ab, burst_s=0.5, bursts=3):
    """Alternate BURSTS (2026-12-10: alternating single calls made decode 6x slow on BOTH engines -- 68 vs 10.5 ms
    standalone -- each switch between the two runtimes cost the next call; the L1 tool alternates ~1 s blocks for the
    same reason): each side runs back-to-back calls for burst_s, then the other side; >= `bursts` bursts each (one call
    per burst for calls > burst_s); the first call of each burst is a warm-up and dropped. Median of the kept calls."""
    ta, tb = [], []
    for _ in range(bursts):
        for f, a, ts in ((fa, aa, ta), (fb, ab, tb)):
            f(); a()  # burst warm-up (dropped)
            t_end = time.perf_counter() + burst_s
            while True:
                t = time.perf_counter()
                f()
                ts.append(time.perf_counter() - t)
                a()
                if time.perf_counter() >= t_end:
                    break
    return statistics.median(ta) * 1e3, statistics.median(tb) * 1e3, min(len(ta), len(tb))


def main():
    out, cells = Path(sys.argv[1]), sys.argv[2].split(",")
    parsed = [parse(c) for c in cells]
    t0 = time.time()
    g = mlx_runtime(sorted({c for _, c, _ in parsed}))
    lk = lean_lk()
    print(f"both engines loaded in {time.time() - t0:.0f} s", flush=True)
    clip_cache = {}
    pas = int(time.time())
    for i, (cell, (kind, c, C)) in enumerate(zip(cells, parsed)):
        t = time.time()
        busy0 = other_cpu()
        fo, ao = ours_case(lk, kind, c, C, clip_cache)
        fm, am = mlx_case(g, kind, c, C)
        if i % 2:  # rotate which engine goes first per cell
            m_ms, o_ms, n = race(fm, am, fo, ao)
        else:
            o_ms, m_ms, n = race(fo, ao, fm, am)
        st, busy = thermal_state(), max(busy0, other_cpu())
        fo = ao = fm = am = None
        g["mx"].clear_cache()
        with out.open("a") as f:
            for side, ms in (("ours", o_ms), ("mlx", m_ms)):
                row = {"cell": cell, "side": side, "ms": ms, "round": i, "pass": pas, "thermal_end": st,
                       "other_cpu": round(busy), "n": n, "inproc": True, "t": time.strftime("%H:%M:%S")}
                if busy > BUSY_CPU:
                    row["invalid"] = f"machine busy: other processes {busy:.0f} % CPU"
                f.write(json.dumps(row) + "\n")
        print(f"{time.strftime('%H:%M:%S')} {cell:24s} ours {o_ms:9.2f} ms  mlx {m_ms:9.2f} ms  ratio {o_ms / m_ms:.3f}"
              f"  n={n}  {time.time() - t:.0f} s  thermal {st}  other {busy:.0f} %", flush=True)


if __name__ == "__main__":
    main()
