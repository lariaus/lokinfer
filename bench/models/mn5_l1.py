"""MN5.13 Level 1: every lokinfer kernel of the MN5 E2E graph against llama.cpp's own ops at the same shapes.

Reference (MN5.6, user-approved): llama.cpp `test-backend-ops perf` on the ops exported from its MN5 graphs
(bench/models/mn5_l1_llamacpp.py -> ~/.cache/lokinfer/mn5/l1/llamacpp-ub{512,1024}.json; each op repeated back to back
in one graph, time per op). Ours is timed the same way: the op repeated REPS times in one compiled graph, GPU time of
the command buffer / REPS, median of RUNS runs after a warm-up (both sides reuse the same weights, so both see the same
cache effects).

Repeats are serialized (gpu.barrier_all = 1): test-backend-ops repeats ONE graph node, which its Metal backend runs
back to back; independent repeats of ours would overlap on the GPU (hc_read read 0.3 us per call).

A cell = one lokinfer kernel (or op) and the llama.cpp ops that do the same work in its graph (its unfused elementwise
ops, concats and state copies included: they are part of its cost for that work). The exported list holds unique ops
only, so ops that occur several times per layer in its graph carry a count here (e.g. the 9 adds summing the expert
views). Shapes: T = 1 (decode), 512 and 1024 (prefill chunks; ours runs 1024-row chunks). Attention / indexer at the
export's 4096-cell context (ours: position 4095, top-2048 keys).

Usage: python bench/models/mn5_l1.py [--cells a,b] [--t 1,512,1024] [--out perf/l1/mn5-mac-l1.jsonl]"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ.setdefault("LOKINFER_GPU_BARRIER_ALL", "1")  # the repeated calls run serialized, as test-backend-ops' repeats
import lokinfer as lk  # noqa: E402
from models.mn5.model import MN5_OPTIONS  # noqa: E402
from lokinfer import _lokinfer as C  # noqa: E402

F = lk.ops.f16_gpu
L1 = Path.home() / ".cache" / "lokinfer" / "mn5" / "l1"
D = 3072
SLOT = F.MN5_SLOT
OPTS = dict(MN5_OPTIONS)  # the model's runtime settings


# --- llama.cpp side -----------------------------------------------------------------------------------------------
def _load_ref():
    rows = []
    for ub in (512, 1024):
        p = L1 / f"llamacpp-ub{ub}.json"
        if p.exists():
            for r in json.loads(p.read_text()):
                ne = [int(v) for v in re.search(r"ne=\[([^\]]*)\]", r["params"]).group(1).split(",")]
                src = re.search(r"sources=(.*)", r["params"]).group(1)
                rows.append({**r, "ne": ne, "src": src})
    return rows


REF = None
# LIVE_REF=1 (2026-12-21): the llama.cpp column re-timed next to ours instead of read from the one-time export. Under
# sustained load the M2 Max GPU clock sags (the same call read 585 -> 639 us within one process), so a stored
# reference and a late-in-run measurement of ours are not taken at the same clock. Per cell and T: test-backend-ops perf
# on only that cell's ops (their lines of ops-ub{T}.txt), alternating with ours LIVE_ROUNDS times; medians of each.
LIVE = os.environ.get("LIVE_REF", "0") == "1"
LIVE_ROUNDS = int(os.environ.get("LIVE_ROUNDS", "3"))
HITS = None  # LIVE: the reference rows a cell's theirs(t) used


def _ops_lines(ub: int) -> list[tuple[str, list[int], str]]:
    """(node name, ne[0:4], line) of every exported op of ops-ub{ub}.txt"""
    out = []
    for ln in (L1 / f"ops-ub{ub}.txt").read_text().splitlines():
        f = ln.split()
        i = len(f)
        while i > 0 and not f[i - 1].lstrip("-").isdigit():  # the node name may hold spaces ("x (view)")
            i -= 1
        if i > 6:
            out.append((" ".join(f[i:]), [int(v) for v in f[2:6]], ln))
    return out


def _live_ref(rows: list[dict], t: int) -> list[dict]:
    """re-time the exported ops behind rows (llama.cpp test-backend-ops perf on just their lines); fresh rows"""
    import subprocess
    import tempfile
    from bench.models.mn5_l1_llamacpp import BIN, parse
    lines, used, seen = [], set(), set()
    for r in rows:
        if (r["name"], tuple(r["ne"])) in seen:  # T = 1 rows exist in both exports
            continue
        seen.add((r["name"], tuple(r["ne"])))
        ub = 512 if t in (1, 512) else 1024
        for i, (nm, ne, ln) in enumerate(_ops_lines(ub)):
            if (nm == r["name"] or nm.startswith(r["name"] + " ")) and ne == r["ne"][:4] and (ub, i) not in used:
                used.add((ub, i))
                lines.append(ln)
                break
        else:
            raise KeyError(f"no exported line for {r['name']} {r['ne']}")
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write("\n".join(lines) + "\n")
    out = subprocess.run([str(BIN / "test-backend-ops"), "perf", "-b", "MTL0", "--test-file", f.name],
                         capture_output=True, text=True, check=True).stdout
    os.unlink(f.name)
    fresh = []
    for r in parse(out):
        ne = [int(v) for v in re.search(r"ne=\[([^\]]*)\]", r["params"]).group(1).split(",")]
        fresh.append({**r, "ne": ne, "src": re.search(r"sources=(.*)", r["params"]).group(1)})
    return fresh


def ref_us(op: str, t: int, pred, count: float = 1.0, need: bool = True) -> float:
    """Time of the llama.cpp op `op` at T rows matching pred(ne, src, name) (the first match; T = 1 rows exist in both
    files) times count."""
    hits = [r for r in REF if r["op"] == op and pred(r["ne"], r["src"], r["name"], t)]
    if HITS is not None:
        HITS.extend(h for h in hits if h not in HITS)
    if not hits:
        if need:
            raise KeyError(f"no llama.cpp {op} at T={t}")
        return 0.0
    return statistics.median(h["us"] for h in hits) * count


def rows_of(ne, t):  # the token dim of an activation: ne[1] for 2D, ne[2] / ne[3] for the 3D / 4D views
    return t in (ne[1], ne[2] if len(ne) > 2 else -1)


def q8mm(n, k):
    return lambda ne, src, nm, t: src.startswith(f"q8_0[{k},{n},") and ne[0] == n and ne[1] == t


# --- our side -----------------------------------------------------------------------------------------------------
R = np.random.default_rng(0)


def h16(*s, scale=1.0):
    return (R.standard_normal(s) * scale).astype(np.float16)


def f32(*s, scale=1.0):
    return (R.standard_normal(s) * scale).astype(np.float32)


def q80(n, k):
    return (R.integers(-127, 128, (n, k), dtype=np.int8),
            (np.abs(R.standard_normal((n, k // 32))) * 0.002 + 1e-4).astype(np.float16))


WARM_S, MEASURE_S = 1.0, 2.0
# LIVE_REF: the same load window as test-backend-ops (~1 s per op). The M2 Max caps the GPU clock after ~3 s of
# continuous heavy load (1390 -> ~1000 MHz; lm_head 2150 -> 3100-3500 us, llama.cpp 2264 -> 2576 on its 4th back to
# back run), so a 3 s window for ours against ~1 s for the reference measured the clock cap, not the kernel.
if os.environ.get("LIVE_REF", "0") == "1":
    WARM_S, MEASURE_S = 0.3, 0.8
# ARMS (env, JSON list of option dicts): race those option sets in one process, interleaved (A / B only, never recorded)
ARMS = json.loads(os.environ.get("ARMS", "[]"))


def pressure_level() -> int:
    """macOS thermal pressure (0 nominal, 1 moderate, 2 heavy; scripts/mac_soc_temp.py), recorded on every row: the
    llama.cpp column is a nominal-state export, so rows above 0 are not comparable to it."""
    import subprocess
    out = subprocess.run(["notifyutil", "-g", "com.apple.system.thermalpressurelevel"], capture_output=True, text=True)
    return int(out.stdout.split()[-1])


def time_ours(fn, args, reps: int, runs: int = 9, mut=()) -> float:
    """GPU us per call of fn(*args) repeated reps times in one graph (outputs all returned)."""
    dt = {np.float16: lk.f16, np.float32: lk.f32, np.int32: lk.i32, np.int64: lk.i64, np.int8: lk.i8, np.uint8: lk.u8}
    types = [(lk.MutableType if i in mut else lk.TensorType)(dt[a.dtype.type], list(a.shape)) for i, a in enumerate(args)]
    host = {i for i, a in enumerate(args) if a.dtype == np.int64}

    def g(*xs):
        out = []
        for _ in range(reps):
            r = fn(*xs)
            out += list(r) if isinstance(r, (tuple, list)) else [r]
        return tuple(out)
    ins = [lk.from_numpy(a) if i in host else lk.from_numpy(a, device="gpu", copy=True) for i, a in enumerate(args)]
    if ARMS:  # A / B in one process: arms alternate in short blocks (ab_gpu_time's method); per-arm medians
        exes = [lk.compile(g, types, options={**OPTS, **arm}) for arm in ARMS]
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < WARM_S:
            for e in exes:
                e(*ins)
                C.gpu_sync()
        C.gpu_record_cb_times(True)
        C.gpu_take_cb_times()
        per = [[] for _ in exes]
        t0 = time.perf_counter()
        while len(per[-1]) < 8 * runs or time.perf_counter() - t0 < 2 * MEASURE_S:
            for e, pa in zip(exes, per):
                for _ in range(3):
                    e(*ins)
                    C.gpu_sync()
                    cb = C.gpu_take_cb_times()
                    pa.append(sum(b - a for a, b in cb) / reps * 1e6)
        C.gpu_record_cb_times(False)
        return np.array([statistics.median(pa) for pa in per])
    exe = lk.compile(g, types, options=OPTS)
    # time-based warm-up + measurement (docs/benchmarking.md; 2026-12-21: 3 warm-up calls + 9 runs = ~10 ms of GPU
    # work at T 1, below the clock ramp: one decode cell read 17.4 or 22.4 us depending on the process)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < WARM_S:
        exe(*ins)
        C.gpu_sync()
    C.gpu_record_cb_times(True)
    C.gpu_take_cb_times()
    per = []
    t0 = time.perf_counter()
    while len(per) < runs or time.perf_counter() - t0 < MEASURE_S:
        exe(*ins)
        C.gpu_sync()
        cb = C.gpu_take_cb_times()
        per.append(sum(b - a for a, b in cb) / reps * 1e6)
    C.gpu_record_cb_times(False)
    return statistics.median(per)


def reps_for(est_us: float) -> int:
    """~4 ms of GPU work per call. 2026-12-21: the old cap of 64 left decode cells at ~0.4 ms per call; the GPU then
    idled between calls (sync + Python), the governor dropped it to ~980 MHz (prof-lokinfer power) and every T 1 cell
    read 1.6-2x slow (idx_qb 12.2 vs 4.3 us). test-backend-ops runs ~1 s of back-to-back repeats per op at ~1330 MHz."""
    return int(min(1024, max(2, 4000 / max(est_us, 1.0))))


# --- cells: name -> (ours(t) -> us, theirs(t) -> us) -------------------------------------------------------------------
Q8 = {  # cell -> (N, K, llama.cpp (N, K) list + extra ops)
    # gdp_qkv|ba|gate (2026-12-21, replaces gdp_qkv, gdp_beta|alpha, gdp_gate): the model's one packed GDP input
    # projection [qkv 16896 | beta 72 | alpha 24 | zero 32 | gate 1536] (N 18560) vs the reference's q, k, v GEMMs +
    # concats + the gate, beta and alpha GEMMs
    "gdp_qkv|ba|gate": (18560, 3072),
    # +relu2c (2026-12-21): the up projection with its clamped squared ReLU in one op (gemm_relu2c_q80_opt; replaces
    # dense_up, the shexp half of dsa_q|shexp_up and the relu2_4096 / relu2_12288 cells) vs the MUL_MAT + the
    # reference's SCALE, TANH, RELU, SQR, SCALE
    "gdp_out": (3072, 1536), "dsa_q|k|v|idx_k": (4736, 3072), "shexp_up+relu2c": (4096, 3072), "dsa_o|shexp_down": (3072, 4096),
    # dsa_q|k|v|idx_k (2026-12-21, replaces dsa_q and dsa_k|v|idx_k): the model's packed [q | k | v | indexer k]
    # projection (N 4736) vs the reference's four GEMMs
    "latent_down": (768, 3072), "latent_up": (3072, 768), "idx_qb": (512, 3072),
    "dense_up+relu2c": (12288, 3072), "dense_down": (3072, 12288),
}


def cell_q8(name):
    n, k = Q8[name]

    def ours(t):
        q, s = q80(n, k)
        x = h16(t, k)
        if name == "latent_up":  # ours: gemm_add (the shared expert's output is the residual)
            r_ = h16(t, n)
            return time_ours(lambda x_, q_, s_, r__: F.gemm_add_q80_opt_f16_gpu(x_, q_, s_, r__), [x, q, s, r_],
                             reps_for(n * k / 3e5 * max(1, t / 8)))
        op = F.gemm_relu2c_q80_opt_f16_gpu if name.endswith("+relu2c") else F.gemm_q80_opt_f16_gpu
        return time_ours(lambda x_, q_, s_: op(x_, q_, s_), [x, q, s], reps_for(n * k / 3e5 * max(1, t / 8)))

    def theirs(t):
        if name == "gdp_qkv|ba|gate":  # q | k | v GEMMs + the two concats, then the gate, beta and alpha GEMMs
            us = sum(ref_us("MUL_MAT", t, q8mm(nn, 3072)) for nn in (3072, 9216, 4608, 1536, 72, 24))
            return us + ref_us("CONCAT", t, lambda ne, src, nm, t_: ne[0] == 12288 and ne[1] == t_) + \
                ref_us("CONCAT", t, lambda ne, src, nm, t_: ne[0] == 16896 and ne[1] == t_)
        if name == "latent_up":
            # + the add of the shared expert's output (unique-op export: at T = 1 it shares node_317's shape)
            return ref_us("MUL_MAT", t, q8mm(n, k)) + ref_us(
                "ADD", t, lambda ne, src, nm, t_: ne[:2] == [3072, t_] and src.endswith(f"f32[3072,{t_},1,1]"))
        if name.endswith("+relu2c"):
            act = lambda ne, src, nm, t_: ne[:2] == [n, t_]  # noqa: E731
            return ref_us("MUL_MAT", t, q8mm(n, k)) + ref_us("SCALE", t, act, 2) + ref_us("TANH", t, act) + \
                ref_us("RELU", t, act) + ref_us("SQR", t, act)
        if name == "dsa_q|k|v|idx_k":
            return ref_us("MUL_MAT", t, q8mm(4096, k)) + 2 * ref_us("MUL_MAT", t, q8mm(256, k)) + \
                ref_us("MUL_MAT", t, q8mm(128, k))
        return ref_us("MUL_MAT", t, q8mm(n, k))
    return ours, theirs


def cell_lm_head():
    def ours(t):
        q, s = q80(262144, D)
        return time_ours(lambda x_, q_, s_: F.lm_head_last_q80_opt_f16_gpu(x_, q_, s_), [h16(t, D), q, s], 2)

    def theirs(t):  # llama.cpp computes the head on the output rows only (the last one in a prefill)
        return ref_us("MUL_MAT", 1, q8mm(262144, D))
    return ours, theirs


def cell_emb():
    def ours(t):
        q, s = q80(262144, D)
        ids = R.integers(0, 262144, t).astype(np.int64)
        return time_ours(lambda i_, q_, s_: F.embedding_q80_opt_f16_gpu(lk.ops.to_gpu(i_), q_, s_), [ids, q, s], 16)

    def theirs(t):
        return ref_us("GET_ROWS", t, lambda ne, src, nm, t_: nm == "embd" and ne[1] == t_)
    return ours, theirs


def cell_router():
    def ours(t):
        return time_ours(lambda x_, w_, b_: F.mn5_router_opt_f32_gpu(x_, w_, b_, 3.16),
                         [f32(t, D), f32(512, D, scale=0.02), f32(512, scale=0.01)], reps_for(20 * max(1, t / 8)))

    def theirs(t):
        u = ref_us("MUL_MAT", t, lambda ne, src, nm, t_: src.startswith("f32[3072,512,") and ne[:2] == [512, t_])
        u += ref_us("SIGMOID", t, lambda ne, src, nm, t_: ne[:2] == [512, t_])
        u += ref_us("ADD", t, lambda ne, src, nm, t_: nm.startswith("ffn_moe_probs_biased") and ne[1] == t_)
        u += ref_us("ARGSORT", t, lambda ne, src, nm, t_: ne[:2] == [512, t_])
        u += ref_us("GET_ROWS", t, lambda ne, src, nm, t_: nm.startswith("ffn_moe_weights-") and ne[2] == t_)
        u += ref_us("SUM_ROWS", t, lambda ne, src, nm, t_: ne[1] == t_)
        u += ref_us("CLAMP", t, lambda ne, src, nm, t_: ne[1] == t_)
        u += ref_us("DIV", t, lambda ne, src, nm, t_: ne[:2] == [10, t_])
        u += ref_us("SCALE", t, lambda ne, src, nm, t_: nm.startswith("ffn_moe_weights_scaled") and ne[2] == t_)
        return u
    return ours, theirs


_POOL = {}


def cell_experts():
    def ours(t):
        if "p" not in _POOL:
            pool = R.integers(0, 256, size=(512, SLOT), dtype=np.uint8)
            o = SLOT - 768 * 4096 // 32
            pool[:, 4096 * 768 // 2:4096 * 768 // 2 + 4096 * 768 // 32] = R.integers(118, 124, (512, 4096 * 24), np.uint8)
            pool[:, o:] = R.integers(118, 124, (512, 768 * 128), np.uint8)
            _POOL["p"] = pool
        # the reference's routing (12-20 23:55): test-backend-ops fills an exported MUL_MAT_ID's ids with a shuffle of
        # i % n_expert for i < n_used, i.e. every token on experts 0-9 (tests/test-backend-ops/main.cpp); the same
        # ids here so both sides do the same work (uniform routing over the 512 experts was a different workload:
        # 0.8 GB of expert weights streamed per projection vs 15 MB cache-resident)
        ids = np.stack([R.permutation(10) for _ in range(t)]).astype(np.int32)
        wts = (R.random((t, 10)) * 0.3).astype(np.float32)
        return time_ours(lambda z_, p_, i_, s_, w_: F.mn5_moe_experts_opt_f16_gpu(z_, p_, i_, s_, w_),
                         [h16(t, 768), _POOL["p"], ids, ids, wts], 8 if t == 1 else 2)

    def theirs(t):
        u = ref_us("MUL_MAT_ID", t, lambda ne, src, nm, t_: nm.startswith("ffn_moe_up") and ne[2] == t_)
        u += ref_us("MUL_MAT_ID", t, lambda ne, src, nm, t_: nm.startswith("ffn_moe_down") and ne[2] == t_)
        act = lambda ne, src, nm, t_: ne[:3] == [4096, 10, t_]  # noqa: E731
        u += ref_us("SCALE", t, act, 2) + ref_us("TANH", t, act) + ref_us("RELU", t, act) + ref_us("SQR", t, act)
        u += ref_us("MUL", t, lambda ne, src, nm, t_: nm.startswith("ffn_moe_weighted") and ne[2] == t_)
        u += ref_us("ADD", t, lambda ne, src, nm, t_: ne[:2] == [768, t_] and "30720" in src, 9)  # the 9 view adds
        return u
    return ours, theirs


def cell_conv():
    def ours(t):
        return time_ours(lambda x_, w_, st_, p_: F.gdn_conv_f16_gpu(x_, w_, st_, p_),
                         [h16(t, 16896), f32(16896, 4, scale=0.3), np.zeros((3, 16896), np.float16),
                          np.array([5], np.int64)], reps_for(5 + t / 20), mut=(2,))

    def theirs(t):
        u = ref_us("CONCAT", t, lambda ne, src, nm, t_: nm.startswith("conv_input") and ne[0] == t_ + 3)
        u += ref_us("SSM_CONV", t, lambda ne, src, nm, t_: ne[:2] == [16896, t_])
        u += ref_us("SILU", t, lambda ne, src, nm, t_: ne[:2] == [16896, t_])
        u += ref_us("CPY", t, lambda ne, src, nm, t_: nm == "cache_r_l0" and (f"nb[4,{4 * (t_ + 3)}," in src))
        return u
    return ours, theirs


def cell_gdp_rec():
    def ours(t):
        return time_ours(lambda y_, b_, a_, sa_, dt_, st_, p_: F.mn5_gdp_rec_f16_gpu(y_, b_, a_, sa_, dt_, st_, p_),
                         [h16(t, 16896, scale=0.5), h16(t, 72), h16(t, 24), -np.abs(f32(24)), f32(24),
                          np.zeros((1536, 128), np.float32), np.array([5], np.int64)],
                         reps_for(10 + t * 3), mut=(5,))

    def theirs(t):
        u = ref_us("RMS_NORM", t, lambda ne, src, nm, t_: nm == "node_48" and ne[3] == t_)
        u += ref_us("SCALE", t, lambda ne, src, nm, t_: nm == "node_49" and ne[3] == t_)
        u += ref_us("RMS_NORM", t, lambda ne, src, nm, t_: nm == "node_53" and ne[3] == t_)
        u += ref_us("SCALE", t, lambda ne, src, nm, t_: nm == "node_54" and ne[3] == t_)
        u += ref_us("SIGMOID", t, lambda ne, src, nm, t_: ne[:2] == [72, t_])
        u += ref_us("ADD", t, lambda ne, src, nm, t_: ne[:2] == [24, t_])
        u += ref_us("SOFTPLUS", t, lambda ne, src, nm, t_: ne[:2] == [24, t_])
        u += ref_us("MUL", t, lambda ne, src, nm, t_: ne[:2] == [24, t_])
        u += ref_us("PAD", t, lambda ne, src, nm, t_: nm == "node_64" and ne[2] == t_)
        u += ref_us("PAD", t, lambda ne, src, nm, t_: nm == "node_50" and ne[3] == t_)
        u += ref_us("PAD", t, lambda ne, src, nm, t_: nm == "node_57" and ne[3] == t_)
        u += ref_us("GATED_DELTA_NET", t, lambda ne, src, nm, t_: ne[1] == 3 * t_ + 128)
        u += ref_us("CPY", t, lambda ne, src, nm, t_: nm == "cache_s_l0" and "128,128,24" in src)
        u += ref_us("CONT", t, lambda ne, src, nm, t_: ne[:2] == [1536, t_])
        return u
    return ours, theirs


def cell_gated_norm():
    def ours(t):
        return time_ours(lambda o_, z_, w_: F.mn5_gated_norm64_f16_gpu(o_, z_, w_, 1e-5),
                         [f32(t, 1536), h16(t, 1536), f32(1536)], reps_for(3 + t / 50))

    def theirs(t):
        u = ref_us("SILU", t, lambda ne, src, nm, t_: ne[:2] == [1536, t_])
        u += ref_us("MUL", t, lambda ne, src, nm, t_: nm == "node_81" and ne[1] == t_)
        u += ref_us("RMS_NORM", t, lambda ne, src, nm, t_: ne[:3] == [64, 24, t_])
        u += ref_us("MUL", t, lambda ne, src, nm, t_: nm == ("node_85" if t_ > 1 else "node_81") and ne[1] == t_)
        return u
    return ours, theirs


def cell_hc_read():
    def ours(t):
        return time_ours(lambda s_, r_, w_: F.mn5_hc_read_f32_gpu(s_, r_, w_, 1e-5),
                         [f32(3, t, D), f32(3), f32(D)], reps_for(3 + t / 30))

    def theirs(t):
        u = ref_us("MUL_MAT", t, lambda ne, src, nm, t_: ne[:2] == [1, D * t_] and src.startswith("f32[3,1,"))
        u += ref_us("RMS_NORM", t, lambda ne, src, nm, t_: ne[:2] == [D, t_])
        u += ref_us("MUL", t, lambda ne, src, nm, t_: nm.startswith("attn_norm") and ne[1] == t_)
        return u
    return ours, theirs


def cell_hc_write():
    def ours(t):
        return time_ours(lambda s_, a_, w_, u_: F.mn5_hc_write_f32_gpu(s_, a_, w_, u_),
                         [f32(3, t, D), f32(3), f32(3), h16(t, D)], reps_for(4 + t / 20))

    def theirs(t):
        u = ref_us("MUL_MAT", t, lambda ne, src, nm, t_: nm == "node_88" and ne[1] == D * t_)
        u += ref_us("MUL_MAT", t, lambda ne, src, nm, t_: nm == "node_74" and ne[1] == D * t_)
        u += ref_us("ADD", t, lambda ne, src, nm, t_: ne[:2] == [3, D * t_])
        return u
    return ours, theirs


def cell_dsa_attn():
    P = 4096

    def ours(t):
        pos = P - t
        sel = np.stack([np.sort(R.choice(pos + i + 1, 2048, replace=False)) for i in range(t)]).astype(np.int32)
        return time_ours(lambda q_, k_, v_, s_: F.mn5_dsa_attn_opt_f16_gpu(q_, k_, v_, s_),
                         [h16(t, 4096), h16(P, 256), h16(P, 256), sel], reps_for(40 + t * 15))

    def theirs(t):
        return ref_us("FLASH_ATTN_EXT", t, lambda ne, src, nm, t_: ne[2] == t_)
    return ours, theirs


def cell_indexer():
    P = 4096

    def ours(t):
        return time_ours(lambda q_, w_, k_, p_: F.mn5_indexer_topk_opt_f16_gpu(q_, w_, k_, p_, topk=2048,
                                                                          wscale=1.0 / 512 ** 0.5),
                         [h16(t, 512), f32(t, 4), h16(P, 128), np.array([P - t], np.int64)], reps_for(20 + t * 3))

    def theirs(t):
        u = ref_us("LIGHTNING_INDEXER", t, lambda ne, src, nm, t_: ne[1] == t_)
        u += ref_us("TOP_K", t, lambda ne, src, nm, t_: ne[1] == t_)
        u += ref_us("TOP_K_MASK", t, lambda ne, src, nm, t_: ne[1] == t_)
        u += ref_us("SCALE", t, lambda ne, src, nm, t_: ne[:2] == [4, t_])
        return u
    return ours, theirs


def cell_kv_write():
    P = 4096

    # 2026-12-21: ours = the fused write (k, v and the LayerNorm'd indexer k from the packed projection); the
    # reference = its three SET_ROWS + the indexer k norm (NORM, MUL, ADD)
    def ours(t):
        def f(kc, vc, ikc, kvi_, w_, b_, p_):
            F.mn5_kvi_write_f16_gpu(kvi_, w_, b_, kc, vc, ikc, p_)
            return kvi_
        return time_ours(f, [np.zeros((P, 256), np.float16), np.zeros((P, 256), np.float16),
                             np.zeros((P, 128), np.float16), h16(t, 640), f32(128), f32(128),
                             np.array([0], np.int64)], 16, mut=(0, 1, 2))

    def theirs(t):
        u = ref_us("SET_ROWS", t, lambda ne, src, nm, t_: nm.startswith("cache_k") and f"[256,{t_},1,1]" in src, 2)
        u += ref_us("SET_ROWS", t, lambda ne, src, nm, t_: nm.startswith("cache_idx_k") and f"[128,{t_},1,1]" in src)
        for op in ("NORM", "MUL", "ADD"):
            u += ref_us(op, t, lambda ne, src, nm, t_: ne[:2] == [128, t_])
        return u
    return ours, theirs


def cells():
    c = {name: cell_q8(name) for name in Q8}
    c.update({"lm_head": cell_lm_head(), "emb": cell_emb(), "router": cell_router(), "experts": cell_experts(),
              "gdp_conv": cell_conv(),
              "gdp_rec": cell_gdp_rec(), "gated_norm": cell_gated_norm(), "hc_read": cell_hc_read(),
              "hc_write": cell_hc_write(), "dsa_attn": cell_dsa_attn(), "indexer": cell_indexer(),
              "kv_write": cell_kv_write()})
    return c


def main():
    global REF, HITS
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="")
    ap.add_argument("--t", default="1,512,1024")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    REF = _load_ref()
    have = {1} | {r["ne"][1] for r in REF if r["op"] == "MUL_MAT"}
    cs = cells()
    pick = [x for x in a.cells.split(",") if x] or list(cs)
    print(f"{'cell':<18}{'T':>6}{'ours us':>11}{'llama.cpp us':>14}{'ratio':>8}", flush=True)
    for name in pick:
        ours, theirs = cs[name]
        for t in [int(v) for v in a.t.split(",")]:
            if t not in have or (name == "lm_head" and t > 1):
                continue
            try:
                r_us = theirs(t)
            except KeyError as e:
                print(f"{name:<18}{t:>6}  reference missing: {e}", flush=True)
                continue
            if not ARMS and pressure_level() > 0:  # cool down first: rows under thermal pressure are not comparable
                print(f"  ({name} T {t}: waiting for nominal thermal pressure)", flush=True)
                while pressure_level() > 0:
                    time.sleep(15)
            if LIVE and not ARMS:  # alternate a fresh llama.cpp timing of this cell's ops with ours
                HITS = []
                theirs(t)
                hits, HITS, keep = HITS, None, REF
                ro, rt = [], []
                try:
                    for _ in range(LIVE_ROUNDS):
                        REF = _live_ref(hits, t)
                        rt.append(theirs(t))
                        REF = keep
                        ro.append(ours(t))
                    o_us, r_us = statistics.median(ro), statistics.median(rt)
                    live = True
                except (KeyError, ValueError, subprocess.CalledProcessError) as e:  # an op the export can't re-time
                    REF = keep
                    print(f"  ({name} T {t}: stored reference: {e})", flush=True)
                    r_us, o_us, live = theirs(t), ours(t), False
            else:
                o_us, live = ours(t), False
            if ARMS:
                print(f"{name:<18}{t:>6}  " + "  ".join(f"{u:.1f} ({u / r_us:.3f})" for u in o_us) +
                      f"  ref {r_us:.1f}", flush=True)
                continue
            pl = pressure_level()  # 12-21: rows at moderate pressure (GPU ~1000 MHz busy) read 1.3-1.4x slow
            flag = "" if pl == 0 else f"  (thermal pressure {pl} at the end: not comparable, not counted)"
            print(f"{name:<18}{t:>6}{o_us:>11.1f}{r_us:>14.1f}{o_us / r_us:>8.3f}{flag}", flush=True)
            if a.out:
                with open(a.out, "a") as f:
                    f.write(json.dumps({"cell": name, "t": t, "ours_us": o_us, "llamacpp_us": r_us,
                                        "ratio": o_us / r_us, "time": time.strftime("%F %T"),
                                        "pressure": pl, **({"ref": "live"} if live else {})}) + "\n")


if __name__ == "__main__":
    main()
