"""(bench/kernels/ab_attention_inproc.py, 2026-12-03: the own-vs-own method of docs/impl-notes/mac-attention-parity-plan.md)
In-process interleaved A/B of the 8B prefill attention (hq 32, hkv 8, hd 128): arm A = mac-gpu options (+ ARM_A),
arm B = + argv key=value. NEVER point either arm at an MLX-vendored kernel (user rule): use ARM_A="f16.attn_own=<own variant>". Alternating 1 s blocks (BLOCKS each) after a 2 s warm-up, GPU time per call from command-buffer
times; prints medians and B/A per shape (SH = T:pos,...)."""
import os, sys, time, json
import numpy as np
import lokinfer as lk
from lokinfer import _lokinfer as C
from lokinfer.ops import f16_gpu as F
HQ, HKV, HD = 32, 8, 128
extra = dict(a.split("=", 1) for a in sys.argv[1:])
extraA = dict(a.split("=", 1) for a in os.environ.get("ARM_A", "").split() if a)
blocks = int(os.environ.get("BLOCKS", "8"))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
base = {k: v for k, v in json.load(open(os.path.join(ROOT, "models/llama3/runtime_options.json")))["mac-gpu"].items() if not k.startswith(("_", "model."))}
rng = np.random.default_rng(0)
for sh in os.environ.get("SH", "2048:0,2048:2048").split(","):
    t, pos = (int(v) for v in sh.split(":"))
    cap = pos + t
    q = lk.from_numpy((rng.standard_normal((t, HQ * HD)) * 0.5).astype(np.float16), device="gpu")
    kc = lk.from_numpy((rng.standard_normal((cap, HKV * HD)) * 0.5).astype(np.float16), device="gpu")
    vc = lk.from_numpy((rng.standard_normal((cap, HKV * HD)) * 0.5).astype(np.float16), device="gpu")
    P = lk.from_numpy(np.array([pos], np.int64))
    T = lambda a: lk.TensorType(a.dtype, list(a.shape))
    fn = lambda q_, k_, v_, p_: F.attention_gqa_opt_f16_gpu(q_, k_, v_, p_, HQ, HKV)
    args = (q, kc, vc, P)
    ms = {"A": lk.compile(fn, input_types=[T(a) for a in args], options={**base, **extraA}),
          "B": lk.compile(fn, input_types=[T(a) for a in args], options={**base, **extra})}
    oa, ob = np.asarray(ms["A"](*args)).astype(np.float32), np.asarray(ms["B"](*args)).astype(np.float32)
    end = time.time() + 2
    while time.time() < end: ms["A"](*args); ms["B"](*args)
    res = {"A": [], "B": []}
    for b in range(blocks):
        for arm in (("A", "B") if b % 2 == 0 else ("B", "A")):
            C.gpu_record_cb_times(True); C.gpu_take_cb_times(); n = 0; end = time.time() + 1.0
            while time.time() < end: ms[arm](*args); n += 1
            cb = C.gpu_take_cb_times(); res[arm].append(sum(e - s for s, e in cb) / n * 1e3)
    a, bb = np.median(res["A"]), np.median(res["B"])
    print(f"T={t} pos={pos}: A {a:.3f} ms  B[{' '.join(sys.argv[1:])}] {bb:.3f} ms  B/A {bb/a:.3f}  max|A-B| {np.abs(oa-ob).max():.3g}", flush=True)
