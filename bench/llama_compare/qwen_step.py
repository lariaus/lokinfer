"""One process = one runtime setting: Qwen3-ASR GPU decode (mode decode, args = contexts C), prefill (mode prefill,
args = prompt lengths T, random inputs) or the audio encoder (mode enc, args = golden clip seconds: 2 5 10 30 ...) median / min over 60 / 25 calls, 8 s idle before each size. Run through
setting_ab.sh, which sets the environment per variant. Several graphs in ONE process alternating calls are not a valid
A/B (each graph's weights were separate copies until I4.49, and alternating graphs thrashes residency)."""
import os, sys, time
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from models.qwen3_asr import model as M  # noqa: E402

mode, sizes = sys.argv[1], [int(v) for v in sys.argv[2:]]
sd = M.load_weights_opt()
if mode == "enc":
    sys.path.insert(0, os.path.join(ROOT, "bench", "models"))
    from bench_qwen3asr import Clip  # noqa: E402
    g = M.build_encoder(sd, "gpu", variant="opt", options=M.runtime_options("mac-gpu"))
else:
    g = M.build_generate(sd, "gpu", variant="opt", options=M.runtime_options("mac-gpu"))
rng = np.random.default_rng(0)
for n in sizes:
    if mode == "enc":
        c = Clip(f"s{n}")
        args = [c.features, np.array([c.n_audio], np.int64)]
        calls = 25
    elif mode == "decode":
        args = [np.array([11], np.int64), np.zeros((1, M.LM_D), np.float16), np.array([n - 1], np.int64), M.kv_cache(n, "gpu")]
        calls = 60
    else:
        args = [rng.integers(20, 5000, n).astype(np.int64), (rng.standard_normal((n - 18, M.LM_D)) * 0.02).astype(np.float16),
                np.array([0], np.int64), M.kv_cache(n, "gpu")]
        calls = 25
    time.sleep(8)
    for _ in range(4):
        g(*args).numpy()
    ts = []
    for _ in range(calls):
        a = time.perf_counter(); g(*args).numpy(); ts.append(1e3 * (time.perf_counter() - a))
    print(f"RES n={n} {sorted(ts)[calls // 2]:.3f} {min(ts):.3f}", flush=True)
