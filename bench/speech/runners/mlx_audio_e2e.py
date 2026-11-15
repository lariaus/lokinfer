"""mlx-audio worker for bench/speech/bench_e2e.py (runs in the mlx venv): its own Qwen3-ASR pipeline end to end
(features, encoder, prefill, greedy decode, detokenize), f16 model, English, max_tokens = 128 + 8 s, one pass up to
20 min (chunk_duration=1200, not the CLI's 30 s default). argv: MODEL_DIR CLIP_DIR CASE..."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from mlx_audio.stt import load

COOL_S = float(os.environ.get("LOKINFER_BENCH_COOL_S", "8"))


def runs_for(seconds: float) -> int:
    return 7 if seconds <= 30 else 5 if seconds <= 120 else 3 if seconds <= 300 else 1


model_dir, clip_dir, cases = sys.argv[1], sys.argv[2], sys.argv[3:]
model = load(model_dir)
audio = {c: np.load(Path(clip_dir) / f"{c}.npy") for c in ["s2"] + cases}


def run(x):
    return model.generate(x, language="English", max_tokens=int(128 + 8 * len(x) / 16000), chunk_duration=1200.0).text


for _ in range(2):
    run(audio["s2"])
for c in cases:
    x = audio[c]
    time.sleep(COOL_S)
    t = time.perf_counter()
    text = run(x)
    first = (time.perf_counter() - t) * 1e3
    ts = []
    for _ in range(runs_for(len(x) / 16000)):
        t = time.perf_counter()
        text = run(x)
        ts.append((time.perf_counter() - t) * 1e3)
    print("RESULT " + json.dumps({"impl": "mlx-audio", "case": c, "seconds": len(x) / 16000, "median_ms": float(np.median(ts)),
                                  "min_ms": float(np.min(ts)), "warmup_ms": first, "n": len(ts), "text": text.strip()}), flush=True)
