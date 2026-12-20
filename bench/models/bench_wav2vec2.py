"""wav2vec2-base-960h, lokinfer on the Mac GPU: the forward pass at the 5 timing cases (Level 2).

The same protocol as the reference scripts (bench/models/wav2vec2_mlx.py, wav2vec2_torch_mps.py): input = the
processor's input_values (wav2vec2_common.case_input, normalization untimed), VERIFIED on s10 / s30 against the float64
truth first, then wav2vec2_common.bench (time-based warm-up, >= 30 runs and >= 2 s, median / p95). One timed call =
the compiled opt model on the waveform (CPU in) -> logits + log-probs f32[T, 32] back on the CPU, so it includes the
upload / readback the references skip (they keep the output on the GPU).

    scripts/lk-lock /tmp/lokinfer-macbench.lock .venv/bin/python bench/models/bench_wav2vec2.py \\
        [--case 1 30] [--opts '{"w2v.attn": "s4_k16_t1"}'] [--record]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import wav2vec2_common as C  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", type=int, nargs="+", choices=C.CASES)
    ap.add_argument("--opts", default="", help="JSON runtime options on top of models/wav2vec2/runtime_options.json")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--record", action="store_true", help="record each case's median on the results page")
    a = ap.parse_args()
    import lokinfer as lk
    from models.wav2vec2.model import Wav2Vec2Ctc
    m = Wav2Vec2Ctc.load("opt", json.loads(a.opts) if a.opts else None)
    if not a.no_verify:
        for clip in C.VERIFY:
            x, ref = C.truth(clip)
            y = m(x)[0]
            r = C.verify(y, ref)
            C.report("lokinfer", "verify", clip=clip, **r, text_equal=C.ctc_text(y) == C.ctc_text(ref))
            if not r["ok"]:
                sys.exit("lokinfer: verification failed")
    timed = []
    for s in a.case or C.CASES:
        x = lk.from_numpy(C.case_input(s))
        r = C.bench(lambda: m._m(x))
        timed.append(("opt", s, r))
        C.report("lokinfer", "time", case=f"{s}s", T=C.frames(C.SR * s), **r)
        print(f"lokinfer {s}s: {r['median_ms']:.3f} ms", flush=True)
    if a.record:
        C.record_best("lokinfer", timed, "bench/models/bench_wav2vec2.py")


if __name__ == "__main__":
    main()
