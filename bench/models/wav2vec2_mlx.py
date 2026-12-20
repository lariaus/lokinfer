"""wav2vec2-base-960h baseline: MLX on the Mac GPU through mlx-audio's own model code
(mlx_audio/stt/models/wav2vec/wav2vec.py + the CTC head wrapper mlx_audio/stt/models/mms/mms.py), built from
base-960h's HF config.json and loaded from the HF safetensors with mlx-audio's sanitize (conv weight layout,
weight-norm g / v). Input = the processor's input_values (normalization untimed, as for every baseline).

Variants: fp32 / fp16 (all parameters and the input cast), each eager and mx.compile'd (one trace per input length).
Each variant is VERIFIED on s10 / s30 against the float64 truth (wav2vec2_common.verify) before it is timed.
One timed call = model(x) + mx.eval(logits) (MLX is lazy: eval waits for the GPU and materializes the output).

Run with the baselines' MLX venv (python 3.13, mlx-audio 0.6.4):
  ~/i/lokinfer-baselines/.venv-mlx/bin/python bench/models/wav2vec2_mlx.py --verify
  scripts/lk-lock /tmp/lokinfer-macbench.lock ~/i/lokinfer-baselines/.venv-mlx/bin/python \
      bench/models/wav2vec2_mlx.py [--variant fp16-compiled ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wav2vec2_common as C  # noqa: E402

VARIANTS = ("fp32-eager", "fp32-compiled", "fp16-eager", "fp16-compiled")


def load(dtype) -> object:
    from mlx_audio.stt.models.mms.mms import Model
    from mlx_audio.stt.models.wav2vec.wav2vec import ModelConfig
    cfg = ModelConfig.from_dict(json.loads((C.SNAPSHOT / "config.json").read_text()))
    model = Model(cfg)
    w = mx.load(str(C.SNAPSHOT / "model.safetensors"))
    model.load_weights(list(model.sanitize(w).items()), strict=True)
    model.set_dtype(dtype)
    model.eval()
    mx.eval(model.parameters())
    return model


def runner(variant: str):
    dtype = mx.float16 if variant.startswith("fp16") else mx.float32
    model = load(dtype)
    fwd = mx.compile(model.__call__) if variant.endswith("compiled") else model.__call__

    def make(x: np.ndarray):
        xa = mx.array(x[None]).astype(dtype)
        mx.eval(xa)

        def call():
            y = fwd(xa)
            mx.eval(y)
            return y
        return call
    return make


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", action="append", choices=VARIANTS)
    ap.add_argument("--verify", action="store_true", help="verify only (no timing)")
    ap.add_argument("--case", type=int, action="append", choices=C.CASES)
    ap.add_argument("--record", action="store_true", help="record the best variant per case on the results page")
    a = ap.parse_args()
    timed = []
    for v in a.variant or VARIANTS:
        make = runner(v)
        ok = True
        for clip in C.VERIFY:
            x, ref = C.truth(clip)
            y = np.array(make(x)()[0].astype(mx.float32))
            m = C.verify(y, ref)
            ok &= m["ok"]
            C.report(f"MLX {v}", "verify", clip=clip, **m, text_equal=C.ctc_text(y) == C.ctc_text(ref))
        if a.verify:
            continue
        if not ok:
            C.report(f"MLX {v}", "skip", reason="verification failed")
            continue
        for s in a.case or C.CASES:
            x = C.case_input(s)
            r = C.bench(make(x))
            timed.append((v, s, r))
            C.report(f"MLX {v}", "time", case=f"{s}s", N=x.size, T=C.frames(x.size), **r)
        mx.clear_cache()
    if a.record and timed:
        C.record_best("MLX", timed, "bench/models/wav2vec2_mlx.py")


if __name__ == "__main__":
    main()
