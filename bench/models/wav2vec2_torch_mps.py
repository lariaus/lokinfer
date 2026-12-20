"""wav2vec2-base-960h baselines: PyTorch on the Mac GPU (MPS), HF transformers Wav2Vec2ForCTC from the local snapshot.

Variants (NAME = <attn>-<dtype>[-compiled]):
  sdpa-fp32, sdpa-fp16, eager-fp32, eager-fp16    attn_implementation "sdpa" / "eager", torch eager mode
  sdpa-fp32-compiled, sdpa-fp16-compiled, ...      the same model under torch.compile (inductor, MPS backend)
All run under torch.inference_mode(); fp16 = model.half() + f16 input. Input = the processor's input_values
(normalization untimed, as for every baseline). Each variant is VERIFIED on s10 / s30 against the float64 truth
(wav2vec2_common.verify) before it is timed; one timed call = model(x).logits + torch.mps.synchronize().

Run with the lokinfer .venv:
  .venv/bin/python bench/models/wav2vec2_torch_mps.py --verify [--variant sdpa-fp16 ...]
  scripts/lk-lock /tmp/lokinfer-macbench.lock .venv/bin/python bench/models/wav2vec2_torch_mps.py [--variant ...]
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wav2vec2_common as C  # noqa: E402

EAGER = ("sdpa-fp32", "sdpa-fp16", "eager-fp32", "eager-fp16")
VARIANTS = EAGER + tuple(v + "-compiled" for v in EAGER)


def load(variant: str):
    from transformers import Wav2Vec2ForCTC
    attn, dt = variant.split("-")[:2]
    dtype = torch.float16 if dt == "fp16" else torch.float32
    m = Wav2Vec2ForCTC.from_pretrained(str(C.SNAPSHOT), local_files_only=True, attn_implementation=attn).eval()
    m = m.to(dtype).to("mps")
    fwd = m
    if variant.endswith("compiled"):
        fwd = torch.compile(m)
    return fwd, dtype


def runner(variant: str):
    fwd, dtype = load(variant)

    def make(x: np.ndarray):
        xt = torch.from_numpy(x[None]).to(dtype).to("mps")

        def call():
            with torch.inference_mode():
                y = fwd(xt).logits
            torch.mps.synchronize()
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
        name = f"torch MPS {v}"
        try:
            make = runner(v)
            ok = True
            for clip in C.VERIFY:
                x, ref = C.truth(clip)
                t0 = time.perf_counter()
                y = make(x)()[0].float().cpu().numpy()
                m = C.verify(y, ref)
                ok &= m["ok"]
                C.report(name, "verify", clip=clip, **m, text_equal=C.ctc_text(y) == C.ctc_text(ref),
                         first_call_s=round(time.perf_counter() - t0, 2))
        except Exception as e:  # noqa: BLE001 - record "not supported: <reason>"
            traceback.print_exc()
            C.report(name, "error", reason=f"{type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ''}")
            continue
        if a.verify:
            continue
        if not ok:
            C.report(name, "skip", reason="verification failed")
            continue
        for s in a.case or C.CASES:
            x = C.case_input(s)
            r = C.bench(make(x))
            timed.append((v, s, r))
            C.report(name, "time", case=f"{s}s", N=x.size, T=C.frames(x.size), **r)
        torch.mps.empty_cache()
    if a.record and timed:
        C.record_best("torch MPS", timed, "bench/models/wav2vec2_torch_mps.py")


if __name__ == "__main__":
    main()
