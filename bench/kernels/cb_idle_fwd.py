"""S11 item (2026-12-10): do our command buffers hold GPU idle their kernels do not, in the REAL forward pass?

The 2026-12-09 L1 races saw big-row LM calls whose command-buffer span was 1.7-2.3x their kernels' time (401@0
attention: 553 us of kernels in a 1856 us buffer), only when several dispatches ran back to back in one process holding
many buffers. This checks the real Qwen3-ASR LM graphs (the E2E's token-out prefill and token_io decode) on real inputs:

  busy   = command-buffer GPU span per call (lokinfer.prof.overhead.measure: no per-kernel timestamps, the clean number)
  kernels = sum of per-kernel GPU times of the same call (the module's profile level 1, prof-lokinfer run's source)

busy / kernels ~ 1 -> no hidden idle in the forward pass (the L1 observation was a race-harness state); >> 1 -> real
idle to chase (next: N vs N-1 chains, barriers on / off; docs/todo.md S11 item).

    PYTHONPATH=python:. .venv/bin/python bench/kernels/cb_idle_fwd.py [clip ...]   (Mac GPU, quiet machine)
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "bench" / "models"), str(ROOT / "bench" / "l2")]
import bench_qwen3asr as O  # noqa: E402
from qwen_l2_ab import lean_lk  # noqa: E402

from lokinfer import _lokinfer as C  # noqa: E402
from lokinfer.prof.overhead import measure, summarize  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts"))
from mac_soc_temp import pressure_level  # noqa: E402


def kernel_gaps(mod, call, iters=5):
    """Per-kernel GPU [start, end] of `iters` calls (profile level 1) -> per call: kernel sum, span, the gaps between
    consecutive kernels (GPU idle inside the call) with the ops around the largest ones."""
    exe = mod._exe
    exe.take_profile()
    exe.set_profile(1, False)
    for _ in range(iters):
        call()
    exe.set_profile(0)
    raw = json.loads(exe.take_profile())
    names = {o[0]: o[1] for o in raw["ops"]}
    out = []
    for c in raw["calls"]:
        ks = sorted(c["kernels"], key=lambda k: k[3])
        ksum = sum(k[4] - k[3] for k in ks)
        span = ks[-1][4] - ks[0][3]
        gaps = sorted(((ks[i + 1][3] - ks[i][4], names.get(ks[i][0]), names.get(ks[i + 1][0]),
                        ks[i + 1][1] - ks[i][2]) for i in range(len(ks) - 1)), reverse=True)
        out.append({"kernels": len(ks), "sum_us": ksum / 1e3, "span_us": span / 1e3, "top_gaps": gaps[:3],
                    "gaps_over_100us": sum(1 for g in gaps if g[0] > 100e3)})
    return out


def main():
    clips = sys.argv[1:] or ["s10", "s111"]
    lk = lean_lk()
    for clip in clips:
        cl = O.Clip(clip)
        audio = lk.encode(cl)
        kv = lk.kv(len(cl.ids) + len(cl.tokens))
        cases = {
            f"prefill:{clip} (T={len(cl.ids)})": (lk.ptok, lambda: O.prefill(lk.ptok, cl.ids, audio, cl.n_audio, kv)),
        }
        O.prefill(lk.gen, cl.ids, audio, cl.n_audio, kv)
        tok, pos = np.array([cl.tokens[0]], np.int64), np.array([len(cl.ids)], np.int64)
        cases[f"decode:{clip}@{len(cl.ids) + 1}"] = (lk.dec, lambda: lk.dec(tok, pos, kv).numpy())
        for name, (mod, call) in cases.items():
            for _ in range(20):
                call()
            s = summarize(measure(call, 30, C.host_time, C.gpu_record_cb_times, C.gpu_take_cb_times))
            ks = kernel_gaps(mod, call)
            print(f"{name}: no-timestamp call: busy {s['busy'] * 1e6:.0f} us, e2e {s['e2e'] * 1e6:.0f}, buffers "
                  f"{s.get('buffers')}, cb gaps {s['gaps'] * 1e6:.0f} us", flush=True)
            for k in ks:
                g = k["top_gaps"][0]
                print(f"  profiled call: {k['kernels']} kernels, sum {k['sum_us']:.0f} us, span {k['span_us']:.0f} us "
                      f"(span / sum {k['span_us'] / k['sum_us']:.2f}), {k['gaps_over_100us']} gaps > 100 us, largest "
                      f"{g[0] / 1e3:.0f} us {g[1]} -> {g[2]} (host gap {g[3] / 1e3:.1f} us)", flush=True)
            print(f"  thermal pressure level {pressure_level()}", flush=True)

if __name__ == "__main__":
    main()
