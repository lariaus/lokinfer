"""Qwen3-ASR iPhone L1 cells: the Mac cells of every E2E scenario the iPhone runs (all but clip-20min, mac-gpu only in
bench/e2e scenarios) -> the iPhone race case shared by bench/external/iphone_kernel_race.py (ours) and KernelBench.swift
(MLX Swift, lokinfer-baselines/llama3-mlx-swift). The graph and its op shapes are device independent (same model
code, same scenarios); the iPhone options only pick other kernels for the same shapes.

Timing on the phone is wall time on the phone's clock over dependent chains (no GPU timestamps in MLX Swift), so
small ops race as chains: GEMMs 8 calls (q*:M:op), decode attention 32 calls (qlmattn:1:pos:32), prefill attention
4 (qlmattn:T:0:4), window attention 4 repeats (qwattn:M:4), emb / scatter / addpos / rms 8 (1-row rms 32). Ops with no iPhone case yet return case None (unmeasured).

    .venv/bin/python bench/l1/iphone_cells.py          # count per kind + cases still to write
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bench.l1.qwen_cells import cells as mac_cells  # noqa: E402

IPHONE_EXCLUDE = ("clip-20min",)


def iphone_case(c: dict) -> str | None:
    case, row, enc = c["case"], c["row"], c["model"] == "qwen3-asr-enc"
    if case in ("qkv", "o", "down", "gateup", "fc1", "fc2", "proj1", "proj2"):
        return f"{'qenc' if enc else 'qlm'}:{row}:{case}"
    if case == "lmattn":  # the graph's attention_qkv_opt (QK-norm + RoPE + cache write + attention), not plain qattn
        t, pos = row.split(":")
        # 2026-12-11: chained (qlmattn's calls overlapped on MLX); qlmattnd = MLX with one cache per call, as the model
        # has one cache per layer (audit: a shared cache made MLX copy it: decode 1.7x, prefill 6 % slower). Ours: the
        # same in-place cache in both
        return f"qlmattnd:{t}:{pos}:{32 if t == '1' else 4}"
    if case == "qkvattn":
        return f"qwattnc:{row}:4"  # 2026-12-10: chained (was qwattn: independent repeats, overlapped by MLX)
    if case in ("emb", "embdev"):
        return f"q{case}:{row}:8"
    if case == "scatter":
        return f"qscatter:{row}:8"
    if case == "addpos":
        return f"qaddpos:{row}:8"
    if case == "cnn":
        return f"qcnn:{row}"
    if case == "rms":
        return f"qrms:{row}:{32 if row == '1' else 8}"
    if case == "rmshead":  # the decode's fused final norm + certified head (real tables + hidden row on the phone)
        return "qrmshead:8"
    if case == "certhead":  # the prefill's head on the last row (+ argmax)
        # 2026-12-10: 1 call per timing (was 8): MLX's 8 calls are independent and overlap on the GPU, sharing the
        # 622 MB table reads in the system cache (8 x 622 MB in 31.8 ms = 156 GB/s, above one stream's DRAM rate;
        # ours 111 GB/s); the model runs the head once per prefill
        return "qhead:1"
    return None


def cells() -> list[dict]:
    out = []
    for c in mac_cells(exclude=IPHONE_EXCLUDE):
        out.append({**c, "icase": iphone_case(c), "cell": f"{c['case']}{'(enc)' if c['model'].endswith('enc') else ''} {c['row']}"})
    return out


if __name__ == "__main__":
    cs = cells()
    have = [c for c in cs if c["icase"]]
    print(f"{len(cs)} iPhone cells, {len(have)} with a race case")
    print("with case:", dict(Counter(c["icase"].split(":")[0] + ":" + c["case"] for c in have)))
    print("no case yet:", dict(Counter(c["case"] for c in cs if not c["icase"])))
