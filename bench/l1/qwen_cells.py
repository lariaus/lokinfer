"""Qwen3-ASR Mac L1 cells: every traced mac-gpu op shape (perf/qwen3-asr-shapes.json) -> the ab_gpu_time.py race that
scores it (case, row, MODEL, env). One cell per distinct (case, row): shapes that differ only in buffer capacities race
the same row. Prefill attention positions are not in the traced shape: offline prefill = pos 0 (whole prompt in one
call); decode = the per-request position grid."""
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DECODE_POS = [64, 256, 1024, 2048, 4096, 8192, 16384, 19583]


def cells(exclude=()):
    """exclude: scenario ids to leave out (the iPhone runs every scenario but clip-20min, bench/l1/iphone_cells.py)."""
    d = json.loads((ROOT / "perf/qwen3-asr-shapes.json").read_text())
    out = {}
    def add(case, row, model, env=""):
        out[(case, str(row), model, env)] = True
    for sid, sc in d["scenarios"].items():
        if sc.get("device") != "mac-gpu" or sid in exclude:
            continue
        for k in sc["ops"]:
            m = re.match(r"(\S+) \[(.*)\]", k)
            if not m:
                continue
            op, a = m.group(1), [int(x) for x in m.group(2).split(",")]
            t = a[0]
            if op == "rmsnorm_gemm_nk_opt_f16_gpu":
                add("qkv", t, "qwen3-asr")
            elif op == "gemm_add_nk_opt_f16_gpu":
                add("o" if a[1] == 2048 else "down", t, "qwen3-asr")
            elif op == "rmsnorm_gemm_swiglu_nk_opt_f16_gpu":
                add("gateup", t, "qwen3-asr")
            elif op == "attention_qkv_opt_f16_gpu":
                if t == 1:
                    for p in DECODE_POS:
                        add("lmattn", f"1:{p}", "qwen3-asr", "CHAIN=32")
                else:
                    add("lmattn", f"{t}:0", "qwen3-asr")
            elif op == "gemm_bias_opt_f16_gpu":
                add("qkv" if a[3] == 3072 else "proj2", t, "qwen3-asr-enc", "LN=1" if a[3] == 3072 else "")
            elif op == "gemm_bias_gelu_opt_f16_gpu":
                add("fc1" if a[3] == 4096 else "proj1", t, "qwen3-asr-enc", "LN=1")
            elif op == "gemm_bias_add_opt_f16_gpu":
                add("o", t, "qwen3-asr-enc")
            elif op == "gemm_bias_add_clamp_opt_f16_gpu":
                add("fc2", t, "qwen3-asr-enc")
            elif op == "attention_window_qkv_opt_f16_gpu":
                add("qkvattn", t, "qwen3-asr-enc")
            elif op == "layernorm_f16_gpu":
                pass  # runs inside layernorm_gemm_*: scored by the LN=1 qkv / fc1 / proj1 rows (scorecard)
            elif op == "layernorm_gemm_bias_opt_f16_gpu":  # 2026-12-09 graph: LayerNorm + qkv as one op (scored LN=1)
                add("qkv", t, "qwen3-asr-enc", "LN=1")
            elif op == "layernorm_gemm_bias_gelu_opt_f16_gpu":  # LayerNorm + fc1 (N 4096) / proj1 (N 1024) + GELU
                add("fc1" if 4096 in a[1:] else "proj1", t, "qwen3-asr-enc", "LN=1")
            elif op == "rmsnorm_lm_head_argmax_cert_opt_f16_gpu":  # the decode's final norm + head (one op since 2026-12-09)
                add("rmshead", 1, "qwen3-asr", "HIDDEN=" + str(Path.home() / ".cache/lokinfer/qwen3asr/bench/hidden/s30_last.npy"))
            elif op == "audio_cnn_opt_f16_gpu":
                add("cnn", t, "qwen3-asr-enc")
            elif op == "scatter_audio_f16_gpu":
                add("scatter", f"{t}:{a[3]}", "qwen3-asr")
            elif op == "embedding_f16_gpu":
                add("emb", t, "qwen3-asr")
            elif op == "add_pos_prefix_f16_gpu":
                add("addpos", t, "qwen3-asr-enc")
            elif op == "embedding_dev_f16_gpu":
                add("embdev", 1, "qwen3-asr")
            elif op in ("rmsnorm_f16_gpu", "rmsnorm_row_opt_f16_gpu"):
                add("rms", t, "qwen3-asr")
            elif op in ("lm_head_argmax_cert_opt_f16_gpu", "lm_head_last_opt_f16_gpu"):  # the prefill's head (+ host argmax)
                add("certhead", 1, "qwen3-asr", "HIDDEN=" + str(Path.home() / ".cache/lokinfer/qwen3asr/bench/hidden/s30_last.npy"))
            else:
                print("unmapped op:", op, file=sys.stderr)
    return [dict(case=c, row=r, model=m, env=e) for (c, r, m, e) in out]


if __name__ == "__main__":
    cs = cells()
    from collections import Counter
    print(len(cs), "cells;", dict(Counter((c["case"], c["model"]) for c in cs)))
