"""Assertion 6 (bench/e2e/README.md "Same weights"): a baseline engine's converted weight files hold exactly the f16
values of the E2E card, i.e. the HF bf16 checkpoint rounded to f16 with round-to-nearest-even (the "f16 variant" is
that artifact; lokinfer converts the same way). Every tensor, bit for bit; one-time per converted file.

    .venv/bin/python -m bench.e2e.check_baseline_weights --model llama-3.2-1b-instruct --gguf FILE.gguf --mlx DIR

GGUF: q / k rows are permuted by convert_hf_to_gguf.py (the reference is permuted the same way before comparing);
1-D tensors (norm gains) are F32 there and must equal the bf16 values exactly; rope_freqs is derived, not a weight.
MLX: every tensor f16, same names as HF.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
HF = {"llama-3.2-1b-instruct": "1b", "llama-3.1-8b-instruct": "8b"}


def safetensors(path: Path) -> dict:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    out = {}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        out[k] = (v["dtype"], v["shape"], mm[8 + n + a:8 + n + b])
    return out


def ref_f16(raw: np.ndarray) -> np.ndarray:
    """bf16 bytes -> f16 (RNE, via the exact f32 value)."""
    return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32).astype(np.float16)


def bf16_f32(raw: np.ndarray) -> np.ndarray:
    return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)


def gguf_name(hf: str) -> str:
    m = {"model.embed_tokens.weight": "token_embd.weight", "model.norm.weight": "output_norm.weight",
         "lm_head.weight": "output.weight"}
    if hf in m:
        return m[hf]
    p = hf.split(".")  # model.layers.N.<a>.<b>.weight
    sub = {"input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm", "self_attn.q_proj": "attn_q",
           "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output",
           "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down"}[".".join(p[3:-1])]
    return f"blk.{p[2]}.{sub}.weight"


def permute(w: np.ndarray, n_head: int) -> np.ndarray:  # convert_hf_to_gguf.py LlamaModel.permute
    return w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(HF))
    ap.add_argument("--gguf")
    ap.add_argument("--mlx")
    a = ap.parse_args()
    from models.llama3 import pipeline_reference as PR
    size = HF[a.model]
    cfg = json.loads(Path(PR.model_file(size, "config.json")).read_text())
    ref = safetensors(Path(PR.model_file(size, "model.safetensors")))
    report = {"model": a.model, "reference": "HF bf16 -> f16 RNE", "tensors": len(ref)}
    ok_all = True
    if a.mlx:
        mlx = {}
        for f in sorted(Path(a.mlx).glob("*.safetensors")):
            mlx.update(safetensors(f))
        bad = []
        for k, (dt, shape, raw) in ref.items():
            if k not in mlx:
                bad.append(f"{k}: missing")
                continue
            mdt, mshape, mraw = mlx[k]
            if mdt != "F16" or list(mshape) != list(shape) or not np.array_equal(mraw.view(np.uint16),
                                                                                  ref_f16(raw).view(np.uint16)):
                bad.append(f"{k}: {mdt} {mshape}")
        extra = sorted(set(mlx) - set(ref))
        report["mlx"] = {"dir": Path(a.mlx).name, "checked": len(ref), "bad": bad, "extra": extra}
        ok_all &= not bad and not extra
    if a.gguf:
        sys.path.insert(0, str(Path(a.gguf).resolve().parents[2] / "llama.cpp-e2e" / "gguf-py"))
        from gguf import GGUFReader
        r = GGUFReader(a.gguf)
        gt = {t.name: t for t in r.tensors}
        bad, used = [], set()
        for k, (dt, shape, raw) in ref.items():
            name = gguf_name(k)
            if name not in gt:
                bad.append(f"{k}: missing {name}")
                continue
            used.add(name)
            t = gt[name]
            data = np.asarray(t.data).reshape(-1)
            if len(shape) == 1:
                want = bf16_f32(raw)
                same = t.tensor_type.name == "F32" and np.array_equal(data.view(np.uint32), want.view(np.uint32))
            else:
                want = ref_f16(raw).reshape(shape)
                if ".q_proj." in k:
                    want = permute(want, cfg["num_attention_heads"])
                elif ".k_proj." in k:
                    want = permute(want, cfg["num_key_value_heads"])
                same = t.tensor_type.name == "F16" and np.array_equal(data.view(np.uint16),
                                                                      want.reshape(-1).view(np.uint16))
            if not same:
                bad.append(f"{k} ({name}): {t.tensor_type.name}")
        extra = sorted(set(gt) - used - {"rope_freqs.weight"})
        report["gguf"] = {"file": Path(a.gguf).name, "checked": len(used), "bad": bad, "extra": extra}
        ok_all &= not bad and not extra
    report["ok"] = bool(ok_all)
    print(json.dumps(report, indent=1))
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
