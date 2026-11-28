"""An MLX MXFP4 Llama checkpoint (mlx_lm.convert --q-mode mxfp4) -> a llama.cpp GGUF holding exactly the same weights
(GGML_TYPE_MXFP4), for the llama.cpp baseline of the MXFP4 port.

    .venv/bin/python bench/models/mx_to_gguf_mxfp4.py MLX_DIR BF16_GGUF OUT_GGUF [--verify]

BF16_GGUF = convert_hf_to_gguf.py --outtype bf16 of the same HF model: it gives the metadata, tokenizer, tensor names /
order and the norms (F32). Every 2-D weight MLX quantized (all Linear + token_embd, tied head) is replaced by MXFP4
blocks built from the MLX codes + scales, no requantization:

- ggml block_mxfp4 (ggml-common.h): {uint8 e (E8M0); uint8 qs[16]}, 32 elements; qs[j] low nibble = element j, high
  nibble = element j + 16. Dequant: kvalues_mxfp4[c] * GGML_E8M0_TO_FP32_HALF(e), kvalues = doubled E2M1
  (0,1,2,3,4,6,8,12, then negated), HALF = 2^(e - 128). So kvalues[c] * 2^(e-128) = E2M1[c] * 2^(e-127): MLX's code
  nibble and scale byte copy over unchanged, only the nibble order inside a block changes.
- MLX (models/llama3/mx.py): uint32 words, element j at bits 4 * (j % 8) little-endian, i.e. byte b = elements
  2b (low) and 2b + 1 (high); scales uint8 [N, K / 32].
- attn_q / attn_k rows get convert_hf_to_gguf's RoPE permutation (LlamaModel.permute, n_head / n_head_kv): rows only,
  each row keeps its own scales, so it is lossless.
--verify dequantizes every written tensor with gguf-py (gguf.quants.dequantize) and compares it bit for bit with
mx.py's dequant of the MLX tensor (same row permutation; MLX's -0 for code 8 counted as +0), and checks the
unpacked codes / scale bytes equal the MLX ones.
"""
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

def _baselines() -> Path:  # lokinfer.local.json "baselines_dir" (env LOKINFER_BASELINES), as bench_llama3_baselines
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
    from lokinfer import localconfig
    return Path(localconfig.get("baselines_dir") or ".")


LLAMA_CPP = Path(os.environ.get("LLAMA_CPP") or _baselines() / "llama.cpp")
sys.path.insert(0, str(LLAMA_CPP / "gguf-py"))
import gguf  # noqa: E402
from gguf import quants  # noqa: E402

_spec = importlib.util.spec_from_file_location("mx", Path(__file__).resolve().parents[2] / "models/llama3/mx.py")
mx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mx)

MXFP4 = gguf.GGMLQuantizationType.MXFP4
MLX_NAMES = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
             "attn_output": "self_attn.o_proj", "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj",
             "ffn_down": "mlp.down_proj"}


def mlx_name(gname: str) -> str | None:
    if gname == "token_embd.weight":
        return "model.embed_tokens"
    p = gname.split(".")
    if p[0] == "blk" and p[2] in MLX_NAMES:
        return f"model.layers.{p[1]}.{MLX_NAMES[p[2]]}"
    return None


def permute_rows(x: np.ndarray, n_head: int) -> np.ndarray:
    """LlamaModel.permute (convert_hf_to_gguf) on the leading (row) axis; trailing axes untouched."""
    return x.reshape(n_head, 2, x.shape[0] // n_head // 2, *x.shape[1:]).swapaxes(1, 2).reshape(x.shape)


def row_heads(gname: str, n_head: int, n_kv: int) -> int | None:
    return n_head if ".attn_q." in gname else n_kv if ".attn_k." in gname else None


def to_blocks(w: np.ndarray, s: np.ndarray) -> np.ndarray:
    """MLX uint32 [N, K/8] + uint8 [N, K/32] -> block_mxfp4 bytes uint8 [N, K/32 * 17]."""
    c = mx.codes(w, 4)  # [N, K] codes 0..15
    n, k = c.shape
    c = c.reshape(n, k // 32, 32)
    qs = c[..., :16] | (c[..., 16:] << 4)
    return np.concatenate([s[..., None].astype(np.uint8), qs.astype(np.uint8)], axis=-1).reshape(n, -1)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    verify = "--verify" in sys.argv
    mlx_dir, src_path, out_path = args
    from safetensors import safe_open

    st = safe_open(os.path.join(mlx_dir, "model.safetensors"), "np")
    src = gguf.GGUFReader(src_path)
    arch = src.fields["general.architecture"].contents()
    n_head = src.fields[f"{arch}.attention.head_count"].contents()
    n_kv = src.fields[f"{arch}.attention.head_count_kv"].contents()

    wr = gguf.GGUFWriter(out_path, arch)
    for key, f in src.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture":
            continue
        if key == "general.file_type":
            wr.add_file_type(gguf.LlamaFileType.MOSTLY_MXFP4_MOE)  # the only MXFP4 ftype (1-D tensors stay F32)
            continue
        vt = f.types[0]
        if vt == gguf.GGUFValueType.ARRAY:
            wr.add_key_value(key, f.contents(), vt, sub_type=f.types[-1])
        else:
            wr.add_key_value(key, f.contents(), vt)

    n_q = 0
    for t in src.tensors:
        m = mlx_name(t.name)
        if m is None:
            assert t.tensor_type in (gguf.GGMLQuantizationType.F32,), (t.name, t.tensor_type)
            wr.add_tensor(t.name, np.array(t.data), raw_dtype=t.tensor_type)
            continue
        b = to_blocks(st.get_tensor(m + ".weight"), st.get_tensor(m + ".scales"))
        h = row_heads(t.name, n_head, n_kv)
        if h is not None:
            b = permute_rows(b, h)
        # gguf shape is reversed ([K, N]); check against the bf16 tensor
        assert (b.shape[0], b.shape[1] // 17 * 32) == tuple(int(x) for x in t.shape[::-1]), (t.name, b.shape, t.shape)
        wr.add_tensor(t.name, np.ascontiguousarray(b), raw_dtype=MXFP4)
        n_q += 1
    print(f"{n_q} MXFP4 tensors, {len(src.tensors) - n_q} kept")
    wr.write_header_to_file()
    wr.write_kv_data_to_file()
    wr.write_tensors_to_file(progress=False)
    wr.close()
    del src
    if verify:
        run_verify(st, out_path, n_head, n_kv, src_path)


def run_verify(st, out_path, n_head, n_kv, src_path):
    out = gguf.GGUFReader(out_path)
    src = {t.name: t for t in gguf.GGUFReader(src_path).tensors}
    assert [t.name for t in out.tensors] == list(src), "tensor order"
    n_ok = 0
    for t in out.tensors:
        m = mlx_name(t.name)
        if m is None:
            assert np.array_equal(np.asarray(t.data), np.asarray(src[t.name].data)), t.name
            n_ok += 1
            continue
        assert t.tensor_type == MXFP4, t.name
        h = row_heads(t.name, n_head, n_kv)
        w, sc = st.get_tensor(m + ".weight"), st.get_tensor(m + ".scales")
        if h is not None:  # permute the MLX rows first (rows are independent), then compare in row chunks
            w, sc = permute_rows(w, h), permute_rows(sc, h)
        data = np.asarray(t.data)
        for r0 in range(0, data.shape[0], 8192):  # chunked: keeps the float64 dequant of the embedding small
            got = quants.dequantize(data[r0:r0 + 8192], MXFP4)  # float32 [rows, K]
            # E2M1 code 8 is -0 in MLX, ggml's kvalues_mxfp4[8] is +0 (same code, same value): compare with -0 -> +0
            ref = mx.dequant(w[r0:r0 + 8192], sc[r0:r0 + 8192], "mxfp4", np.float32) + np.float32(0.0)
            if not np.array_equal(got.view(np.uint32), ref.view(np.uint32)):
                bad = np.count_nonzero(got.view(np.uint32) != ref.view(np.uint32))
                raise SystemExit(f"MISMATCH {t.name} rows {r0}+: {bad} elements differ")
            # and the raw codes / scale bytes themselves: unpack the GGUF blocks back to MLX element order
            raw = data[r0:r0 + 8192].reshape(got.shape[0], -1, 17)
            codes = np.concatenate([raw[..., 1:] & 15, raw[..., 1:] >> 4], axis=-1).reshape(got.shape)
            assert np.array_equal(codes, mx.codes(w[r0:r0 + 8192], 4)), f"codes differ: {t.name}"
            assert np.array_equal(raw[..., 0], sc[r0:r0 + 8192]), f"scales differ: {t.name}"
            if r0 == 0 and (t.name.startswith("blk.0.") or t.name == "token_embd.weight"):
                # sanity: the RoPE row order matches convert's bf16 tensor (MXFP4 error only, no row scramble)
                bf = np.asarray(src[t.name].data)[:got.shape[0]].view(np.uint16).astype(np.uint32) << 16
                bf = bf.view(np.float32).reshape(got.shape)
                cos = (got * bf).sum(1) / (np.linalg.norm(got, axis=1) * np.linalg.norm(bf, axis=1))
                print(f"  {t.name}: codes+scales identical, values bit-exact; "
                      f"row cos vs bf16 min {cos.min():.4f} mean {cos.mean():.4f}")
        n_ok += 1
    print(f"verify: {n_ok}/{len(out.tensors)} tensors bit-exact")


if __name__ == "__main__":
    main()
