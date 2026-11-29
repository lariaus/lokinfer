# Llama 3 MXFP4 (MLX microscaling) on lokinfer

## Supported variants

The exact checkpoints lokinfer supports (model, precision lokinfer computes in, device; GPU only here, other devices in the text below):

- llama-3.2-3b-instruct MLX MXFP4 on iPhone GPU (mlx-community/Llama-3.2-3B-Instruct-bf16 converted with mlx_lm.convert -q --q-mode mxfp4)

The Llama 3.2 3B port of [llama3.md](llama3.md) in MLX's `mxfp4` quantization mode, iPhone only (the Mac is not a
target; it runs the reference, the goldens and the kernel tests). The checkpoint is
`mlx_lm.convert -q --q-mode mxfp4` of the bf16 model (`meta-llama/Llama-3.2-3B-Instruct`, the same bf16 weights as
`mlx-community/Llama-3.2-3B-Instruct-bf16`), used as stored: no re-quantization, "the model" is the exactly dequantized
weights. Built on the q8 kernel family (the Q8_0 port's graph, [llama3-q8_0.md](llama3-q8_0.md)) with the MX element
decode as a new `BITS` value.

| size | checkpoint | target | config |
|---|---|---|---|
| 3B | `mlx_lm.convert -q --q-mode mxfp4` (MLX 0.32.4, mlx-lm 0.32.2), 4.25 bits per weight, 1.6 GB | iPhone GPU | D 3072, FFN 8192, 28 layers, 24 q / 8 kv heads, head_dim 128, head tied to the embedding |

Format (OCP Microscaling, as MLX stores it): every Linear and the embedding (= the tied head) as `<name>.weight` uint32
words holding the FP4 E2M1 (8 per word; element j at bits 4 (j % 8), the 4-bit kernels' pair order) elements little-endian, and `<name>.scales` uint8, one E8M0 scale (2^(e - 127)) per 32
consecutive values of a row; no biases; norm gains bf16. E2M1: magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6} with a sign bit.

Plan and history: [impl-notes/llama3-mx-port-plan.md](../impl-notes/llama3-mx-port-plan.md); diary
[llama3-mxfp4-iphone-gpu.md](../optimization-diaries/llama3-mxfp4-iphone-gpu.md).

## Files and reference

- **`models/llama3/mx.py`**: a numpy reader of the MLX checkpoint (`read`) and the exact dequant (`dequant`: a 256-entry
  E4M3 / 16-entry E2M1 table times the E8M0 scale), equal to `mx.dequantize` bit for bit (checked on the embedding and
  q / down / gate projections of both modes).
- **`models/llama3/reference_mx.py`**: the model in torch on the packed weights (dequant on the fly; float64 exact, f16
  on the f16-rounded weights). Sizes `3b-mxfp8` / `3b-mxfp4`.
- **Goldens**: `python -m models.llama3.goldens 3b --format mxfp8|mxfp4` writes `<mode>_3b_<case>.npz`; the f16 tokens
  equal the float64 argmax except at near-ties.
- **MLX's own text** (mlx-lm, greedy) can depart from the goldens at a near-tie: MLX runs bf16 activations. On the MXFP8
  short case it departs at token 12, where the float64 top-2 margin is 0.17; our f16 reference equals the float64 argmax
  there.

## Using it

```python
from models.llama3 import model as M
sd = M.load_weights_mx("3b-mxfp4")      # the fold (once, ~ the checkpoint's size)
gen = M.build_generate(sd, "3b-mxfp4", "gpu", "opt", options=M.runtime_options("iphone-gpu"))
dec = M.build_generate(sd, "3b-mxfp4", "gpu", "opt", options=M.runtime_options("iphone-gpu"), token_io=True)
```

`fold_checkpoint_mx` writes `~/.cache/lokinfer/llama3/weights_3b-mxfp4/`: per matrix `.q` u8 (the element bytes as
stored) and `.s` u8 (the E8M0 scales), qkv / gateup rows concatenated, norms f16. The MLX checkpoint keeps HF's
rotate-half Q / K layout (no permutation). Checkpoints are looked up in the baselines models dir
(`LOKINFER_MX_DIR`).

**Exactness in f16:** every weight is exact in f32 / bf16. In f16, all of MXFP4 are exact, so the M > 1
paths' `x @ f16(w)^T` uses the exact weights. 9 bf16 norm gains round in f16 (largest change 3e-8), as in the
Q8_0 3B (the rmsnorm ops take f16 gains); `rounded_gains.json` in the fold lists them.

## Kernels

The ops `*_mx4_opt` (`gemm_add`, `rmsnorm_gemm[_swiglu]`, `embedding`, `lm_head_last`) take `(x, q, s, ...)`, and
`dequant_mx4` (GPU + CPU); the host code is the q8 family's with `bits = 84` (docs/kernels/gemm.md "MX weights
(BITS 88 / 84)"). The element decode is in `kernels/gpu/lk_mx.h`: bit tricks (no lookup table) building the element
as a half, the power-of-two offset folded into the block scale (`lk_mx_scale`), exact for every code and scale.
Per row count (iPhone):
- **1 row** (decode): `lk_mx4_gemv_ks_*`, float accumulation, one scale per 32-value block. Shape 4x4 (every 16-value shape within 0.3 % in the tune).
- **2-16 rows**: the few-row tensor GEMV `lk_f16t_gemv[_gu]_mx4_nax` (the Q8_0 port's structure: k-permuted fragments,
  8 simdgroups over K, gate-up paired), `f16.mx_gemv_nax_rows = 16`, `f16.mx4_gemv_nax_vl = 16`: prefill 16
  38.53 -> 20.16 ms against the few-row MMA.
- **17-1024 rows**: the staged tensor GEMM `lk_f16t_gemm[_gu]_mx4st_nax` (the 4-bit port's double-buffered staging
  after MLX's `qmm_t_nax_staged`), `f16.mx_staged_min_rows = 17`, `f16.mx_staged_max_rows = 1024`.
- **Above 1024 rows**: `dequant_mx4` into an f16 scratch + the f16 GEMM.
- **Head**: the dense head (`lm_head_last_mx4_opt`, f32 out) + `argmax_f32`. The rms-fused decode GEMV
  (`f16.mx_rms_gemv_fused`) exists but stays off (slower: +1.4 / +10.6 % in the tune).
- **Not used**: Metal 4.1's native FP8 / FP4 types and the block-scaled `matmul2d` (MLX's exact layout) measured no
  faster than fp16 on Apple10-class GPUs (published measurements, plan doc), and their rounding is not guaranteed
  to equal `x @ f16(w)^T`.

## Correctness

- `tests/kernels/test_mx_gpu.py`: every path / option against float64, every element code and extreme scales;
  the tensor-op variants with `--device=iphone`.
- `tests/models/test_llama3_mx.py` (`--run-slow`): the opt + token-io graphs on the goldens (short / medium), the basic
  graph, and a lossless-fold check, both modes.
- The iPhone through `bench/models/bench_llama3_iphone.py --size 3b-mxfp4` (verify: short identical, medium a near-tie at token 28, margin 0.0093).

## Baselines

- MLX Swift main (`llama3-mlx-swift-main` on the converted checkpoint; `QuantizationMode .mxfp4`).
- llama.cpp b12125 (Metal) on `bench/models/mx_to_gguf_mxfp4.py`'s GGUF: the MLX codes and E8M0 scales repacked into
  ggml's `block_mxfp4` (only the nibble order differs; Q / K rows permuted as convert_hf_to_gguf does), checked
  lossless on all 255 tensors.
- Core AI: iOS export is palettization only, and its macOS fp4 path forces FP8 activations (not exact).

## Performance (ms, median, iPhone GPU A20 Pro, 2026-11-28)

| case | lokinfer | best baseline |
|---|---|---|
| prefill 16 | **20.35** | 21.52 (MLX Swift main) |
| prefill 128 | **80.28** | 104.67 (MLX Swift main) |
| prefill 512 | **314.24** | 352.04 (MLX Swift main) |
| prefill 2048 | **1361.14** | 1435.47 (MLX Swift main) |
| decode C=128 | **16.56** | 17.33 (MLX Swift main) |
| decode C=1024 | **17.55** | 18.41 (MLX Swift main) |
| decode C=4096 | **20.90** | 21.23 (llama.cpp) |
| decode C=8192 | **25.08** | 25.61 (llama.cpp) |

All 8 cases are ahead of the fastest baseline (prefill against MLX Swift main: -5.4 / -23.3 / -10.7 / -5.2 %; decode
against MLX Swift main at C=128 / 1024 and llama.cpp at C=4096 / 8192: -4.5 / -4.7 / -1.6 / -2.1 %). Recorded
2026-11-28 at thermal nominal (prefill 2048 / decode 8192 at fair); the staged GEMM took prefill 512 from 358.8 to 314.2
ms.
