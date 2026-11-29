# Llama 3 MXFP8 (MLX microscaling) on lokinfer

## Supported variants

The exact checkpoints lokinfer supports (model, precision lokinfer computes in, device; GPU only here, other devices in the text below):

- llama-3.2-3b-instruct MLX MXFP8 on iPhone GPU (mlx-community/Llama-3.2-3B-Instruct-bf16 converted with mlx_lm.convert -q --q-mode mxfp8)

The Llama 3.2 3B port of [llama3.md](llama3.md) in MLX's `mxfp8` quantization mode, iPhone only (the Mac is not a
target; it runs the reference, the goldens and the kernel tests). The checkpoint is
`mlx_lm.convert -q --q-mode mxfp8` of the bf16 model (`meta-llama/Llama-3.2-3B-Instruct`, the same bf16 weights as
`mlx-community/Llama-3.2-3B-Instruct-bf16`), used as stored: no re-quantization, "the model" is the exactly dequantized
weights. Built on the q8 kernel family (the Q8_0 port's graph, [llama3-q8_0.md](llama3-q8_0.md)) with the MX element
decode as a new `BITS` value.

| size | checkpoint | target | config |
|---|---|---|---|
| 3B | `mlx_lm.convert -q --q-mode mxfp8` (MLX 0.32.4, mlx-lm 0.32.2), 8.25 bits per weight, 3.1 GB | iPhone GPU | D 3072, FFN 8192, 28 layers, 24 q / 8 kv heads, head_dim 128, head tied to the embedding |

Format (OCP Microscaling, as MLX stores it): every Linear and the embedding (= the tied head) as `<name>.weight` uint32
words holding the FP8 E4M3 (4 per word) elements little-endian, and `<name>.scales` uint8, one E8M0 scale (2^(e - 127)) per 32
consecutive values of a row; no biases; norm gains bf16. E4M3: 1 sign, 4 exponent (bias 7), 3 mantissa bits, subnormals, no infinities (max 448).

Plan and history: [impl-notes/llama3-mx-port-plan.md](../impl-notes/llama3-mx-port-plan.md); diary
[llama3-mxfp8-iphone-gpu.md](../optimization-diaries/llama3-mxfp8-iphone-gpu.md).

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
sd = M.load_weights_mx("3b-mxfp8")      # the fold (once, ~ the checkpoint's size)
gen = M.build_generate(sd, "3b-mxfp8", "gpu", "opt", options=M.runtime_options("iphone-gpu"))
dec = M.build_generate(sd, "3b-mxfp8", "gpu", "opt", options=M.runtime_options("iphone-gpu"), token_io=True)
```

`fold_checkpoint_mx` writes `~/.cache/lokinfer/llama3/weights_3b-mxfp8/`: per matrix `.q` u8 (the element bytes as
stored) and `.s` u8 (the E8M0 scales), qkv / gateup rows concatenated, norms f16. The MLX checkpoint keeps HF's
rotate-half Q / K layout (no permutation). Checkpoints are looked up in the baselines models dir
(`LOKINFER_MX_DIR`).

**Exactness in f16:** every weight is exact in f32 / bf16. In f16, all but one of the 3.2 G weights (a single E4M3 subnormal times 2^-17 underflows f16) are exact, so the M > 1
paths' `x @ f16(w)^T` uses the exact weights up to that one weight. 9 bf16 norm gains round in f16 (largest change 3e-8), as in the
Q8_0 3B (the rmsnorm ops take f16 gains); `rounded_gains.json` in the fold lists them.

## Kernels

The ops `*_mx8_opt` (`gemm_add`, `rmsnorm_gemm[_swiglu]`, `embedding`, `lm_head_last`) take `(x, q, s, ...)`, and
`dequant_mx8` (GPU + CPU); the host code is the q8 family's with `bits = 88` (docs/kernels/gemm.md "MX weights
(BITS 88 / 84)"). The element decode is in `kernels/gpu/lk_mx.h`: bit tricks (no lookup table) building the element
as a half, the power-of-two offset folded into the block scale (`lk_mx_scale`), exact for every code and scale.
Per row count (iPhone):
- **1 row** (decode): `lk_mx8_gemv_ks_*`, float accumulation, one scale per 32-value block. Shape `f16.mx8_gemv = 8x1` (decode C=1024 tune: 31.80 ms vs 33.41 for 4x4).
- **2-16 rows**: the few-row tensor GEMV `lk_f16t_gemv[_gu]_mx8_nax` (the Q8_0 port's structure: k-permuted fragments,
  8 simdgroups over K, gate-up paired), `f16.mx_gemv_nax_rows = 16`, `f16.mx8_gemv_nax_vl = 32`: prefill 16
  41.78 -> 32.72 ms against the few-row MMA.
- **17-1024 rows**: the staged tensor GEMM `lk_f16t_gemm[_gu]_mx8st_nax` (the 4-bit port's double-buffered staging
  after MLX's `qmm_t_nax_staged`), `f16.mx_staged_min_rows = 17`, `f16.mx_staged_max_rows = 1024`.
- **Above 1024 rows**: `dequant_mx8` into an f16 scratch + the f16 GEMM.
- **Head**: the dense head (`lm_head_last_mx8_opt`, f32 out) + `argmax_f32`. The rms-fused decode GEMV
  (`f16.mx_rms_gemv_fused`) exists but stays off (+1 % at best in the tune).
- **Not used**: Metal 4.1's native FP8 / FP4 types and the block-scaled `matmul2d` (MLX's exact layout) measured no
  faster than fp16 on Apple10-class GPUs (published measurements, plan doc), and their rounding is not guaranteed
  to equal `x @ f16(w)^T`.

## Correctness

- `tests/kernels/test_mx_gpu.py`: every path / option against float64, every element code and extreme scales;
  the tensor-op variants with `--device=iphone`.
- `tests/models/test_llama3_mx.py` (`--run-slow`): the opt + token-io graphs on the goldens (short / medium), the basic
  graph, and a lossless-fold check, both modes.
- The iPhone through `bench/models/bench_llama3_iphone.py --size 3b-mxfp8` (verify: short / medium identical).

## Baselines

- MLX Swift main (the `llama3-mlx-swift-main` harness on the converted checkpoint; mlx-swift `QuantizationMode .mxfp8`,
  the same Metal kernels as MLX Python): the only engine that runs these exact weights on the iPhone. Its decode at
  C=8192 dies (memory), as on the Q8_0 3B.
- llama.cpp: no block-scaled FP8 type (ggml's F8_E4M3 is per-tensor and unsupported by Metal matmul). Core AI: its fp8
  is per-tensor (not exact).

## Performance (ms, median, iPhone GPU A20 Pro, 2026-11-28)

| case | lokinfer | best baseline |
|---|---|---|
| prefill 16 | **32.62** | 33.14 (MLX Swift main) |
| prefill 128 | **84.87** | 107.22 (MLX Swift main) |
| prefill 512 | **320.62** | 377.95 (MLX Swift main) |
| prefill 2048 | **1396.82** | 1484.15 (MLX Swift main) |
| decode C=128 | **30.61** | 31.91 (MLX Swift main) |
| decode C=1024 | **31.72** | 32.80 (MLX Swift main) |
| decode C=4096 | **35.12** | 36.08 (MLX Swift main) |
| decode C=8192 | 39.23 | none (MLX Swift: out of memory) |

Every comparable case is ahead of MLX Swift main (prefill -1.6 / -20.8 / -15.2 / -5.9 %, decode -4.1 / -3.3 / -2.7 %);
C=8192 has no exact baseline (MLX Swift runs out of memory; ggml has no MXFP8). Recorded 2026-11-28 at thermal nominal
(prefill 2048 / decode 8192 at fair); decode reads ~3.1 GB of weights per token.
