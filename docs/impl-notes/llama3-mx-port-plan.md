# Llama 3 MXFP8 / MXFP4 ports (G, H): plan and status

User task (2026-11-28): port Llama-3.2-3B in MLX's microscaling modes, iPhone only, and beat the fastest reference
frameworks (how-to-port-model.txt steps 14-15 required):

- G: `mlx-community/Llama-3.2-3B-Instruct-bf16` -> `mlx_lm.convert -q --q-mode mxfp8` (MLX 0.32.4, mlx-lm 0.32.2).
- H: the same with `--q-mode mxfp4`.
- Mac: not a target (the user: "Mac: not supported"); the Mac still runs the reference, goldens and the kernel tests
  where the kernels are plain Metal (no Apple10-only types).

Checkpoints: `<baselines>/models/llama3/mlx-3b-mxfp8`, `mlx-3b-mxfp4` (the bf16 source revision in
`<baselines>/models/llama3/bf16-3b.rev`).

## Formats (OCP Microscaling v1.0, as MLX stores them)

Verified 2026-11-28 on the converted files (models/llama3/mx.py = mx.dequantize bit for bit on q_proj / down_proj /
gate_proj / the embedding, both modes):
- `<name>.weight` uint32 [N, K * bits / 32]: elements little-endian in each word (mxfp8: 4 FP8 E4M3 per word; mxfp4:
  8 FP4 E2M1 per word, element j at bits 4 (j % 8)).
- `<name>.scales` uint8 [N, K / 32]: E8M0, 2^(e - 127), per 32 consecutive values of a row. No biases.
- Every Linear and the embedding (= the tied head of the 3B) quantized; the norm gains bf16. 8.25 / 4.25 bits per weight
  (3.1 / 1.6 GB).
- Exactness: every weight is exact in f32 / bf16; in f16 all of MXFP4's are, and all but ONE of MXFP8's 3.2 G
  (scale exponents >= -17 / -11: a single E4M3 subnormal times 2^-17 underflows f16's subnormal grid). An f16
  dequant is therefore exact for MXFP4 and exact up to that one weight for MXFP8 (documented, like the Q8_0 3B's 9
  norm gains).
- Conversion source: meta-llama/Llama-3.2-3B-Instruct (local, rev 0cb88a4) = the same bf16 weights as
  mlx-community/Llama-3.2-3B-Instruct-bf16 (rev 6d88ba4): checked 2026-11-29, all 254 tensors bit-identical (same
  names, shapes, bf16 bits), so the converted MXFP8 / MXFP4 files are exactly what `mlx_lm.convert` makes from the
  mlx-community checkpoint (the hub's Xet transfer had stalled; HF_HUB_DISABLE_XET=1 finished it).

## Design

Research (2026-11-28, MLX main 14dc9c6 source, iOS 27.2 SDK):
- MLX decodes MX elements with bit tricks, no LUT, no hardware types (kernels/fp8.h E4M3 -> half `(v<<7) |
  (((v+1)>>7)<<14) | sign` then *256; fp4.h E2M1 `as_type<half>((bits&7)<<9) * 16384`; E8M0 `as_type<float>(e<<23)`).
  Decode GEMV fp_qmv_fast (2 simdgroups x 4 rows, 8 values per lane); prefill: steel loaders (Fp4HalfLoader, PR
  4709) or NAX `dequantize_fp_x4` + half matmul2d on Apple10 (PRs 4712 / 4781: NAX split-K for M = 17-256,
  qmv_nax for 6-16 rows).
- Metal 4.1 (iOS / macOS 27) has native FP8 / FP4 types (metal_fp8_e4m3_format, metal_fp4_e2m1_format, ue8m0;
  packed_* with unpack<half>() lowering to air.unpack intrinsics), and MPP matmul2d accepts half x fp8_e4m3 /
  fp4_e2m1 operands with blockwise ue8m0 scales, block 32, right operand transposed: MLX's exact layout. Native
  rounding is not guaranteed = x @ f16(w)^T: an opt-in experiment behind gpu.native_apple_kernels (policy).
- Exactness of the planned decode: half(q 2^-8) (fp8) / half(q 2^-14) (fp4) exact; one half multiply by
  half(2^(k+8)) / half(2^(k+14)) gives exactly f16(w) when that power of two is a half (fp8: k in [-32, 7]; fp4:
  k <= 1): checked at fold time.

Plan (G9 / H9): the q8 kernel family with two new BITS values, 88 (mxfp8) and 84 (mxfp4), no bias (as BITS 80):
- Decode GEMV lk_q8_gemv_ks: bit-trick element decode to half2, float fma against x, the per-group power-of-two scale
  as `as_type<float>((e + 8 | 14) << 23)` folded once per group (mxfp4: VPL 32 = one group per lane per step).
- Prefill: lkt_fload_q8 (tensor loaders, iPhone) / LkQ8LoaderB (steel, Mac tests): half4 decode + one half multiply
  by the group's scale (exact f16(w)); above 1024 rows dequant + the f16 GEMM.
- Few-row, head (tied embedding: MX), embedding gather: the same decode.
- Weights used as stored (uint32 words = the bytes in order; scales uint8): no repack, except the fold's planar
  split of q|k|v / gate|up concatenation (rows only).

Deep research (agent, 2026-11-28, sources in the worklog / diaries):
- Native Apple FP8 / FP4 and blockwise-MXFP8 matmul2d measured no faster than fp16 on Apple10 (M5 / A19: MXFP8
  native 0.81-0.85x, fp4 0.89-0.93x; only int8 x int8 is ~2x) -> not used. int8 W4A8 prefill would change the
  numerics (activation quantization): out (apples to apples).
- Decode: MLX's fp_qmv decodes per element (~5-7 ops / weight, 8 B per lane per step): likely ALU-bound on the phone
  (budget ~6-7 lane-ops / weight for MXFP4 at 112 GB/s). Ours: one 32-value block per lane per step (one uint4 for
  MXFP4), 2 values per 32-bit op (Marlin masks / gpt-oss moematmul byte trick ~1.25 int ops / weight), the 2^14 / 2^8
  folded into the block scale (as_type<float>((e + 14) << 23)).
- Prefill: dequant-to-scratch + dense f16 GEMM above ~1-1.5 k rows; MLX's staged double-buffered split-K schedule
  (PRs 4682 / 4781) for 16-512 rows.

## Baselines

Research (agent, 2026-11-28):
- MXFP8: MLX Swift main only (mlx-swift >= 0.30.1 has QuantizationMode .mxfp8; our llama3-mlx-swift-main harness
  (mlx-swift 7ede4fd, MLX 14dc9c6) already loads `quantization.mode`; the same Metal kernels as MLX Python). ggml has
  no block-scaled FP8; Core AI's fp8 is per-tensor (not exact).
- MXFP4: MLX Swift main + llama.cpp: GGUF MXFP4 = the same values (E2M1 x E8M0, 32 per block; only the nibble order
  differs: lossless repack) via our own gguf-py writer on a convert_hf_to_gguf bf16 file (q / k rows permuted the same
  way); kernel_mul_mv_mxfp4_f32 / mul_mm_mxfp4 exist (no mul_mv_mma for MXFP4).
- Not exact: Core AI (iOS: palettization only; macOS fp4 forces FP8 activations), ExecuTorch (Core ML).

## Status

- 2026-11-28 16:05: G0 todo + this plan; research agents on the formats / kernels / hardware and on the baselines;
  bf16 download + both conversions running.
- 16:10 the Mac crashed / rebooted (cause unknown; nothing heavy was running); resumed.
- 16:20 G1 / G3 research done; G2 reference (models/llama3/mx.py, reference_mx.py): MXFP4 f16 greedy = mlx-lm's
  (30 / 30 tokens); MXFP8 diverges at token 12 (MLX runs bf16 activations): the float64 goldens decide.
- 2026-11-28 17:32 DONE: MXFP4 ahead of the fastest baseline on all 8 dashboard cases; MXFP8 on all 7 comparable cases
  (decode C=8192 has no exact baseline). Kernels: BITS 88 / 84 (agent), few-row tensor GEMV (VL 32 / 16 per format),
  staged MX GEMM (17-1024 rows), MXFP8 decode shape 8x1; rms-fused GEMV measured and left off. Docs:
  docs/models/llama3-mxfp8.md, llama3-mxfp4.md; diaries llama3-mxfp8 / mxfp4-iphone-gpu.md.
