# Llama 3 8-bit port: plan and status

User goal (2026-11-15; started 2026-11-17): port Llama 3 in MLX's 8-bit affine format with
`docs/how-to-port-model.txt` — Mac `mlx-community/Meta-Llama-3.1-8B-Instruct-8bit`, iPhone
`mlx-community/Llama-3.2-3B-Instruct-8bit` (the user chose the format: MLX affine, group 64). Forward pass only.
Goal (user): "optimize the hell out of this model and beat the fastest reference frameworks" (**closed 2026-11-17: ahead on all 16 cases**), on every case of both
devices (steps 14-15 required). Todo: `docs/todo.md`
"Llama 3 8-bit port" (B0-B16) + the dashboard TODO. The iPhone is unavailable at the start (user, 2026-11-17 09:08):
Mac items first, iPhone items deferred.

## Status

| step | status |
|---|---|
| B0 todo + plan | done 2026-11-17 (this doc) |
| B1 format study | done 2026-11-17 (below) |
| B2 reference | done 2026-11-17: models/llama3/reference_q8.py (float64 on the exact dequantized weights) |
| B3 study, B4 shapes | done 2026-11-17 (below) |
| B5 goldens | done 2026-11-17: q8_8b_<case>.npz (float64; torch f16 tokens = the float64 argmax everywhere) |
| B6 baselines | Mac done 2026-11-17 (llama.cpp Q8_0 + MLX recorded; Core AI unsupported); iPhone 3B next |
| B7 basic, B8 E2E test | done 2026-11-17 (every weight through dequant_q8; greedy + logit bounds pass) |
| B9 fusion plan, B10 fused kernels | done 2026-11-17 (below; opt greedy + logit bounds pass) |
| B11 kernel optimization | done 2026-11-17: Mac few-row MMA, dequantizing steel GEMM, split SwiGLU; iPhone tensor-op q8 GEMM, split SwiGLU, full-GQA decode attention (diaries) |
| B12 model optimization | done 2026-11-17: certified 8-bit LM head (iPhone decode -2.7 %; the Mac stays dense) |
| B13 dashboard | done 2026-11-17: both devices recorded with the baselines |
| B14-B15 | done 2026-11-17: ahead of the fastest baseline on all 16 cases (docs/models/llama3-8bit.md); the Mac decode settled with 3 interleaved rounds vs MLX (ahead 3.3-5.1 %) |
| B16 doc sweep | done 2026-11-17 (plan closed) |

Mac 8B, 2026-11-17 10:40 (an early recording, superseded by docs/models/llama3-8bit.md): lokinfer prefill 16 / 128 / 512 / 2048 = 39.66 / 243.71 /
886.49 / 3815.14 ms, decode C=128 / 1024 / 4096 / 16384 = 24.63 / 25.12 / 26.56 / 30.07 ms (decode C=128 read
23.14-23.23 in two earlier runs: to re-measure interleaved). Fastest baselines: prefill llama.cpp 52.6 / 241.1 /
1003.1, MLX 4528.3; decode MLX 23.8 / 25.0 / 26.0 / 32.3.

Kernels (B10-B11): M = 1 `lk_q8_gemv_ks` (K-split GEMV, 8 simdgroups x 1 row); 2-16 rows `lk_q8_gemm_fr` (llama.cpp
mul_mv_mma's few-row MMA, int8 straight into registers); 17-1024 rows `lk_q8_gemm` (steel + a B loader dequantizing
int8 tiles to half in threadgroup memory; 64x64 tiles from 64 rows); above 1024 rows dequant_q8 into an f16 scratch +
the f16 GEMM. Every M > 1 path computes x @ f16(w)^T (the weight rounded once to half, as dequant_q8).

## B1: the checkpoint (8B, read from the safetensors headers, revision 142d428)

743 tensors: 226 U32 + 517 F16 (8.0 GB). Every matmul weight is quantized, **including the embedding and the
untied LM head**: `<name>.weight` U32 `[out, in / 4]` (4 int8 values per word), `<name>.scales` and `<name>.biases`
F16 `[out, in / 64]` (one per group of 64 inputs). Norm gains stay unquantized, F16 (mlx-lm converted the bf16
originals). config.json: `"quantization": {"group_size": 64, "bits": 8}`, `tie_word_embeddings: false`, rope_scaling
llama3 (as the f16 checkpoint). Shapes, layer 0: q 4096 x 1024 words, k / v 1024 x 1024, o 4096 x 1024, gate / up
14336 x 1024, down 4096 x 3584 (K = 14336 -> 224 groups); embed and lm_head 128256 x 1024.

**Format (research agent, MLX main: ops.cpp affine_dequantize ~5508, quantized.py).** `w[r, k] = scales[r, k / 64]
* q[r, k] + biases[r, k / 64]`, q unsigned 0..255; element j of a row is byte `8 * (j % 4)` of word `j / 4`, i.e. on
little-endian the U32 buffer is exactly `uint8 q[out][in]` in natural order. Quantized: every Linear
(QuantizedLinear) and the embedding (QuantizedEmbedding). The 3B iPhone checkpoint ties its head to the quantized
embedding (`as_linear`); the 8B has its own quantized `lm_head`. MLX's kernels round differently per path (qmv:
float `scale * sum(x q) + bias * sum(x)`, never forming w; qmm: w dequantized to half before the MMA; qmv_mma: float
fma): compare with MLX by tolerance, not bit-exactly.

**MLX's dispatch on the M2 Max** (quantized.cpp `dispatch_qmm_t`): M 1-2 `qmv_fast` (2 simdgroups x 4 rows = 8 rows
per 64-thread threadgroup, 8 values per lane per step, float accumulation, `simd_sum`), M 3-16 `qmv_mma` (8x8 float
MMA, BK 128, 4 simdgroups splitting K, bytes via `as_half2(q | 0x6400) - 1024`), larger `qmm_t` (32x32x32, 2x2
simdgroups, dequant to half into threadgroup memory) or `qmm_splitk`. **llama.cpp Q8_0** (blocks of 32 int8 + one
f16 scale, symmetric, no bias): same 8.5 bits / weight, so a fair "equivalent 8-bit" baseline: M = 1
`kernel_mul_mv_q8_0_f32` (2 rows x 4 simdgroups), 2-16 rows `mul_mv_mma` (scale after the MMA up to 8 rows), above
`kernel_mul_mm` (64 x 32 x 32, dequant to half). **Core AI: not supported for this port** — its exporter has no int8
weight preset (macOS: none / 4-bit symmetric / fp8 / fp4; iOS: 4-bit palettization; coreai-models
`export/presets.py`), and no affine option at all.

**Sanity target:** ~7.5 B weights read per decode token x 1.0625 B = ~8.0 GB: ~50 tok/s at 400 GB/s nominal; the
best engines reach ~37-40 tok/s on an M2 Max (llama.cpp discussion #4167, scaled).

## What carries over from the f16 port

- The whole Llama graph (`models/llama3/model.py`): embedding, rmsnorm, RoPE from the llama3 frequency table
  (`rope_tab`, `rope_kv_opt`), GQA attention (prefill flash, split-key decode), SwiGLU, residual fusion, tail
  pruning, chunked prefill, the caller contract (ids, pos, kv -> last-row logits; token-io decode graph).
- Golden-data method (`models/llama3/goldens.py`: teacher-forced float64 passes with streamed upcast), the logit-bound
  and near-tie tests (`tests/models/test_llama3.py`), the benches and baseline harnesses (llama.cpp, MLX, Core AI on
  the Mac; llamacpp-ios, MLX Swift, Core AI on the iPhone), the measurement protocol (8 s cool-down; 30 s and
  interleaved rounds for close ~1 s cases; one case per process for Core AI's big models).

## What is new

- The weights: int8 values in groups of 64 with a per-group scale and bias (MLX affine). Every GEMV / GEMM of the
  graph reads 8-bit weights (decode: ~2x less weight traffic than f16, ~8.5 GB for the 8B), so the decode kernels
  are new: int8 GEMV with the dequant in registers, fused like the f16 ones (rmsnorm, SwiGLU, residual). Prefill
  GEMMs: dequant into the tile loads (or an unpack to f16 for big M, like lokinfer's w12 path).
- Possibly a quantized embedding and LM head (to confirm in B1).
- The iPhone model changes size: 3B (vs the 1B in f16), config to read in B1.

## B3: study for the port (kernel plan, first version)

Reusable from lokinfer: the whole f16 Llama graph and its fused ops (rmsnorm + GEMM, rope_kv_opt, attention,
residual / SwiGLU epilogues, tail pruning) and the **w12 path** built for Qwen (12-bit packed weights,
docs/kernels/gemm.md "12-bit weights"): it has exactly the op family this port needs, with a different unpack —
`gemm_add_w12_opt`, `rmsnorm_gemm[_swiglu]_w12_opt` (decode GEMVs unpacking in registers; prefill: steel GEMM with an
unpacking B loader, or `w12_unpack` to f16 scratch + the f16 GEMM for big M), `lm_head_last_w12_opt`,
`embedding_w12_opt`. The 8-bit ops follow that layout: `*_q8_opt` ops with weights as three constants (q u8 [N, K],
scales f16 [N, K / 64], biases f16 [N, K / 64]).

Per regime (from MLX's and llama.cpp's designs, B1):
- **Decode (M = 1), the main target (bandwidth: ~8 GB per token):** K-split GEMV like `lk_f16o_gemv_ks` (the f16
  decode winner), each lane reading 16 contiguous bytes per row per step (1 group = 4 lanes), float accumulation.
  The affine form makes the bias almost free: `sum_g (s_g * dot(x_g, q_g) + b_g * X_g)` with `X_g = sum(x_g)`
  computed once per call and shared by all rows (MLX does the same per lane). rmsnorm folded in like the f16
  `rmsi` variant; SwiGLU and residual epilogues as in f16.
- **Few rows (2-16):** the f16 few-row MMA kernel (`lk_f16o_gemm_fr`) with bytes -> half exactly
  (`as_half2(q | 0x6400) - 1024`, MLX / llama.cpp) and the scale / bias applied per group.
- **Prefill (M > 16):** first the unpack-to-f16 + existing steel GEMM (simple, reuses the tuned f16 path; each GEMM
  writes one matrix to an f16 scratch and reads it back: ~2x the matrix's f16 bytes of extra traffic, small next to a
  compute-bound 512-2048-row GEMM); then a steel loader that dequantizes tiles in threadgroup memory (MLX qmm_t's
  approach) if the unpack shows in the profile.
- **Embedding:** gather + dequant of one row per token (trivial). **LM head (8B untied, 3B tied):** int8 GEMV over
  128256 rows (~0.53 GB per token, 6.6 % of the decode bytes); the certified-head idea (6-bit screen) matters less
  at 8 bits but the iPhone may still want it.
Risks: matching MLX's numerics is not required (the rule is vs float64 on the dequantized weights, B5); the int8
decode GEMV must reach ~90 % of bandwidth to beat MLX / llama.cpp (they read the same bytes); prefill compute is the
same as f16 once dequantized, so the f16 prefill lead should carry over if the dequant is cheap.

## B9: fusion plan (the opt graph)

The f16 opt layer, op for op, with 8-bit weights (each weight = three constants `.q` u8 [N, K], `.s` / `.b` f16
[N, K / 64]); per layer 5 weight ops + RoPE / KV + attention, as in f16:

| f16 opt op | 8-bit op | weight (folded, rows concatenated: groups run along K, so N-concatenation is free) |
|---|---|---|
| `rmsnorm_gemm_nk_opt(h, ln1, qkv.wt)` | `rmsnorm_gemm_q8_opt(h, ln1, qkv)` | qkv = [q ; k ; v] [(Hq + 2 Hkv) hd, D] |
| `rope_kv_opt`, `attention_gqa_opt` | unchanged | — |
| `gemm_add_nk_opt(att, o.wt, h)` | `gemm_add_q8_opt(att, o, h)` | o [D, Hq hd] |
| `rmsnorm_gemm_swiglu_nk_opt(h, ln2, gateup.wt)` | `rmsnorm_gemm_swiglu_q8_opt(h, ln2, gateup)` | gateup = [gate ; up] [2F, D] |
| `gemm_add_nk_opt(mlp, down.wt, h)` | `gemm_add_q8_opt(mlp, down, h)` | down [D, F] |
| `embedding` | `embedding_q8_opt` (gather + dequant one row per token) | embed [V, D] |
| `lm_head_last_opt` | `lm_head_last_q8_opt` (K-split GEMV over the last row) | head [V, D] (3B: embed) |

Kernels per row count (one op, three paths, like the f16 nk ops; B3):
- M = 1: `lk_q8_gemv_ks` — K split across the threadgroup's simdgroups (the f16 `gemv_ks` structure), each lane
  16 bytes of a row per step (4 lanes = one 64-group), float accumulation of `s * dot(x, q) + b * sum(x)`; the
  rmsnorm folded (rmsi variant) or a separate rmsnorm dispatch; SwiGLU / residual in the epilogue.
- M = 2..16: the few-row MMA (`lk_f16o_gemm_fr`) with an 8-bit B fragment: bytes -> half exactly, scale / bias per
  group in float.
- M > 16: `dequant_q8` of the weight into a scratch f16 [N, K] + the existing steel nk GEMM (residual / SwiGLU
  epilogues as f16); a dequantizing steel loader later if the profile shows the unpack.
Fold: `fold_checkpoint_q8` writes the concatenated qkv / gateup planes once (~8 GB, like the f16 fold).

## Correctness rule (decided now, refined in B5)

The checkpoint is already quantized: "the model" is the dequantized weights. Reference = float64 on the dequantized
weights (`w = scale * q + bias` per group, to confirm in B1) for the bounds and the near-tie rule, and mlx-lm's own
greedy tokens as the framework reference (the format's own implementation, like torch f16 was for f16). lokinfer must
match the dequantized arithmetic, not the original bf16 model.
