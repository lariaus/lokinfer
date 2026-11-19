# Llama 3 4-bit port: plan and status

User goal (2026-11-18 11:15): port Llama 3 in MLX's 4-bit affine format with `docs/how-to-port-model.txt` — Mac
`mlx-community/Meta-Llama-3.1-8B-Instruct-4bit`, iPhone `mlx-community/Llama-3.2-3B-Instruct-4bit`. Forward pass
only. Goal (user): "optimize the hell out of this model and beat the fastest reference frameworks" (steps 14-15
required, both devices). Todo: `docs/todo.md` "Llama 3 4-bit port" (C0-C16) + the dashboard TODO. Follows the 8-bit
port ([llama3-q8-port-plan.md](llama3-q8-port-plan.md), [docs/models/llama3-8bit.md](../models/llama3-8bit.md)),
which this port reuses almost entirely.

## Status

| step | status |
|---|---|
| C0 todo + plan | done 2026-11-18 (this doc) |
| C1 format study | done 2026-11-18 (below) |
| C2 reference, C3 study, C4 shapes, C5 goldens | done 2026-11-18 (q4_<8b|3b>_<case>.npz: torch f16 tokens = the f64 argmax everywhere) |
| C6 baselines | iPhone llama.cpp Q4_0 + MLX Swift recorded; Mac MLX + llama.cpp Q4_0 (final: interleaved rounds); Core AI: no Llama preset (not run yet) |
| C7-C10 | done 2026-11-18: dequant_q4, BITS = 4 on every q8 kernel, *_q4_opt ops; op tests pass on both devices, 8B model tests pass, iPhone verify identical |
| C11-C12 | 2026-11-18: f16.q4_gemv / f16.q4_gemv_swiglu (Mac 4x2v32), 4x4 LM head, dense head on the 4-bit token-io decode, iPhone tensor half dequant (diaries); iPhone work paused (the user took the phone 13:05) |
| C13-C16 | see docs/todo.md |

## C1: the checkpoints (safetensors headers)

| | 8B (rev `241a666`) | 3B (rev `7f0dc92`) |
|---|---|---|
| tensors | 226 U32 + 517 F16, 4.52 GB | 197 U32 + 451 F16, 1.81 GB |
| config | `"quantization": {"group_size": 64, "bits": 4}`, untied 4-bit lm_head | same, head tied to the 4-bit embedding |

Every matmul weight (embedding and head included) is `<name>.weight` U32 `[out, in / 8]`, `scales` / `biases` F16
`[out, in / 64]`; norm gains F16. `w = s * q + b`, q unsigned 0..15. MLX packs value j of a word into bits
`4 * (j % 8)` (low nibble first): on little-endian, byte i of a row holds values 2i (low nibble) and 2i + 1 (high
nibble). Bytes per 64-group: 32 nibble bytes + 4 bytes scale / bias = 36 B = **4.5 bits per weight**; the scale /
bias planes are now 11 % of the weight traffic (5.9 % at 8 bits).

**Decode bytes per token:** 8B ~7.5 B weights x 0.5625 B = ~4.3 GB (+ KV) -> ~10.7 ms at 400 GB/s nominal, ~11.5-12
ms at the ~94 % lokinfer reaches; the 3B ~1.8 GB per token (the tied 128256 x 3072 head alone 0.22 GB, 12 %). At
these sizes the fixed costs (attention at long context, launch gaps, the LM head) weigh twice as much as in the
8-bit port.

## What carries over / what is new

Everything of the 8-bit port carries over: the graph (`models/llama3/model.py` q8 opt path, fold of qkv / gateup
rows, token-io decode graph, certified head), the op family layout (`*_q8_opt` ops with weights as three
constants), the per-M dispatch (GEMV / few-row MMA / dequantizing steel / iPhone tensor-op GEMM / dequant + f16 GEMM
above 1024 rows / split SwiGLU), the benches and harnesses (`bench_llama3*.py`, llama.cpp / MLX / MLX Swift),
the golden method (float64 on the exact dequantized weights + torch f16 on the f16-rounded dequant).

New: the nibble unpack in every kernel's weight read, and the bytes per value halve — so the decode GEMV moves
further toward its fixed costs and the prefill GEMMs keep the same compute with half the dequant input bytes.

## Plan (implementation, file by file)

1. **Reference (C2)** — `models/llama3/reference_q8.py` gains the 4-bit checkpoints (`MODELS["8b-q4"]`,
   `["3b-q4"]`); `read_tensors` keeps 4-bit weights packed (uint8 [out, in / 2]) and `dequantize` detects the width
   from the shapes (q columns x 2 == groups x 64) and unpacks low / high nibbles before `s * q + b`. Checked bit for
   bit against `mx.dequantize(bits=4)` (`.venv-mlx`) and mlx-lm's greedy tokens.
2. **Goldens (C5)** — `goldens.py --format q4` (same cases and method as q8: float64 G-true, G-f16w, torch f16 on MPS)
   -> `q4_<size>_<case>.npz`.
3. **Ops (C7 / C10)** — `python/lokinfer/ops/f16.py` / `f16_gpu.py`: `dequant_q4` (CPU + GPU) and the `*_q4_opt` op
   family (`gemm_add_q4_opt`, `rmsnorm_gemm[_swiglu]_q4_opt`, `embedding_q4_opt`, `lm_head_last_q4_opt`,
   `lm_head_argmax_cert_q4_opt`): same signatures as q8 with q u8 [N, K / 2].
4. **Host (C10)** — `kernels/gpu/f16_gpu.cpp`: `Q8Psos` gains `bits` and a kernel-name prefix; `prepareQ4` = prepareQ8
   with bits 4 (pipelines `lk_q4_*`, `lk_f16t_gemm*_q4_nax*`); every run function takes the packed row stride
   (K * bits / 8). One host path, two widths: every option (`f16.q8_*`) applies to both unless a `f16.q4_*` override
   shows up as needed during C11-C14.
5. **Metal (C10)** — `kernels/gpu/f16_fused.metal` / `f16_tensor.metal`: a `BITS` template parameter on
   `lk_q8_gemv_ks`, `lk_q8_rmsi_gemv_ks`, `lk_q8_cert_rescore_ks`, `LkQ8LoaderB`, `lk_q8_gemm`, `lk_q8_gemm_sk`,
   `lk_q8_gemm_fr`, the tensor-op loader, the embedding and dequant kernels; 4-bit instantiations named `lk_q4_*`.
   Per kernel the unpack: GEMV lanes keep 16 values per step (8 bytes = one `uint2`), nibbles to float by mask /
   shift first (MLX's pre-scaled-x trick in C11); loaders: `(v & 0x000f000f) | 0x64006400` -> half2 exactly (both
   nibbles of the word via shifts 0 / 4 / 8 / 12), then `half(fma(s, q, b))` like dequant_q4.
6. **Model (C7-C12)** — `models/llama3/model.py`: sizes `8b-q4` / `3b-q4` (configs = 8b / 3b), `load_weights_q4`,
   `fold_checkpoint_q4` + certified tables, the q4 opt path in `build_generate` (the q8 path parameterized by the op
   family).
7. **Tests** — `tests/kernels/test_q4_gpu.py` (every path, shape and option vs float64, incl. the cert head),
   `tests/kernels/test_dequant_q4.py`, `tests/models/test_llama3.py` 4-bit basic / opt / certified.
8. **Benches (C6 / C13)** — `bench_llama3.py --size 8b-q4`, `bench_llama3_baselines.py` (MLX on these checkpoints,
   llama.cpp Q4_0 GGUF), `bench_llama3_iphone.py --size 3b-q4`; perfdb DEFAULT_META entries.

## Correctness rule

As the 8-bit port (docs/correctness-testing.md "Model-level 8-bit rules"): "the model" is the exactly dequantized
weights; greedy tokens vs the float64 goldens with the near-tie rule; logit bounds vs torch f16's error on the
f16-rounded dequant; every M > 1 path computes `x @ f16(w)^T` (exact here: s * q + b with q <= 15 rounds once).

## C3: study for the port (research agent 2026-11-18, MLX / llama.cpp / Core AI sources read)

**MLX** (`mlx/backend/metal/kernels/quantized.h`): decode `qmv_fast` bits 4 = 16 values (8 B) per lane per row, 2
simdgroups x 4 rows = 8 rows per threadgroup, no K-split; the nibbles are never shifted: `load_vector` pre-scales x
(x0, x1 / 16, x2 / 256, x3 / 4096) and `qdot` reads `uint16` words masked `0x000f / 0x00f0 / 0x0f00 / 0xf000`;
`scale * accum + sum(x) * bias`, float. M 3-16 (no NAX): `affine_qmv_mma` (PR #4787, 2026-11-02; WK = 4 simdgroups
over 128-wide K chunks, BN 16 / 32, `uint4` = 16 B per lane per 8-row tile, nibble -> half by `| 0x6400` - 1024,
float `fma(q, s, b)` into 8x8 fragments). Prefill: `qmm_t` with `QuantizedBlockLoader` (32x32x32; each thread 4 B
= 8 nibbles, one scale / bias, half into threadgroup memory); NAX: `qmm_t_nax` staged schedule (raw words + s / b
of step k + 1 in registers, double-buffered threadgroup W tile, activations straight from device; split-K from M 8).
**llama.cpp** Q4_0: `kernel_mul_mv_q4_0_f32` (4 rows x 2 simdgroups, 8 B per lane per row, the same pre-scaling
trick); `mul_mv_mma_q4_0` for 2-16 rows (#29869, high nibble left in place, B pre-divided by 16); `mul_mm` 64x32x32
dequant into threadgroup memory; the Metal 4 tensor path (`mpp::tensor_ops::matmul2d`, 128x64 tiles, weight tile
dequantized into threadgroup memory, activations as a device tensor) on M5 / A19 only.
**Baselines:** llama.cpp **Q4_0** (4.5 bpw like MLX g64, the fastest 4-bit type on Metal: M1 Max 7B pp512 536 /
tg128 61.4 vs Q4_K_M 470 / 49.2); MLX / MLX Swift on these checkpoints; **Core AI**: no Llama 3.x preset (exported
through the qwen2 path with `--experimental`, as the f16 port did), 4-bit presets: macOS INT4 symmetric per block of
32, iOS 4-bit palettized (LUT per 32 output channels) -> a different format, but a candidate fastest baseline: try
it in C6, keep it if it exports and runs.

Consequences for the kernels: GEMV = the 8-bit K-split structure with 8 B per lane per row (16 values), the
pre-scaled-x / uint16-mask dot (no shifts) and 2 lanes... 4 lanes per group as now; more rows per threadgroup or more
K per step to keep >= 16 B per lane in flight (C11 A/B). Few-row: our lk_q8_gemm_fr with a 4-bit fragment loader
(`| 0x6400` trick, exact half(fma(s, q, b))). Loaders (steel, tensor): 4 B = 8 nibbles per thread-step -> half
exactly. Never dequantize 4-bit weights to an f16 scratch for M <= 1024 (4x the weight bytes).

## C9: fusion plan (the opt graph)

The 8-bit opt graph (llama3-q8-port-plan.md B9) op for op, with the `*_q4_opt` ops on the same fold
(`fold_checkpoint_q8` writes `weights_<size>` for both widths: qkv = [q ; k ; v], gateup = [gate ; up] rows of the
packed planes, groups along K so stacking rows is exact): `embedding_q4_opt`, `rmsnorm_gemm_q4_opt` (qkv),
`rope_kv_opt`, `attention_gqa_opt` (full GQA on the iPhone, G = 2 on the Mac: llama3 runtime_options.json),
`gemm_add_q4_opt` (o, down), `rmsnorm_gemm_swiglu_q4_opt` (gate|up; split SwiGLU up to 1024 rows),
`lm_head_last_q4_opt` / `lm_head_argmax_cert_q4_opt` (token-io decode). `models/llama3/model.py` picks the op family
by the size's width (`BITS`). Per M: GEMV (M = 1) / few-row MMA (2-16) / steel with the 4-bit loader (Mac, 17-1024)
or the tensor-op GEMM (Apple10+) / dequant_q4 + f16 GEMM above 1024 rows (to revisit: the scratch costs 4x the
weight bytes at 4 bits vs 2x at 8; C11).

## C11-C14 notes (2026-11-18)

- Settings shared through `models/llama3/runtime_options.json` mac-gpu also reach the f16 / 8-bit 8B graphs: the
  decode attention keys-per-split rule (`keys<=256:256; keys<=2048:0; keys<=8192:768; *:1024`) changes their
  dispatch sizes too (results identical; the long-context rules measured on the shared attention kernel; at <= 256
  keys only the 4-bit graph's attention_rope_kv_opt skips the combine). The 4-bit-only knobs have their own keys
  (`f16.q4_gemv`, `f16.q4_gemv_swiglu`, `f16.q4_half_dequant`, `f16.q4_rms_gemv_fused`).
- The 4-bit graph uses `attention_rope_kv_opt` (RoPE + KV write in the decode attention prologue; bit-identical to
  rope_kv_opt + attention_gqa_opt); the f16 / 8-bit graphs could adopt it after their own measurement.
- iPhone items deferred while the user has the phone (docs/todo.md C14 sub-item).
