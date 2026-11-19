# Small-M f16 GEMMs on Apple GPUs (M2 Max): llama.cpp mul_mm vs our steel tiles

> Profiling tools: `tools/prof-lokinfer` (Rust) is the profiler; `tools/prof-lokinfer-legacy` is the Python tool it replaced (the same commands and run format, kept as the reference of the parity tests); see [docs/profiling.md](../profiling.md) "Two profilers".

Research note, 2026-11-11. Read-only study: no code was changed and nothing was benchmarked. Scope: Qwen3-ASR LM
prefill GEMMs on the Mac (M2 Max, Apple8, no tensor ops) at M = 30-400. The shapes are qkv K=2048 N=4096, o K=2048
N=2048, gate|up K=2048 N=2x6144 (SwiGLU), and down K=6144 N=2048.

Labels: **[E]** = evidence (local source with file:line, a fetched source, or our own recorded measurements).
**[I]** = inference (my reasoning, not measured).

## 0. Problem statement and budget

- [E] Prefill at 2 s (T = 50) is 44.5 ms for us vs 32.6 ms for llama.cpp. Our profile (docs/worklog.md 08:35) breaks
  ours down as:
  - unpack: 10.2 ms;
  - f16 GEMMs: 33.3 ms (qkv / o / down at 3.8 TF/s, gate|up at 4.7 TF/s);
  - everything else: about 3 ms.
- [I] Per layer at M = 50 the GEMMs are 0.84 (qkv) + 0.42 (o) + 2.52 (gate|up) + 1.26 (down) = 5.0 GFLOP. Over 28
  layers that is 141 GFLOP. So our GEMMs alone (33.3 ms) already take as long as llama.cpp's whole prefill.
- [I] llama.cpp's mul_mm must therefore reach at least about 5-5.5 TF/s on these shapes (about 6.5-7 TF/s counting
  the padded 64 rows).
- [I] That makes llama.cpp's kernel about 1.3-1.5× more efficient per FLOP than our 32x32x32_2x2. Both pad M = 50 to
  64, so padding does not explain the difference.

## 1. llama.cpp's Metal mat-mul vs our steel kernel

All paths are under `<baselines>/llama.cpp/ggml/src/ggml-metal/`.

### 1.1 Which kernel runs at which row count

| ne11 (our M) | kernel | condition (file:line) |
|---|---|---|
| 2-16 (type-dependent minimum) | `kernel_mul_mv_mma_*` (few-row MMA, split K across simdgroups, no threadgroup tile staging) | `ggml-metal-ops.cpp:2732`, `ggml-metal-common.cpp:143-151`, `GGML_METAL_MMA_ROWS_MAX = 16` (`:126`) |
| 2-8 | `kernel_mul_mv_ext_*` (`nsg = 2`, `r1ptg` 2-5) | `ggml-metal-ops.cpp:2752-2852` |
| > 8, K ≥ 64 | `kernel_mul_mm` | `ggml-metal-common.cpp:35-42`, dispatch `ggml-metal-ops.cpp:2853-2898` |

At M = 30-400, only `kernel_mul_mm` matters.

### 1.2 `kernel_mul_mm` (non-tensor path, used on M1-M4)

The kernel is `kernels/mul_mm.metal:150-364`. The f16 instantiation is at `:896`:
`kernel_mul_mm<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, half4x4, 1, dequantize_f16, half,
half4x4, float, float2x4>`.

**Tile and threads**
- [E] Each threadgroup computes 64 weight rows (N) × 32 activation rows (M), with NK = 32 (`:168-171`).
- [E] It uses 4 simdgroups (128 threads; `nsg = N_MM_SIMD_GROUP_X*Y`, `ggml-metal-device.cpp:1019`).
- [E] Each simdgroup owns 32 (N) × 16 (M) of the output, held as 8 `simdgroup_float8x8` accumulators (`:210`).
- [E] Per k8 step a simdgroup does 4 weight-fragment loads, 2 activation-fragment loads and 8 MMAs (`:298-317`).

**Operand precision**
- [E] The fragments are `simdgroup_half8x8` (`S0_8x8`, `S1_8x8`). The MMA is
  `simdgroup_multiply_accumulate(float, half, half, float)` (`:314`): half operands, float accumulators.
- [E] The f32 activations are converted to half when stored to threadgroup memory (`:286`). So the math precision is
  the same as ours, and the f32 activations only add a little load traffic.

**Threadgroup memory layout**
- [E] Both tiles are stored as 8×8 blocks, each 64 contiguous elements: `sa + 64*ib + 8*ly + lx` (`:228-234`) and
  `sb + 64*ib + 8*ly` (`:281-286`).
- [E] Every fragment read is `simdgroup_load(m, ptr + 64*i, 8)` from a contiguous 128-byte block (`:302`, `:308`).
- [E] The weight tile (rows = N, contiguous along K in memory, the same [N, K] layout as our w12 scratch) is
  **transposed on the store side**: each thread writes 16 scalar halves (`:229-234`).
- [E] The activations are written as one `half2x4` vector per thread (`:286`).
- [E] Threadgroup memory is 4096 + 2048 bytes (8192 bytes when output bounds checks are compiled in;
  `ggml-metal-device.cpp:1014-1016`).
- [E] There is no padding, no double buffering, and two `threadgroup_barrier`s per K step of 32 (`:219/239` and
  `:292`).

**Global loads**
- [E] Weights: each thread loads one `half4x4` (16 halves = 32 B) per K step (`dequantize_f16`, nl = 1).
- [E] Activations: each thread loads one `float2x4` (8 floats = 32 B) per K step (`:286`).

**Edges**
- [E] Load row indices are **clamped** (`lr0`, `lr1` at `:184-185`), so a partial M or N tile still runs the
  unconditional vector-load path. The extra rows read duplicate data, and only the store is masked.
- [E] Input K tails (`FC_mul_mm_bc_inp`, K % 32) and output edges (`FC_mul_mm_bc_out`, N % 64 or M % 32) are Metal
  function constants (`:4-5`; set at `ggml-metal-device.cpp:972-998`). Aligned shapes compile with no checks at all.

**Store**
- [E] Full tiles go `simdgroup_store` straight to device memory (`:322-330`). Only partial tiles are staged through
  threadgroup memory (`:331-360`).
- [E] The output is f32.

**Grid**
- [E] `dispatch_threadgroups(ceil(ne11/32), ceil(ne01/64), ...)` (`ggml-metal-ops.cpp:2898`). Grid x walks the M
  tiles, so the ceil(M/32) threadgroups that share a 64-row weight tile are adjacent in dispatch order.
- [E] There is no split-K and no swizzle.

**Graph-level concurrency**
- [E] Independent nodes run concurrently: memory-range tracking plus reordering in `ggml-metal-common.cpp:410-594`,
  `use_concurrency` in `ggml-metal-context.m:142`.
- [I] So separate q / k / v GEMMs, and separate gate / up GEMMs, overlap and fill each other's tails. Our fused qkv
  and gate|up kernels give a similar effect.

### 1.3 Our steel 32x32x32_2x2

Sources:
- the kernel: `kernels/gpu/f16_fused.metal:85-150`;
- the w12 direct kernel: `:795-975`;
- steel itself: `third_party/mlx_steel/.../steel/gemm/{gemm.h,mma.h,loader.h}`;
- dispatch: `kernels/gpu/f16_gpu.cpp:612-650` and `:1123-1140`.

**Which kernel runs for prefill**
- [E] For M > 32 rows, the w12 path unpacks into f16 [N, K] scratch and then runs `encodeSteel(..., tb = true)`
  (`f16_gpu.cpp:1137-1139`).
- [E] So the hot kernel is `lk_f16o_gemm_32x32_nt` / `lk_f16o_gemm_swiglu_32x32_nt`, with transposed B.

**Tile and threads**
- [E] 32 (M) × 32 (N) per threadgroup, 4 simdgroups, each owning 16×16 (TM = TN = 2, 4 accumulators;
  `mma.h:463-466`).
- [E] Per k8 step a simdgroup does 2 A-fragment loads, 2 B-fragment loads and 4 MMAs.

**Operand precision (differs from llama.cpp)**
- [E] `BlockMMA` holds the A and B fragments as **AccumType = float**: `MMATile<AccumType, TM, 1, ...> Atile` and
  `Btile` at `mma.h:481-482`.
- [E] Every fragment element is `static_cast<float>(half)` at load time (`mma.h:59-66`). The MMA is then
  float × float → float (`mma.h:205`).
- [I] Per thread per k8 step that is 8 extra half→float conversions. It also doubles the operand registers, and the
  MMA runs as FP32 (Turner: 18 vs 17 cycles throughput).

**Threadgroup memory layout (differs)**
- [E] Tiles are row-major with 8 halves of padding (stride BK + 8 = 40; `gemm.h:38-43`).
- [E] Fragments are loaded element by element through `BaseMMAFrag::load`: 2 elements per lane (`kElemCols = 2`,
  `mma.h:39-40, 59-66`).
- [E] With transposed B, `B_str_k = 1` and `B_str_n = ldb_tgp = 40` (`mma.h:473-474`). So a lane's 2 elements of a
  B fragment are **40 halves apart: two scalar 16-bit threadgroup reads** per fragment instead of one 32-bit read.
- [I] Our nt path therefore pays the transpose on the read side, once per simdgroup that reads the tile (WM = 2
  simdgroups read each B fragment). llama.cpp pays it once, on the store side.

**Global loads**
- [E] `BlockLoader` gives 8 halves (16 B) per thread per tile (`loader.h:20-24, 74-79`).

**Edges (differs)**
- [E] A partial M tile takes `gemm_loop<false, ...>`, whose A loader is `load_safe` (`loader.h:83-127`). That is a
  per-element bounds check, 8 scalar loads with selects per thread per K step.
- [E] It runs for **every** K iteration of every threadgroup in the last M row.
- [I] At M = 50 that is half the threadgroups (rows 32-49); at M = 83 a third; at M = 149 a fifth. This matches how
  the gap to llama.cpp shrinks with M (-28 % at 2 s, -6 % at 10 s).

**Store**
- [E] `store_result_safe` and `apply_epilogue_safe` are always used, even on full tiles (`f16_fused.metal:108-112`,
  `:173`). The output is half.

**Grid**
- [E] x = N tiles, y = M tiles, `swizzle_log = 0` (`f16_gpu.cpp:630`).
- [I] The second M row of threadgroups re-reads every weight tile, `tiles_n` dispatches later.
- [I] qkv (16.8 MB), o (8.4 MB) and down (25 MB) fit in the 48 MB SLC. gate|up does not: 2 × 6144 × 2048 halves is
  50 MB, and the unpack scratch is written right before. So for gate|up the M = 50 re-read is likely partly DRAM.

**Compile mode**
- [E] The whole file is `#pragma METAL fp math_mode(safe)` + `fp contract(off)` (`f16_fused.metal:26-27`).
- [I] This probably does not touch the MMA, but it covers the half→float conversions, the epilogue and address math.
  Not measured.

**Already ruled out by our own sweeps**
- [E] The llama.cpp-equivalent shape (32 M × 64 N, 2x2, so each simdgroup is 16×32 with 8 accumulators) is
  `32x64x32_2x2`.
- [E] It and 6 other tiles lost to 32x32x32_2x2 at 44 / 100 / 401 rows, by 2.5-58 % (worklog 08:35,
  `docs/kernels/gemm.md` "Steel tile variants").
- [I] So **tile shape and accumulators per simdgroup are not the explanation**. The difference has to be inside the
  K loop: operand precision, the threadgroup memory layout and fragment-load path, and the safe-load edge path. Grid
  order and the epilogue matter less.

### 1.4 Side by side

| | llama.cpp mul_mm (Apple7/8) | ours (steel 32x32x32_2x2, nt) |
|---|---|---|
| threadgroup tile (M × N × K) | 32 × 64 × 32, 128 threads | 32 × 32 × 32, 128 threads |
| per-simdgroup tile / accumulators | 16 × 32 / 8 | 16 × 16 / 4 |
| MMA operand type | half × half → float | float × float → float (half→float conversion per element) |
| threadgroup layout | 8×8-blocked, contiguous 128 B per fragment, no padding | row-major, stride BK + 8 |
| fragment read | `simdgroup_load`, contiguous | per-lane element loads; B (nt) = 2 scalar strided reads |
| weight transpose | at the threadgroup store (scalar stores) | at the fragment read (per simdgroup) |
| partial M tile | clamped rows, vector loads | `load_safe` per element, every K step |
| full-tile store | direct `simdgroup_store` | `store_result_safe` |
| bounds checks | function constants (none when aligned) | runtime branches (4 template variants) |
| grid order | x = M tiles (weight-tile reuse adjacent) | x = N tiles, no swizzle |
| threadgroups at M = 50, qkv | 2 × 64 = 128 | 2 × 128 = 256 |

## 2. Online sources

The online part was gathered by a research sub-agent with WebSearch / WebFetch on 2026-11-11. The PR numbers and
numbers below are as fetched; I spot-checked the MLX `matmul.cpp` tile macro in the downloaded copy.

### llama.cpp

- **#2615** (lshzh-ww, merged 2023-08): https://github.com/ggml-org/llama.cpp/pull/2615
  - [E] Introduced `kernel_mul_mm` and replaced MPS. Reported about 88 % ALU utilization on 4096³.
  - [E] Prompt eval: M1 Max 32c, 7B f16: 316 t/s.
- **#10581** (ggerganov, 2024-12): https://github.com/ggml-org/llama.cpp/pull/10581
  - [E] The `mul_mv_ext` small-batch kernels: 1.6-2.3× at pp5-pp8 on M2 Ultra.
  - [E] Reason: the 32-row mul_mm tile at 5 rows was slower than mat-vec at 4.
- **#10231**: https://github.com/ggml-org/llama.cpp/pull/10231
  - [E] float4 output stores: +3-7 % at batch 2-8, +1-3 % at pp512.
- **#10220** (open, not merged): https://github.com/ggml-org/llama.cpp/pull/10220
  - [E] F16 accumulators in mul_mm: +1-9 % prompt processing on M2 Ultra.
  - [E] Perplexity went from 6.4007 to 6.4385.
- **#16634** (merged 2025-11): https://github.com/ggml-org/llama.cpp/pull/16634
  - [E] Metal 4 tensor-API mul_mm: 64 × 128 tiles on M5. The old path is kept for M1-M4.
- **#29869** (merged 2026-10): https://github.com/ggml-org/llama.cpp/pull/29869
  - [E] Few-row MMA for 2-16 rows: 8×8 fragments loaded straight from device memory, simdgroups split K.
  - [E] F16 at n = 8 runs in 0.34× the time on M3 Ultra.
- **#27441** (open draft): https://github.com/ggml-org/llama.cpp/pull/27441
  - [E] Adds a 32×16 tile and 4-slice deterministic split-K for 8 < ne11 ≤ 32.
  - [E] Stated reason: "the stock tile ... launches ne01/64 threadgroups, which under-fills the GPU at these sizes
    (on M3/M4, pp16 == pp32 in wall time)".
  - [E] M4 Max F16 2.6B: pp16 563 → 804, pp32 1138 → 1316.
- **#29743** (open): https://github.com/ggml-org/llama.cpp/pull/29743
  - [E] Per-device NR0 / NR1 tuning (NR1 = 8 / 16 / 32).
  - [E] M4 Max 1B F16: 1.15× at pp16, 1.12× pp32, 1.08× pp64, about 1.0 from pp128 up.
  - [E] Tables aren't consulted at ne11 ≥ 256.
- **#25377** (closed): https://github.com/ggml-org/llama.cpp/pull/25377
  - [E] A 64×8 tile for batch 5-16, because 64×32 "zero-pads 75 % of the batch dimension at bs = 8".
- **Apple Silicon benchmark discussion #4167**: https://github.com/ggml-org/llama.cpp/discussions/4167
  - [E] M2 Max 38c, Llama-2-7B F16 pp512 = 755.7 t/s.
  - [I] That is about 10 TF/s sustained over the whole model, so mul_mm at M = 512 runs above 10 TF/s (about 75 % of
    the 13.6 TF peak).

### MLX

- **`mlx/backend/metal/matmul.cpp`**: https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/matmul.cpp
  - [E] The device class is the last letter of the architecture name. M2 Max is `'s'`.
  - [E] `GEMM_TPARAM_MACRO` only has branches for `'g'/'p'` and `'d'`. So `'s'` uses the default **64×64×16, 2×2**
    for every half GEMM, nn and nt (spot-checked locally, lines 91-167, 388-392).
  - [E] Swizzle is off for the regular GEMM: `int swizzle_log = 0; // tm >= 6 ? 3 : ...`.
  - [E] Grid: `tid.x` = N tile, `tid.y` = M tile, the same as ours.
- **MLX split-K rule** (same file):
  - [E] Uses split-K when `batch == 1 && ceil(M/16)·ceil(N/16) ≤ 2048 (for 's'/'d') && K/16 ≥ 8 && K ≥ max(M, N)`.
  - [E] Split-K tile: bm = M < 40 ? 16 : 32, bn = N < 40 ? 16 : 32, bk = 16, 2×2 simdgroups.
  - [E] Partitions: `min(max(2, next_pow2(_tk / (_tm·_tn))), 32)`, with float32 partials reduced by
    `steel_gemm_splitk_accum`.
  - [I] For our shapes on the M2 Max: down (K = 6144, N = 2048) gets split-K up to M ≈ 250. o (K = N = 2048) gets it
    up to about M ≈ 250 too (`_tm·_tn` = 16·128 = 2048 at M = 256). qkv and gate|up never do (N > K).
- **MLX `gemv_wide`**:
  - [E] Only on `architecture_gen >= 15` (M3+). The comment: "Pre-M3 generations are limited by load issue rate rather
    than bandwidth".
- **MLX #3120**: https://github.com/ml-explore/mlx/pull/3120
  - [E] Quantized small-M split-K: at M = 12 only 80 threadgroups were launched. Targeting about 512 threadgroups
    gave +25-30 % on M3 Max.
- **Upstream steel `BlockMMA`**:
  - [E] Also keeps A/B fragments as AccumType (our vendored copy is upstream code).
  - [I] Nobody in MLX appears to have revisited half operand fragments for Apple7/8.

### Philip Turner (metal-benchmarks, metal-flash-attention)

- **metal-benchmarks**: https://github.com/philipturner/metal-benchmarks
  - [E] M2 Max: 38 cores, 1.398 GHz, FP16 = FP32 = 13.6 TF.
  - [E] Per core: about 208 KB of registers, about 60 KB of threadgroup memory.
  - [E] `MATMUL 8x8 F16` throughput about 17 cycles, adjusted latency about 34 (F32: 18 / 36).
  - [E] ALU utilization peaks at 24 simds per core.
  - [E] 16-bit registers reduce dependency penalties at low occupancy.
  - [E] Apple keeps threadgroup-memory bandwidth small and invests in SIMD shuffle bandwidth and matrix instructions.
- **metal-flash-attention, `GEMMKernelDescriptor.swift`**: https://github.com/philipturner/metal-flash-attention
  - [E] Apple7/8 block 48×48×(24|32), 2×2 simdgroups.
  - [E] "When the matrix is too small to saturate all of the GPU cores, change all dimensions to 32x32x32." The rule:
    48×48 threadgroup count ≤ cores × 9 when all operands are 16-bit (≤ cores × 6 with any FP32 operand).
  - [I] For the M2 Max that is 342 threadgroups.
  - [E] "Async copies improve performance on Apple7 and Apple8, but harm performance on Apple9 and later."
  - [E] Earlier README: HGEMM at 93 % ALU on M1 Max.
- **ThunderMittens (Hazy Research)**: https://hazyresearch.stanford.edu/blog/2024-11-28-tk-mlx
  - [E] An M2 Pro GEMM that loads 8×8 fragments straight from device memory into registers (no threadgroup staging)
    was about 9 % faster than MLX on most sizes.
  - [E] "occupancy matters. A lot."

### MPS

- [E] I found no skinny-M measurements.
- [E] llama.cpp dropped MPS for prompt processing in #2615.
- [E] Turner's descriptor comments say MPS is the target to match on small problems on large GPUs.
- [E] Our own GPT-2 history: MPS beat steel at T = 512 (docs/kernels/gemm.md §4).

## 3. Ranked changes for the Mac f16 / w12 prefill GEMMs (M = 30-400)

The expected effects are **[I]** unless marked otherwise. Our gap to close is about 1.3-1.5× on GEMM time at M ≈ 50,
and about 1.1× at M = 149-401.

**0. Measure llama.cpp's kernel on our exact shapes first** (effort: about 1 h, no lokinfer code)
- Use `test-backend-ops perf -o MUL_MAT` with added cases: type_a f16, type_b f32, m = 4096 / 2048 / 12288 / 2048,
  n = 50 / 83 / 149 / 401, k = 2048 / 6144.
- Or capture a llama.cpp prefill in Instruments / `prof-lokinfer`.
- Why: this gives the per-kernel TF/s target, and confirms the gap is in the GEMM kernel and not in graph
  concurrency or the other ops.
- Evidence: §0 arithmetic only.

**1. Half operand fragments + `simdgroup_load` from an 8×8-blocked threadgroup layout** (llama.cpp's inner loop
inside our tile)
- Change: keep 32x32x32_2x2, but replace steel's `BlockMMA` in our kernels with our own MMA:
  - `simdgroup_half8x8` A/B fragments, `simdgroup_float8x8` C (`simdgroup_multiply_accumulate(float, half, half,
    float)`, as in `mul_mm.metal:314`);
  - A and B stored in threadgroup memory as contiguous 8×8 blocks and read with `simdgroup_load(ptr, 8)`;
  - the [N, K] weights transposed while being stored (`mul_mm.metal:225-234`), so no fragment read is strided.
- Also apply it to the w12 direct loader, which writes the same `Bs` layout (`f16_fused.metal:806`).
- Expected: removes 8 half→float conversions and 2 scalar strided reads per lane per k8 step, and halves the operand
  registers. My guess is +10-25 % at M ≤ 150, less at 401. This is the most likely main source of the per-FLOP gap,
  because the llama-equivalent tile shape alone lost (§1.3).
- Effort: medium (one new MMA struct plus loaders; the epilogue can still read the C fragments in steel's lane layout,
  since `simdgroup_float8x8` uses the same `thread_elements` layout).
- Evidence: [E] code differences at `mma.h:481-482, 59-66, 473-474` vs `mul_mm.metal:206-210, 298-317`; [E] Turner
  on 16-bit registers at low occupancy; [I] the size of the gain.
- Precision: unchanged (half inputs, float accumulators, one rounding).

**2. Clamp instead of `load_safe` for partial M (and N) tiles**
- Change: clamp each loader's source row to `min(row, M - 1)` (llama.cpp `mul_mm.metal:184-185`; the few-row MMA does
  the same at `mul_mv_mma.metal:44-53`). Always use the unsafe vector load and mask only at the store.
- Also store full tiles with the unsafe `store_result` and use the safe store only on edge tiles.
- Expected: at M = 50, half the threadgroups currently do per-element conditional loads on every K step. The gain
  should be largest at 2-5 s, which is where our gap is largest. My guess is a few % to about 10 % at M = 50; it can
  be resolved in a microbench.
- Effort: small (a loader flag; `tgp_bm` still drives the store).
- Evidence: [E] `loader.h:83-127` and `f16_gpu.cpp:630` vs `mul_mm.metal:184-185`; [I] the magnitude.

**3. Split-K for the K ≥ N GEMMs (down, o) at small M**
- Change: run 2-4 K slices into float partials and reduce them in the consumer that already follows: residual add
  then rmsnorm. We have this pattern in `add_bias_layernorm2_sk` (docs/kernels/gemm.md).
- Grid sizes today: down at M = 50 is 2 × 64 = 128 threadgroups on 38 cores, about 3.4 per core, far below Turner's
  ~9 per core and MLX's ~512 target. o at M = 50 is also 128 threadgroups.
- Expected: MLX's own rule would pick split-K for both shapes up to M ≈ 250. MLX #3120 measured +25-30 % at about
  80 → 512 threadgroups, and llama.cpp #27441 measured +16-43 % at pp16-32. My guess is +10-25 % on down and o at
  M ≤ 150, falling to about 0 at 401. qkv (256 threadgroups) and gate|up (384) are less under-filled.
- Effort: medium (a new partials buffer and a fused consumer for the residual + rmsnorm sum).
- Evidence: [E] MLX rule, MLX #3120, llama.cpp #27441; [I] the transfer to our shapes.

**4. Grid order: M tiles fastest (or a swizzle) for weight-tile reuse**
- Change: swap the tid mapping so x = M tiles, as llama.cpp does at `ggml-metal-ops.cpp:2898`, or set
  `swizzle_log` = 1-2.
- Expected: matters mainly for gate|up (50 MB of weights, more than the 48 MB SLC, read right after a 50 MB unpack
  write) and at M = 149-401 (5-13 M tiles). My guess is 0-8 %. It is cheap enough to A/B directly, and a GPU counter
  capture of DRAM read bytes for gate|up at M = 50 / 149 would settle it.
- Effort: trivial.
- Evidence: [E] the grid code on both sides, SLC size; [I] the gain. MLX keeps x = N with swizzle off, and so did our
  earlier "a swizzle was not better" note (`f16_fused.metal:124-125`). That note was measured on a [2048 × 2048] @
  [2048 × 4096] GEMM, whose weights fit in the SLC.

**5. After 1-2: re-open the w12 direct path for M ≤ 64 with one M tile (BM = 64)**
- Change: re-run the path rule once items 1-2 have also gone into the w12 loader.
- Why: with a single M tile (`f16.w12_tile_small = 64x32`), each weight tile is unpacked exactly once inside the GEMM.
  That removes the separate unpack (10.2 ms at 2 s, the other half of the gap) and the 50 MB scratch write and read.
- Evidence: [E] the recorded gate|up at M = 64 is already close: f16 0.77 ms, unpack + f16 0.81, direct 0.82
  (`f16_gpu.cpp:1004-1005`).
- Expected: [I] if item 1 speeds up the direct kernel's K loop like the f16 one, direct could win at M ≤ 64 and save
  most of the about 10 ms unpack at 2-5 s.
- Effort: small once 1-2 exist (tune rule `f16.w12_path`).

**Not recommended / lower value**
- F16 accumulators (llama.cpp #10220): +1-9 % in their measurement, but it breaks our float-accumulation contract,
  and llama.cpp itself did not merge it.
- Bigger tiles (48×48, 64×64): already lost in our sweep. Turner's own rule returns to 32×32 below about 342
  threadgroups.
- Smaller M tiles (16 / 8 rows) to cut padding: llama.cpp #29743 gains only at pp ≤ 64. At M = 50, 16-row tiles still
  pad to 64.
- Async copy (`simdgroup_async_copy`): Turner reports gains on Apple7/8, but it is an undocumented AIR intrinsic.
  Keep it as a late experiment only.

## 4. Open questions

1. What TF/s does llama.cpp's `kernel_mul_mm_f16_f32` actually reach on our four shapes at M = 50 / 149 / 401
   (item 0)? Everything in §3 is sized against an inferred 5-7 TF/s.
2. How much of steel's float-fragment and strided-B cost survives the compiler? Inspect the AIR / GPU ISA, or count
   instructions in an Xcode GPU capture, for `lk_f16o_gemm_32x32_nt` vs a half-fragment variant.
3. Does the file-wide `fp math_mode(safe)` change the GEMM's generated code? A/B the GEMM compiled in a separate
   translation unit without the pragma. This is cheap.
4. Occupancy: how many threadgroups of 32x32x32 (float fragments) are resident per core on the M2 Max? Check
   `maxTotalThreadsPerThreadgroup` / register spill in the pipeline reflection, or an Xcode occupancy counter. Half
   fragments should raise it.
5. Is gate|up at M = 50 re-reading weights from DRAM (item 4)? It needs a DRAM-bytes counter capture.
6. llama.cpp's concurrent graph execution: how much of its 32.6 ms comes from overlapping rmsnorm / rope / attention
   with GEMMs, as opposed to the GEMM kernel itself? A llama.cpp capture with `GGML_METAL_CONCURRENCY_DISABLE=1`
   would show this.
7. The online PR claims for 2025-2026 llama.cpp PRs (#27441, #29743, #29869) come from a single fetch pass. Re-read
   them before citing their numbers elsewhere.
