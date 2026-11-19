# Apple GPU kernel libraries vs lokinfer on our prefill shapes (todo I4.7)

> Profiling tools: `tools/prof-lokinfer` (Rust) is the profiler; `tools/prof-lokinfer-legacy` is the Python tool it replaced (the same commands and run format, kept as the reference of the parity tests); see [docs/profiling.md](../profiling.md) "Two profilers".

2026-11-13, M2 Max (30-core GPU, Apple8, macOS 27). This note profiles philipturner/metal-flash-attention (MFA) and
MLX 0.32.4 (`mx.fast.scaled_dot_product_attention`, `matmul`) on Qwen3-ASR-1.7B prefill shapes, and compares them
with our kernels. It gives an external ceiling for prefill attention and prefill GEMM, lists the techniques the
libraries use that we don't, and ranks concrete changes.

**Measured vs inferred.** Every number below is **measured** unless it is tagged *(inferred)*.

How each side was measured:
- **MFA and MLX:** run under `/tmp/lokinfer-macbench.lock`. Time-based warm-up of at least 1 s, then at least 30 runs
  and at least 2 s, median. MFA uses command-buffer GPU time with 10 reps per buffer. MLX uses wall time with 4-20
  independent ops per `mx.eval`.
- **Ours:** `prof-lokinfer run` per-kernel GPU timestamps, median over the 27-28 layers. Runs:
  - `qwen3asr_prefill "prefill 30s"`: T = 401.
  - `qwen3asr_prefill "prefill 300s"`: T = 2048. This is one chunk; prefill is chunked at 2048 ids.
  - `qwen3asr_enc "enc 300s"`: 3902 rows.

**FLOP convention.** TF/s are "useful" FLOPs:
- GEMM: 2·M·N·K.
- Attention: 4·D·pairs·heads, where pairs = T(T+1)/2 for causal and T² for full.

Peak f16/f32 FMA on this GPU is about 10.7 TF/s (30 cores × 128 lanes × 2 × 1.398 GHz).

## 1. Results

### 1a. LM prefill attention: causal, head dim 128, 16 q heads / 8 kv heads (GQA), f16 in, f32 accumulate

| T | ours `attention_gqa_opt` | MLX sdpa causal | MFA full (non-causal) | MFA causal, row-chunk emulation | MFA causal with block skipping *(inferred)* |
|---|---|---|---|---|---|
| 401 | **172 us**, 3.83 TF/s | **139 us**, 4.75 | 257 us, 5.13 | 164 us, 4.02 | ~138 us, ~4.8 |
| 1500 | not measured (no 1500-row case) | 1741 us, 5.30 | 2314 us, 7.97 | 1747 us, 5.28 | ~1231 us, ~7.5 |
| 2048 | **3276 us**, 5.25 TF/s | **2899 us**, 5.93 | 4002 us, 8.58 | 3302 us, 5.20 | ~2126 us, ~8.1 |
| 3900 | (prefill chunks at 2048) | 10754 us, 5.79 | 14959 us, 8.33 | 8578 us, 7.26 | ~7602 us, ~8.2 |

Notes on the MFA columns:
- **No multi-head, mask or GQA support.** MFA is single-head and has no mask and no GQA. I timed 16 per-head dispatches
  in one concurrent compute encoder, with the two q heads of a pair pointing at the same K/V buffer offset.
- **Contiguous per-head layout.** Q/K/V are `[T, 128]` contiguous per head; ours reads the strided `[T, H·128]` layout.
- **Mixed precision.** `lowPrecisionInputs = lowPrecisionIntermediates = true`: S and P are held in **f16
  registers**, and O is an f32 accumulator written as f32.
- **Causal emulation.** 8 row chunks, each attending to columns `[0, chunk end)`. This does about 12 % extra work, and
  the unequal dispatch lengths give a tail effect, so it is an upper bound on MFA-causal time.
- **Inferred column.** It is MFA-full × the fraction of 32×128 blocks a block-skipping causal kernel would visit (MFA's
  Apple8 block, see §2). It assumes skipping keeps MFA's per-block efficiency.
- **Correctness.** Checked against a CPU reference (T = 200, D = 128): max abs error 6e-5.

**Reading.**
- MLX's steel attention, measured, is **19 % faster than ours at T = 401 and 12 % faster at T = 2048**.
- MFA's per-block efficiency is far higher at long T: 8.6 TF/s non-causal, about 80 % of peak.
- The ceiling for our causal kernel at T = 2048 is therefore about 2.1-2.9 ms against our 3.28 ms. Across 28 layers
  that is 11-32 ms of the 735 ms `prefill 300s` e2e (1.5-4 %).
- At T = 401 the gap is about 0.9 ms of 154 ms.

### 1b. Encoder attention: hd 64, 16 heads, non-causal 104-token windows, 3902 rows

| | ours `attention_window_qkv_opt` | MFA (one dispatch per window, concurrent encoder) | MLX sdpa (windows as a padded batch of 38×104) |
|---|---|---|---|
| T = 3902 | **395 us**, 4.2 TF/s | **257 us**, 6.4 TF/s | 516 us, 3.3 TF/s (padded) |
| T = 1500 | not measured | 105 us | 202 us |

MFA is 35 % faster here. Across 24 layers that is 3.3 ms of the ~506 ms `enc 300s` e2e (0.7 %), which is small.

### 1c. LM prefill GEMMs (weights `[N, K]`, i.e. B transposed) and encoder GEMMs (`[K, N]`)

| shape | ours (in-model, fused) | MFA, f16 accumulators (best of 4 candidates / MFA's pick) | MFA, f32 accumulators | MLX matmul |
|---|---|---|---|---|
| qkv M=401 [2048→4096] | 875 us, 7.69 (rmsnorm + w12) | 752 / 757 us, 8.95 / 8.89 | 816 us, 8.25 | 1051 us, 6.40 |
| gate\|up M=401 [2048→12288] | 2642 us, 7.64 (rmsnorm + w12 + swiglu) | 2318 / 2370 us, 8.71 / 8.52 | 2393 us, 8.43 | 3187 us, 6.33 |
| down M=401 [6144→2048] | 1344 us, 7.51 (w12 + residual) | 1268 / 1290 us, 7.96 / 7.83 | 1384 us, 7.29 | 1582 us, 6.38 |
| qkv M=1500 | not measured | 2814 us, 8.94 | – | 3517 us, 7.16 |
| gate\|up M=1500 | not measured | 8210 us, 9.20 | – | 10786 us, 7.00 |
| down M=1500 | not measured | 4196 us, 9.00 | – | 5332 us, 7.08 |
| qkv M=2048 | 4152 us, 8.28 | 3560 / 4054 us, 9.65 / 8.48 | 4264 us, 8.06 | 4691 us, 7.32 |
| gate\|up M=2048 | 13285 us, 7.76 | 11355 / 12094 us, 9.08 / 8.52 | 13227 us, 7.79 | 14270 us, 7.22 |
| down M=2048 | 6233 us, 8.27 | 6128 / 6128 us, 8.41 | 7105 us, 7.25 | 7021 us, 7.34 |
| enc fc1 3902 [1024→4096] | 4237 us, 7.73 (bias + gelu) | 3725 us, 8.79 | – | 4507 us, 7.26 |
| enc qkv 3902 [1024→3072] | 3103 us, 7.91 (bias) | 2745 us, 8.94 | – | 3673 us, 6.68 |

**MFA's accumulator choice.** When A, B and C are all f16, MFA silently keeps the **accumulator in f16** on every
device (`GEMMDescriptor.swift`, `registerPrecisionC = .FP16`). With an f32 C (f32 accumulators, block 48×48×24, one
candidate), MFA is **at parity with our fused w12 kernels, or slower**:
- down M=2048: 7105 vs 6233 us.
- qkv M=2048: 4264 vs 4152 us.

Ours also does the 12-bit weight unpack and the fused prologue/epilogue.

**Reading.**
- No external library beats our prefill GEMMs at the same precision.
- MLX's steel GEMM, tile 64×64×16 with 2×2 simdgroups on class 's', is 5-20 % slower than ours.
- The only measured headroom is f16 accumulation: about −14 % GEMM time (§3, item 2).

**Run-to-run noise.** MFA's 4 Apple8 candidates differ by up to 15 % on the same shape (gate|up M=2048: 11.4-13.1 ms).
Treat differences below ~5 % as noise.

**Side finding: kernel bench vs model.** `bench/kernels/bench_f16_fused_gpu.py --only gemm --opt-only` gave much
slower plain-f16 numbers than the model profile:
- qkv M=2048: 5.65 ms, against 4.15 ms in-model for the w12 kernel.
- enc fc1: 6.26 ms against 4.24 ms.

Either the bench path picks another kernel or tile, or its timing differs. This is worth a look before trusting that
bench for GEMM A/Bs.

## 2. What MFA and MLX do that we don't

### MFA forward attention on Apple8 (M1/M2), f16 mixed

Its tuning row for D ≤ 128 is `| 128 | 32 | 128 | 32 | Q |`
(`AttentionDescriptor+Parameters.swift`, `forwardMixed`, non-Apple9 branch):
- **Shape.** 32 query rows per threadgroup (4 simdgroups × 8 rows).
- **Large traversal block: 128 keys per iteration**, against our BK 16-32. That means 4-8× fewer threadgroup
  barriers and softmax rescales of O per key.
- **Blocking along D (block 32).** S = Q·Kᵀ is accumulated over 4 head-dim slices of 32. Each K slice is 128 keys ×
  32 dims, so the K/V staging buffer stays small even with 128 keys.
- **Register placement.**
  - **Q** is cached in registers as **f16**: 16 fragments × 2 halves.
  - **O is not cached ("intentional spilling").** Per D-slice, the 8×32 O block is loaded from the f32 output buffer
    in device memory, rescaled by the softmax correction, accumulated with P·V, and stored back
    (`AttentionKernel+Accumulate.swift`, `loadAccumulator` / `storeAccumulator`, `.device` address space).
  - The S/P tile of 8×128 per simdgroup is held in f16 registers.
  - Register use goes to the wide S tile instead of to O.
- **Async copy** (`preferAsyncLoad = true` on non-Apple9). K and V are copied into threadgroup memory with
  `simdgroup_async_copy` (the undocumented `air.simdgroup_async_copy_{1d,2d}`), and the wait is the event.
- **Occupancy hint.** The pipeline is built with `maxTotalThreadsPerThreadgroup = 1024` ("A critical part of the
  heuristic: force the occupancy to 1024 on M1").
- **Problem size as function constants.** Row/column sizes are function constants, so edge code is compiled out.
- **Apple9 (M3+)** uses 16-row parallel blocks and direct device loads (`preferAsyncCache`). That is not relevant
  to the M2.

### MFA GEMM on Apple8

- **Tiles.**
  - Block 48×48 with BK 32 or 40 for f16. It autotunes 4 candidates (asyncStore on/off) and picks the
    last one with maximum occupancy (`GEMMDescriptor+PipelineCache.swift`).
  - It uses 32×32 when the grid has ≤ 9 × cores threadgroups.
  - `splits = (2, 2)`: each simdgroup owns 24×24, which is 3×3 fragments.
- **Async copy** for the A/B loads (`preferAsyncLoad = true`). Async store applies on edge tiles.
- **f16 accumulators when C is f16** (above). That is the measured ~14 % win; with f32 accumulators it is at parity
  with ours.

### MLX steel attention, D = 128, on M2 (class 's', no NAX)

From a source read; the line refs are in the MLX note.
- **Tiles.** BQ 32, BK 16, WM 4, WN 1.
- **Q and K/V placement.** Q is staged in threadgroup memory and reloaded one fragment per D-step. K is stored
  transposed in the shared K/V buffer.
- **Precision.** Half is converted to float at fragment load; the MMA is float × float.
- **Scheduling.** The V load is issued before the softmax. Fully-masked KV blocks are skipped and only the last 2-3
  blocks are masked. `simdgroup_barrier(mem_none)` fences go around fragment loads.
- **What it lacks.** No double buffering, no async copy, no GQA K/V sharing.

Our `lko_flash2` already took most of this (2026-11-11, `mlx-attention-vs-lokinfer.md`). The measured MLX lead of
12-19 % says some of it is still missing or tuned differently. See item 1b.

### metal-benchmarks (Apple7/8)

- **Per-core memory.** About 208 KB of registers and about 60 KB of shared memory (32 KB per threadgroup in Metal),
  with 8 KB L1D.
- **ALU throughput.** `simdgroup_matrix` FFMA16 and FFMA32 are about the same (102 vs 102 per cycle per core).
- **Why f16 helps.** f16 accumulators win through register pressure (more occupancy or wider tiles), not through ALU
  rate.
- **Occupancy.** ALU utilisation saturates at 24 simdgroups per core.

## 3. Async copy still works on macOS 27, but only below the front end

- **Front end.** The macOS 27 Metal front end (metalfe-32023.922) rejects MFA's `__asm("air.simdgroup_async_copy_*")`
  bindings at every `-std` (metal3.0 to metal4.0, and 2.4): `error: illegal string literal in 'asm'`. So MFA does not
  run as published on macOS 27; every JIT kernel fails to compile.
- **Back end.** The back end still accepts the intrinsics. Recipe:
  1. Compile with plain extern declarations (`-std=metal3.2 -S -emit-llvm`).
  2. Rename the mangled declarations in the `.ll` to `air.simdgroup_async_copy_1d.p3i8.p1i8` etc.
  3. Run `metal -c` on the `.ll`, then `metallib`.
- **Result.** A 1d copy test returned correct data. All MFA timings above use kernels built this way: 6
  `air.simdgroup_async_copy` calls per attention kernel, verified in the IR.
- **Caveat.** This is an undocumented, front-end-banned path. Apple may drop it from the back end too. Treat it as an
  experiment, not something to ship without a fallback.

## 4. Ranked changes for our kernels

### 1. Prefill attention: MFA-style wide traversal block with D-blocked S and spilled O

**Expected gain:**
- −20 to −35 % attention time at T ≥ 1500 *(inferred: MFA-full efficiency × causal block fraction)*.
- −12 to −19 % at minimum *(measured: MLX already gets there)*.
- E2E: −1.5 to −4 % on `prefill 300s`, ~−0.6 % on `prefill 30s`.

**Steps:**
- **a) Close the MLX gap first (cheap).** Run `prof-lokinfer counters` on MLX's `steel_attention` vs our default
  `lko_flash2` variant at T = 2048. Diff:
  - occupancy / registers;
  - V-load-before-softmax;
  - transposed K in threadgroup memory;
  - fully-masked-block skip and diagonal-only masking;
  - function-constant alignment;
  - `max_total_threads_per_threadgroup(128)` vs 1024.
- **b) MFA layout.** Keep 32 query rows per threadgroup. Traverse 64-128 keys per iteration, with S accumulated over
  32-wide D slices so the K slice in threadgroup memory stays at 128×32 half (8 KB). Keep S/P as f16 (an accuracy check
  is needed: P in f16 is what MFA ships). Keep Q in f16 registers. Store O as f32 in a scratch buffer per D-slice, or
  keep O in registers if the wider S tile still fits (measure registers with the pipeline reflection).
- **c) Optional: async-copy K/V** via the IR route (§3), behind a build flag.

**Sources:**
- https://github.com/philipturner/metal-flash-attention/blob/main/Sources/FlashAttention/Attention/AttentionDescriptor/AttentionDescriptor%2BParameters.swift
- https://github.com/philipturner/metal-flash-attention/blob/main/Sources/FlashAttention/Attention/AttentionKernel/AttentionKernel%2BAccumulate.swift
- https://github.com/philipturner/metal-flash-attention#readme ("blocks along D", "intentional register spilling")
- https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/steel/attn/kernels/steel_attention.h

### 2. GEMM: f16 accumulation, or two-level f16 → f32 accumulation

**Expected gain:** −14 % GEMM time measured with MFA (f16 vs f32 accumulators, M = 2048: 3560 vs 4264, 11355 vs
13227, 6128 vs 7105 us). GEMMs are about 80 % of prefill GPU time, so up to −10 % E2E prefill *(inferred)*.

**Accuracy risk:** K = 6144 accumulated fully in f16 is risky. The variant to try is a two-level accumulation: an f16
fragment accumulator per BK block (or every 128-256 of K), added into an f32 tile. This is the
promote-every-N-K trick DeepGEMM uses for FP8. It halves accumulator registers inside the K loop, which allows wider
tiles or more occupancy.

**Gate:** encoder/LM output parity plus a WER check on the golden clips. Ask before changing the precision of a
shipped path (user precision decision).

**Sources:**
- https://github.com/philipturner/metal-flash-attention/blob/main/Sources/FlashAttention/GEMM/GEMMDescriptor/GEMMDescriptor.swift (register precision selection)
- https://github.com/deepseek-ai/DeepGEMM (FP8 promotion to FP32 every 128 K, README)

### 3. Encoder windowed attention, hd 64

**Expected gain:** −35 % on `attention_window_qkv_opt` (395 → ~257 us, measured MFA). That is 3.3 ms of 506 ms
(0.7 %), so low priority.

**What to copy:** MFA's hd ≤ 96 row, which caches Q and O in registers with a 32 × 128 block and D-block 32. A 104-key
window then fits in one traversal block, so there is one softmax pass with no rescale. Same sources as item 1.

### Not recommended (measured parity or worse)

- **MFA's 48×48 GEMM tiles or MLX's steel GEMM tile set.** Both are at parity or slower than ours at f32 accumulation.
- **MLX GEMM config.** 6.3-7.3 TF/s against our 7.5-8.3.
- **WWDC26 session 330** (Metal tensors / MPP `matmul2d`). Its hardware acceleration is M5/A19 neural accelerators
  only. It is "portable" to M2, but untested for speed there; we already have the `f16_tensor.metal` path for Apple10+.
  https://developer.apple.com/videos/play/wwdc2026/330/

## 5. Reproduction

- **Harness.** The MFA harness was a scratch Swift package that depends on the MFA package by path. It drives
  `AttentionKernel` / `GEMMKernel` with the descriptors described above and compiles their generated source through
  the §3 IR rewrite. It is not in this repo.
- **MLX.** `mx.fast.scaled_dot_product_attention(q[1,16,T,128], k[1,8,T,128], v, mask="causal")` and `x @ w.T`, in a
  throwaway venv (`mlx==0.32.4`).
- **Ours:** `prof-lokinfer run qwen3asr_prefill -d mac-gpu -c "prefill 30s" | "prefill 300s" --no-ir` and
  `prof-lokinfer run qwen3asr_enc -d mac-gpu -c "enc 300s" --no-ir`, under the bigmodel and macbench locks.
