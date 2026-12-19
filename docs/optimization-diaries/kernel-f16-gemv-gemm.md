# f16 GEMV / GEMM on [N, K] weights (Qwen3-ASR LM, Mac GPU) vs llama.cpp's kernels

Current state (2026-11-14): Mac all-ours (Apple's 2048-row GEMM edge bounded at <= 0.3 % in-model, I4.60d); iPhone
LM GEMMs >= 1024 rows on MPS (gpu.native_apple_kernels, after our tensor-op levers failed: entries below), the rest on
our tensor-op GEMM. Update 2026-11-17: the Llama iPhone runs the thin tensor GEMM at 17-128 rows with a 32x32 block and no
K split (`f16.gemm_thin_tile = "*:32x32_ks1"`, prefill 128 -17 %); 8-bit weights have their own diary
(kernel-q8-gemm-gemv.md). Earlier (2026-11-13): decode uses `lk_f16o_gemv_ks_8x1` (K split across 8 simdgroups, 1 row per threadgroup) on
[N, K] f16 weights; prefill uses steel `lk_f16o_gemm_32x32_nt` (+ the split SwiGLU at <= 50 rows). Goal (user,
2026-11-13): faster than llama.cpp's f16 Metal kernels on every shape. Harnesses (session scratch): gemv_vs_llama.swift,
mm_vs_llama.swift: llama.cpp b12125's own kernels compiled from source into a metallib, dispatched with its exact
function constants / grid / threadgroup memory; cold weights (distinct copies >= 256 MB); variants interleaved in the
same command buffers (same clock state); GPU timestamps; median of 7-9 rounds.

## 2026-11-13 · llama.cpp's decode GEMV vs ours · llama won every shape
- Result: llama `kernel_mul_mv_f16_f32_4` (2 rows / threadgroup, 4 simdgroups split K) vs ours: [K, N] `gemv_c*`
  +4.8..+27.2 % (k / v 2048x1024 worst), [N, K] `gemv_nk_4x2 / 2x4` +0.3..+2.6 % (only k / v won, -0.8..-2.7 %).
- Why: our nk simdgroups own whole rows and loop over K (4 passes at K = 2048, 12 for down); llama splits K across
  the threadgroup: one pass per row, 4x the requests in flight.

## 2026-11-13 · K-split GEMV (lk_f16o_[rms_]gemv_ks) · kept, default (mac-gpu ks8x1)
- Result vs llama's kernel: ks8x1 q / o -5.7 %, k / v -9.8 %, qkv -3.7 %, gate / up -3.8 %, gate|up -3.3 %, down
  -7.9 %; ks4x1 best on k / v (-10.2 %) and qkv (-4.1 %); ks4x2 (llama's own shape) -2.2..-7.6 %; 2x4 ~ llama.
- In-model: Qwen decode with nk + ks8x1 vs llama.cpp f16 Metal (3 interleaved rounds): -2.5..-12.5 %.
- Retry: a per-shape shape (ks4x1 for k / v-sized N) needs a per-op setting; ~1 % of a step.

## 2026-11-13 · prefill GEMM vs llama's mul_mm (M = 50 / 90 / 149) · ours wins narrow shapes, ties wide
- Result (32x32_nt, swizzle 0 vs llama `kernel_mul_mm_f16_f32`, 64 x 32 tile): M = 50: q / o -15 %, k / v -16 %,
  down -14.6 %, qkv 4096 +10.7 %, gate 6144 +11.6 %, gate|up 12288 +3.8..+4.4 %; M = 149: all within +-4 %.
  Our 32x64 tiles +4..+24 %; our port of llama's structure (lk_f16o_mm_nt) +0..+4.5 % on every shape (its own kernel
  is still a bit better). As each engine runs the ops (ours fused qkv / gate|up, llama separate Q, K, V and gate, up):
  qkv ~176 vs ~273 us serial at M = 50, gate|up ~415 vs 2 x 210 + SwiGLU.
- Swizzle: swizzle 1 costs +5..+9 % at M = 90 / 149 (o, down, k / v) vs swizzle 0; the Mac's steel path already
  dispatches swizzle 0 (the "swizzle 1 above 3 M tiles" rule is only in the Apple10 tensor-op paths): no change.

## 2026-11-13 · split SwiGLU missing on the [N, K] path · fixed (pending in-model check)
- Found: per-dispatch profile at T = 50 ran `lk_f16o_gemm_swiglu_32x32_nt` (fused, 473 us / layer) although mac-gpu
  sets f16.swiglu_split rows<=50:split: only the w12 path implemented it; nk became the default today.
- Fix: encodeSplitSwigluNt (float-output steel GEMM over the 2N rows + lk_f16o_swiglu_rows), shared by the nk and
  w12 paths.

## 2026-11-13 · sustained-load slowdown and a cooled A/B protocol · tool
- Found: Qwen prefill 5 s in a loop: 40.3 ms for ~1 s, then 45 / 52 / 57 ms within 3 s right after model load; after
  8 s idle every phase starts at 40.3 again (recovers: power / thermal state, not a leak). A raw Swift GEMM loop shows
  the same (+14 % by 4 s). So a case's median depended on the GPU work run just before it (encoder, untimed prefill).
- Built: LOKINFER_BENCH_COOL_S (both harnesses: bench_qwen3asr_baselines.timeit, used by bench_qwen3asr.py, and the
  llama.cpp CLI harness's timeit): idle that many seconds before each case's first call. A/B decisions use it; the
  dashboard protocol is unchanged (default 0).

## 2026-11-13 · rmsnorm in the GEMV: threadgroup prologue vs one pass · one pass kept (mac-gpu default)
- Prologue variant (f16.rms_gemv_fused = 1 with ks4x4 / ks8x2 / ks4x2: normalize x into threadgroup memory per
  threadgroup, then the K-split body): decode +14..+23 % (the prologue pass + barrier per threadgroup).
- One pass (new lk_f16o_rmsi_gemv_ks, f16.rms_gemv_fused = 2): the K-split threadgroup reads all of x once anyway,
  so each lane accumulates x^2 and feeds x * gamma to the dots; r = rsqrt(ss / K + eps) scales the row in the
  epilogue. No rmsnorm dispatch, no threadgroup copy. Error vs exact float64: 2.7e-4 / 3.2e-4 relative (the two-step
  path 3.0e-4 / 3.5e-4: no half rounding of the normalized row). Tests: nk 462 passed (exact-h reference for it).
- In-model decode (process-level A/B, 2 rounds, cooled): C = 480 -4.1 % median (-4.7 % min), C = 1882 -3.9 %
  (-4.3 %). Golden transcripts s2..s111 token-identical; s300 first differs at token 48 (942 vs 941 tokens): the
  documented f16 comma near-tie (margin 0.004 < 0.05), accepted under the near-tie rule.
- Also measured, no change: attention keys per split 64 / 256 / 512 vs auto at C = 480 / 1882 / 4096 (+-2 %);
  f16.attn_prefill_nsg 1 / 2 and f16.mm_nt_wide (opt-in, no consistent in-model gain).
- Found on the way: several generate graphs built from the same numpy weights in one process each add ~3.1 GB RSS
  (weights not shared by reference?) and alternating between them slows every call ~3x -> todo (memory).

## 2026-11-13 · partial last M tile moved up (f16.steel_shift_m) · kept (mac-gpu default)
- Idea (research-small-m-gemm-apple.md item 2: llama.cpp clamps rows instead of bounds-checked loads): at M = 50 the
  second 32-row tile is partial and ran steel's load_safe on every K step. Moving it up to end at row M makes it a full
  tile (aligned loads); it recomputes the overlap rows (the same work as the padding) and stores only its own rows
  (store_result_slice). Residual-safe: overlap rows are never stored by the moved tile.
- Applied to lk_f16o_gemm, lk_f16o_gemm_swiglu and the float-output lk_f16o_gemm_sk_nt (split SwiGLU / split-K).
- Result (process-level A/B, cooled, 2 rounds): prefill T = 50 / 90 / 149 / 401 -7.4 / -5.6 / -2.9 / -1.1 % median
  (plain GEMM only: -4.1 / -3.6 / -1.0 / -0.4 %). Tests: nk 561, GEMM / SwiGLU / split-K with it forced 300 passed;
  golden s2..s111 identical, s300 the documented near-tie; Qwen GPU slow tier 84 passed.

## 2026-11-13 · re-tunes after the shifted tile (process-level A/B, cooled, 2 rounds) · two kept
- f16.swiglu_split: rows<=50 -> rows<=160:split (T = 90 / 149 -2.6 / -1.9 %; fused everywhere +3.3 % at T <= 50;
  the 8 MB float buffer caps it near 170 rows). Kept (mac-gpu).
- f16.steel_splitk = 1024 (o / down at small M, MLX's rule): T = 50 / 90 / 149 / 401 -4.2 / -1.2 / -2.4 / -1.2 %
  (512: -3.9 / +0.4 / -2.2 / 0.0 %). Kept (mac-gpu). Before the shift split-K showed no gain.
- Re-measured properly (the earlier multi-graph numbers were invalid): f16.attn_prefill_nsg 1 / 2 +1.4..+10.7 %,
  f16.mm_nt_wide +-1 %: not kept.
- Checks: golden s2..s111 identical; nk + GEMM + rms tests under the mac defaults 759 passed.

## 2026-11-13 · decode shape / LM head re-checks · LM head kept
- f16.gemv_nk ks4x1 / ks4x2 vs ks8x1 in-model: +0.4..+1.2 %: ks8x1 stays.
- K-split LM head (lk_f16o_lm_head_ks, f16.lm_head_ks = 4x2, mac-gpu): decode -0.8 / -0.9 % at C = 480 / 1882 (the
  old kernel streamed 4 rows per simdgroup over all of D, 8 passes). Tests: lm_head tests with 8x1 / 4x2 / 4x4.

## 2026-11-13 · GEMM without threadgroup memory (ThunderMittens' M2 design) · abandoned
- Idea (https://hazyresearch.stanford.edu/blog/2024-11-28-tk-mlx: ~9 % faster than MLX on M2): simdgroup fragments
  loaded straight from device memory (simdgroup_load, transposed for B), float accumulators, no barriers; tiles
  TM x TN = 16..64 x 16..64, 2-8 simdgroups (scratch direct_gemm.metal).
- Result vs llama's mul_mm at M = 50 / 90 / 149 on the Qwen shapes: +36 % at best (32x16, 4 simdgroups), mostly
  +50..+1000 %; our steel 32x32 is -0.4..-27 % vs llama on the same shapes. Device-memory fragment loads don't feed
  the MMA at these sizes; the threadgroup staging is worth its barriers. Not pursued.

## 2026-11-14 · one-pass rms GEMV with 2 rows per threadgroup (iPhone) · no gain
- Idea: prof-lokinfer at C = 4860 put the qkv rms GEMV (lk_f16o_rmsi_gemv_ks 8x1) at 87 % of peak, the other GEMVs
  98-99 %.
- Method: iphone_setting_ab.py, f16.gemv_nk_rms = ks8x2 / ks4x2 vs ks8x1, decode 2 / 30 / 300 s, cooled.
- Result: -0.2..+0.3 % (noise). Decision: ks8x1 stays. Retry only if a profile shows the GEMV's own time (not the
  ramp-up / the following attention's barrier) as the gap.
- Refs: I4.52; qwen3-asr-f16-iphone-gpu.md.

## 2026-11-14 · I4.60a Apple's MPS / MPSGraph vs ours on the Qwen f16 shapes (Mac M2 Max) · MPSGraph wins at M = 2048
- Method: bench/llama_compare/mps_vs_ours.swift (new): MPSMatrixVectorMultiplication, MPSMatrixMultiplication
  (transposeRight), a compiled MPSGraph matmul (optimization level 0 = GPU only: level 1 may run all-f16 work on the
  Neural Engine, philipturner's GEMM gist), vs lk_f16o_gemv_ks_8x1 / lk_f16o_gemm_{32x32,64x64}_nt; f16 in / out,
  weights [N, K], cold weights (>= 256 MB of copies), interleaved, median of 7 rounds; error vs f64 on 5 outputs.
- Decode (M = 1): ours fastest on every shape: MPS MatrixVector +2.9..+18.6 %, MPSGraph +5..+103 %, MPS GEMM at M = 1
  6-42x slower (13-58 GB/s). Ours 342-395 GB/s.
- Prefill M = 50 / 149 / 401: our 32x32 tile fastest everywhere (4.7-8.7 TF/s); MPS GEMM +3..+140 %, MPSGraph
  -0.6..+30 % vs our 32x32 (it beats only our 64x64 tile).
- M = 2048: MPSGraph best on every shape: q / o 8.60 TF/s vs ours 7.90 (-8.1 %), qkv -4.4 %, gate|up -4.7 %, down -3.2 %,
  k / v +1.9 % (tie). MPS GEMM is 10-18 % behind ours everywhere. Accuracy: all f32-accumulated (errors 1e-4..1e-3).
- Side finding: our 64x64 tile is 7-48 % SLOWER than 32x32 at M <= 401 on these shapes, yet the runtime picks 64x64
  whenever the grid has >= 24 64x64 tiles (kOptMinTiles64; e.g. qkv / gate|up at M = 50-401 when split-K doesn't
  apply) -> in-model A/B with f16.steel_big = 32x32 running.
- Next (I4.60d): find MPSGraph's kernel at M = 2048 (Metal System Trace kernel name, its tile) and beat it.
- In-model A/B (3 rounds, prefill T = 50..2048) of f16.steel_big = 32x32x32_2x2 vs 64x64x32: -0.5..+0.1 % at
  T <= 401 (best calls identical) -> those shapes never reach the 64x64 tile in the model (split-K, the split SwiGLU
  and the last-layer pruning take them); T = 1000 / 2048 medians drift, best calls -0.0 / -1.7 % -> default kept.

## 2026-11-14 · I4.60d why MPSGraph wins at M = 2048: NDArrayMatrixMultiplyNNA14 = async-copy tiles · experiment
- Swizzle 1 / 2 / 3 on the 64x64 tile: M = 1000 -1..-2 % on q / o / down, M = 2048 +0..+4.7 % -> not it (Mac stays 0).
- Bigger tiles (64x128 / 128x64, 8 simdgroups, BK 16 / 32; 128x64 newly instantiated): best 128x64x32 -0.3..-3.7 %
  vs 64x64 on qkv / gate|up / down, +3..+9 % on q / o / k / v: still 2-5 % behind MPSGraph on every shape.
- Which kernel: Metal System Trace's shader list of a 200-call MPSGraph loop: `NDArrayMatrixMultiplyNNA14` (MPSNDArray
  framework's default.metallib). `prof-lokinfer metal air-stats --metallib <that>`: 0 plain device loads, 33
  `air.simdgroup_async_copy_2d.p3i8.p1i8` calls + `air.wait_simdgroup_events`, f32-accumulating simdgroup MMAs,
  13 function-constant predicates (shape-specialized). Same structure as metal-flash-attention's GEMM (async-copy A / B
  tiles, function-constant sizes): the hardware DMA-like copy frees the simdgroups from load instructions.
- Next: our own async-copy GEMM (scratch agemm.metal: 64x64x32 / 48x48 / 128x64 tiles, double-buffered
  simdgroup_async_copy_2d, built via the IR rename of research-apple-kernel-libs.md section 3) in mps_vs_ours.swift
  (ALIB / AKERNELS env) at M = 1000 / 2048.
- Result (M = 2048, same harness): our first async-copy GEMM (one simdgroup issues both 2d copies, double-buffered,
  f32 MMA, aligned only) is SLOWER than the steel GEMM: best variant (64x128x32, 8 simdgroups) +11.7..+30.6 %,
  64x64x32 unpadded +13..+22 %, padded rows (+8 halves) worse again, 32x32 +35..+47 %. Errors identical (4e-4).
- Decision: not pursued now. Async copies alone are not MPS's edge (MFA's f32-accumulating async GEMM was already at
  parity with ours, I4.7); NNA14 is shape-specialized by function constants and scheduled in ways we can't see.
  Retry only with: MFA's exact GEMM structure (48x48, BK 32 / 40, per-simdgroup register blocking, async store on
  edges) measured first at M = 2048 with f32 accumulators, or a counter comparison (prof-lokinfer counters) of NNA14
  vs our steel kernel showing which limiter differs. Bound if solved: ~5 % of GEMM time at M >= 2048 (~4 % of prefill
  300 s / 1200 s; nothing at M <= 1000 where we already win).

## 2026-11-14 · I4.60f iPhone tensor-op GEMM vs MPS at >= 1024 rows: swizzle, 128x128 tile · failed -> MPS there
- Idea: before using MPS on the phone (policy), try our cheap knobs on the large-row LM GEMMs: tile order (MLX's current
  matmul.cpp uses swizzle_log 2 on its 's' / 'c' classes; ours 1) and MLX's 128x128 NAX tile.
- Method: new `f16.tensor_swizzle`; iphone_setting_ab.py, 2 rounds, cooled, prefill 111 / 300 s (all GEMMs >= 1473 rows).
- Result: swizzle 2 / 0 / 3 +0.3 / +0.3 / +0.1 % and +1.9 / +2.5 / -0.1 %; 128x128 +10.5 / +8.1 %; MPS >= 1024 rows -1.5 /
  -2.1 % (4th A/B in a row). Encoder with MPS: +0.1..+0.3 % (bias / GELU epilogues mostly stay ours anyway).
- Decision: iphone-gpu `gpu.native_apple_kernels = 1`, `f16.mps_gemm_min_rows = 1024`, `encoder:f16.mps_gemm_min_rows = 0`;
  swizzle setting kept (default 1). Retry ours only with a structural change (MPS's kernel uses async-copy tiles and
  function-constant shapes: kernel-f16-gemv-gemm I4.60d entry).

## 2026-11-17 · iPhone thin tensor GEMM: per-simdgroup block and K split (f16.gemm_thin_tile) · kept 32x32_ks1 (Llama iPhone)
- Idea / method / numbers: llama3-f16-iphone-gpu.md (the fork agent's L15 work): Core AI's re-timed prefill 128
  (33.46 ms) was ahead of ours (39.0); the thin kernel (MLX steel_gemm_thin_nax port) templated on its block, pairs on
  the phone.
- Result: 32x32_ks4 39.37 -> 32x32_ks2 34.24 -> 32x32_ks1 32.83 ms in-model; 64-wide blocks 12-116 % slower; the
  1B's prefill 128 recorded 32.44 ms. nk kernel tests on the phone: 672 passed.
- Decision: `f16.gemm_thin_tile = "*:32x32_ks1"` in models/llama3/runtime_options.json iphone-gpu; Qwen untouched
  (to retune with the same pairs).

## 2026-12-03 -- MLX removal: own GEMM core (kernels/gpu/lk_mma.h)
- Why: the user's rule (no MLX code inside lokinfer). Every tiled GEMM (f16 / q8 / w12 / f32 / split-K / SwiGLU) and the
  implicit-GEMM conv were built on the vendored MLX steel GEMMKernel / BlockLoader / BlockMMA; lk_steel_mix.h was a
  copy of them under a lokinfer name; the iPhone thin tensor GEMM was a near-literal translation of MLX's
  steel_gemm_thin_nax (23 / 156 code lines identical incl. MLX's identifiers).
- What: lk_mma.h written from scratch: Loader (power-of-two runs, multi-pass rows, idle surplus threads so 48-wide
  tiles work), BlockMMA (8x8 simdgroup_matrix fragments, float accumulators, serpentine N order, epilogues that check
  rows AND columns -- the former steel epilogue read residual rows past M), Gemm (tile set + K loop), ConvLoaderA / B
  with lokinfer's own ConvParams (the host no longer fills MLX's param structs). Opt-in experiments that existed only
  on the copied code (f16.gemm_acc16 / frag16 / acc_chunk, f16.tensor_mlx_gemm, f16.gemm_thin_*) deleted.
- Lesson: an "lk_" prefix and a "lokinfer-local variant" header comment do not make code ours; audit by normalized
  line matching against the upstream source (docs/impl-notes/mlx-removal.md "Audit method") before calling a kernel own.
- Correctness: 8773 Mac kernel tests pass (GEMM / conv / attention / q8 / w12 / nk) vs float64.
- Perf vs MLX: to measure (bench/external/ab_vs_mlx_gemm.py, in-process interleaved).
- 2026-12-03 17:40 perf after the removal (Mac, 8B layer GEMMs vs MLX in-process): 22 / 24 ahead, ties at 128 rows on
  qkv (1.000) and gate|up (1.001), best 0.873 (qkv 48 rows); table in docs/impl-notes/mlx-removal.md. The own core
  matches the former vendored path: the fused epilogues / split-K / shift-M / swizzle rules on top carry the lead.
- 2026-12-03 19:00 FAILED + reverted: lk_f16o_rmsnorm_rows (single read per row, half4 loads, simd_sum; research:
  llama.cpp kernel_rms_norm_fuse_impl / MLX rms_norm) for the qkv rmsnorm pass. qkv GPU time unchanged (421.7 / 913.1 /
  1731.0 us at 48 / 128 / 256 rows vs 428.8 / 898.9 / 1700.2) and 572 accuracy failures (a bug, not rounding: errors up
  to 10.8x tol). The norm pass is not where qkv loses (~42 us at 128 rows): the GEMM is. Removed (no dead option kept).
- 2026-12-03 GPU-time method for GEMM losers: ours = command-buffer time per call (no host overhead), MLX = Metal System
  Trace metal-gpu-intervals median of its loop (scratch scripts own_qkv_gpu.py / mlx_qkv_loop.py; to be moved into
  bench/ when they become the standard). qkv 128 / 256 rows: ours 899 / 1700 us vs MLX 857 / 1590 us.
- 2026-12-03 20:00 gate|up (SwiGLU, N = 28672) is the GEMM loser by interleaved GPU time: 256 / 512 / 1024 / 2048 rows
  1.016 / 1.043 / 1.019 / 1.013 (wall time had hidden it: MLX's SwiGLU is several dispatches). Arms (GPU time):
  swiglu_one_loop 1.069 / 1.038 (worse), split path 1.040 / 1.014 (= fused: not the fusion), frag16 1.041 / 1.013,
  swizzle_mb 1.039 / 1.016, steel_big 64x64x16_1x2 (MLX's tile) 1.143 / 1.103, 128x64 1.077 / 1.067, 64x128 1.079 /
  1.068 (512 / 2048 rows). Our aligned main loop (64x64x32 2x2, nt): 153 instructions per 64 simd_matrix_fmadd32,
  48 threadgroup_load (A pairs 1 load, B pairs 2 strided loads), 15 iadd, 8 device_load, 2 barriers.
- 2026-12-03 20:40 FAILED + removed: simdgroup_barrier(mem_none) fences between the A loads / B loads / MMAs of each K
  step (MLX BlockMMA's pattern) in lk_mma.h: gate|up 512 / 2048 rows 1.046 / 1.016 vs 1.041 / 1.014 without.
- 2026-12-03 21:30 WIN (L1 Mac gate|up): lk_f16o_gemm_swiglu_il (f16.swiglu_il = 64x64x32_2x2, default mac-gpu).
  Diagnosis chain: (1) GPU-time scorecard showed gate|up 1.013-1.043 behind; (2) split path = fused -> not the fusion;
  (3) disassembly of MLX's steel loop compiled outside lokinfer (read-only) vs ours: same config 151 vs 153 ins / 64 MMA
  (our core matches), MLX's chosen 1x2 tile 133; (4) `prof-lokinfer metal regs`: our two-accumulator fused SwiGLU 101
  GPRs (1x2: 124 + spills), MLX's plain GEMM 61-102, no spills. Fix (research: arXiv 2607.02521, cuDNN SM100
  GEMM+SwiGLU): the B loader interleaves gate / up rows on the fly, one accumulator set (66 GPRs), A read once,
  silu(g) * u per lane pair. GPU time vs MLX: 128-2048 rows 0.958-0.967 (was 0.985-1.043); 48 rows stays split (0.901).
  Lesson: when a fused kernel loses to an unfused reference, count registers (occupancy) before touching the loop.
- 2026-12-03 23:40 (L1 Mac LM head) dense last-row head vs MLX matmul + argmax (GPU time): default lk_f16o_lm_head 1.010,
  ks 8x1 0.982-0.999 (run drift), both at the ~375 GB/s DRAM ceiling -> f16.lm_head_ks = 8x1 (mac-gpu). The DECODE head
  (lm_head_argmax_cert_opt: 6-bit screen + select + rescore) cost 4.73 ms vs 2.81 ms dense + argmax on the real 8B head
  with a real final hidden (BOS computed on the CPU: attention over one key = V) -> new runtime setting f16.cert_dense
  (dense head + lk_argmax_f32 inside the op, same token bit for bit), mac-gpu default: ~1.9 ms per decode token.
  Remaining head gap: lk_argmax_f32 is one threadgroup (~17 us); a fused head + argmax would remove it.
- 2026-12-03 23:55 certified head on the Mac, per dispatch (prof-lokinfer run --dispatch-times, real 8B head, real BOS
  hidden): screen 1.76 ms (~220 GB/s), select 0.05, rescore 5.47 (the all-rows FALLBACK: > 256 survivors at top-2 gap
  0.72; this compile had no lm_head_ks: 8 threadgroups), argmax 0.04. 8B goldens' top-2 margins: p25 0.86, p50 2.02 ->
  the fallback is common; dense (f16.cert_dense) is the right Mac default until a v2 (screen at the DRAM ceiling +
  compacted candidate rescore) exists.
- 2026-12-04 00:45 certified head v2 groundwork (Mac, Llama 8B): survivors of the 6-bit bound for the real BOS hidden
  (numpy, slack = ||x|| ||e_row|| + rounding: median 3.4 logits): 7984 / 128256 rows (6 %) at top-2 gap 0.72; 3352 /
  1060 / 40 / 1 if the gap were +1 / +2 / +4 / +8 -> the 256-row cap is far too small on the Mac; a compacted rescore of
  ~8k rows reads ~64 MB (~0.17 ms). Screen at D = 4096 takes the generic path (fast path is D = 2048): 1.76 ms; staging
  x in threadgroup memory made it 1.99 ms (x reloads were cached) -> REVERTED; the screen's cost is the 6-bit unpack +
  its access pattern: needs a redesign. Research: exact low-bit screening with a measured speedup is not established
  publicly (pypi certhead 0.52x dense on MLX); FlashSampling (arXiv 2603.15854) fuses exact sampling into the head.
- 2026-12-04 01:30 FAILED + reverted: D = 4096 register fast path for the certified screen (x for groups lane and
  lane + 32 in registers across the 8 rows): screen 2.16 ms (98 GPRs) vs 1.76. Two x-reuse attempts made it slower ->
  the screen is bound by the continuous 6-bit stream unpack (cross-word shifts per value) + register pressure, not by x
  reads; the planar 4+2 layout (llama.cpp Q6_K style) is the next step. Full fast suite after today's changes: 10261
  passed, 0 failed.
- 2026-12-04 02:00 WIN (L1 Mac LM head): the certified decode head with a 32768 survivor cap (f16.cert_k, new select
  instances; the select kernel already compacted with an atomic). Real 8B head + real BOS hidden (hard token, ~8k
  survivors): 1.958 ms vs MLX dense + argmax 2.780 (0.704); was 4.73 ms with the 256 cap (all-rows fallback) and 2.81
  with f16.cert_dense (dropped from the defaults). Lesson: size a screening cap from the measured survivor count on a
  hard real input (numpy model of the bound), not from the easy case.
- 2026-12-04 03:00 FAILED + reverted (3rd screen try): planar 4 + 2 bit screening codes (llama.cpp Q6_K layout; converted
  once on the GPU into an op-owned copy): certified head 2.016 ms vs 1.957 with the 6-bit stream. Ruled out as the
  screen's bottleneck: x reloads (threadgroup / registers), the bit-stream unpack (planar). Remaining suspects: the
  row-serial structure (8 rows per simdgroup, one simd_sum + scalar scale load per row and group) and the access pattern
  (48 B per lane per group). Rule: back online before a 4th try. The head already leads (0.700 vs MLX).
- 2026-12-04 03:30 research (MLX quantized.h qmv_fast_impl / qdot, read for inspiration): 4 rows per simdgroup, lanes
  sweep contiguous K blocks, x in registers across the rows, one simd_sum per row; qdot avoids shifts by multiplying
  masked weight bits with x pre-scaled by 2^-4k (exact) and folds the code offset into a sum(x) term. Next screen try:
  counters first (is it ALU-bound?), then that arithmetic.
- 2026-12-04 03:45 certified head GPU counters (prof-lokinfer trace -t gpu-counters, real 8B head + BOS hidden; this
  model had no cert_k so the fallback rescore dominated): Buffer Read Limiter max 100 %, ALU Limiter max 71 %, F32 max
  20 %; screen 1.18 ms per call in this trace (567 calls) vs 1.76 in the per-dispatch run -> the screen looks memory-read
  bound, not ALU-bound (consistent with the planar try not helping). Next: a per-kernel counter split with cert_k set
  before any 4th screen try; the head already leads (0.700).

## 2026-12-06 · Aligned lk_f16o_gemm variant (function constant 41)
- Register sweep old vs new (prof-lokinfer metal regs, 287 GEMM / conv kernels): 23 lost an occupancy class after the
  MLX removal, none on a default path (tuning tiles 32x64 / 48x48 / 32x128 / 64x64x16, opt-in w12, split-K *_sk).
- The default path's own peak: lk_f16o_gemm compiles four K loops (full / M-edge / N-edge / both, lko_gemm_tile) in one
  kernel; before Apple family 9 the SIMD-group reserves the peak of all of them. Aligned-only variant (lk_gemm_al,
  function constant 41, chosen host-side when M % BM == N % BN == K % BK == 0): 64x64 nt 69 -> 62 GPRs (704 -> 832
  threads), instructions 5201 -> 1911; 32x32 nt 44 -> 35; 32x64 nt 64 -> 50; 64x64x16 nt 65 -> 56.
  Research: the q8 lk_q_al entry (kernel-q8-gemm-gemv.md: Apple tech talk 111431, llama.cpp FC_MUL_MM variants).
- Tests: f16 fused / nk / steel tiles / rms gemm / bias / basic: 4925 passed. Speed A/B vs MLX (ab_gpu_time) running.
- In-process A/B (scratch ab_aligned.py: the same fused op compiled with f16.gemm_aligned 1 / 0, interleaved 1 s
  blocks, 8 rounds, median per call): qkv 128 / 256 / 512 / 1024 / 2048 x0.993 / 1.012 / 1.014 / 1.014 / 1.022;
  o x1.007 / 1.004 / 1.029 / 1.015 / 1.026; down x0.997 / 1.001 / 1.039 / 1.034 / 1.029 -> kept, default on
  (revert: f16.gemm_aligned = 0). The two < 1 cells are within noise (small grids, 32x32 tiles).
- Tooling found on the way: ab_gpu_time's trace block split broke with the display awake (WindowServer's vertex /
  fragment intervals in the system-wide metal-gpu-intervals table filled the idle gaps): now filtered by own pid
  (self-check back to 1.000).
- Negative (2026-12-06): the same aligned-only idea on lk_f16o_gemm_swiglu_il (the default gate|up kernel): standalone
  compile without the edge loads / epilogue checks -> 64x64x32 66 -> 104 GPRs (768 -> 512 threads), 32x64x32 56 -> 61:
  the compiler schedules the branch-free loop more aggressively. Not applied; register counts are not monotonic in
  removed code -- always measure the variant (prof-lokinfer metal regs) before wiring it.
- Tile arms at 256 / 512 rows (2026-12-06, ab_own_arms.py, 8 rounds; arm0 = default 64x64x32 big tile; arms 1-3 =
  small 32x32 / 64x32 / 32x64 via steel_big_min_rows 1024): qkv 256 x0.955 / 0.983 / 0.986, qkv 512 x0.980 / 0.997 /
  0.998; o 256 x1.007 / 1.026 / 1.037, o 512 x0.939 / 0.977 / 0.981; down 256 x1.017 / 1.023 / 1.012, down 512 x0.960
  / 0.984 / 0.978 -> 512 rows keep the big tile; at 256 rows N = 4096 GEMMs (o, down) gain 2-4 % on 64x32 / 32x64,
  N = 6144 (qkv) loses: a width-aware rule would give ~1 % on prefill 256. Research: MLX PR #3863 (BM 16 tile for
  small M, 2.7x at M = 16 on M3 Max), a fixed 64x64 Apple tile seen elsewhere. gate|up (swiglu_il tiles) arms running first.
- gate|up tile arms (swiglu_il 64x64x16_1x2 / 32x64x32 / 32x32 vs default 64x64x32_2x2): 256 rows x0.955 / 0.975 / 0.939, 512 rows x0.952 / 0.967 / 0.930 -> the default stays (no gate|up tile lever).
- f16.steel_mid (2026-12-06, opt-in; plain steel GEMMs that would take the big tile with m < steel_mid_max_rows and
  n <= steel_mid_max_n (4096) run steel_mid, default 64x32x32_2x2): in-process check vs default: o 256 x1.024, down
  256 x1.029; qkv (n 6144) / every 512-row case unchanged (x0.992-0.999); 48 / 128-row small-tile arms showed o /
  down tie and qkv 48 losing 6.6 % on 64x32 -> the rule leaves the small tile alone. Tests with it on: 1251 passed.
  Forward-pass A/B (prefill 256 / 512, balanced, cooled) running.
- Prefill 256 per-kernel profile (2026-12-07, prof-lokinfer run llama3_8b_prefill -c "prefill 256"): GPU 100 % busy,
  e2e 399.2 ms, speed of light 88 %; gate|up + SwiGLU 50.4 % at 9.27 TF/s (93 % of the 10 TF/s peak), o / down 35.8 %
  at 8.39 TF/s (84 %), qkv 12.3 % at 8.39 (84 %), attention + RoPE 0.9 %, head 0.7 % (391 GB/s). Remaining room = the
  plain GEMMs' 84 % -> 90 %+ (~5 % of prefill 256 at most). Research: no published M2-class GEMM near this (arXiv
  2502.05317: MPS 2.24 TF on M2, 63 % of peak at best on M4); ThunderMittens (layout rearrangement), an M4 Pro shader
  with triple-buffered loads + software pipelining -> next lever: double-buffered threadgroup tiles in lkm::Gemm
  (load K tile k+1 while multiplying tile k), behind an option + in-process A/B.
- Double-buffered K loop (2026-12-07, lkm::Gemm::gemm_loop_db, own code; opt-in f16.gemm_db = lk_f16o_gemm_64x64_nt_db
  with function constant 41, used only for aligned 64x64 big-tile GEMMs): one barrier per K step, tile k + 1 loaded
  into the other threadgroup buffer while tile k is multiplied. 66 vs 62 GPRs (768 vs 832 threads), 2x threadgroup
  memory; outputs bit-identical to the single-buffered loop (512 x 4096 x 4096, 256 x 6144 x 4096, 1024 x 4096 x
  14336); f16 GEMM tests pass with it on. In-process A/B (qkv / o / down, 256-2048 rows) running.
- Double-buffered K loop A/B (in-process, 8 rounds): qkv 256 / 512 / 1024 / 2048 rows x0.887 / 0.888 / 0.884 / 0.885
  -> NEGATIVE (stopped before o / down: same kernel, same trade-off). On the M2 Max the single-buffered loop at higher
  occupancy (62 GPRs, 832 threads, 1x threadgroup memory) hides the load latency better than explicit software
  pipelining (66 GPRs, 768 threads, 2x threadgroup memory). f16.gemm_db stays off (kept as an opt-in for other GPUs).
- Big tile 64x64x16 (fewer GPRs, more K steps) vs the default 64x64x32 aligned: qkv 512 / 1024 x0.953 / 0.941 ->
  NEGATIVE (stopped). Tile / pipelining options on the Mac prefill GEMMs are exhausted: default 64x64x32 + aligned
  (function constant 41) + mid 64x32 at 256-511 rows for n <= 4096 stay; rejected: double buffering, BK 16, small
  tiles at 512+, gate|up tile variants. Plain GEMMs stay at ~84 % of the measured 10 TF/s peak, SwiGLU at 93 %.
- Bigger big tiles (2026-12-07; 128x64x32_4x2 / 64x128x32_2x4, both 60 GPRs = 832 class): qkv 512 x0.942 / 0.944,
  1024 x0.972 / 0.979, 2048 x0.996 / 0.994 -> never win (half the threadgroups at these sizes); stopped. The 84 % vs
  93 % gap between the plain GEMMs and gate|up may sit partly outside the core: o / down read + add the residual
  (extra traffic) and qkv's rmsnorm runs as a separate pass; next: split those costs before more core work.
- Wave quantization (2026-12-07; research: Stream-K arXiv 2301.03598, CUTLASS persistent kernels / Stream-K tutorial,
  Triton SplitK arXiv 2402.00025, HyTiS smaller tail tiles): M2 Max 38 cores x 6 threadgroups of 128 threads (832
  class) ~ 228 per wave; o / down at 256 rows on 64x64 tiles = 256 threadgroups = 1.12 waves (12 %-full tail), gate|up
  1792 = 7.9 waves -> the plain GEMMs' gap at small row counts is largely the tail (fits the mid tile's +2.4-2.9 %).
  A/B: f16.steel_splitk 1024 (default) vs 2048 / 4096 at 256 / 512 rows running.
- Split-K threshold A/B (f16.steel_splitk 1024 default vs 2048 / 4096): o 256 x1.009 / 0.959, o 512 x1.000 / 0.949,
  down 256 x0.981 / 0.980 -> NEGATIVE / neutral (stopped): the mid tile already doubled the threadgroups at 256 rows;
  the split's reduction costs more than the remaining tail. Mac prefill GEMM levers explored: tiles (shape / size /
  BK), aligned variant, mid tile, double buffering, split-K. Remaining room needs a new GEMM-core design (user's call).
- Dead epilogue check (2026-12-07): lk_f16o_gemm compiles the unused GELU (erfc polynomial) / bias / clamp epilogues
  into every plain GEMM (64x64 aligned: 1911 instructions, ~20-35 % of them GELU); removing them: 479 instructions but
  still 62 GPRs (same 832 class); 32x32 35 -> 33, 64x32 50 -> 50 -> not an occupancy lever (dead code never runs).
  The 84 % -> 93 % gap sits in the core loop: researching the best known Apple GPU GEMMs (metal-flash-attention) before
  proposing a new core.
- Research for a new GEMM core (2026-12-07): best published Apple GPU GEMMs ~85-93 % of peak (Turner's amx-benchmarks:
  M1 Max SGEMM ~87 %; metal-flash-attention README: 90.5 % / 93.3 % ALU on attention; MFA vs MPS ~8.1-8.9 vs 8.0-8.5
  TF/s on M1 Max). Ours: gate|up 93 %, plain GEMMs 84 % at 256 rows (wave tail) and near the ceiling at 2048 ->
  already at the published state of the art. The remaining technique: the hardware SIMD async copy (device ->
  threadgroup tiles; MFA relied on it on M1 / M2, emulated on M3 / M4) = a new GEMM core (multi-day, uncertain few-%
  gain on the small-row cells) -> proposed to the user, not started.
- SIMD async copy for a new core: NOT started (2026-12-07). Research: the intrinsic (`__metal_simdgroup_async_copy_2d`)
  is undocumented, reached through a community-reverse-engineered declaration bound to an AIR intrinsic (Turner's
  HackingAIR gist); Apple appears to have moved to a threadgroup-level API on M4 (reverse-engineering blog); one
  vendor's docs say its Apple async-copy path falls back to synchronous loads. Shipping kernels on it = depending on
  undocumented, possibly removed compiler behaviour -> left to the user.
