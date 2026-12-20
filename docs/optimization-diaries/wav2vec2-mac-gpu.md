# wav2vec2-base-960h CTC, Mac GPU (M2 Max, 30 cores, Apple8)

Current state (2026-12-20): basic graph (one kernel per reference step), every activation f32, weights f16 (all
checkpoint weights are exactly f16-representable). Plan and status: docs/impl-notes/wav2vec2-port-plan.md.

## 2026-12-20 · f16 q / k in attention · rejected (precision)
- Idea: the usual f16 activations with f32 accumulation.
- Result: s10 logits max 0.52 vs float64; layer taps flat (rel <= 1e-3) until layer 11 (1.2e-2). Layer 11's attention
  scores reach ~1.9e4 (|q| <= 188, |k| <= 31): k rounded to f16 alone moves the attention output by 2.8e-2 relative.
- Decision: q / k f32 (s10 max 0.145).

## 2026-12-20 · f16 activations anywhere · rejected (precision): every activation f32
- Result: s30 (30 s LibriSpeech) logits max 1.58 at one frame (885, a confident blank) while every other frame stays
  <= 0.34. That frame is chaotic in the float64 model itself: perturbing only its encoder-input row, gradient norm 87
  (others ~2); our 1.1e-3 f16 error -> 1.41 logits, half of it -> 0.15, a quarter -> 0.025; 1 in 6 random 1e-3
  perturbations -> > 1.3. torch f16 MPS (0.145 there) was lucky. An f32 encoder stream on an f16 conv stack still
  gave 1.21 (the conv stack's storage alone seeds 2e-3).
- Decision: every activation f32. s30 logits max 7.6e-3, rel L2 3.0e-5 (frame 885: 0.003). Expected cost small:
  Apple's matrix units run f32 operands within ~10 % of f16 (published M1 Max simdgroup_matrix numbers), extra
  traffic ~300 MB at 30 s (< 1 ms); conv0's 98 MB output can be removed by recomputing conv0 inside conv1.
- Lesson: a single real clip can hold a frame where f16 noise is amplified ~1000x; check the worst frame of every long
  real fixture, not only the aggregate error.

## 2026-12-20 · optimized graph v1 on lokinfer's f32 steel GEMMs · kept
- Method: f32 weights (exact), strided conv GEMMs (lda = stride Ci, K = k Ci: time-major windows are contiguous, no
  im2col), positional conv = 16 group GEMMs on a group-major zero-padded copy (lda 48, K 6144), exact-GELU epilogue
  added to the steel GEMM (act 3), conv0 + per-chunk Welford stats, Chan merge, GN apply + GELU.
- Result: correct on the first build (30 s logits max 1.4e-3 vs float64). 30 s 149 ms GPU: attention (the existing
  scalar f32 kernel) 72 ms = 48 %; 1 s 12.3 ms: positional GEMM 6.4 ms (16 sequential GEMMs of M = 49, K = 6144).

## 2026-12-20 · f32 MMA flash attention: simdgroup_matrix arrays spill · fixed with float2 fragments · kept
- First version (arrays of simdgroup_float8x8 for q / O / scores): 41.8 ms at 30 s, `prof-lokinfer metal regs`:
  61 GPRs and 32 stack_load / stack_store (the arrays live on the stack even with unrolled loops).
- Rewritten with float2 register fragments + a per-MMA simdgroup_matrix (the lk_mma.h convention), K^T fragments read
  by lane coordinates: 0 spills, 65 GPRs, 17.4 ms (4.8 TF/s on 83 GFLOP). 30 s forward 94.7 ms.
- Lesson: never keep arrays of simdgroup_matrix objects across loops; check `metal regs` spills on every new MMA
  kernel (and point it at the editable install's metallib: `--metallib build/py-*/install/platlib/lokinfer/...`).

## 2026-12-20 · positional conv: 16 sequential group GEMMs -> one grouped dispatch · kept
- 16 GEMMs of M = T, N = 48, K = 6144 each ran one after another with 1-2 threadgroups at 1 s (6.4 ms of a 12 ms
  forward pass: latency, not work). One dispatch with grid z = group (per-group strides for A, B, C; bias + GELU
  epilogue), 32 x 32 tiles: 1 s forward 12.6 -> 6.6 ms, 30 s 94 -> 90.5 ms, outputs unchanged.
- Lesson: a loop of small independent GEMMs in one graph is a batched GEMM; put the loop index on the grid.

## 2026-12-20 · Level 1 method for wav2vec2
- bench/external/ab_gpu_time.py MODEL=wav2vec2, ROWS = clip seconds; reference = mlx-audio's model code at fp16
  under mx.compile (results.html's fastest MLX variant). Ours f32 activations (precision decision): the bar is the
  fp16 reference, so f32 traffic is our handicap to beat, not a reason to compare against MLX fp32.
- Chains: 16 links up to 249 frames, 4 up to 999, 2 at 1499; the conv stack 4 / 2 / 1 with BLOCK_S 1 (> 10 ms calls).
  Attention and head are raced as dependent pairs (qkv -> attention, fc2 -> head) minus the chained producer row.

## 2026-12-20 · L1 first pass + the W2V GEMM family · in progress
- First pass (45 cells): 10 won. Every large-M f32 GEMM lost 20-40 % on the generic steel kernel (lk_gemm_f32_64x64,
  124 GPRs = 384 threads per core).
- New lk_w2v_gemm<BM, BN, BK, WM, WN, DB, AL> on lkm::Gemm (runtime setting w2v.gemm forces a tile for races). Same
  64x64x16 tile, new kernel: fc1 30 s 1.335 -> 1.061 (92 GPRs).
- Counters, fc1 30 s (prof-lokinfer trace SAVE_LKM cell, --time-limit 2s: 10 s of a 1 ms kernel exported a 3.1 GB
  counter file and timed out): ours ALU limiter 79 %, F32 74 %, occupancy 15 %, threadgroup-load limiter 13 %; MLX
  fp16 (ext:mlx_matmul) ALU 87 %, F32 82 %, occupancy 23 %, threadgroup-load 9 %. Both ALU-bound; MLX hides latency
  with more resident threadgroups. Aligned twin (full tiles only; the last partial row of tiles on the general
  kernel): 92 -> 80 GPRs (64x64x16), 68 -> 56 (64x32x16), 51 -> 35 (32x32x16).
- Lesson: `prof-lokinfer trace -t gpu-counters` on a ms-scale cell: always `--time-limit 2s`.
- 12:47-13:10 tile races (ARMS, 4 blocks, 5 ops x 5 shapes): aligned twin + separate edge dispatch LOST (the edge
  dispatch is a second dependent K walk: fc1 1 s 16x32x16 908 -> 1327 us per chain; still slower with the edge
  overlapped, setNextBarrier(false)) -> deleted. Best f32 tiles reach ~parity at large M (fc1 1.01-1.05, fc2 1.02-1.24)
  and win small-M qkv / fp; small-M fc2 / out still lose (K 3072 / 768 walks on few threadgroups).
- 13:12: every one of the 212 checkpoint tensors is exactly representable in f16 (f16-rounding the Linear weights
  changes the f64 forward by exactly 0). So GEMM weights are stored f16 with no precision cost: lk_w2v_gemm_h (A f32
  staged f32, B f16 staged f16, fragments converted, f32 accumulate; BlockMMA::mma got a B-tile type parameter).
  Weight memory ~380 -> ~190 MB. Correct (vs f64 on the f16 weights, all 9 tiles + conv). Race running 13:20.
- Lesson: before any precision trade on weights, check whether the checkpoint is already exact in the narrower type.
- 13:35 shifted last row tile: instead of guarding the last partial row block (load_rows + safe epilogue), its
  threadgroup starts at M - BM and recomputes a few rows already written by the previous block (same values, so the
  overlap is harmless unless D aliases the residual input: then the edge kernel is used). Every threadgroup runs the
  unguarded fast path. fc1 race: shift wins on every tile at 10 / 20 / 30 s, 5-10 % (32x64x16 10 s 1.007 -> 0.903,
  20 s 1.027 -> 0.955). Not the earlier aligned split: one dispatch, no second K walk.
- 13:44-13:50 attention, first variant race (R 8 / 16 query rows per simdgroup x BK 32 / 48 x K transposed, bias
  moved into the qkv GEMM epilogue): R 16 best at 10-30 s (attention alone 30 s 1.59 -> 1.35, 20 s 1.53 -> 1.25),
  BK 48 worse everywhere (deleted), K transposed only helps at 1 / 5 s. Counters at 30 s: ours and MLX's SDPA
  (prof-lokinfer trace ext:mlx_sdpa with LOKINFER_MLX_SDPA_MASK=none, added for encoders) both ALU-bound (ALU 74 vs
  79 %, compute occupancy 18.6 vs 21.6 %). `prof-lokinfer lines`: per 32-key tile 140 MMA instructions vs ~330
  others (K / V load loop 101: per-element index math, bounds + bias branches; K^T scalar reads 64; corr 34).
  Threadgroup memory sets occupancy: ~32 KB per core (Apple forum thread 780112, WWDC22 10159), our K / V tiles
  17 KB = ONE 128-thread threadgroup per core. Rewrite: no bias path, loop-invariant load addressing, bounds checks
  only on the tail tile, q straight from device into registers (no staging), template axes R x NS (4 / 8
  simdgroups sharing a tile) x BK (16 = 8.7 KB, three threadgroups per core / 32) x KT; 85 checks vs f64 OK.
- 14:05-14:08 attention races: 8 simdgroups sharing a 32-key tile (r8_s8) beat 4 at every shape (attention alone
  0.62-0.88 / 0.95-1.02 / 1.09-1.13 / 1.05-1.09 / 1.15-1.18 across two runs); 16 simdgroups lost at 5-30 s (1.3-1.9);
  2 row fragments per simdgroup (R 16) lost everywhere once NS 8 existed. All losers deleted. Per-shape pick: K
  transposed at 5 / 10 s, plain at 1 / 20 / 30 s.
- 14:08 CTC head on simdgroup matrices (8 frames per threadgroup, K split over 4 simdgroups, operands straight from
  device memory, log-softmax in the fragment layout): head alone 2-8x -> 0.32-0.61 at every shape.
- 14:10 next attention lever: K / V fragments read straight from device memory (no staging / barriers / threadgroup
  memory: occupancy bounded by registers only) and a simdgroup-per-row LayerNorm (768 / 512 columns in registers,
  simd_sum only) for out / fc2 / fp; raced vs the generic 256-thread row kernel.
- 14:12 race: direct K / V reads lost at 4 / 8 simdgroups x 32 keys (1.3-1.6 at 5-30 s; L1 cannot feed 8 redundant
  readers like one staged tile), won only 4 x 16 keys at 10 s (1.005 vs 1.10). Simdgroup LayerNorm beats the generic
  256-thread row kernel (out 1 s 0.77 -> 0.61, fp 10 s 0.99 -> 0.86).
- 14:20 positional conv: the conv's weight norm is per kernel tap (||v[:, :, k]|| over all channels), v is
  f16-exact, so B = v in f16 and each tap's 3 k-iterations (48 rows / BK 16) are summed in the MMA tile then
  accumulated with s[k] = g[k] / ||v|| (f32 from float64): half the 18.9 MB weight read. Split-K over taps (grid z =
  group x split, partials [4, T, 768]) + ONE reduce kernel doing sum + bias + exact GELU + residual + LayerNorm per
  row (a simdgroup per row): 1 s 1.07 -> 0.39 at 4 splits; 4 splits best or tied at every shape.
- Lesson: a long K walk with few output tiles (16 groups x 2 row tiles at 1 s, K 6144) is latency-bound; split-K
  plus fusing the reduce into the next row-wise op costs nothing extra (the LayerNorm pass existed anyway).
- 14:22 default pass: fc1 0.81-0.96 and the FFN pair 0.88-0.96 win every shape; qkv 20 s 1.000; fp 20 / 30 s
  ~1.0 (wide ranges: a 0.5 ms chain); fe 0.69 / 0.85 / 0.86 / 1.01 / 1.00. Tile race 14:27: conv stack at large M
  wants 64x64x16 (fe 20 s 18.0 -> 14.5 ms, 0.88; 30 s 0.96), qkv 20 s 32x64x16 0.967, fp 20 s 32x64x16 0.966.
- 14:30 attention counters at 30 s (8 simdgroups): ALU limiter 87 % (MLX 84 %), occupancy 26 % (MLX 21.5 %), F32
  71 % both: we are now MORE ALU-saturated than MLX, so the residual 1.1-1.18 is extra instructions. lines: output
  rescale (of *= corr) 11 %, K^T scalar-pair reads 10 %. MFA's FP32 forward table for M1 / M2 (D <= 384): 32
  queries x 80 keys, head-dim block 16, nothing cached (small staged chunks -> occupancy). Variants: lazy rescale
  (skip when no row's max moved: exact) and K^T via the transposed simdgroup_load.
- 14:36 race under thermal pressure 2 (load 10): lazy rescale / transposed simdgroup_load inconclusive (same
  variant moved 1.06 <-> 1.18 between runs) -> deleted (no consistent win). Lesson: at pressure 2, A / B ratios
  interleave fine but cannot resolve < ~10 % deltas; read notifyutil thermalpressurelevel before trusting a race.
- 14:40 the reference's attention stages K and V through ONE buffer (K, barrier, S, barrier, V, barrier, P V).
  Ours with that (8.7 KB, 2 threadgroups per core) lost 1.13-1.75 at 10-30 s (clean run, pressure 0): the third
  barrier per tile outweighs the occupancy; register prefetch of the other phase doubled GPRs (64 -> 125). Deleted.
- 14:45 attention research handed to a background agent (reference config for head 64 on M2, per-tile non-MMA
  instruction budget); full L1 pass on the current defaults running.
- 15:01 pressure-0 re-measure of the fa2 defaults: qkv 0.417 / 0.686 / 0.786 / 0.967 / 0.958, mha 0.422 / 0.742 /
  0.872 / 1.030 / 1.116 -> attention alone 20 s ~1.09, 30 s ~1.23 (the hot race's 0.95 was a ±15 % swing). Next:
  register blocking over queries (metal-flash-attention: 16-32 rows along the parallel dimension): fa2 R16 with 8
  or 4 simdgroups, K plain or transposed.
- 15:03-15:32 attention at pressure 0 (mha pair ratio, 20 / 30 s):
  - fa2 R16 (16 query rows per simdgroup, 125-127 GPRs): s8 1.20 / 1.17, s4 t0 1.04 / 1.11, s4 t1 1.01 / 1.08 ->
    register blocking over queries costs more occupancy than the halved fragment loads save. Deleted.
  - Counters at 30 s (attention alone): fa2 t0 ALU 73 %, F32 62 %, occupancy 19 % (latency-bound); fa2 t1 ALU 86 %,
    F32 72 %, occupancy 22 %; the reference ALU 84 %, F32 71 %, occupancy 22 %. NOTE the recorded reference is
    mlx-audio in fp16 (steel_attention_float16: f16 K / V staging) while ours stays f32 end to end.
  - fa2 t1 (K transposed, float2 fragment loads: 64 threadgroup loads per tile vs 96) = the new pick for T >= 384:
    10 / 20 / 30 s 0.865 / 0.969 / 1.022 (t0 0.871 / 1.031 / 1.117). Per-tile loop: 288 instructions (64 MMA,
    64 loads, 74 iadd: one address add per threadgroup load, the reference pays the same) vs ~340 in the reference.
  - Lost and deleted: K staged through 4 x 4 register transposes by 4 simdgroups (V by the other 4) 1.03 / 1.11;
    lazy rescale on t1 / t0 (simd_any branch) 1.02 / 1.09 and 1.04 / 1.13 (the branch costs more than 16 fmul);
    BK 16 t1 / t0 0.995 / 1.08 and 1.01 / 1.08; 16 simdgroups (BQ 128) t1 1.10 / 1.20.
  - Unpicked GEMM tiles deleted (64x64x32, 64x32x16, 64x32x32, 32x32x16, 16x32x16). New op tests:
    tests/kernels/test_wav2vec2_opt_gpu.py (every tile x shift x epilogue, both attention variants, CTC head MMA,
    LN rows, positional split-K 1 / 2 / 4): 170 passed with the basic ops.
- 15:33-15:37 FULL L1 PASS 3 (pressure 0): 43 / 45 won, avg 0.817 (min 0.392 pos 1 s, max 1.060 fp 20 s); fp 20 s
  re-raced with 6 blocks 15:45: 0.962 (noise, its range was 0.92-1.19) -> 44 / 45; open: mha 30 s 1.021.
- 15:36 research agent (sources: the Asahi compiler's local_load packing, metal-benchmarks, FlashAttention-2
  softmax, the reference's steel attention, metal-flash-attention's generator) ranked: immediate threadgroup-load
  offsets, one 128-bit load per two fragments, skip simdgroups past T, row sums reduced once at the end. Results
  (mha 10 / 20 / 30 s, t1 = 0.865 / 0.969 / 1.02):
  - late row-sum reduce (o1): 0.854 / 1.002 / 1.052; + skip idle tail simdgroups (o3): 0.870 / 1.021 / 1.111;
    + 16-bit indices (o7): 0.866 / 0.983 / 1.036 (the ushort index did not fold: still 76 iadd per tile).
  - Cause: o1 / o3 / o4 add 1-3 GPRs: 68 -> 69-71 = 768 -> 704 threads per core = 3 -> 2 threadgroups of 256.
    68 GPRs is an occupancy CLIFF for this kernel; anything that adds a register loses, whatever it saves.
  - one 128-bit threadgroup load per two fragments (tile keys and V dims permuted, undone at the store; exact,
    20 checks OK): 685 instructions but 103 GPRs (the compiler hoists every float4): 0.870 / 1.010 / 1.095; with
    the d loop rolled 77 GPRs, 1.034 / 1.295 / 1.458. Deleted.
  - Not tried (cost a cliff by construction): double-buffered K / V (36 KB -> 1 threadgroup per core), register
    prefetch of the next tile (+16 GPRs).
- 15:45 K^T row padding (no register change): PK 6 best, mha 20 / 30 s 0.962 / 1.014 (PK 4 0.970 / 1.021; 2 / 1 / 12
  in between) -> PK 6 default, others deleted. 15:47 qkv tiles at 20 / 30 s: 32x64x16 (any swizzle) 0.960-0.965 is
  already the best (64x64x16 0.99, 32x32x32 1.00-1.02). mha 30 s stays at ~1.014: within f32 the attention is
  ALU-bound at the reference's utilization and sits on the 68-GPR occupancy cliff; the reference's attention is fp16.
- 15:50-16:07 ATTENTION SWITCHED TO F16 INPUTS (user decision: "do like everyone else"; FlashAttention, MLX SDPA,
  llama.cpp, whisper.cpp, lokinfer's LLM attention all take f16 / bf16 Q / K / V with f32 accumulation + softmax):
  - the qkv GEMM writes f16 (lk_w2v_gemm_h TD = half twins, op w2v_gemm_f16o_gpu); new kernel lk_w2v_fah (f16
    Q / K / V / P fragments, f32 S / O accumulators, f32 online softmax, f32 output; same hoisted-address / peeled-
    tail / K^T structure); the f32 kernels (r8, fa2) deleted. 52 GPRs (was 68): off the occupancy cliff.
  - accuracy vs the float64 truth (model tests): rel L2 <= 0.0078, max abs <= 0.87, log-prob max abs <= 0.71,
    non-blank agreement >= 0.985, no high-confidence disagreement: inside PyTorch's own fp16 model on every clip
    (rel L2 up to 0.018, max abs 3.2, log-prob 3.5). Real-speech bounds recalibrated to that envelope.
  - race (pressure 0): s8_k32_t1 below 384 frames, s4_k16_t1 above. mha 1-30 s 0.444 / 0.733 / 0.807 / 0.945 /
    0.964 (f32: 0.440 / 0.746 / 0.862 / 0.965 / 1.021); qkv 0.425 / 0.679 / 0.781 / 0.962 / 0.961.
- L1 FINAL: 45 / 45 won, avg 0.811, min 0.392 (pos 1 s), max 0.979 (fp 30 s).

## W2V.12 Level 2 (2026-12-20 16:12-)

- Tools: bench/models/bench_wav2vec2.py (ours, the reference scripts' protocol), bench/l2/wav2vec2_fwd.py (balanced
  rounds with both references). Research: Apple's MPS tuning hints (few command buffers, one encoder for many
  dispatches), a 2026 preprint measuring ~3 us per dispatch boundary on Apple GPUs (dispatch count rarely dominates).
- First record: 4 / 5 won (0.718 / 0.990 / 0.948 / 1.023 / 0.991), MLX the fastest reference everywhere.
- Diagnosis (prof-lokinfer run, 20 s): 0 ms GPU idle, encode 0.17 ms per call -> no host / dispatch lever; the forward
  pass inherits the thin L1 margins of the big GEMMs (0.95-0.97 at 20-30 s) and run-to-run noise flips them.
- Lever 1: f16-staged activations in the GEMMs (w2v.gemm_a16), what every f16 framework feeds its GEMMs. Accuracy:
  s10 / s30 max 0.41 / 0.54 vs f64 (f32-A 0.35 / 0.46; PyTorch fp16 up to 3.2).
- a16 result: L1 wins at small / mid shapes and fc2 / out / fp at 20-30 s, nothing on the big conv / fc1; the model
  tests' bounds break for every GEMM kind alone (still inside PyTorch fp16's error). Kept as an opt-in per-kind list.
- Lever 2 (research: the M1 / M2 block of the high-utilization Apple GEMMs): 48x48 threadgroup tiles, 24x24 per
  simdgroup, K 32 / 24. Our large-M picks (32x64x16 / 32x32x32) give 16x32 / 16x16 per simdgroup: fewer independent
  MMAs in flight against the ~34-cycle MMA latency.
- 48x48 tiles: lost 10-37 % (deleted). With scalar threadgroup fragment loads the 3x3 fragments per simdgroup do not
  buy the reuse the simdgroup_load-based GEMMs get; the block-tiled layout + simdgroup_load is the structural change
  that would (not tried yet).
- conv0 stats (the real fe lever): a runtime-indexed thread array (wr[k], k < p.k) compiled to select chains (36
  icmpsel) -- the "dynamically indexed stack arrays" pitfall of Apple's shader-optimization talk (WWDC16 606). A
  K 10 / stride 5 template: 2.59 -> 0.38 ms at 20 s (memory SOL), fe 0.973 -> 0.842 at 20 s. Lesson: read the
  instruction histogram of every "small" kernel that runs far below its SOL before touching the big GEMMs.
- Shipped conv0: exact divide (0.76 ms at 20 s; the reciprocal 0.38 ms broke two real-speech test cases, two-pass
  stats one). L2 record 3: 5 / 5 won (0.642 / 0.961 / 0.879 / 0.953 / 0.972).
- Input normalize: one 1024-thread threadgroup at ~11 GB/s -> three dispatches over up to 256 threadgroups, each
  re-reducing the <= 256 partials itself (no merge dispatch); 0.233 -> 0.020 ms at 20 s. Research: simd_sum then
  threadgroup partials (llama.cpp SUM kernel, Metal reduction write-ups).
- GEMM inner loop: the disassembly shows the fragment loads already paired (threadgroup_load i32 / i16 xy), so a
  simdgroup_load rewrite buys little. What helped: K 32 per barrier pair on the 32x64 tile (research: K 24-32 per
  barrier on M1 / M2 in the high-utilization Apple GEMMs): -3..-6 % GPU time on qkv / fc1 / fc2 at 10-30 s.
- 5 s (record 5: 0.981): no host lever (commit structure and spin-wait sweeps inside noise; idle <= 0.5 ms per call);
  the pass is GEMM-bound at M 249 like the long cases. Clean-state runs give ~0.88.
- FINAL L2 (record 6): 5 / 5 won 0.616 / 0.914 / 0.867 / 0.940 / 0.942 vs MLX fp16; accepted by the user. f16 GEMM
  inputs declined (kept f32 activations into the GEMMs); optimization closed ("no more optis needed").

## W2V.13 / W2V.17 shipping (2026-12-20 17:20-18:05)

- Package + CLI: the packaged graph and `lokinfer-wav2vec2` are bit-identical to the in-memory opt model (no numeric
  change from export or from the C++ path). One process for a whole run: 93 calls in 3.4 s wall, model load ~125 ms,
  first call ~43 ms, peak RSS ~108 MiB (informational).
- Alignment E2E (docs/wav2vec2-align-e2e-test.md): the f16 attention inputs move log-probs by up to 1.45 on
  near-zero-probability frames (argmax agreement 99.90 %, fp16 PyTorch: 4.15 / 99.88 %), which moves word scores by
  <= 0.18 and word boundaries by > 1 frame on 0.04 % of boundaries (all on the silence clip). Alignment accuracy vs
  MFA / Kokoro timings is identical to PyTorch's (median 56 ms). Nothing to optimize there: the accepted numerics are
  inside PyTorch's own half-precision envelope at the task level too.
