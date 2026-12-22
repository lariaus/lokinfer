# Mistral 5 Nano (NemoChonk-Nano-95B-A7B MXFP4 GGUF), Mac GPU (M2 Max 32 GB)

Out-of-core MoE: trunk 5.45 GB resident, 47.9 GB of MXFP4 experts streamed from the SSD into a GPU slot pool
(docs/impl-notes/mn5-port-plan.md). Entries newest last.

## 2026-12-20: basic model, first measurements

- Correctness first (tests/models/test_mn5.py): large-RMS rows = router near-tie flips. 98.7 % of expert picks equal
  the f64 reference, and rows with no flipped pick sit at RMS 0.01-0.07, so the test gates on route agreement and
  clean-row RMS.
- SSD (bench/models/mn5_ssd_bench.py): 6.6 GB/s with 2-4 reader threads, 4.7 single; 50 slots in 25.5 ms.
- Cache (bench/models/mn5_cache_sim.py): LRU decode hit rate 0.73-0.75 at 8 GB, 0.80-0.83 at 12 GB; a
  frequency-decayed score was no better.
- Decode 1064 ms per token, but GPU kernels only 78 ms (executable profile) and GPU busy 93 ms of a 1141 ms span
  (`gpu_record_cb_times`). `sample` showed Metal's submission thread in the kernel driver. Micro-test: a tiny op's
  call stays at 0.15 ms with 12 GB of extra GPU buffers and costs 0.9 ms at 14 GB. MN5 allocated 15.8 GB with a 6 GB
  pool: trunk 5.45 + pool + 3.9 GB of private arenas (70 graphs, each with its own grow-only arena holding the Q8_0
  GEMM's f16 weight scratch).
  - One `lk.compile_multi` model for all 70 graphs: 10.4 -> 6.8 GB (1 GB pool).
  - Pool sized to a 12 GB total budget (`GPU_BUDGET_GB`): 6 GB pool -> 190 ms per token; 7 GB pool -> 850 ms (cliff).
  - Result: 1064 -> ~190 ms per token (5.6x) with no kernel change.
- Next levers (MN5.10): readers in a 4-thread pool (6.6 vs 4.7 GB/s), reads overlapped with the mixer (the router
  input is the pre-mixer stream), fewer command buffers per token (142 now: the router graph + the block graph per MoE
  block), then the kernels: router 19 ms (one 512-thread group per token), Q8_0 GEMVs 19 ms, expert up / down 26 ms.

## 2026-12-20: router fused, parallel reads, budget margin

- Router of block i+1 at the end of block i's graph + 4 pread threads: short-case decode ~190 -> ~155 ms per token.
- The 12 GB budget was too tight: after a 1852-token prefill (arena growth) 12.2 GB allocated -> 820 ms per token;
  a 4.5 GB pool (10.8 GB) -> 101-112 ms. Budget now 11 GB (pool ~4.9 GB).
- Tried: reads through the page cache (no F_NOCACHE) as a second cache level in the ~13 GB of free RAM: slower,
  148 vs 101 ms per token (free memory falls to ~0.4 GB; the buffer cache competes). Dropped.
- Reads overlapped with the mixer: MoE blocks split into a mixer graph and an FFN graph (+ next router); the host
  assigns slots, starts the preads on the reader threads, runs the mixer (the native call releases the GIL), waits,
  runs the FFN. Medium decode last-20 median 93 -> 79 ms per token. (Flash-moe reports overlap / prefetch hurting
  on Apple silicon because SSD DMA shares the memory controller with the GPU; here the mixer is light, so it paid.)

## 2026-12-20: optimized router, one command buffer per call, sync-bounded graphs

- Router (kernels/gpu/mn5_opt.metal): the MoE read writes an f32 copy of its row (router input in f32), logits by a
  GEMV (T <= 8, 64 threadgroups, float4 loads) or 32 x 32 f32 MMA tiles, top-10 with one simdgroup per token (16
  logits per lane, 10 simd-max rounds; the design matches llama.cpp's fused top-k MoE kernel and vLLM's per-lane
  top-k). Decode router 18.9 -> 2.9 ms per token (28 calls); short-case route agreement 99.81 -> 99.96 %.
- The submit cliff moves: the same 11.4 GB configuration ran at 79 ms per token at one time and at 190 ms an hour
  later (the main thread waits in commitAndWait while the GPU is busy only ~70 of ~200 ms). Pools of 3-4 GB never hit
  it. Wired memory left by an exited process (it drains over ~20 s) was a suspect; waiting for it changed nothing.
- gpu.early_commit = 0 (one command buffer per call instead of 2-3 for the ~70 small calls per token): 174 -> 112 ms
  per token, back to back in alternation (same pool).
- Graphs cut only at host syncs: "start" (embedding + blocks 0-2 + router 3), per MoE block a mixer graph and an FFN
  graph that also runs the following non-MoE blocks and the next router (or the head): 70 -> 57 calls per token,
  112 -> 108 ms. Now: GPU 58 ms, read wait 34 ms, host ~16 ms.

## 2026-12-20: decode expert kernels

- lk_mn5_moe_up_dec / lk_mn5_moe_down_dec (T <= 8; the op keeps the basic kernels above): LUT-free MXFP4 (E2M1 bits
  shifted into an f16 = value x 2^-14, 2^14 folded into the E8M0 scale), half-blocks of 16 elements per lane step,
  up = 2 rows per simdgroup (96 half-blocks over 32 lanes), down = one row per simdgroup across the 10 experts with
  the routing weights. Per token: up 11.2 -> 5.0 ms, down 14.2 -> 4.0 ms (~95 / ~120 GB/s: room left). GPU busy per
  token 58 -> 49 ms. Model test 3 / 3.

## 2026-12-20: grouped prefill experts

- T > 8: lk_mn5_moe_map (one threadgroup: per-expert counts with threadgroup atomics, prefix sum, 16-row tiles
  (expert, first row, rows, slot) + the permutation), lk_mn5_moe_grouped_up / _down (BM 16 x BN 64 x BK 32, 4
  simdgroups, f32 accumulators; the B tile is dequantized MXFP4 -> half in threadgroup memory, exact since E2M1 has 2
  mantissa bits; up writes relu2c(h) as f16 in sorted order, down writes unweighted f32 rows back in token order),
  lk_mn5_moe_combine (weighted sum of the 10 rows). Same idea as the sorted-index grouped GEMMs (an expert's weight
  tile is read once per 16 routed rows instead of once per row).
- 1024-token prefill chunk: 14.6 -> 6.7 s; experts 9.7 -> 0.72 s GPU. The chunk is now SSD-bound (read wait 4.5 s).
- Gotcha: the real up projection has E8M0 scales down to 2^-65 (p1 2^-28): below half's range once dequantized. B tiles
  are pre-scaled by 2^16 and the accumulator by 2^-16 (max up value 6 x 2^-5 x 2^16 = 12288 fits). It changed no
  model-test digit (those blocks are negligible) but keeps the kernel exact; a kernel test covers tiny scales.
- Model test: clean-row max 0.095 / 0.068 (decode kernels at every T, env LK_MN5_DEC_MAX) vs 0.121 / 0.186 (grouped),
  medians equal. Grouped == decode to 3e-5 relative per row on real weights at T = 1024: the difference is router
  near-tie flips re-rolled by 1e-6 changes and carried by the GDP / DSA states. RMS_CLEAN 0.12 -> 0.25; equivalence is
  now a kernel test (test_moe_experts_grouped_matches_decode).

## 2026-12-20: expert prefetch one MoE block ahead

- Research: Fate (arXiv 2502.12224: the previous gate's input predicts the next gate's experts, ~97 % in deep layers),
  the quasi-hidden-state predictor (arXiv 2603.19289), HOBBIT / ProMoE / PreScope (misprediction costs a full read).
- The graph that computes router i also runs router i + 1 on block i's MoE input (to_cpu'd predicted picks).
  begin(i) queues those reads behind block i's own; slots being read are never evicted (in-flight map), block i's
  slots are protected, begin(i + 1) waits on any still-in-flight prefetch of its experts. Numerics unchanged (model test
  digits identical).
- Medium decode (45 tokens after the 1852-token prompt), prefetch on / off: wall 93.2 / 102.8 ms per token, read wait
  27.2 / 32.7 ms, GPU 49 / 54 ms. Prefetch precision in decode ~68 % (88 prefetch reads, 42 misses left per token).
  Prompt: 10.8 / 12.4 s. Decode is now SSD-bandwidth-bound (~88 slot reads x 3.3 MB per token without prefetch).

## 2026-12-20: host-RAM second expert level

- Policy first: replayed the goldens' routes (layer-cyclic access) with LRU vs a SpecMD-style "least stale" policy
  (arXiv 2602.03921: evict experts not used in this pass, by layer position): at 4.9 / 8 / 11 GB LRU 88 / 73 / 61
  misses per token, least-stale (just-processed layers first) 91 / 74 / 61, the forward variant 111 / 78 / 62. LRU
  stays; capacity is the lever.
- Exclusive host level (numpy buffer, HOST_GB = 6): an evicted GPU slot is copied to a host slot on the reader thread
  (before the new read lands in it), a host hit is a 3.3 MB copy instead of an SSD read. Ordering without locks: every
  job waits only on earlier-submitted jobs (the demotion that last wrote its host slot), so the FIFO reader pool cannot
  deadlock; promoted host slots are reused only after their copy is done.
- Medium decode: 94.2 -> 78.8 / 79.0 ms per token (read wait 27.4 -> 18.9 ms, GPU 50 -> 44 ms). Host 4 GB: 84.2;
  9 GB: 113.6 (memory pressure next to the 11 GB GPU budget). Model test digits identical.

## DSA sparse attention (L1 loser x3 -> won x3, 2026-12-20)

Shape: MQA, 16 heads x 256 dims, each row attends to its own 2048 selected keys of the cache. The reference (llama.cpp)
runs it as dense masked flash attention over the whole cache.

- Basic kernel: one simdgroup per (row, head), keys one by one: 1.5 ms per decode call, 17.3 / 33.7 ms at 512 / 1024
  rows (2.3x / 2.2x the reference).
- Decode (T <= 8): one threadgroup per (32-key block, row), simdgroup = head, lane = key (each lane dots its key row
  with q_h broadcast from threadgroup memory), block softmax with simd_max / simd_sum, P V by shuffling the 32
  probabilities; partials merged by a parallel combine (the first serial combine took 46 of 93 us). 50 us vs 62.5.
- Prefill, what lost: a 16-head MMA split form (61 ms at 1024), a per-simdgroup masked flash form over 16-key blocks
  loaded straight from device (60 ms: register pressure, only 2 simdgroups per row), the decode layout without the
  split (one threadgroup per row, online softmax: 28.7 ms, scalar dot products).
- Prefill, what won: the gather-then-attend layout of sparse MLA prefill kernels (FlashMLA sparse, DeepSeek V3.2): one
  threadgroup per row, each 32-key block of the selection gathered once into threadgroup memory (K, then V in the same
  buffer) and shared by the 16 heads, S = Q K^T and O += P V on simdgroup MMA, online softmax by rows. Two things
  mattered: Q fragments read straight from device instead of a threadgroup copy (10.3 -> 8.4 ms at 512: the 8 KB copy
  cost occupancy), and 16 simdgroups (5.2 ms; 4 / 8 / 32 simdgroups and 16-key blocks: 6.6-14.4 ms): the gather is
  latency bound and more threads hide it. Final 0.69 / 0.65 of the reference at 512 / 1024 rows.
- Source: https://github.com/deepseek-ai/FlashMLA (README: sparse prefill gathers the selected KV rows per query row).

## DSA lightning indexer + top-k (L1 loser x3 -> won x3, 2026-12-20)

Shape: per row, score[s] = sum_h w[h] relu(q_h . k_s) over 4 heads x 128 dims and every cached key, then the 2048
best keys in key order. The basic kernel did both in one 1024-thread threadgroup per row: 204 us / 3.6 ms / 6.7 ms at
T 1 / 512 / 1024 (6.5x / 2.7x / 2.5x the reference).

- Split in two kernels and timed each half with an ablation knob. The scores were the cost, not the select.
- Scores on MMA: qi f16[T, 4 * 128] is the matrix [T * 4, 128], so one MMA row is a (token, head) pair and S = qi K^T
  is a plain GEMM; relu + head weight per fragment element, the 4 heads (lane bits 1, 2 of the fragment layout)
  summed with two xor shuffles. 8 tokens x 64 keys per threadgroup, keys staged once. The first form (q rows by
  token, one head at a time, K^T loaded transposed straight from device) took 1.85 ms at 512 rows; this one 0.71.
- Decode scores: one simdgroup per key (lane = 4 dims, coalesced row reads, q in registers, simd_sum per head). Three
  different kernels all took ~21 us; ablations (no stores, no loads, empty body = 2.9 us) showed the body itself:
  q[t * 4 + h] with a runtime t put the register array in stack memory. Constant trip count + unroll: 12 us.
- Select: the scores of a row share their top float bits, so a radix pass on the raw top byte piles every key on a
  few bins (threadgroup atomics serialize; a ballot-count variant with 4-bit digits was slower still). First pass
  now bins by value over [min, max] (1024 bins, spread evenly), then the exact radix passes run only on the threshold
  bin's keys; ordering is (bin, raw key), identical to raw-key order. Offsets by simd scans instead of a serial scan.
- A fused decode form (one threadgroup scores its own row) lost: 89 us, one core does all 4096 x 512 MACs.
- Final: 26.4 us / 0.75 ms / 1.47 ms = 0.84 / 0.56 / 0.55 of the reference.
- Research: llama.cpp LIGHTNING_INDEXER (scores only, top-k a separate op); TensorRT-LLM radix-select top-k for DSA
  and its Guess-Verify-Refine follow-up (previous token's threshold as a guess), a lead for decode later:
  https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog21_Temporal_Correlation_Meets_Sparse_Attention.html

## Embedding gather and router logits (L1 losers -> won, 2026-12-20)

- emb (q8_0 table 262144 x 3072, random rows): the shared lk_q80_embedding ran one value per thread: 31.8 / 133.8 us
  at 512 / 1024 rows (1.32x / 3.69x llama.cpp get_rows). 8 values per thread: 20.5 / 35.1; 16 values per thread (one
  16-byte load, one scale, four 8-byte stores): 17.2 / 30.4 = 0.71 / 0.84. Own runner (the q8 group-64 embedding
  shares the old one).
- router logits (f32 x f32 [T, 3072] x [3072, 512], kept f32: llama.cpp's mul_mm stages both operands in half): the
  32 x 32 tile on 4 simdgroups ran 467 / 798 us with the top-k. Separate-process races drifted +-20 % (the same
  variant 430 then 620 us), so variants were raced in one process, interleaved, with the tile choice read per call
  (spread +-1 %): 8 simdgroups as 2 x 4 (16 x 8 each) won: logits 358 / 662 us; 4 x 2 395 / 726, 2 x 2 492 / 824,
  bigger tiles (64 x 64, 64 x 32 on 16 simdgroups) 434-492 / 790-824, BK 16 / 64 lost. Router cell 0.94 / 0.96.

## Routed experts and latent_down (2026-12-20)

- Grouped MXFP4 expert GEMM: tokens grouped per expert, each threadgroup takes one expert slab of BM rows x 64 output
  columns, B (MXFP4) dequantized into threadgroup memory, A (f16 activations) staged per K step of 32. At 512 rows the
  128 routed experts each see ~32 rows, so many slabs are mostly padding: the simdgroups whose 8 rows are all padding
  now skip their MMA (the test must be simdgroup-uniform: `(sgi / WN) * 8 < rows`; a per-lane row test diverged and
  broke the results).
- Slab height by row count: 16-row slabs on 8 simdgroups (2 x 4) below 768 rows, 32-row slabs (4 x 2) above.
  512: 16.1 -> 14.7 ms (1.045 of llama.cpp), 1024: 27.5 -> 23.2 ms (0.83, flipped).
- llama.cpp at 512: up 5.89 + down 5.86 ms MUL_MAT_ID plus 2.1 ms of separate activation ops; ours up 7.7 + down 7.3
  (activation fused). The up-half ablation: MMA alone 5.6 ms, dequant alone 4.0 ms. Cache-resident weights only 1.7 %
  faster, so DRAM is not the limit; 41 GPRs, no spills.
- Lost (in-process interleaved races): double-buffered K loop (much slower), half-precision dequant math (+1.7 % and
  flushed tiny scales to zero), a blocked kernel (one threadgroup walks all slabs of an expert: 20.4 vs 14.6 ms), an
  8-expert group kernel (28 ms), the per-simdgroup 16 x 32 shapes of llama.cpp's mul_mm_id and MLX's gather_qmm (17-24
  ms). Open lead for 512: the dequant half (4.0 ms) - LUT decode, wider B loads, sharing the dequantized tile across
  more rows.
- latent_down (q8_0, 512 rows): the 64 x 32 small tile beat the default 32-row tile from n >= 512; added as
  `f16.q8_tile_small = 64x32@N` (64 x 32 only when n >= N) and made an MN5 default option: 0.97. Every q8 cell at
  every shape still wins with it.

## Experts: MLX reference, decode crossover, register prefetch (2026-12-20, 22:06-22:23)

- MLX reference: `gather_qmm(mode="mxfp4")` reads the same bytes as our expert slots (E2M1 nibbles packed as uint32,
  E8M0 scales per 32), so both engines run on one pool (bench/external/ab_gpu_time.py MODEL=mn5 CASE experts; indices
  sorted like mlx-lm's SwitchGLU, the clamped relu^2 compiled, the weighted sum included). Outputs agree (rel rms 5e-4).
- At T 16 / 24 / 32 the grouped kernel lost to MLX (1.40 / 1.26 / 1.14): ~160-320 routes over 512 experts is ~1 row
  per expert, so every 16-row slab is mostly padding. The per-token decode kernels win there (0.91 each); at 48 the
  grouped kernel is ahead again. Crossover moved from T 8 to T 32.
- ours / MLX now: T 1 0.72, 8 0.90, 16 0.91, 32 0.91, 128 0.57, 512 0.72, 1024 0.69.
- Register prefetch (the next K step's weights, scales and A rows loaded into registers before the current MMA, the
  dequant + threadgroup store after the next barrier; llama.cpp's mul_mm loop has the same order): 32-row tile at
  1024 rows 23.26 -> 22.74 ms (kept); 16-row tile at 512 rows 14.74 -> 15.23 (not used there).
- Lost at 512 (in-process interleaved races, ms vs 14.7):
  - raw codes into the MMA, block scale applied to each 32-K partial afterwards: 19.9 (59 vs 37 registers, and each
    block's MMA result is waited on before the next);
  - packed half math for the dequant when the block scale keeps every product exact in f16: 15.0;
  - 8 simdgroups loading, only 4 / 2 doing the MMA on wider tiles: 15.9 / 27.1;
  - one 16-byte threadgroup store per 8 values: no change; BK 32 + prefetch 18.1; BK 128 19.6.
  - Not a subnormal slow path: biasing the codes into normal halves timed the same.
- 22:25-22:30 more losses at 512 / 1024 (ms; current 14.7 / 22.6):
  - fragments by simdgroup_load (half A / B, float C) from the row-major padded tiles (B transposed): 2x4 ? / 28.9,
    1x2 on 2 simdgroups 24.6, 2x2 on 4 simdgroups 19.5: the transposed loads from padded rows are slow;
  - the few-row design of the Gemma 4 MoE (weights decoded straight into float MMA registers, no threadgroup
    staging; NT x NSG 1x1 / 2x1 / 4x1 / 1x2 / 2x2 / 1x4): best 4x1 16.2 / 28.4; 4x1 needs 110 GPRs (decode of 16
    values per lane per fragment row in registers). The Q4_0 version won there; MXFP4's per-value decode (shift + mask
    + convert + scale) is heavier than Q4_0's one-AND subnormal pair, so the MMA issue rate drops.
- Working hypothesis (22:35): llama.cpp's mul_mm_id computes 16 padded rows per expert at ~8.7 TFLOPS with the dequant
  overlapped, ours ~5.9 TFLOPS. Its simdgroup tile is 32 weights x 16 tokens with 6 hardware simdgroup_loads from
  8x8-blocked threadgroup tiles per 8 MMAs; ours 8 x 16 with 3 per-lane element loads (+ converts) per 2 MMAs. Next:
  our own blocked-tile kernel (W^T stored as 8x8 blocks with (k, w) at k * 8 + w: no transposed loads).
- 22:40-23:20 (following docs/how-to-optimize-kernels.txt: diagnose first). Per-kernel GPU time of the T 512 cell
  (prof-lokinfer run on the ab_gpu_time.py SAVE_LKM module, --dispatch-times): up 7.57 ms, down 7.16, combine 0.04,
  map ~0.1. The counters trace of that cell (1.7 GB inputs, 40 s) stalled in xctrace export (13 GB RSS, 5.5 GB
  trace): use a few seconds or a smaller pool. prof-lokinfer lines on the up kernel: precise::tanh in the clamped
  relu^2 epilogue was 366 of 701 instructions -> one-exp form (tanh(y) = (1 - e) / (1 + e), e = exp(-2y), only y > 0
  survives the clamp; rel err 3.6e-5, <= 1 f16 ulp): 303 instructions; experts vs MLX 0.721 -> 0.714 (512), 0.693 ->
  0.665 (1024, with the prefetch). K loop: 10 threadgroup loads (2 paired + 8 scalar for the [N][K] weight
  fragments) per 4 MMAs. Fixing that with transposed roles (C^T = W X^T, every fragment one paired load) measured
  16.9 vs 14.6 ms with half or float fragments: the load count is not what limits the loop. 8x8-blocked tiles with
  hardware simdgroup_loads (llama.cpp's layout, our own code): 22.7-24.8. Open: experts 512 (1.04 vs llama.cpp).

## L1 margin gate (user 12-20 22:40: every cell <= 0.90 before Level 2)

- Q8_0 GEMMs at 512 / 1024 rows with small N (24..1536, K 3072): too few tiles. Explicit option set raced in one
  process, then the winner on all 14 Q8_0 cells: split K when the grid has < 1024 threadgroups, and N <= 128 split on
  32x32 tiles at any row count: alpha 0.95 -> 0.29, beta 0.81 -> 0.44, idx_k 0.79 -> 0.56, gdp_gate 0.97 / 0.91 ->
  0.91 / 0.86, idx_qb 0.92 -> 0.87, dense_down 0.84 -> 0.78; latent_up 0.75 -> 0.79 (still far under). The 64x64
  tile off (big_min_rows 2048) helps the wide GEMMs (gdp_qkv, gdp_out, dsa_o, dense) and hurts the narrow ones: an
  N-dependent rule later if those cells need it.
- gated_norm (o f32, z f16, 64-wide groups): the basic kernel (one simdgroup per group, scalar loads, precise::exp)
  moved 12.6 MB in 112 us at 1024 rows. 16 lanes per group with float4 / half4 loads + xor-shuffle reduction: 19 us.
- The L1 bench times each cell in its own run: a 12 us GEMV measured right after light cells ran at 266 GB/s instead
  of 380 (17.7 vs 12.4 us, both option sets equal): GPU clock state. Judge T 1 cells in the full record's order.
- router (f32 x f32 [T, 3072] x [512, 3072]^T + sigmoid top-10): at 1024 rows the 32 x 32 tile grid is 16 x 32
  threadgroups, about 1.3 waves. Split K over grid z (each slice writes its own 512 columns of a wider logits buffer,
  the top-k sums them: no atomics, no extra pass): 512 rows 398 -> 370 us with 4 slices, 1024 rows 732 -> 704 with 2
  (4 slices lost there). Fast exp in the top-k sigmoid (rel err ~1e-7): top-k 40 / 61 us. Bigger tiles (64 x 32,
  64 x 64, 32 x 64, 4 x 4 simdgroups) all lost in float and half: the 32 x 32 tile on 8 simdgroups keeps the most
  threadgroups in flight. llama.cpp's f32 x f32 GEMM (mul_mm.metal, kernel_mul_mm_f32_f32) stores both tiles as half
  in threadgroup memory with f32 accumulate; the same here: 1024 rows 693 -> 668 us. Routing unchanged in the model
  test. Router 0.73 / 0.84 / 0.89 vs llama.cpp.
- gdp_rec (Gated DeltaProduct, 3 Householder steps per token): the per-row loop did 8 simd reductions per token (k
  norms x 3, q norm, 3 dependent s . kn_r, the output) plus precise exp / log, all repeated by the 64 rows of a head.
  With s0 = g s the steps unroll in closed form: s_r . kn_r = g (s . kn_r) + sum_{i<r} c_i (kn_i . kn_r) and
  o = g (s . qn) + sum_r c_r (kn_r . qn). A prepass computes the row-independent scalars once per token and head (16
  floats: inverse norms, Gram terms, k . q, beta, decay); the recurrence then does s . k0 / k1 / k2 / q as 4
  independent reductions and the steps in scalars, and updates s with 3 fmas. 3.67 -> 1.24 ms at 512 tokens (0.31 vs
  llama.cpp), same error vs float64 (2e-7). In one process the prepass + recurrence also beat the single kernel at T 1
  (11.3 vs 13.7 us): separate-process T 1 timings of this cell ranged 9.6-23.5 us (GPU clock state).
- Q8_0 split-K GEMM at 512 / 1024 rows (latent_down N 768, gdp_gate N 1536, K 3072): ~8.3 TFLOPS effective, about
  76 % of the M2 Max's f16 MMA peak. A last-arriving-slice fixup (no reduce dispatch, bit-identical) lost on all 14 Q8_0
  cells (+1..9 %: the serial per-tile sum lands in the kernel's tail); the exact half dequant lost 1 %.
- The Q8_0 split-K tile then gained from the load order instead: llama.cpp's mul_mm loads (and dequantizes) the next
  K step into registers before its barrier, while the steel loop does barrier -> device loads -> barrier -> MMA, so
  the load latency is exposed at every step. A prefetching 64x64 split-K tile (each thread holds its next x run of 16
  halves and 16 weight bytes + scale across the MMA; full tiles only) was bit-identical and 1.3-2.6 % faster on every
  Q8_0 cell at 512 / 1024 rows. With it, 6 K slices instead of 8 at latent_down 512 rows (96 tiles): 0.925 -> 0.898.
- experts 512 (1.04 vs llama.cpp) was a workload mismatch, not a slower kernel. test-backend-ops fills an exported
  MUL_MAT_ID's ids with a shuffle of i % n_expert for i < n_used (tests/test-backend-ops/main.cpp), so in the reference
  every token routes to experts 0-9: 10 experts x 512 rows, 15 MB of cache-resident weights. Our cell drew 10 of 512
  experts uniformly per token (~10 rows per expert, 0.8 GB of weights streamed per projection). With the reference's
  ids on our side: experts 0.553 / 0.702 / 0.612 at T 1 / 512 / 1024 (uniform: 0.557 / 1.041 / 0.801). The L1 cell now
  uses the reference's routing. Before finding this, 8 more down-kernel variants lost at 512 (uniform): register
  prefetch on the 16-row tile, 16x32 tiles on 4 / 8 simdgroups, BK 128, a blocked 64 x 16 tile with hardware
  fragment loads (scalar or 16-byte block stores; 12.2-12.7 ms down vs 7.2), an E2M1 lookup decode (constant table
  or a threadgroup byte table, +10 %). Counters of the uniform cell: ALU limiter 90 %, F32 60 %, buffer read 17 %.
  llama.cpp on uniform routing (its harness patched to draw the 10 ids from all 512 experts, a side build): up + down
  13.15 + 12.75 ms at 512 tokens, 17.57 + 16.96 at 1024: the reference's 5.9 ms per projection came from the
  cache-resident 10-expert workload. Lesson: check how a reference harness fills index inputs before comparing.
- 12-21: the second L1 reference, MLX quantized_matmul 8-bit (group 32, same shapes), exposed the Q8_0 decode GEMV:
  the default 8 simdgroups x 1 row (each simdgroup one 3072-byte row: 96 bytes per lane, latency-bound) ran 1.2-1.7x
  MLX's qmv_fast on every N <= 8192 shape (gdp_gate 33.6 vs 20.7 us, latent_up 41 vs 23). 4 simdgroups x 4 rows with
  the subnormal two-chain decode (4x4s) fixed all of them (gdp_gate 0.77, latent_up 0.95 -> after the rule 0.38 vs
  llama.cpp, gdp_out 0.67, latent_down 0.86); on the 12288 / 16896-row GEMVs 4x4s was +3 % so those keep 8x1s
  (f16.q8_gemv_small 4x4:8192). A separate-config in-process loop read the opposite on the 24-128-row cells with the
  GPU at a low clock (7.8 us vs 2.8 chained); the CHAIN 16 race with MLX as the anchor settled it (4x4s 0.88 vs 1.04).
  Prefill vs MLX is the open front: latent_down 1.05 / 1.02, gdp_gate 1.015 / 0.98, latent_up ~1.0.
- 12-21 00:20-01:00, Q8_0 prefill GEMM vs MLX (latent_down 512: ours 304 us vs 289; gdp_gate 584 vs 575; latent_up
  315 vs 310). Research (MLX qmm_t: 32x32 tiles, 4 simdgroups, naive loader, split K to ~512 threadgroups; llama.cpp
  mul_mm: 64x32, dequant into registers before the barrier, 8x8-blocked staging; metal-flash-attention on Apple8:
  48x48 blocks / 3x3 fragments per simdgroup, simdgroup_async_copy, ~86 % of peak on M1 Max; metal-benchmarks: 8x8
  MMA 17 (f16) vs 18 (f32) cycles, ALU saturates at 24 simdgroups per core). Diagnosis on the race cell:
  * the xctrace counters trace hung twice (10 s and 15 s windows; killed by the timeout) -> ablation instead;
  * ablation variants of lk_q80_gemm_skp_64x64 (latent_down / gdp_gate 512): no weight device loads -7 %, no barriers
    -3.5 %, no activation loads 0 %, half MMA fragments 0.0 % (identical); split-K reduce ~6 % of the op (dispatch
    times, serialized); 72 GPRs = 704 threads (22 simdgroups) per core: the MMA phase dominates at ~8.6 TFLOPS;
  * disassembly of the main loop: 64 simd_matrix_fmadd32 vs 48 threadgroup_load per 32-K step: A pairs one 32-bit
    load, B pairs two 16-bit loads ([BN][BK] staging puts the pair's two n columns a row apart).
  Lost: activations read straight from device into registers one step ahead (no A staging): +22 % (16 device
  half2 loads per thread per step); half fragments: 0 %; k-major staging with one k-half per simdgroup: worse than
  the plain thread order. Kept as candidate: k-major weight staging ([BK][BN], 16 scattered half stores per thread;
  32 loads per 64 MMAs): -1.5..-2 % (latent_down 1.051 -> 1.037, gdp_gate 1.014 -> 0.998, latent_up 1.017 -> 0.999).
  Small-N cells (N 24 / 72 / 128 at 512 / 1024: 1.0-1.13 vs MLX) do not move with slice caps 3 / 6 / 12 or target 2048.
- 12-21 01:30: the small-N cells (beta N 72, alpha N 24) could not beat MLX alone (1.07-1.14 at 512: each is two
  dispatches of a mostly-empty 32-wide tile grid); both read the same normalized input, so the model now runs one
  packed N = 96 projection (rows [beta | alpha], vLLM's in_proj_ba) and the recurrence's prepass reads it with a row
  stride: 69 us vs MLX's two 104 us at 512 rows. Fusing work the references split is the cheaper lever for
  latency-bound small GEMMs than any tile setting (slice caps 3-12 and split targets moved nothing).
- 12-21 01:23: the k-major + prefetch loop also wins on the unsplit 64 x 64 path (-3 %) although it costs the
  aligned kernel's occupancy class (71 vs 64 GPRs: 704 vs 832 threads per core): hiding the next step's device
  loads is worth more than 128 threads per core here.
- 12-21 01:37: the same packing for the DSA layers: k, v and the indexer k all project the attention input, and
  each only feeds a cache; one N = 640 projection + one fused write kernel (copy k, v; LayerNorm the indexer k with
  the old kernel's reduction order) replace 3 GEMMs + kv_write + layernorm + rows_write. The fused write is 0.09 of
  the reference's 3 SET_ROWS + NORM + MUL + ADD at 512 / 1024 tokens.
- 12-21 02:05: the in-loop Q8_0 dequant is not the bottleneck: our own dense f16 GEMM runs within 0-9 % of the Q8_0
  one at every MN5 shape, so hoisting the dequant out of the MMA loop (a separate dequant pass, then dense f16) loses
  1.03-1.17x. The paper behind the idea (arXiv 2612.03052) measured it against MLX's quantized matmul, whose loop is
  slower than ours. Also: this M2 Max has 30 GPU cores (~10.7 TFLOPS f16 peak), so the big Q8_0 cells already run at
  86-88 % of peak.
- 12-21 02:12: stream-K lost to split-K by 3-4 % at its best G. A G sweep doubles as an occupancy probe: time jumps
  when G exceeds the resident threadgroups (240 = 8 per core for the 128-thread 64 x 64 Q8_0 tile), so occupancy is
  not what the 71-GPR count suggested (5.5 per core). Split-K with 4-8 waves of short threadgroups keeps cores evenly
  busy through dynamic scheduling, and its partial traffic costs less than one static wave's imbalance.
- 12-21 02:32: per-shape split-K slice counts, measured (S 1-12, uneven slices allowed): -1..-10 % on 6 shapes.
  A whole-wave model (240 resident threadgroups) picked the right S only half the time; measuring each shape in
  randomized interleaved rounds was cheap (4 s per shape) and stable to 0.3 %. The first sweep's "current" arm read
  3 % slow by position alone (a control shape exposed it): always randomize arm order. One entry was left out
  because the model test's long case flipped a decode argmax with it; on this 512-expert sigmoid router any change in
  f32 summation order re-rolls routing, so a kernel-order change can trip the argmax gate without being wrong (each
  entry alone passed). Flagged for the user rather than loosening the gate.
- 12-21 02:36: a 128-row tile with only half the threads staging weights loses 14-18 %: at 71 GPRs the 256-thread
  group fits twice per core (512 threads) where the 128-thread tile fits 5 times (640), and the weight stage is now
  serial on half the threads. More rows per weight step only pays if the staging stays spread over every thread and
  the registers fit 3 groups per core.
- 12-21 02:48: decode GEMV lane occupancy: 16 values per lane per K step x 32 lanes x NSG simdgroups splitting K
  must not exceed K, or lanes idle: at K 768 the 4x4 shape used 48 of 128 lanes. 2 simdgroups per row group: -12 %
  on latent_up. Rule of thumb now in the guide details: NSG <= K / 512 for these GEMVs.
- 12-21 02:58: the prefetch + k-major loop is not universal: on 64x32 tiles (8 weights per thread) it is slower than
  the plain steel loop; its win on 64x64 came from fragment-pair loads that the narrow tile does not have. Per-shape
  routing to the plain 64x32 kernel gave -2 % on two cells. MLX's prefill numbers drift ~4 % over an hour (stable to
  0.2 % within minutes): compare against MLX in the same session window, not across records.
- 12-21 03:09: packing projections that share an input pays only when the packed N stays on the fast path: [qkv |
  beta | alpha | gate] at N 18528 (not a multiple of 64) ran 5-6 % slower than the three separate GEMMs; 32 zero rows
  (N 18560) made it 1 % faster than them and took the 1536-wide gate GEMM (MLX 1.00 / 0.96) off the loser list. The
  consumers read their columns through a row stride + column offset, so nothing is copied.
- 12-21 03:15: on the small-N Q8_0 cells the split-K reduce is only ~5 % (latent_down 512: 290 us GEMM + 15.5 us
  reduce); our split GEMM part alone runs at MLX's whole-call rate (8.33 vs 8.35 TF). Every tile / slice knob
  re-raced loses to the current table; the gap to 0.90 vs MLX (~9.3 TF on a 96-tile problem) needs a different kernel
  structure, not a knob.
- 12-21 03:28: counters of the Q8_0 split-K tile on latent_down 512 (the cell at parity with MLX): ALU limiter 83 %
  while running (F32 / MMA 76 %), threadgroup load / store limiters 4-5 %, buffer read 27 %, ~10 % of samples idle
  (dispatch boundaries + the reduce). Dequant is ~5 % of the ALU work (48 conversion / multiply ops per thread per K
  step against 1024 MMA lane-FMAs); the rest of the gap to the ~94 % reachable is barrier / latency slack at 8
  groups per core. Threadgroup-layout changes are therefore off the table for this tile.
- 12-21 03:37: activation epilogue fusion needs a cheap activation: precise::tanh on 32 accumulators per thread at
  the end of each 64x64 tile cost more (+1.3 %) than a separate memory-bound pass over the f16 output, while the
  one-exp form (tanh(y) = (1 - e) / (1 + e), e = exp(-2y), only y > 0 matters after the clamp) made the fused op
  1.2-1.7 % faster. In the split-K reduce any form is free (the reduce is memory-bound).
- 12-21 03:42: packing the DSA projections that share the attention input ([q | k | v | indexer k], N 4736) paid
  most at decode (-12 %: one GEMV launch instead of two, the small one latency-bound) and 1.6-2.7 % at prefill. Against
  MLX on the same packed matrix the ratio stays 0.92: packing is a real E2E win, not a lever on the MLX gate.
- 12-21 03:47: at decode a separate elementwise pass after a 17 us GEMV is ~11 % of the op: folding the activation
  into the GEMV's final store (one flag bit in the existing params) removed it. Separate-process T 1 timings of one
  cell are bimodal (17.4 vs 22.4 us on the same build): trust in-process randomized A/Bs for decode decisions.
- 12-21 03:56: a 5-minute full L1 run after ~5 h of near-continuous GPU work put the Mac at thermal pressure 1
  (moderate; GPU ~1000 MHz busy instead of ~1400): every bandwidth-bound cell read 1.3-1.4x slow against a reference
  exported in the nominal state. Ratios against a stored reference need the same machine state (record the
  pressure per row); interleaved races (ab_gpu_time vs MLX) are immune.
- 12-21 04:08: once heat-soaked, this Mac drifts again within ~1 minute of load even after the clock reads 1398 MHz
  at the start: chunking a record does not buy comparability against a stored reference. Decode-size cells (one
  ~6-12 us kernel repeated) stay bimodal across processes even with a 1 s warm-up: their ratio vs a stored reference
  carries a ~2x uncertainty band; judge decode kernels by in-process interleaved A/Bs only.

### 12-21 04:45 half dequant in the k-major Q8_0 tiles: neutral, dropped

The counters said ALU-bound (83 %, F32 76 %), so the dequant's float ops looked like a lever. Converting int8 to half
is exact and the half product rounds once, the same as the f32 product rounded to half, so the outputs stayed
bit-identical on all 6 shapes. Raced on the 7 MLX loser cells at 512 / 1024 in one interleaved recording: no gain
anywhere (latent_down 512 299.8 vs 299.8 us), noise up to +5 %. The F32 share is the MMA's f32 accumulate. 16 dequant
ops per thread per K step are small next to 64 MMAs. Lesson: on an ALU-bound MMA loop, count the MMA's own f32
work before blaming the dequant.

### 12-21 05:35 the Level 1 T 1 "losers" were the harness idling the GPU

The Level 1 table vs llama.cpp still had two T 1 losers that stayed put across 3 processes: idx_qb (N 512) 12.2 vs
7.8 us and latent_down (N 768) 10.7 vs 9.3. I first blamed the GEMV shape. With 64 serialized repeats per call, one
simdgroup x 8 / x 4 rows read 6.9-7.6 us against 12.2 for the model's 4x4s. That route went wrong twice:
- a plain 1x8 changed the summation order and re-rolled one route of the model test's short case (RMS gate);
- a bit-identical 1x4 / 1x8 replaying the 4x4s K split was bimodal (6.2-12.3 us), and with the tool's own 1 s / 2 s
  window every variant, the old one included, read ~12.2 us.
prof-lokinfer power settled it. In the 2 s window the GPU ran at 979 MHz (5 W), in short bursts at 1260. llama.cpp's
own export, run under the same monitor, held 1327 MHz and timed idx_qb at 7.41 us over 139264 back-to-back runs.
Our tool capped repeats at 64: ~0.4 ms of GPU work per call, then a sync and Python overhead. The GPU idled between
calls and the governor clocked it down. With ~4 ms per call (cap 1024), the unchanged 4x4s reads idx_qb 4.3-4.6 us
and latent_down 4.9-5.5. The 1-simdgroup variants read 6.2-8.8 there, so they lost and were dropped. The T 1 row
re-recorded with the fixed tool: idx_qb 0.577, latent_down 0.571, latent_up 0.376, every T 1 cell won except two
DRAM-bound ones whose rows were not re-recorded (the GPU was at ~910 MHz from heat by then, the flag still 0).
Lessons:
- A per-op timer must keep the GPU as busy as the reference does: compare duty cycles, not only the warm-up.
- Before changing a kernel for a loser that only one tool shows, measure the clock under that tool.
- Earlier "bimodal T 1 cells" were the same effect.

### 12-21 05:45 research pass: the MMA's measured ceiling vs the MLX gate on small-N Q8_0 prefill

Sources: metal-benchmarks (github.com/philipturner/metal-benchmarks), metal-flash-attention GEMM (Sources/FlashAttention/GEMM),
MLX steel mma.h / matmul.cpp / quantized.h, llama.cpp ggml-metal.metal kernel_mul_mm, the ThunderMittens post
(hazyresearch.stanford.edu/blog/2024-11-28-tk-mlx), tinygrad extra/gemm/metal_matmul.py, Marlin / arXiv 2211.10017.
- metal-benchmarks measures 102.5 f16 matrix FMAs per core-cycle on M1+ out of 128 ALUs: the simdgroup MMA ceiling is
  ~80 % of the paper peak (~8.6 of 10.7 TFLOPS here), on the F32 pipes (hence F32 76 % in our counters).
- MLX already runs latent_down 512 / 1024 and idx_qb 1024 at 77-78 % of the paper peak. 0.90 vs MLX there needs
  ~86 %, above the measured ceiling: no kernel change can close those three cells on this GPU. idx_qb 512 (MLX
  64 %), latent_up and gdp_out (MLX 72-76 %) still have room in principle (need 80-84 %).
- The ideas found were already in our code or already lost: integer-trick half dequant (our exact half dequant,
  -0.7 % lost), serpentine MMA order + scheduling fences (lk_mma.h), simdgroup async copy (our f16 async-copy GEMM
  lost 12-31 %), 2 simdgroups per 64x64 tile (the half-threads staging trade lost 14-18 %). Left untried: 48-wide
  tiles (MFA's occupancy rule) on the k-major Q8_0 loop, for the cells that still have room.

### 12-21 07:08 - 07:18 goal #1 (beat every cell) reached: latent_down / idx_qb were serialized, not slow
- Docs re-read first (user). Lesson: the two levers planned for the 512-row Q8_0 tail, a hybrid row split (direct
  tiles + split-K tail) and the last-arriving-slice fused reduce, had BOTH been raced and lost on Qwen3.8 q8_0 k 512
  (qwen38 diary 12-18 03:20 and 05:55). The hybrid was rebuilt here anyway (lk_q80_gemm_hy_64x64, correct) and lost
  again on latent_down 512 (1.006-1.080 vs 0.992): deleted. Before building a lever, grep the other diaries of the
  same kernel family for it.
- The same diary had the real lever: count the gap outside the loop. gpu_counts() around one call of the L1 cell (16
  independent repeats on one x, since N < K cannot chain): 32 dispatches, 31 barriers. Every split-K call is GEMM +
  reduce on the process-wide partial buffer, so its scratch stays busy and the hazard tracker orders the next call
  behind it; MLX's 16 quantized_matmuls run concurrently and fill each other's last wave.
- One wide tune (3 arms x latent_down / idx_qb x 512 / 1024, both arm orders, ab_gpu_time ARMS): f16.q8_overlap +
  f16.q8_splitk_direct 768:512 won every cell vs MLX: latent_down 512 1.039 / 0.982 -> 0.923 / 0.928, 1024 0.919 /
  0.924 -> 0.866 / 0.841, idx_qb 512 0.897 / 0.901 -> 0.767 / 0.766, 1024 0.962 / 0.956 -> 0.872 / 0.872 (the 64x64
  direct tile arm in between). ci95 entirely below the current arm, 100 % pair wins.
- But vs llama.cpp (its repeats are serialized, one graph node: nothing to overlap) the direct path is slower than
  the split: latent_down 512 0.878 -> 0.972, idx_qb 512 0.829 -> 0.915, idx_qb 1024 0.820 -> 0.902 (latent_down 1024
  0.990 -> 0.947 better). Per cell (max of the two): better everywhere except idx_qb 512 (0.896 -> 0.915), which keeps
  its 9 K slices: q8SkSlices now lets an explicit f16.q80_sk_s entry win over f16.q8_splitk_direct (test variant added).
- Recorded: latent_down 512 0.924 MLX / 0.972 llama.cpp, 1024 0.910 / 0.947; idx_qb 1024 0.913 / 0.902. Summary:
  #1 64 / 64, #2 59 / 64, #3 50 / 64.
- Level 2 watch: in the model latent_down runs beside the shared-expert chain (real siblings); idx_qb 1024 only beside
  the small f32 indexer projection, so its serialized number (llama.cpp side) is the realistic one there.
- Next lever for the llama.cpp-bound latent_down 512 (and the other N < K split cells, dsa_o|shexp_down, dense_down):
  split-K that does not serialize siblings: per-op private partials, so the next call's GEMM runs beside this call's
  reduce (one barrier per call instead of two) while a lone call keeps the split's fill.

### 12-21 07:19 - 07:27 goal #2 misses: three closed by measurement and one tile; two left
- latent_up 512 (N 3072, K 768, 384 64x64 tiles = 1.6 waves on 240 slots): the per-shape 64x32 unsplit tile
  (f16.q8_t64x32) 300.4 -> 291.8 us in both arm orders, 0.971 -> 0.942 vs MLX (llama.cpp 0.715).
- router 1024 0.969 was a warm row (recorded at thermal pressure 1): 0.887 at pressure 0 (512: 0.838).
- gdp_out T 1 0.976: GEMV arms (gemv_short 2x4 / 2x8 / 2x2 / 4x2 / 1x8 on K 1536) raced at CHAIN 16 were noise: MLX
  read 26-43 us between blocks of the same arm sequence, ci95 > 10 %. At CHAIN 48 (the Qwen3.8 decode standard) MLX
  reads 23-26 us and ours 18-19: 0.74 in both orders, the arms within noise (current kept). All 10 T 1 MLX cells
  re-recorded at CHAIN 48 (no per-cell method switch): 0.42-0.88.
- Research agent (llama.cpp master mul_mm.metal + ggml-metal-ops.cpp, MLX quantized.cpp / quantized.h): at M 512, N
  768, K 3072 neither splits K (llama.cpp 64 x 32 tile, 192 TGs; MLX qmm 32 x 32, 384 TGs, qmm_splitk only below 256
  tiles). Ranked ideas: register-direct loads without threadgroup memory (lost here 12-02: 1.38-1.93x), 32x32 / 64x32
  unsplit (lost on Qwen3.8 1.12-1.14), BK 64 double buffering (lost -11 %), half dequant (neutral), float atomics
  (non-deterministic), stream-K (lost). Nothing new for latent_down 512 vs llama.cpp (0.972; ours 328.5 us direct,
  296.7 us with the split that the overlap rule turned off).
- Left at #2: latent_down 512 (llama.cpp 0.972) and lm_head T 1 (0.968: ~397 GB/s, above the docs' measured
  364-375 GB/s pure-read figure; 0.95 needs ~405 GB/s, 99 % of the 409.6 GB/s bus).

### 12-21 07:28 - 08:00 goal #3 (large dependent Q8_0 GEMMs vs MLX): counters, tall tiles, paired staging
- Counters of the exact race cells (ab_gpu_time SAVE_LKM -> prof-lokinfer trace -t gpu-counters --time-limit 2s; MLX
  via ext:mlx_matmul:M:N:K:8 with LOKINFER_MLX_PYTHON set to the repo venv -- unset, the ext target fails silently):
  | cell | engine / kernel | ALU limiter | F32 util | occupancy |
  |---|---|---|---|---|
  | gdp_out 1024 | ours lk_q80_gemm_64x32x32_2x2 | 91.7 | 83.5 | 25.5 |
  | gdp_out 1024 | MLX affine_qmm_t bm32 bn32 | 91.4 | 77.3 | 33.3 |
  | shexp_up 512 | ours skpt 64x64 + reduce | 88.7 | 82.6 | - |
  | shexp_up 512 | MLX | 91.6 | 77.9 | 33.1 |
  | dsa_q|k|v|idx_k 512 | ours | 90.0 | 83.8 | - |
  | dsa_q|k|v|idx_k 512 | MLX | - | 78.5 | - |
  Both ALU-saturated; ours already spends ~6 more points on math. The ~5-7 non-math points of ours are the B loader
  (dequant + 16 scattered 16-bit threadgroup stores per thread per K step in lk_q80_pt_loop) and addressing.
- Tall tiles (f16.q8_tile_big 128x64 / 128x32, the older loader, no split, no 64x32 rule): lose everywhere by our own
  times (gdp_out 512 575 -> 606 / 630 us, shexp_up 512 1472 -> 1708 / 1679, dsa 512 1677 -> 1843 / 1894); dense_up 1024
  128x64 9445 -> 9406 (noise). Apple's MPP guide: larger tiles amortize per-tile operand work but cost occupancy and
  dimension quantization on small shapes (developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf).
  Nothing kept.
- `prof-lokinfer lines` fails on the 64x32 Q8_0 kernel (air-tt): the function-constant limitation of the Qwen3.8 diary.
- New variant lk_q80_pt2_loop (f16.q80_pt2): a thread stages 2 adjacent weight rows x 8 K values and writes each
  (n, n + 1) pair as one 32-bit threadgroup store (8 stores per K step instead of 16); same half(d * float(q)) values.
  Kernels lk_q80_gemm_pt2_64x64 / lk_q80_gemm_skpt2_64x64 next to the old ones; q80 tests 1568 passed.
- pt2 raced (arms current vs pt2 [vs pt2 without the 64x32 rule], every dependent #3 cell at 512 / 1024):
  v1 (pr = t % 32: 8-byte reads from 32 rows per simdgroup) +6..+12 % (gdp_out 512 575 -> 614 us, shexp_up 1024 3129
  -> 3427); v2 (4 lanes per row pair along K, rows padded to 66 halves: conflict-free banks) +0..+4 % (gdp_out 512 575
  -> 582, shexp_up 512 1469 -> 1486, 1024 3055 -> 3177, dsa 512 1680 -> 1699, latent_up 512 equal). Halving the
  threadgroup stores does not pay for the second device load + scale per thread: the stores are not the binding cost.
  Deleted (code reverted). Three local tries without a win -> research pass (Marlin-style register-direct B).
- Register-direct B, priced before building (lk_mma.h: a lane owns B fragment elements (k = c.y, n = sn + 16 j + {0, 1}),
  both simdgroup rows of the 2x2 tile read the same B fragments). Per lane per 32-deep K step: today 16 weights
  dequantized (~48 ops) + 16 threadgroup stores + 16 fragment loads = ~80; direct: 32 weights (each B value dequantized
  by both simdgroup rows) = ~96 ops on the float path, ~64 on an int8 -> half path, + 2-4 device loads. At best ~15 %
  fewer loader instructions = ~1 % of the issue (the loader is ~6 of 91 ALU points), at twice the device reads of B.
  The scale after the MMA (K step = one Q8_0 block) trades the multiplies for as many per-element fixups + 32 more
  accumulator registers. Ceiling of the idea ~+1 %: not built unless the research finds a cheaper ownership.
- Research (agent; MLX steel mma.h BaseMMAFrag::get_coord, metal-flash-attention GEMMHeaders.swift morton_order,
  llama.cpp kernels/mul_mv_mma.metal): 8x8 fragment lane L holds (row, col), (row, col + 1) with row = ((L / 4) & 4) +
  ((L / 2) % 4), col = ((L / 4) & 2) * 2 + (L % 2) * 2. Best idea: a 1 x 4 simdgroup layout (each simdgroup 64 x 16,
  no B fragment shared) + weights repacked fragment-major at load so each lane reads its B fragments with one 16-byte
  load: removes every B threadgroup store / load. Parked: the repack changes the weight layout every Q8_0 kernel reads
  (decode GEMVs, split-K, few-row) or needs a second copy (not allowed), for an estimated 0-5 %; the paired-store
  attempt (half the stores) came out -0..-4 %. llama.cpp's mul_mv_mma (2-16 rows) avoids the repack by permuting K
  inside each 32-block for both operands -- only cheap when A is read straight from device memory (few rows).
- Re-thought: the hybrid (DP + split-K tail) deleted at 07:10 had only been raced on latent_down 512, a 96-tile grid
  where a tail split cannot help (Qwen3.8's loss was also a small grid). Its target is a grid of a few waves: gdp_out
  1024 = 768 64x64 tiles; the same loop runs at 89 % of peak at 4096 rows vs 83 % at 1024. Rebuilt
  (lk_q80_gemm_hy_64x64, f16.q80_hy "MxNxK:F:S"), tests vs float64 for plain / residual / relu2c at F 0..15 (the f16
  weights half(d * q) in the reference, test_q80_gpu.py's accumulation bound).
- Hybrid raced (wide tune, 4 F:S arms per cell, then current-vs-candidate in both orders): kept gdp_out 512 5:3
  (574.7 -> 555.9 us, 0.944 -> 0.915) and 1024 12:2 (1089.6 -> 1080.2, replacing the 64x32 tiles; 14:3 1083). No gain:
  latent_up 1024, shexp_up 512 / 1024, dsa 512; dense_up 512 order-dependent. Lesson: in the wide tune the later arms
  of a recording read slower on BOTH engines (MLX dsa 512 1817 -> 2006 us within one recording); the per-pair ratio
  mostly survives that but not always (dense_up 512: whichever arm ran second read worse) -> confirm every candidate
  with a 2-arm race in both orders before keeping it.
- Recorded: gdp_out 512 0.913 / 1024 0.920 vs MLX. #3 52 -> 51 because gdp_out 512's 02:01 MLX row (668.8 us) was an
  outlier: eight runs today read 608-609 us.
- 08:32 swizzled 64x64 pt tiles (f16.q80_pt_swz 1-3, built and raced on gdp_qkv 512, dsa 1024, shexp_up 1024, both
  orders): no effect (first arm of each order identical: 6335 / 6332, 3276 / 3274, 2904 / 2903 us); the weights fit the
  48 MB system cache. Deleted. The arms after the second drifted on both engines (MLX more): see the details doc.

### 12-21 08:37 - B path ceiling (ablation) and shuffle-paired staging
- Ablation (throwaway, not committed): lk_q80_pt_loop staged the weights at the first K step only and skipped every later
  weight load / dequant / threadgroup store (wrong results, timing only). shexp_up 1024 2904 -> 2699 us (0.925 -> 0.860
  vs MLX), gdp_qkv 512 6335 -> 5896 (0.910 -> 0.848), dsa 1024 3276 -> 3042 (0.915 -> 0.850): the whole weight path
  costs ~7 %; any loader redesign wins a fraction of that. Register-direct B (1 x 4 layout) keeps the dequant and
  doubles the A fragment loads per simdgroup (64 rows each), so it saves ~0 issue slots net: not built.
- Next try (int4 KV-cache paper arXiv 2605.05699 pairs neighbours with a shuffle-xor before storing): lanes l and l ^ 2
  hold weight rows n, n + 1 for the same 16 K; one simd_shuffle_xor per 4 K swaps the halves each lane does not keep, so
  the even-row lane writes the (n, n + 1) pairs of the even K and the odd-row lane those of the odd K as 8 32-bit stores
  (was 16 16-bit); unlike pt2 no second device load or scale. Variants lk_q80_gemm_pt_64x64_shf (f16.q80_pt 2) and
  lk_q80_gemm_skpt_64x64_shf (f16.q80_sk_pf 3).
- Raced (2 arms, first order complete, second order started): shuffle-paired staging LOST +3..+3.5 % by our own times
  (gdp_qkv 512 6334 -> 6548 / 6814 us, dsa 1024 3276 -> 3385, shexp_up 1024 2904 -> 3000, shexp_up 512 1469 -> 1517;
  gdp_out 1024 runs the hybrid, unchanged). The shuffle + selects cost more than the 8 saved 16-bit stores: with pt2
  (paired stores via a second load) this is the second proof that the threadgroup stores are not the binding part of
  the ~7 % weight path; the dequant arithmetic is. Deleted. Swizzle + shuffle = 2 local tries since the hybrid ->
  research pass before the next one.
- Research pass (agent, 08:52; read MFA GEMMDescriptor.swift / GEMMHeaders.swift, MFA issue #29, metal-benchmarks,
  MLX steel gemm.h / mma.h + PR 5057, llama.cpp mul_mm.metal + PR 16634): ranked untried levers: (1) per-shape tile
  widths (64x48 / 48x64 / 48x48, MFA's Apple7/8 default 48x48x32) to fill the last wave -- but gdp_qkv 512 (2320
  tiles, >= 95 % wave fill) sits at the same 0.911 as the low-fill cells, so the wave is not the 83 vs 89 % gap;
  (2) A-only simdgroup async copy from one simdgroup (0-3 %; a gist report: ALU 61 vs 91 % with async copy);
  (3) shapes / strides as function constants (MFA: dynamic shapes "a non-negligible regression"; 1-3 %); (4)
  serpentine MMA order + simdgroup_barrier fences (already in lk_mma.h BlockMMA::mma); (5) an execution-only
  (mem_none) WAR barrier at the top of the K step, as MLX steel gemm.h (0-1.5 %); (6) dequantize-then-f16-GEMM at
  >= 512 rows (MLX PR 5057: qmm 4-20 % slower than dequant + GEMM on M2 Pro; ours already beats qmm; <= 3 %).
  Ruled out: half accumulators (metal-benchmarks: f16 102.5 vs f32 101.7 matrix FFMA per core-cycle), the NAX /
  Metal4 tensor paths (M5-class only), ping-pong buffers (3 threadgroups per core < the ~24 simdgroups ALU peak).
- latent_up 1024 MLX counters (ext:mlx_matmul:1024:3072:768:8): ALU 91.4 %, F32 74.5 % -- the same picture as the
  K 3072 cells (ours 0.925). Gotcha: ab_gpu_time SAVE_LKM appends ".lkm" itself (SAVE_LKM=x writes x.lkm / x.npz).
- (5) built as lk_q80_gemm_pt_64x64_nb / skpt_64x64_nb (f16.q80_pt 2 / f16.q80_sk_pf 3); q80 tests 1538 passed;
  raced 2 arms both orders.
- (5) raced 08:56-08:59: no effect -- the first arm of each order is identical (gdp_qkv 512 6333.5 / 6334.6 us, dsa 1024
  3273.7 / 3276.6, shexp_up 1024 2903.0 / 2903.1, 512 1472.3 / 1472.3; gdp_out 1024 runs the hybrid). Deleted. The
  second arm of every pair read 1-5 % slower on both engines (the drift again).

### 12-21 09:00 - occupancy: 32-bit offsets bring the Q8_0 pt tiles from 5 to 6 per core
- Lead (research above: metal-benchmarks, the ALU saturates at ~24 simdgroups per core): prof-lokinfer metal regs gave
  lk_q80_gemm_pt_64x64 71 GPRs / skpt 72 / hy 73 -> 704 / 704 / 640 threads per core = 5 (hy 5) resident 128-thread
  tiles = 20 simdgroups. The register table steps at 68 GPRs -> 768 threads (6 tiles, 24 simdgroups).
- lk_q80_pt_loop_ln: the same staging with 32-bit element offsets from the uniform kernel-argument bases (A + ao,
  q + qo, sc[qo >> 5] since cj < 32 and K % 32 == 0; the tile's row offset folded into ao) instead of the loaders'
  per-thread 64-bit pointers, scale held as half. Kernels: pt 71 -> 67 GPRs (768 threads), skpt 72 -> 68 (768; also
  32-bit output offset + store_result on its always-whole tiles), hy 73 -> 69 (704; same changes; the epilogue is not
  its peak). Options f16.q80_pt 2 / f16.q80_sk_pf 3; the hybrid switched outright. Tests 1630 passed.
- First race (2 arms, both orders, pt 67 / skpt still 69): gdp_qkv 512 6334 -> 6088 us (-3.9 %), dsa 1024 3275 -> 3144
  (-4.0 %), shexp_up 1024 2904 -> 2789 (-4.0 %), shexp_up 512 (skpt at 69 then) 1473 -> 1445 (-1.9 %).
- Full confirm race (09:12-09:17, 2 arms both orders, skpt at 68 / hy at 69): gdp_qkv 512 6333 -> 6080 us, dsa 512
  1677 -> 1613, 1024 3273 -> 3140, shexp_up 512 1473 -> 1414 (skpt at 68 now -4 %), 1024 2903 -> 2786, gdp_out 512
  (hybrid) 556 -> 541, 1024 1080 -> 1057. MN5 options: f16.q80_pt 2, f16.q80_sk_pf 3. Re-recorded (09:18-09:24) every
  prefill MLX cell and the Q8_0 llama.cpp cells: L1 #1 64, #2 61, #3 58 / 64 (was 51). latent_down 1024 recorded
  0.997 vs llama.cpp on an unchanged path: the harness reads it 585-649 us across processes (B=1 / B=4 calls per
  sync both drift), 512 steady -> noise, not this change. Left: latent_down 512 / 1024, latent_up 512 / 1024, idx_qb
  1024 (all the 64x32 tile), lm_head T 1.

### 12-21 09:27 - the same register cut on the 64x32 tile (f16.q80_pt32)
- Search (Apple tech talk on dynamic caching: before the Apple9 family a simdgroup cannot start until it allocated
  its registers from the register file -> on M2 GPRs set residency directly).
- lk_q80_pt_loop_ln generalized to BN 64 / 32 (BN 32: a thread stages 8 weight bytes of one row, A mapping kept);
  new lk_q80_gemm_pt_64x32_ln (half out + residual + relu2c), used wherever the aligned 64x32 tile ran
  (f16.q8_tile_small 64x32 / f16.q8_t64x32). 45 GPRs (1024 threads per core). Tests 1598 passed (2 new variants).
- Raced, both orders: vs MLX latent_up 512 291.6 -> 284.9 us, 1024 551.0 -> 538.5, latent_down 512 267.3 -> 260.4;
  latent_down 1024 / idx_qb unchanged (they run the 64x64 tiles at 1024 rows). The llama.cpp harness swung +-10 %
  between processes on unchanged code (latent_up 512 295 / 333 us), so it got an ARMS mode (env ARMS: arms compiled
  in one process, measured in alternating blocks, never recorded): latent_down 512 328.5 -> 313.6 (0.972 -> 0.929),
  latent_up -2.5 %; within a process both arms agree to 0.1 % even where processes differ (latent_down 1024 585 vs
  625 us in two processes) -> the spread is per process (placement), not per run.
- Lost: latent_down / idx_qb 1024 on the 64x32 lean tiles (f16.q8_t64x32 + 1024x768x3072, 1024x512x3072): +1.5..3 %
  in both harnesses, both orders (the 192 / 128 64x64 tiles still beat 384 / 256 narrower ones).
- Recorded (09:40): L1 #1 64, #2 63, #3 58 / 64. Left: lm_head T 1 0.968 (#2), latent_down 512 0.929 / 1024 0.900
  (llama.cpp), latent_up 512 / 1024 0.921 / 0.904 (MLX), idx_qb 1024 0.917 (llama.cpp).
- Not built further: (a) a split-K partials ring (per-call regions of a dedicated buffer, a forced barrier on wrap) so
  independent split calls could declare the arena scratch idle: each split call still barriers before its reduce, so
  a sibling's GEMM overlaps only the previous reduce (est. latent_down 512 ~280 us vs direct 260 on the MLX cell);
  (b) the 64x64 lean tile without the A register prefetch: 67 -> 65 GPRs only (the peak is the MMA phase:
  accumulators + fragments), still 768 threads -> no occupancy step, reverted unraced. latent_up on 64x64 lean tiles
  instead of 64x32: +1 % (both orders), 64x32 kept.
- Research pass 2 (agent 09:50; WWDC22 10159 "threadgroups are uniformly distributed to the GPU cores", Rosenzweig's
  AGX notes, Colfax persistent-kernel / Stream-K tutorial, CUTLASS sliced-K): per-core imbalance of the few-wave cells
  (192 tiles = 6.4 per core, worst 7; 128 = 4.27, worst 5); levers: measure the dispatch quantum, 64x32 at 9 tiles per
  core for N 512, a persistent K-768 kernel overlapping the next tile's prologue, a 2-contributor Stream-K tail,
  largest-first mixed tiles. In-threadgroup (sliced) split-K rejected by arithmetic (second wave).
- Measured instead of guessed: compute occupancy (gpu-counters) dsa 1024 21.8 % at 71 GPRs -> 23.8 % at 67 (F32 84.8
  -> 88.4 %, ALU 90.5 -> 94.1); the 64x32 lean tile (45 GPRs, 8 tiles by registers) reads 23.5 % = ~24 simdgroups:
  capped by threadgroup memory too (7.7 KB per tile), at the ALU's saturation point. Per-tile fixed cost of the 64x32
  tile: t(K 1536) 560.3 us vs t(K 768) 285.0 at 512 x 3072 -> ~9.7 us (3.4 %) -> a persistent kernel recovers <= 3 %
  and both K read 0.92 vs MLX: the gap is the 64x32 tile's efficiency at N 3072, not its prologue.
- Hybrid on latent_up 512 (now that the hybrid runs the lean tiles): 5:3 284.9 -> 281.5 us (0.920 -> 0.909), residual
  variant 297.2 -> 293.1, both orders; 6:2 / 4:2 lost, 5:4 a tie; 1024 no F:S won. Added to MN5_HY; recorded 0.909.
- Hybrid on latent_down 1024 (192 lean tiles vs 180 slots), both harnesses in one process each, both orders: serialized
  15:2 +1.7 %, 15:3 +5 %, 14:2 -1.3 %; on the MLX cell (independent repeats) every F:S +13..20 % (the partials
  serialize the siblings). Not kept: the 12-tile spill is not where the serialized time goes.
- Lost / no effect (10:12-10:21): the 64x32 lean tile with 4-half weight-row padding (7.4 instead of 7.7 KB per tile,
  to fit 8 tiles under a ~60 KB budget): identical times both orders -> threadgroup memory is not the binding limit
  either; a persistent 64x32 kernel (G threadgroups walking tile = tid + i G, G 210 / 240 / 480): latent_up 1024 538
  -> 573..775 us, latent_down 512 260 -> 323..338 (static tile walking loses the hardware's dynamic balance; per-tile
  launch cost is not measurable). Both deleted.
- Lost (10:21-10:27): a lean 64x48 tile (research lever 1, MFA's 48-wide default; 96 threads stage the 48 weight rows,
  the 4th simdgroup A only; 2x2 simdgroups of 32 x 24 = 3 fragments wide; 67 GPRs = 6 per core; 57 new test cases
  passed): latent_up 1024 538 -> 573 us, latent_down 512 260 -> 277, latent_up 512 (vs its hybrid) 282 -> 310, both
  orders. Deleted. Tile-shape levers on these cells are exhausted: 64x32 / 64x48 / 64x64 / 128-row, hybrid, split,
  persistent all measured.
- The llama.cpp harness's per-process spread explained (10:27-10:29): one process, the same latent_down 1024 call on
  8 fresh weight / input copies, under prof-lokinfer power: 585.4 x3, then 591, 624, 629, 634, 639 us as sustained
  load continued (run average 1342 MHz, max 1398, GPU 34 W). Not buffer placement: the clock sags after ~10 s of
  continuous load, so a cell's reading depends on what ran before it in the process. The reference was measured at
  ~1330 MHz (test-backend-ops ~1 s per op back to back), so the sequential (warm) recording stays the fair one;
  interleaved races (ARMS) cancel the sag for A / B decisions.
- Lost (10:30-10:34): sliced-K 64x64 tile (CUTLASS "sliced K - reduction across warps": 8 simdgroups, K halves with their
  own staging in one 19.4 KB array, the second half's accumulators added through threadgroup memory; 57 test cases
  passed) on latent_down / idx_qb 1024: serialized 585 -> 684 / 420 -> 495 us, MLX cells 501 -> 609..614 / 337 -> 409,
  both orders. 78 GPRs = 640 threads = 2.5 tiles of 256 per core: fewer resident simdgroups than the 4.3 plain tiles it
  replaced. Deleted.
- latent_down 512 serialized time vs N (same M 512, K 3072, one process): N 768 313.5 us, 1536 618.3, 3072 1201.9 --
  linear, no per-call floor (launch / drain) to remove; ~7.7-8.0 TFLOPS = the 64x32-class tile's own efficiency (~75 %
  of peak vs ~88 % for the lean 64x64). Next: research pass 3 on narrow-tile MMA efficiency.
- Research pass 3 (agent 10:35-10:39; llama.cpp mul_mm.metal at 53e4a1a, MLX quantized.h / steel mma.h / matmul.cpp,
  MFA GEMMDescriptor / GEMMHeaders): every reference runs the same or a smaller per-simdgroup tile (llama.cpp
  kernel_mul_mm = 64 weight rows x 32 tokens, 2x2 of 32x16, no register prefetch); 2x2 already has the fewest fragment
  loads per MMA at 32x16. Levers: weights on the 32 side (ours already), 8x8-block-contiguous threadgroup layout,
  A-only async copy, fragment prefetch / no scheduling fences, serpentine (ours already).
- Lost (10:39-10:44): fence-free MMA on the lean tiles (mma_rows: no simdgroup_barrier between the fragment loads and the
  MMAs; same 1844 / 1010 instructions): dsa 1024 3141 -> 3227 us, shexp_up 1024 2787 -> 2862, latent_up 1024 538 ->
  556, latent_down 512 260 -> 270, both orders (+3 %). The fences help here (the grouped experts' mma_rows gain does
  not transfer). Deleted.
- Hybrid register peak (10:44-10:50): lk_q80_gemm_hy_64x64 runs at 69 GPRs (704 threads per core) while the lean tiles
  sit at 67-68 (768). Removing the float-partials tail branch gives 67, so the two branches' live ranges add up;
  recomputing the partials offset after the K loop does not help (69). Split into two kernels dispatched back to back
  with no barrier (outputs disjoint: half rows < 64 F vs the partials buffer; the reduce keeps its barrier):
  lk_q80_gemm_hy_full_64x64 67 GPRs, lk_q80_gemm_hy_tail_64x64 on a (tiles_n, tail rows, S) grid 67 (69 with the
  flat-index divisions). Option f16.q80_hy2 1; Metal runs barrier-free dispatches of one encoder concurrently, so the
  tail tiles still fill the full tiles' last wave.
- Won (10:50-10:59): f16.q80_hy2 on every hybrid cell, both orders, both harnesses: gdp_out 512 / 1024 vs MLX 0.889 /
  0.900 -> 0.876 / 0.880, latent_up 512 0.909 -> 0.894. With the tiles at 768 threads the latent_up 1024 hybrid
  (1024x3072x768:14:3, it lost on the 69-GPR kernel) now wins too: 0.904 -> 0.882. L1 #3 58 -> 60 / 64. Lesson: a
  kernel with two disjoint roles pays the register peak of both; two barrier-free dispatches cost nothing here.
  Left #3: latent_down 512 / 1024, idx_qb 1024 (llama.cpp, serialized). Next lever to research: device-direct A loads.
- Lost (10:59-11:10), every one both orders on both harnesses: the hybrid on latent_down 1024 even at 67 GPRs (MLX cell
  0.87 -> 0.98..1.07: the chained calls serialize on the shared partials buffer); f16.q80_mix, the "full waves + tail
  as smaller tiles" schedule (cuDNN's tail method, cuBLAS's narrower tiles) as two barrier-free GEMMs on latent_down
  1024 (serialized <= 0.6 %, MLX cell +1.5..3.5 %); idx_qb 1024 K splits 2 / 4 (serialized 0.871 / 0.818, MLX cell
  1.083 / 1.012) and 64x32 tiles. The remaining #3 cells sit where the two harnesses disagree (overlapped chains want
  direct tiles, serialized calls want split K); a schedule that wins both has to cost nothing when overlapped. idx_qb
  1024 reads 0.877 in-process today (recorded 0.917 late in a full run, hot clock).
- Lost (11:10-11:15): A fragments straight from device memory on the 64x32 tile (the staging-free GEMM advice is for
  the newer tensor path; here each lane's half2 loads stride K * 2 bytes = 6 KB between rows): latent_down 512 +21..27
  % on both harnesses, both orders. Threadgroup staging of the activations stays on this GPU.
- Measurement (11:15-11:43): the llama.cpp column was a one-time export, and the M2 Max clock sags under sustained
  load, so where a cell sat in a run moved its ratio by up to ~15 % (full sequential record: gdp_out 512 ours 619 us vs
  533 in isolation; latent_down 512 0.929 -> 0.973). The stored reference was itself off both ways when re-timed
  (latent_down 512 337.9 -> 344.6 us, gdp_out 512 692 -> 656). New: LIVE_REF=1 re-times the cell's own exported ops
  with test-backend-ops right next to ours, alternating (medians of 3), and every row waits for nominal thermal
  pressure (pressure-2 rows read lm_head 1.065, dense_up 1024 1.058 even live); the summary counts nominal rows only.
- lm_head T1 (12:00-12:37): a live row read 1.269. Cause: the GPU clock cap after ~3 s of continuous load (ours 977 MHz
  busy vs llama.cpp 1389 MHz in its ~1 s window); equal windows give ours 2144.5 vs 2238.9 us = 0.958, ~399 GB/s of 855
  MB (the M2 Max's 400 GB/s). Other GEMV shapes (R rows per threadgroup, llama.cpp's 4 simdgroups x 2 rows layout
  included) all read 2150-2230 us at full clock. Below 0.95 needs fewer bytes read (a packed weight format): a user
  decision, open.
- 12:37-12:45: lm_head T1 at 0.958 is an exception for #2 / #3 (user): it reads 855.6 MB at ~399 GB/s while a pure
  streaming read peaks at 365 GB/s on this Mac (prof-lokinfer peaks), so 0.95 would need > 402 GB/s. dense_down T1
  (K 12288): 8 simdgroups x 1 row beats the small-N 4x4 shape by ~2 % (f16.q8_gemv_long 8x1:8192): 0.909 -> 0.895.
- Won (12:45-12:57): concurrency-aware split-K (f16.q80_sk_serial). The two harnesses disagreed because they run the
  same GEMM in two situations: alone (serialized: a split fills the GPU) or beside independent calls (overlapped: direct
  tiles fill each other's last wave). The runtime already knows which: the hazard tracker's barrier decision for the
  dispatch. latent_down 512 now splits in 5 only after a barrier: serialized 0.926 -> 0.848, overlapped unchanged.
  The shared partials stay safe without scratch ordering: a split always starts right after a full drain.
  L1 now #1 64 / 64, #2 64 / 64, #3 64 / 64 with lm_head T1 the one exception (DRAM-bound). To verify at L2: the
  model's latent_down follows its producer (barrier), so it splits there; it must not slow the shared-expert chain.

## Level 2 (MN5.14): forward pass on the 8-block file vs llama.cpp

- 13:05: the truncated mode loads only the first 8 blocks (Mn5(n_blocks=8)) and sizes the expert pool to hold every
  expert of the kept MoE blocks (4 x 512 = 2048 slots, 6.85 GB), filled once by preload_experts(): the forward pass is
  timed without a single SSD read (asserted: misses == 0), as llama.cpp runs the file fully on the GPU (-ngl 99).
- Correctness first: llama-server greedy on the 8-block file (48 tokens after a 300-token chat prompt), ours
  teacher-forced on the same ids: 47 / 48 argmax agree; the one miss is a near tie (our logit gap 0.001). A truncated
  model has more near ties than the full one (its distribution is flatter), so the check takes a gap threshold, not
  exact equality.
- 13:20 first balanced record (ours / llama.cpp / llama.cpp / ours, 6 s warm windows on both): prefill 0.55-0.62 (the
  L1 kernel margins plus llama.cpp's slower MoE path at 512 experts), decode C=128 0.873 but C=1024 1.028 and C=4000
  1.006 (ours 8.3 then 11.4 ms in the second pass).
- Why decode was thin: lokinfer.prof.overhead (command-buffer GPU span vs host window) showed 9 buffers per token and
  1.4 ms of a 7.45 ms token with the GPU idle: the streaming design reads each MoE block's router ids on the host
  (slot lookup, SSD reads) before the block's experts run, so each of the 4 MoE blocks costs a GPU -> host -> GPU round
  trip (~150 us each way: completion wake, Python, encode). llama.cpp runs one graph per token.
- Fix (model only, the runtime and allocator untouched): resident mode. When every expert fits (the 8-block file; a
  full model on a bigger Mac), each MoE block gets its own [512, slot] pool in the expert file's order, read once, so
  slot = expert id and the router's ids index the pool on the GPU; the whole forward pass becomes ONE graph: 1 command
  buffer, no gaps, idle 0.6 ms (the encode of 130 dispatches before the GPU starts), decode 7.45 -> 6.9 ms. Same
  correctness check result. gpu.early_commit 2 / 16 / 32 start the GPU sooner but it then waits on the encoder: no gain.
- Open for L3 (streaming): the same round trips remain there (40 blocks: ~25 MoE blocks per token); hiding them needs
  the slot lookup on the GPU too (a device-side expert -> slot table, the host only fixing misses).

## Level 3 (MN5.15): full model, experts from the SSD, vs llama.cpp's MoE cache

- The reference setup matters more than any kernel: llama.cpp's -cmoe alone (experts in host memory) places the
  experts in the CPU repack buffer type, which the MoE cache cannot read back, so the cache disables itself and the CPU
  computes every expert (166-372 ms / token, 100 s load, swap). The reference's real out-of-RAM mode is -cmoe
  --no-repack --moe-cache-mib N: direct I/O (automatic above 1.2x available memory), 8 reader threads into a GPU cache;
  10 GB cache -> 81 % decode hits, 101-106 ms / token, 1.4 s load. That is the bar for L3.
- Rule for this level (user, 12-21): a per-component table for both engines on every scenario; any slower
  non-negligible component is an open item (docs/how-to-port-transformer-model-details.md "Per-component E2E gate";
  docs/big-models.md "Out-of-core MoE" for the expert-cache checklist). First smoke (27-token prompt, 32 tokens):
  ours TTFT 1.4 s / TPOT 71 ms, llama.cpp 1.37 s / 101-106 ms: decode wins but TTFT only ties, although L2 prefill
  was 0.52-0.56: something in our prefill path (expert reads per chunk, host round trips) loses. First suspect: the
  expert cache.
- Memory (ctx 8448): ours ~17 GB = trunk 5.45 + GPU pool 4.95 (1481 experts) + host level 6 + ~0.6 scratch; llama.cpp
  ~16.5 GB = trunk ~5.4 (mmap) + 10 GB GPU MoE cache + ~1 GB compute. KV is negligible (8 DSA layers: 0.09 GB at 8448
  tokens), the 32 GDP layers' recurrent state is fixed (0.03-0.05 GB).
- Quick gate run (6 scenarios, 12-21 14:29): TPOT won everywhere (72-83 vs 110-114 ms); TTFT won the long prompts
  (prompt-xl 51 vs 108 s) but lost answer-long (5.06 vs 4.96 s) and multiturn-warm (2.29 vs 2.24 s).
- Layer-major prefill (L3.7): a 1024-row chunk routes to ~all 512 experts of every MoE block, so chunk-by-chunk
  prefill re-read ~48 GB per chunk. Running every chunk through MoE block i before block i + 1 reads each block's
  experts once per prompt. Bit-exact (the GDP state and DSA KV see the same row order per block); 2723 tokens 16.1 ->
  6.7 s. Single-chunk prompts are unchanged by construction.
- Eviction policy is not a lever, capacity is. A session trace (5 requests, ~2.9k decode tokens) replayed through LRU,
  llama.cpp's ClassLRU (frequency classes, CRF half-life 128 tokens), prefill-bypass and prefill-cold: decode hits
  within 0.2 pt at any budget; 1481 slots 64 %, 3276 82 % (both levels; = llama.cpp's 83 % at 10 GB), 5000 91 %,
  6000 94 %. What does matter: a prompt's sweep must not flush the decode-hot set. Prefill-cold insertion (loads go to
  the LRU end after their block, hits not refreshed) cut later prompts' TTFT 8-10.5 % in a real A/B at equal decode
  hits (answer-long 4.37 -> 3.92 s).
- Measurement trap: begin() "misses" undercount expert traffic, because the experts the router predictor prefetched
  count as hits. Count slot fills by source (SSD / host level) instead.
- Prefetch knobs measured, none a TPOT lever. pf_cold (unused prefetches evicted first) was -2.8 %, within noise.
  Prefetching only the top 8 or top 6 picks cut SSD reads 9-19 % but left TPOT equal or worse, because more misses
  get exposed. Skipping prefill prefetch on short prompts made TTFT worse, so the prefetch does overlap. One request's
  TPOT moves +-10 % between identical runs; decide on weighted session averages.
- The submit cliff depends on the total GPU allocation, not the allocation count. A micro-test held 10-16 GB as 1 GB
  or 8 MB pieces: identical. File-backed pages count too: aliasing the mmap'd trunk instead of copying it changed
  nothing. A one-level 9.9 GB pool helps TTFT (-14..-20 %, more experts stay between prompts) but decode pays the
  cliff (+5 ms GPU busy and +23 ms idle per token).
- Decode token anatomy (default): 70 ms = 35 ms GPU busy + 35 ms GPU idle over 57 command buffers. The SSD gives
  6.6 GB/s at any thread count (2-16), and ~74 expert reads per token take ~37 ms. So decode is SSD-bound, and the
  reads overlap the GPU poorly: block i + 1's prefetch starts only after block i's router.
- E2E quick rerun after layer-major prefill + cold prefill: both TTFT losers flipped (answer-long 0.83, multiturn-warm
  0.76), TPOT 0.65-0.69. Record 2 put us ahead on all 12 cells, but llama.cpp's TPOT swung 107-218 ms while another
  session's jobs ran (its 16.5 GB near the cliff makes it the most sensitive engine), so it was kept off the results
  page. Re-record on a quiet machine.

### 2026-12-21 18:48 L3 record 3: clean reference, one honest loser

Waited for a quiet Mac with a watcher (no heavy pipeline jobs, load < 4, wired < 6 GB, no lock holder, 5 min). The
first watcher never fired: it matched an idle watcher script of another session; count real load, not process names.
llama.cpp stayed clean (TPOT 110.5-118.8 ms). Page: lokinfer #1 in 5 / 6 TTFT and 6 / 6 TPOT (TPOT 0.59-0.69).
answer-long TTFT lost 5636 vs 4899 ms: our two rounds were 6635 and 4637 ms, and record 2 showed the same spread
(+-1631). One round overlapped another session's job, but a spread seen twice is a property to explain, not noise to
excuse: L3.9 starts by repeating answer-long alone with per-run load counts. multiturn-warm TTFT 0.905 misses goal #3.

### 2026-12-21 20:36 L3.10: block 0 prediction, llama.cpp's own levers

- pin_moe 1 (all 512 experts of the first MoE block in pool slots of their own): TTFT -8..-16 %, TPOT +3..+10 %:
  the pinned slots are 35 % of the GPU pool and the other 27 blocks pay more misses than block 0 saves. Off.
- pf_first k (a small graph predicts block 0 from the embedding stream, top-k prefetched while layers 0-2 run): all
  10 worse; k 4 / k 2 a tie within noise (block 0's exposed wait is only ~2-3 ms / token). Off.
- llama.cpp's MoE cache source checked: no prediction / prefetch, no compressed or sparse reads; one lever we lack,
  --moe-cache-cpu-share (misses computed on the CPU instead of uploaded, default 0): reference A/B running.
- Rule written into docs/big-models.md: tuned prediction knobs are checked on held-out scenarios before a default.

### 2026-12-21 21:00-22:08 L3.10 component table, pf_read, copy_pool; L3.8 C++ driver first

- pf_read (the prediction reads the streams with the NEXT block's stream mix + norm): rank precision +1..+6 pt on
  answer-long AND the held-out balanced scenario, blocks 1-2 recall +0.11..+0.21, TPOT -3 %, wasted prefetches -14 %,
  same tokens. Default on (6975c5c). Structural, nothing tuned: no overfitting risk.
- Per-block cache split (exact DP over a replayed session): ties one global LRU. Not a lever.
- llama.cpp --moe-cache-cpu-share 0.25: -3..-4 % TPOT for the reference (110-111.5 vs 115); ours still ~68.
- Component table (bench/models/mn5_components.py, both engines, 2 rounds): TTFT 4673 vs 5545, TPOT 66.4 vs 117.8,
  multiturn 2149 vs 2245. Losers: load 7.1 vs 3.1 s, prefill bytes 27.9 vs ~23.5 GB, decode bytes 218 vs 155 MB /
  token; negligible: detokenize, KV reset, state save. Found: demotions + host copies take ~29 ms of reader-thread time
  per token on the same 4 threads as the SSD reads. Gotcha: llama_decode is asynchronous, so llama.cpp's "sampling"
  timer held its GPU wait (8 ms / token) until llama_synchronize was timed separately.
- copy_pool 2 (copies on their own threads): TPOT -6 % but TTFT +1.4 % (prefill SSD reads queue behind demotions on 2
  threads); the user's rule "a fix is accepted only if nothing else gets worse": not kept; copy_pool 4 + pf_votes A/B.
- User: the C++ driver is the first task now (worktree lokinfer-mn5cpp); the 4 picked fixes go into the C++ cache.
- 22:25 C++ driver, first pass written (worktree lokinfer-mn5cpp): fold.pack() writes the packed trunk projections
  (dsa_all / gdp_all) into their own `packed/` directory (in trunk/ the main loader would have loaded them and shrunk
  its pool budget by 1.9 GB; gotcha: macOS paths are case-insensitive, a `PACKED` marker file collided with `packed/`);
  Mn5(export=True) builds the graphs over GPU aliases of the memory-mapped files with a symbolic pool size;
  models/mn5/export_text.py writes one multi-entry skeleton + a "runner" manifest; src/text/runners/moe_stream.cpp =
  the expert cache (GPU pool + host level, 4 F_NOCACHE pread readers, cold prefill, pf_cold, prefetch) + the segment
  chain with layer-major prefill; pipeline.cpp routes every step through it (synchronous logits). The state tensors
  are the session's KV groups (kind state): never re-zeroed (the GDP kernels reset at position 0: fix A for free);
  DSA rows "positional" (not snapshotted); snapshot marker [/INST] = every prompt's end (the Python driver's rule).
  Compiles; build + export queued behind the lock; next: the same-tokens gate.
- 22:42 C++ driver gate passed: same 1024 greedy tokens as the Python driver. Gotcha: the first export ran other
  kernels (ids differed from token ~?): MN5's tuned settings live in model.py (MN5_OPTIONS), not in
  models/mn5/runtime_options.json, so lkm_split baked {} -> write_graph(runtime_options=m.options). Load 7.06 -> 1.4 s
  (no trunk upload: GPU aliases of the memory-mapped fold files; the pool is not zero-filled). TPOT 68.7 -> 64.4 ms,
  cache bookkeeping 2.2 -> 0.42 ms / token. pf_votes sweep (prefill bytes): 2 = 26.17 GB, 3 = 25.63, 5 = 25.29.
- 23:01 A/B 5 without cool-downs was unreadable (same arm swings 13 % TPOT between rounds). Lesson re-learned: run
  scripts/mac_wait_cool.py before every arm, always. rank6 (SSD-read only the top-6 ranked next-block guesses in
  decode) trims SSD reads 18 % but the exposed wait does not drop: the skipped ranks 7-10 are still often needed, and
  now read on demand. Next idea for Fix C: gate on cumulative router mass rather than a fixed rank (SPICE-style).
  Pool pre-fault added (one write per 16 KiB page at load, 4 threads), A/B 6 measures it.
- 23:08 Pool pre-fault: no effect (C++ prefill wait 3609.6 vs 3606.3 ms, TTFT 4452 vs 4470, load 0.4 s). The cold
  TTFT is bytes: 8338 expert reads = 27.87 GB over 4.32 s of prefill = 6.45 GB/s, this SSD's flat ceiling (2-16
  readers, docs/big-models.md). Every TTFT win from here is fewer prefill bytes (Fix B) or more overlap of the
  0.7 s of prefill graphs. Pre-fault kept only if A/B 6 shows no cost (it adds nothing measurable to load).
- 23:10 Re-read the submit-cliff micro-test (12-21 15:32): the cliff is bimodal, p50 stays ~0.2 ms up to 16 GB while
  p90 jumps to 1.7-2.9 ms; with a host sync per call the GPU idles between calls. Hypothesis: the cost is a wake /
  re-validation after the GPU idles with a large working set, not a per-commit cost; then a queue that never runs dry
  (async commits) dodges it, and the one-level pool (no host copies = Fix D, TTFT -14..-20 % measured in Python) comes
  back. A/B 7 tests it directly: one level 9.9 GB / no host level, async mixer on vs off, next to the default levels.
- 23:42 A/B 7 round 1 (C++, cooled, same tokens 8310f5bc3616 on every arm), TTFT / TPOT ms:
  votes3 4243 / 67.6; +pf_cancel 4040 / 61.9 (800 cancelled, only ~124 in prefill: the wrong prefill prefetches
  had mostly started); +async_mix 4127 / 59.6 (graph 48.8 -> 35.7 s); one level 9.9 GB, no host level: 4158 / 102.4
  (the cliff, graph 88.8 s; wait fine with 0 host copies); one level + async_mix: 4278 / 337.8 (!). My "GPU idles ->
  wake cost" hypothesis is REFUTED: feeding the queue made the cliff 3x worse (~5.5 ms per call). The cost follows
  commits / buffers in flight on a >12 GB working set. Next: the metal-cpp micro-test (queue-attached vs detached
  residency set) decides whether per-command-buffer residency sets are the fix.
- 23:44 Cliff lead: this Mac runs the GPU wired-memory collector with a dynamic low-water mark (sysctl iogpu.
  dynamic_lwm 1, wired_lwm_mb 0, disable_wired_collector 0). A game-engine report (Unreal forums, "GPU memory taken
  out of residency mid-game": 5-10x GPU time for 30-120 s) stopped with iogpu.disable_wired_collector=1 or a residency
  set. Root sysctls are not a fix we ship (the user's machine config); the user-space lever is a per-command-buffer
  working set under the mark (per-buffer residency sets). The micro-test after A/B 7 checks it.
- 2026-12-22 00:00 Cliff micro-test (metal-cpp, MTL4 queue, N x 1 GB shared buffers memset once, tiny 1-thread
  command buffers): p50 per buffer, sync / async (8 back to back): 10 GB queue-attached 0.165 / 0.047, detached
  0.170 / 0.046; 13 GB 0.160 / 0.175 vs 0.158 / 0.045; 16 GB 0.159 / 0.045 vs 0.155 / 0.045. NO cliff in a bare
  process even with 16 GB in the queue's set: the set's size alone is not it. What our runtime adds: the keep-alive
  heartbeat (requestResidency on the whole set every 5 ms while work is recent), the resident-chunk commits, GPU
  access to the pool. A/B 8 opens with the one-level pool + LOKINFER_GPU_KEEP_ALIVE_S=0.
- 00:05 One level + LOKINFER_GPU_KEEP_ALIVE_S=0: TPOT 103.2 (same cliff): the heartbeat is not it. Next micro-test
  (cliff3, after A/B 8): each tiny command buffer reads one word per 16 KiB page of a 3.3 MB chunk at a rotating
  place in the held buffers (the pool access pattern), 10 vs 16 GB, queue vs detached set.
- 00:19 A/B 8 (C++, cooled, same tokens), all with pf_cancel + async_mix, prefetch now most-voted first:
  votes 3: 4027 / 60.1 and 4010 / 59.3 (prefill reads 7510, cancels 950); votes 2: 4025 / 61.1 and 4004 / 58.4
  (7509, 1123); votes 1: 4069 / 61.3 (7510, 1638). With cancel the threshold hardly matters (the extra guesses are
  cancelled), and the ordering trims prefill reads only 7543 -> 7510: by the time a block's real experts are known
  most wrong prefill prefetches are already being read. votes 3 stays. The one-level pool with the keep-alive
  heartbeat off: 103.2 / 101.7 ms TPOT: the heartbeat is not the cliff.
  Best so far (C++ defaults): TTFT ~4010 / TPOT ~59.3 vs llama.cpp 5789 / 119.1 (0.69x / 0.50x).
- 00:22 SUBMIT CLIFF FOUND (cliff3 micro-test: each tiny command buffer reads one word per 16 KiB page of a 3.3 MB
  chunk at a rotating place in the held buffers), p50 per buffer sync / async: 10 GB queue-attached 0.171 / 0.047,
  detached 0.166 / 0.047; 16 GB queue-attached 0.170 / 0.494 (10x), 16 GB detached (requested resident, NOT attached
  to the queue) 0.177 / 0.048. The cliff = a >12 GB residency set ATTACHED TO THE QUEUE, paid per command buffer on
  the GPU side when the buffers run back to back (a sync round trip hides it behind its own latency, which is why
  the async mixer made the one-level pool 3x worse). Not memory size, not GPU access, not the heartbeat. Next:
  per-command-buffer sets (each buffer attaches only what it touches; Metal's documented route) at 1 GB and at one
  10 GB set (the pool), then a runtime option keeping big allocations out of the queue's set -> one-level pool.
- 00:33 Cliff micro-test round 2 (16 GB held, each buffer touches 3.3 MB, p50 async per buffer): queue-attached 0.485
  (again), detached 0.046, per-buffer 1 GB set (useResidencySet of the buffer it touches) 0.048, ONE 10 GB set
  attached to every buffer 0.048. => only the QUEUE-attached set costs; Metal's documented per-command-buffer route
  is free even at 10 GB per buffer. Runtime option drafted: LOKINFER_GPU_DETACH_MIN_MB (allocations >= N MB in a side
  set kept out of the queue) + LOKINFER_GPU_DETACH_PERCB=1 (every command buffer attaches the side set).
  A/B 9 copiers round 1 (cooled, same tokens): base 4017 / 58.8; copiers 2: 4109 / 58.2 (TTFT +2.3 %: a copier
  claims a job at once, so its prefetch is no longer cancellable: 19 cancels vs ~950, prefill reads 7655 vs 7510);
  copiers 4: 4347 / 64.6 (worse; 8 threads on one notify_all cv). REJECTED as built; v2 keeps a demoted job
  cancellable until its SSD read starts (A/B 11).
- 00:42 A/B 10 (detached side set, i.e. the pool only REQUESTED resident, not attached anywhere): base 4015 / 60.8;
  one level 9.9 GB detached 4068 / 64.0 (the cliff is gone: 102 -> 64 ms; still behind base because 9.9 GB < the
  11 + 6 GB two levels: 88k vs 74k SSD loads); one level 15 GB detached: WRONG TOKENS (ids 093579088f6c) and 250
  ms / token: past the GPU working set the driver pages unattached memory away and the GPU silently reads bad
  bytes. RULE: GPU memory a command buffer reads must be in a set attached to that buffer or its queue; "requested
  resident" alone is not a guarantee. The detached mode is unsafe and stays a measurement switch only; A/B 11 tests
  the documented per-command-buffer attach (13 and 15 GB) next to copiers v2.
- 00:57 A/B 11 round 1: base 4026 / 59.7; copiers v2 (a demoted job stays cancellable until its SSD read starts)
  4031 / 56.8 (TPOT -4.9 %, TTFT equal, SSD loads back to base 73.6k); one level 13 GB attached PER COMMAND BUFFER
  (the documented route): right tokens, expert side better (66k SSD loads, wait 19 s) but 281 ms / token (graph
  272 s): 13 GB pool + 5.45 GB trunk + arenas is past the GPU working set this 32 GB Mac keeps wired. Only ~10 GB
  one-level pools run well (detached 9.9 GB: 64 ms), and those hold fewer experts than the 11 + 6 GB two levels.
  VERDICT: on this Mac the two-level cache is the right design (the host level uses RAM the GPU cannot keep wired);
  Fix D = copier threads, not one level. The queue-attached cliff finding stays useful for bigger-RAM Macs.
- 01:05 A/B 11 round 2: copiers v2 4088 / 58.8 vs base 4014 / 60.0. Over 2 rounds TPOT -4.9 / -2.0 % but TTFT +0.1 /
  +1.9 % (base TTFT is steady at 4014-4026, so +1.9 % is real) -> NOT accepted by the rule. Suspects: one cv for
  readers + copiers (notify_all wakes all 6 threads per submit; bookkeeping 571 vs 434 ms) and copiers in prefill.
  v3: a cv per queue, copiers for one-row (decode) loads only -> A/B 13 after A/B 12 (host level 6 / 8 / 9 GB).
- 01:16 A/B 12 (C++, copiers v2 on every arm, cooled, same tokens), host level 6 / 8 / 9 GB:
  r1 TTFT 4026 / 4002 / 3993, TPOT 56.5 / 49.7 / 46.9; r2 TTFT 4006 / 4011 / 4089, TPOT 60.7 / 56.6 / 49.0.
  SSD loads 73.6k / 60.0k / 53.9k; vm swap-outs unchanged across all six runs (no paging). The Python driver's
  "9 GB is slower" (memory pressure) no longer holds: the C++ process holds no Python-side copies. TPOT -12..-19 %
  at 9 GB. Cold TTFT cannot depend on the host size (the first prompt has no host loads): the +2.1 % in r2 is
  the copiers-v2 effect seen in A/B 11. A/B 14 re-runs host 9 / 10 / 11 GB on the v3 build.
- 01:29 A/B 13 copiers v3 (a cv per queue, copiers for one-row decode loads only): r1 4039 / 55.8 vs base 4022 / 58.4,
  r2 4017 / 55.6 vs 4019 / 59.1: TPOT -4.5 / -5.9 %, TTFT +0.4 / -0.05 % (inside base's +-0.3 %), same tokens,
  bookkeeping 372 vs 432 ms. ACCEPTED (Fix D): copiers 2 is the manifest default.
- 01:42 A/B 14 (copiers v3 build, cooled, same tokens), host level 9 / 10 / 11 GB:
  r1 TTFT 4000 / 4037 / 3978, TPOT 45.9 / 47.5 / 42.8; r2 TTFT 4187 / 3987 / 3997, TPOT 47.7 / 43.8 / 42.2.
  SSD loads 53.9k / 48.5k / 43.6k (h11 = ~35 decode reads / token: BELOW llama.cpp's 46 -> Fix C's byte loss flips
  through capacity, not prediction); no swap-outs on any run. The two TTFT outliers (4187, 4089 in A/B 12) are the
  SSD: identical reads (7510) and graph time, only the prefill wait moved (3499 vs ~3320 ms). ACCEPTED: host level
  11 GB vs 6 = TPOT -28 %, TTFT unchanged. Default: host_auto (cap 11, sized at load as free + inactive + purgeable
  minus the GPU pool minus 4 GB headroom) so a busy machine gets a smaller level instead of paging. A/B 15: auto
  (check it resolves to 11 here) / fixed 12 / 13 GB with swap watch.
- 01:56 A/B 15 (cooled, 2 rounds, same tokens, no swap-outs): host_auto resolves to 3291 slots (11 GB cap) on the
  idle Mac. TTFT / TPOT: auto 3984 / 41.9, 3979 / 41.7; fixed 12 GB 4014 / 44.1, 3970 / 40.1; 13 GB 3995 / 38.7,
  4009 / 41.2. Decode / token at 13 GB: SSD 33.6 reads (llama.cpp 46), host loads 114, wait 11.8 ms. Means 41.8 /
  42.1 / 40.0 ms: the 13 GB gain (-4 %) is inside the +-2 ms graph-time noise (h12 r1 graph 29.2 vs 27.8 ms / token
  with the same reads) -> cap stays 11 until the memory-pressure handler makes a bigger level safe, then 13 / 15 GB
  with 3 rounds. Next lever from the profile: ~105-114 host-level loads / token = ~350-380 MB of memcpy -> A/B 16
  copiers 2 / 3 / 4 + GPU pool 5.5 GB (queued behind the pressure test).
- 02:15 memory-pressure handler (host level: WARN gives back half its slots, CRITICAL all, NORMAL takes them back;
  DISPATCH_SOURCE_TYPE_MEMORYPRESSURE on a serial queue, applied on the load path, pages handed back with
  MADV_FREE_REUSABLE). Test lesson: `memory_pressure -S -l warn` needs root (rc 255) and without -S it ALLOCATES
  until the system reaches the level: it pushed ~0.9 GB to swap and the next run was 50 % slower (c2 r1 TPOT 63.7 ms,
  GPU graph AND CPU bookkeeping both ~2x: the system paging back). Never use memory_pressure to test; the logic is
  tested with an injection hook (LOKINFER_MN5_PRESSURE_AT=fwd:level).
- 02:15 A/B 16 (same build, cooled, same tokens), TPOT ms r1 / r2: copiers 2 63.7 (disturbed) / 42.8; copiers 3
  45.2 / 43.6; copiers 4 44.5 / 44.0 -> MORE copiers raise the wait (16.0 vs 15.3 ms / token): one mutex for both
  queues + memory bandwidth taken from the GPU. Copiers stay 2. GPU pool 5.5 GB r1: wait -1.7 ms / token but graph
  +6 ms / token (34.3 vs 28 s): the residency budget edge shows up as GPU slowdown -> 4.95 GB stays.
- 02:20 pressure handler test (injection: warn at forward 200, critical 500, normal 800): same tokens 8310f5bc3616,
  pressure_events 2, host_slots back to 3291 at the end, SSD loads 43.6k -> 83.3k while shrunk (TPOT 60.6 ms over the
  whole run, the expected price of giving 11 GB back). Idle cost within noise -> ACCEPTED, default on (expert_cache
  pressure 1). This is what makes a bigger host cap safe: retest 13 / 15 GB next with 3 rounds.
- 02:20 A/B 16 closed: GPU pool 5.5 GB r2 46.5 ms (graph +6 ms / token again) -> rejected; copiers stay 2.
- 02:23 decode wait split (new stats, A/B 17 help0 r1, TPOT 42.6 ms, wait 14.95 ms / token): SSD demand reads 9.3 ms /
  token (10.8 blocking reads / token, ~0.87 ms each = one 3.34 MB pread at ~3.9 GB/s), SSD prefetches still in
  flight 3.2 ms, host-level demand copies 2.4 ms (15.5 / token, 0.15 ms each = ~22 GB/s memcpy), host prefetches
  0.03 ms; time with the blocking job still QUEUED: 48 ms over the whole run -> workers are never the bottleneck
  (explains copiers 3 / 4 = no gain; waiter_help can only help a little). The lever is the LATENCY of one load:
  split a demand read / copy into parallel chunks (MoEpic splits experts; SGLang Expert Pack: an on-demand read puts
  the full latency on the critical path). splitrd micro-test (1 pread vs 2 / 4 / 8 parallel chunks, idle and with 3
  background streams) queued after the multi-turn check.
- 02:35 A/B 17 (cooled, 2 rounds, same tokens), TTFT / TPOT: help0 4002 / 42.55, 3976 / 43.75; help1 (the waiting main
  thread runs queued copier tasks) 3992 / 42.25, 3997 / 42.09 (-0.7 / -3.8 %); help2 (+ reader tasks) 3986 / 44.77,
  3977 / 45.19 (+5 %: a 0.9 ms SSD read on the main thread delays its wake-up when the awaited job lands). help1
  ACCEPTED (decode only by construction: prefill does not use the copier queue, TTFT equal), default waiter_help 1.
- 02:37 multi-turn on the C++ engine (driven like the E2E worker: prime the history, then the whole conversation):
  render_ids = the stored scenario ids (prompt + history), 1169 / 1210 tokens reused (prefilled 41), warm tokens =
  cold tokens; warm TTFT 1532 / 1502 ms vs llama.cpp 2236 (0.68x); cold TTFT of the same 1210-token prompt 5632 ms.
  The snapshot marker ([/INST]) already works through the runner: L3 #1 step 4 closed.
- 02:37 splitrd micro-test (experts.bin, F_NOCACHE + F_RDAHEAD 0, 400 random slots): one 3.34 MB read 0.730 ms
  idle (4.6 GB/s), 2 / 4 / 8 parallel chunks 0.762 / 0.764 / 0.755; with 3 background streams 1.98 / 2.00 / 1.99 /
  1.98 ms. The SSD already spreads one big read internally and is bandwidth-shared under load: splitting buys
  nothing, and decode's demand reads (0.87 ms) sit near the idle floor. A/B 18 cancelled before it ran, patch
  reverted. Remaining wait levers: fewer demand misses (prediction / capacity), not faster misses.
- 02:51 A/B 19 (host level forced 11 / 13 / 15 GB, r1, then STOPPED): 11 GB 3986 / 42.0; 13 GB 4134 / 42.4 (9.2k fewer
  SSD reads, but they come back as host copies: wait 14.8 vs 15.2 ms, graph +0.7); 15 GB 6839 / 107.0 ms with 8.9 GB
  swapped out (555k pages) and pressure_events 0: macOS swaps long before it raises the WARN level, so the pressure
  handler is a last-resort guard only; the real guard is host_auto's load-time sizing (a forced size bypasses it).
  Queue stopped after r1 to spare the machine. Host-level size lever CLOSED: cap 11 GB stays. With waiter_help the
  wait split moved: SSD demand 6.4 ms / token, host demand 0.3 (was 2.4), SSD prefetch in flight 1.5.
- 02:54 idea checked and dropped before code: "late experts" (run the FFN on the resident experts while the missing
  ones load, add the late ones in a second pass; INFMOE in CPM-2 orders experts so earlier compute hides later loads,
  MoEpic runs cache-hit experts first). MN5 applies ffn_routed_norm (RMS norm) to the SUM of the routed experts before
  latent_up, so a late expert cannot be added after the fact: only the per-expert latent GEMVs (tiny, 768-wide) could
  overlap. And the driver already overlaps each block's demand reads with that block's mixer (begin -> prefetch next ->
  mix_i async -> finish -> ffn_i): what is exposed is read time minus mixer time. Left for TPOT: fewer demand misses
  (prediction) and the decode compute itself (~26 ms / token, kernels).
- 03:23 L3 re-record (02:54) STOPPED after round 1 of ours: every lokinfer row had TPOT 69-79 ms vs 42 in isolation.
  Hunt (one arm per suspect, same build): pipeline_depth 0 (the record knob) 41.9; warm-up on 42.2; keep_cache default
  42.2; messages + chat template 42.4 -> none. The real cause: TPOT DRIFTS across requests in one process. Same
  prompt 4x: graph / token 26.7 -> 27.9 -> 28.7 -> 33.5 ms (wait flat ~16). Mixed shapes: GPU allocated 10.88 GB after
  load -> 11.34 after a 256-token prefill -> 11.85 after 1024 / 2048-token prefills, and an answer-long after them
  decodes at 39.4 / 35.1 ms graph per token vs 30.4 before. Cause: the executable's shared arena pool keeps the
  largest need ever seen (the prefill chunk, +1.5x slack after the second regrowth) for the model's life, so every
  decode command buffer carries the prefill arena in the queue-attached residency set: the cliff again (A/B 16: +0.55
  GB of pool = +6 ms / token). The component table saw it too (R1 42.0 -> R2 / R3 51-52 ms). The single-request gates
  never showed it. Fix: Executable::releaseArenas() (new explicit call, every other model unchanged) called by the
  MN5 runner after each prefill forward (runner release_arenas); decode regrows a small arena. Precedent: MLX's
  caching allocator keeps its buffer pool unless capped / cleared (mlx issue 3350; projects clear the Metal cache
  during generation). Test running: drift + 4 reps with release on.
- 03:45 drift fix done (mn5cpp c6d4c89): v1 releaseArenas (pools) -> GPU bytes still 11.46 (the runtime's storage
  recycling pool keeps up to 512 MB of freed storages wrapped + resident); v2 + per-instruction overflow storages;
  v3 + rt::trimStoragePool() -> 11.16-11.19 GB flat across every request shape. Mixed-shape drift test, without ->
  with: balanced TPOT 108.4 -> 59.3 ms, prompt-long 69.7 -> 63.7, answer-long after them 74.0 / 55.6 -> 48.4 / 48.7
  (256-token runs), TTFT equal or better (prompt-long 6135 -> 5720). The remaining slow creep over back-to-back
  requests at flat memory (graph 27.3 -> 28.4 -> 30.5) is heat (no cool-down between requests). Default on
  (runner release_arenas). Lesson for every streaming / out-of-core model: a single-request gate hides per-process
  drift; always run >= 3 mixed-shape requests in one process before a record.
- 03:45 component table + L3 re-record relaunched (C++ engine, release_arenas on).
- 04:00 component table with the C++ engine (bench.models.mn5_components --engines cpp,llamacpp --rounds 2, medians;
  release_arenas on). ours / llama.cpp:
    R1 answer-long cold:  TTFT 4753 / 6345 (0.75x; one of our rounds had a slow SSD prefill, 3994 in the other),
                          TPOT 43.1 / 120.7 (0.36x), prefill 4397 / 6102, render 0.77 / 1.21 ms
    R2 multiturn-warm:    TTFT 1700 / 2377 (0.72x), TPOT 45.3 / 125.4 (0.36x), 1169 tokens reused on both,
                          render 0.05 / 1.71 ms
    R3 answer-long warm:  TTFT 3126 / 5323 (0.59x), TPOT 44.4 / 119.7 (0.37x), prefill 3030 / 5090
  Our decode per token: graph calls 27.1-27.7 ms (57 calls), exposed expert wait 15.9-17.4, cache bookkeeping 0.39;
  SSD reads 36-41 / token (llama.cpp's cache: 108.6k misses / 644.8k = 83 % hits, 363 GB uploaded per session).
  Request 2-3 TPOT now within 2 ms of request 1 (was +9 before the arena fix). Every row ours.
- 04:18 why the 04:00 record still showed TPOT 68-77 ms: it never ran the C++ engine. Repro ladder: (1) the record's
  warm-up incl. prompt-xl in-process (drift2): timed TPOT 45.8 / 45.3, not it; (2) run.py's exact prepare() through
  the real worker protocol: 67-93 ms from the first request, load 8.5 s, reproduced; (3) the bare worker fed by a
  pipe: 73.8 ms, load 7.8 s; (4) `settings={}` at load: not it (49 ms). Cause: the worker loads
  ~/.cache/lokinfer/models/mn5 (the scenario's model name), which was still the old `lokinfer-python/1` package (the
  main repo's Python driver); every A/B and the component bench used models/mn5-mxfp4 (the C++ export). Fix: Python
  package moved to models/mn5-py, models/mn5 -> mn5-mxfp4. Same bare-worker test: load 2.7 s, TPOT 48.5 (128 tokens,
  = the direct C++ test). Gotcha in docs/benchmarking.md ("the E2E worker loads models/<scenario model>"). The
  release_arenas drift fix stands (it was measured on the C++ path). L3 re-record with the C++ engine started 04:18.
- 04:23 research pass for the next TPOT lever (decode GPU compute ~27 ms / token of ~42-46). Sources read:
  llama.cpp Metal kernel_mul_mv_id (ggml-metal kernels/mul_mv.metal; dispatch ggml-metal-ops.cpp): grid z = top-k,
  expert id read on the GPU, MXFP4 17-byte blocks (unaligned loads + funnel shifts), no fused gate+up+SwiGLU for MoE;
  concurrent dispatch encoders with barriers only on overlapping ranges; graph committed in 256-node chunks.
  MLX gather_qmv (quantized.cpp / fp_quantized.h): aligned uint32 nibbles + separate scale array, 3 gather calls per
  SwitchGLU at batch 1. Apple-silicon MoE study (arXiv 2610.31479, M4 Pro): ~3 us per dispatch boundary, dependent
  matvec chains lose 33 % bandwidth vs independent ones, a whole-MoE megakernel was 1.8x SLOWER (no grid barrier on
  Metal), wins come from fewer / faster bytes. MonoMoE (arXiv 2609.04244, H200): batch-1 fused-MoE GEMMs at <= 22 % of
  DRAM peak; weight-major persistent kernel 1.54x. Ranked levers for us: (1) measure achieved GB/s vs the floor first
  (expert bytes 0.92 GB / token = ~2.8 ms; trunk reads ~10 ms; 27 ms graph => ~half is gaps / latency), (2) aligned
  split MXFP4 layout + tile sweep for the expert shapes, (3) one dispatch per projection for all 10 experts + fused
  gate+up+SwiGLU + routing-weight sum folded into down, (4) concurrent encoders (independent expert grids overlap),
  (5) per-token pre-encoded command buffers gated by MTLSharedEvent waits (fewer host bubbles across the 57 calls),
  (6) residency set attached once. Avoid: MoE megakernel. Next: per-kernel decode profile (prof_decode) -> kernel sum
  vs graph wall per call, then pick.
- 04:54 L3 RECORD 4, the first with the C++ engine (session 2026-12-22T04-18-11, 2 rounds x 1 repeat, rotated,
  cool-down per block): 12 / 12 ours. TTFT 0.54 / 0.62 / 0.46 / 0.28 / 0.15 / 0.73x (chat-short, answer-long,
  balanced, prompt-long, prompt-xl, multiturn-warm), TPOT 0.41 / 0.39 / 0.51 / 0.57 / 0.43 / 0.42x. Our weak cells:
  multiturn-warm TTFT (1.67 s vs 2.29), and balanced / prompt-long swing between our two rounds (TTFT 7.10 -> 5.14 s
  and 8.97 -> 6.04 s, TPOT 56 -> 65 and 80 -> 56 ms) while chat-short / answer-long / prompt-xl repeat within 1 %.
  Both swinging rows decode only 512 / 128 tokens right after a 1-2k-token prefill: the expert cache is full of
  prefill experts, decode starts cold. Next: in-process record order with prefill + decode stats (drift3), then the
  decode profile.
- 04:56 serialized per-kernel decode profile (LOKINFER_PROFILE=1, 24-token difference): 137.7 ms of kernels per token
  vs ~27 ms of real graph time, and per-token counts that don't match one forward (router x55): the serialize mode
  (commit + wait per kernel, GPU clock dropping between) inflates every tiny decode kernel. Shares only, as a hint:
  q8_0 trunk GEMVs 24 %, expert kernel 11.5 %, hyper-connection read / write 21 %, router logits + top-k 15 %. Not
  used for decisions (playbook: per-op timers need >= ~4 ms of GPU work per call). Next: command-buffer GPU start /
  end at full speed (commit feedback, docs/profiling.md "prof-lokinfer overhead"): GPU busy vs wall per token and
  the gap before each of the 57 buffers.
- 05:05 why balanced / prompt-long swing between rounds. In-process record order (drift3): the TIMED balanced
  prefill waited 7206 ms on 8954 SSD loads (0.80 ms / load) vs 3854 ms on 9453 (0.41) in its warm-up; prompt-long
  right after was normal (0.21). SSD test (sustained random 3.34 MB F_NOCACHE reads, 4 threads, 90 s): 6.7 GB/s,
  -5 % after ~50 s, and ONE stall second at 80 s (2.77 GB/s) that a 20 s rest doesn't clear. So no thermal halving
  (matches eclecticlight: SSD throttling hits writes); the swing = SSD stalls landing in a prefill (random, a few s).
  Not ours to fix in code; the lever is fewer reads per prefill (host level hits, cache reuse) -> later.
- 05:03 command-buffer GPU times at full speed (mn5_cb.py, answer-long prompt + 128 tokens, commit feedback):
  decode window 51.4 ms / token = GPU busy 28.4 + idle 23.0; 57 buffers / token. Per position (medians): before
  every mixer a fixed 0.155 ms gap (28 / token = 4.3 ms: FFN done -> host reads the expert ids -> cache begin ->
  encode + commit the mixer; an empty waitUntilCompleted costs ~0.12 ms on M2 Max, Apple forums 767853); before
  every FFN 0.015-2.2 ms (the expert wait); spans: mixer ~0.28 ms, FFN ~0.48 (0.71 with an attention layer inside),
  start 1.29, last FFN + head 3.92. Lever 1 (research: moeflux deferred MoE dispatch, one serial queue): commit
  mix_{i+1} right behind ffn_i (its input is ffn_i's output buffer on the GPU), then wait for ffn_i and read the ids:
  the mixer runs while the host does the round trip.
- 05:57 early_mix (mn5cpp 7797352): decode commits ffn_i async, then mix_{i+1} behind it (input = ffn_i's streams
  on the GPU, double-buffered outputs + mixer buffers), then waits for ffn_i and reads the ids. First A/B (36):
  nothing changed (on 42.37 / 43.69 vs off 41.96 / 42.29) and the buffer times still showed 0.148 ms before every
  mixer, even with gpu.inflight 4: the FFN's runAsync was synchronous. Cause 1: outputs 1 / 4 (top-k ids, views at
  an offset of the weights' alloc) can't be bound to caller memory -> runAsync fell back to commit + wait + memcpy;
  fix: GpuContext::copyBuffer, the copy encoded in the same command buffer (buffers retained until it completes).
  Then a tiny extra buffer per FFN still started 0.146 ms late: cause 2, the graph's trailing `sync gpu_to_cpu`
  (commit + wait inside execute); fix: an async call skips a GPU->CPU sync that no CPU kernel follows. After both:
  57 buffers / token again, the gap before each mixer 0.001 ms, cb view TPOT 50.7 -> 48.65. But the FFN gaps grew:
  the expert-id readback -> cache begin -> SSD read path is now the exposed one (the mixer, 0.28 ms, only covers it
  in all-hit blocks). TPOT: in-process ABBA (one loaded model, env re-read per forward; same tokens d333942cbce4)
  median 48.80 vs 49.17 (-0.75 %), cross-process 42.9 vs 43.6 (-1.7 %); gate 8310f5bc3616 every arm. Accepted as
  default (never worse; tokens identical); unit 148 / 148, Llama 1B pipeline tests 9 / 9 (pipelined == synchronous),
  speech 7 / 7 runnable (15 need `transformers`, missing from the worktree venv). Next lever = the expert wait itself
  (~11-15 ms / token): demand misses on the critical path after the readback.
- 06:12 where the expert wait goes (gate 1024 tokens, new helped_ms stat: time the waiting main thread spends
  running queued copy tasks): per token 15.9 ms = SSD demand 7.0 + SSD prefetch still in flight 1.45 + copies run
  by the main thread 7.4 (32.4k tasks, ~0.23 ms each with the GPU busy vs 0.06-0.09 ms for a 3.34 MB memcpy idle);
  host waits ~0. The copies: the two levels are exclusive, so every GPU eviction first demotes its expert to the host
  level and every host hit moves it out. Expert bytes are read-only, so the demotion is often redundant (exclusive
  caches pay this; the inclusive alternative pays capacity). Two-level trace sim (session trace, GPU 1480 + host
  3291 slots, cold prefill, no prefetch), per decode token: exclusive ssd 27.2 + host 73.7 + demotions 100.9 =
  174.7 copies; keep_host (a host hit keeps its copy, an eviction with a valid host copy is a relink, no copy)
  ssd 39.7 + host 61.2 + demotions 43.5 (relinks 57.4) = 104.7 copies: -70 copies (~-40 %) for +12.5 SSD reads.
  Not obvious on paper (a copy ~0.23 ms of CPU vs an SSD read ~0.5 ms of a reader, demand reads on the critical
  path): implemented as knob keep_host (LOKINFER_MN5_KEEP_HOST), cooled cross-process ABBA running.
- 06:17 keep_host REJECTED (gate, cooled arms, same tokens 8310f5bc3616): TPOT 52.22 (on) vs 42.57 (off), +23 %.
  SSD loads 43.6k -> 59.8k (+15.8 / token, the sim said +12.5: the duplicates cost host capacity as predicted),
  demand SSD wait 7.2 -> 14.2 s; demotions 149.6k -> 64.1k but the main thread's copy time only 7.63 -> 5.93 s: most
  demotions run on the copier threads, off the critical path. Lesson: on this Mac an SSD read is the scarce
  resource, a host copy is cheap; a policy that trades copies for reads loses even at 2.5 copies saved per read.
  Removed (kept a `demotions` stat). Next: waiter_help 3 (research: fMoE pauses prefetch work on a demand miss):
  the waiting main thread stops picking a ~0.23 ms copy while its awaited job already runs on another thread,
  so it reacts as soon as that job lands; A/B running.
- 06:29 waiter_help 3 ACCEPTED (mn5cpp ca1a3c2; gate, cooled arms 3 1 1 3, same tokens): TPOT 42.37 / 42.51 vs
  43.02 / 43.79 (-2.2 %). Main-thread copy time 7.65 -> 3.12 s; the copiers now take those copies, so host waits
  appear (1.3 s) but the main thread reacts to every finished SSD read at once. Default in the manifest.
  SSD read latency micro-bench (one random 3.34 MB expert, F_NOCACHE, 300 reads): whole pread p50 0.89 ms
  (3.7 GB/s at queue depth 1); split in 2 / 4 / 8 parallel chunks 0.95 / 0.91 / 0.86 ms: the controller already
  spreads one large read; no lever. With 3 background readers busy: 1.83 ms (2x). So a demand read pays for the
  reads around it: 39 % of prefetch reads are wasted and each one slows the demand reads in flight. Next lever =
  fewer wasted prefetch reads / demand reads first (fMoE pauses prefetch on a miss; SP-MoE: over-prefetch delays
  on-demand loads).
- 06:43 pf_defer (decode: host-level prefetches at once, SSD prefetches only after the block's demand reads
  landed; fMoE pauses prefetching on a miss). In-process ABBA (6 rounds, answer-long 256 tokens): the first 3 rounds
  even (48.1 / 49.6 / 49.6 vs 49.5 / 49.2 / 49.5), the last 3 heat noise in both arms. Gate split (1024 tokens) says
  why: SSD demand wait 9.68 -> 7.36 s (less contention, as the latency bench predicted) but prefetch-in-flight wait
  4.25 -> 5.90 s (they start ~one block later); net wait -1.4 s, TPOT 43.47 vs 45.09 (not ABBA). Middle ground:
  pf_defer_rank R keeps the R most confident SSD prefetches immediate (router top-k is argmax order); ABCCBA sweep
  (defer all / defer rank>=3 / off) running.
- 07:13 pf_defer_rank sweeps (gate, cooled cross-process, same tokens every arm): ABCCBA 1 (defer all / rank>=3 /
  off): 42.68 / 43.44, 41.95 / 42.02, 42.30 / 42.58; ABCCBA 2 (rank 2 / 3 / 5): 42.58 / 42.15, 43.06 / 42.07,
  42.22 / 41.90. Defer-all loses (prefetch-in-flight wait 3.1 -> 5.6-5.9 s eats the demand gain 8.3 -> 7.1-7.4 s);
  the thresholds trade one wait for the other almost 1:1 and sit inside the ~1 ms batch-to-batch spread (rank 3 gave
  41.95 then 43.06 in two batches). Long ABBA rank 5 vs off (8 arms) running to decide. Side check (stage B, prefill
  expert bytes): answer-long's 256-row prompt needs 268 distinct experts per block = 7510 reads = 25.1 GB cold, the
  same at pf_votes 1 / 2 / 3 (earlier sweep), so that is the floor for one cold pass; the component table's llama.cpp
  "~23.5 GB" (~7030 reads) needs a direct re-measure (its own read counter) before calling stage B theirs.
- 07:32 pf_defer + pf_defer_rank 5 ACCEPTED (mn5cpp 2a2e31f; 8-arm ABBA gates, same tokens): rank 5 42.08 / 44.26 /
  42.20 / 42.11 vs off 42.18 / 42.94 / 43.31 / 43.40 (the 44.26 arm had a host-copy stall: 214 ms of host prefetch
  wait vs ~50); every pair: SSD demand wait -0.45..-1.0 s, prefetch wait +0.1..+0.4 s. Median -2.2 %, mean -0.7 %;
  decode only (TTFT unchanged). Default in the manifest.
  Stage B re-measured directly (llama.cpp worker, exit stats `llama_moe_cache: direct I/O`): load alone reads 1606.5
  MiB (a warm-up decode fills 504 experts of 3.1875 MiB, our slot size); load + answer-long cold (osl 1) reads
  24020.95 MiB -> the prefill read 22414 MiB = 7032 experts and reused 938 from its cache (the warm-up's). It used
  7970 experts; we read the 7510 distinct ones the prompt needs from an empty cache. Same bytes per needed expert:
  the earlier "+19 % / +7 %" was its warm-up pre-filling the cache, not a better prefill. Stage B = tie.
- 08:10 mix_shared (research: Megatron Core's shared-expert overlap; ProMoE's reordered inference for the next step):
  the MoE FFN's work that does not need the routed experts (hc_ffn_read, the shared expert up + down, latent_down)
  moves to the end of the block's mixer graph: mix_i(s, sc, pos, st) -> (s, shared, z), ffn_i(s, shared, z, slots,
  ...). With early_mix the mixer is committed before the host waits for the experts, so ~0.1 ms of GPU work per
  block moves into the wait. Same kernels in the same order: same bits. Gate ABBA on equal exports (8448 rows):
  39.82 / 40.78 vs 41.91 / 42.06 (-3.8 %), sha 8310f5bc3616 every arm; graph time -3.0 s / 1024 tokens, the measured
  wait +1.9 s (it now overlaps GPU work). Same tokens on prompt-long (2 chunks), prompt-xl (8), chat-short. prompt-xl
  decode, 128 tokens ABBA: cold expert cache 45.33 / 45.65 vs 48.19 / 48.47 (-6 %), warm repeat 29.1 / 32.7 vs
  30.8 / 31.4 (equal). Gotcha: the first export defaulted to 4096 rows of context (the tests' ctx.size): it refused
  prompt-xl and its first A/B was not like for like; the export default is now >= 8448. prompt-xl TTFT spread
  14.3-16.8 s in both arms: a prefill-only ABBA with the graph / wait split is running before accepting.
- 08:21 mix_shared ACCEPTED (mn5cpp eda6013; model folder re-exported, the previous one kept as mn5-mxfp4-prev for
  A/Bs). prompt-xl prefill-only ABBA (3 reps per load): graph 14058 / 15350 / 15596 and 14155 / 15480 / 16767 vs
  14145 / 15479 / 15737 and 14151 / 15474 / 15754 ms: equal (cold reps 14.06-14.16 s both). The prompt-xl prefill is
  100 % graph-bound (wait <= 0.09 s) and its graph time grows ~10 % over 3 back-to-back prompts (heat): TTFT
  lever for prompt-xl = prefill kernels, not I/O. Side note: generate(max_output_tokens=1) reports ttft_ms -1.
- 08:58 L3 RECORD 5 (session 2026-12-22T08-22-57, 2094 s, C++ runner eda6013; mn5cpp b32135c): 12 / 12 ours.
  TPOT ratios 0.24-0.37x (rec 4: 0.39-0.57x): balanced 60.7 -> 31.4 ms, prompt-long 68.3 -> 29.0, prompt-xl 49.7 ->
  31.5, chat-short 49.0 -> 44.4, answer-long 45.5 -> 41.9, multiturn-warm 50.5 -> 41.7. TTFT ratios 0.16-0.71x;
  prompt-xl TTFT 17.03 +- 1.20 s vs 16.04 in rec 4 (graph-bound prefill; no accepted change touches prefill and the
  prefill-only ABBA was equal: heat order, to watch); llama.cpp's own chat-short TTFT moved 5.17 -> 4.01 s, so that
  ratio rose 0.54 -> 0.68 with ours 2.80 -> 2.73 s. Next: the exact reordered experts (plan doc), then the short-prompt
  TTFT (chat-short / answer-long / multiturn-warm are the weakest ratios now).
- 09:10 exact reordered experts, step 1 (the unsplit exact form, knob LOKINFER_MN5_DEC_PARTIAL, uncommitted): decode
  down as per-(token, expert) partials (lk_mn5_moe_down_part_dec, grid 96 x 10 T: 960 threadgroups at T = 1 vs 96)
  + the prefill's k-ordered combine. L1 (mn5_l1.py experts T = 1, ABAB): 138.0 / 137.6 vs 159.5 / 150.8 us
  (-10 %; llama.cpp 277.3). Gate: tokens change (9a0c522d6cbc: a different rounding order) and TPOT does not move
  (39.93 / 42.96 vs 39.64 / 39.84; graph -0.3 s / 1024 tokens): not worth a token change alone; it is the base of the
  split. Buffer times now (mn5_cb.py, answer-long): mixers 0.37 ms (with the shared expert, gap 0), FFNs 0.31 ms
  with gaps 0-0.66 ms before them; sum of median gaps 12.6 ms / token vs spans 24.5. The split can hide at most the
  present experts' ~0.14 ms per waiting block: ~2-2.5 ms / token (~5-6 %). Building it.

### 2026-12-22 09:13 L3 closed by the user
- The exact split was not built: the user approved L3 on RECORD 5 (12 / 12 lokinfer #1; TTFT 0.16-0.71x, TPOT
  0.24-0.37x vs llama.cpp). The split design stays in docs/impl-notes/mn5-cpp-driver-plan.md for a later pass; the
  exact per-expert decode down kernel (L1 -10 %, no TPOT win alone, changes tokens) stays as an off-by-default knob.
- What paid off is written as a checklist for the next expert-streaming model in docs/big-models.md ("What beat
  llama.cpp end to end").
- Next: MN5 serving through pi (todo MN5 item 4).

### 2026-12-22 09:14-09:29 serving through pi: first steps (todo item 4)
- mn5-cpp merged to main (clean); lokinfer-server had no Mistral tool-call parser: added tool_format "mistral"
  ([TOOL_CALLS]NAME[ARGS]{...}, the v11+ layout that vLLM's mistral parser documents), unit tests green.
- pi needs a bigger context than the 8448 export: the runner's context is the export's capacity, so a 32k folder was
  exported (11 MB: every weight referenced in the fold). KV is only 10 KB / token (8 DSA layers; the GDP layers have a
  fixed state): 0.34 GB at 32k, 1.3 GB at 128k.
- Capacity is not free: answer-long ABBA, same tokens, same cache (3291 host slots, same SSD loads): TPOT 40.2 / 40.0
  (8448) vs 43.2 / 43.8 ms (32k), wait_ms +2-3 s per 1024 tokens. The indexer score + select kernels are bounded by
  pos (checked in the dispatch and the Metal loops), so something else scales with the allocation: per-buffer GPU
  times next (mn5_cb, ABBA).
- host_auto sizes the host level at load and ignores the session's KV (allocated later): fine up to ~150-200k
  tokens (KV inside the 4 GB headroom), to fix before bigger contexts (todo).
- 09:36 per-buffer GPU times (mn5_cb, ABBA, warm cache) 8448 vs 32k: GPU busy 28.35 / 25.80 vs 25.96 / 25.96 ms per
  token, TPOT 49.07 / 45.82 vs 46.86 / 47.22. No kernel scales with the capacity; the cold A/B's +8.5 % sat in the
  expert wait with identical load counts. Next: the context-size bench (64k / 128k / 256k exports, empty + 75 % filled
  with real text, ABBA on the empty TPOT) answers both this and the user's "which context size for pi".

### 2026-12-22 09:38-09:50 context-size bench (64k / 128k / 256k exports; user: "let's measure")
| export | empty TPOT ms (tok/s) | filled prompt | prefill | filled TPOT ms (tok/s) |
|---|---|---|---|---|
| 8448 | 52.0 (19.2) | - | - | - |
| 64k | 56.9 (17.6) | 48 000 | 100 s, 478 tok/s | 35.3 (28.4) |
| 128k | 60.2 (16.6) | 96 000 | 210 s, 457 tok/s (swapping) | 39.4 (25.4) |
| 256k | not run | 192 000 | stopped (would need ~15 GB of activations) | - |
- Empty = 256-token answer-long prompt, 256 tokens out, cold expert cache (higher than the 1024-token records). Decode
  after a long prompt is faster than empty: the prefill has loaded most experts.
- Two problems found. (1) Layer-major prefill keeps the whole prompt's residual stream (f32[3, T, 3072], in + out,
  + aux): ~80 KB / token -> 7-8 GB for 96k tokens -> heavy swap (vm_stat: 100-400k swapouts / 10 s, 09:45-09:48).
  The fix is a bounded window (FlexGen's block-size trade-off: activation memory vs weight reloads). (2) The empty
  TPOT grows with the KV allocation (+9.5 % 64k, +16 % 128k) though decode only reads filled rows: suspected wired /
  resident KV pages (same effect as the release_arenas finding). Both before the 256k decision.

### 2026-12-22 09:50-10:07 bounded prefill window + how to measure context speed
- The user corrected the method: "long context" is not "long prompt" (a pi turn appends a few hundred to ~15k tokens
  over a held context; pi truncates every tool result to 2000 lines / 50 KB). Research pass (llama-bench -d, PR 13096;
  llama-benchy --enable-prefix-caching; vLLM / SGLang multi-turn and agentic-trace benches; LMCache / TraceLab agent
  traces): measure at context DEPTH (filled untimed), time a follow-up turn over the cached context; bench/server/
  depth.py does that through both servers' OpenAI endpoints, with real text (MoE routing depends on content).
- prefill_window (runner): prompts longer than the window run as consecutive layer-major windows. Bit-exact at window
  1024 (prompt-long / prompt-xl / chat-short shas unchanged). 48k-token prompt on the 64k export: unbounded 104.0 s
  with 1.59M pages swapped out, window 16k 95.4 s and none, 32k 108.6 s: default 16384 (the swap cost more than the
  extra expert sweeps). host_auto now subtracts the session's state bytes (KV at the export's capacity).
- The 256-token cold "empty" runs are noisy (same 64k folder: 46.9 / 57.8 ms; one 620 ms outlier while swap was read
  back): the empty-context capacity effect is re-measured by the depth sweep with repetitions, not from these.

### 2026-12-22 10:07-10:45 the 256k slowdown was GPU residency, not memory
- Pilot of the depth bench (depths 0 / 4k, both servers): prefix reuse works on both (cached 1851 / 1852). Two harness
  bugs fixed: the fill rule never filled the 4k depth, and the first timed turn paid the cold load (now a real 2k
  warm-up turn in a separate conversation).
- Full sweep on the 256k export: depth 0 decoded at 445 ms / token, 4k at 459. vm_stat: 10k decompressions / s, free
  ~0, 16.9 GB wired. First theory = memory: host_auto counted every inactive page as available (other apps' anonymous
  memory too) and missed the forward's arenas. Fixed that (free + speculative + purgeable + file-backed inactive, minus
  work_gb 2.0; measured arenas +1.0-2.7 GB), but a forced 4 GB host level with 1 GB free was STILL 29 s per turn. So
  not memory.
- mn5_cb: GPU busy 48 ms but window 374 ms; ~6 ms idle before EACH of the 57 command buffers / token; runner graph CPU
  time 737 ms / token. `sample <pid>`: 69 % of the time inside IOGPUCommandQueueSubmitCommandBuffers (kernel), the
  main thread waiting on GPU events. Online: MoltenVK issue 2890 (past ~13.7 GiB wired each submit evicts + rewires a
  queue-wide residency set, 3.4x slower), slipstream PR 1 (macOS 27 wires a whole set again once part of it lapsed;
  fix = size-capped sets, 0.6 -> 30 tok/s), oMLX issue 5996 (~4 ms per command buffer near the wired limit).
- Our earlier detach knob (big allocations in a second set not attached to the queue) at 256k: 362 -> 58 ms (requested
  only) / 58.9 ms (attached per command buffer = Metal's documented route). 128k 88 -> 55. Made it a setting,
  gpu.detach_min_mb, turned on by the folder's manifest runtime_settings (MN5: 64; per command buffer).
- User (~10:38): "only worth if it doesn't hurt perf for 128k or less". ABAB x 3: 8448 52.3 -> 52.2 ms, 32k 53.1 -> 52.7
  ms = equal. One false alarm on the way: a run at 338 ms on the 8448 export = another process had ~8.6 GB wired at
  that moment (not ours); the same-moment A/B showed equal.
- Lesson: when TPOT grows with an allocation that decode doesn't read, look at submit time (sample the process for
  IOGPUCommandQueueSubmitCommandBuffers) before memory theories. This also explains the 12-21 release_arenas finding
  (0.5-1 GB more resident -> graph / token 30 -> 39 ms): the queue set was near the line.

### 2026-12-22 10:45-11:10 context depth through the servers (bench/server/depth.py)
| conversation holds | lokinfer: 2k turn wait / decode | llama.cpp: wait / decode |
|---|---|---|
| 0 | 6.5 s / 28.6 ms (35 tok/s) | 12.9 s / 120.6 ms (8.3 tok/s) |
| 8k | 6.5 s / 28.5 ms | 13.5 s / 118.7 ms |
| 33k | 6.6 s / 31.2 ms | 15.7 s / 114.4 ms |
| 65k | 6.1 s / 32.0 ms | - |
| 131k | 6.3 s / 33.1 ms | - |
| 229k | 6.1 s / 36.9 ms (27 tok/s) | - |
- 4k / 17k rows at 55 / 60 ms: the bimodal decode (L3.9), turn to turn, not depth. llama.cpp capped at 33k (fill
  ~110 tok/s). Cold re-read of the whole conversation (cache miss): 35k 74 s, 133k 318 s: the real cost of a big pi
  window is a cache miss (server restart, switching sessions on the single slot), not the per-turn speed.

### 2026-12-22 11:10-11:20 MN5 behind lokinfer-server + pi
- reasoning_effort_map (manifest; server passes the OpenAI effort to the template): pi's thinking level reaches MN5's
  low / high / max. Real-model gates: 13 passed, 1 skipped (cross-slot prefix copy can't work with recurrent state).
- A real pi coding session on the 128k export: run tests + read x2 in parallel, edit (correct fix), re-run, summary:
  24 s, 0 failed requests, cache reused every turn.

### 2026-12-22 11:20-11:46 pi tasks vs llama-server; the sampler was 45 % of sampled decode
- bench/server/pi_task.py: pi runs two small coding tasks against each server (3 alternating rounds). Preliminary
  (lokinfer greedy vs llama-server's default sampling): 12 / 12 solved, median 28.5 / 30.5 s vs 48.7 / 77.9 s.
- Mistral recommends temperature 1.0 / top_p 1.0 / min_p 0.005: now the MN5 chat default (both servers in the bench).
  Sampled decode measured 86 ms vs greedy 57. Expected "content routes to other experts", but the counters said the
  opposite (sampled: fewer SSD loads). `sample`: 45 % of decode inside sampleToken: with no top_k the sampler did a
  partial_sort over all 131k ids = a heapsort, ~35 ms / token. Fix: greedy = linear argmax; min_p without top_p =
  filter on the logits first (l >= max + ln(min_p), as llama.cpp does), then sort the survivors; others std::sort.
  Sampled 48-61 ms = greedy. A top_k 1 control had hidden it (it takes the partial-sort-by-k path).
- Lesson: check the counters before the theory; a control that changes the code path (top_k 1) is not a control.

### 2026-12-22 11:47-11:57 pi tasks with matched sampling (both servers: temperature 1.0 / top_p 1.0 / min_p 0.005)
| task (3 alternating rounds, all solved) | lokinfer median | llama.cpp median |
|---|---|---|
| fix-median (5 turns, ~229 output tokens on both) | 26.9 s | 49.9 s |
| add-function (4 turns, ~420 output tokens) | 32.6 s | 66.7 s |
- Same turns and output tokens on both engines: the gap is speed, not a different path through the task.
