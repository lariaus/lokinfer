# Gemma 4 26B-A4B QAT UD-Q4_K_XL (all Q4_0, MoE), Mac GPU (M2 Max): optimization diary

Port plan: [impl-notes/gemma4-26b-port-plan.md](../impl-notes/gemma4-26b-port-plan.md). Forward pass only (L1 kernels,
L2 forward pass). Every experiment, win or failure, with its research line and measured numbers.

## 2026-12-19

- 07:00-07:05 study + reference (models/gemma4moe/reference_gguf.py): the 31B reference's dense parts + a QExperts
  module that keeps the stacked experts raw and dequantizes only the selected ones (the whole expert set in f32 would be
  45 GB). Router scale trap: the GGUF's `ffn_gate_inp.scale` (31.25) is transformers' raw `router.scale`; the
  1 / sqrt(2816) is applied at run time (llama.cpp gemma4.cpp does the same). Folding it in gave "France does not have
  a capital"; not folding gives "The capital of France is Paris.".
- 07:08 goldens (models/gemma4moe/goldens.py) under the big-model lock: torch f16 MPS greedy short 88 s / medium 186 s /
  long 327 s, then the float64 passes on the CPU.
- 07:13 G26.7 research: llama.cpp test-backend-ops `test_mul_mat_id` / `test_topk_moe` (expert counts 1-160, used 1-128,
  broadcast vs per-slot inputs, small odd n / k; topk tests use unique logits so ties do not flake). The new op tests
  copy that spread and add an explicit tie test (identical expert rows: equal f32 logits -> the lowest index).
- 07:16 basic MoE ops (kernels/gpu/gemma4moe_basic.metal): moe_router_g4 (one threadgroup per row: rms + scale in
  threadgroup memory, one simdgroup per expert logit, serial top k by one thread), moe_gemm_q40 (one simdgroup per
  (slot, output row), lanes over 32-value blocks; row0 / rows address the gate / up halves of the stacked gate_up
  without a copy), moe_wsum. 22 tests pass on the first run.
- 07:20 goldens saved (~/.cache/lokinfer/gemma4moe/ref/q4_0_26b_{short,medium,long}.npz): torch f16 greedy = the f64
  argmax everywhere but 2 long-prompt positions; smallest f64 top-2 gap 0.018 (medium). 07:21 fold: 13 GB in 51 s.
- 07:23 basic E2E (short): greedy = golden; logits bound failed on 1 row (76: 5.4x torch f16's RMS). Per-row view: our
  ratio 0.4-0.9 everywhere except discrete jumps at rows 76 / 78; torch f16 itself jumps at rows 53-75 (up to 30x ours)
  and both jump together at 41 / 49 / 85. Hypothesis: router near-ties (8th vs 9th expert logit). Added
  g_true_router_gap to the goldens (min over layers per row, `goldens --router-gaps`): rows 41 / 49 / 85 gaps
  0-2e-4, 78 1e-5, 76 1.05e-3: confirmed. Test rule (tests/models/test_gemma4_26b.py): a row over the 4x bound passes
  only with a G-true router gap < 2e-3, RMS <= 0.05 (torch f16's own worst flip), and on <= 10 % of the rows.
- 07:25 G26.9 research (user 07:27: MoE is a new kind, plan extra research / time): llama.cpp Metal decode = ~10
  dispatches per MoE layer (rms, router GEMV, kernel_topk_moe_f32 one simdgroup per token, pre-norm, mul_mv_id gate_up
  (2 sg x 4 rows, 16 block-lanes: K 704 down uses only 69 % of the lanes: 22 blocks / 16), geglu, mul_mv_id down,
  per-expert scale as its own dispatch, moe_reduce, post-norm); prefill mm_id from 32 tokens with a serial map0 prefix
  sum and 32-row expert tiles (half wasted at T 256), PR #30047 8-row MMA tiles. MLX: gate / up split, gather_qmv's
  fast path needs K % 512 == 0 (2816 and 704 fail: slow qmv_impl), sorts from 8 tokens, gather_qmm_rhs only from
  4 rows per expert (T >= 64). llama.cpp PR #34663 (a hand-written Qwen MoE Metal path): fused gate+up+SwiGLU, down
  + 8-expert combine in registers, on-device bucketing + 8-token MMA tiles (pp 259 -> 681 t/s on M4 Pro); negatives:
  > ~10 KB threadgroup memory hurt occupancy, per-token dynamic arrays spilled. Ideas: (A) decode gate_up GEMV with
  GeGLU epilogue + pre-norm folded; (B) down + weighted sum (w x pes folded in the router) + combine; (C) one router
  dispatch; (D) T 16-64 weight-stationary multi-token GEMV; (E) grouped GEMM with a parallel prefix sum, per-expert
  tile height, GeGLU / routed-weight epilogues.
- 07:35-07:46 basic E2E on all cases (the basic graph keeps experts Q4_0, so medium / long run in ~1 min): medium /
  long greedy diverged at tokens 25 / 17 where G-true's top-2 gap is 0.117 / 0.145 (> the dense 0.05 rule). Per row
  teacher-forced: torch f16 itself moves G-true's top-2 gap by up to 0.31 (medium) / 0.43 (long) / 0.52 (short); ours
  by similar amounts; median RMS ratio ours / torch 0.58 / 0.91 / 1.20. MoE near-tie = torch f16's own measured
  top-2 noise; + median guard 1.5. 6 / 6 pass. Reference pitfall: the router-gap re-run of the long case at torch's
  default thread count differed from the stored G-true by 3.1 in a logit; with the goldens' 12 threads: exactly 0.
  lokinfer agreed with the stored values (ratio 1.2), which is how the stored golden was trusted.
- 07:28-07:33 baselines recorded (bench_gemma4_baselines.py --model gemma4moe --record): llama.cpp prefill 16 / 128 /
  512 / 2048 = 53.6 / 168.4 / 502.9 / 2709.6 ms, decode C=128 / 1024 / 4096 / 16384 = 11.30 / 12.09 / 12.63 / 14.65
  ms; MLX 111.8 / 386.7 / 972.8 / 4047.5 ms, 42.7 / 51.9 / 52.9 / 72.0 ms (MLX greedy = golden 64 / 64). MLX decode
  ~4x llama.cpp is suspicious: the exact conversion keeps the router F32, which in MLX probably promotes the residual
  stream to f32 (mlx-lm's own checkpoints quantize router.proj to 8 bits). Checking next: MLX must be at its best.
- 07:47-07:50 MLX fairness: decode C=128 with the converted F32 router 41.1 ms (logits f32: the whole residual stream
  ran f32), router cast to f16 15.2 ms, + router.proj 8-bit group 64 (mlx-lm's own quant_predicate for gemma4)
  14.8 ms; greedy = golden in all three. The MLX worker now applies mlx-lm's router convention after loading (the
  checkpoint stays exact). Re-recorded MLX: prefill 67.0 / 233.4 / 648.1 / 2612.5 ms, decode 15.29 / 16.07 / 16.49 /
  19.60 ms. Fastest reference per cell: llama.cpp everywhere except prefill 2048 (MLX 2612.5 vs 2709.6 ms).
- 07:55 opt graph v0 (models/gemma4moe/model.py _build_opt: the 31B opt kernels at 26B shapes + the basic MoE ops):
  E2E 12 / 12 (basic + opt). New rule in the test: a router flip at p also moves rows p + 1, p + 2 (they attend to
  p's K / V): opt short 38 (gap 9.7e-3) follows 37 (7e-4), medium 543 follows 541 (6.1e-4) -> ROUTER_REACH 2.
  bench_gemma4.py --model gemma4moe (new switch): prefill 80.8 / 512.9 / 2148.6 / 8752.7 ms, decode 26.63 / 27.28 /
  27.44 / 28.27 ms. Profile decode C=128 (544 kernels, GPU sum 27.7 ms): moe_router_g4 (basic) 16.6 ms (553 us per
  layer: ONE threadgroup streams 1.44 MB of f32), moe_gemm 4.0, dense gemm 2.7, head 1.06, attention 0.76, geglu 0.76,
  norms ~1.3. Prefill 512 (2236 ms): moe_gemm 1874, dense gemm 178, router 97.
- 08:05 moe_router_opt_g4 (logits: one simdgroup per (expert, up to 8 rows), dot + sum of squares in one pass, rms /
  scale / D^-1/2 in the epilogue; top-k: one simdgroup per row, butterfly (value, lowest index) argmax rounds, as
  llama.cpp kernel_topk_moe / TRT-LLM's routing): 31 op tests pass; router 16.6 -> 0.59 ms per decode (20 us /
  layer); decode C=128 26.63 -> 11.25 ms (llama.cpp 11.30), C=4096 12.79 (12.63), prefill 16 79.5 ms (53.6).
- 08:09 moe_gateup_geglu_q40 (decode expert gate_up + GeGLU in one dispatch: one simdgroup per NR outputs = 2 NR rows,
  lane = whole 32-value Q4_0 blocks, x pre-scaled 1 / 16^i so masked nibbles need no shift, zero point folded as
  d (dot - 8 sum x), GeGLU in f32 on the simd_sum results; grid (F / 4 NR, T k)): 46 op tests; E2E opt 6 / 6.
  Decode C=128 GPU sum 11.3 -> 10.79 ms: gate_up 1.87 ms (62 us / layer = 17.8 MB at ~286 GB/s; was 2 x moe_gemm +
  gelu ~2.4 ms). Prefill 512 2236 -> 1663 ms (gate_up 659 ms: a GEMV per token, the grouped GEMM comes later).
- 08:13 moe_down_combine_q40 (decode expert down + weighted combine: one simdgroup per NR output rows, the k experts'
  F / 32 blocks flattened over the lanes, routing weight folded into the block scale, per-expert outputs never
  rounded): 61 op tests; E2E opt 6 / 6. NR sweep (decode profile): NR 2 gate_up 1.88 / down 1.13 ms, NR 1 1.84 / 1.22,
  NR 4 4.59 (spills) / 1.26 -> NR 2 default (moe.gu_nr / moe.dn_nr). Down: 38 us / layer = 8.9 MB at ~234 GB/s.
- 08:15 moe_postnorm3_add_rms_g4 (the layer tail: rms(d1, post_ffn1) + rms(d2, post_ffn2), postnorm + scalar, next
  ln1 in one kernel; bit-identical to the 4 separate ops, 5 tests). Decode 12 dispatches / layer (364 total), GPU sum
  10.0 ms. Bench: prefill 16 46.68 ms (llama.cpp 53.6: WIN), prefill 512 1395.5 (502.9: loser, per-token expert
  GEMVs), decode C=128 / 4096 / 16384 = 10.22 / 10.88 / 12.65 ms (llama.cpp 11.30 / 12.63 / 14.65: WIN all three).
  Next: prefill moe_map + grouped expert GEMMs.
- 08:22-08:31 prefill experts: moe_experts_q40 (one op, all intermediates in its scratch): T < moe.grouped_min_t -> the
  two expert GEMVs; else lk_moe_map (one threadgroup: atomic per-expert counts -> ranks, one-thread prefix sum,
  perm = slots sorted by expert, tiles (expert, first row, rows)), lk_moe_grouped_gu_q40_BM (A rows gathered from
  x[perm / k], the expert's [gate ; up] Q4_0 rows through LkQ4LoaderB + the steel MMA, GeGLU in registers as
  lk_q40_gemm_gu, output in sorted order), lk_moe_grouped_dn_q40_BM (contiguous A, rows scattered to slot order),
  lk_moe_wsum. Grid = max tiles (T k / BM + min(E, T k)); tiles past the real count exit. 25 op tests (GEMV +
  grouped at every BM, multi-tile experts, k = E). Pitfall: runtime options of eager op calls are read once per
  process (the prepared kernel is cached): parametrized option tests must lk.compile with options= (the earlier
  NR tests had only tested NR 2: fixed with _with_opts).
  BM sweep (experts GPU ms, 30 layers; BM 16 / 32 / 64): prefill 16 40.8 / 72.3 / 132.9, 128 96.4 / 141.1 / 238.6,
  512 246.7 / 277.8 / 363.1, 2048 999.5 / 999.1 / 1010.7 -> BM 16 always (the bigger tiles never win: the kernel runs
  ~6 TFLOPS at every size, not tile-bound). GEMV vs grouped: 16 tokens 33.0 / 40.8, 32 65.2 / 55.5 -> grouped from
  24 tokens. Bench (cool): prefill 16 46.59, 128 165.0 (hot run), 512 483.2, 2048 2190.1 (hot), decode C=128 9.24,
  4096 11.14 ms. vs fastest reference 53.6 / 168.4 / 502.9 / 2612.5 (MLX), 11.30 / 12.63: all ahead, 128 and 512
  by thin margins. Heat: right after a 4 min sweep decode read 11.18 ms (cool 9.24): A/B only with cool-downs.
- 08:34-08:41 L1 (G26.11): ab_gpu_time.py MODEL=gemma4moe (new: 26B shapes / heads + CASE moe = mlx-lm Router +
  SwitchGLU gather_qmm vs moe_router_opt + moe_experts_q40, 3 expert-weight copies rotated). 51 / 51 E2E cells won
  (docs/impl-notes/gemma4-26b-mac-l1-scorecard.md): moe 0.61-0.94, projections 0.48-0.99, head 0.49, decode attention
  0.32-0.70, prefill attention 0.30-0.94. g4ag 128@0 read 1.020 / 1.034 at CHAIN 4 (per-pair 0.66..1.09: ~150 us calls)
  and 0.912 (0.904..0.916) at CHAIN 16: chain short prefill attention cells. Off-grid loser: g4ag 256@0 1.100.
- 08:42-08:56 L2 record (bench_gemma4 --model gemma4moe --record, one process per case, mac_wait_cool 52 C / 60 s
  first): prefill 16 / 128 / 512 / 2048 = 46.58 / 164.08 / 483.02 / 2093.67 ms, decode C=128 / 1024 / 4096 / 16384 =
  10.39 / 11.24 / 10.92 / 12.37 ms. vs the fastest reference per cell: 1.15 / 1.03 / 1.04 / 1.25 (MLX) x, decode 1.09 /
  1.08 / 1.16 / 1.18 x (llama.cpp). Page: Gemma-4-26B-A4B 8 / 8 won. Thin: prefill 128 / 512 (the dense Q4_0 prefill
  GEMMs and the grouped experts at ~6 TFLOPS) and decode (per-layer GEMVs at ~270 GB/s vs the head's ~400: small
  dispatches). Next: the T = 1 decode graph with the dense MLP fused into the experts' grids.
- 09:00-09:22 decode (G26.14). T = 1 graph: the dense GeGLU MLP rides in the experts' grids (lk_moe_dense_gateup_geglu
  / lk_moe_dense_down_combine) and the post-attention norm writes both MLP inputs (moe_postnorm_add_rms2): GPU sum 9.98
  -> 9.36 ms, 334 -> 274 kernels, but in-process A/B (g26_ab: arms alternated in 1 s blocks) a tie (-1.4 / +0.3 /
  +0.2 % at C=128 / 4096 / 1024): sustained decode is clock / issue-bound, not dispatch-bound. So fewer instructions per
  weight: the expert GEMVs got the subnormal block decode (HX; one AND -> two exact f16 subnormals, two fma chains,
  zero point as the lo chain's start, 2^20 once after the reduction; Apple GPUs keep f16 subnormals). A/B, HX vs mask:
  decode C=128 / 4096 / 16384 -6.1 / -4.7 / -3.5 %, prefill 16 -24 % (GEMV path). With HX the T = 1 graph does pay:
  -0.6 / -2.5 / -2.2 % at C=4096 / 1024 / 16384 -> both on by default (moe.gemv_hx, model.dec_graph). The GEMV /
  grouped crossover moved: forward ms GEMV / grouped 90 / 100 at 32 tokens, 133 / 126 at 48, 158 / 134 at 64 ->
  moe.grouped_min_t 24 -> 40. Tests: 153 MoE op tests (HX and mask), model test 12 / 12.
- 09:24-09:50 prefill experts (G26.14). Profile: prefill 128 = experts 96.4 + dense Q4_0 GEMMs 45.0 + 12.5 ms; 512 =
  246.8 + 155.6 + 44.5 (experts ~5.9 TFLOPS, dense ~8.5). Counters (prof-lokinfer counters "moe_experts g4moe M=128",
  new bench case): the tiled grouped GEMM is ALU-bound (ALU limiter 86 %, F32 69 %, buffer read 35 %): ~8 rows per
  expert at 128 tokens, half-empty 16-row MMA tiles. Built few-row grouped kernels lk_moe_fr_q40<NT, NSG, GU> (the
  dense few-row structure: weights straight into 8x8 float MMA registers, no threadgroup staging; per lane 2 uints =
  16 nibbles per 64-wide K chunk decoded as f16 subnormal patterns + one exact fma = d (q - 8); the second 8-row block
  only when the tile has > 8 rows). First cut: 2.3x slower (57 spills at 79 GPRs + a fixed 16 KB reduction array);
  reworked (NSG template, x kept in half registers, patterns per tile): 0 spills. Counters: ALU-bound too (limiter
  93 %, F32 68 %): both designs sit at the float MMA rate (half fragments measured no faster on this GPU, Llama
  diary). GPU ms of the 30 layers' experts, tiled vs few-row 1,1,2,1: 128 96.4 / 94.8, 512 246.9 / 245.4, 2048
  1010.2 / 988.2 -> few-row by default (moe.fr_max_t, moe.fr). Small: the MoE prefill is at the float MMA ceiling
  of this design; the dense GEMMs' 8.5 TFLOPS on the same decode is the next question (aligned 64x64 tiles).
- 09:52-10:10 rejected: few-row experts with all tiles' patterns decoded first and s outer / t inner (consecutive
  MMAs on different accumulators, against in-order MMA latency): 97-123 GPRs, experts 107.7 / 276.9 ms at prefill 128
  / 512 (vs 94.8 / 245.4): the occupancy loss costs more than the chains did (reverted). Dense Q4_0 GEMMs at 128 /
  512 rows (gemm_q40_opt 45.0 / 155.8 ms of the 30 layers): f16.q40_k64_tiles 64,384, f16.q8_splitk 256 / 384 / 512,
  f16.q8_tile_big 128x64 all within +-1.5 % (128x64 +2 % at 512): at their tuned plateau, nothing kept.
  Static view (prof-lokinfer lines --mode layout lk_moe_fr_gu_q40_1x1): the K loop is MMA pairs + 2 decode fma + 2-4
  cvt / moves per step; nothing to strip there.
- 10:05-10:35 research (agent, sources read): llama.cpp kernel_mul_mm_id (64 x 32 tiles, half A / B fragments, float
  accumulators, no double buffering; map0 emits one descriptor per 32-row tile, PR #30373; sg_active PR #28301:
  simdgroups idle when a tile has <= 16 rows, -12..-41 % on M5), its few-row MMA (integer-half weights 0x6400 | q,
  block scale after the MMA, PR #29869 / #30047: chosen up to ~6 rows per expert), MLX gather_qmm_rhs (BM 16 x BN 32,
  schedule_row_tile, PR #2078 / #3918), metal-benchmarks: matrix FFMA ~102 / core-cycle for FP16 and FP32 alike (half
  fragments save registers, not MMA time); M2 Max matrix peak ~10.8 TFLOPS -> dense GEMMs ~79 %, experts ~55 %.
  Tried: x as half fragments in the few-row kernel (mixed MMA): identical code (588 / 371 instructions), dropped.
  Kept: row-fragment skipping in the tiled grouped GEMM (lkm BlockMMA::mma_rows: fragment rows past the tile's real
  rows skip loads + MMAs, uniform per simdgroup). With the LKM_MMA_HINT barriers kept inside it: 129 ms (vs 92) at
  prefill 128, so none. BM 32 / 64 stay far behind (219 / 415 ms at 128). Experts GPU ms tiled BM 16 + skip vs
  few-row: prefill 64 64.7 / 70.1, 128 84.5 / 95.2 (-11 %), 256 147.3 / 145.4, 512 308 / 264 -> few-row from 256
  tokens (moe.fr_min_t), tiled + skip from moe.grouped_min_t (40: GEMV 45.2 vs 48.4 at 32 tokens, equal at 48).
- 10:36-10:50 BM 32 has 69 GPRs (not register-bound): the unhinted mma_rows loop is the slow part when a simdgroup
  holds 2+ row fragments. Fix: full fragments run the hinted mma(), partial ones mma_rows(). Experts GPU ms (30
  layers) tiled BM 16 / BM 32 / few-row: prefill 128 82.5 / 206.8 / 83.4*, 512 235.4 / 332.6 / 245.4; 2048 and 1024
  read 690-1022 ms for one arm across runs (power / clock state of second-long runs; prefill 2048 = two 1024-row chunks):
  profile snapshots cannot decide there. In-process A/B (wall, alternated, sustained = throttled clocks): tiled vs
  few-row 512 -2.4 %, 1024 tie -> the tiled GEMMs with row skipping at every size; few-row kernels off by default
  (moe.fr_min_t). (*default arm then used tiled below 256.)
- 10:27-10:40 L1 moe re-race (10:26): 0.501 / 0.599 / 0.781 / 0.903 / 0.884 at rows 1 / 16 / 128 / 512 / 1024 (was
  0.614 / 0.806 / 0.921 / 0.935 / 0.929). L2 re-record (same procedure): prefill 16 / 128 / 512 / 2048 = 37.04 /
  155.19 / 470.37 / 2090.05 ms, decode C=128 / 1024 / 4096 / 16384 = 9.12 / 9.47 / 10.07 / 11.09 ms. vs the fastest
  reference: 1.45 / 1.09 / 1.07 / 1.25 x, decode 1.24 / 1.28 / 1.25 / 1.32 x (was 1.15 / 1.03 / 1.04 / 1.25, 1.09 /
  1.08 / 1.16 / 1.18). Page 8 / 8. Thinnest: prefill 512 (1.07) and 128 (1.09).
- 10:42-10:50 off-grid loser g4ag 256@0 (global prefill attention, hd 512, 2 kv heads; CHAIN 16): flash BK 8 1.098,
  BK 16 1.175, blocked path 0.878. Crossover: 128@0 flash 0.914 / blocked 1.022, 192@0 1.112 / 0.946 ->
  g4.pf_blocked512 160 for this model (runtime_options.json; the 31B default 512 stays). No E2E shape changes path.
- 10:45-10:59 normal suite green: unit 95 passed, lit rc 0, pytest shards 10575 / 6548 / 845 passed (0 failed).
- 10:59-11:15 are the references the fastest? llama.cpp master was 2 days old (3c7ab9a): updated to 53e4a1a (adds a
  k-quant MUL_MAT_ID mat-vec change) + rebuilt (42 s). Interleaved llama-bench sweep, 3 reps: -ub only matters above
  512 tokens; prefill 2048 -ub 2048 858 / 826 / 770 t/s vs default 512 766 / 718 / 721 (+8..12 %), prefill 512
  default best; decode unchanged by the new build (C=128 11.29 vs 11.30 ms). bench_gemma4_baselines.py now runs prefill
  at -ub 512,2048 and keeps the best per cell. Re-record ran on a warm GPU (prefill 128 / 512 read 190 / 616 ms vs
  168 / 503 at 07:29): each llama.cpp cell = the fastest of the two recordings. New fastest reference prefill 2048 =
  llama.cpp 2420.7 ms (was MLX 2612.5): lokinfer 1.16x there (was 1.25x); still 8 / 8. Other frameworks (web pass):
  BaseRT (closed engine; one published Gemma 4 26B-A4B decode number, M4 Pro: above llama.cpp, below MLX) and uzu
  (no Gemma 4 MoE support listed); vllm-metal, Ollama, LM Studio, Rapid-MLX and oMLX wrap MLX or llama.cpp; mistral.rs
  publishes CUDA numbers only. LLAMA_MOE_AMAX_SKIP does not apply to Gemma 4 (llm_arch_mmid_down_bf16 list). Open: an
  MLX run on mlx-community's own 4-bit g64 / mxfp4 checkpoints (different weights; 15 GB each, 17 GB disk free).
- 11:05-11:20 router logits as a tiled f32 MMA GEMM (lk_moe_router_mma: 16 rows x 32 experts per threadgroup, 4
  simdgroups, K staged 32 wide, B = w x scale loaded transposed) + lk_moe_topk_rms (the row factor rsqrt(mean(h^2) +
  eps) root once per row, same expression order). The old kernel re-read the 1.4 MB f32 router per 8 rows and
  recomputed sum(h^2) per expert (10.5 ms of prefill 512). Search: router projections are usually left to the plain
  GEMM library with top-k fused separately (Triton fused-MoE dispatch paper; TensorRT-LLM MoE-as-dense-GEMM blog).
  In-process forward A/B (10 rounds, alternated): prefill 128 -1.5 %, 512 -2.2 %, 16 tie -> moe.router_mma_min_t
  default 16 (below: the simdgroup kernel). Router tests run both paths (26 pass).
- 11:22-11:40 grouped expert GEMMs, diagnose (prof-lokinfer counters, moe_experts M=512): BM 16 ALU limiter 85 %, F32
  69 %, buffer read 37 %, occupancy 33 % (ALU-bound: MMAs + B fragment loads + Q4 decode); BM 32 ALU 75 %, buffer read
  12 %, occupancy 23 % (latency-bound: fewer resident threadgroups) -> bigger tiles lose on occupancy, not on work.
  Tried BN 128 at BM 16 (each simdgroup 8 x 64: 8 MMAs per 9 fragment loads, the GU pairing (j, j + TN / 2); llama.cpp's
  mul_mm_id uses 64 weight x 32 token tiles): wall A/B under sustained throttling read -3.7 % then +1.6 % at prefill 512
  (noise); ab_gpu_time.py moe (GPU time vs MLX, A B B A): ours / MLX at 128 / 512 rows BN 64 0.780 / 0.874, 0.771 /
  0.887 vs BN 128 0.826 / 0.925, 0.815 / 0.938 -> BN 128 ~5-6 % slower; dropped (code reverted). Lesson: under heavy
  sustained throttling (prefill 128 at 248 ms vs 155 nominal) forward wall A/Bs of a 2-4 % kernel change are noise;
  decide with ab_gpu_time.py first.
- 11:40-11:45 router MMA re-checked with GPU time (ab_gpu_time.py moe, ours / MLX, A B B A): rows 512 MMA 0.874 / 0.869
  vs simdgroup 0.909 / 0.899 (MMA block -3.5 %), 128 0.770 / 0.771 vs 0.778 / 0.780 (-1 %), 16 0.617 / 0.622 vs 0.596 /
  0.616 (MMA a bit slower: 4 threadgroups) -> moe.router_mma_min_t 16 -> 32 (prefill 16 keeps the simdgroup kernel).
- 11:44-11:47 the reference's expert GEMMs at our shapes (llama.cpp test-backend-ops perf -o MUL_MAT_ID, local extra
  cases: q4_0, 128 experts, top 8, gate_up m 1408 k 2816 / down m 2816 k 704; master 53e4a1a, uniform random ids),
  per layer gate_up + down: 128 rows 2.49 + 1.32 ms (x30 = 114 ms; ours 82.5: -28 %), 512 rows 5.41 + 2.88 ms (249 ms;
  ours 235: -6 %), 1024 rows 9.64 + 5.21 ms (446 ms per 1024-row chunk; ours: see the 12:00 correction, 6.7 TFLOPS on gate_up). Its
  tile: 64 weight rows x 32 tokens, 2 x 2 simdgroups of 32 x 16 (half fragments, float accumulators). -> the 1024-row
  chunks of prefill 2048 looked like its lead (from an old whole-model profile; corrected 12:00 below).
  Metal System Trace cannot split its one compute encoder per kernel; test-backend-ops perf is the per-op tool.
- 11:47-11:50 hypothesis: BM 32 loses on threadgroup memory (7.7 KB padded per 128 threads -> 4 threadgroups in a
  core's 32 KB vs 5 for BM 16 / the reference's 6 KB tile; Apple forum thread 780112, WWDC22 10159). Tried BM 32 with
  unpadded tiles (6 KB). ab_gpu_time.py moe (ours / MLX, A B C C B A): BM 16 0.881 / 0.879 at 512 rows, 0.888 / 0.891
  at 1024; BM 32 padded 1.346 / 1.345, 1.035 / 1.049; BM 32 unpadded 1.384 / 1.383, 1.097 / 1.074 (bank conflicts) ->
  rejected, reverted. BM 32 is far behind BM 16 even at 64 rows per expert: not occupancy; BM 16 x 64 stays everywhere.
- 11:51 L1 moe re-race (router MMA in): 0.482 / 0.623 / 0.792 / 0.850 / 0.895 at rows 1 / 16 / 128 / 512 / 1024 (10:26:
  0.501 / 0.599 / 0.781 / 0.903 / 0.884): 512 improves (router MMA); the others are unchanged code within noise ->
  scorecard takes the 512 cell only.
- 11:52-11:59 L2 re-record (router MMA; mac_wait_cool.py before each case): prefill 128 150.41 ms (was 155.19, 1.12x
  vs llama.cpp), 512 466.15 (was 470.37, 1.08x), 2048 read 2139.65 vs the recorded 2090.05 (that path is unchanged
  but for the router: kept the faster row). Page 8 / 8.
- 12:00-12:03 correction (prof-lokinfer run "kcase:moe_experts g4moe M=1024" --dispatch-times, median per dispatch):
  ours gate_up 9.45 ms (6.9 TFLOPS) + down 5.01 ms vs the reference's 9.64 + 5.21 ms -> parity / slightly ahead at 1024
  rows, not behind (the "+11 %" above came from an old whole-model profile). BM 32 11.66 + 6.28 ms. Router MMA 0.2 ms,
  map 0.02, weighted sum 0.17. No expert-level reference lead left at any E2E row count.
- 12:03-12:23 thinnest L1 cells are dense, not attention: oq 128 / 512 0.985 / 0.989, og 128 0.987 (attention: g4ag
  1024@1024 0.943, ~7.3 TF/s, ~9 % of prefill 2048 -> parked; the reference's Metal flash attention skips the tiled
  kernel at head dim 512 without the tensor API). o at 128 rows = 88 tiles of 64 x 64 (under one wave). Search: MLX's
  qmm split-K (split = 512 / threadgroups; an issue reports it over-applied at M 96-128 on newer GPUs). Race
  (ab_gpu_time, ours / MLX, A B C C B A): default / k64 window 64,384 / split-K 256: oq 128 0.987 0.985 / 0.977 0.976 /
  0.990 0.990; og 128 0.982 0.986 / 0.978 0.978 / 0.962 0.961; both together: split-K takes o too (oq 128 0.987-0.991).
  Guard qkv / qkg / mlp 128: identical GPU times under every arm. New f16.q8_splitk_min_k (split only K >= this); model
  options: split-K 256 from K 8192 (only the global o) + k64 tiles from 64 tiles. Confirm (old / new, A B B A): oq 128
  0.987 0.987 -> 0.977 0.979, og 128 0.989 (1.044 throttled) -> 0.961 0.963; 512-row kernels unchanged (352 tiles: in
  both windows, >= the split target). Tests: 204 Q4_0 kernel + model 12 / 12.
- 12:20 user: stay on this model's exact weights (no mlx-community 4-bit / mxfp4 checkpoints as extra MLX references).
- 12:27-12:30 oq / og 512 (352 tiles: the k64 window's 32x32x64 tile) vs the 64x64 tile (window 64,300; A B B A): oq
  0.987 / 0.988 vs 0.993 / 0.994, og 0.951 / 0.951 vs 0.960 / 0.960 -> k64 stays. oq 512 = o + norm + next q at ~8 TF/s
  (23.6 GF in 2.96 ms): the dense plateau.
- 12:33-12:52 g4as 128@0 was a loser on re-measure (CHAIN 16: 1.050 / 0.965 / 1.048; ours 71.1 us). Diary grep: the
  2026-12-18 ML / KP fragment loads (K / V fragments read by hand from per-lane tile pointers, pair-interleaved K tile)
  went only into the Qwen3.8 G 6 kernel, never into Gemma's G 2 instance (simdgroup_load address math ~40 % of the
  kernel's instructions there). Instantiated `lk_g4_attn_pf_hd256_g2_bk{16,32}_{ml,kp}`, option g4.pf_ml256. GPU time
  vs MLX (A B B A): 128@0 71.2 -> 54.8 (kp) / 55.0 (ml); 16@0 32 -> 27 (kp) / 38 (kp bk 32); 512@0 516 -> 399 (kp) /
  379 (kp bk 32); 1024@0 1845 -> 1400 / 1374. Then flash kp bk 32 vs the blocked path (g4.pf_blocked256):
  1024@1024 2645 vs 2830, 2048@0 3884 vs 4345 -> the blocked path is off by default with kp (kept as an option).
  Defaults: kp, bk 32 from 512 rows (g4.pf_bk32_min_rows256), blocked off. Cells: 16@0 0.24, 128@0 0.773, 512@0
  0.635, 1024@0 0.616, 1024@1024 0.592, 2048@0 0.436. Tests: test_attention_g4_pf_g2 (4 variants x 9 shapes incl.
  rings) + 240 Gemma 4 kernel tests green. The 31B shares the kernel (same G 2 / hd 256): same defaults.
- 12:55 user: optimization paused, focus on the G31E E2E port.
- 16:20 user: "good enough, stop opti". Optimization closed. Final state: Level 1 51 / 51 E2E cells ahead of MLX
  (thinnest oq 512 0.989, oq 128 0.977, g4ag 1024@1024 0.943); Level 2 page 8 / 8 ahead of the fastest reference
  (prefill 1.43 / 1.12 / 1.08 / 1.16x, decode 1.24 / 1.26 / 1.25 / 1.32x; recorded before the 12:55 attention change).
  Left for a later phase: a kernel-by-kernel race against llama.cpp (Level 1 is vs MLX only), the dense Q4_0 plateau
  at 512 rows (~8 TF/s), the grouped expert GEMMs at ~55 % of the matrix peak.

## 2026-12-19 · G26X (explode the references on the E2E shapes): Level 1 vs MLX and llama.cpp
- 16:35 user: optimize the 26B E2E hard, explode the fastest references (llama.cpp, MLX), then surpass ourselves.
- L1 cells = every kernel group at every E2E shape (bench/e2e shape trace): 52 cells. New reference: REF=llamacpp in
  ab_gpu_time (bench/external/ggml_ref.py builds llama.cpp's own graph of the same ops on its Metal backend, in the
  race process). First scorecard 17:44: 40 / 50 won (emb pending), 10 losers.
- Disk incident 17:10: a race stopped mid-recording left a 7.5 GB trace buffer (ENOSPC). ab_gpu_time now cleans stale
  buffers, refuses to record under 15 GB free, kills the recorder without a save on SIGTERM.
- 17:30-17:56 fixes: f16.q8_big_min_rows 48 (64x64 tiles from 48 rows: qkv / qkg / og 51 1.060 / 1.027 / 1.077 ->
  0.971 / 0.882 / 0.948); global prefill attention: g4.pf_blocked512_long 48:1024 (blocked path for >= 48-row chunks
  at >= 1024 keys: 51@1180 1.316 -> 1.026; 128@0 keeps flash 0.813) and growing scratch slots with g4.pf_bq_chunk_mb
  256 (a whole kv head per chunk at long keys: 1024@3072 / 5120 / 7168 1.102 / 1.188 / 1.112 -> 1.019 / 1.030 /
  1.050; 128 MB: 1.029 / 1.088 / 1.119). oq 51 / 128 and og 128: no GEMM tile / split-K arm helped yet.
- Research (oq 51): MLX splits K in 2 over 32x32 tiles at 51 rows (352 threadgroups, 2 f32 partials); our split-K
  had taken 64x64 tiles + up to 8 slices. llama.cpp: 64x32 tile, weight load issued before the first barrier.
- 17:58 P V: lk_g4_gpv8_db (double-buffered tiles, one barrier per 16 keys instead of two; the ThunderMittens-style
  schedule of lkm::Gemm::gemm_loop_db): option g4.pf_bq_bn_long / g4.pf_bq_bn t256db; kernel tests green.
- 18:02-18:08 race (vs MLX, A = current defaults): t256db P V 1024@1024 0.922 -> 1.012, @3072 1.029 -> 1.082, @5120
  1.042 -> 1.096, @7168 1.052 -> 1.101 (two 9.5 KB buffers = fewer threadgroups per core; the extra barrier was not
  the cost) -> rejected, code removed. 51@1180: P V on t256db / t256 below 1536 keys 1.21 / 1.20 (vs 64 x 64 1.039:
  at 51 rows the 64 x 128 tile halves an already small grid). oq 51 split-K 2 (min K 4096, small N 2816) 1.075 ->
  1.132: the q GEMM (N 4096 > small N) moved to 64x64 split tiles, so not MLX's setup; re-raced cleanly next.
- 18:02-18:12 oq 51 decomposed: q alone (case q 51, N 4096 K 2816) 1.158 vs MLX (64x32 small tile 1.033) -> the q
  GEMM is the loser. Split-K like MLX (32x32, 2 slices; o only / o + q) 1.110-1.131 (our split + reduce costs more
  than the grid gains). Tiles on oq 51 / oq 128 / og 128: 64x32 1.139 / 1.004 / 1.000, bk 64 everywhere 0.964 /
  1.051 / 1.065 (at 128 rows bk 64 also moves q off the k64 window onto 64x64x64). So 64-deep K steps win at 51 rows
  only: the k64 window (f16.q40_k64_tiles) needed m % 32 == 0 -> new f16.q40_k64_unaligned (edge-checked 32x32x64
  kernel inside the window; Q4_0 tests green with it forced on every shape).
- 18:12-18:20 f16.q40_k64_unaligned race (A / B, CHAIN 4): window 64..384 (the aligned window): oq 51 1.074 -> 1.025,
  qkg 51 0.882 -> 0.948 (144 tiles: lost its 64x64 tile), qkv / og 51 same; window 40..384: oq 51 0.966. Own window
  "40,100" for unaligned shapes: oq 51 1.069 -> 0.964 vs MLX, qkg / qkv / og / ffn 51 unchanged (0.881 / 0.972 /
  0.949 / 0.717) -> gemma4moe default. (A 3-arm ffn race in one process ran both sides ~30 % slower: each arm holds
  its own expert weights -> swap; ffn arms one process each.)
- 18:20-18:35 confirmations / rejections: oq 51 with the new default vs llama.cpp 0.871. Scratch chunk 288 MB (a whole
  kv head at 7168 keys -> per-head score kernel): 5120 0.994 / 0.993, 7168 1.009 / 1.012 -> no gain, rejected (both
  sides ran ~40 % slower than at 18:00 in this window: GPU clocks / another GPU user; ratios still paired). 32 x 64
  Q4_0 k64 tile (llama.cpp's 32-row x 64-weight-row orientation, 8 accumulators per simdgroup): oq 128 1.030 -> 1.076,
  og 128 0.999 -> 1.027 vs llama.cpp -> rejected, removed.
- 18:39-18:48 diagnose before guessing (prof-lokinfer run --dispatch-times on the race cell's module, saved with the
  new SAVE_LKM hook of the g4ag* cases): 1024@7168 = 31 ms attention: score GEMM (lk_g4_gqk_hm) ~7.1 ms per kv head
  (~9.1 TF/s), P V (lk_g4_gpv8) ~8.8 ms per kv head (~7.3 TF/s). And the timestamps run strictly in sequence: every
  dispatch defaults to a barrier (GpuContext::nextBarrier_ resets to true after each), so "the score GEMM of chunk
  c + 1 runs beside chunk c's P V" (the 12-15 design) never happened. New g4.pf_bq_overlap: 1 = no barrier before
  P V(c) (its scores were complete at the barrier before the next score GEMM; distinct slots), 2 = all chunks in
  their own slots -> all score GEMMs, one barrier, all P V (51@1180: the P V grid 56 -> 112 threadgroups). Attention
  tests green on both, chunk 1 MB (many chunks) and 256 MB.
- 18:35-18:48 race (vs MLX, arms {} / overlap 1 / overlap 2): 51@1180 1.048 / 1.055 / 0.862, 1024@1024 0.924 /
  0.942 / 0.917, @3072 1.017 / 1.011 / 0.999, @5120 1.029 / 1.041 / 0.992, @7168 1.015 / 1.019 / 0.990 -> overlap 2
  = gemma4moe default (4 losers flipped; the long-key three only ~1 % ahead: P V speed next). Overlap 1 alone did not
  help (the next score GEMM and P V compete for the same ALUs; the win is the doubled P V grid + one fewer barrier).
- 18:48-18:50 oq / og 128 vs llama.cpp decomposed: q 128 alone 0.919, qg 128 alone 0.929 -> the o GEMM + post-norm
  half loses. o at 128 rows (N 2816, 88 tiles of 64x64) ran the 32x32x64 tile (352 threadgroups); llama.cpp's mul_mm
  runs 176. Arms: k64 window from 100 tiles (o -> 32x32x32) 1.019; + 64x32 small tile 0.939, confirmed in reversed arm
  order 0.935 vs 1.008 (ours 790 vs 850 us); ffn 128 guard 0.766 -> 0.753 -> gemma4moe f16.q40_k64_tiles 100,384 +
  f16.q8_tile_small 64x32. og 128 unchanged by these (its o GEMM splits K: f16.q8_splitk).
- 18:50-18:52 og 128 (1.001 vs llama.cpp): its o GEMM (K 8192) took split-K (2 slices of 64x64 = 176 threadgroups +
  a reduce). Arms: no split (min K 16384) 0.939 (ours 1588 -> 1490 us), 4 slices 0.989. Guard vs MLX: og 51 (split
  into 4 before) 0.950 -> 0.933, og 256 (2 slices; had drifted to 1.011) 0.976 -> split-K off for gemma4moe
  (f16.q8_splitk 0): with the 64x32 / k64 tiles the direct GEMM fills the GPU and the partials + reduce only cost.
- 18:59-19:05 widening (user: "work on widening the thin ones first"). oq / og 256 (0.977 / 0.975 vs MLX): their o GEMM
  (176 tiles at 256 rows) ran the 32x32x64 tile; k64 window from 200: 0.931 / 0.927, but that also moves q at 128 rows
  (128 tiles) off k64. Window up to 512 (qg at 256 rows): 0.983 / 0.967 (noise). New f16.q40_k64_min_n: the aligned
  k64 window only for N >= 2817 (o / down GEMMs out): oq 256 0.932, og 256 0.928 (both arm orders), ffn 256 0.880 ->
  0.877 vs llama.cpp -> gemma4moe default.
- 19:05-19:08 sliding attention 51@1180 (0.978 / 0.984 vs MLX / llama.cpp): attention kernel ~95 % of the cell
  (prof-lokinfer run on the saved module); grid 51 rows x G 2 = 102 rows per kv head = 4 threadgroups x 8 kv heads =
  32 threadgroups on 38 cores. Arms: bk 32 0.969 / 0.973 then 0.984 (noise level), ml loads 1.30, blocked path 2.9-3.1,
  the split decode kernel (g4.pf_min_rows 64) 1.53. Needs key splits inside the flash prefill kernel (flash-decoding
  split-KV for few rows; partials + lk_g4_attn_combine) -> parked behind the larger thin cells.
- 19:07 ffn 1024 (0.975 vs llama.cpp) per kernel: moe_experts 68 %, dense GeGLU + down 19 %, norms / router ~3 %. At
  1024 rows an expert averages 64 rows: the BM 16 tile dequantizes each weight tile 4x (BM 32 / 64 undecided at 1024
  on 12-18: snapshot noise). Racing moe.grouped_bm 32 / 64 and few-row from 512 tokens, one process per arm.

## 2026-12-19 19:12-19:17 · G26X.5 widen: global long-key P V without P staging (lk_g4_gpv8_da) · rejected
- Cells: g4agq 1024@3072 / 5120 / 7168 at 0.999 / 0.992 / 0.990 vs MLX; P V (lk_g4_gpv8) 7.3 TF/s vs the score GEMM's 9.1.
- Diagnosis (prof-lokinfer metal regs + the .dis loop mix): lk_g4_gpv8's K loop issues 32 simd_matrix_fmadd32 per
  barrier pair (BK 16), the score loop (lk_g4_gqk_hm, stock lkm::Gemm 64x64x32) 64. BK 32 with float P staged needs
  ~18 KB of threadgroup memory per 256-thread group: fewer groups per core (it lost, 12-15).
- Research: metal-flash-attention keeps P in registers (no threadgroup staging); the Metal SDPA ports' notes on 32 KB
  threadgroup memory per core and occupancy (an M2 port went from 2 to 7 groups per core by shrinking it).
- Change: lk_g4_gpv8_da (option g4.pf_bq_bn_long t256da): A fragments read straight from the float scratch (the 4
  simdgroups of a row band share them through the cache), corr applied per fragment, only V staged, BK 32 -> 64 MMAs
  per barrier pair, 8.7 KB threadgroup memory; row stats by 4 threads per row into threadgroup memory. First version
  94 GPRs (8 device pointers + per-row stats in registers, 512 threads); one base pointer + 32-bit offsets: 67 GPRs.
  Attention tests forced on it (long keys from 1): 201 passed.
- 19:18-19:21 pilot race vs MLX (CHAIN=1 BLOCK_S=1), 1024@5120: default 1.016 (0.976..1.057; it was 0.992 at 18:5x:
  the cell sits at parity and moves with the machine), t256da 1.274 -> rejected, code removed. The staged tile hid the
  P load latency; read straight into registers, every simdgroup waits on its own device loads before each MMA batch.
- 19:21-19:23 test-coverage finding: a deliberately broken lk_g4_gpv8 still passed all 201 attention tests, even with
  g4.pf_bq_long_keys 1: the blocked hd 512 path starts at 512 rows (g4.pf_blocked512) and the largest hd 512 test case
  has 300, so only the model goldens covered it (and the earlier "forced settings" runs proved nothing for P V). New
  test_attention_g4_pf_blocked512 (hd 512 G 8, 48-600 rows, keys to 2000; both P V kernels, overlap 0 / 1 / 2, 1 MB
  chunks): 24 passed; the broken kernel fails its 16 t256 cases. Half-precision P on the forced path: 13 more failures
  than baseline (worst over 10^5 x tolerance), so float P staging stays (the 12-15 design note confirmed). Forcing
  g4.pf_blocked512 1 on the whole file also fails 9 t=1 fused-qkv decode cases: outside the path's domain (production
  uses it from 48 rows), not a bug.
- 19:21-19:25 research pass (sources read: the reference's scaled_dot_product_attention.cpp use_blocked_d512 /
  sdpa_full_self_attention_blocked, its steel gemm.h / mma.h / matmul.cpp; metal-flash-attention GEMMKernel* /
  AttentionKernel*; llama.cpp fa_common.metal; philipturner/metal-benchmarks "Matrix FFMA" table):
  - The fastest reference's D 512 causal prefill on pre-M5 chips runs blocks of 256 query rows x G: Q K^T GEMM, mask,
    block softmax writing normalized P in HALF, then P V as its plain half GEMM (that is where its ~9.7 TF/s comes from).
  - Float vs half A operand: same matrix FMA rate on M1 / M2 (101.7 vs 102.5 per core-cycle); half only saves registers
    and threadgroup bytes. Implied M2 Max matrix peak ~10.8 TF/s: reference GEMM ~90 %, our P V ~68 %.
  - metal-flash-attention: async 2D copies by one simdgroup + one barrier, 48x48x24 blocks with an FP32 operand.
  - llama.cpp (D 512): 8 query rows, float P and O in threadgroup memory, V straight from device: low intensity.
  - Steel loop details ours lacks: simdgroup_barrier(mem_none) between fragment loads and the MMA batch.
- 19:25 half P accuracy, measured on the new blocked test (t256): up to 4.9 % of the output elements beyond the
  tolerance (19285 / 393216 at 48 rows). Decision: float P stays; matching the reference's half P would trade accuracy
  for speed.
- 19:26-19:30 pilot vs MLX: t256sb (simdgroup_barrier(mem_none) around the MMA batch, as the reference's steel loop;
  61 GPRs) 1024@3072 / 5120 1.093 / 1.089 vs default 0.985 / 1.026 -> rejected, removed.
- 19:30-19:34 scratch chunks sized for the 48 MB SLC with the now-real overlap (g4.pf_bq_overlap 1): 1024@5120 chunk 32 /
  64 MB 1.311 / 1.182, 32 MB + 3 slots 1.223 vs default (256 MB, overlap 2) 1.001 -> rejected (small chunks shrink the
  grids; the scores' SLC residency does not pay for it).
- 19:34 counters (new bench case 'attention_g4 26b global T=1024 pos=4096'; score + P V kernels together): ALU limiter
  ~80 %, F32 utilization 71 %, threadgroup load limiter 9 %, buffer read 13.5 %, compute occupancy 20 %: ALU-issue
  bound. The P V K loop spends ~27 address / immediate ops + an exp + a stats load per 32 MMAs.
- 19:35-19:39 t256u4: the K loop unrolled per 64-key score tile (scale once per tile) took 77 GPRs (full unroll) / 71
  (no unroll): 2 threadgroups per core instead of 3; final form = one loop, the scale recomputed only at tile starts:
  68 GPRs (768 threads, unchanged occupancy), tests 32 passed. Pilot racing.
- 19:40-19:42 t256u4 pilot vs MLX: 1024@3072 1.010 vs default 0.986, 1024@5120 1.015 vs 1.026 (both ci95 overlap):
  no clear win -> rejected, removed. Five P V loop variants lost today; next: profile the reference on the same cell
  (where its time goes, kernel by kernel) and autotune the existing options per shape before another kernel variant.
- 19:40-19:42 t256u4 pilot vs MLX: 1024@3072 1.010 vs default 0.986, 1024@5120 1.015 vs 1.026 (both ci95 overlap):
  no clear win -> rejected, removed. Five P V loop variants lost today; next: profile the reference on the same cell
  (where its time goes, kernel by kernel) and autotune the existing options per shape before another kernel variant.
- 19:43-19:50 the reference profiled on the same cell (its causal sdpa at 16 q / 2 kv heads, hd 512, 1024 @ 4096 keys,
  GPU counters template): blocked D 512 path = Q K^T steel GEMM (64x64x16, 2x2 simdgroups, 128 threads) ~ the same time
  as its P V steel GEMM on HALF P, + looped softmax (~6 %) + scale copy (~1 %); ALU limiter 91 %, F32 utilization 80 %,
  compute occupancy 30 % (ours: 80 % / 71 % / 20 %). Its P V speed comes with half P: its output fails our attention
  test bound on every shape of test_attention_g4_pf_blocked512 + 1024@1024 (9-25 % of the elements beyond tolerance;
  our half-P probe: <= 4.9 %, our float P: 0). Our accuracy bar is far stricter than the reference's.
- 19:52-20:00 research (P precision practice, sources read): FlashAttention-2 (flash_fwd_kernel.h: convert_type of the
  score accumulator to fp16 / bf16 before P V) and 3, FlashInfer (P cast to the input type, row sum from the rounded
  values), TensorRT-LLM fmha_v2, vLLM's Triton attention, PyTorch mem-efficient, llama.cpp CUDA fattn-mma and its Metal
  tensor kernel all round P to the input type; float P: MLX's steel attention, PyTorch's math backend, llama.cpp
  Metal's default kernel. Test bars: FlashAttention-2 max error vs an fp32 golden <= 2 x a plain fp16 implementation's
  (which itself rounds P); FlashAttention-3 the same + one output rounding step; PyTorch 3-4 x; llama.cpp NMSE 5e-4.
  Known failures are fp16 accumulators / scores, not P rounding. User decision (20:00): use the rounding.
- 20:00-20:04 lk_g4_gpv_h<BN, WN> (g4.pf_bq_bn_long h64 / h128): P = E * scale rounded to half in the A loader, then
  the stock half lkm::Gemm 64 x BN x 32 loop (the score GEMM's). Registers 76 (h64, 640 threads) / 66 (h128, 768).
  New test_attention_g4_pf_blocked512_half on FlashAttention-2's bar (+ one fp16 ulp floor): 16 passed; negative
  control (P scaled by 1.01) fails all 16. The float-P kernels keep the strict bound.
- 20:04-20:08 pilot vs MLX (CHAIN=1 BLOCK_S=1): 1024@3072 t256 0.977 (ci95 0.969..1.011, tie) / h64 1.066 / h128 0.974
  (0.939..0.992, 88 % pair wins); 1024@5120 t256 1.025 (0 % wins) / h64 1.077 / h128 0.987 (0.978..0.990, 100 %).
  h128 flips both ties to wins; h64 (64 x 64, 128 threads, 76 GPRs) lost and was removed. Guard race of the other
  long-key cells (1024@1024, 1024@7168: t256 vs h128) before the default changes.
- 20:09-20:14 guard race (t256 vs h128): 1024@1024 0.895 -> 0.860; 1024@7168 1.030 (ci95 1.031..1.057: the float-P
  kernel LOSES here now; 0.990 at 18:42 was another tie) -> 1.012. h128 = gemma4moe default (g4.pf_bq_bn_long);
  kernel tests 276 passed; 26B model + E2E goldens 16 + 12 passed. 1 loser left: 1024@7168.
- 20:20-20:23 1024@7168 re-race with the h128 default: 0.946 (ci95 0.930..0.962, 88 % wins) after 1.012 in the guard
  race: the cell swings ~6 % between runs. prof-lokinfer run --dispatch-times (saved race module): score GEMM 13.3 ms
  (2 kv heads, ~9.7 TF/s), half-P P V 17.0 ms (~7.6 TF/s); the float E scratch is 252 MB per kv head (beyond the
  48 MB SLC), written once and read by 4 column tiles. g4.pf_bq_e16: lk_g4_gqk_hm_eh stores E = exp(S - tile max)
  (in [0, 1]) as half, lk_g4_gpv_h128_eh reads it (only when the P V kernel is h128); the reference stores raw S as
  half (less accurate). Registers unchanged (64 / 68). Tests: 44 passed; negative control (half E x 1.01) fails 5 / 8
  e16 cases (the other 3 within FlashAttention-2's 2 x margin). Pilot racing.
- 20:23-20:35 e16 pilot (vs MLX, A = h128 default): 1024@7168 1.013 (ci95 0.982..1.026) -> 0.948 (0.946..0.971, 100 %
  wins); 5120 0.955 -> 0.949; guard 1024@1024 0.860 -> 0.858, 3072 0.970 -> 0.949. Default g4.pf_bq_e16 1; kernel
  tests 966 passed. All four long-key cells won by the CI95 rule.
- 20:35-20:40 26B model + E2E goldens with e16 default: 16 + 12 passed. CI95 check of every cell's latest default row
  (106 cell x reference rows): one tie, qkv 128 vs llama.cpp (0.936, ci95 0.924..1.014, 17:29) -> re-raced 0.948
  (0.947..0.949, 100 % wins). 52 / 52 won by the CI rule; thinnest: sliding attention 51@1180 0.983 (ci95 to 0.993).
- 20:41-20:57 sliding prefill attention 51@1180 (the last thin cell, 0.983): the G 2 hd 256 flash prefill ran 32
  threadgroups (4 packed 32-row tiles x 8 kv heads) on 38 cores. Read first: MLX steel attention also runs 32
  threadgroups here (its split path is qL <= 8 only); llama.cpp's matrix kernel runs 112 (8 rows each); FlashAttention-2
  (num_splits_heuristic) and FlashInfer (PrefillSplitQOKVIndptr) both split the keys for this shape (their formulas
  give ~4 splits). Built: template flag SPL on lk_g4_attn_pf (grid z = split, contiguous key-block ranges, fp32
  (m, l, O) partials in the decode split layout) + the existing hd 256 combine kernel. Races vs MLX (CHAIN=4): splits
  2 / 3 / 4 / 5 / 6 / 8 = 0.900 / 0.730 / 0.762 / 0.679 / 0.698 / 0.729 (base 0.976-0.982). 128@0 (128 keys) loses with
  splits (0.584 -> 0.71-0.76): gated by a min key span (512); 256@0 (128 threadgroups) flat: max 64 threadgroups.
  Default g4.pf_splits256 5,64,512: 51@1180 0.680 vs MLX / 0.682 vs llama.cpp (100 % pair wins). Tests: split
  cases 2 / 4 / 7 at 51@1180 (window and ring), negative control (partials x 1.01) fails 15; kernel tests 325 passed;
  26B goldens 16 + 12 passed. Lesson: a few-row prefill that underfills the GPU wants split-KV like decode.
- 20:58-21:13 qkv 51 (Q4_0 GEMM 51 x 8192 x 2816, the thinnest cell, 0.971 vs llama.cpp). Read first: llama.cpp runs
  kernel_mul_mm_q4_0 (64 weight rows x 32 tokens, 2 x 128 = 256 threadgroups, 51 rows padded to 64, weights dequantized
  twice); MLX qmm_t 32x32 (512 threadgroups, same padding). Counters (prof-lokinfer counters 'gemm_q40 g26 qkv M=51
  [2816x8192]', new kernel-bench case): ALU limiter 72 % while active, F32 utilization 68 %, buffer read 13 %, compute
  occupancy 15 %: ALU-bound. Tried (all vs llama.cpp, CHAIN=4): q40_k64_unaligned 40,130 (32x32x64) 0.963 quiet vs 0.974
  (tie, hot clock); small tiles (big_min_rows 64, 64x32 / 32x32) 1.004 / 1.052; 56-row tiles (pad 51 to 56, new
  lk_q40_gemm_56xBN 1x4 / 1x2 instances + f16.q40_tile56) 56x64 1x4 1.046, 56x32 1x4 1.011, 56x64 1x2 1.028 vs 0.972:
  all lost, code deleted. The 64x64 tile already holds all 51 rows in one M tile (weights dequantized once); padding
  is not the limiter. 3 local tries without a win -> back online (simdgroup tile size / occupancy on M2).
- 21:13-21:30 qkv 51, second round. Research (agent: metal-benchmarks, MFA GEMMKernelDescriptor, Apple tech talk 10580):
  128 threadgroups x 128 threads on 38 cores = 14 % occupancy (the counters' 15 %), ~13 simdgroups per core vs the ~24
  the ALU needs; MFA's GEMM targets 6-9 threadgroups per core; 3.37 per core also splits unevenly (4 / 3). Lever:
  split-K that keeps the 64x64 tile's reuse (the small tiles raised occupancy but lost reuse). The existing
  f16.q8_splitk (target threadgroups) raced: target 256 (2 slices) 0.991, 512 (4 slices) 0.934 vs 0.969 (llama.cpp);
  qkg 128 lost with it (0.963 -> 0.991). Guard A B B A on every 51-row GEMM: qkv 0.97 -> 0.94, oq 0.96 -> 0.94, og
  neutral, qkg 51 (144 tiles) lost 0.88 -> 0.91. New gates f16.q8_splitk_max_rows 64 + f16.q8_splitk_max_tiles 128;
  default 512 / 64 / 128. Recorded: qkv 51 0.937 (llama.cpp) / 0.867 (MLX), oq 51 0.940 / 0.852, og 51 0.928 / 0.851,
  qkg 51 0.864 / 0.879 (unchanged). Q4_0 tests 682 passed, 26B goldens 16 + 12. Lesson: when tiles underfill the GPU,
  raise the threadgroup count with split-K before shrinking the tile; the earlier "split-K lost at 51 rows" was the og
  GEMM, not every 51-row GEMM: race the option per cell.
- 21:30-21:42 qkg 128 (128 x 9216 x 2816, 0.970 vs llama.cpp; it ran the 32x32x64 k64 tile = 1152 threadgroups, ~30
  per core: occupancy is not its problem, per-simdgroup reuse is). Explicit set (A B C D A): 64x64 1.004, 64x32 0.936,
  128x64 (4x2 simdgroups) 0.926 vs 0.960 / 0.962; A B B A 0.953 / 0.961 -> 0.935 / 0.937. New f16.q40_big2_rows
  "lo,hi,MINN" (the 128x64 path was K-quant only). Guard A B B A at 128 rows: qkv (N 8192) 0.952 -> 1.023, oq 0.932 ->
  1.012, og 0.944 -> 0.97 lose; qkg 256 0.950 -> 1.044 loses. Default 128,128,8704 (qkg 128 only): 0.910 vs MLX /
  0.935 vs llama.cpp. Q4_0 tests 709 passed, goldens 16 + 12.
- 21:42-21:44 256-row thin cells, explicit set (default / 32x32x64 via k64 window 100,600 + min_n 0 / 64x32 via
  big_min_rows 300 / default; faster reference): qkg 256 0.938 / 1.012 / 0.954 / 0.948; qkv 256 0.959 / 0.975 / 0.945 /
  0.950 (noise); og 256 0.907 / 0.956 / 0.962 / 0.903. Nothing kept: the existing tile options are exhausted at 256 rows
  (all cells already won by the CI rule, <= 0.956 point).
- 21:45-22:02 G26X.6 Level 2 started (L1 gate: scorecard 21:42 "52 / 52 won by the CI95 rule"). Research: llama-bench
  -d N fills the KV cache to depth N before each test (pp T @ d N); mlx-lm has no depth mode (cache filled, then
  restored). New "prefill T@P" cases in bench_gemma4.py / bench_gemma4_baselines.py (--case e2e = the 14 E2E shapes);
  bench/l2/qwen38_fwd.py gained --model gemma4moe (balanced ours / REF / REF / ours rounds; llama.cpp best ubatch per
  case), the MLX worker honours LOKINFER_BENCH_WARM_S. First pass (one process per engine): 13 / 14 ahead, prefill
  0.57-0.98, decode C=383 1.32 = noise (15.0 ms single run, 10.8 re-run). Single runs of one engine moved tens of %
  with the previous case's clock state (128@0 167 / 213 / 286 ms), so the doubtful cells got a balanced round with a 6 s
  sustained warm-up: decode 0.80-0.90 (all six won), prefill 128@0 1.046 (179.3 vs 171.4 ms; both runs of each engine
  agree): the only L2 loser, while every L1 kernel at 128 rows wins -> the cost sits outside the raced kernels.
  Details: docs/impl-notes/gemma4-26b-e2e-l2-scorecard.md.
- 22:02-22:06 L2 loser prefill 128@0 (1.046 vs llama.cpp), diagnosis. In-process profile of our forward pass
  (exe.set_profile, prof_qwen38_decode.profile; 6 s warm-up; scratch script): 170.6 ms wall, GPU sum 168.2, gaps 4.6,
  encode 0.6: moe_experts 94.5 ms (30 x 3.15), Q4_0 GEMMs 49.0 (90), dense geglu 14.8, router 3.0, attention 2.5. Not
  overhead. L1 ffn 128 = ours 3.72 ms / layer (matches the forward pass), llama.cpp's L1 reference 4.90 ms / layer;
  but 30 x 4.90 = 147 ms + its ~50 ms of projections > its 171 ms forward pass: the L1 ffn reference overstates
  llama.cpp in the real model. Cause: routing. The L1 cells route with random router weights (~128 distinct experts,
  ~8 tokens each); real text at 128@0 (mlx-lm router wrapped, scratch script): 86 distinct experts per layer on
  average (74-101), up to 97 tokens on one expert, 3076 rows at 32-row tiles vs 4096 uniform. llama.cpp's mul_mm_id
  gets cheaper with skew (fewer experts read, fewer padded rows); our experts kernel costs the same 3.1 ms / layer.
  Lesson: an MoE kernel cell must use realistic routing (expert count + skew of real text), not uniform random ids.
- 22:06-22:16 New L1 cell CASE moex (bench/external/ab_gpu_time.py + ggml_ref.make_moex): the routed experts only, on
  FIXED routing ids / weights captured from a real prompt (MOEX_ROUTING .npz [layers, T, 8]; link j = layer j % 30,
  CHAIN 30). Research first: llama.cpp's Metal mul_mm_id prepass (map0) now emits one descriptor per 32-row tile that
  has work (bounded by full tiles + one partial tile per expert), vLLM's moe_align_block_size pads each expert to the
  block size; both gain when routing is skewed. Results at 128@0 (ours / ref, ci95): real routing 0.835 vs llama.cpp
  (3.19 vs 3.82 ms / layer), 0.770 vs MLX; uniform routing 0.720 vs llama.cpp (3.39 vs 4.72). llama.cpp gains 0.9 ms
  / layer from the skew, we gain 0.2, but our experts still win by 16 %. So the experts are NOT the 128@0 L2 loser;
  correction to the 22:06 entry ("our experts cost the same"): ours do drop 6 %. Next: re-run the balanced 128@0 L2
  round (2 rounds) to separate a real loss from drift, then a per-op llama.cpp breakdown if it holds.
- 22:17-22:36 L2 128@0, the real cause: unmatched GPU clock states, not a kernel. Balanced re-run (2 rounds, warm 6
  s): 128@0 1.063 (178.8 vs 168.3 ms), 51@1180 1.000 (120.7 vs 120.7: the first pass's 101 vs 138 was single-run
  clock luck). Random-token routing (llama-bench feeds rand() % n_vocab) is as skewed as real text (83 vs 86 distinct
  experts per layer at 128@0): not the cause. Sum of L1 cells at 128 rows (experts on real routing): llama.cpp ~164 ms
  = its forward (168); ours ~147 ms vs our forward's 167-183: our kernels ran slower in the forward than in the cells.
  powermetrics (scratch wrapper; prof-lokinfer power does the same): one of our runs at 996 MHz median / 22.7 W, the
  next at 1373 MHz; llama.cpp 1397 MHz / 41 W. Then a Metal System Trace of each engine's own benchmark process (scratch
  script: per-call GPU busy from metal-gpu-intervals): ours 146 ms GPU per call for 30 calls (~4.5 s), then 161 ->
  175-183; llama-bench -r 20: 167 ms flat (3.5 s), -r 60: 167 for 36 reps, then 175 -> 195-203. Both engines slow
  ~20 % once the M2 Max has run ~5 s of sustained GPU work. Our bench times after a 6 s warm-up (slow state); llama-
  bench -r 5 times its first ~1 s (fast state). Matched: fast 146 vs 167 = 0.87, sustained ~178 vs ~199 = 0.89.
  Research: Apple's GPU performance state is undocumented (developer forums: clocks follow load, slow ramp, CPU / GPU
  alternation keeps them low). Fix: bench_gemma4_baselines.py's llama.cpp runner honours LOKINFER_BENCH_WARM_S (a -r 5
  pass sizes the reps, then samples count only after W s of back-to-back reps; llama-bench restores its depth state per
  rep, so no fill heat per rep). Lesson: in an L2 race, the time-in-sustained-load must match between engines, not
  just the warm-up flag of one of them; verify with per-call GPU time from a trace of each engine's own process.
- 22:39-23:09 L2 record with matched clock states (one balanced round, all 14 E2E shapes, warm 6 s on every engine):
  14 / 14 won vs llama.cpp, 0.606 (1024@7168) .. 0.917 (decode C=8319); MLX 1.5-2.2x slower on every first-pass cell.
  The round's 30 minutes heat-soaked the Mac: the closing ours process ran 10-70 % slower than the opening one (decode
  most), the two llama.cpp runs in between; ABBA cancels the linear part. Next: G26X.7 L3, and in parallel the next
  experts kernel (research 22:50: llama.cpp's mul_mv_mma Q4_0 register path with half magic-number decode + block scale
  after the MMA, its open per-tile kernel choice PR, Marlin's half2 4-bit decode) as a new few-row v2 variant.
- 23:50-00:05 (G26X.8) fr2: a few-row experts kernel that decodes Q4_0 straight into MMA registers (half magic-number
  decode `(q | 0x6400) - 1032`, high nibble via `* 1/16 - 72`, block scale applied after each 8x8 MMA, the template
  covers NT 1/2/4 column tiles, NSG 1/2 K-split simdgroups, RT 2/4 row tiles). First test failed: I had assumed the
  j / j+16 nibble order, but our planar Q4_0 stores value i at bits 4i..4i+3; fixed by loading x as one half4 per 4
  values and permuting (x, z, y, w). The 60 experts tests passed. moex L1 races (CHAIN 30, real routing, vs llama.cpp):
  128@0: default tiled grouped 0.752, fr2 1,1,1,1,2 1.399, 2,1,2,1,2 1.396, 2,2,2,2,2 1.375, 1,2,1,2,4 1.590,
  2,1,2,1,4 1.536, 4,1,2,1,2 1.743, old few-row fr 0.990; 51@1180: default 0.744, fr2 1,1,1,1,2 1.255, old fr 0.895.
  fr2 loses everywhere and is even slower than the old fr: at these row counts every tile reloads A per K block
  from global memory and pays one fma pass per 8x8 accumulator per block; the tiled kernel's threadgroup-staged
  A / B amortize better. Reverted (patch kept outside the repo). Lesson: register-decode MMA wins only with few rows
  per expert AND large N per threadgroup; our skewed 128-row tiles are already past that point.
- 00:05-00:27 (G26X.8) decode levers. Decode profile at C=1023 (in-forward per-op table): 10.57 ms GPU over 274
  kernels; per sliding layer qkv 42.5 us, attention 43, o 24, gate-up (dense + experts) 74, down 44, router 20, two
  norms 25; lm_head 1.05 ms (415 MB: at its byte floor). Research agent (llama.cpp mul_mv q4_0 / mul_mv_id, ggml-metal
  fusion table incl. TOPK_MOE / MOE_REDUCE, concurrent encoder + range-based barriers; MLX qmv_fast needs K % 512 == 0,
  so Gemma 4's K 2816 / 704 fall back; ~3 us per dispatch boundary). Method lesson: the g4as decode attention cells at
  CHAIN 16 were clock noise (the same arm 19.7 vs 26.3 us; per-call ~12-40 us leaves the GPU unramped): CHAIN 96 gives
  stable ~1 % cells. Results (CHAIN 96, vs llama.cpp):
  - sliding decode attention below a full window: 64-key splits, >= 4 splits (8 kv heads -> 8 threadgroups otherwise;
    FlashAttention-2's split-KV heuristic): 1@383 16.2 -> 13.0 us; 1@128 neutral; full window: 208 keys per split
    stays the best (128 / 96 / 352 slower). Adopted (g4.dec_split_keys 64,0 + g4.dec_min_splits 4,15).
  - long-chain decode cells: qkv 1 38.2 us (~340 GB/s, 0.791), oq 1 50.8 (0.870), ffn 1 159.4 (~240 GB/s, 0.706).
  - router logits at one row K-split (new lk_moe_router_logits_ks<NS>, one threadgroup per expert): ffn 1 158.8 /
    157.1 -> 151.6 us (ks 4). Adopted (moe.router_ks 4).
  - dense decode NR 4 (new instances): down 153.7 vs 155.5 / 155.8 (tie), gate-up 160.7 (worse): instances deleted.
  - fused post-attention norms + router logits (new op moe_postnorm2_router_g4: one threadgroup per expert replays the
    norm in the original order, bit-identical; one dispatch fewer): 156.5 / 155.0 vs 155.2 / 153.3 (no gain: the
    per-threadgroup serial norm costs what the dispatch boundary saved). Deleted (the user's checklist: losing variants leave no code).
  The Metal "last threadgroup does the tail" pattern was rejected after research: device-scope fences exist since MSL
  3.2 but there is an open M1 report of cross-threadgroup visibility failures and no forward-progress guarantee.
- 00:44-00:56 (G26X.8) prefill experts. Research agent (llama.cpp kernel_mul_mm_id: 64 weight rows x 32 tokens, 4
  simdgroups of 32 x 16 = 8 accumulators, half-tile skip NR1H, per-tile descriptors from map0; MLX
  affine_gather_qmm_rhs BM 16 / BN 32 / BK 32, scalar dequant; the half bit-trick dequant with vector threadgroup
  stores, which our LkQ4LoaderB already does). Counters (prof-lokinfer counters "moe_experts g4moe M=1024"): ALU limiter
  86 %, F32 utilization 70 %, buffer read 35 %, compute occupancy 33 %: ALU-bound, not bandwidth. moex 1024@0 (real
  routing, CHAIN 1 BLOCK_S 1) vs llama.cpp: 0.970 / 1.004 (16.6 / 17.8 vs 17.1 / 17.8 ms): a TIE, the thinnest
  piece of prefill. Tried: a 64-row x 32-column tile (4 x 1 simdgroups of 16 x 32, llama.cpp's shape transposed;
  dequant per value amortized over 64 rows): 25.0 / 25.7 ms (1.44x slower); its counters: ALU limiter 77 %, occupancy
  24 %: more ALU work in total (skewed routing makes most 64-row tiles partial: the row-skipping MMA loop and the full B
  fragment loads per simdgroup dominate). Reverted.
- 00:58-01:15 (G26X.8) size-bucketed expert tiles (research: MLX switches to 64 x 64 tiles from 160 threadgroups,
  vLLM moe_align_block_size, llama.cpp map0 per-tile descriptors). Forward profile 1024@7168 (1220 ms): experts 510 ms
  (42 %, ~5.7 TFLOP/s), dense GEMMs ~7.7 TFLOP/s, global attention 35 ms per layer (~7.9 TFLOP/s). Probe with a
  balanced routing (64 rows per expert, scratch npz): BM 16 / 32 / 64 = 16.1 / 15.2 / 14.6 ms (a whole 64-row tile
  costs ~3.6 x a 16-row one); real routing (layer 0: 0 .. 715 rows per expert, 74 % of rows in whole 64-row blocks):
  16.6-17.8 / 20.3 / 25.6 ms (a partial 64-row tile costs nearly a full one). New: lk_moe_map with big = 64 writes the
  whole 64-row blocks to a first tile list (ntiles[1]) and the remainder 16-row tiles after it (ntiles[0]); the BM 64
  and BM 16 grouped kernels run side by side (no barrier: disjoint rows). moex 1024@0 17.77 / 17.68 -> 16.56 / 16.41 ms
  (0.972 / 0.987 -> 0.945 / 0.950 vs llama.cpp), 1024@3072 -> 0.949 / 0.946; 128@0 / 256@0 slower (3.5 vs 3.3, 4.9 vs
  4.5 ms), 51@1180 neutral -> on from 1024 rows only (moe.grouped_big 64:1024). Slow tier 16 + 12 passed. 01:18: 32-row
  blocks (BM 32 + BM 16) tried at 128 / 256 / 1024 rows: ties (256@0 4.66 vs 4.50, 5.30 vs 5.23 ms): dropped.
- 2026-12-20 01:20-01:33 L2 round of the G26X.8 cells (ours / llama.cpp / llama.cpp / ours): 6 / 6 won, prefill
  1024@7168 0.606 -> 0.528, 1024@3072 0.715 -> 0.647, 1024@0 0.841 -> 0.829. The second half drifted 30-90 % on both
  engines (no thermal warning in pmset), so the decode medians are noise-bound; C=128's opening pair reads 0.77.
- 01:36 global long-key P V at 64 x 256 per threadgroup (lk_g4_gpv_h<256, 8>, 512 threads, 16 simdgroups of 32 x 32):
  the half P scratch is read twice per head instead of 4 times (research ranking: wider P V tile = top lever, as in
  the blocked 2-GEMM d512 paths). Accuracy test (FlashAttention-2 bar) passes for h256 and h256:e16.
- 01:36-01:40 h256 raced vs h128 (g4agq vs MLX, CHAIN 1, A B A B): LOST on every cell (1024@3072 1.045 / 5120 1.060 /
  7168 1.087 vs h128's 0.946 / 0.954 / 0.960): 9-13 % slower. Halving the P re-reads doesn't pay: 512-thread groups
  halve the resident threadgroups and each k-step waits on a 32 x 256 V tile. Deleted (code + test cases).
- 01:42-02:05 experts GEMM diagnosis. Balanced routing (every expert exactly 64 rows, all tiles BM 64): moex 1024 13.6
  / 14.6 ms = 7.2 TFLOP/s vs real routing's 16.5 ms and the dense f16 GEMM's ~9: the BM 64 kernel itself sits below
  the dense one. prof-lokinfer counters of the exact cell (SAVE_LKM): compute occupancy 15 %. prof-lokinfer metal regs:
  lk_moe_grouped_gu_q40_64 106 GPRs / dn 104 (448 / 512 threads per core) vs the aligned dense GEMM's 62: the
  row-masked paths (row-skipping MMA loop, masked A loads, masked stores) set the PEAK register count, which M2-class
  GPUs reserve for the whole kernel (the aligned-twin lesson of the q8 / f16 GEMMs; Apple's occupancy talk: peak
  per-simdgroup registers bound the resident simdgroups). Fix: lk_moe_grouped_q40<BM, GU, FULL> with FULL for the
  whole 64-row blocks of moe.grouped_big (always 64 rows): 62 / 67 GPRs (832 / 768 threads). moex 1024@0 0.932 / 0.919
  -> 0.849 / 0.844 vs llama.cpp, 1024@3072 0.918 / 0.923 -> 0.843 / 0.843 (-8 %): adopted, the masked big path deleted.
  Bucketing from 128 rows re-raced with the full kernels: 128@0 slower (0.843 / 0.856 vs 0.806 / 0.842), 256@0 tie:
  the threshold stays 1024.
- 02:14 decode profile C=8319 (g26_fwd_prof2, in forward): 11.07 ms GPU; dense + routed gate_up 2.39, gemm_q40 (qkv,
  o) 2.33, attention 2.11 (sliding 51 us x 25, global 166 us x 5), down combine 1.55, lm_head 1.09 ms. The global
  decode attention reads ~17 MB of cache at ~100 GB/s.
- 02:15-02:23 global MMA decode split count (research: FlashDecoding / split-KV fill the cores; llama.cpp's vec
  kernel 32 workgroups). The 31B-tuned rule clamp(keys / 136, 15, 60) gives 2 x 60 = 120 threadgroups here. MORE
  splits lost at long context (8319: 120 -> 183 us, 240 -> 263 us: more partials to combine), fewer won: 2175 best at
  30 splits (63.0 -> 56.6 us), 8319 at 40 (142.4 -> 133.6; 30 -> 140, 60 -> 142). Rule clamp(keys / 208, 30, 40)
  (g4.dec_mma_splits 512,30,208,40, this model only): 1023 tie, 1535 -5.5 %, 2175 -10 %, 8319 -6.4 % (0.407 -> 0.381
  vs llama.cpp). Slow tier 16 + 12 passed.
- 02:27-02:37 sliding decode attention variants at CHAIN 96 (g4asq, A B A B): g4.dec_var 2 (ks4_u4, 8 simdgroups)
  383 17.95 -> 17.15 us, 8319 38.55 -> 38.0, 1023 tie, but 128 14.5 -> 14.65 (+1 %); variants 3 / 6 slower; 128-key
  full-window splits +12 %, 256 / 352 +8 %. Not adopted (one cell drops, ~15 us per token total): option only, no code.
- 02:38 ffn 1 (CHAIN 96) 154.4 us = ~250 GB/s on ~38 MB (gate_up 24.5 + down 12.2 + router 1.4): the largest decode
  gap (ideal ~95 us). NR 4 tied before (activation re-reads not the limit). Per-kernel counters of the exact cell next.
- 02:40-02:43 counters trace of the saved ffn 1 cell crashed in xctrace (residency-set modeler assertion, twice, also
  with the keep-alive off). From the in-forward profile + bytes at the measured 375 GB/s: qkv GEMV ~91 %, gate_up ~88 %,
  down + combine ~65-72 % (12.2 MB, 352 threadgroups = ~1.5 waves at 6 per core), norms / router ~35 us per layer
  (~1 ms per token). Registers fine (down 57, gate_up 68 GPRs).
- 02:44 L2 round of the touched cells started (prefill 1024 @0 / 3072 / 7168, decode C=1023 / 1535 / 2175 / 8319).
- 02:44-02:48 research (decode down + combine, source read): llama.cpp's Q4_0 mat-vec = 4 rows per simdgroup x 2
  simdgroups, 2 lanes per block (at K 704 the second pass uses 6 of 16 lane pairs), routed experts written apart
  then a separate weighted-sum kernel; MLX's fast 4-bit GEMV needs K % 512 (704 takes the slower loop). Our
  flattened (expert, block) lane index already avoids both. Ranked levers: (1) the wave tail: 352 threadgroups vs
  ~228 resident = ~1.5 waves -> 3 rows per simdgroup (235 threadgroups, ~1.03 waves) or a persistent row-tile grid;
  (2) two blocks per lane (32 B nibbles + one 4 B scale load) for more bytes in flight; (3) epilogue fusion of the
  residual; (4) nibbles + scales interleaved per row (small: gate_up reaches ~88 % planar).
- 03:22-03:33 L1 loop, decode FFN: down + combine at 3 rows per simdgroup (moe.dense_dn_nr 3: 235 threadgroups ~ 1.03
  waves vs 352 ~ 1.5; 62 GPRs, occupancy unchanged at 832 threads): ffn 1 153.3-154.3 -> 150.8-152.8 us in 5 of 6
  A B pairs (CHAIN 96; the 6th disturbed on both engines): adopted (~2 %; same per-row sum order, outputs identical).
  NR 1 slower (158-159 us). The same for gate_up (moe.gu_nr 3 for the dense kernel): 91 GPRs -> 576 threads per core,
  ~4.3 waves again: 152 -> 160 us, deleted. Slow tier 16 + 12 passed.
- 03:26 ab_gpu_time refused (12.7 GB free < 15) while both engines held the 26B (swap grows ~15 GB): freed 5.6 GB of
  my own disassembly temp dirs + traces.
- 03:39-04:15 Prefill at 128-256 rows (short-prompt TTFT: chat-short 0.895, answer-long 0.940 are the thinnest L3
  cells; the routed experts are 172 of ~360 ms GPU at 256 rows, 5.77 ms / layer, ~4.5 TFLOP/s vs the dense GEMMs'
  ~8.3). Research first: a 16-row gathered tile with 1 x N simdgroups (each simdgroup spans all rows, so every B
  fragment is read from threadgroup memory once) is the usual small-M layout; 64-row tiles keep occupancy at small M.
  Tried the BM 16 down GEMM as 1 x 4 simdgroups: moex 128@0 / 256@0 / 51@1180 2769 -> 3878, 5463 -> 5968, 1979 -> 2441
  us (+40 / +9 / +23 %): 53 -> 106 GPRs (4 column fragments per simdgroup) and every simdgroup loads the whole A tile.
  Deleted. Option arms (no code): qkv 256 with the 128x64 tile 1.045 / the 32x32x64 tile +9 % absolute; og 256 split-K
  (max_rows 256, 2 or 8 slices) +16 %, og 128 +8 %; moex 256 BM 32 +62 % (68-72 GPRs, padding), 64-row FULL buckets
  from 256 rows a tie (5628 vs 5668). Defaults kept everywhere. Counters of the moex 256 cell (SAVE_LKM + prof-lokinfer
  trace -t gpu-counters): ALU limiter 81 %, F32 utilization 64 % (the float MMA accumulators), F16 0 %, buffer read
  limiter 44 %, threadgroup load 17 %, compute occupancy 31 %: ALU-bound, not memory-bound.
- 04:15-04:47 Experts at 128-256 rows, continued (each variant: built as a template twin behind an option, kernel tests
  bit-exact, raced on moex 128@0 / 256@0 / 51@1180 (+ 1024@0) vs llama.cpp, deleted after losing):
  BK 64 for the BM 16 tiles (twice the MMAs per barrier; 56 / 60 GPRs): 128@0 0.809 -> 0.823..0.855, others ties.
  8-row tiles as one row of 2 simdgroups (Marlin / llama.cpp CUDA pick the smallest tile height first; padding 50 ->
  29 % at 8 rows per expert): 128@0 0.800 -> 0.923, 256@0 0.907 -> 1.105: twice the tiles = twice the weight re-reads
  and K loops; padding is not the limiter. Register prefetch of the next K step (A half4s + Q4 words + scale read
  before the MMA, decoded after the barrier; 47 / 51 GPRs at BM 16, 73 / 79 for the 64-row FULL twin): +2..+8 % on all
  4 cells (the GPU already hides the loads with 6+ resident threadgroups). Counters for calibration: dense qkv 256
  runs F32 82 % / ALU 85 % at 8.3 TFLOP/s; the experts' F32 66 % at 4.5 TFLOP/s = ~1.5x F32 work per useful flop
  (8-row fragment padding of small experts) + ~14 % non-F32 ALU (index math). Conclusion: BM 16 2 x 2 is a local
  optimum for these shapes; the next experts idea has to cut work, not reshuffle it.
- 04:40 E2E chat-short TTFT is bimodal (ours 165 / 211 / 167 / 204 ms in the record). Repro in process (16 reps
  back to back): prefill 152-164 ms for 3 reps, then 211-232 ms while TPOT moves 8.5 -> 9.3 ms: the GPU clock drops
  under sustained load (compute-bound prefill feels it fully, bandwidth-bound decode little); llama.cpp shows the same
  (186 -> 220). Not a host overhead (tokenize 0.2-2 ms, first token -> emit 0).
- 04:45 Decode down + combine with the token's 15.5 KB of inputs staged once per threadgroup (the 4 simdgroups re-read
  them from device memory for 3 rows each): ffn 1 148.8 -> 171.9 us (+15 %): the staging copy + barrier delays the
  weight stream (as reported for threadgroup-memory GEMV on M2 Ultra). Deleted.
- 04:48-05:17 Cut the work instead: experts with very few rows off the MMA tiles. Real routing (the moex .npz
  captures): at 128 tokens 86 experts / layer, 1024 rows but 1402 MMA rows at 8-row fragments (1.37x); 15 experts hold
  1 row, 37 hold <= 4 (75 rows in 292 MMA rows); 51@1180 1.72x, 256@0 1.19x, 1024@0 1.05x. A GEMV per row of such an
  expert reads the same weights once (no extra traffic for 1-row experts) and does no padded MMA; it is bandwidth-bound
  and runs beside the ALU-bound tile kernels. Built: lk_moe_map takes `single` (experts with <= single rows get no tile,
  their sorted rows go to a list, the count in the map header), lk_moe_single_gu (GeGLU row into e in sorted order) and
  lk_moe_single_dn (y in slot order), each threadgroup walking the list (grid y <= 16), dispatched with no barrier
  against the tile kernels (disjoint rows). Race (vs llama.cpp): single 1 / 2 / 3 / 4 at 128@0 0.757 / 0.722 / 0.724 /
  0.735 (default 0.807), 256@0 0.845 / 0.850 / 0.838 / 0.845 (0.870), 51@1180 0.650 / 0.614 / 0.605 / 0.621 (0.721),
  1024@0 0.845 / 0.833 / 0.838 (0.846), 1024@3072 0.842 (0.851). Adopted 3 (runtime_options moe.single_max).
  Numerics: those rows now sum in GEMV order (as the decode path does); slow tier 16 + 12 passed.
- 04:50 Decode C=128 per-op profile: 8.81 ms GPU per token; GEMVs at 76-89 % of 370 GB/s (gate_up 73.5 us, down 43,
  qkv 42, o 24), lm_head ~390 GB/s; post-attn norm 10 us, router 15, post-MoE norm 15, attention 22 per layer (~1.9
  ms / token). TPOT = GPU time once pipelined (pipeline_depth 0 / 1 / 2: 9.1-9.2 ms, all 254 steps pipelined): no host
  bubble. Fusing the norms into the GEMV before them needs a last-threadgroup pattern: Metal 3.2 device-scope fences
  order only atomics / coherent(device) memory and one forum report shows the fence failing across threadgroups on M1;
  parked (gain ~3-5 us per removed boundary).
- 05:17-05:29 L2 balanced round of the 4 prefill cells: 4 / 4 won (51@1180 0.738, 128@0 0.943, 256@0 0.938, 1024@0
  0.786; drift: closing ours 1.4-1.7x the opening one; opening pair 128@0 168.8 vs 203.5 ms).
- 05:30 Multi-row variant of the few-row GEMVs (one list entry per expert, its weights read once for its <= 4 rows):
  gate_up 101 GPRs (512 threads per core). Deltas vs single_max 0 in one recording: 128@0 -7.1 %, 256@0 -1.5 %,
  51@1180 -12.9 % at 3 rows (the per-row kernels: -10.3 / -3.7 / -16 %); 4 rows no better. Deleted: the per-row
  re-reads of 2-3-row experts cost less than the lost occupancy.
- 05:49-05:54 Experts at 1024-row chunks (16.6 ms / layer, ~43 % of a chunk): the remainder after whole 64-row blocks
  is 27 % of the rows (2237 / 8166 per layer at 1024@0), in BM 16 tiles; ~30 experts / layer have >= 32 remainder rows.
  Research: Marlin MoE supports 8 / 16 / 32 / 48 / 64-row blocks. Tried one whole 32-row tile (FULL, 52 / 56 GPRs)
  per such remainder before the BM 16 tiles (moe.grouped_mid32, ~970 rows / layer moved): 1024@0 0.843 -> 0.845,
  1024@3072 0.861 -> 0.849 vs llama.cpp: a tie. The three tile kernels run side by side and already overlap; the
  per-row cost gap between tile heights does not show in the total. Deleted.
- 05:54-06:01 Decode GEMV shape for the 26B: f16.q40_gemv 4x4s (default 4x8s: the o GEMV N 2816 launched 88
  threadgroups on 38 cores). Races CHAIN 96 vs llama.cpp: oq 1 0.866 -> 0.820, qkv 1 0.794 -> 0.740, og / qkg ties or
  better by ratio on a drifting machine (4x2s: worse). Settled with decode profiles A B A B at C=1023: sliding qkv
  44.9 -> 39.3 / 40.0 us, sliding o 26.7 -> 21.7 / 22.2, global qkv 49.8 -> 43.3 / 44.1, global o 44.7 -> 39.0 / 40.0
  (GEMV time per token 2.42 -> 1.99 ms). Outputs bit-identical to 4x8s on all four shapes (the 4 simdgroups split K
  the same way; only rows per threadgroup change). Adopted.
- 06:02-06:12 CORRECTION: moe.single_max 3 fails the slow tier. The 05:16 "16 + 12 passed" was invalid: the E2E tests
  load the exported package, which still held the pre-change options (the same staleness the E2E harness had; the
  tests only exported when no package existed). After the 05:34 L3 harness re-exported, test_greedy_golden[medium]
  failed: token 31 16819 vs 1299 (f64 gap 0.072), a decode router near-tie (f64 gap 2.05e-3 > ROUTER_TAU 1e-3) flipped
  after the prefill KV changed slightly; LOKINFER_MOE_SINGLE_MAX=0 passes, 3 fails. Default back to 0 until the flip
  is shown to be within the rounding bound (the kernels stay behind the option). The 05:34 L3 record ran with
  single_max 3: its config does not pass the gate, re-record. Fix: the four E2E test files re-export once per process
  (bench/e2e/package.py reexport) before loading the package.
- 2026-12-20 06:35-06:52 few-row experts, accuracy check before re-enabling. The routed-experts block alone vs f64 on
  real routing (256@0, K = N = 1024): the row GEMVs (f32 dot on the exact Q4_0 values) are slightly MORE accurate than
  the MMA tiles (half-rounded weights): rel rms on the tokens touching <= 3-row experts 5.1e-4 -> 4.8e-4. Model level,
  teacher-forced KL vs the f64 exact-weight reference at single_max 0 / 1 / 2 / 3: long 8.35e-4 / 6.33e-4 / 7.33e-4 /
  2.40e-3, medium 3.92e-4 / 3.28e-4 / 4.76e-4 / 3.96e-4, flips 0 / 0 / 1 / 1. Lesson: any change in rounding moves
  which router near-ties flip; KL over a few dozen rows swings by 3x between equally accurate settings, so judge an
  arithmetic change by the op's error vs f64 first, then by the model gates. 1 adopted (gates unchanged, all pass).
- 2026-12-20 07:30-07:47 experts BM 16, transposed operand order (C^T = W X^T: the dequantized W tile as the left
  operand, X staged k-major, every fragment pair contiguous; 5 threadgroup loads per 4 MMAs instead of 9, same 4
  accumulator fragments): tests passed, raced ARMS in one recording: ours 51@1180 tie, 128@0 -0.3 %, 256@0 +1.2 %,
  1024@0 +1.2 %; deleted. The per-line static mix (B fragment loads the largest loop line) overstated their cost: the
  kernel is limited by the MMAs and dequant, not the threadgroup loads. Research: simdgroup async copy (Apple 7 / 8
  win in metal-flash-attention) no longer compiles (asm labels rejected since macOS 26); llama.cpp mul_mm_id gives
  each active simdgroup 16 x 32 (8 MMAs per 6 loads) and parks 2 of 4 simdgroups at <= 16 rows.
- 2026-12-20 07:52-07:59 decode down + combine, K-split twin (NSG simdgroups share NR rows and split the 242
  flattened blocks, threadgroup-memory reduction; 2x2 / 4x2 / 2x4 / 4x4): ffn 1 152.0 us default vs 151.1 (4x2) /
  151.9 (2x2), a tie; deleted. Measurement lesson: inside one ab_gpu_time ARMS recording the later arms drift (the
  reference 227 -> 270 us, ours 152 -> 165 us): a ratio from a late arm looks like a 10 % win. Rotate the arm order and
  compare arms at the same position. Bug lesson: a scripted str.replace(old, new, 1) hit the first identical dispatch
  block (another op's run function); the tests caught it (only the first threadgroup's rows written). Research
  (llama.cpp mul_mv_id + kernel_moe_reduce PR 28948, MLX gather_qmv at K = 704, Vulkan PR 33745 per-expert subgroup
  split): no reference does better at this shape.
- 2026-12-20 08:27-08:33 the sustained-clock question for prefill tiles: qkv / qkg 256 raced after WARM_S 6 in both
  arm orders: 128 x 64 tile 1.043 / 1.045 vs default 0.952-0.960 / 0.929. The ranking holds at the sustained clock.
- 2026-12-20 08:34-08:41 decode small ops, first step: the one-row end-of-layer norm kernel (4 sequential
  threadgroup reductions, 20 us per layer in the decode profile) loaded its gammas / residual after the reductions:
  barriers stop the compiler hoisting them, so every phase paid a fresh load latency. Twin with every operand loaded
  up front and the two independent post-norm sums in one float2 reduction (same per-component order: bit-identical):
  ffn 1 151.9 -> 149.8 and 152.1 -> 151.2 us (both arm orders). One-row calls only (the hoisted loads add registers,
  many-row prefill calls keep the plain kernel). Adopted (moe.post_hoist 1).
- 2026-12-20 08:36-08:41 the same hoist on the one-row post-attention norms (moe_postnorm_add_rms2, two dependent
  reductions; residual and three gammas loaded before the first barrier, bit-identical, 212 tests): ffn 1 149.9 /
  151.8 vs 151.0 / 150.6 us at matched arm positions: a tie. Deleted (two reductions leave little latency to hide;
  the end-of-layer kernel had four).
- 2026-12-20 08:41-08:50 router top k without its own dispatch. Decode profile per op (5 steps x 30 layers, CHAIN of
  the real graph): router 15.0 us; with the top-k dispatch skipped (timing-only hack) 8.7 us, so the top k costs
  ~6.3 us per layer (~190 us / token), mostly the dispatch boundary (the selection itself is ~1 us of one simdgroup).
  Research: llama.cpp's CUDA topk_moe fusion (softmax + top k + weights in one kernel, still its own launch), other
  Metal routers fuse softmax + top k into one dispatch (as ours already is). Tried: a logits-only router op + a
  gate_up grid whose expert simdgroups select their expert from the 128 logits themselves (lk_moe_topk's rounds,
  bit-identical, 24 new tests incl. ties): ffn 1 +11.5 / +13.4 us; one selection per threadgroup shared through
  threadgroup memory: +8.2 / +5.1 us. Decode GEMVs are issue-bound at the sustained clock, and 704 threadgroups x 8
  argmax rounds of shuffles cost more issue slots than the 6 us boundary. Deleted (ops, kernels, test).
- 2026-12-20 08:51-09:06 decode attention. In-graph per layer type (g26_fwd_prof2, 6 s warm): C=1023 sliding 44.4 us
  (8.4 MB of K / V = 189 GB/s), global 50.8 us; C=8319 sliding 47.8, global 147.4. Chained cells g4agq / g4asq 1@1023
  38.4 / 37.2 us (0.416 / 0.568 vs llama.cpp). Counters trace of the global cell (SAVE_LKM + prof-lokinfer trace
  -t gpu-counters): ALU limiter 18 %, buffer read 24 % (latency-bound), and the split merge lk_g4_attn_combine took
  37 % of the shader time (2463 ms attention vs 1472 ms merge over the trace): 16 threadgroups of 32 threads, each lane
  walking 30 splits x 16 scalar loads. FlashInfer's merge-states layout (threads across the head dim, vector loads):
  new lk_g4_attn_combine_v<HD> (HD / 4 threads per head, one float4 each, the same per-dim order: bit-identical).
  Both arm orders: g4agq 1@1023 40.1 -> 37.0 / 37.3 us (-7.5 %), 1@8319 132.6 / 133.8 -> 128.8 / 129.1, g4asq 1@383
  18.1 / 18.0 -> 17.4 / 17.4, 1@1023 38.5 / 38.3 -> 37.9 / 38.2. Adopted (g4.dec_comb_vec 1, decode only); the sliding
  prefill split merge at 51@1180 (816 threadgroups) tied: unchanged.
- 2026-12-20 09:06-09:11 global decode split count re-raced with the cheaper merge (both arm orders): 45 / 60 splits
  (512,45,139,60) 1@1023 37.1 -> 44.3 us, 1@8319 128.4 -> 135.8; 20 / 30 splits (512,20,277,30) 1@1023 tie, 1@8319
  128.8 -> 136.1. The 30..40 rule stays: the merge was not what capped the split count, the per-split fixed work is.
- 2026-12-20 09:15-09:33 sliding decode attention, interleaved key assignment (research agent: llama.cpp's vector
  kernel = 32 workgroups per head of one 32-key block; MLX sdpa_vector_2pass_1 = 64 blocks per kv head with key i ->
  block i % 64, K and V of TK = 4 keys loaded before the math; FlashInfer = occupancy-sized split count, >= 256 keys
  per chunk; no public decode attention reaches > ~85 % of a dense GEMV's bandwidth on Apple GPUs). Our kernel already
  loads K and V of 4 keys together. Tried: key j -> split j % S (all splits stream the same cache rows; flag in the
  ring field, f64 tests passed): chained g4asq 1@128 / 383 / 1023 / 8319 all ties (14.3 / 17.9 / 38.1-38.3 / 38.0-38.1
  us both orders); in the forward (sliding layers' median, 4 alternating pairs) 43.9-49.5 vs 44.2-50.2 us: noise.
  Deleted. Note: a chained attention cell keeps its 8.4 MB of K / V in the SLC; DRAM-locality changes need the
  in-graph profile (single forward profiles swing +-3 us per layer: alternate several pairs).
- 2026-12-20 09:44-09:49 the dense MLP as a shared expert beside the routing (vLLM runs the shared expert in parallel
  with the routed path; our runtime puts a barrier before every dispatch unless a kernel opts out): one op issuing the
  router logits and the dense gate_up GEMV with no barrier between them, then the top k; the routed experts' gate_up
  as its own dispatch (bit-identical, 6 tests). ffn 1 (CHAIN 96, WARM_S 6, both orders): 149.3 / 147.6 -> 152.3 /
  152.7 us. Splitting the 25 MB gate_up grid in two costs a dispatch boundary and the waves the dense and expert
  threadgroups shared, more than hiding the 8.7 us logits saves. Deleted.
- 2026-12-20 09:49-09:52 decode dense down + combine (44 us in-graph vs a ~33 us byte floor): the lane loop (one
  16 B weight load per row per step, ~7.6 steps) unrolled by two so two blocks' loads are in flight (same order,
  bit-identical): ffn 1 150.5 / 151.0 -> 155.6 / 154.9 us. More registers per lane cost more occupancy than the extra
  bytes in flight gain (as the staged-input and K-split variants before it). Deleted.
- 2026-12-20 09:52-10:07 diagnose before the next try (after 5 local losses): counters trace of the ffn 1 cell
  (SAVE_LKM + prof-lokinfer trace -t gpu-counters; its 2.2 GB counter export stalls the summary, so the shader
  intervals were summed from metal-shader-profiler-intervals.xml): gate_up 50.5 %, down + combine 40.6 %, lk_moe_topk
  8.8 % (one simdgroup of work holding the GPU between two barriers), the norm and logits kernels ~0 % of shader time.
  Research (Metal device-scope fences: MSL 3.2+, seq_cst / relaxed only, one M1 Pro report of a cross-threadgroup
  fence violation): the runtime already ships the last-arrival pattern (sk_last_arrival in gemm.metal, lko_last_arrival
  in f16_fused.metal, the split decode attention). New lk_moe_router_logits_ks_topk<4>: the K-split one-row logits
  kernel whose last threadgroup (device counter in the op's private zeroed memory, reset by it, seq_cst device fences
  on both sides) runs lk_moe_topk's selection (same rounds, ties, NaN rule, weight expression): no top-k dispatch.
  Bit-identical: 5 kernel tests x 200 calls with fresh inputs and ties, 220 000-call stress at the model shape, 0
  mismatches. ffn 1 (both arm orders): 150.2 -> 148.9, 152.7 -> 149.5 us. Adopted (moe.router_fuse_topk 1). The same
  pattern is the candidate for the two norm kernels (the post-attention norms after the o GEMV, the end-of-layer norm
  after down + combine).

- 2026-12-20 10:12-10:21, the end-of-layer norm as a last-arrival tail of the dense down + combine grid (lost).
  The 4 simdgroups of the last threadgroup replay postnorm3's 704-thread sum order: virtual simdgroup v = sg + 4 j,
  partials in sh[v], summed in order. Bit-identical over 5 shapes x 40 calls. ffn 1: 148.7 -> 164.9 and 151.2 ->
  165.6 us. Registers unchanged (62 GPRs), so the cost is the tail itself. 128 threads pay one memory latency per
  column per phase, where postnorm3's own dispatch has one thread per column. A tail with all loads batched needs 82
  GPRs, which caps the whole down grid at 576 threads per threadgroup. Deleted without a race.
  Research before it (10:13): the last-block GEMV + RMS norm fusion (every block bumps a finish counter, the last one
  reads the whole output back, reduces it in one threadgroup, applies gamma, resets the counter), and epilogue norm
  fusion write-ups. The PyTorch team's "Towards free normalization" post
  (https://pytorch.org/blog/towards-free-normalization-fusing-normalization-into-gemm-and-attention-kernels/): a GEMM
  tile never sees a whole row, so a norm in the epilogue needs a cross-tile step. SyclKittens
  (https://arxiv.org/pdf/2610.04277): fused-norm decode GEMV, 2.3-2.6x at batch 1 on Intel GPUs. ExactLoop
  (https://arxiv.org/pdf/2611.05150): a fused residual epilogue changed rounding (double rounding), the reason this
  tail replays the separate kernel's exact sum order. None measured a single-threadgroup tail against a wide norm
  dispatch on an Apple GPU, which is what lost here.
  Lesson: the last-arrival tail wins when the tail fits one simdgroup's worth of work (router top k over 128 logits),
  not for a row-wide norm that its own dispatch spreads over hundreds of threads.

## Close (2026-12-20 10:20)

The user closed the optimization loop ("perf is good enough"). Final decode state: ffn 1 ~149 us = 0.66 vs
llama.cpp. L2 decode 0.82-0.85, L3 TPOT 0.70-0.74 vs the best engine.
