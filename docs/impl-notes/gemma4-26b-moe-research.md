# Mixture-of-experts kernels: research source map (Gemma 4 26B-A4B port, 2026-12-19)

Where to look for designs, tricks and pitfalls when building / optimizing the MoE kernels (router, expert GEMV,
grouped GEMM, combine). Read the relevant section before every MoE kernel step (docs/how-to-optimize-kernels.txt:
research first). Port plan: [gemma4-26b-port-plan.md](gemma4-26b-port-plan.md); experiments: the diary
[gemma4-26b-q40-mac-gpu.md](../optimization-diaries/gemma4-26b-q40-mac-gpu.md). Read for ideas only: lokinfer kernels
are written from scratch.

Shape facts: D 2816, 128 experts, top 8, expert width 704 (22 Q4_0 blocks: lane maps built for 16 / 32 block-lanes
waste lanes), gate_up [128, 1408, 2816], down [128, 2816, 704]. Decode: ~27 MB of expert weights per layer (~70 us at
400 GB/s). Prefill: T 8 pairs, ~T / 16 rows per expert (T 16: ~82 experts hit, ~1 row each; T 2048: ~128 rows, max
~152). Q4_0 GEMM intensity 3.56 r FLOP / byte (r rows per expert) vs the M2 Max ridge ~34: weight-bandwidth bound below
~10 rows per expert (T < ~160); one pass over all experts ~428 MB ~ 1.1 ms.

## Prefill: grouped GEMM

Padding waste (simulated, uniform routing, E 128, top 8; real routing is skewed: a lower bound):

| T | rows / expert | tile 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| 16 | 1 | 81 % | 90 % | 95 % | 98 % |
| 128 | 8 | 29 % | 50 % | 75 % | 88 % |
| 512 | 32 | 10 % | 19 % | 31 % | 50 % |
| 2048 | 128 | 2.7 % | 5.6 % | 10.7 % | 19 % |

Sources (mechanism -> where):
- Tile list on the GPU, grid = real tiles only: MLX `schedule_row_tile<BM>` (mlx/backend/metal/kernels/utils.h,
  simdgroup prefix sum of per-expert tile counts, `simd_sum(tiles_through <= tile)` finds the owner), MLX
  gather_mm_offsets.metal (binary search of sorted ids), llama.cpp Metal map0 rework (release b11569 / PR #30373:
  per-tile row map, grid 8-16x smaller; before it ~94 % of threadgroups only exited), llama.cpp Vulkan
  count_experts.comp + mul_mm.comp (tile descriptors (expert, valid rows), packed (token << 16) | slot), CUTLASS
  grouped_problem_visitor.h (device-only warp prefix sum + ballot), llama.cpp CUDA mmid.cu (one block per expert
  writes ids_src1 / ids_dst + tile specs sized ceil(T k / J) + E).
- Tile height by rows per expert: Marlin MoE (vllm experts/marlin_moe.py: first of {8, 16, 32, 48, 64} with
  avg / BM < 0.9), llama.cpp CUDA mmq J_best (multiple of 8 minimizing tile count), vLLM fused_moe
  get_default_config (16 / 32 / 64 / 128 by M) and tuned E=128 configs (16 x 64 x 128 up to 256 tokens).
- Weight-stationary at few rows: read each expert's weights once, split only along N; never one block per (token,
  expert) pair on unified memory (vLLM fused_moe.py "naive" mode disabled on integrated GPUs: re-reads saturate memory).
- Gathered A without a permuted copy, predicated loads on valid rows (Marlin marlin_template.h
  block_num_valid_tokens; padding costs MMA, not memory), sorted-order output for the next GEMM (vLLM C_IS_SORTED).
- GLU in the gate_up epilogue: llama.cpp CUDA mmq has_fusion (gate and up rows in one tile, mmq.cuh). Routed weight in
  fp32 in the down epilogue (vLLM MUL_ROUTED_WEIGHT, "must" be fp32 before the cast). Deterministic combine: TRT-LLM
  finalizeMoeRoutingKernel (one block per token, fixed k order), vLLM moe_sum / moe_fused_mul_sum, SGLang
  moe_sum_reduce.
- Atomic-free ranking for a reproducible row order: TRT-LLM fusedBuildExpertMapsSortFirstToken (BlockRadixRank),
  Transformer Engine permutation.py (3-pass cumsum), MLX binary search. vLLM moe_align_block_size (atomics; per-row
  results still deterministic), SGLang moe_align_kernel.cu (warp-shuffle scan).
- Others: ScatterMoE (tiles spanning experts: with Q4 every expert in a tile repeats the dequant: avoid), MegaBlocks
  (block 128, needs F % 128: 704 fails), DeepGEMM contiguous / masked layouts, BaseRT (arXiv 2607.00501: Gemma 4
  26B-A4B Q4 on M4 Pro, prefill up to 1.59x llama.cpp / 1.42x MLX at pp128, parity at pp2048; closed source),
  metal-benchmarks (philipturner: simdgroup FFMA16 ~102 / 128 per core-cycle, ~60 KB threadgroup memory, ~208 KB
  registers per core).

Pitfalls: map0 duplicate ids overflowing into the next expert's slice (llama.cpp #30373); f16 activations into the
expert MMA -> NaN at >= 32 tokens (llama.cpp #26223: Gemma's GeGLU output feeds down); padded rows can hold stale NaN:
mask with select, not x 0 (vLLM); Marlin stream-K stripes must align with quant groups; TRT-LLM's fused sort prologue
broke one format.

## Decode: expert GEMVs (1-8 tokens)

- Down + combine in one kernel (each simdgroup owns output rows, loops over the token's 8 experts in a fixed order,
  sums in registers): no reduce kernel, no 8 x 2816 round trip, and the reduction axis becomes 8 x 704 = 176 blocks
  (the 22-block lane waste disappears). vLLM vllm/models/flint/ops/moe_gemv.py DownCombine (loads all top-k rows before
  waiting on the previous kernel), unsloth-zoo #1580 (Gemma 4 26B-A4B shape: 0.47x the old time on B200), uzu
  metal/kernel/moe/moe_mega.metal 1246 (last arriver sums the slots in order), TRT-LLM "MoE as dense GEMM" blog
  (routing weight pre-multiplied into FC1's activation: FC2 becomes a plain GEMM).
- Gate + up + GeGLU in one GEMV: llama.cpp ggml-cuda/mmvq.cu mul_mat_vec_q 1034-1065 (two accumulators, GLU in the
  write-back), PR #33019 (gate read in its own loop: +5-20 % tg), PR #29948 (gate / up rows interleaved by 8, +3-11 %),
  flint GateUp ([up64; gate64] interleave), #27621 (fusions up to 8 tokens: +2-22 % e2e).
- Small threadgroups, enough in flight: vLLM E=128,N=768 int4 config for a unified-memory APU (Radeon 8060S: BLOCK_N
  16, 1-2 warps at M <= 8), llama.cpp mul_mat_vec_q_moe (one warp per token, 2 rows per block), PR #34747 (one warp per
  row at K <= 1024: +45-133 %; also fixes rows % rows-per-block out-of-bounds writes), #34217 (half warp per row),
  Metal #28086 / #28692 (idle lanes split rows when blocks < 32: -29 to -37 % kernel time).
- 2-8 tokens: dedup experts in the kernel (mistral.rs routed_qmv.metal 80-193: simd_or vote, the first route on an
  expert runs the GEMV for up to 4 routes from one weight read; SGLang moe_align_small_numel for <= 64 pairs).
- Dequant: fp16 magic-number nibble trick on aligned 32-bit words (llama.cpp Metal #31075: +17 % tg); separate scale /
  nibble arrays for 16-byte loads (our planar fold already is).
- Dispatch count: llama.cpp Metal ~10 per MoE layer; MonoMoE (arXiv 2609.04244): separate short grids reach 17-22 % of
  DRAM peak at batch 1; oMLX #2238 (M3 Ultra): MoE decode at 33.8 % of the roofline vs 93.9 % dense, a bytes-only
  null kernel with the real layer dependency reaches 53-58 %: the single-token dependency chain is the limit, so fuse
  dispatches. Megakernels (uzu moe_mega.metal, MonoMoE) need every producer resident; M2 (Apple8) has no
  yield_simdgroup.
- SLC read-ahead (uzu moe_mega.metal 884-913: idle threadgroups pull shared weights into the 48 MB SLC while the router
  runs): only paid off on their tiled path.

Pitfalls: re-reading an expert per token saturates unified memory (vLLM fused_moe.py 1918-1940); float atomics in the
combine are nondeterministic for top-k > 2 (TRT-LLM disable_finalize_fusion); wider K splits for gathered experts add
reductions without reuse (mmvq.cu ~1423); fused gate+up raises register pressure (117 vs 63 regs, #34747).

## Router, top-k, numerics, tests

- Kernels: llama.cpp Metal kernel_topk_moe_f32 (argsort.metal 433-570: one simdgroup per token, 4 experts per lane,
  NaN -> -FLT_MAX, k butterfly argmax rounds, ties to the lowest index), llama.cpp CUDA topk-moe.cu (delayed_softmax =
  top-k on raw logits then softmax over k: Gemma 4's form), vLLM topk_softmax_kernels.cu (NaN / Inf -> 0 after duplicate
  ids crashed a sort), TRT-LLM RoutingKernelTopK.cuh 43-75 (one u64 key = order-preserving float bits << 32 |
  (65535 - idx): one max per round gives value + lowest-index tie-break), SGLang gemma4_routing.py (Gemma-4-specific:
  f32, packed int64 sort, softmax over the top k, x per_expert_scale).
- Precision: keep the router weight and the whole router path f32 (llama.cpp never quantizes ffn_gate_inp; HF computes
  proj in bf16; mlx-lm quantizes router.proj to 8 bits). An f16 / bf16 value at |logit| 2-4 has a 1e-3 / 3e-2 step:
  flips at 8th / 9th gaps below that are rounding, not bugs (our observed flips: gaps 1e-5 - 1.1e-3). transformers
  #48801 (INT4 router: 86 % top-k agreement), #52011 (1-ulp bf16 flips on Qwen3-30B-A3B), vLLM #63836 (bf16 logits:
  2-4 % of tokens per layer change experts), routerlab (margin certificate: a flip is rounding only if the gap <= 2x
  the logit error bound), llama.cpp #31084 (deterministic ties: KLD noise 0.0004-0.011 before).
- Folding: scale / sqrt(D) can be folded into W offline (exact? only if done in f64 then rounded once: a lossless
  fold must stay f32-exact; check before using); 1 / rms is a positive per-token scalar: top-k order does not depend
  on it, apply it only to the 8 selected logits.
- f16 overflow: expert activations narrowed to half overflowed into NaN tiles in prefill (llama.cpp #26223, fixed by
  an exact power-of-two rescale, +1.1 % prefill on M2 Max; #30896 the same on ffn_moe_down's input).
- Tests: llama.cpp test-backend-ops (NMSE 1e-7; test_topk_moe logits on a permuted grid so every decision is one
  grid step apart, PR #31426; MUL_MAT_ID with large amax), vLLM test_moe.py (atol 2e-2), SGLang (compares the values at
  the chosen ids so ties pass), vLLM check_logprobs_close near_tie_tol, llama-perplexity --kl-divergence.

## Performance references

- Published: llama.cpp PR #28948 (M2 Ultra, this model Q4_0: tg32 107.7 -> 115.7 t/s, pp2048 2223 t/s);
  willitrunai (M2 Max 30-core, Q4_K_M llama.cpp: pp 746, tg 51.6); omlx.ai (M2 Max 30-core MLX 6-bit: pp 441, tg 48.7);
  mistral.rs #2179 (43 vs llama.cpp 62 vs MLX 63 t/s, device unknown); BaseRT arXiv 2607.00501 (M4 Pro).
- Expert locality: rs-gallium #253 (a 1.6k-token prefill touches 112-127 of 128 experts per layer; 45 decode steps
  use ~50 % of the slots); arXiv 2607.00466 (prefill / decode expert correlation for Gemma 4).
- Our M2 Max (38-core) baselines, 2026-12-19: llama.cpp prefill 16 / 128 / 512 / 2048 = 54 / 168 / 503 / 2710 ms,
  decode C=128 / 1024 / 4096 / 16384 = 11.3 / 12.1 / 12.6 / 14.7 ms (88 t/s at C=128).
