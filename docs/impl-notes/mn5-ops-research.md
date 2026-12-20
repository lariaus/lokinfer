# NemoChonk-Nano-95B-A7B (Mistral 5 Nano): kernel research for M2 Max Metal (2026-12-20)

Research for MN5.3 (sources read 2026-12-20; every number is reported by the cited source unless marked).
Abbreviations: LC = llama.cpp master 3b72f5d, MLXLM = mlx-lm PR #2203 `mlx_lm/models/nemochonk/layers.py`, VF = the official vLLM fork `vllm/models/mistral/mistral_large5/nvidia/`.

## Model facts (checked in source)

- 40 layers: 32 GDP (`M`) + 8 DSA (`*`). 28 MoE layers (`E`), 4 dense FFN (`-`, 3072->12288). Source: the pattern in mlx-lm `config.py:27-29`.
- Bytes:
  - One expert (up + down, MXFP4 at 4.25 bit) is 3.34 MB, 1.67 MB per matrix.
  - Routed decode reads 33.4 MB per layer and **0.94 GB per token**. All routed experts together are 48 GB.
  - The Q8_0 LM head (262144x3072) is 855 MB, about 2.1 ms per token at 400 GB/s.
- Wide residual. The mixing matrix is **diagonal**, so llama.cpp's 3x3 `hc_*_mix` matmul is wasted work.
  - Conversion: `diag(1 - max_forget*sigmoid(-r))` (LC `conversion/nemochonk.py:151-159`).
  - Write: x_s' = a_s x_s + w_s u. Read: sum_s sigmoid(r_s) x_s.
  - The same diagonal form is in MLXLM:44-52 and VF/wide_residual.py.
- **The MoE router input is the "shortcut" read at the START of the layer, before attention.** See LC `src/models/nemochonk.cpp:255` and `:321`, and MLXLM:603-620. Each layer's top-10 is therefore known one attention/GDP block early. This is the key fact for SSD streaming (op 6).
- GDP output order (LC nemochonk.cpp:424-426): out * silu(W_g x), then a per-head RMSNorm(64), then multiply by the weight.

## 1. Gated DeltaProduct (32 layers)

**References:**
- llama.cpp (LC nemochonk.cpp:408-422):
  - It expands each token into 3 steps (q zero-padded, g only on step 0) and runs the generic GDN kernel over T*3 steps.
  - It **pads v 64->128** to fit the square-state kernel, which doubles state work and bytes.
  - The kernel (LC `ggml/src/ggml-metal/kernels/gated_delta_net.metal:9-210`): one simdgroup per state row, 4 fp32 per lane, 2 `simd_sum` per step. Dispatch: (S_v/nsg, H, seqs) x (32, nsg) (`ggml-metal-ops.cpp:2203`).
  - It is purely recurrent, including prefill.
- mlx-lm `nemochonk_gdp_householder` (MLXLM:69-188):
  - grid (32, Dv=64, B*H), threadgroup (32,4). One simdgroup per v-row, 4 fp32 state values per lane.
  - Decay, the 3 steps (each a `simd_sum` for S.k) and the q read are fused in one kernel. The T loop runs inside the kernel, so prefill is also recurrent.
  - No padding.
- vLLM (VF/gdp.py:122-203):
  - The same T*3 expansion feeds FLA `chunk_gated_delta_rule` (chunk 64). A cuDNN GDP path uses "64-update chunks".
  - `gdp_decode_prep.py` fuses the width-4 conv update with a single GEMV for the decay+beta projections (24+72 = 96 rows).
- **oMLX** (github.com/jundot/omlx, `omlx/patches/mistral_large5/gdp.py`) has Metal GDP kernels for this exact shape, sized for M2 Max (`gdp.py:203`).
  - Prefill, "per-token WY" (gdp.py:207-393):
    - Compute all 4 dots against the decayed pre-update state in **one** reduction: S.k0, S.k1, S.k2, S.q.
    - Solve a 3x3 lower-triangular system in scalars using the precomputed Gram matrix k_a.k_m and k.q: u_m = beta_m(v_m - g d_m - sum_{a<m}(k_a.k_m)u_a).
    - Output y = g(S.q) + sum_m (k_m.q)u_m, then one rank-3 FMA update of S.
    - Result: one serial reduction chain per token instead of 3.
    - Layout: 8 lanes per v-row with 16 fp32 per lane (float4 at seg+8i, conflict-free), 16 rows per 128-thread threadgroup, 8 tokens of q/k/v staged in threadgroup memory. Grid (8*Dv, H, B) = 96 threadgroups.
  - Decode (gdp.py:14-130): 8 lanes per row, 4 rows per 32-thread threadgroup, the 3 steps run sequentially with xor-4/2/1 reductions, L2 norm fused.
- FLA `chunk_gated_delta_product` (fla-org/flash-linear-attention, `fla/ops/gated_delta_product/`):
  - Interleaves k/v/beta into a T*3 stream with g on sub-step 0 (`chunk_fwd.py:39-41`), then runs the standard pipeline with BT=64.
  - Pipeline: KK^T -> `solve_tril` (16x16 blocks merged to 64) -> WY w/u -> sequential h over interleaved chunks, with the [64 x BV] fp32 state in registers. It stores h only every 3rd chunk (`chunk_fwd_h.py:128`).
  - The output kernel uses 64 *real* tokens, so q is only read at real tokens, with 3 extra causal QK^T blocks.
  - Per chunk of 64 tokens (192 steps), the matmul shapes are [192x128]x[128x192] for KK^T, a 192x192 triangular inverse, and [192x192]x[192x64] plus [192x128]x[128x64]-sized products against S.
- Paper arXiv 2502.10297: n_h Householder products per token, beta in [0,2], decay once per token.

**Measured, Apple:**
- Chunked is not a win without M5 matrix units.
  - oMLX's chunked WY was slower end to end and was disabled (#3101). It wins only on M5 NAX, 1.25-1.40x at L=2k-8k (#6155).
  - mlx-lm GDN packed recurrent (4 lanes per row): 2.54->1.36 ms per layer at T=2048, Hv=32, M5 Max (ml-explore/mlx-lm #1559).
  - llama.cpp 8-lanes-per-row variant: 1.4-3.4x on M5 (ggml-org/llama.cpp #33645, open).
  - oMLX pipelined recurrent (8 lanes per row, 12-token unroll): 4.93->2.88 ms at T=8191, Hv=48, M5 Ultra (#4006).
  - No per-op M2 Max numbers exist anywhere.

**Recommendation:**
- Decode:
  - One kernel per layer: conv4 + SiLU (from a [3, 16896] conv state) + L2 norm of q/k + decay + 3 steps + q read + gate*RMSNorm(64).
  - State in registers, 8 lanes per v-row (16 fp32 per lane), unpadded Dv=64.
  - Use the WY-per-token rank-3 form (4 dots in 1 reduction) rather than 3 serial reductions.
  - The decode cost is dominated by state bytes: 24*64*128*4 = 786 KB per layer read+write, about 1.6 MB, about 4 us at 400 GB/s.
- Prefill: start with the oMLX-style per-token-WY recurrent kernel (T serial steps, not 3T).
  - Try chunked (BT=64 real tokens) only as an experiment, keeping S register-resident.
  - On M2 Max (no NAX) the evidence says recurrent wins. This is uncertain at 8k, where 96 threadgroups underfill 38 cores x 3.

## 2. DSA sparse attention (8 layers)

**llama.cpp** builds a mask, not a sparse kernel (LC nemochonk.cpp:344-375). The pipeline is:
- `lightning_indexer` (LC `kernels/fa_aux.metal:441-573`):
  - Threadgroup = 8 simdgroups x 8 keys = 64 keys, x 8 batch rows. K is dequantized to half in threadgroup memory and held as 16 `simdgroup_half8x8` per simdgroup.
  - Q is processed 8 heads at a time (the 4 real heads are zero-padded to 8, wasting half the MMA). ReLU, weight and head-sum happen per lane.
  - Output: a full f32 [n_kv x n_tokens] score matrix plus the mask. That is **256 MB per layer at 8k x 8k**.
- `top_k` (LC `kernels/argsort.metal:242-430`): one threadgroup per query row (up to 1024 threads).
  - Floats map to ordered uint, then 4 passes of 8-bit radix select with a 256-bin threadgroup-atomic histogram. A first-simdgroup top-down scan finds the bucket.
  - Then a deterministic 2-pass compaction (count, then emit), with ties in column order. That is about 6 reads of the row.
- `top_k_mask`: fill the whole mask with -inf, then scatter zeros (LC `ggml-metal-ops.cpp:1459-1570`).
- Dense FA with that mask: blocks that are fully -inf (8 queries x 64 keys) are skipped (`fa_aux.metal:231`, `fa_common.metal:240`). The union of 8 queries' top-2048 rarely clears a whole block, so this stays near-dense.

**mlx-lm** (MLXLM:340-452) does dense `q@k^T` scores, then `argpartition`. Decode **gathers** the 2048 selected K/V with take_along_axis and runs SDPA. Prefill uses a dense SDPA with a -inf/0 mask built by `put_along_axis`.

**Better designs:**
- Indexer:
  - DeepGEMM `fp8_mqa_logits` folds heads into the MMA M dimension (BLOCK_Q = 128/heads = 32 queries for 4 heads, BLOCK_KV = 256), with ReLU, weight and head-sum in the epilogue.
  - oMLX Metal: a 64x64x16 tile with 2x2 simdgroups; larger tiles lost on occupancy (`dsa_indexer.metal:43-50`). Decode uses one thread per key.
- Top-k:
  - vLLM `top_k_per_row`: 512 threads, 11-bit (2048-bin) passes with early exit when the threshold bin holds 2048 or fewer.
  - SGLang splits a row across 16 CTAs for long rows: 45->16 us at 64k keys.
  - oMLX Metal: 2 x 8-bit passes on 16-bit keys, 1024 threads, identity when valid_len <= 2048. Its cost model is about 23 us + 0.73 ns/key per row (M3 Ultra, uncertain).
- Sparse attention:
  - FlashMLA sparse: 410 TFLOPS decode on H800. At top-k 2048 the fixed per-call setup and teardown cost is noticeable.
  - Fused indexer+top-k plus gather-FA in llama.cpp (#34249, PoC): -5 GB, +12% prefill and +15% decode at 145k context.

**Recommendation:**
- Skip the indexer when n_kv <= 2048 (all three implementations do).
- Decode: one fused indexer kernel (4 heads, so all heads in one pass over K, scores staying in threadgroup memory or device memory), then a 1-row radix select (11-bit or 8-bit passes), then gather attention over 2048 rows of 256-dim MQA K/V.
- Prefill: the crossover between gather and masked dense is unmeasured anywhere; the estimate is about 2-4k keys. Above it, use a gather-in-place simdgroup-matrix FA (oMLX non-NAX approach, #6729) and never materialise a -inf mask.

## 3. MoE (28 layers; 512 experts, top-10, 768 latent)

**llama.cpp MXFP4 decode** (`kernel_mul_mv_mxfp4_f32_impl`, LC `kernels/mul_mv.metal:3180-3292`):
- E2M1 decode **without a LUT**: `as_type<half>((n&7)<<9)` with the sign from bit 3 gives the value x 2^-14, undone by multiplying the E8M0 scale by 16384. E8M0 decodes as `x<<23` into float bits (`common.h:60`).
- 17-byte blocks are unaligned, so it reads aligned uint32 words plus a funnel shift.
- Work split: 2 lanes per block (16 nibbles each), 16 blocks per simdgroup step, N_R0=2 rows per simdgroup, N_SG=2 simdgroups (`ggml-metal-impl.h:51-52`).
- `kernel_mul_mv_id`: one grid z per (token, slot), which looks up the expert id and calls the same GEMV.
- Above 32 tokens it switches to `mul_mm_id` (`ggml-metal-common.cpp:44-50`). A map0 kernel (one threadgroup, 512 threads) builds per-expert token lists, and the matmul uses 64-row tiles over max_tiles.

**MLX** (`mlx/backend/metal/kernels/fp_quantized.h`):
- `Fp4HalfLoader` decodes 2 nibbles to half2 per mask/shift: `((q&0x00070007)<<9)|((q&0x00080008)<<12)`, times 16384h times the scale.
- `qmv_fast`: 16 values per thread, 4 rows per simdgroup, 2 simdgroups (K%512 == 0).
- `gather_qmm_rhs` for sorted tokens: BM16/BN32/BK32 tiles. `schedule_row_tile` uses a simd prefix sum so a tile never spans two experts (`kernels/utils.h:502-540`).
- mlx-lm sorts by expert when tokens*k >= 64. NemoChonk uses the same threshold (MLXLM:491).

**Recommendation for fused decode:**
- Per layer, the 10 experts form a [10 x 4096 x 768] up and a [10 x 768 x 4096] down. That is 33 MB, so it is bandwidth-bound at about 84 us at 400 GB/s if resident.
- Kernel 1:
  - Grid over (expert slot, up-row tiles). Each simdgroup handles 4-8 rows; keep the 768-float latent in threadgroup memory or registers.
  - Apply relu(16 tanh(x/16))^2 in the epilogue and write h[10, 4096].
- Kernel 2:
  - The down projection with the router weight folded in. Accumulate sum_e w_e * down_e(h_e) over 768 outputs (simd reductions; the 10-way sum goes through threadgroup memory, not atomics).
  - Fuse RMSNorm(768). latent_up and the shared expert (Q8_0) are ordinary GEMVs.
- Run the router (3072x512) + sigmoid + bias + top-10 as one small kernel at layer start; see op 6.
- Prefill: sort or bucket tokens by expert (prefix-sum tile schedule as in MLX), then MMA tiles of 16-64 rows.

## 4. Wide residual (3 streams, diagonal)

- vLLM's `_fused_wide_read_rms_norm_kernel` (VF/wide_residual.py:116-248, launch at 380-421):
  - One program per token; BLOCK = next_pow2(3072); 4-16 warps.
  - Static loop over streams: write each new stream x_s' = a_s x_s + w_s u while accumulating up to **two** reads (the next attention read and the MoE shortcut read). Then fp32 RMSNorm for each read.
- DeepSeek mHC (arXiv 2512.24880 §4.3) fuses post-mix + residual + merge, cutting reads from (3n+1)C to (n+1)C. vLLM's `mhc_fused_tilelang` also folds the next small projection into the same pass.
- llama.cpp has fused `dsv4_hc_pre/post` kernels for DeepSeek V4 (LC `kernels/misc.metal:760-900`, coefficients broadcast by simd_shuffle). NemoChonk does not use them: it uses a generic 3x3 mm + add (nemochonk.cpp:246-250).
- **Recommendation:** one kernel per write point does three things:
  - write the 3 streams,
  - produce RMSNorm(read_attn) for the next layer plus RMSNorm(read_shortcut), sharing one pass,
  - optionally fold the RMSNorm into the next GEMV's input load.
- That is about 4 x 3072 floats read and 3 x 3072 written per token, which is trivial at decode. The win is removing about 6 launches per layer.

## 5. Q8_0 GEMV / GEMM

- llama.cpp `kernel_mul_mv_q8_0_f32_impl` (LC `kernels/mul_mv.metal:514-598`):
  - NR0=2 rows per threadgroup, NSG=4 simdgroups splitting K, 4 lanes per 32-quant block with 8 quants per lane.
  - Cross-simdgroup reduction through shmem.
  - 34-byte blocks (half d + 32 int8) are unaligned for wide loads.
- MLX 8-bit qmv (`kernels/quantized.h:636-748`): 8 values per thread, 4 rows per simdgroup, 2 simdgroups.
- Measured bandwidth:
  - About 80% of peak for fp16 GEMV on M1 Pro (ml-explore/mlx#3661).
  - About 89% of roofline on M4 Pro at 2-bit (#3852).
  - No M2 Max Q8 number was found.
- LM head 262144x3072 Q8_0 = 855 MB, about 2.1 ms ideal and about 2.4-2.7 ms at 80-90%. It is the largest single resident read per token, so design it as a pure streaming GEMV:
  - many rows per threadgroup,
  - x (12 KB) in registers or threadgroup memory,
  - repack at load time to aligned SoA (scales separate from int8) for 16-byte loads,
  - fuse argmax/top-k sampling per threadgroup.

## 6. SSD expert streaming (32 GB M2 Max)

- Budget:
  - 48 GB of experts do not fit. A miss-everything token costs 0.94 GB, about 0.17-0.2 s at 5-5.5 GB/s (about 5 tok/s). Cache hit rate is everything.
  - M2 Max SSD sequential read is about 5.3-5.8 GB/s. There is no published number for random 1-4 MB reads (measure it).
- ds4 (antirez/ds4):
  - One global LRU expert pool (40% of the GPU working set by default) with per-chunk pinning and a per-layer minimum (`ds4.c:74801-75495`).
  - Blocking `pread` from up to 20 threads, one per matrix, straight into shared MTLBuffer slots, using the page cache (no F_NOCACHE). Cached experts compute first.
  - One commit+wait per layer to read the ids (`ds4.c:75892-75903`).
  - Next-layer prediction is used in prefill only.
  - Measured: 49.4 tok/s decode, 614 tok/s prefill on M5 Max 128 GB (mostly cached; not comparable to 32 GB).
- oMLX PR #6717 (offload at 50% residency) and #6733 (overlap reads with attention because the router comes first): 23.0->33.5 tok/s on M5 Pro 64 GB. Their offload doc reports:
  - 12 reader threads, at most 48 experts in flight.
  - Decayed-frequency eviction: 5-7% fewer misses than LRU.
  - pread 9.3 GB/s vs mmap 0.23 GB/s (M5 Max).
  - Next-layer prediction rejected (-2..15%).
  - GPU clocks drop after about 2 ms idle, so keep it busy.
- llama.cpp `--moe-cache-mib` (LC `src/llama-moe-cache.cpp`, `docs/moe-cache.md`):
  - Recency+frequency eviction.
  - Above 1.2x RAM: F_NOCACHE direct reads, 8 threads, 2 MiB.
  - On Metal, `ggml_backend_synchronize` per MoE layer with no lookahead (lines 2491-2492).
- flash-moe (M3 Max):
  - Parallel pread plus the OS page cache beat a custom cache (+38%).
  - dispatch_io -70%, mmap -5x, F_RDADVISE no gain, prediction -18%.
- LLM-in-a-flash (arXiv 2312.11514): chunks of 32 KiB or more and many threads (32). Our 1.67 MB matrices are far above that.
- Sync cost:
  - About 0.01 ms of CPU per handoff (flash-moe).
  - An unverified forum figure of about 0.12 ms commit+wait on M2 Max.
  - Estimate: about 3-6 ms per token for 28 syncs.
- **Recommendation:**
  - Per layer: [read + router + top-10] in command buffer 1, then commit.
  - The host waits only on a shared event / ids readback, then issues preads of the misses (1.67 MB each, 8-16 threads) into slot buffers.
  - Meanwhile command buffer 2 (GDP/DSA + shared expert + latent_down) is already running.
  - Command buffer 3 (experts) waits on an MTLSharedEvent the host signals when the reads land.
  - Eviction: frequency-decayed cache.
  - Hot-expert prior: use prefill routing statistics.

## Uncertain / unverified

- No per-kernel M2 Max numbers exist for any of these ops. All the Apple numbers are M3/M5 and often whole-model.
- The masked-dense vs gather crossover for DSA is unmeasured.
- M2 Max random-read throughput is unmeasured.
- The M2 Max commit+wait latency is not confirmed.
- Several of the cited PRs are open or closed PoCs (llama.cpp #33645 and #34249, SGLang #59824, oMLX #6717/#6733).
