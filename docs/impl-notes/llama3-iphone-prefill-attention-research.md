# iPhone prefill attention, Llama-3.2-1B f16, prompt-xl (8192 tokens): research report

Date: 2026-11-29. Scope: research only, no repo edits. Shape: T = 2048 chunks at pos 0 / 2048 / 4096 / 6144,
32 q heads, 8 kv heads (GQA 4), head_dim 64, causal, f16 KV cache, iPhone 18 Pro Max GPU (Apple10, neural
accelerators through MSL `mpp::tensor_ops::matmul2d`).

## 0. Bottom line

- The kernel that runs today (`lk_f16t_attn_gqa_nax_hd64`, 16 query rows per simdgroup, 8 simdgroups = 128 rows
  per threadgroup, 32-key blocks, one q head per threadgroup, K/V straight from device memory, per-simdgroup causal
  limit, longest blocks first) already has MLX's NAX structure plus two things MLX lacks: per-simdgroup causal
  limits and longest-first ordering. No public kernel is structurally ahead of it for this shape.
- **First, check how big the attention share really is.** Causal attention for the 8k prompt is 4.40 TFLOP in total
  (0.275 / 0.825 / 1.375 / 1.924 TFLOP for the four chunks), whatever the chunking. TTFT is 2130 ms and 4 x the
  pos-0 chunk is 1700 ms. The 430 ms difference is the extra attention work of the deeper chunks (3.30 TFLOP), so
  the marginal throughput is about **7.7 TF/s**, close to the 9.0-9.4 TF/s the GEMMs reach. On that estimate
  attention is about 570-620 ms, or 27-29 % of TTFT. The earlier figure of ~37 % implies about 5.6 TF/s. The two
  sources are a separate bench and an E2E run, possibly at different thermal states, so a profile has to settle it
  (plan, section 4).
- **What is realistically left:** if attention reached the GEMM peak (~9.4 TF/s), it would save about 100 ms at the
  7.7 TF/s estimate, or about 300 ms if 37 % is right. Most of the gap is ALU work outside the matmuls:
  address math, the softmax, the O rescale and the P conversion. The ranked changes below go after exactly that.
- **Not worth doing for this shape:** splitting the KV dimension (512 threadgroups already fill the GPU), larger
  query blocks per simdgroup, GQA packing inside a simdgroup (tried: +38 %), 64-key blocks (tried: +8.8 / +16.4 %),
  and a different chunk size (the causal attention FLOPs don't change).

## 1. What runs today (local code)

Dispatch: `kernels/gpu/f16_gpu.cpp` `runOptGqa` (about lines 3456-3486). For T > 1 on Apple10 with the default
`f16.attn_tensor = 1` and `attn_tensor_kb = 32`, it dispatches `lk_f16t_attn_gqa_nax_hd64` on a grid of
(ceil(T / (16 * sg)), q_heads) threadgroups of 32 * sg threads. `models/llama3/runtime_options.json` iphone-gpu sets
`f16.attn_tensor_sg = 8`. At T = 2048 that is 16 query blocks x 32 heads = **512 threadgroups of 256 threads** for
every chunk. `f16.attn_flash2` is a Mac-only rule and plays no part here.

Kernel: `kernels/gpu/f16_tensor.metal` lines 541-702 (`lk_f16t_attn_gqa_nax<HD = 64, KB = 32, G = 1>`):
- **Tiling:** Bq = 16 rows per simdgroup (128 per threadgroup), Bk = KB = 32 keys per loop step. S is two 16 x 16
  float fragments. Q is held in registers (NC = 4 half fragments) and O as 4 float fragments.
- **GQA:** not packed. One q head per threadgroup (`tg.y`), and the kv head is `h / 4`. The 4 q heads of a group are
  4 different threadgroups, adjacent in dispatch order (grid x = query block varies fastest, then the head). Each
  K / V fragment is therefore re-read by 8 simdgroups x 4 heads x 16 query blocks, served by L1 / L2 / SLC rather
  than DRAM. The opt-in `f16.attn_tensor_gqa2` packs 2 heads per simdgroup (G = 2); it was +4 / +20 / +38 % slower,
  most likely from register pressure.
- **Causal handling:** each simdgroup loops only to `k_end = pos + min(T, r0 + 16)`, its own causal limit, so no
  fully masked block is ever loaded. The 64-bit per-element mask test (`long ka`, `qpos[]`) runs only on "edge" blocks
  (`k0 + KB > k_end || k0 + KB > pos0 + r0`), about one or two per simdgroup. Full blocks use the unguarded
  `lkt_fload`. Query blocks run longest first (`q0 = (nqb - 1 - tg.x) * bq`).
- **K / V reuse:** no threadgroup memory. The 8 simdgroups of a threadgroup read the same K / V rows at roughly the
  same time (L1 hits), but nothing keeps them in step: there are no barriers, and their `k_end` differs by up to 112
  keys.
- **Per-block ALU work (per lane, per 32-key block):**
  - Softmax: 16 scale multiplies, 16 max operations, 4 shuffles, 16 subtractions + 16 `exp2` (precise), a 16-add
    sum, 16 float-to-half conversions, 2 `exp2` for the correction, and **32 multiplies for the O rescale on every
    block**.
  - Address math: 16 fragment loads, each `kb + size_t(k0 + 32*pp) * ldk + c*16` (64-bit) plus `sc.y*ld + sc.x`
    inside `lkt_fload`.
  - A `none ? 0 : exp2(...)` select on every element.
- **Precision:** f32 S and softmax, P rounded to half, f32 O. `relaxed_precision = false` on both matmuls.

## 2. Ranked changes (mechanism, expected gain, risk)

Gains are given for the attention kernel at (T = 2048, pos = 6144) and converted to prompt-xl TTFT. One percent of
attention is about 6-8 ms of TTFT.

### R1. Conditional (lazy) O rescale: FA4 / llama.cpp style, threshold 8 in the log2 domain [highest value per effort]
- **Mechanism:** keep the running max `m` stale until the block max exceeds it by more than τ = 8. Branch on a
  simdgroup-uniform `simd_any(rmax > m + 8)`. In the common case (deep in the KV, the max has settled), skip
  `corr = exp2(m - mn)` and the 32 multiplies `Of *= corr`. P = exp2(s - m_stale) is then at most 2^8 = 256, which
  half represents with the same relative precision (max 65504). l and O stay f32. The final `O / l` is unchanged.
- **Sources:**
  - llama.cpp `ggml/src/ggml-metal/kernels/fa_tensor.metal` lines 197-212 (rescales only when `m > M + 8`, and the
    rescale of O is skipped when no row of the threadgroup moved: `sf[0] == ic0 + 1`, line 230).
  - FlashAttention-4 (arXiv 2603.05451; tridao.me/blog/2026/flash4) uses τ = log2(256) = 8.
- **Expected:** -3 to -8 % of attention (the O rescale is about 20 % of the non-matmul ALU work). Larger at deep
  positions, where most blocks don't move the max.
- **Precision:** the same f32 accumulation. P values above 1 are still rounded to half (relative 2^-11), so the
  existing test bound term "2^-11 max|v|" still holds. Results are not bit-identical to today, so rerun the kernel
  tests on the phone.

### R2. Strip the address math and int64 from the loop (MLX loader style; our own I4.21 Mac precedent)
- **Mechanism:**
  - Compute the per-lane fragment offset `sc.y*ld + sc.x` once, outside the loop (today `lkt_fload` recomputes it on
    every call, 16 times per block).
  - Advance two `const device half*` pointers by `KB * ldk` each block instead of `size_t(k0 + 32*pp) * ldk`.
  - Make the edge-mask arithmetic int32 (`ka`, `qpos` are `long` today: 64-bit compares are emulated on Apple GPUs).
- **Sources:**
  - MLX `steel_attention_nax.h` lines 518-519 (`K += BK * K_strides[2]` per block) and its loaders' once-per-thread
    coordinates.
  - lokinfer diary 2026-11-12, "int32 K / V tile offsets in lko_flash": -5.2 / -2.3 % of attention on the Mac.
- **Expected:** -2 to -6 %. The Mac counter study (I4.58) found ~15 % non-math ALU in our flash kernel vs ~7 % in
  MLX's, but that was the simdgroup kernel. Check whether the compiler already strength-reduces the tensor kernel
  before counting on it: `air-tt` can't disassemble tensor kernels, so use the ALU-utilization counter delta.
- **Risk:** low. The results are bit-identical.

### R3. Fold the scale into one FMA before the exp and drop the per-element selects (FA2 `scale_apply_exp2`)
- **Mechanism:**
  - Compute the row max on the raw S. The scale is positive, so the max commutes with it.
  - Compute `p = exp2(fma(s, qs, -m*qs))`: one FMA per element instead of a multiply, then a subtract.
  - Initialize m to `-FLT_MAX` (MLX `Limits<AccumType>::finite_min`, `steel_attention_nax.h` lines 176-180) so the
    `none ? 0 : exp2(...)` select disappears. Fully masked rows can only occur in edge blocks, which handle that
    case.
- **Sources:**
  - FlashAttention-2 `csrc/flash_attn/src/softmax.h` `scale_apply_exp2` ("exp2f(x * scale - max_scaled)", one FFMA).
  - MLX applies the scale as a separate multiply (lines 296-300), so this goes beyond MLX.
- **Expected:** -1 to -3 %. On the Mac (simdgroup kernel, I4.58) the selects alone gave nothing, but on the iPhone
  the NA does the matmuls, so the ALU is relatively more critical.
- **Precision:** an FMA rounds once instead of twice, which is slightly more accurate.

### R4. Measure-then-decide: offload part of the `exp2` to an FMA polynomial (FA4 software exp)
- **Mechanism:** P is rounded to half anyway, so a degree-3 minimax `exp2` (Cody-Waite split: integer part into the
  exponent bits, cubic on the fraction, relative error ~1e-4 < 2^-11) is accurate enough for P. Send a fraction
  (for example half) of each lane's 16 exponentials to the FMA pipe and keep the rest on the transcendental unit.
- **Source:** FlashAttention-4 (arXiv 2603.05451): polynomial `exp2` on the FMA units next to MUFU.EX2, with a
  tunable split.
- **Expected:** 0 to -8 %, and only if the counters show the transcendental / ALU limiter high while the
  `neural_accelerator_*` utilization is low.
- **Gate:** `prof-lokinfer counters` on the T = 2048 / pos 6144 microbench first. Our fast vs precise `exp2` A/B
  gave no gain (diary 2026-11-14), which hints the SFU is not the limiter. Build this only if the counters disagree.

### R5. GQA packing across simdgroups, not inside them, with lockstep barriers [medium effort, uncertain]
- **Mechanism:** a threadgroup = the 4 q heads of one kv head x 2 row blocks of 16 (8 simdgroups, 32 query rows),
  grid (T / 32, 8 kv heads).
  - Each simdgroup keeps today's register footprint, unlike `gqa2`, which doubled it.
  - All 4 heads share each K / V fragment at the same moment.
  - The 8 simdgroups cover only 2 row blocks, so their causal limits differ by at most 16 keys. With a
    threadgroup-uniform loop bound (MLX style, mask the extra keys), a `threadgroup_barrier(mem_flags::mem_none)` per
    block becomes legal and keeps the simdgroups in lockstep for L1 sharing.
  - A relaxed barrier (MSL 4.1) is cheap: 1.76x cheaper than a full barrier on M5 (research-runtime-replay-concurrency.md).
- **Sources:**
  - MLX `steel_attention_nax.h` lines 486-489: `threadgroup_barrier(mem_none)` mid-P·V for BV = 128, used purely as a
    scheduling fence.
  - The MPP guide notes (research-metal-perf.md): "A periodic threadgroup_barrier(mem_flags::mem_none) keeps
    simdgroups close along K to limit cache working set".
  - llama.cpp PR #30645 packs (token, head) rows sharing a kv head so each K/V block is read once per threadgroup
    (1.1-1.8x for decode, a different regime).
- **Expected:** -2 to +3 %. It helps only if L1 / L2 traffic is the limiter: per simdgroup the operand bytes per
  flop equal the GEMM's 32 x 32 tile (0.0625 B/flop), which runs at peak.
- **Alternative:** try just the barrier variant of the current kernel first, with a uniform loop bound per
  threadgroup, which costs up to 3.5 extra masked blocks for simdgroup 0. Use it only at large pos, where that waste
  is under 2 %.

### R6. Software-pipeline QK(j+1) before the softmax of block j (FA3 intra-warp overlap) [speculative]
- **Mechanism:** issue the S = Q K^T matmul of the next block before the ALU softmax of the current one, so the NA
  and the ALU overlap inside one simdgroup.
- **Cost:** a second S tile (+64 B per lane).
- **Expected:** 0 to -15 %, and only if the NA runs asynchronously to ALU issue within a simdgroup. No public source
  measures that on M5 / A19 (searched; none found). If occupancy is already high enough, other simdgroups provide
  the overlap.
- **Risk:** `gqa2` showed that register growth is expensive on this GPU. Build it only if the counters show both the
  NA and the ALU under 60 % busy.

### R7. Small items, each about 0-2 %, all cheap A/Bs
1. Pass float P straight into P·V with `relaxed_precision = true` (MLX, `nax.h` lines 401-408, and WWDC26-330's
   `get_left_input_cooperative_tensor<float, half, float>(ctQK)` with `is_compatible_as_left_input`). This removes 16
   float-to-half conversions per lane and block. But relaxed math truncates the low 13 mantissa bits
   (research-metal-perf.md), about 2x the P error bound of half rounding, so check the f16 bound tests first. The
   GEMM `naxr` A/B showed no gain.
2. Q not held in registers (MLX reloads Q every block, lines 259-273: frees 64 B per lane). It only pays if it lets
   `KB = 64` or a higher occupancy win. Try it together with KB = 64.
3. A head-major KV cache (`[kv_head][cap][64]`, like mlx-lm) makes each 32-key block one contiguous 4 KB. It is a
   large change (KV write, decode and prefill kernels); defer it unless the counters show TLB or SLC stalls.

### Rejected for this shape (with reasons)
- **KV-split (flash-decoding) for the late chunks:** 512 threadgroups of 256 threads per call already fill a ~6-core
  GPU, and longest-first ordering handles the tail. Splitting adds a combine pass. MLX gates its full-attention
  kernels at qL >= 1024 for the same reason (PR #3842 notes).
- **Larger Bq per simdgroup (32 rows) or KB = 64:** the same register growth as `gqa2` / `kb64`, both measured slower.
- **Chunk size 4096 / 8192 for attention:** causal FLOPs are identical. Chunk size only matters for the GEMMs and
  the LM head (todo item 7: no LM head on non-final chunks, ~3-5 ms per chunk).
- **f16 or half-precision softmax / S:** outside our f16 accumulation contract, with little ALU gain (Apple F16 and
  F32 issue at the same rate).

## 3. MLX and llama.cpp vs lokinfer, with file and line references

**MLX** (`ml-explore/mlx` main, fetched 2026-11-29): `mlx/backend/metal/scaled_dot_product_attention.cpp`,
`kernels/steel/attn/kernels/steel_attention_nax.h`, `kernels/steel/attn/nax.h`.
- **Dispatch** (`sdpa_full_self_attention_nax`, cpp lines 239-431): `bq = 64`, `bk = 32`, `wm = 4`, `wn = 1` at
  head_dim 64 / 128: 4 simdgroups x 16 rows, one q head per threadgroup (`kv_head_idx = tid.y / gqa_factor`, .h line
  113), grid (NQ, H, B).
  - **Same as ours:** no GQA packing.
  - **Worse than ours:** 4 simdgroups (we measured 8 at -1.8 %), and the grid is not reversed (no longest-first).
- **Causal** (.h lines 205-208, 327-367): `kb_lim` is uniform per threadgroup, from `q_max` of the whole 64-row
  block, and masking is applied for every `kb >= kb_min_causal`.
  - **Worse than ours:** we use a per-simdgroup `k_end`.
  - **Better:** the uniform bound makes barriers legal, which MLX uses at BV = 128 (lines 486-489).
- **Q reloaded every block** (lines 259-273), with `#pragma clang loop unroll_count(4)` on the head-dim loop (line
  258; PR #3843: +12 % at hd 128, 0 % at hd 64 on M5 Max).
- **Softmax:** `fast::exp2` (lines 65, 464), a separate scale multiply (lines 296-300), a rescale every block (no
  conditional skip), and `finite_min` init (no selects).
  - **Worse than ours / llama.cpp:** no lazy rescale.
  - **Better than ours:** no `none` selects.
- **`relaxed_precision = true`** on all NAX matmuls (`nax.h` lines 401-408). P·V takes the float S fragment as the
  left input (`Stile.frag_at`, .h lines 509-515).
- **Aligned-K trick:** a cache slice is widened to a multiple of `bk` (cpp lines 274-298; PR #3842: the unaligned-K
  path costs ~13 %). We already use unguarded full-block loads.
- **Published numbers (M5 Max 40-core, causal 8192 x 8192, 16 q / 2 kv heads):**
  - hd 64: 2.44 ms ≈ 56 TF/s (1.4 TF/s per core); hd 128: 54 TF/s (PR #3843).
  - hd 256 dsplit: 2048 x 8192 in 5.77 ms. "Accumulator byte budget" was the limiter (half accumulators +51 %;
    PR #3842).
  - Scaled to a ~6-core phone GPU at the same per-core rate, that is ~8.4 TF/s, the same order as our estimated
    7.7 TF/s marginal. That is consistent with lokinfer being at or near MLX-class efficiency here; confirm it on the
    phone (section 4).

**llama.cpp** (`ggml-org/llama.cpp` master, `ggml/src/ggml-metal/kernels/fa_tensor.metal`, `ggml-metal-ops.cpp`
lines 3316-3361 / 3923-4016, `ggml-metal-impl.h` lines 140-143):
- **Configuration:** Q = 32 queries, C = 64 keys, NSG = 8 per threadgroup. `execution_simdgroups<8>` matmuls on
  threadgroup tensors: Q is staged in threadgroup memory pre-scaled, S (float) and P (half) round-trip through
  threadgroup memory, and there are 3 `threadgroup_barrier(mem_threadgroup)` per block (lines 165, 227, 244).
  - **Worse than ours:** we keep everything in registers with no barriers.
- **Mask-block pre-pass** (`fa_aux.metal` `kernel_flash_attn_ext_blk`, lines 202-255) classifies each (Q, C) block:
  0 = skip, 1 = masked, 2 = all zero, so no mask is read. The main loop still walks every KV block and `continue`s on
  0 (lines 147-156).
  - **Worse than ours:** our causal limit is analytic, with no pre-pass and no walk.
- **Lazy rescale, τ = 8** (lines 197-212), plus skipping the O rescale when no row moved (line 230).
  - **Better than ours:** the source of R1.
- **Published (PR #29570, M5 Pro 20-core):** hs = 64, non-causal kv = 16384 at 9.01 TF/s, about 0.45 TF/s per core
  (a third of MLX per core). The original tensor FA PR is #29570 (2026-10-02); the small-batch GQA variant PR #30645
  is decode-only.
- **Per-device tuning table:** `ggml-metal-tuning.cpp` covers the vec (decode) kernel only. The tensor kernel uses
  fixed constants.

**Apple** (WWDC26 session 330, "Metal TensorOps"):
- FlashAttention with each simdgroup owning full S rows (our design), `execution_simdgroup` scope, `reduce_rows` /
  `map_iterator` softmax.
- A destination cooperative tensor reused directly as the left input of P·V when `is_compatible_as_left_input`
  holds (Metal 4.1 / OS 27), otherwise a round-trip through threadgroup memory.
- No numbers given. The NA is "for dense compute-bound work such as prefill".

**Others:** BaseRT (arXiv 2607.19438), "kernels are fastest reading operands straight from device memory and letting
the cache hierarchy work" (no attention-only numbers); kokon PR #50 (M5 Pro attention on NA 60 -> 28 ms);
scratchy #118 (fp8 KV, outside our bounds).

## 4. Measurement plan

1. **Settle the share (about 30 min, phone).**
   - `prof-lokinfer` profile of the 1B prefill graph at T = 2048 for pos = 0 / 2048 / 4096 / 6144, run as 4 separate
     calls on a pre-filled cache, or one prompt-xl prefill with per-kernel times. Record attention ms and TF/s per
     chunk with the work formula `4 * T * (pos + (T+1)/2) * 64 * 32`, per layer.
   - Compare against the 7.7 TF/s marginal estimate. If attention is already above 8 TF/s at depth, cap the effort
     at R1-R3.
2. **Microbench (new cases, no repo edit by this research).**
   - Llama shapes in `bench/kernels/bench_f16_fused_gpu.py`: `gqa_case` with q (T, 2048), caches (cap, 512),
     32 / 8 heads. Today's cases are Qwen 16 / 8 x 128.
   - Cases: T = 2048 at pos ∈ {0, 2048, 4096, 6144}, plus T = 512 at pos 7680 (a warm-turn shape).
   - Distinct caches per layer (16 sets) so SLC reuse matches the model. Time-based warm-up, ≥ 30 runs, ≥ 2 s,
     median and p10. Report TF/s.
3. **Counters.**
   - `prof-lokinfer counters` on (2048, 6144): ALU utilization and limiter, F32 utilization,
     `neural_accelerator_*` utilization, occupancy and `occupancy_target_influences` (register pressure),
     `l1_cache_limiter`, `last_level_cache_limiter`.
   - These decide R4 (SFU / ALU-bound?), R5 (L1-bound?) and R6 (both NA and ALU under-used?).
4. **Reference ceiling on the phone.** Run MLX Swift `MLXFast.scaledDotProductAttention` (already deployed for the
   E2E baselines) on the same 4 shapes, q (1, 32, 2048, 64), k/v (1, 8, pos + 2048, 64), mask "causal". MLX's NAX
   kernel is our structural twin, so that gives the delta on this exact GPU.
5. **A/B per change.**
   - A second metallib (`LOKINFER_METALLIB`, the I4.58 method) or a template knob behind a setting, for example
     `f16.attn_tensor_lazy`, `f16.attn_tensor_lockstep`.
   - Microbench first: keep a change if it is ≥ 2 % faster at pos 6144 and not slower at pos 0.
   - Then the phone kernel tests (slow tier, hd 64 + 128).
6. **In-model A/B.**
   - `prof-lokinfer tune llama3_1b_prefill -d iphone-gpu` pairs, alternating, ≥ 4 rounds, on prefill 2048 at
     pos 0 and 6144.
   - Then the E2E prompt-xl TTFT in a recorded interleaved session (lokinfer A vs B, cooled phone, thermal state
     logged).
   - The gain to expect: (attention ms) x (kernel % gain). At ~600 ms, R1 + R2 + R3 ≈ 35-90 ms of TTFT (2-4 %).
7. Time estimate: steps 1-4 about 1.5 h; R1-R3 build + A/B about 3-4 h; R5 about 3 h; R4 / R6 only if the counters
   call for them.

## Sources

- MLX source (raw GitHub, main): scaled_dot_product_attention.cpp, steel_attention_nax.h, nax.h; PRs
  https://github.com/ml-explore/mlx/pull/3843, https://github.com/ml-explore/mlx/pull/3842,
  https://github.com/ml-explore/mlx/pull/4723
- llama.cpp source (raw GitHub, master): kernels/fa_tensor.metal, kernels/fa_aux.metal, ggml-metal-ops.cpp,
  ggml-metal-impl.h; PRs https://github.com/ggml-org/llama.cpp/pull/29570, https://github.com/ggml-org/llama.cpp/pull/30645
- WWDC26 session 330: https://developer.apple.com/videos/play/wwdc2026/330/
- FlashAttention-4: https://arxiv.org/pdf/2603.05451.pdf, https://tridao.me/blog/2026/flash4/,
  https://mlc.ai/modern-gpu-programming-for-mlsys/chapter_flash_attention/index.html
- FlashAttention-2 `csrc/flash_attn/src/softmax.h` (`scale_apply_exp2`)
- BaseRT: https://arxiv.org/html/2607.19438v1; kokon PR: https://github.com/GabrieleLozupone/kokon/pull/50;
  scratchy #118: https://github.com/AI-native-Systems-Research/scratchy/issues/118
- Local: docs/kernels/attention.md, docs/optimization-diaries/kernel-prefill-attention.md,
  docs/optimization-diaries/llama3-f16-iphone-gpu.md, docs/optimization-diaries/llama3-1b-e2e-f16-iphone-gpu.md,
  docs/impl-notes/research-attention-kv-fusion.md, docs/impl-notes/research-metal-perf.md
