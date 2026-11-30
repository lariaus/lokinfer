# Mac long-key causal prefill attention: why 4.5-6.2 TF/s, and a design for ~7.5-8.5 TF/s

Read-only research, 2026-11-30. I ran no GPU jobs, builds, benchmarks, locks or git commands. Numbers come from lokinfer's docs and diaries, from the sources in §7, or from arithmetic on those. "(inferred)" marks my own estimates.

Target: M2 Max, 30-core GPU, Apple8. Peak f16 = f32 FMA ≈ 10.74 TF/s at 1398 MHz. Llama-3.1-8B: 32 q heads, 8 kv heads, hd 128. Prefill chunks of T = 2048 at pos 0, 2048, 4096 and 6144.

## 0. The measured baseline, restated

Useful FLOPs per layer, from f16_gpu.cpp `addWork`: 4·hd·H·T·(pos + (T+1)/2) = 33.55 M·(pos + 1024.5).

| chunk | GFLOP / layer | today | TF/s | kernel (models/llama3 runtime_options `f16.attn_flash2 = keys<=2048:off; *:bk16_q0_f0`) |
|---|---|---|---|---|
| pos 0 | 34.4 | 7.59 ms | 4.53 | `lk_f16o_attn_gqa_hd128` = `lko_flash<128,1>` (BK 32, Q f32 in registers) |
| pos 2048 | 103.1 | 17.59 ms | 5.86 | `lk_f16o_attn_gqa2_hd128_bk16_q0_f0` (`lko_flash2`, BK 16, Q f32 in registers) |
| pos 4096 | 171.8 | 27.94 ms | 6.15 | same |
| pos 6144 | 240.5 | 41.25 ms | 5.83 | same |
| sum | 549.8 | 94.4 ms × 32 layers = **3.02 s** | 5.83 avg | |

Both kernels use 4 simdgroups × 8 query rows (128 threads), one q head per threadgroup, longest blocks first, and a per-simdgroup causal skip (`k_mine`). Note that `bk16_q0_f0` keeps Q in **f32 registers**: `q0` means no Q staged in threadgroup memory.

## 1. Why the kernel sits at 4.5-6.2 TF/s

### 1.1 Instruction mix per 32 keys, one simdgroup (8 rows), hd 128 (inferred from the source)

| work | lko_flash (BK 32) | lko_flash2 bk16_q0_f0 (2 tiles of 16) |
|---|---|---|
| 8×8×8 MMAs: Q·Kᵀ + P·V | 64 + 64 = 128 | 128 |
| MMA issue cycles (512 FMA = 16 lane-cycles each) | ≈ 2048 | ≈ 2048 |
| TG fragment loads (`simdgroup_load` K transposed, V) | 64 + 64 | 64 + 64 |
| K/V staging per thread (device half4 load + TG store) | 16 + 16 | 16 + 16 (loader offsets precomputed) |
| threadgroup barriers | 2 | 4 |
| softmax per lane (8 S elements per lane per 32 keys): max | 8 + 2 shuffles + 2 | 2 × (4 + 2 + 2) |
| exp2 | 8 + 1 corr | 8 + 2 corr |
| subtract / sum / l update | 8 + 8 + 1 | 8 + 8 + 2 |
| -inf selects (`none ?`) | 9 | 0 (`-FLT_MAX` init) |
| **O rescale (32 f32 per lane, per tile)** | **32 FMUL** | **64 FMUL** |
| edge masking | diagonal tiles only | diagonal tiles only |

- **MMA share.** Non-MMA work is about 250-300 issue slots against about 2048 MMA cycles, i.e. 12-15 % overhead. That matches the counter result (I4.58): ALU 72 % but F32 57 %, so about 15 % of ALU is non-math.
- **exp2 is not the problem on M2** (philipturner/metal-benchmarks):
  - EXP2_32 takes 4 cycles in a separate special-function pipe, and co-issues with FMUL ("EXP2 + FMUL = 4.02").
  - At hd 128 there is 1 exp per 512 MMA FLOP. At 6 TF/s that uses ≈ 0.9 % of exp capacity.
  - So FA4's software-exp2 polynomial does **not** port: it would add about 6 FMA-pipe ops and a slow integer shift per element.
- **BK 16 doubles the per-key softmax bookkeeping.** The O rescale (32 FMUL per lane per tile), the max reductions and the correction exp all run once per 16 keys. That is why `bk16` gains only 4-11 % over `bk32` despite its smaller footprint.

### 1.2 The real limit: latency hiding at 12 % occupancy

- **The gap.** ALU limiter 72-74 % with F32 at 57 % means about 28 % of issue cycles are stalls, not overhead.
- **Occupancy.** Measured at 12.3 % (I4.58). MLX steel at 13.2 % is the same.
  - research-apple-kernel-libs.md notes that ALU utilisation saturates at **24 simdgroups per core**.
  - 12 % of the core's slots is about **12 simdgroups per core: half of that** (inferred: 12.5 % × 96 slots).
- **Two independent causes each land at about 12 simdgroups** (inferred; check with the static register report, §4 E0):
  1. **Threadgroup memory.**
     - lko_flash stages 2 × 32 × 136 × 2 B = **17.4 KB** per threadgroup.
     - With about 60-64 KB per core, that allows 3 threadgroups, i.e. 12 simdgroups per core.
     - bk16_q0 uses 8.7 KB, so this cause does not apply to it.
  2. **Registers.**
     - Tile state per lane:
       - lko_flash: Q 32 f32 + O 32 + S 8 ≈ 74 floats;
       - bk16_q0: Q 32 + O 32 + S 4 = 68 floats.
     - The fully unrolled 16 × NKB loops let the compiler hoist fragment loads.
     - research-register-occupancy.md measured that a kernel with **64 live floats compiles to r86, i.e. max 576 threads**.
     - So these kernels are likely at about r100-r127: 384-576 threads per core, or 12-18 simdgroups.
- **Short dependency chains (inferred).** In Q·Kᵀ each simdgroup has only NKB independent accumulators:
  - BK 16 has **2 chains** of 16 dependent MMAs; BK 32 has 4.
  - With about 3 simdgroups per scheduler that is thin cover for the MMA latency.
  - P·V has 16 independent chains, so it is fine.
- **Why the old fixes failed.** Half-Q fragments, RB = 2, the head-dim split, the GQA pair (256 threads), and 64-key phased tiles each traded one resource for another:
  - more registers;
  - more threadgroup memory;
  - more threads per threadgroup on a register-bound kernel.
  
  None of them cut the **per-thread register count and the threadgroup memory at the same time while lengthening the key traversal**. That combination is what MFA does.
- **Why the GQA pair was +4.5 % slower.** K/V traffic is not the limit; agreed. The pair kernel doubled the threadgroup to 256 threads at the same per-thread footprint, so it cut threadgroups per core.

## 2. What MFA and MLX do differently

### 2.1 metal-flash-attention, Apple8 forward, D = 128, mixed precision

Read from source (`AttentionDescriptor+Parameters.swift` `forwardMixed`, non-Apple9 row `| 128 | 32 | 128 | 32 | Q |`; `AttentionKernel+{Softmax,Accumulate,OuterProduct,Caching}.swift`).

| parameter | MFA | lokinfer bk16_q0 |
|---|---|---|
| rows per threadgroup / threads | 32 / 128 (4 sg × 8 rows) | 32 / 128 |
| **keys per iteration (traversal)** | **128** | 16 |
| head-dim blocking | **D sliced in 4 × 32** for both GEMMs | none (full 128) |
| Q | **f16 registers**, 16 frags = 16 regs, loaded from device once | f32 registers, 32 regs |
| S / P | **f16 registers**, 8 × 128 per sg (16 regs); S accumulated in f16 ("FFMA16 to FP16", error 5e-3 → 5e-2) | f32, 8 × 16 |
| **O** | **not cached at D = 128**: per (128-key block, 32-wide D slice), the 8 × 32 f32 tile is loaded from device O, × correction, += P·V, stored back ("intentional register spilling") | 8 × 128 f32 in registers (32 regs) |
| threadgroup memory | one 128 × 32 f16 slice = **8 KB**, reused for K and V | 8.7 KB |
| K/V load | simdgroup 0 alone, `simdgroup_async_copy` 2D then immediate wait (no overlap) | all 128 threads, half4 |
| barriers | 2 per D slice per GEMM = 16 per 128 keys (0.125 / key) | 4 per 32 keys (0.125 / key) |
| softmax | row max over 16 f16 pairs + 2 `simd_shuffle_xor`; `if (m_new > m) { corr = fast::exp2(m - m_new); m = m_new; }`; `P = half(fast::exp2(float(S)·scale_log2 − m))`; l in f32; 1/l applied in the last block's PV | always rescale |
| pipeline | `maxTotalThreadsPerThreadgroup = 1024` ("force the occupancy to 1024 on M1") | `max_total_threads_per_threadgroup(128)` |
| edges | R and C as function constants; padded S set to `-0.875·HALF_MAX/log2e`; no causal and no GQA upstream | runtime |

- **Register budget (inferred).** About 16 (Q) + 16 (S/P) + 8 (O slice) + temporaries ≈ 50 registers, which fits the 1024-thread budget (≤ 104 halves).
- **Measured.**
  - MFA README: M1/M2-architecture forward **85 % ALU at D = 128** (M1 Max, ≈ 4500 GINSTRS of 5308).
  - On this Mac (I4.7, research-apple-kernel-libs.md §1a), non-causal D = 128:
    - **8.58 TF/s** at T = 2048;
    - 8.33 at T = 3900;
    - 7.97 at T = 1500.
- **Newer MFA work.** PR #35 (bghira, open, 2026-10-08) replaces the async copy with **double-buffered K/V via 16-byte vector loads and one barrier per traversal iteration**, with Q in registers.
  - Result: 40.4 → 33.0 ms on 5952 × 72, 16 heads.
  - The device is not stated; bf16 suggests M3+.
  - Causal and odd-length tests pass. It confirms that async copy is not essential.

### 2.2 MLX steel_attention, M2, D = 128

Read from local source: `lokinfer-baselines/.venv-mlx/.../steel/attn/kernels/steel_attention.h`.

- **Tiles:** BQ 32, BK 16, 4 × 1 simdgroups.
- **Operands:**
  - Q is pre-scaled in threadgroup memory, 1 fragment reloaded per D step;
  - K is transposed into a shared K/V buffer, and the V load is issued before the softmax;
  - MMA is float × float;
  - `fast::exp2`; always rescale; `finite_min` init.
- **Causal:** a threadgroup-uniform `kb_lim`, with masking on the last 2-3 blocks.
- **Measured here:** 5.93 TF/s at T = 2048, the same occupancy as ours.
- **The limit:** MLX is the same design class as lko_flash2. Its edge over us is 12-19 % at most, so it is **not** the ceiling.

### 2.3 llama.cpp `kernel_flash_attn_ext` (non-vec, f16)

Read from local source: `llama.cpp-e2e/ggml/src/ggml-metal/ggml-metal-impl.h:137-138`, `kernels/fa_common.metal`.

- **Tiles:** 8 query rows per threadgroup (NQPSG 8), 64 keys per simdgroup step (NCPSG 64).
- **Memory placement:**
  - S and O are held in **threadgroup memory**;
  - softmax runs one row per simdgroup with `simd_max`/`simd_sum`;
  - K/V are read directly from device memory.
- **Causal:** a precomputed block-class pass (`kernel_flash_attn_ext_blk`: skip / mask / no-mask), worth +12-16 % at pp2048-16384 (PR #16372).
- **Speed:** about 5 TF/s scaled to an M2 Max (agent estimate from PR #10171's M2 Ultra numbers). This is not a better reference.

### 2.4 Other references

- **ThunderMittens attn_fwd.metal** (M2 Pro):
  - 1 simdgroup per threadgroup, 8 rows, 8-key blocks;
  - no threadgroup memory; Q pre-scaled by scale·log2e; non-causal;
  - "±15 % of MLX".
  - It shows that the register-direct design is competitive, but it is no ceiling.
- **mlx-mfa 1.2.1** (M1 Max, D = 128):
  - causal 1.56× / 1.72× SDPA at 4k / 8k (old SDPA without block skip);
  - non-causal 0.91×;
  - comment: M1/M2 keep BK 32, M3+ uses 64.

### 2.5 FlashAttention-2/3/4: what ports to Apple8

| idea | ports? | note |
|---|---|---|
| FA2: deferred 1/l, split Q across warps, causal block skip | yes, already done | ours, MLX and MFA all do it |
| FA2/FA4 LPT (longest blocks first) | already done | `nqb - 1 - tg.x` |
| **FA4 lazy rescale** (`flash_attn/cute/softmax.py`: skip the O/l rescale unless the max grows by more than 8 in the log2 domain; exact, since O and l share the stale reference) | **yes** | Make the decision simdgroup-uniform with `simd_all(m_new − m ≤ 8)`. With P in half, keep threshold ≤ 8 (P ≤ 256; fp16 max 2^16). Removes the O rescale on most blocks once the max settles (inferred). |
| FA3 intra-warp pipelining (Q·Kᵀ of block j+1 interleaved with the softmax of j) | partly | No async MMA on Metal, but issuing the next block's independent MMAs before the softmax gives ILP. It costs one more S tile; second rank. |
| FA4 polynomial exp2 | **no** | exp is about 1 % of the work on M2 (§1.1) |
| FA3/4 TMA, warp specialisation, async copy | no | async copy is front-end-banned on macOS 27 (research-apple-kernel-libs §3) and not needed (PR #35) |

## 3. Ranked design: `lko_flash3` (MFA structure, lokinfer's accuracy contract)

Goals: **(a)** at most about 52 registers per thread (≤ 104 halves, so the pipeline can be built with `max_total_threads_per_threadgroup(1024)` without spills); **(b)** ≤ 8 KB of threadgroup memory per threadgroup (7 threadgroups = 28 simdgroups per core, above the 24-simdgroup saturation point); **(c)** a long key traversal so softmax and rescale bookkeeping is amortised and Q·Kᵀ has many independent chains; **(d)** S in f32. lokinfer's contract is "f32 softmax". MFA's f16-accumulated S (error to 5e-2) is not acceptable by default.

### 3.1 Design A (primary)

**Layout and registers**
- **Shape.** 128 threads = 4 simdgroups × 8 rows (BQ 32), one q head per threadgroup, longest blocks first, as today.
- **Key traversal.** **BK = 64** keys per iteration, so S/P is 8 × 64 f32 = 8 fragments = **16 registers**, with 8 independent Q·Kᵀ chains (4× today's BK 16).
  - BK 128 with f32 S would be 32 registers. That is the second variant for E0/E1 to price; it is MFA's choice only because MFA's S is f16.
- **Q.** **f16 registers**, unscaled, so Q stays exact: 16 fragments = **16 registers**, loaded once from device.
  - Fold `scale·log2e` into the exp argument as one FMA: `p = exp2(s·qs − m)`, with m kept in the scaled domain. That is zero extra ops versus today's "scale after MMA" (`q1` path) or the f32-Q registers (`q0`).
- **O, two sub-variants** (pick by the E0 register report):
  - **A1, MFA spill:**
    - per 64-key block, per 32-wide D slice: load 8 × 32 f32 of O (4 fragments = 8 registers) from a per-threadgroup f32 scratch in device memory, which stays L1/L2-resident;
    - fold the correction into the reload;
    - += P·V for that slice, store back;
    - convert to half with 1/l on the last block.
    - Footprint ≈ 16 + 16 + 8 + about 10 = **about 50 registers**.
    - Scratch: 32 q heads × 2048 rows × 128 × 4 B = **32 MB per chunk**, reused per layer. The compiler-planned scratch already exists for decode partials.
  - **A2, O resident:** 32 registers for O, about 74 in total, max about 640 threads (r120-r128 range). This is simpler, but occupancy only rises from about 12 to about 20 simdgroups per core.
- **P precision.** Convert P to **half** before P·V (MFA, and lokinfer's own iPhone tensor path, whose tests already carry the 2^-11·max|v| term).
  - P·V then runs as half × half → f32.
  - This frees the f32 S registers early.

**Staging, softmax and masking**
- **Threadgroup memory.** K and V **D-sliced**: a 64-key × 32-dim half slice is 4.3 KB with +8 padding. **Double-buffer** it: 2 × 4.3 KB = **8.7 KB**.
  - All 128 threads stage with half4 loads (lko_flash2's precomputed loader offsets).
  - **One barrier per slice** (PR #35): stage slice d+1 while the MMAs consume slice d.
  - That is 8 slices per 64 keys (4 K, 4 V), i.e. 8 barriers per 64 keys: the same 0.125 per key as today, while threadgroup memory roughly halves.
- **Softmax per 64 keys (16 elements per lane):**
  1. max over 16 elements, then 2 `simd_shuffle_xor`;
  2. **lazy rescale**: if `simd_all(mn·… − m ≤ 8)`, keep m and skip both the correction and the O multiply. Otherwise take the correction exp2 and fold it into the O reload (A1) or multiply (A2);
  3. 16 FMA + 16 exp2;
  4. 16 adds into l (f32);
  5. 16 f32 → half converts.

  That is about 70 ALU ops per 64 keys against about 4096 MMA cycles: **about 2 % overhead, against about 12-15 % today**.
- **Causal masking:**
  - threadgroup-uniform block limit `kb_lim = ceil((pos + q0 + 32)/64)`;
  - element mask only on the last (diagonal) block, behind a uniform branch;
  - `-FLT_MAX` init.
  - Waste is about 32 keys per row block on average: 3 % at pos 0, under 0.5 % at pos 6144.
  - Drop the per-simdgroup `k_mine` skip inside a 64-key block. It only saved part of the diagonal.
- **Pipeline.**
  - `max_total_threads_per_threadgroup(1024)` for A1 (check 0 spill ops in the static report), or the smallest value without spills for A2.
  - Specialise on hd and on aligned / tail via function constants or template parameters.
- **Unrolling.**
  - Fully unroll the inner 8 × 4 (keys × D-slice) MMA loops.
  - `unroll(disable)` the outer D-slice loop of P·V when O is spilled (MFA does this to bound code size and live ranges).
  - Add `simdgroup_barrier(mem_none)` fences around fragment loads only if the static report shows hoisting blows the register count.

### 3.2 Design B (second): GQA-packed rows on top of A

- One threadgroup = the **4 q heads of a kv head × the same 8 query rows**: simdgroup s = head 4·kv + s.
- Still 128 threads, so the per-simdgroup state is unchanged (the pair kernel's mistake was doubling the threads).
- **Effects:**
  - every K/V slice is staged once for 4 heads (4× less staging per FLOP);
  - all 4 simdgroups share the same causal extent, so there is no intra-threadgroup imbalance;
  - the diagonal waste spans 8 positions instead of 32.
- **Cost:** 4× more threadgroups (8 rows each), and Q for 4 heads × 8 rows is still 16 registers per simdgroup.
- **Expected:** +0-5 % over A (K/V traffic is not the limiter). Try only after A works.

### 3.3 Design C (third): intra-simdgroup software pipelining (FA3-style)

- Issue the next block's Q·Kᵀ MMAs, which are independent, before the current block's softmax / P·V.
- It costs one more 16-register S tile; it only pays if E0 shows A1 lands well under 104 halves.
- **Expected:** 0-5 %.

### 3.4 Not recommended

- f16-accumulated S (lossy; would need the user's sign-off and accuracy tests).
- FA4 software exp2.
- Async copy (front-end-banned).
- A 256-thread threadgroup.
- BK > 64 with f32 S unless E0 shows it fits.
- K/V fragments straight from device memory: tried on GPT-2 and slower, and Apple8 MFA also stages them.

### 3.5 Expected TF/s and TTFT (inferred)

- **MFA anchor.** MFA reaches 8.0-8.6 TF/s per visited block on this Mac at T = 1500-3900, with S in f16.
- **Discounts:**
  - f32 S at BK 64 instead of f16 at BK 128: the MMA rate is equal (FFMA32 = FFMA16 in simdgroup_matrix, 102 vs 102 per cycle per core); the cost is registers and a shorter traversal: −3..−8 %;
  - the strided [T, H·128] layout: about 0;
  - the causal diagonal: −1..−3 %.
- **Central estimate:** **≈ 7.8 TF/s** (range 7.0-8.5).

| chunk | today | at 7.0 TF/s | **at 7.8** | at 8.5 |
|---|---|---|---|---|
| pos 0 | 7.59 ms | 5.1 (diagonal-heavy, ×0.95) | 4.6 | 4.3 |
| pos 2048 | 17.59 | 14.7 | 13.2 | 12.1 |
| pos 4096 | 27.94 | 24.5 | 22.0 | 20.2 |
| pos 6144 | 41.25 | 34.4 | 30.8 | 28.3 |
| per layer | 94.4 | 78.7 | **70.6** | 64.9 |
| × 32 layers | 3.02 s | 2.52 s | **2.26 s** | 2.08 s |
| prompt-xl TTFT (≈ 16 s, attention 19 %) | – | −0.50 s (−3.1 %) | **−0.76 s (−4.8 %)** | −0.94 s (−5.9 %) |

- **Result:** attention time drops 17-31 %; **TTFT on prompt-xl drops ≈ 3-6 %, about −5 % central**. This is consistent with the earlier K4 estimate of −4..−8 %.
- **Under the sustained-clock throttle (≈ 1119 MHz):** all kernels slow in proportion, so the TTFT share is about the same.
- **Smaller prompts:** at 2048 tokens attention is about 4-6 % of TTFT, so the gain is about 1 %.

## 4. Smallest experiments before writing lko_flash3

### E0. Static register / occupancy report: no GPU, about 30 min

This confirms or refutes §1.2.

- **Pipeline:** use the metal-tt → metal-source → applegpu path in docs/impl-notes/research-register-occupancy.md (verified on this Mac, `applegpu_g14s`).
- **Measure on:**
  - `lk_f16o_attn_gqa_hd128`;
  - `lk_f16o_attn_gqa2_hd128_bk16_q0_f0` and `_bk16_q1_f1`;
  - MLX `steel_attention_float16_bq32_bk16_bd128_wm4_wn1`.
- **Read off:** registers (highest rN), spill ops, and pipeline max threads.
- **Decides:**
  - if bk16_q0 is above about r100 (under 640 threads), the register story holds;
  - if lko_flash is at r ≤ 104 but still at 12 % occupancy, threadgroup memory (17.4 KB) is the limit, and design A's 8.7 KB fixes it.

### E1. Port one known config as a standalone microbench kernel: about 2-3 h

This answers the one open question: does MFA's structure keep ≥ 7.5 TF/s with **f32 S**?

- **Kernel.** Write only the non-causal inner loop of design A1: Q f16 registers, BK 64, D-sliced double-buffered K/V, f32 S, half P, O spilled to an f32 scratch, plain loads, no causal.
- **Shapes.** One head-group dispatch of the Llama shape at the 4th-chunk size: T = 2048 queries × 8192 keys, 32 q / 8 kv heads, strided layout.
- **Comparison.** Time it against `bk16_q0_f0` on the same non-causal shape.
  - Non-causal FLOPs = 4·128·32·2048·8192.
  - Reuse the attention kernel bench in `bench/kernels`; the caller's lock rules apply.
- **Variants to time in the same run:**
  - BK 64 vs 128;
  - O spilled (A1) vs resident (A2);
  - pipeline max threads 1024 vs 128.
- **Cross-check with E0** that 1024 gives 0 spills.
- **Gate:**
  - **≥ 7.5 TF/s:** write the causal / GQA kernel (design A, then B), add the tests (one-rounding contract plus the half-P term already used on the iPhone path), and A/B on prompt-xl.
  - **≤ 6.5:** stop. The remaining lever would be f16 S, which is an accuracy-policy question for the user.
  - **In between:** try design C on top before deciding.
- **Shortcut (optional, uncertain).** The I4.7 MFA harness (built through the IR async-copy route) is not in the repo or the scratchpad any more, so regenerating MFA with `lowPrecisionIntermediates = false` would mean rebuilding that harness. E1's hand port is about as cheap and closer to what we would ship.

### E2. Settings-only check (independent, about 30 min)

The mac_long_prefill.md S4 item:

- tune `f16.attn_flash2` on the Llama shapes (bk8/16/32 × q0/q1 × f0/f1; the current rule was tuned on Qwen's 16/8 heads);
- `f16.attn_prefill_nsg` 2/4/8 at pos 0 (lko_flash path).

This bounds what is free today. It is not a substitute for E1.

## 5. Risks

- **Spill cost.** MFA's O spill on M2 depends on L1/L2 hits: 4 × 1 KB per simdgroup per block. A 32 MB per-chunk scratch exceeds the 48 MB SLC working set only marginally; A2 avoids it if E0 shows its footprint fits.
- **Accuracy.** Half P adds ≤ 2^-11·max|v| per output; that is the existing iPhone-path term. Lazy rescale is exact up to rounding (P ≤ 256 in half).
- **Short prompts.** pos 0 (keys ≤ 2048) is diagonal-heavy: keep lko_flash in the rule for T < 512 until it is measured.
- **iPhone.** This is Mac (Apple8) only. The iPhone uses the tensor-op kernel, and Apple9+ allocates registers dynamically.

## 6. Bottom line

The kernel loses to MFA not on exp or K/V traffic but on latency hiding. About 12 simdgroups per core (half of the 24 needed) are resident, because of a large per-thread register footprint (O 8 × 128 f32 plus Q f32) and/or 17 KB of threadgroup memory. On top of that, the short key tiles (16-32) give few independent MMA chains and re-run the softmax bookkeeping every 16-32 keys. MFA's recipe fixes all three: Q in f16 registers, a long key traversal, D-sliced 8 KB K/V staging, and O spilled per D slice under a 1024-thread register budget. Adapted with f32 S, BK 64, double-buffered slices, lazy rescale and causal block limits, it should reach about 7.8 TF/s (7.0-8.5). Validate with E0 (static registers) and E1 (a non-causal microbench port), then build.

## 7. Sources

**Local (read):**
- `kernels/gpu/f16_fused.metal`:
  - 1930-2120 (`LkoFlashArgs`, `lko_flash`, `lko_flash_split`);
  - 2250-2290 (`lk_f16o_attn_gqa`);
  - 2290-2580 (`lko_flash2`, `lk_f16o_attn_gqa2`, `lk_f16o_attn_gqa_pair`, `_split`).
- `kernels/gpu/f16_gpu.cpp`:
  - 3282-3370 (GqaState / settings);
  - 3425-3470 (`runOptGqa` prefill dispatch, `addWork`).
- `models/llama3/runtime_options.json`.
- lokinfer docs:
  - `docs/kernels/attention.md`;
  - `docs/optimization-diaries/kernel-prefill-attention.md`;
  - `docs/impl-notes/mlx-attention-vs-lokinfer.md`;
  - `docs/impl-notes/research-apple-kernel-libs.md` (MFA measured on this Mac, async-copy route, 24-simdgroup saturation);
  - `docs/impl-notes/research-register-occupancy.md` (register → max-threads table, static report pipeline).
- `mac_long_prefill.md` (K4, S4; the requested "llama3-mac-long-prefill-research.md" does not exist in docs/impl-notes, and this is the doc carrying K4).
- `llama.cpp (b12845) ggml/src/ggml-metal/ggml-metal-impl.h:137-146`, `kernels/fa_common.metal`.
- `mlx 0.32.5 steel/attn/kernels/steel_attention.h`.
- MFA raw sources (saved by the research agent): `mfa_notes/src/` (Parameters.swift lines 106-120, Softmax.swift lines 271-321 verified by me).

**Online:**
- metal-flash-attention:
  - https://github.com/philipturner/metal-flash-attention (README; `Sources/FlashAttention/Attention/AttentionDescriptor/AttentionDescriptor+Parameters.swift`, `AttentionKernel/AttentionKernel+{Source,Softmax,Accumulate,OuterProduct,Caching}.swift`, `GEMM/GEMMHeaders.swift`)
  - https://github.com/philipturner/metal-flash-attention/pull/35 (fast forward path: register Q, double-buffered K/V, one barrier per iteration), PRs #30 and #31, issue #32 (causal forks)
- https://github.com/philipturner/metal-benchmarks (EXP2 4 cycles, co-issue with FMUL, FFMA16 = FFMA32, simdgroup_matrix ~80 % of peak)
- https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/steel/attn/kernels/steel_attention.h
- llama.cpp:
  - https://github.com/ggml-org/llama.cpp `ggml-metal/kernels/fa_common.metal`
  - PRs #10171 and #16372
- FlashAttention papers:
  - https://arxiv.org/html/2307.08691 (FA2)
  - https://arxiv.org/html/2407.08608 (FA3)
  - https://arxiv.org/html/2603.05451 and https://tridao.me/blog/2026/flash4/ (FA4)
  - https://github.com/Dao-AILab/flash-attention `flash_attn/cute/{softmax.py,utils.py}` (lazy rescale threshold 8.0; ex2 emulation)
- https://hazyresearch.stanford.edu/blog/2024-11-28-tk-mlx and https://github.com/HazyResearch/ThunderMittens `kernels/attn_fwd/attn_fwd.metal`
- https://pypi.org/project/mlx-mfa/
- https://engineering.drawthings.ai (MFA 2.0 post)
