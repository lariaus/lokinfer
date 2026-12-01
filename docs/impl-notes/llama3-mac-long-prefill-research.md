# Llama 3.1 8B f16 prefill on the M2 Max (1k-8k tokens): how to beat MLX widely

Read-only research, 2026-11-30. I ran no GPU jobs, builds, benches or git commands. Every number below comes from lokinfer's own docs or diaries, from the sources cited, or is arithmetic on those.

## 0. Corrections to the brief

- **This Mac has a 30-core GPU, not 38.** `system_profiler` reports "Apple M2 Max, Total Number of Cores: 30"; the model is `Mac14,5` (MacBook Pro 14-inch, 2023, board J414cAP). The 30-core figure also matches docs/kernels/gemm.md.
  - FP16 FMA runs at the FP32 rate on Apple7/8 GPUs: 256 FLOP per core per cycle (philipturner metal-benchmarks).
  - Peak = 30 x 256 x 1.398 GHz = **10.74 TF/s**. The 13.6 TF/s figure is for the 38-core part.
  - At the ~1119 MHz measured during sustained prefill, the peak is 8.59 TF/s.
- **MLX's tile class.** MLX takes the last character of the Metal architecture name. The board id J414**c** suggests `applegpu_g14c`. The class `c` is neither `g`/`p` nor `d`, so MLX falls into its "medium device" branch: **64x64x16, 2x2 simdgroups, for every shape, with swizzle_log = 0**. I have not confirmed the string on this Mac; `xcrun metal-arch` would confirm it.
- **The 14-inch chassis has no High Power Mode.** That mode exists only on the 16-inch M1/M2 Max. Sustained GPU clocks are therefore thermally limited sooner on this machine.
- **FLOPs per token.** 2 x 8e9 overcounts by ~15 %. The token embedding is a lookup, not a matmul, and the LM head runs on the last row only.
  - Non-embedding linear weights per layer: q 16.8M + k/v 8.4M + o 16.8M + gate/up 117.4M + down 58.7M = 218.1M. Times 32 layers = 6.98 B.
  - **GEMM = 13.96 GFLOP per prompt token.**
  - **Causal attention = 2·T²·hd·H·L = T² x 262 144 FLOP** (hd 128, 32 q heads, 32 layers). Chunking does not change this total.

## 1. What runs today (lokinfer-next)

- **GEMMs.** `encodeSteel` / `encodeSteelSwiglu` in kernels/gpu/f16_gpu.cpp run `lk_f16o_gemm` / `lk_f16o_gemm_swiglu` (kernels/gpu/f16_fused.metal, MLX steel BlockLoader + BlockMMA, float accumulators).
  - Mac Llama settings (models/llama3/runtime_options.json mac-gpu):
    - `f16.steel_big` = default 64x64x32_2x2;
    - `f16.steel_big_min_rows` = **1536**;
    - `f16.steel_splitk` = 1024;
    - `f16.steel_shift_m` = 1;
    - `f16.gemm_few_max_rows` = 16 (2-16 rows);
    - `f16.swiglu_split` = `rows<=160:split; *:fused`.
  - **Below 1536 rows the 32x32x32_2x2 tile runs.** This includes the whole 1024-token "balanced" prompt, which is one chunk of M = 1024.
  - The 1536 threshold was inherited from Qwen3-ASR (diary qwen3-asr-f16-mac-gpu.md, I4.56, chosen on K = 2048 shapes). It was never tuned at 1024 rows on the Llama shapes.
  - The only Llama check is a 512-row A/B under sustained load: big tile from 512 rows came out at ±1 %.
- **Fused SwiGLU runs two full K loops.** It runs gate, then up, over the same A tile, so A is staged through threadgroup memory twice (f16_fused.metal:333-366).
- **Tile order.** Threadgroups walk N (weight) tiles fastest (`swizzle_log = 0`; `f16.steel_swizzle_mb` is opt-in).
  - About 100 resident threadgroups x 64 columns x 4096 x 2 B ≈ 52 MB of weights per M-tile row. That is more than the 48 MB SLC.
  - So every M-tile row re-streams the weights from DRAM: about 32x per 2048-row chunk, ~450 GB of DRAM reads per chunk instead of ~14 GB. MLX does the same (swizzle 0).
- **Prefill attention.** `f16.attn_flash2 = "keys<=2048:off; *:bk16_q0_f0"`.
  - Up to 2048 keys it uses `lko_flash`: BK 32, Q in registers, 4 simdgroups x 8 rows, per-simdgroup causal skip, longest blocks first.
  - Beyond 2048 keys it uses `lko_flash2` (MLX steel_attention structure: Q pre-scaled in threadgroup memory, BK 16).
  - `f16.attn_gqa_pair` (2 q heads per threadgroup) exists, opt-in: Qwen +1.3 % on the Mac.
  - Measured on Qwen shapes (kernel-prefill-attention.md): T = 2048 per layer 3.28 ms ≈ **5.3 TF/s**. MLX steel_attention: 2.75 ms ≈ 6.3 TF/s.
  - Counters: occupancy 12 % for both, ALU 72 % vs 77 %, about 15 % non-math ALU in ours. Overhead cuts gave nothing (I4.58 closed).
- **Prefill chunk.** 2048 tokens, from the model manifest `prefill_chunk` (src/text/pipeline.cpp:169). Non-final chunks run `prefill_kv`, which skips the LM head. MLX uses the same 2048 step.

## 2. Throughput, ceilings, energy

### 2.1 Achieved TF/s (FLOPs from section 0)

| case | FLOP (GEMM + attn) | lokinfer | TF/s | MLX | TF/s | lokinfer % of 10.74 |
|---|---|---|---|---|---|---|
| fwd prefill 128 (cool) | 1.79 + 0.004 T | 202 ms | 8.9 | 242 | 7.4 | 83 % |
| fwd prefill 512 (30 s idle) | 7.15 + 0.07 | 778 | **9.3** | 857 | 8.4 | 86 % |
| fwd prefill 2048 (8 s idle) | 28.6 + 1.10 | 3707 | 8.0 | 3968 | 7.5 | 75 % |
| prefill 512 sustained (20 s loop) | 7.22 | 983 @ 29.0 W, 1119 MHz | 7.3 | 1085 @ 31.3 W, 1211 MHz | 6.7 | 85 % of the 1119 MHz peak; MLX 71 % of its 1211 MHz peak |
| E2E balanced 1024 (hot Mac) | 14.3 + 0.27 | 2141 | 6.8 | 2058 | 7.1 | 63 % |
| E2E prompt-long 2048 (hot, 11-30 session) | 29.7 | 5950 | 5.0 | 6138 | 4.8 | – |
| E2E prompt-xl 8192 | 114.4 + 17.6 = 132 | 21.5 s (throttled) / 16.8 s (cool) | 6.1 / 7.9 | 23.0 s | 5.7 | 57 / 73 % |

### 2.2 What the table says

- **Our kernel is not the limit; the clock is.** At 512 rows from a cool start, lokinfer reaches 86 % of nominal peak. That is at the level of the best published Apple GPU kernels:
  - MFA's GEMM reaches ~86 % on M1 Max;
  - MFA attention reaches 83-86 % ALU on M1 Max;
  - MPSGraph's NNA14 kernel measured 8.60 TF/s (80 %) at M = 2048 in lokinfer's own microbench (I4.60a).
- **The sustained-512 run confirms it.** Ours is at ~85 % of the peak at its 1119 MHz clock; MLX is at ~71 % of the peak at its 1211 MHz clock.
- **TF/s falls with prompt length because of power and heat, not tiling.** 9.3 TF/s at 0.8 s becomes 8.0 at 3.7 s, then 7.9 at 16.8 s cool and 6.1 at 21.5 s hot.
- **An in-model swap of a better kernel bought nothing.** MPS (the NNA14 async-copy kernel, 5-8 % ahead in the microbench) for every ≥ 1024-row GEMM was −0.2 % at prefill 2048 (llama3-f16-mac-gpu.md, 2026-11-16). This is strong evidence that in-model long prefill is **energy-bound**, not issue-bound.
- **Energy per token, sustained (GPU rail only):**
  - lokinfer 28.5 J / 512 tokens = **55.7 mJ/token**, i.e. 0.253 TFLOP/J (3.95 pJ/FLOP).
  - MLX 34 J / 512 = 66 mJ/token, i.e. 0.21 TFLOP/J (4.7 pJ/FLOP).
  - We already lead on J/token by ~16 %.
- **Sanity check of the energy model.** 132 TFLOP x 3.95 pJ = 521 J. At 29 W that is **18.0 s** for prompt-xl, between the cool 16.8 s and the throttled 21.5 s.
  - The rule of thumb **TTFT_long ≈ FLOPs x J/FLOP / sustainable W** holds within ~10 %.
  - So "beat MLX widely" at 2k-8k means lowering J/FLOP and keeping the CPU and DRAM share of the thermal budget small. More per-cycle kernel efficiency will not do it.
- **How much a J/FLOP cut is worth is not yet known.** It depends on whether the GPU sits on a power cap or a thermal (package) cap:
  - **Power cap on a DVFS curve** (P ∝ f^~2.5): a 10 % cut in switched energy is worth ~4 % throughput.
  - **Package-level thermal cap** (GPU + DRAM + CPU W summed): it is worth up to ~10 %.
  - **The decode data hints at a package cap.** Decode ks8x1 at 19.8 W GPU and prefill at 29 W GPU both sat near 1120 MHz. Decode also burns ~400 GB/s of DRAM power that the GPU rail does not show.
  - Experiment P0 below decides which.

### 2.3 Time split at 8k (estimate; no Llama attention profile exists)

| | FLOP | assumed rate | time |
|---|---|---|---|
| GEMMs (4 chunks x 2048 rows) | 114.4 TF | 8.0 TF/s (fwd-bench 2048 rate) | ≈ 14.3 s |
| attention | 17.6 TF | 5.3-7.0 TF/s | ≈ 2.5-3.3 s |

- Attention is ≈ **15-20 % of the cool 16.8 s**.
- At 2048 tokens attention is only ~4-6 %; at 1024 it is ~2 %.
- An MFA-class attention (~8.5-9 TF/s at full clock) would save ~0.6-1.3 s at 8k (−4..−8 %) and nothing measurable at 1-2k.
- One profile (`prof-lokinfer` on the chunk at pos 6144) replaces this estimate with real numbers.

### 2.4 The E2E TTFT also carries thermal history

- E2E trials follow 128-512-token decodes. lokinfer's decode used +60 % J/token vs MLX (llama3-mac-decode-energy-research.md) until ks8x2. The diary also saw prefill start clocked down right after a long decode.
- This is the likely reason the 7 % forward-bench lead at 2048 shrank to ~3 % in the recorded E2E session, and balanced went to a tie.
- The ks8x2 re-record is itself a prefill lever.

## 3. What the references do (online, primary sources)

- **MLX steel GEMM** (matmul.cpp `GEMM_TPARAM_MACRO`, local mlx-swift checkout of the version benchmarked):
  - `g`/`p` (base / phone): 64x64x16 with wm 1 x wn 2 (64x32 per simdgroup) for half, 64x32x32 for nt.
  - `d` (Ultra): 64x64x16_1x2 for large MN, or 64x32x32 / 32x64x16 when K is large.
  - Everything else, which is likely the M2 Max: 64x64x16_2x2.
  - `swizzle_log = 0` (the heuristic `tm >= 6 ? 3 : ...` is commented out).
  - Split-K only when (M/16)(N/16) ≤ 32. Nothing per op, nothing power-aware.
- **MLX steel_attention** (local notes, mlx-attention-vs-lokinfer.md): bq 32, bk 16, 4 simdgroups for hd 128, Q in threadgroup memory, causal block limit per threadgroup. No GQA sharing, no async copy.
  - MLX issue #3302 / PR #3307: long-context SDPA hits the GPU watchdog at 65K+ keys. Their fix chunks K/V by 32K. This is irrelevant at 8k but shows the kernel is a single long dispatch.
- **llama.cpp Metal** (local checkout llama.cpp-e2e):
  - `kernel_mul_mm`: NR0 64 x NR1 32 x NK 32, 4 simdgroups (32x16 per simdgroup).
  - `flash_attn_ext` (half 8x8): **8 queries per threadgroup**, 64 cache values per simdgroup, 4 simdgroups (8 for hd ≥ 512), plus a precomputed block mask to skip masked blocks.
  - It is slower than both of us at 2048 (4347 ms), so there is nothing to copy for big prefill.
- **metal-flash-attention:**
  - M1 Max roofline 10.6 TF/s; attention forward 85-86 % ALU on M1/M2-generation GPUs (D 64-256);
  - block sizes "16-32 along the parallelization dimension and 80-128 along the traversal dimension";
  - GEMM regression bar 8.1 TF/s FP32 at 1535² with 48x48x24 blocks (philipturner gists).
  - Its D = 128 attention is ~1.6x our 5.3 TF/s: the only clearly larger headroom left at 8k.
  - The mlx-mfa package (an MFA port to MLX) reports **non-causal D = 128 at 0.91-0.92x MLX SDPA speed on M1 Max**, so a naive port does not win.
- **ThunderMittens** (Hazy Research, M2 Pro):
  - GEMM ~9 % faster than MLX on most sizes, with **no threadgroup memory**. Each simdgroup (one per threadgroup, 32 threads) loads its 32x32 output block's A/B fragments straight from device memory into registers, with a fully unrolled K loop.
  - "Occupancy matters. A lot"; async copies "deprecated on M2".
  - Source: ThunderMittens/kernels/matmul_custom.metal, `matmul_naive<T, 4, 2, 4>`.
- **philipturner metal-benchmarks (Apple7/8):**
  - 208 KB register file and ~60 KB threadgroup memory per core;
  - 8 KB L1D; M2 Max L2 ~1 MB, SLC 48 MB;
  - EXP2 32-bit throughput 4 cycles;
  - simdgroup_matrix 8x8 F16 ~17 cycles;
  - "the Apple GPU conserves power at the granularity of individual vector ALUs".
- **Apple vs Oranges (arXiv 2502.05317):**
  - MPS GEMM energy efficiency ~0.21 TFLOP/J on M1, 0.40 on M2, 0.46 on M3, 0.33 on M4 (base chips);
  - hand-written kernels ~10x worse there.
  - lokinfer's 0.25 TFLOP/J (Max die, 1.1 GHz, GPU rail only) is in that range. The base M2's 0.40 shows lower clocks and voltage give more FLOP/J.
- **Eclectic Light (powermetrics on M3/M4 Pro):**
  - `gpu_power` shows a *requested* and an *applied* GPU software state; a gap between them is the visible sign of a limit.
  - GPU frequency is a residency-weighted average.
  - No published sustained M2 Max 14-inch GPU clock trace exists; we have to measure it.
- **No 2025-2026 paper gives M2 Max f16 8B prefill numbers better than ours.**
  - arXiv 2511.05502: MLX vs MLC vs llama.cpp on Apple Silicon, TTFT-focused; no M2 Max kernel analysis in the parts I read.
  - arXiv 2601.19139 (vllm-mlx): M4 Max.
  - arXiv 2508.08531: includes an M2 Max, quantization-focused.

## 4. Ranked levers

Order: measurement first, then setting-only A/Bs, then kernel work. "Expected" is the TTFT change on the named scenario.

**Protocol for every A/B:**
- cool Mac (≥ 5 min idle), interleaved arms, one process per arm;
- `prof-lokinfer ... --power` capturing ms, GPU W, MHz, CPU W, and J/token = W x s / tokens;
- each lever judged on **cool time AND sustained J/token**, as the decode ks8x2 decision was.

### P0. Power/clock trace of long prefill, both engines (no code; do this first)

- **What:** prefill 1024 / 2048 / 8192, one process each, lokinfer vs MLX.
- **Capture with powermetrics** `gpu_power,cpu_power,thermal`, 100 ms:
  - GPU MHz and active residency;
  - requested vs applied state;
  - GPU W, CPU W, and DRAM W if the sampler still prints it.
- **Decides:**
  1. Power cap or thermal cap. That gives the slope of TTFT vs J/FLOP and whether DRAM/CPU power matters (it does under a package cap).
  2. The clock reached at 2048 / 8192 from cool.
  3. Whether MLX's lower TF/s per MHz holds at 2k-8k.
- **Also:** one `prof-lokinfer` profile of the 4th 8k chunk (pos 6144, keys up to 8192) gives Llama's real attention TF/s and share.
- **Cost:** ~30 min.

### S1. `f16.steel_big_min_rows` 1536 → 1024 (and 512) — the one case we lose

- **Why:** balanced (1024 tokens = one 1024-row chunk) runs on **32x32 tiles**. Compared with the 64x64 tile, that means:
  - 2x the L2/device bytes per FLOP;
  - 2x the threadgroup-memory fragment loads per MMA (1 vs 0.5 loads per MMA);
  - so more J/FLOP.
- MLX runs 64x64x16 there.
- **Grid size:** at 1024 rows the smallest Llama GEMM (o-proj) already has 16 x 64 = 1024 threadgroups of 64x64, so occupancy is fine.
- **Expected:** balanced −2..−6 % if the energy matters; 0 if not. The 512-row A/B under sustained load was ±1 %.
- **Experiment:** `--lk-settings f16.steel_big_min_rows=1024` (then 512, 256) at prefill 1024 / balanced, with J/token. Setting only. ~20 min.

### S2. Prefill tile set under power: 128x64x32_4x2 / 64x128x32_2x4 (instantiated), then per-op

- **Why:**
  - (BM+BN)/(BM·BN) device traffic per FLOP: 64x64 = 1/32; 128x64 = 3/256, i.e. **−25 %**.
  - Each B (weight) tile is shared by 8 simdgroups instead of 4.
  - The I4.60d microbench (Qwen shapes, M = 2048): 128x64x32 was −0.3..−3.7 % on qkv / gate|up / down but +3..+9 % on q / o / k / v. So a per-op rule (plan candidate 3) is the end state.
  - The Llama 2048 tile autotune (2026-11-15) never tried the 8-simdgroup tiles, and measured time only, not J.
- **Expected:** 1-4 % at 2k-8k.
- **Experiment:**
  1. `f16.steel_big=128x64x32_4x2` globally (setting only, prefill 2048 and 8192, J/token).
  2. If any op gains, add a per-op tile rule. A small dispatch change: rule keyed on N/K or on the op kind; SwiGLU shares the key.

### S3. M-fastest tile order (`f16.steel_swizzle_mb=40`), cool Mac, with J/token

- **Why:** N-fastest order re-reads the 117-235 MB weight matrices from DRAM once per M-tile row: about 32x per 2048-row chunk, ~430 GB of extra DRAM reads per chunk.
  - Under a package cap that DRAM energy competes with GPU clock.
  - The only A/B so far ran on a Mac in thermal emergency (450-500 MHz), where every arm is clock-floored.
  - MLX's own matmul.cpp has a commented-out swizzle 2-3 heuristic. I found no MLX PR that tuned it on M2 Max/M3 Max (search, 2026-11-30).
- **Expected:** 0-5 % at 2k-8k. Upside only if P0 shows a package cap.
- **Experiment:** swizzle 40 MB vs off at prefill 2048 / 8192, cool, J/token. Also `swizzle_log` 2-3 (partial; less A re-read from the SLC). The setting exists.

### S4. Attention settings at 8k (setting only)

- **Why:** attention is ~15-20 % of 8k TTFT. The tune rule was set on Qwen (16 q / 8 kv heads), not on Llama's 32 / 8 (GQA 4) with keys 2-8k.
- **Experiment:** on the 8k prompt (or the 4th-chunk microbench), a tune rule on keys for `f16.attn_flash2` over bk8 / bk16 / bk32 x q0 / q1 x f0 / f1. Plus `f16.attn_gqa_pair=1`, which halves K/V staging for GQA 4. Plus `f16.attn_prefill_nsg` 2 / 4 / 8.
- **Expected:** attention −5..−15 %, so 8k TTFT −1..−3 %. ~30 min.

### S5. Prefill chunk 2048 → 4096 / 8192 (manifest `prefill_chunk`)

- **Why:** fewer passes over 16 GB of weights; fewer chunk boundaries and launches. Attention FLOPs are unchanged.
- With N-fastest order the DRAM re-reads scale with rows anyway, so the expected gain is small unless S3 lands. With S3 on, larger chunks keep the weights streamed about once per chunk.
- **Memory:** at 4096 rows the gate|up activation is 235 MB. Fine, but check the work budget and watchdog splitting.
- **Expected:** 0-2 % at 8k.
- **Experiment:** edit the manifest copy, prompt-xl x 2 interleaved, J/token.

### S6. CPU share of the thermal budget during prefill

- During a 2-17 s prefill the CPU only waits; spinning or heartbeat costs package watts.
- Measure CPU W in P0. If it is above ~1 W, try `gpu.wait_spin_ms=0` for prefill only, or a longer `gpu.work_budget_gflop` (fewer command buffers per prefill).
- **Expected:** 0-2 %. It was neutral for decode, but decode was not compute-capped.

### K1. One-loop fused SwiGLU (plan candidate 4) — the biggest kernel lever on the biggest op

- **Why:** SwiGLU is ~51 % of prefill GEMM time. Today it runs two complete K loops (gate, then up), so A is staged into threadgroup memory twice and loaded as fragments twice.
- **Change:** one loop that loads A once per K step and B_gate plus B_up, with two accumulator sets (64 floats per thread; the same as MLX's 1x2 tile). It is the iPhone 4-bit `lk_f16t_gemm_gu` structure.
  - A device→TG traffic for the op: −50 %;
  - fragment loads per MMA: 0.5 → 0.375.
- **Expected:** −5..−10 % J for the op, so 2-5 % TTFT at 1k-8k.
- **Experiment:** kernel microbench of [2048 x 4096] x [4096 x 2·14336] (ms + `prof-lokinfer counters` + power loop), then in-model A/B behind a setting.

### K2. Energy-lean GEMM tiles: more output per simdgroup, BK 32

- **Why:** fewer threadgroup-memory fragment loads per MMA lowers J/FLOP.
  - 64x64x32_1x2 (64x32 per simdgroup): 12 loads per 32 MMAs instead of 8 per 16.
  - 128x128x32 with 8 simdgroups at 32x64 each.
  - MLX uses the 1x2 shape on its `g`/`p` classes.
  - The earlier 64x64x16_1x2 was +10 % slower, but with BK 16 (the BK 16 penalty alone was +4 %) and timed cool, not under power.
- **Expected:** 0-5 %. The test is whether J/FLOP drops ≥ 5 % without losing cool time.
- **Experiment:** instantiate 64x64x32_1x2 and 128x128x32_2x4 (a 2-line LKO_GEMM_TILE add), then autotune the explicit set at 1024 / 2048 rows with `--power`.

### K3. ThunderMittens-style register-direct GEMM (no threadgroup memory)

- **Why:** ThunderMittens reports +9 % vs MLX on M2 Pro: one simdgroup per threadgroup, 32x32 per simdgroup, fragments loaded straight from device memory through the L1. With no TG store / barrier / TG load round trip, it plausibly also lowers J/FLOP.
- lokinfer's `lk_f16o_gemm_fr` few-row kernel already loads weights straight into registers.
- The old "naive simdgroup GEMM without staging, 0.2-0.75 TF/s" (research-kernels.md) was f32 and not fully unrolled, so it does not refute this.
- **Expected:** uncertain, −5..+10 %. Microbench first (ms + J), then in-model.
- **Cost:** ~2-3 h.

### K4. Long-key prefill attention to MFA level (≥ 8 TF/s)

- **Why:** 8k attention is ~2.5-3.3 s. MFA reaches 85 % ALU at D = 128 on M1/M2-generation GPUs; ours is ~50-65 %.
- **Most promising untried structure:**
  - all 4 q heads of a kv head per threadgroup, sharing every K/V tile. Llama's GQA 4 cuts K/V staging 4x; the 2-head pair already exists;
  - BQ 16-32 x a 64-128-key traversal with O in registers (MFA's split), on top of flash2's Q-in-TG;
  - The iPhone G = 2 tensor variant was slower because of accumulator pressure. On the Mac, keep 8 query rows per head per simdgroup (4 heads x 8 rows = 32 rows per threadgroup), so the per-simdgroup state does not grow.
- **Expected:** 8k TTFT −4..−8 %; 2k ~−1 %.
- **Experiment:** attention microbench at pos 6144, T = 2048, 32 / 8 heads, then in-model on prompt-xl.

### K5. Async-copy / NNA14-class GEMM — deprioritize

- In-model MPS (NNA14) at prefill 2048 was −0.2 %. The kernel's 5-8 % per-cycle edge disappears when the GPU is energy- or clock-bound.
- Our first async-copy GEMM was +12..+31 % slower (I4.60d).
- Retry only if P0 shows the clock at max (1398 MHz) through 2048-row prefill, i.e. not energy-bound.

### Bounds and out-of-scope (record, don't default)

- **f16 accumulation** (`f16.gemm_acc16`, exists): lossy against the one-rounding contract. One A/B under power would bound how much J/FLOP accumulator width costs. Do not make it the default.
- **Beyond the GPU:** M2 Max CPU AMX (~2-3.4 TF/s aggregate, docs/kernels/gemm.md) or the ANE could take a row slice of each prefill GEMM. Both draw from the same thermal budget, and the device row is "Mac GPU". This is a policy question for the user, not a ranked lever.

## 5. Expected total and an honest ceiling

- **Today:** lokinfer leads MLX by ~7-10 % on clean forward benches, by ~0-7 % in the hot E2E session, and by 16 % on J/token. Our per-cycle kernel efficiency (~85 % of the clock's peak at 512 rows) is at the level of the best published Apple kernels, so a "wide margin" cannot come from tiling-for-speed.
- **What can compound** (if P0 shows a cap that rewards J/FLOP):
  - S1 + S2: −3..−8 % at 1-2k;
  - K1 + K2: −4..−10 %;
  - S3 + S5: 0..−5 %;
  - K4 + S4: −5..−10 % at 8k;
  - ks8x2 decode: removes the E2E thermal-history penalty.
- **Realistic:** ~−10..−20 % TTFT at 2k-8k vs today, which is a 15-25 % lead over MLX. 1024 rows moves from a tie to roughly −5..−10 %.
- **Ceiling:** holding ~1.35 GHz sustained would give ~9.3 TF/s, i.e. prefill 2048 ≈ 3.2 s (MLX 3.97). Anything beyond that needs fewer FLOPs or lower precision, which is outside an exact f16 forward pass.

## 6. Sources

Local:
- kernels/gpu/f16_gpu.cpp (encodeSteel 1044-1095, encodeSteelSwiglu 1097-1119, constants 636-660);
- kernels/gpu/f16_fused.metal 1-380;
- models/llama3/runtime_options.json;
- docs/impl-notes/llama3-e2e-plan.md;
- docs/how-to-port-transformer-model-details.md:700-727;
- docs/optimization-diaries/llama3-f16-mac-gpu.md, llama3-8b-e2e-f16-mac-gpu.md, kernel-prefill-attention.md, kernel-f16-gemv-gemm.md (I4.60a/d), qwen3-asr-f16-mac-gpu.md (I4.56);
- docs/impl-notes/mlx-attention-vs-lokinfer.md;
- docs/kernels/gemm.md;
- MLX matmul.cpp (lokinfer-baselines/mlx-swift checkout, lines 88-170, 380-480, 720-760);
- llama.cpp-e2e ggml-metal-impl.h:136-146, ggml-metal-ops.cpp:4010-4120, kernels/mul_mm.metal:35-38;
- system_profiler / hw.model on this Mac.

Online:
- https://github.com/philipturner/metal-flash-attention (README: rooflines, ALU %, block sizes)
- https://github.com/philipturner/metal-benchmarks (FP16 = FP32 FMA rate, register / TG memory sizes, caches, EXP2, simdgroup_matrix)
- https://gist.github.com/philipturner/84f613a5cc745460a914d2c6ad226131 and related gists (MFA GEMM GFLOPS, 48x48x24)
- https://hazyresearch.stanford.edu/blog/2024-11-28-tk-mlx and https://github.com/HazyResearch/ThunderMittens (kernels/matmul_custom/matmul_custom.metal)
- https://arxiv.org/html/2502.05317v1 (Apple vs Oranges: GEMM TFLOP/W per M generation)
- https://eclecticlight.co/2025/01/06/power-modes-and-apple-silicon-gpus/ (powermetrics requested / applied GPU state)
- https://theapplewiki.com/wiki/Mac14,5 (Mac14,5 = MBP 14-inch M2 Max, J414cAP)
- https://pypi.org/project/mlx-mfa/ (MFA-for-MLX: M1 Max D = 128 non-causal 0.91-0.92x SDPA)
- https://upd.dev/ml-explore/mlx/issues/3302 and PR #3307 (steel_attention long-context watchdog / K-chunking)
- https://arxiv.org/abs/2511.05502, https://arxiv.org/abs/2601.19139, https://www.arxiv.org/pdf/2508.08531 (Apple Silicon LLM inference comparisons; no better M2 Max f16 prefill numbers)
- https://developer.apple.com/forums/thread/825505 (M2 Max GPU ~1.4 GHz max)

## 2026-11-30 · attention reference kernels on Apple8 (research agent, current MLX main / llama.cpp master)
Sources: mlx/backend/metal/scaled_dot_product_attention.cpp, kernels/steel/attn/kernels/steel_attention.h,
kernels/sdpa_vector.h; llama.cpp ggml-metal kernels/fa_common.metal, fa_vec_common.metal, fa_aux.metal,
ggml-metal-ops.cpp, ggml-metal-tuning.cpp (raw.githubusercontent.com, read 2026-11-30).
- MLX prefill on Apple8 = steel_attention bq32 bk16 bd128 wm4 wn1 (128 threads): with WN = 1 the MMA inputs are
  float (f16 converted every block), Q in threadgroup memory reloaded each key block (registers only for WN 2 + BK 32),
  K and V share one threadgroup buffer, no double buffering: 4 barriers per 16 keys; V loaded after the scores.
  Causal: skips fully masked key blocks (kb_lim), bottom-right aligned (qL_off = kL - qL); scale * log2e folded per
  score + fast::exp2, O rescaled every block, divided once at the end.
- GQA is NOT exploited in prefill by MLX or llama.cpp: one threadgroup per q head, every K/V tile fetched 4x (GQA 4)
  through the cache. Lever: pack the 4 q heads of a KV head into one threadgroup (one K/V tile serves 4 heads).
- llama.cpp prefill: Q 8 rows x C 64 keys per threadgroup, nsg 4 (hd < 512); Q/K/V half, QK / softmax / O float; K/V
  read straight from device memory with simdgroup_load (no threadgroup staging); O float in threadgroup memory; exp
  (not exp2); ~3 barriers per 64 keys; masked blocks skipped from a precomputed per-block map (flash_attn_ext_blk).
- Decode, MLX on M2 Max ('s'): < 1024 keys sdpa_vector (32 threadgroups of 1024 threads, < the core count, no GQA
  sharing, fast::exp); >= 1024 keys sdpa_vector_2pass (threadgroup = 4 simdgroups = the 4 q heads of one KV head, 64
  blocks, keys interleaved by block, TK 4 register prefetch, f16 partials + a 1024-thread reduce). llama.cpp decode
  (_vec, batch < 20): split-KV nwg 32, nsg grows to 4 from ~4k keys, C 32 keys per simdgroup, one head per threadgroup.
- Public numbers: none on M2 Max for these shapes; mlx-mfa self-reports up to ~1.75x over SDPA (D 128 causal, 16k, M1
  Max). Measure locally (scratchpad attn_race.py: GPU-resident, sustained, lokinfer vs MLX).

## 2026-11-30 · decode attention at 16k keys + iPhone small-M prefill (research agent, MLX / llama.cpp main)
Decode (T = 1), Llama 8B on M2 Max ('applegpu_g14s'):
- MLX sdpa_vector_2pass_1: threadgroup (32, gqa, qL), grid (kvH, B, blocks); 's' keeps 64 blocks when n_simds = 4
  (scaled_dot_product_attention.cpp L843-855, L883-884); the read-once `_gqa_` kernel only for gqa 8 / 12 / 16 at
  N >= 8192 (L819-827), so not GQA 4. Generic kernel: one simdgroup per q head, q pre-scaled in f32 registers, 4 dims
  per lane, keys interleaved by block, TK = 4 K then 4 V rows prefetched into registers (sdpa_vector.h L284-358),
  simd_sum score, fast::exp (no exp2 folding); f16 partials, f32 sums / maxes; pass 2 = 32 x 32 threads.
- llama.cpp kernel_flash_attn_ext_vec: one head per threadgroup (nhptg 1), C = 32 keys per simdgroup step, nwg 32,
  nsg doubling to 4 at 16k; f32 partials + a reduce kernel (ggml-metal-ops.cpp L4204, L4330-4335, L4419-4436).
- Numbers: MLX PR #4077 (M5 Pro, 32q / 4kv / hd 128): 16k generic 176.9 us vs read-once gqa 162.4 us (1.09x); PR #4596
  (TK 4 unroll) 1.49x at 32k on M1 Pro; issue #3837: on M1 / M2 large register state per lane throttles (f32
  accumulators for all heads 4.84 ms vs f16 1.47 ms): keep per-lane state small or stage K / V via threadgroup memory.
- Levers for our key-split decode: share K / V reads across the 4 q heads of a KV head (small register state),
  prefetch several key rows, f16 partials, sweep the split count at 8k-16k.
iPhone A19 / A20 small-M prefill (tensor ops):
- MLX NAX on phones ('p', gen >= 18): default BM = BN = 128, BK = 512, WM = WN = 4; per simdgroup 32 x 32 with SK 32,
  A / B straight from device memory into registers (gemm_nax.h L53-96), matmul2d(16, 32, 16); split-K when K >=
  3 max(M, N) or max(M, N) <= 1024 && K > 2 max (down_proj, k / v at M <= 512); 64 x 64 tiles when (M + N) / 2 < 512
  or K <= 4096 (matmul.cpp L206-232, L705-743, L1003, L1057-1061).
- tzakharko (A19, 5 cores): ~7.4-7.5 TFLOPS FP16 tensor vs 3.2 SIMD; best single-simdgroup output tile 32 x 32 or 32 x
  64; multi-simdgroup scope drops. BaseRT (arXiv 2607.19438): fused gate / up + SiLU on accumulators; MLX ~ ceiling
  on M5 Pro for 1B pp2048. At M = 128 a 128 x 128 tile gives too few threadgroups (q_proj: 16): smaller tiles.
Sources: github.com/ml-explore/mlx/pull/4077, /pull/4596, /issues/3837; tzakharko.github.io/apple-neural-accelerators-
benchmark; arxiv.org/abs/2607.19438.

## 2026-12-01 · fused FFN (gate|up -> SwiGLU -> down) for prefill + other prefill levers (research agent)
- Whole-FFN fusion: CUTLASS b2b GEMM needs the first GEMM's full N tile resident (examples/13_two_tensor_op_fusion);
  FlashFuser (arXiv 2512.12949) needs cluster DSMEM + reduce-scatter, avg 1.22x kernel at M = 128 and calls large
  models "primarily compute-bound, limited room"; tile-level SwiGLU fusion reaches parity at M = 4096 (arXiv
  2607.02521). On M2 (32 KB threadgroup memory) a 64-row block of h is 1.8 MB; split-K over the intermediate means ~7.5
  GB of fp32 atomics per layer to save 116 MB of h traffic. Ceiling (own arithmetic): 116 MB at 357 GB/s = 0.33 ms vs
  ~67 ms of MLP FLOPs per 2048-token chunk -> <= 0.5 %, less with overlap. Verdict: not worth building.
- Other levers, ranked: CPU+GPU row split of GEMMs (FusionML arXiv 2607.22785: 1.12-1.24x full depth on M4 at
  2048-8192 tokens, 1.16-1.29x after throttling; on M2 Max with a shared power budget expect low single digits);
  Neural Engine for some GEMMs (BaseRT arXiv 2607.00501: uzu +1-3 % via MPSGraph/ANE; dense prefill converges);
  rmsnorm / rope / residual fusion (+0.4-2 % reported in llama.cpp PRs 16977, 21983); graph reordering for overlap
  (attention ~4 % of layer FLOPs at a 2048 chunk); power: measure energy per FLOP under `prof-lokinfer power`.

## 2026-12-01 · GPU performance-state governor after decode (research pass)
- Firmware DVFS (Asahi drivers/gpu/drm/asahi/hw/mod.rs + t602x dtsi, https://github.com/AsahiLinux/linux): 8 ms
  sample period; M2 Max states 444 / 612 / 808 / 968 / 1110 / 1236 / 1338 / 1398 MHz; utilization PI loop targets 85 %
  with fast (5 periods) + slow (200 periods = ~1.6 s) filters, kp 5.4 / ki 1.62, boost above 90 % util; idle reset after
  a few idle periods; power-limit PI 34 ms / 300 ms / ~2.5 s filters. Decode (memory-bound, "busy") settles the slow
  filter / integrator at 968 MHz; the next prefill climbs from there (inference, not published).
- No public API raises the state (Apple, https://developer.apple.com/forums/thread/702651). NSProcessInfo
  latencyCritical = I/O hint only; IOPMAssertion = sleep only; no queue priority. Game Mode needs a fullscreen app.
- What worked for others: a saturated queue (several command buffers in flight, no CPU<->GPU ping-pong; Anukari
  https://anukari.com/blog/devlog/waste-makes-haste, https://developer.apple.com/forums/thread/768160); a background spin
  kernel works poorly on Pro/Max and wastes power (https://anukari.com/blog/devlog/apple-performance-progress).
- Diagnostic: `powermetrics --samplers gpu_power -i 10` shows requested vs applied P-state (utilization vs power limit),
  https://eclecticlight.co/2025/01/06/power-modes-and-apple-silicon-gpus/.

## 2026-12-01 · energy per FLOP of prefill GEMMs (research pass; post-decode state is ~30 W power-limited)
Ranked levers (agent report; no published Apple per-op energy numbers; Horowitz ISSCC 2014: RF ~6 pJ, cache ~20 pJ,
DRAM 1-2 nJ per access vs ~1 pJ f16 FMA; NVIDIA ISCA 2011: operand reads ~2x the FMA):
1. threadgroup rasterization so a weight strip is read once while all M tiles use it (MLX non-NAX swizzle_log = 0);
2. f16 A/B register fragments (MLX steel BlockMMA casts to AccumType = float; MFA keeps memory precision);
3. f16 accumulation within a K chunk, f32 across chunks (MFA uses f16 C when all f16);
4. larger per-simd register tiles: threadgroup reads per 8x8 MAC (TM+TN)/(TM*TN): 4x4 0.5, 4x8 0.375;
5. BK 32 (fewer barriers per FLOP); keep threadgroup staging on M2 (MFA: async copy helps Apple7/8 only);
6. attention: skip fully-masked blocks, f16 P/V registers, exp2 with folded scale.
Sources: github.com/ml-explore/mlx (matmul.cpp, steel/gemm/mma.h, steel_gemm_fused.h), github.com/philipturner/
metal-flash-attention (GEMMKernelDescriptor.swift), github.com/philipturner/metal-benchmarks, arXiv 2411.16954 (tile
choice changes GPU power ~22 %), chipsandcheese.com/2023/10/31/a-brief-look-at-apples-m2-pro-igpu/.

## 2026-12-01 · fastest f16 GEMMs on M1 / M2 (research pass, time per op)
- Ceiling: M2 Max 38 cores x 128 FMA x 2 x 1.398 GHz = 13.6 TF/s; measured matrix FFMA16 102.5 / 128 per core-cycle
  (github.com/philipturner/metal-benchmarks) -> practical ~10.9-11.7 TF/s. Ours 7.5-9.3 = 55-68 % of peak.
- Best published: MFA all-f16 9.14 TF/s on M1 Max (86 %; ~11.7 M2 Max-equivalent), f16 in / f32 C 8.30 (78 %)
  (gist.github.com/philipturner/84f613a5cc745460a914d2c6ad226131); llama.cpp M2 Max 38c F16 pp512 755.67 tok/s on Llama-2
  7B (github.com/ggml-org/llama.cpp/discussions/4167) -> ~10 TF/s model-wide; ThunderMittens ~9 % over MLX on M2 Pro
  (hazyresearch.stanford.edu/blog/2024-11-28-tk-mlx).
- Levers (ranked): (1) tile shape: MLX's own choice on Max-class ('d') for large half GEMMs is bm 64 bn 64 bk 16 wm 1
  wn 2 (64x32 per simdgroup) -- not our 64x64x32 2x2; MFA all-16-bit 48x48x32 2x2 (24x24 per simdgroup), 32x32x32 when
  < cores x 9 tiles; (2) bank-conflict-free staging (llama.cpp 8x8-block-major layout); (3) occupancy over double
  buffering (~6 KB threadgroup memory, low register pressure; epilogue state not live in the K loop); (4) loads off
  the ALU path (direct W device loads / async copy); (5) compile-time shapes (MFA function constants).
