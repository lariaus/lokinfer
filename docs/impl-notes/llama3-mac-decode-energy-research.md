# Llama-3.1-8B f16 decode on M2 Max: where lokinfer's extra GPU energy per token goes

Research only (2026-11-30). No GPU runs, builds or benchmarks were done for this report. Code refs are to
the lokinfer tree. MLX refs are to ml-explore/mlx and mlx-lm `main` as fetched 2026-11-30.

## 0. The measurement, restated

Source: docs/optimization-diaries/llama3-8b-e2e-f16-mac-gpu.md L53-70.

| Engine | Pair | TPOT | GPU clock | GPU W | GPU energy per token |
|---|---|---|---|---|---|
| lokinfer | 1 | ~70 ms | 481 MHz | 7.70 W | ≈ 0.54 J |
| MLX | 1 | ~67 ms | 505 MHz | 5.05 W | ≈ 0.34 J |
| lokinfer | 2 | ~76 ms | 471 MHz | 7.16 W | ≈ 0.54 J |
| MLX | 2 | ~70 ms | 494 MHz | 4.71 W | ≈ 0.33 J |

- **Gap:** about 0.2 J/token, or **+60 % GPU energy per token**. Over 16 GB of weights that is about **12-13 pJ per weight
  byte extra**.
- **Clock:** in both pairs lokinfer ran **~4.8 % lower** (481 vs 505, 471 vs 494). That clock deficit alone is about
  the 5-8 % TPOT gap. A governor that holds a power or thermal target gives the hungrier workload fewer MHz.
- **At equal clock** the two engines would be about equally fast. The goal is therefore watts per MHz, i.e. switching
  activity per cycle, not bytes.
- **What "GPU W" covers:** powermetrics' GPU power is the GPU power rail and very likely **excludes DRAM**
  (AnandTech forum; Apple dev forum thread 819927). Both engines read the same DRAM bytes, so the 2.5 W gap is
  **on-chip activity**: instruction issue, register file, L1, L2/SLC traffic, threadgroup memory, barriers, and thread
  or threadgroup launches.
- **Leakage:** at the same clock and voltage it is roughly equal for both.
- **Utilization:** both engines are about 94-95 % active, so idle gaps don't explain the gap.
- **Full clock is a different regime.** lokinfer's 40.3 ms is about 400 GB/s, the DRAM peak. MLX's 44.2 ms is about
  363 GB/s. At full clock DRAM is the bound and lokinfer's extra memory-level parallelism wins. At ~490 MHz the
  on-GPU paths are clock-scaled (philipturner: on-GPU ~32 B/cycle, SLC ~15-20 B/cycle, RAM ~8-10 B/cycle per GPU).
  There, instructions and on-chip traffic per weight byte decide power, and so the clock the governor grants.
- **Conclusion:** the ks8x1 shapes were tuned for time at full clock (and on Qwen, K = 2048). They are not tuned for
  energy.

## 1. What each engine runs per decode token

### lokinfer

`models/llama3/model.py` `layer_opt` (L667-682), `token_io` head at L725-728. Settings from
`models/llama3/runtime_options.json`: mac-gpu `f16.gemv_nk = ks8x1`, `f16.rms_gemv_fused = 2`, `gpu.early_commit = 0`.

| Op | Kernel (code ref) | Shape | Threadgroups (TGs) per layer |
|---|---|---|---|
| qkv | `lk_f16o_rmsi_gemv_ks_8x1` (f16_fused.metal L812-865; dispatched at f16_gpu.cpp L1441-1452) | N = 6144, K = 4096, 1 row per TG of 256 threads | 6144 |
| attention | `attention_rope_kv_opt` (RoPE + KV write + key-split decode attention, + combine when > 256 keys) | — | small at short contexts |
| o + residual | `lk_f16o_gemv_ks_8x1` (L748-754, body L706-745) | 1 row per TG | 4096 |
| gate\|up + SwiGLU | `lk_f16o_rmsi_gemv_ks_8x1_swiglu` | 2 rows per TG (gate n and up n+N) | 14336 |
| down + residual | `lk_f16o_gemv_ks_8x1` | K = 14336 | 4096 |

- **Totals:** about 28.7k TGs, or **229k simdgroups per layer**, which is **~7.3 M simdgroups per token**.
- **Final norm:** `O.rmsnorm`, then the head.
- **Head** (`lm_head_argmax_cert_opt`, f16_gpu.cpp L2942-2979) is always the certified head on the f16 `token_io`
  path; there is no option to turn it off (model.py L726). It has four dispatches:
  - **screen**: `lk_f16o_cert_screen` (f16_fused.metal L1569-1630), 2004 TGs × 256 threads.
  - **select**: 1 TG of 1024 threads over V = 128256.
  - **rescore**: the survivors at `lk_f16o_lm_head_ks_4x2` arithmetic.
  - **argmax**.
- **Dispatches:** about 5 per layer, roughly 165 per token. There is a barrier before every dependent dispatch
  (`GpuContext::beginDispatch`, gpu.cpp L279-284). Everything goes in one command buffer (early commit off).
- **CPU wait:** it spins up to 2 ms on the event (`waitEvent`, gpu.cpp L465-486, `gpu.wait_spin_ms` default 2), then
  blocks.
- **Heartbeat:** a thread calls `requestResidency` every 5 ms while within 180 s of the last commit (gpu.cpp
  L205-221).

### MLX 0.32 / mlx-lm

mlx-lm `models/llama/layers.py`. Matmuls go through `gemv` (matmul.cpp ~L1286-1333) with
`gemv_bm8_bn1_sm1_sn32_tm4_tn4` from kernels/gemv.h.

- **Kernel layout:** each simdgroup owns **4 rows**; lanes run along K. Each step a lane loads 4 halves of x (converted
  to float, kept in registers) and 4 contiguous halves (8 B) from each of the 4 rows. Lanes are contiguous, so one load
  instruction covers 256 contiguous bytes (2 full 128 B lines) and does 16 FMAs.
  - It loops K/128 steps: 32 for K = 4096, 112 for down.
  - At the end it does **one `simd_shuffle_down` tree per row**. There is no threadgroup memory, no barrier, no
    split-K and no partials.
  - Each TG has 8 simdgroups (32 rows) that read the same x at the same time, so they share x in L1.
- **TGs per layer:** q 128, k 64, v 64, o 128, gate 448, up 448, down 128, about **1.4k TGs and 10.8k simdgroups**.
  That is about **21× fewer simdgroups** than lokinfer.
- **Other per-layer work:**
  - Separate `rms_norm` (1 TG), two `rope` dispatches and two KV-write copies.
  - `sdpa_vector`, which splits into 2 passes at ≥ 1024 keys.
  - A compiled SwiGLU (1 dispatch) and two residual adds.
  - In total about 16 dispatches per layer. Independent ones (q/k/v, gate/up) run concurrently with no barrier
    (device.cpp `maybeInsertBarrier`).
- **CPU side:** `async_eval` keeps one token of look-ahead; the CPU waits on `waitUntilSignaledValue` and blocks (no
  spin).
- **Head:** a plain f16 GEMV (bm8, 4008 TGs) plus argmax.

### llama.cpp

`kernel_mul_mv_f16_f32_4`: 4 simdgroups split K, 2 rows per TG, 16 halves per lane, f32 activations, and a
threadgroup reduction with 2 barriers. lokinfer's ks8x1 copies this structure (diary kernel-f16-gemv-gemm.md
2026-11-13).

- **Same symptom:** on the same hot evening llama.cpp's TPOT was 74 ms, against 48.5 cool. It degrades at least as
  much as lokinfer.
- **Reading:** the K-split, few-rows-per-TG family looks expensive per byte under a clock cap. MLX's row-owning GEMV is
  the outlier, and it is cheap.

## 2. Ranked hypotheses

Expected shares of the ~0.2 J/token gap are estimates from code-level counts, not measurements.

### H1 (largest). K-split GEMV with one row per TG: per-row fixed work and reductions dominate

Evidence: f16_fused.metal L706-745 and L812-865.

- **Only 32 B per lane.** For K = 4096 each lane runs exactly one iteration of the K loop
  (`k0 = (sg*32+lane)*16`, stride 8·512 = 4096). It loads 16 halves (32 B) per row and does 16 FMAs, then pays the
  whole fixed cost:
  - row setup and clamping, plus the 64-bit `size_t(rows[r])*k` address math;
  - `simd_sum` per row: NA of them, plus 1 more for the sum of squares in rmsi;
  - lane 0 writing to threadgroup memory;
  - `threadgroup_barrier`;
  - simdgroup 0 summing 8 partials and computing `rsqrt`;
  - the store.
- **`simd_sum` cost.** philipturner's metal-benchmarks gives `SUM<F32>` a throughput of **14.5 cycles** (shuffle ~2
  cycles) on Apple 7/8.
- **Per-token totals, by count:**
  - lokinfer issues about 16 M `simd_sum`s per token: qkv 6144×8×2, gate|up 14336×8×3, o and down 4096×8 each, about
    508k per layer.
  - MLX issues about 43k row-reductions per layer of 5 shuffle-adds each.
  - That is about **15-20× more reduction work**.
  - lokinfer also launches **~21× more simdgroups and TGs**. Each pays a launch, register and threadgroup-memory
    allocation, and a barrier.
- **Size of the overhead.** Per 8 KB weight row:
  - The useful FMA work is about 4096 FFMA32 ≈ 256 issue cycles of one scheduler (FFMA32 has 2-cycle throughput).
  - The reduction overhead is 8-24 `simd_sum`s × 14.5 ≈ 116-350 cycles.
  - So reductions alone are **≈ 45-135 % of the FMA issue**. MLX's equivalent is about 15 cycles per row (~6 %).
- **Why this costs watts at fixed clock and time.** This is instruction issue, register-file and shuffle-network
  activity. At full clock it is hidden under DRAM latency; at 490 MHz it is pure dynamic power.
- **Expected share:** the largest single share, an estimated 40-60 % of the gap.

### H2. Activations re-read from L2 once per output row

- **lokinfer.** The 8 simdgroups of a ks TG read **disjoint** K-slices of x, so there is no reuse inside the TG.
  - Each TG streams its own 8 KB of weights plus 8 KB of x (the rmsi kernels add 8 KB of gamma) through an **8 KB L1**
    (philipturner).
  - x and gamma are therefore mostly L2 or SLC hits, not L1 hits.
  - Per layer: qkv 6144×16 KB + gate|up 14336×16 KB + o 4096×8 KB + down 4096×28 KB ≈ **470 MB** of activation
    reads, against 436 MB of weights. That is **≈ 15 GB per token of L2/SLC traffic** that MLX mostly doesn't have.
- **MLX.** x is reused across 4 rows in registers and across 8 lockstep simdgroups in L1. It reads about weights/32
  from L2 (≤ 4 GB/token even if L1 sharing fails).
- **Energy scale.**
  - Horowitz 45 nm table: 64-bit SRAM read is 11 pJ at 32K words and ~100 pJ at 1 MB.
  - Scaled to 5 nm: roughly 1-3 pJ/B for an L2-sized array, plus interconnect.
  - 11-15 GB × 1-3 pJ/B ≈ **15-45 mJ/token**, about **10-25 % of the gap**.
- **Code refs:** `lko_x4` loads in the body (L721), and the `x`/`gam` half4 loads in rmsi (L838-843).

### H3. RMSNorm recomputed in every qkv / gate|up threadgroup

Evidence: rmsi kernel L835-862.

- **The redundant work.** Every TG recomputes x·x over all 4096 elements (`ss += dot(xv,xv)`), multiplies x·gamma
  (16 more multiplies per lane), loads gamma, and does one extra `simd_sum` plus a threadgroup slot.
  - This happens 6144 + 14336 = **20480 times per layer** instead of once.
  - The qkv rmsi kernel does roughly **3× the per-element ALU of a plain GEMV** (ss FMA, gamma multiply, dot FMA).
  - gate|up does about 2× (two rows share x·gamma).
- **Size.** About 20480 TGs × 8192 extra flops ≈ 168 M extra flops per layer, **~5.4 G per token** — about **⅔ of the
  whole model's useful FMAs again**.
- **Why it was kept.** It won 4 % in time at full clock (diary 2026-11-13, Qwen). Energy was never measured.
- **Expected share:** 10-20 % of the gap. Overlaps H1/H2: a multi-row TG amortizes it.

### H4. The certified head's screen on D = 4096 takes the slow path and is ALU-heavy

Evidence: f16_fused.metal L1569-1630.

- **Slow path on the 8B.** The screen's fast path is `ng == 32` (D = 2048, the 3B). The 8B has ng = 64, so for
  **every row and group** it reloads 16 half4 of x (128 B of x per 48 B of codes) inside the row loop. That is
  ~1.05 GB of x loads per token on top of 0.41 GB of codes.
- **Bit unpacking.** It unpacks 6-bit codes with shift, or, mask, subtract, int→float, then an FMA: about 5-7 ops per
  weight × 525 M head weights ≈ **3-3.5 G thread-ops ≈ 100 M simd-instructions**. That is about 40 % of the FMA issue
  of all 8 B GEMV weights, spent to save 0.64 GB of DRAM reads (4 % of bytes).
- **Mismatch with what powermetrics sees.** The DRAM saving barely shows in "GPU W" (H0: DRAM is outside the GPU
  rail). The ALU cost shows in full. On the Mac the q80 and Q4_K certified heads were already measured slower than
  dense (runtime_options `_why_model.q80_cert_head`, `_why_model.qk_cert_head` off on the Mac). The f16 cert head has
  never been A/B'd on the 8B Mac.
- **Smaller costs.** Select is one 1024-thread TG over 128k floats: a short serial tail at about full static power.
- **Expected share:** 5-15 % of the gap. Time effect at the cap is probably ±1 ms.

### H5. CPU side: spin-wait, per-token encode and a P-core at high clock share the SoC thermal budget

- **Measurement:** lokinfer's CPU was 1.35-2.24 W against MLX's 1.2-1.3 W (P-cluster 2616 vs 2034 MHz).
- **Causes:**
  - `waitEvent` spins up to 2 ms per wait (gpu.cpp L465-486);
  - each token's ~165 dispatches are re-encoded (replay is off by default);
  - the 5 ms residency heartbeat thread runs;
  - the Python loop.
- **Effect:** this is not GPU W, but on a MacBook the thermal controller manages CPU+GPU together. Up to 1 W of extra
  CPU heat is plausibly part of why lokinfer's GPU gets ~25 MHz less.
- The diary already lists `gpu.wait_spin_ms=0` as lever 1.
- **Expected share:** small for GPU W, but it directly feeds the clock deficit.

### H6. Load pattern: 32 B per lane with lanes 32 B apart

- **lokinfer.** Each lane reads 4 × half4 at a 32 B lane stride. One simdgroup load instruction spans 1 KB (8 cache
  lines) and uses 8 of every 32 bytes. The 4 loads re-touch the same 8 lines, unless the compiler fuses them into
  16-32 B loads.
- **MLX.** One instruction covers 256 contiguous bytes and fully uses 2 lines.
- **Cost:** about 2-4× more L1 tag and bank accesses per useful byte. This only matters if the compiler does not
  merge the loads.
- **Expected share:** unknown; check it in the counters (L1 / buffer-load requests per byte).

### H7 (minor, ruled down). Barriers, dispatch count, f32 accumulate

- lokinfer fuses more (about 5 dispatches per layer against MLX's 16), so it has fewer drains.
- Both accumulate in f32 from f16 operands; philipturner says 16-bit operands into the pipelines cost nothing extra.
- Attention at short contexts is small for both.
- None of these is a differentiator.

## 3. Experiments

These are ordered cheapest first.

**Metric.** Use GPU energy per token = mean GPU W × TPOT (J) and pJ per weight byte = J / 16.06 GB. Also record CPU W,
the GPU MHz weighted by activity, and active %.

**Protocol.**
- Alternate variants in rounds and cool the Mac between them (`LOKINFER_BENCH_COOL_S`).
- Run each variant twice: once in a thermally capped state (a long warm-up so both sit near ~500 MHz) and once cool.
- One model process at a time (big-model memory rule).
- Comparing variants at **equal MHz** is the cleanest energy read. Differing MHz under a cap is itself the result.

| # | Tests | Run | Expect if the hypothesis holds |
|---|---|---|---|
| E1 | H1, H2, H3, no code | 8B decode, 128-token prompt, 256 tokens, `prof-lokinfer --power` (`tune`/`overhead` with `--lk-settings`, or `power -- <decode cmd>`). Variants: (a) default ks8x1 + rms_gemv_fused 2; (b) `f16.gemv_nk=ks4x4`; (c) `ks2x4`; (d) `f16.gemv_nk=8x4` + `f16.rms_gemv_fused=1` + `f16.gemv_nk_rms=8x4` (row-owning simdgroups: 4 rows each, 32 rows per TG, x reused 4×, rms prologue amortized 32×; the closest existing kernel to MLX's); (e) `8x4` + `rms_gemv_fused=0` (separate rmsnorm). | GPU W at equal MHz falls monotonically with rows per TG: (d)/(e) ≥ 1.5 W lower than (a). Full-clock TPOT may rise 2-8 % (the reason ks8x1 won). The decision metric is J/token at both cap states, plus TPOT under the cap. |
| E2 | Same, per kernel | `prof-lokinfer counters "<case>"` on the GEMV cases (qkv 6144×4096 rmsi, gate\|up 2×14336×4096 swiglu, o, down) for ks8x1 vs 8x4 vs ks2x4. Plus `prof-lokinfer trace -t gpu-counters` of 20 decode tokens, lokinfer and an MLX process. | ks8x1: higher ALU / F32 utilization per byte, more buffer-load requests per byte, higher last-level-cache traffic (x re-reads), higher threadgroup-memory use. MLX's `gemv_float16_bm8…` shaders: lower ALU% at equal DRAM GB/s. Gives the H1 vs H2 split. |
| E3 | Kernel microbench energy | Loop one GEMV shape (16 distinct cold 117 MB weights, ≥ 30 s) under `power`, lokinfer ks8x1 vs a Swift harness of MLX's `gemv` kernel (instantiated from gemv.h, as was done with llama.cpp's kernels in `gemv_vs_llama.swift`). | pJ/B: MLX ≈ 60-65 % of ks8x1 (the E2E ratio). If so, the kernel is the cause and the head and CPU are secondary. |
| E4 | H4 | Add an env toggle `LLAMA3_F16_CERT_HEAD=0` at model.py L726: dense `lm_head_last_opt` + `argmax_f32_gpu`, as the q8 path does at L714-716. A/B under power. | Cert off: GPU W −0.1..−0.4 W at the cap. TPOT under the cap ~equal or better; at full clock +~1.5 ms. If W drops, the cert head is energy-negative on D = 4096. |
| E5 | H5 | `gpu.wait_spin_ms=0`; then also `gpu.replay=1` (if the 8B graph is eligible) and `gpu.keep_alive_s=0` (test only). | CPU W −0.5..−1 W; GPU MHz +10-25 under the cap; TPOT −1..−3 %. |
| E6 | H6 | Microbench variant of ks8x1 with a lane-contiguous layout (lane i loads half4 at `k0 + 4*i + 128*j`, j = 0..3) vs the current one; `counters` buffer-load / L1 requests. Check the AIR/disassembly (`metal-objdump`) for whether the 4 half4 loads are merged. | If not merged: L1 requests/B drop 2-4×, W −5..10 % on the kernel. |

## 4. Changes, ranked by expected energy cut per token

1. **Row-owning, many-rows-per-TG GEMV for M = 1 on the Mac 8B** (H1, H2, H3; est. −1.0..−1.8 W at the cap, i.e.
   −20..−35 % GPU J/token). This is MLX's design:
   - 4 rows per simdgroup, 8 simdgroups (32 rows) per TG, K looped with x in registers, lane-contiguous 8-16 B loads,
     one shuffle tree per row, no threadgroup memory or barrier.
   - Start with the existing `f16.gemv_nk=8x4` and `gemv_nk_rms=8x4` (E1).
   - If full-clock TPOT then loses, try a hybrid (`ks2x4`: 2 K-splits × 4 rows) or a per-op shape (row-owning for
     gate|up / down, K-split only for the small k / v).
   - Pick by J/token **and** capped TPOT, not by cool TPOT alone.
2. **Compute the RMS factor once** (H3).
   - Option A: a one-TG pre-pass writes r (or the normalized x) and the GEMV reads plain x. This adds one tiny
     dispatch.
   - Option B: fold gamma into W at load time (W'[n,k] = W[n,k]·gamma[k]). This removes the gamma load and multiply
     everywhere but is not bit-identical: run the f16 tolerance tests and goldens.
   - With multi-row TGs, the per-TG sum of squares already becomes 32× rarer.
3. **Certified head on the 8B Mac** (H4).
   - Measure it (E4) and default it off if it is energy-negative.
   - Or make a D = 4096 fast path: x kept in registers for the lane's 2 groups, which removes the per-row reload.
   - Or use a byte-aligned 8-bit screen (`cert_tables_q8`, a cheaper unpack).
4. **Cut CPU activity** (H5).
   - `gpu.wait_spin_ms=0` on mac-gpu for the long 8B steps: a 40-70 ms step gains nothing from a 2 ms spin.
   - GPU replay for decode, and an `async_eval`-style one-token look-ahead so the CPU sleeps.
5. **Lane-contiguous loads** (H6), applied in whatever kernel wins step 1.
6. **Optional:** a power-aware tuning objective in `autotune` / `tune --power` (score = J/token, or TPOT under a fixed
   MHz cap), so future GEMV shape picks don't trade energy for cool-clock speed again.

## 5. Sources

- MLX gemv kernel: https://raw.githubusercontent.com/ml-explore/mlx/main/mlx/backend/metal/kernels/gemv.h (GEMVKernel
  L29-48, L127-245; `gemv.metal` instantiations L34-44)
- MLX dispatch: https://raw.githubusercontent.com/ml-explore/mlx/main/mlx/backend/metal/matmul.cpp (gemv selection
  ~L1286-1333; `gemv_wide` gated off for gen < 15: "Pre-M3 generations are limited by load issue rate")
- MLX encoder concurrency and barriers: mlx/backend/metal/device.cpp (`DispatchTypeConcurrent` L676,
  `maybeInsertBarrier` L436-449, commit limits L567-571 / L708-710); `event.cpp` L29 (blocking wait)
- mlx-lm: https://raw.githubusercontent.com/ml-explore/mlx-lm/main/mlx_lm/models/llama/layers.py, `layers/common.py`
  L26-28 (compiled SwiGLU), `generate.py` L476-492 (`async_eval` look-ahead)
- llama.cpp f16 mat-vec: https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-metal/kernels/mul_mv.metal
  (L1050-1135, reduce L170-209); host shape `ggml-metal-device.cpp` L1053-1090
- Apple GPU microarchitecture (8 KB L1, 128 B line, `SUM<F32>` 14.5-cycle throughput, FFMA32 2 cycles, 16-bit
  operands free, bandwidth per cycle by level): https://github.com/philipturner/metal-benchmarks
- What powermetrics GPU power covers: https://developer.apple.com/forums/thread/819927,
  https://forums.anandtech.com/threads/apple-silicon-soc-thread.2587205/post-41544968
- Data-movement energy: Horowitz table (via https://ar5iv.labs.arxiv.org/html/1602.04183 Table I); Chatterjee et al.
  HPCA'17 https://www.cs.utexas.edu/users/skeckler/pubs/HPCA_2017_Subchannels.pdf; AccelWattch MICRO'21
  https://paragon.cs.northwestern.edu/papers/2021-MICRO-AccelWattch-Kandiah.pdf (constant + static + per-component
  dynamic power model); energy roofline https://arxiv.org/pdf/1809.09206
- MLX issues: #3967 (gemv_wide gating), #3313 (fused-layer request, decode at 55 % of bandwidth), #3661 (M = 1 → 2
  cliff). I found no MLX issue on GEMV power.
- Related paper: "Memory-Bound but Not Bandwidth-Limited: The Physical AI Inference Gap in Batch-1 LLM Decode"
  https://arxiv.org/abs/2605.30571 (NVIDIA only).
- "The Gap Is the Loop" (NeurIPS 2026): **not found** after several searches.
- lokinfer:
  - models/llama3/model.py L667-682, L725-728
  - kernels/gpu/f16_gpu.cpp L1233-1452 (nk ops), L2942-2979 (cert head)
  - kernels/gpu/f16_fused.metal L600-660 (gemv_nk), L700-797 (gemv_ks), L805-865 (rmsi), L1507-1630 (head, screen)
  - src/runtime/gpu.cpp L205-221 (heartbeat), L279-284 (barriers), L465-486 (spin wait)
  - models/llama3/runtime_options.json (mac-gpu)
  - docs/optimization-diaries/kernel-f16-gemv-gemm.md (2026-11-13 ks8x1 / rmsi decisions)
  - docs/optimization-diaries/llama3-8b-e2e-f16-mac-gpu.md L53-70
