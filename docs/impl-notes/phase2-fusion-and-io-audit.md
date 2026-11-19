# Phase 2 audit: P11 (kernel fusion candidates) and P14 (kernel I/O static specs)

> Profiling tools: `tools/prof-lokinfer` (Rust) is the profiler; `tools/prof-lokinfer-legacy` is the Python tool it replaced (the same commands and run format, kept as the reference of the parity tests); see [docs/profiling.md](../profiling.md) "Two profilers".

Status: **analysis only** (2026-11-10). Nothing here was built or measured. The machine was busy with a dashboard run,
so no compiler, AIR dump or benchmark ran for this note. Every gain below is an *upper bound or estimate* computed from
existing profiles and from reading the source. §3 lists the commands to verify the P14 findings later.

Inputs (Mac GPU, M2 Max; peak 375 GB/s, measured DRAM streaming read 341-345 GB/s, `perf/device_peaks.json`):

| graph | run (prof-runs/) | e2e | note |
|---|---|---|---|
| Qwen decode C = 15600 | `20261110-092339-...decode_C_15600` (final IR + times, AC power) | 15.41 ms | primary decode source |
| Qwen decode C = 480 | `20261109-212705-...decode_C_480` (IR + per-dispatch times) | 9.64 ms | on battery, used for the dispatch split only |
| Qwen prefill 300 s (T = 2048) | `20261109-144611-...prefill_300s` (times); IR from `20261109-121008-...prefill_30s` | 740 ms | same graph shape |
| Qwen prefill 30 s (T = 401) | `20261109-121008-...prefill_30s` | 144 ms | |
| Qwen enc 30 s | `20261109-144133-...enc_30s` (times, dispatch table); IR from `20261109-120857` | 52.8 ms | |
| Kokoro rand510 | `20261102-071003-...kokoro-mac-gpu-rand510` | 291 ms | **stale** (newest Kokoro GPU run with IR); re-profile before acting |
| GPT-2 decode P = 512 / prefill T = 512 | `20261101-183514` / `20261101-181712` | 2.08 / 14.85 ms | stale (2026-11-01) |

Final-pass IR = `ir/04-hoist-init.mlir`. Per layer, the Qwen GPU graphs are already heavily fused:

- **decode** (9 dispatches / layer, 256 per step): `rmsnorm` → `gemv_w12` (qkv) → `qknorm_rope_kv` →
  `attn_decode` → `attn_combine` → `gemv_w12` (o, + residual) → `rmsnorm` → `gemv_w12_swiglu` (gate|up) →
  `gemv_w12` (down, + residual). "rmsnorm_gemm*" ops are two dispatches each: rmsnorm, then the GEMV. The rms
  dispatch is kept separate on purpose (I2.11).
- **prefill**: the same chain with steel GEMMs (`lk_f16o_gemm_32x32` / `_64x64`, SwiGLU epilogue) and
  `lk_f16o_attn_gqa_hd128` (flash attention, causal GQA).
- **encoder**: `layernorm` → `gemm_bias` (qkv) → `attn_window` → `gemm_bias_add` → `layernorm` → `gemm_bias_gelu`
  → `gemm_bias_add_clamp`. `audio_cnn_opt` = conv1x8 → (im2col → steel GEMM + bias + GELU) × 2 → conv_out GEMM.

---

## 1. P11: fusion candidates

The ranking is by **bytes saved**, not by dispatch count. On the Mac, removing 28-57 small decode dispatches measured
0 % twice (I2.4, I2.11, I2.12). "Bound" = the measured time of the kernel the fusion would delete. The real gain is
lower, because the consumer has to do extra work.

### 1.1 Qwen decode: nothing left that saves bytes

At T = 1 every activation between kernels is 4-24 KB. The step's bytes are weights (2.0 GB in w12) and the KV cache.
Each remaining pair, with the evidence:

| pair | bytes saved / step | time involved (C = 15600) | status |
|---|---|---|---|
| rmsnorm → w12 GEMV prologue (57 per step) | ~0.5 MB (4 KB × 2 × 57) | rms dispatches 0.57 ms at C = 480 (per-dispatch) | **tried**: fused variants +2.8 / +3.7 % slower (I2.11) |
| attn_decode → attn_combine (28) | partials only (16 heads × splits × 132 floats) | combine 0.58 ms at C = 480 | **tried**: last-split merge, 0 % on the Mac (I2.12); iPhone A/B open |
| qkv GEMV → qknorm_rope_kv (28) | 8 KB × 2 × 28 = 0.5 MB | qknorm 0.22 ms (1.4 %) | I2.4, deprioritized (needs head-complete threadgroups) |
| gate\|up GEMV → down GEMV (whole MLP, 28) | 12 KB × 2 × 28 = 0.7 MB | none deleted (the down GEMV stays bandwidth-bound) | no byte gain; only the dispatch, measured 0 % |
| final rmsnorm → LM head (1) | 8 KB | 9 µs | negligible |
| LM head → argmax / top-k on the GPU (1) | 0.6 MB f32 logits write + read-back | ~2 µs GPU, plus the CPU read | E2E pipeline work, out of phase-2 scope |

Verdict: **close P11 for decode**. The decode levers are inside the kernels (bytes per second, §2), not between them.

### 1.2 Qwen prefill (T = 401 / 2048): byte savings exist, time is GEMM-bound

GEMMs are at least 90 % of prefill and run at 7.3-7.9 TF/s, limited by the F32 pipe (I2.5 counters), so saved
activation bytes buy little.

| # | chain | bytes saved per call (T = 2048 / T = 401) | bound (time of the deleted kernel) | how |
|---|---|---|---|---|
| A | `rmsnorm` → GEMM (57 per call: qkv, gate\|up, final) | normalized x written + re-read: 16.8 MB per op → **956 MB / 187 MB** | rms dispatch time not in these runs (no `--dispatch-times`); estimate ~50 µs × 57 ≈ 3 ms at T = 2048 (~0.4 %) | rmsnorm(x)·W = rstd_row · (x · diag(g)W): fold g into W at init (or scale A at load), get the row sum of squares from the A tiles already streamed in the K loop (K = 2048 is the full row), and apply rstd in the epilogue. Rounding: x̂ is never rounded to f16 (more exact, the same argument as I2.11) |
| B | qkv GEMM → `qknorm_rope_kv` (28) | qkv [T, 4096] written + read: 33.5 MB per layer → **940 MB / 184 MB** | 2.52 ms (0.3 %) at T = 2048; 0.56 ms (0.4 %) at T = 401 | epilogue does the per-head RMS + RoPE + KV write; needs 128-wide head-aligned N tiles (BN = 128). The 32x32 tile is the measured best (P8), so this risks the GEMM itself |
| C | `qknorm_rope_kv` → attention (q only) | q [T, 2048] written + read: 16.8 MB per layer → 470 MB / 92 MB | same 2.5 / 0.56 ms (shared with B) | q-norm + RoPE when the flash kernel loads Q (once per threadgroup); k still needs the cache write |
| H1 | *horizontal*: the 2 q heads of a GQA group in `lk_f16o_attn_gqa` (grid y = 16 q heads, 8 kv heads) | not DRAM: every K/V tile is loaded into threadgroup memory twice (≈ 0.5 GB of L2 / SLC traffic per layer at T = 2048) | attention 98.9 ms = **13.4 %** of prefill 300 s (4.86 TF/s vs GEMMs 7.9); 5.4 ms (3.8 %) at 30 s | one threadgroup per (q block, kv head) handling both q heads (16 rows × 2 heads, or RB-style), so each staged K / V fragment feeds 2× the MMAs. See P14 #3 |

All three byte candidates are below the 2 % drop rule at both sizes (A is unmeasured: run
`prof-lokinfer run qwen3asr_prefill --dispatch-times` before closing it). H1 is the only prefill item with a
bound > 2 %, and it grows with T (long prefill).

### 1.3 Qwen encoder (30 s)

| # | chain | bytes saved per call | bound | notes |
|---|---|---|---|---|
| D | `im2col` → conv GEMM (audio_cnn conv2 / conv3, 8 dispatches) | the A matrix: (24000 + 6240) rows × 4320 × 2 B = **261 MB written + 261 MB read = 522 MB** | im2col 1.93 ms = **3.7 %** of enc | = implicit GEMM, I2.3: a custom K loop around steel costs +5.7 % on the 15.5 ms of conv GEMMs (~0.9 ms), net ~1 %. Cheaper first step: make im2col itself efficient (P14 #4). A side effect: a batch of 8 chunks gives A = 55 MB (conv2), larger than the 48 MB SLC; `kOptCnnBatch` = 4 (iOS value) keeps A at 27 MB, so the GEMM's 8 N-tile passes over A could hit the SLC. Cheap A/B (one constant, f16_gpu.cpp:416) |
| E | `layernorm` → GEMM (49) | x̂ [383, 1024] written + read: 1.57 MB per op → 77 MB | 0.77 ms = 1.5 % (49 × 16 µs) | LN(x)W + b = rstd·(x·W') − rstd·mean·colsum(W') + b' with W' = diag(g)W, b' = βW + b (init); row mean / sum of squares from the A tiles in the K loop. Cancellation risk in x·W' − mean·colsum(W') (f32 accumulators; needs a numerics test). P14 #5 gets about half of the bound with no numerics change |
| F | `add_pos_prefix` → first layernorm / conv_out epilogue | 1.6 MB | 11 µs | negligible |

### 1.4 Kokoro (stale profile, 2026-11-02)

| # | chain | bytes saved per call | bound | status |
|---|---|---|---|---|
| K1 | `wino_tf_snake` → `wino_mm` (V tensor, e.g. 231406 × 128 f32 = 118 MB per K = 11 conv) | several GB per call (the biggest byte saver in any graph) | tf 25.6 ms (8.8 %) | **tried and rejected**: transform in the GEMM loader spilled / ran at 2.3-4.2 TF/s-eq (winograd-conv.md, convolution.md §4). Keep closed |
| K2 | previous conv epilogue → `wino_tf` (activation) | — | — | **impossible**: AdaIN needs the whole output's stats (winograd-conv.md) |
| K3 | `channel_stats_lc` → fused into the producer's epilogue (41 left) | one full read of the activation (≤ 67.6 MB) per stats call | 2.71 ms (0.9 %) | K = 7 fused stats were 8-24 % slower (winograd-conv.md); the remaining ones follow non-Winograd producers |
| K4 | the 3 resblock branches → `add3_scale` (2 calls) | ~2 × 67.6 MB per call (accumulate (res + conv)·s into a running sum in the last `wino_mm_res` epilogue of each branch) | 0.94 ms (0.3 %) | below the drop rule |
| K5 | `leaky_lc` → MPS GEMM (convT) | 4.5 MB | 0.13 ms | negligible (MPS has no prologue) |

### 1.5 GPT-2 (stale profiles)

- decode: `gemv4` → `add_bias_layernorm2` → `gemv4_bias_gelu` → `gemv4`. Activations are 3-12 KB, so nothing to save.
- prefill T = 512: MPS GEMM → `bias_gelu` (12 calls): 6.3 MB written + read per layer = **151 MB per call**, bound
  0.68 ms (4.5 %). A fused epilogue needs the steel f32 GEMM, which loses 1.5-2 ms to MPS on the full graph
  (gpt2.md, re-checked 2026-11-02). Net negative, so close it.

### 1.6 Comparison with llama.cpp Metal / MLX

The descriptions below come from knowledge of those code bases as of early-to-mid 2025. I did not check their current
sources for this note.

- **llama.cpp** (ggml-metal, Qwen3 decode): fused `rms_norm`+`mul`(+`add`), separate q/k `rms_norm_mul`, separate
  `rope` for q and k, `set_rows` for the KV write, `flash_attn_ext_vec` (+ a reduce kernel when split), `mul_mv`
  per projection, a separate `swiglu` (GLU op), residual `add`. That is about 15-20 kernels per layer, against
  lokinfer's 9.
- **MLX** (mlx-lm qwen3): `fast.rms_norm`, separate q / k / v matmuls, `fast.rope` × 2, KV-cache slice updates (copy
  kernels), `sdpa_vector` (1- or 2-pass; ours is the same design, P10), a compiled silu·mul kernel, residual adds.
  About 15 kernels per layer.
- Neither one fuses anything that lokinfer runs unfused. lokinfer already fuses more: rmsnorm-prologue GEMVs as an
  option, SwiGLU and residual epilogues, and qknorm + RoPE + KV write in one kernel. The comparison gives no new
  P11 candidate.

### 1.7 Top 5 P11 candidates (all graphs, ranked by bytes saved; rejected and decode items excluded)

| rank | candidate | bytes / call | bound | expected net | recommendation |
|---|---|---|---|---|---|
| 1 | D: audio_cnn im2col → implicit-GEMM conv | 522 MB (enc 30 s) | 1.93 ms (3.7 %) | ~1 % (I2.3 loop cost) | do P14 #4 (im2col speed) and the `kOptCnnBatch` = 4 SLC A/B first; implicit GEMM only with a steel-templated loop |
| 2 | A: prefill rmsnorm → GEMM (stats in the K loop, g folded into W) | 956 MB (T = 2048) / 187 MB (T = 401) | ~3 ms est. (~0.4 %) | < 0.5 % | measure with `--dispatch-times` first; likely close (< 2 %) |
| 3 | B+C: prefill qkv GEMM → qknorm / RoPE / KV epilogue (+ q into the flash Q load) | 940 + 470 MB (T = 2048) | 2.5 ms (0.3 %) | < 0.3 % | close (below the drop rule; BN = 128 tile risk) |
| 4 | K4: Kokoro add3_scale into the mm_res epilogues | ~270 MB | 0.94 ms (0.3 %) | < 0.3 % | close |
| 5 | E: encoder layernorm → GEMM | 77 MB | 0.77 ms (1.5 %) | < 1 % | prefer P14 #5 (vectorized LN); close the fusion |

Horizontal candidate H1 (GQA K/V sharing in prefill attention) moves no DRAM bytes, but it is the only fusion with a
bound above 2 % (13.4 % of prefill 300 s). It is tracked as P14 #3.

---

## 2. P14: kernel I/O static findings (from the source; AIR not yet dumped)

The hot GPU kernels, by time: w12 GEMVs (decode 7.45 ms of 15.4), decode attention (6.19 ms at C = 15600),
steel GEMMs (prefill / enc, vendored MLX, compute-bound on the F32 pipe per I2.5, so not audited here), prefill flash
attention (98.9 ms at 300 s), audio_cnn (im2col 1.93, conv1x8 1.25 ms), norms, Kokoro Winograd mm / tf.

Applies to all of them: `f16_fused.metal` and `f16_basic.metal` set `#pragma METAL fp math_mode(safe)` and
`fp contract(off)` for the whole file (f16_fused.metal:26-27). Every `exp2` / `rsqrt` in the fused attention kernels
is therefore the precise version, and no `a*b+c` outside an explicit `fma` / `dot` is contracted. Contract-off is
needed only for RoPE angles. Verify in AIR whether `dot()` lowers to `fmul` + `fadd` chains.
`[[max_total_threads_per_threadgroup]]` appears only on the steel GEMM kernels (f16_fused.metal:89, 142, 753) and on
`lk_wino_mm_lc`. It is missing on every GEMV, attention, qknorm, im2col, conv and norm kernel.

### 2.1 Findings

**(1) Decode w12 GEMVs: `lko_gemv_w12_rows` / `lko_gemv_w12_body`**. f16_fused.metal:376-378, 507-525, 529-566.
Measured at C = 15600: gate|up 3.45 ms at ~306 GB/s (this includes the rms dispatch), down 1.82 at ~290, qkv 1.48 at
~238 (includes rms), o 0.67 at ~261. run.json headroom sums to **1.76 ms**, 11 % of the step.

- x loads are scalar. `lko_x4` (376-378) builds a float4 from 4 separate `half` loads, called 4× per iteration, so
  each lane issues **16 scalar 2-byte loads** per 512-weight step next to only NR × 2 weight loads (one `uint4` hi +
  one `uint2` lo per row). With NR = 2, 16 of the 20 load instructions are for x. x is 32-byte aligned at
  k0 = lane·16, so 2 × 16-byte loads (`uint4` → `half8` reinterpreted) would do the same work. The RMS variant's
  `LkoGX::operator[]` (579-583) is scalar the same way, for x and g. The non-w12 `lko_gemv_nk_rows` (392) shares
  `lko_x4`.
- 64-bit index math sits in the hot loop: `size_t(rows[r]) * k + k0` and `base / 2` per row per iteration (515-517).
  Per-row base pointers could be hoisted out of the k loop.
- The corrections tail is a dependent chain after the dot loop (523-524): `rowptr[rows[r]]` → `cols[e]` → `x[cols[e]]`
  plus `delta[e]`, about 3 entries per row, so 3 of 32 lanes active, each simdgroup paying ~3 serialized memory
  latencies at its end. The `rowptr` pair could be issued before the main loop.
- The k loop has a runtime trip count (K = 2048: 4 iterations, K = 6144: 12). "Two steps with loads first" was
  already tried (I2.9: microbench −21 / −37 %, in-model +6 %), so don't repeat it blind.
- Expected: 0.3-0.7 ms per decode step (2-5 %), mostly on the o / qkv / down shapes at 238-290 GB/s. First check in
  AIR whether the compiler already merged the x loads.

**(2) Decode attention: `lk_f16o_attn_decode<128, 2>`**. f16_fused.metal:1393-1462. 6.19 ms = **40 %** of the
C = 15600 step at 289 GB/s (77 % SOL, run.json headroom **1.42 ms**). Small at C = 480.

- K / V loads are 8 bytes per lane (`half4`, PER = 4 dims, 1430-1431) with UN = 4 keys in flight per simdgroup, so
  only 64 B per lane outstanding. Options: UN = 8, or 8 dims per lane (16-byte loads) with 16 lanes per key
  (2 keys per simdgroup step, 16-lane reductions).
- 64-bit `size_t(ok ? j : j_beg) * dkv` for each of the 4 keys per iteration (1427-1428): use pointer increments.
- Every lane recomputes the same online softmax: `exp2` precise, 2 heads × 5 per 4 keys (1452-1456). This is ALU
  only, minor while memory-bound.
- Expected: 0.5-1.0 ms at C = 15600 (3-6 %), ~0 at C = 480.

**(3) Prefill flash attention: `lk_f16o_attn_gqa<128, 1>` via `lko_flash`**. f16_fused.metal:988-1104, 1280-1312.
98.9 ms = 13.4 % of prefill 300 s at 4.86 TF/s (GEMMs 7.9); 5.4 ms (3.8 %) at 30 s.

- GQA duplication: grid y = q_heads (16) with kv_heads = 8, so each K / V tile is staged by 2 threadgroups (H1).
- Tile loads are 8 bytes (`half4`, 1014-1023) in a loop strided by the runtime `nthreads` (passed as `32 * nsg`).
  1024 / 128 = 8 iterations for K and 8 for V. Make the stride constexpr and use 16-byte loads (half the instructions).
- Single-buffered: barrier → global load → barrier → MMA (1012-1025), so global latency never overlaps the MMAs.
  The Winograd GEMM measured register prefetch as −10 to −28 %. Try a 2-stage threadgroup buffer instead
  (2 × 2 × 32 × 136 × 2 B = 35 KB, still fits).
- Register-heavy: Qf[16] + Of[16] + Sf[4] float 8x8 fragments ≈ 72 floats per lane before temporaries. The comment
  at 1106-1108 records 12 % compute occupancy, and no `max_total_threads_per_threadgroup(128)` hint is given.
- Expected: 10-25 % of attention, i.e. 10-25 ms at prefill 300 s (1.3-3.3 %) and 0.5-1.4 ms at 30 s.

**(4) `lk_f16o_im2col3x3s2`**. f16_fused.metal:1591-1603. 1.93 ms for 261 MB written plus ~115 MB read, i.e. ~195 GB/s
against a ~1.0 ms bound at 375 GB/s.

- Every thread does **3 runtime `udiv` + 3 `urem`** (`m / npos`, `r / p.w_out`, `kk / p.ci` and their `%`) plus
  `tap / 3`, for only **8 bytes** of output (one `half4` store, 1596-1602).
- Fix: 8 channels per thread (16-byte load + store), and a 3-D grid (kk/8, ow, chunk·h_out + oh) as `lk_f16o_conv1x8`
  already does, which leaves one division per thread. Optionally `ci` as a function constant (480).
- Expected: −0.9 ms on enc 30 s (−1.7 %). Cheaper and safer than the implicit GEMM (P11 #1).

**(5) Norm kernels `lk_f16_layernorm` / `lk_f16_rmsnorm`** (used by the opt path). f16_basic.metal:52-60, 170-206.
Encoder: 49 × 16 µs = 0.77 ms at ~89 GB/s. Decode: 57 × ~10 µs, latency-bound.

- Scalar 2-byte loads and stores with a runtime `nthreads` stride. layernorm reads x three times (mean pass, centered
  variance pass, output pass) and loads g / b scalar per element.
- `lk_tg_sum` uses 2 barriers per reduction, 4 for layernorm.
- For cols = 1024 / 2048 with 256 threads, each thread owns exactly 4 / 8 elements. Keeping them in registers as one
  `half4` / two `half4` loads gives a single global read, and the two-pass variance comes from registers (same math,
  same rounding).
- Expected: enc −0.4 ms (−0.8 %), prefill T = 2048 rms −0.2-0.4 %, decode ~0.

### 2.2 Further findings, not ranked

- **Kokoro `lk_wino_tf_lc` (m4a7)**, winograd.metal:57-81. Inside fully unrolled loops it reads the 7 × 7 transform
  from **device memory**, `tr[xi * A + j]` (78): 49 uniform loads per tile per thread, and no 0 / ±1 entries get
  constant-folded. The K = 11 calls run at ~230 GB/s (118 MB V written + 68 MB x read in 0.81 ms; 61 % of peak). A
  per-template `constexpr` BT would remove the loads and let the compiler drop zero terms (file in fast-math mode, so
  that is allowed). Bound: tf 25.6 ms; expected ≤ 2-5 ms on rand510 (≤ 1.7 %). Re-profile Kokoro first: the profile
  is stale.
- **Kokoro `lk_wino_mm_lc`**, winograd.metal:173-180. A / B fragment operands are read as two scalar threadgroup
  loads, `float2(ap[0], ap[1])`. They are 8-byte aligned, so check in AIR that they merged. The `mc` ↔ `acc`
  round-trips through `thread_elements()` (182-190) should be copy-eliminated; verify. The kernel runs ~3.9 TF/s
  of real f32 MMA on Ci = 128 (K = 11, 5.9 ms per call). That is a structural limit (BK = 16 single-buffered, f32
  tiles), not an I/O-spec one.
- **`lk_f16o_conv1x8`**, f16_fused.metal:1539-1566. One `/` and one `%` by `h_out` per thread, plus 9 scalar f32
  feature loads at a stride of `h_in` (`f[iw * h_in + ih]`). Adjacent threads in x differ in channel block, so all 60
  x-threads load the same 9 values (broadcast). Already 1.25 ms against a ~0.3 ms traffic bound (P9). The next step
  is the transposed access (threads along T), not index math.
- **`lk_f16o_lm_head_w12`**: same body as (1), but already 98-110 % of SOL. Nothing to gain.
- **`lk_f16o_attn_combine`**, f16_fused.metal:1366-1383. Scalar 4-byte loads with stride PS per split, 16
  threadgroups of 32 threads; ~20 µs per call at C = 480. Latency-bound; I2.12 showed removing it gives 0 %.
- **Decode arena**: the w12 `rmsnorm_gemm*` / `gemm_add*` ops still plan their `scratch` outputs (f16 [N, K],
  8-50 MB each, `mem.plan sizes[...]` in the decode IR). The T = 1 GEMV never touches them, so they cost memory, not
  time. Check the decode arena size (P12 / P13 follow-up).

### 2.3 Top 5 P14 findings

| rank | kernel | file:line | finding | expected impact |
|---|---|---|---|---|
| 1 | w12 decode GEMVs (gate\|up, down, qkv, o) | f16_fused.metal:376-378, 515-517, 523-524 | 16 scalar x loads per step (vs 2 × 16 B possible); 64-bit row index math in the loop; corrections-list dependent loads after the loop | 0.3-0.7 ms / step (2-5 %) of 1.76 ms headroom |
| 2 | `lk_f16o_attn_decode<128,2>` | f16_fused.metal:1421-1438 | 8-B K/V loads, 4 keys in flight, 64-bit address math per key | 0.5-1.0 ms at C = 15600 (3-6 %) of 1.42 ms headroom |
| 3 | `lk_f16o_attn_gqa_hd128` (prefill) | f16_fused.metal:1012-1024, 1280-1293 | K/V tiles staged twice (GQA), 8-B tile loads with runtime stride, single-buffered, no max-threads hint, 12 % occupancy | 10-25 ms at prefill 300 s (1.3-3.3 %) |
| 4 | `lk_f16o_im2col3x3s2` | f16_fused.metal:1593-1602 | 3 udiv + 3 urem per 8-byte output; ~195 GB/s vs 375 | −0.9 ms enc 30 s (−1.7 %) |
| 5 | `lk_f16_layernorm` / `lk_f16_rmsnorm` | f16_basic.metal:170-206 | scalar 2-B loads, 3 passes over x, 4 barriers; row fits in registers | −0.4 ms enc (−0.8 %), ~0.3 % prefill |

---

## 3. Commands to verify P14 later (none run; launch only on a quiet machine)

All of these are static except the last block. The `metal stats` / `native` commands create pipelines (short GPU
driver work), so run them after the dashboard too.

```sh
# AIR (LLVM IR) of the shipped metallib, per function: look for scalar `load half` vs `<4 x half>` / `<2 x i64>`,
# `mul i64` / `udiv` / `urem` inside loop blocks, `@air.dot`, fmul+fadd vs fma
tools/prof-lokinfer metal air lk_f16o_gemv_w12_4x2 lk_f16o_gemv_w12_4x2_swiglu > <scratch>/w12_gemv.air.txt
tools/prof-lokinfer metal air lk_f16o_attn_decode_hd128_g2 lk_f16o_attn_gqa_hd128 lk_f16o_im2col3x3s2 \
    lk_f16_layernorm lk_f16_rmsnorm lk_wino_tf_lc_m4a7 lk_wino_mm_lc_m4a7n3_stats > <scratch>/hot.air.txt

# static instruction mix (loads / stores per address space, fma, fmul, fadd, barriers, math calls)
tools/prof-lokinfer metal air-stats lk_f16o_gemv_w12_4x2 lk_f16o_gemv_w12_4x2_swiglu lk_f16o_lm_head_w12_8x4 \
    lk_f16o_attn_decode_hd128_g2 lk_f16o_attn_combine_hd128 lk_f16o_attn_gqa_hd128 lk_f16o_attn_window_hd64 \
    lk_f16o_qknorm_rope_kv lk_f16o_im2col3x3s2 lk_f16o_conv1x8 lk_f16_layernorm lk_f16_rmsnorm \
    lk_wino_tf_lc_m4a7 lk_wino_tf_lc_m4a6 lk_wino_mm_lc_m4a7n3_stats lk_wino_mm_lc_m4a6n1

# register-pressure proxy (maxTotalThreadsPerThreadgroup < 1024 means many registers) + threadgroup memory
tools/prof-lokinfer metal stats lk_f16o_attn_gqa_hd128 lk_f16o_attn_gqa_split_hd128 lk_f16o_attn_decode_hd128_g2 \
    lk_f16o_gemv_w12_4x2 lk_f16o_gemv_w12_4x2_swiglu lk_wino_mm_lc_m4a7n3_stats lk_wino_tf_lc_m4a7
tools/prof-lokinfer metal native lk_f16o_gemv_w12_4x2 lk_f16o_attn_decode_hd128_g2 lk_f16o_attn_gqa_hd128  # code size

# textual AIR recompiled from source with the build's flags (= cmake/LokiMetal.cmake: -std=metal4.1 -O3)
tools/prof-lokinfer metal source lk_f16o_gemv_w12_4x2 --emit-air --out <scratch>
# same, by hand:
xcrun -sdk macosx metal -std=metal4.1 -mmacosx-version-min=27.0 -O3 -S -I third_party/mlx_steel \
    kernels/gpu/f16_fused.metal -o <scratch>/f16_fused.ll
xcrun -sdk macosx metal -std=metal4.1 -mmacosx-version-min=27.0 -O3 -S kernels/gpu/f16_basic.metal -o <scratch>/f16_basic.ll
xcrun -sdk macosx metal -std=metal4.1 -mmacosx-version-min=27.0 -O3 -S kernels/gpu/winograd.metal -o <scratch>/winograd.ll
# raw disassembly of the built metallib (what `metal air` wraps)
xcrun metal-objdump -d <build dir>/lokinfer.metallib > <scratch>/lokinfer.metallib.dis

# runtime confirmation after a change (GPU-heavy: needs a quiet machine; ~3 min per kernel)
tools/prof-lokinfer counters "<kernel case>"        # e.g. the decode gate|up w12 GEMV case
tools/prof-lokinfer run qwen3asr_prefill --dispatch-times   # rms dispatch times for P11 candidate A
```

What to look for in AIR, per finding:

1. `lko_x4`: 4 × `load half` from `addrspace(1)` per call means scalar; one `load <8 x half>` / `<4 x i32>` means
   the compiler already vectorized. Also `mul i64` in the k loop and the order of the `rowptr` load relative to
   the loop.
2. attn_decode: `load <4 x half>` count per key, `mul i64` per key.
3. attn_gqa: `load <4 x half>` + `store <4 x half> addrspace(3)` count in the tile loop, and whether the loop is
   unrolled (runtime `nthreads`).
4. im2col: `udiv i32` / `urem i32` count (expect 3 + 3).
5. norms: scalar `load half` count per loop iteration, barrier count.
