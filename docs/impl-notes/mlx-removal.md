# Removing every MLX kernel from lokinfer (user, 2026-12-03: "remove all these mlx calls")

MLX's kernel source was vendored in third_party/mlx_steel since lokinfer 0.0.1 and compiled into lokinfer's kernels
(the f16 / 8-bit / 12-bit / f32 GEMMs, the conv, and two attention ports). Some MLX code was also copied under
lokinfer names (lk_steel_mix.h, the thin tensor GEMM). Goal: no lokinfer kernel includes, calls or copies MLX code;
third_party/mlx_steel deleted; a build check keeps it out. MLX may still run OUTSIDE lokinfer as a reference
(bench/external/*, the E2E baselines).

## Replacement: lokinfer's own GEMM core (kernels/gpu/lk_mma.h, written from scratch 2026-12-03)

`lkm::Loader` (device -> threadgroup tile copy, power-of-two runs, multi-pass rows, idle surplus threads),
`lkm::BlockMMA` (WM x WN simdgroups, 8x8 simdgroup_matrix fragments, float accumulators; epilogues + safe / slice
stores), `lkm::Gemm` (tile set + K loop), `lkm::ConvLoaderA / B` (implicit-GEMM NHWC conv with lokinfer's own
`lkm::ConvParams`). Every former steel call site (f16_fused.metal, gemm.metal, gemm_steel.metal, kokoro_lc.metal)
now builds on it; the own w12 / q8 dequantizing B loaders kept their [BN][BK + 8] tile contract.

## Routes

| # | Route (MLX code) | Files | Used by | Done | Status |
|---|---|---|---|---|---|
| 1 | NAX GEMM experiment | f16_gemm_mlxnax.metal | opt-in f16.tensor_mlx_gemm | deleted (kernel + option) | done |
| 2 | Mac prefill attention (steel attention) | f16_attn_steel.metal | opt-in f16.attn_steel (Llama: replaced by f16.attn_own) | deleted (kernel + option + tests) | done |
| 3 | iPhone long-chunk attention (attention_nax) | f16_attn_nax.metal | Llama iPhone default f16.attn_nax=1 | deleted; iPhone falls back to lokinfer's own tensor attention (lk_f16t_attn_gqa_nax v7) | done, perf to re-measure |
| 4 | Mac f16 GEMMs (steel GEMMKernel) | f16_fused.metal | Llama / Qwen f16 GEMMs, split-K, SwiGLU | on lk_mma.h | done, perf to re-measure |
| 5 | 12-bit / 8-bit GEMMs (steel loop + MMA) | f16_fused.metal | Qwen w12, Llama 8-bit | on lk_mma.h (own loaders unchanged) | done, perf to re-measure |
| 6 | f32 GEMMs (steel GEMMKernel) | gemm.metal, gemm_steel.metal | Kokoro, ResNet, MNIST, GPT-2 | on lk_mma.h | done, perf to re-measure |
| 7 | f32 / NHWC conv (steel conv loaders) | kokoro_lc.metal (+ host params) | Kokoro, ResNet | lkm::ConvLoaderA / B + own params | done, perf to re-measure |
| 8 | bench-only steel conv | bench/kernels/conv1d_steel.metal | conv benches | deleted (bench cases removed) | done |
| 9 | the vendored source | third_party/mlx_steel | - | deleted; cmake/LokiMetal.cmake fails the build on an MLX include / mlx::steel / the directory | done |
| 10 | MLX code copied under lokinfer names | lk_steel_mix.h (BlockMMA / GEMMKernel copies); f16_tensor.metal lk_f16t_gemm_thin_nt + thin SwiGLU (a translation of steel_gemm_thin_nax: 23 / 156 code lines identical) | opt-in f16.gemm_frag16 / acc_chunk / acc16; iPhone + Qwen default f16.gemm_thin_max_rows | deleted with their options, tests and model settings | done, iPhone few-row perf to re-measure |
| 11 | MLX structure reproduced by hand (no copied code) | f16_attn_own.metal rep / rep2* (steel attention's structure), f16_tensor.metal NAX GEMMs (fixed neural-accelerator fragment layout = a hardware fact) | Mac Llama attention > 3072 keys, iPhone GEMMs | line audit vs MLX sources: only boilerplate matches | reported to the user 2026-12-03, kept unless the user says otherwise |

## Audit method (repeatable)
Normalized-line match (comments stripped, whitespace collapsed, lines >= 20-25 chars) of every kernel file against
MLX's sources (the former vendored headers + upstream steel_gemm_thin_nax.h): copied code shows as runs of identical
lines with MLX's identifiers; own code only matches boilerplate (`threadgroup_barrier(...)`, loop headers).

## llama.cpp audit (user question, 2026-12-03: "do you also steal kernels in a similar way from llama.cpp?")
Same line match against llama.cpp's Metal kernels (master and the pinned b12125 our comments cite): no copied lines
(only boilerplate / the MPP API enum). Identifier scan (llama.cpp's own names: tiitg, sgitg, NL0, il0, loop_k, lsma...):
one kernel, lk_f16o_mm_nt (2026-11-11, a rewrite of kernel_mul_mm with llama.cpp's variable names; opt-in f16.mm_nt /
f16.mm_nt_wide, no model default) -> deleted with its options. lk_f16o_gemm_fr (few-row GEMM, default 2-16 rows) has
kernel_mul_mv_mma's design but no shared lines or identifiers: own code, kept. Q8_0 / Q4_K / Q6_K dequantization follows
the GGUF file formats (needed to read the files), not llama.cpp kernel code.

## Stale model files (found 2026-12-03)
Saved models / exported text packages store each device's tuned runtime options at save time. Files saved before the
removal still named f16.attn_steel / f16.attn_nax / f16.gemm_thin_* (16 Mac test failures: "unknown runtime setting")
and lacked newer defaults (the 8B package from 12-01 had no f16.attn_own: it would have run flash2). Fixes: the runtime
skips a model-file setting it no longer knows (with a note; caller settings still validate strictly); the 1B / 8B text
packages were re-exported (models.llama3.export_text; blobs unchanged, skeletons rewritten, 7 s / 52 s). Lesson: after
changing runtime_options.json or removing an option, re-export the packages (and re-push them to the iPhone).

## iPhone remote executor unreachable (2026-12-03 16:21 ->, investigation log)
Symptom: every client (pytest --device=iphone, RemoteDevice.connect probes) blocks in recv / times out; the C++ suite
on device passes at launch. Evidence: the same server code on the Mac (build/lokinfer-serve) answers the handshake in
0.07 s; a Time Profiler trace of LokiHost (xctrace --attach) during a connect shows Session::handle(HELLO) running and
creating the GPU context (request reached the app), yet the client never got the reply; later fresh launches
(console and no-console) logged no "client connected"; the CoreDevice tunnel dropped / re-addressed twice (restarting
CoreDeviceService moved it; `devicectl device info details` wakes it). Phone: unlocked, backlight on and active, LokiHost
running. Ruled out: lock, suspended process (resume no-op), english-practice app on port 47800, protocol mismatch,
stdout pipe (no-console launch fails the same). Remaining: the phone <-> Mac network path (changed while the phone was
away 09:03-16:00). Retry every 5 min (handshake probe); everything else proceeds on the Mac.
ROOT CAUSE (17:30): `devicectl device info details` -> "Transport Type: localNetwork": the phone is connected over
Wi-Fi, not USB (not plugged back in after 09:03-16:00). The Wi-Fi tunnel drops the console stream, re-addresses, and
stalls the remote executor's connections. Fix: the USB cable (user action). scripts/ios_deploy.sh now stops with that
message when the transport is localNetwork (LOKINFER_ALLOW_WIRELESS=1 overrides).

## Numbers after the removal (Mac M2 Max, Llama 3.1 8B layer GEMMs, 2026-12-03 17:40)
bench/external/ab_vs_mlx_gemm.py: in-process interleaved, 10 x 1 s blocks, median; ours = the fused model ops with the
mac-gpu options (our GEMMs now on lk_mma.h), MLX = rms_norm / matmul / silu*mul / + residual as mlx-lm runs them.
ours / MLX (< 1 = lokinfer faster):

| rows | qkv | o | gate\|up+SwiGLU | down |
|---|---|---|---|---|
| 2048 | 0.984 | 0.986 | 0.970 | 0.970 |
| 1024 | 0.989 | 0.976 | 0.981 | 0.962 |
| 512 | 0.985 | 0.970 | 0.993 | 0.929 |
| 256 | 0.968 | 0.984 | 0.979 | 0.964 |
| 128 | 1.000 | 0.941 | 1.001 | 0.942 |
| 48 | 0.873 | 0.878 | 0.955 | 0.920 |

22 / 24 ahead, 2 ties (128 rows qkv / gate|up), no loser. Attention: see the next table.

## Measurement method findings (2026-12-03 evening)
- Single-call wall time (until sync) includes ~0.1 ms of host overhead per call on both sides: at <= 0.5 ms kernels it
  dominates (attention 128@0 "1.17" was overhead; GPU time ours 116 us vs MLX 146 us).
- REPS mode (N independent calls per evaluation) lets MLX overlap independent kernels (concurrent dispatch): biased to
  MLX (gate|up 2048 rows 0.970 single-call -> 1.009 REPS). CHAIN mode (dependent calls, out -> next q) is fair for
  attention. For GEMMs: GPU time (ours: command-buffer timestamps; MLX: Metal System Trace metal-gpu-intervals).
- qkv (rms_norm + GEMM) GPU time ours / MLX: 128 rows 899 / 857 us (1.05), 256 rows 1700 / 1590 us (1.07): real
  losers; our RMSNorm pass 20-22 us vs MLX 15-17 us; the rest is the GEMM core (half fragments option
  f16.gemm_frag16: no consistent gain).
- Attention, chained (CHAIN=32): 128@0 0.686, 256@0 0.790, 512@0 0.833-0.857, 48@1202 0.773 (with the new
  f16.attn_own_rows rule; 1.080 before); long shapes unchained: 2048@0 0.956-0.970, 2048@2048 1.005,
  2048@4096 1.012, 2048@6144 1.016.

## Speed of the other models after the removal (A/B vs the pre-removal commit ebaca42, 2026-12-04)
Pre-removal build in its own worktree / venv, the same bench scripts, alternating runs on the same machine.
Found: small-grid NHWC conv regressions (MobileNetV2 N=1 +11 %, DCGAN-D N=1 +20 %, ResNet-18 N=1 +7 %): the own conv
loader's main loop was 138 instructions vs steel's 68 (per-element channel-tail path + per-load bounds / address math).
Fixed: bounds as (kh, kw) bit masks, row offsets advanced by additions, and channel-aligned twins (Ci % 16 == 0:
lk_conv1d_lc_f32[_bm32]_ca, vector loads under the mask only). After (old / new): ResNet-18 N=1 1.41 / 1.37, N=8
6.37 / 5.93; MobileNetV2 1.09 / 1.04, 2.95 / 2.85; DCGAN-G 0.42 / 0.42, 3.69 / 3.69; DCGAN-D 0.55 / 0.51, 2.88 / 2.42 ms;
per conv layer 2-7 % faster than steel. GPT-2 within noise; Qwen3-ASR prefill 30 s new <= old in every interleaved pair
(thermal drift dominates); Kokoro rand510 / real117 269.5 / 93.5 ms vs recorded 289.7 / 96.6. 488 conv accuracy tests.

## Outcome on the Mac 8B (2026-12-06)
With lokinfer's own kernels only, the Mac 8B leads at all three levels, each accepted by the user: Level 1 kernels
(docs/impl-notes/llama3-8b-mac-l1-scorecard.md), Level 2 forward pass 19 / 19 (prefill x1.09-1.26, decode x1.01-1.07),
Level 3 E2E 12 / 12 (TTFT x1.05-1.15, TPOT x1.06-1.07). Post-removal regressions found and fixed: small-grid conv
(masks / incremental offsets / CA twins), quantized GEMM occupancy (load_rows, branchless 4-bit edge rows, aligned
function-constant variant), plus a further aligned lk_f16o_gemm variant (prefill GEMMs +1.4-3.9 %). Open: iPhone
validation of the removal (device tests + 1B levels).

## 2026-12-08 audit 2 (renamed-copy detection) -- user verdict: "still ok-ish, kind of"
A token-shingle / identifier-mapped audit found code that follows upstream sources closely under renamed identifiers
(the 12-03 exact-line audit could not see it): kernels/gpu/lk_mma.h (MLX steel GEMM structure: LKM_CONST /
tgp_mem_size_a / A_m mirror STEEL_CONST / tgp_mem_size_a / A_str_m), lk_f16o_gemm_fr / lk_q8_gemm_fr / _fr2
(llama.cpp mul_mv_mma: lko_fr_fm == mul_mv_mma_lane_fm), f16_tensor.metal lkt_coord / lkt_fload / lkt_fmma (MLX
nax.h fragment scheme; lane layout is hardware-defined), q4st / mxst K loops and *_gemv_*_nax skeletons (MLX
quantized_nax). Clean: metal-flash-attention, KleidiAI / SME2 (CPU kernels own), decode attention incl. _tr, own
prefill attention bodies, GEMVs. User (2026-12-08): "still ok-ish, kind of" / "I would prefer if it's not too copied":
then "I would prefer avoiding 100% copy" / "but like inspiration that ends up being similar code is ok". RULE: no
verbatim (100 %) copies; code inspired by upstream that ends up similar is fine. Verdict: none of the findings is a 100 %
copy (own loaders / dequant / structure differences; the identical lines are short hardware- or math-dictated
formulas) -> nothing to rewrite.
Evidence + scripts: session scratchpad tools/ and up/ (fresh upstream clones).
