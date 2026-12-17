# lokinfer — TODO

**Every change here is mirrored the same turn in perf/todo.json** (the dashboard's TODO column at
http://127.0.0.1:8766/: statuses, sub-items, eta, progress = this file's checkboxes of the current phase only).

Legend: `[ ]` todo, `[~]` in progress, `[x]` done. A `[x]` means tested, not just written. **Done items leave this
file** (user, 2026-11-19): the history up to then is in [todo-archive.md](todo-archive.md), older history in git and
docs/worklog.md.

## Status

**Done means the recorded results meet the goal on every card.** A phase or perf item is complete only when the recorded result pages (perf/e2e.html, perf/results.html) show the goal met on every cell (for a "beat the references" goal: lokinfer #1 on every scenario / case, by a clear margin). Before marking anything done, open the page, quote its #1 counts and compare them with the goal. Side measurements, roofline or "hardware limit" arguments and "no levers left" never substitute; if blocked, say so and ask. (2026-11-30: the Llama 3 E2E phase was closed while perf/e2e.html showed the Mac card at 2 / 6, and had to be reopened.)


- **v0.0.2 tagged (2026-11-14, local)**; v0.0.1 published at https://github.com/lariaus/lokinfer.
- Done since v0.0.2 (archive): Qwen3-ASR phase 3 (speech-to-text), Llama 3 f16 / MLX 8-bit / MLX 4-bit ports and the
  Q8_0 GGUF port (E, 2026-11-19) (ahead of the fastest baseline on every dashboard case, Mac + iPhone), prof-lokinfer
  in Rust.
- Done since: Llama 3 Q4_K_M GGUF port (F, 2026-11-28: ahead of llama.cpp on all 16 cases; archive).
- Llama 3 MXFP8 (G) + MXFP4 (H) done 2026-11-28 (iPhone; archive).
- Done since: v0.0.3 full test + tag (T, 2026-12-08) and the embedding options (E, 2026-12-08: LOKINFER_MODELS, next tag); both archived.
- **iPhone Llama-3.2-1B f16 decode megakernel (K) COMPLETE, user-approved 2026-12-14**: forward pass x1.001-1.009
  vs the per-op graph, E2E x0.996-1.074; stopped at the hardware limit (DRAM ~113 GB/s: at most x1.04-1.06 left, not
  worth it; docs/megakernels/theoretical-limits.md). Normal suite + megakernels tests green on Mac + iPhone. Archived
  off the dashboard.
- **Qwen3-ASR E2E audio pipeline (S) COMPLETE, user-approved 2026-12-13** ("audio pipeline, real time, app is complete"):
  Mac L1 792 / 792, L2 42 / 42, L3 12 / 12 #1; iPhone L1 765 / 775 (closed by the user), L2 38 / 38, L3 11 / 11 #1;
  normal test suite green on Mac + iPhone. Plan docs/impl-notes/qwen3-asr-e2e-plan.md. Archived off the dashboard.
- **L (Llama 3 E2E pipeline) COMPLETE, user-approved**: Mac 8B accepted 2026-12-06/07; iPhone 1B E2E approved
  2026-12-07 ("iphone 1B end to end approved complete": L1 closed, L2 19 / 19 #1, L3 12 / 12 #1). Archived off the dashboard. The old v0.0.3 full test on main (T) was DROPPED
  (user, 2026-12-06: main is too stale after the MLX removal; one branch only): when L is done, the full test + commit
  process restarts from step 1 on top of the latest code (next), and next becomes the single line of work.

## Goals

1. **(user, 2026-11-02) Kokoro-82M and GPT-2 124M: lokinfer #1 in every configuration** (every device × case on
   the dashboard), never regress. Kokoro is the most important model. Guarded by `tests/perf/test_dashboard_goals.py`.
2. **(user, 2026-11-02)** Other v0.0.1 models: within 5-10 % of the best baseline, ideally #1.
3. **(user)** Strictly apples to apples (same model, inputs, work and precision as the baselines).
4. **(user, 2026-11-14)** Qwen GPU always ahead of llama.cpp; GPU is what matters.
5. **(user, 2026-11-19)** Llama 3 Q8_0 and Q4_K_M: "optimize the hell out of this model and beat the fastest
   reference frameworks" (steps 14-15 of how-to-port-model.txt required, both devices).
6. **(user, 2026-12-14)** Gemma 4 31B QAT UD-Q4_K_XL on Mac GPU: "optimize the hell out of this model and beat the
   fastest reference frameworks" (section G4).

## Gemma 4 31B QAT UD-Q4_K_XL port, Mac GPU (G4) (user, 2026-12-14 22:40)

Model: unsloth/gemma-4-31B-it-qat-GGUF / gemma-4-31B-it-qat-UD-Q4_K_XL.gguf (17.3 GB), Mac GPU only. Forward-pass port
per docs/how-to-port-model.txt steps 0-16, including 14-15: "optimize the hell out of this model and beat the fastest
reference frameworks". Plan + notes: docs/impl-notes/gemma4-31b-port-plan.md. Levels in order: L1 kernels at every
shape -> L2 forward pass. Memory: one 17 GB model job at a time, never hold the weights twice (Mac 32 GB, GPU working
set 26.8 GB).
Exit criteria (user 2026-12-15 09:00: forward pass only, NO Level 3 E2E in this task): L1 kernels win at every
forward-pass shape + L2 forward pass #1 vs the fastest reference on every recorded case, near the measured ceilings,
all tests green, step 16 doc sweep; "done" only when the user reads the recorded page and agrees.
Status 2026-12-17 08:51: the user read the recorded page (lokinfer #1 on 8 / 8, 1.17-1.91x) and declared the perf
goals reached ("no need to improve perf"). 09:23: stabilized: full Mac test suite green (Catch2 95 passed / 2 skipped, lit
30, pytest 15938 passed / 4009 skipped, EXIT 0), final doc sweep done. G4 closed.

- [x] G4.0 todo list + dashboard (this section, perf/todo.json)
- [x] G4.1 study the model (config, transformers modeling_gemma4.py, llama.cpp gemma4 graph, GGUF tensor list)
      Search online first: HF gemma-4 model card + blog, transformers modeling_gemma4.py, llama.cpp src/models gemma4,
      unsloth UD-Q4_K_XL docs (tensor quant mix), Gemma 3 tech report (sliding / global, QK norm).
- [x] G4.2 PyTorch reference of the exact GGUF model (dequantized GGUF weights, per-layer upcast, like the Llama GGUF port)
      Search online first: gguf-py dequant (Q4_K / Q5_K / Q6_K / Q8_0 / IQ*), llama.cpp gemma4 conversion
      (convert_hf_to_gguf.py Gemma4 class: norm +1?, k_eq_v, layer_output_scale), docs/impl-notes/llama3-gguf-port-plan.md.
      Done 2026-12-14: the file is ALL Q4_0 (411 matrices incl. the tied embedding) + F32 norms; models/gemma4/reference_gguf.py
      (transformers' Gemma 4 text model on on-the-fly Q4_0 dequant, bit-equal to gguf-py); greedy 'Paris<turn|>' = llama.cpp
      master = MLX on the converted checkpoint (bench/models/gguf_q40_to_mlx.py: same weights, affine 4-bit g32).
- [x] G4.3 ops list + online research per op (GGUF quant GEMV / GEMM, attention D=256 window 1024, D=512 global,
      QK / V RMSNorm, proportional partial rope, gelu-tanh GLU, softcap LM head)
      Search online first: llama.cpp ggml-metal.metal (mul_mv_q4_K, flash_attn_ext D=512), MLX sdpa_vector, Metal FA D=512 issues.
- [x] G4.4 shapes: prefill 16 / 128 / 512 / 2048 (2048 crosses the 1024 window), decode C=128 / 1024 (window edge) /
      4096 / 16384 (sliding layers capped at 1024, global KV 2.7 GB); f16 activations
- [x] G4.5 golden data (docs/correctness-testing.md): torch f16 MPS greedy + float64 CPU G-true / G-f16w at sampled
      rows, ~/.cache/lokinfer/gemma4/ref/q4_0_31b_{short,medium,long}.npz; 0 f16-vs-f64 argmax flips, min gaps
      0.076 / 0.038 / 0.306 (54 min, 2026-12-14 22:56-23:51)
- [x] G4.6 reference frameworks recorded on results.html (llama.cpp Metal, MLX / mlx-lm): 16 rows 2026-12-15 00:51;
      prefill 16 / 128 / 512 / 2048 llama.cpp 160.9 / 1040.0 / 4512.9 / 19558.8 ms (MLX 320.7 / 1723.5 / 6634.6 /
      25896.9); decode C=128 / 1024 / 4096 / 16384 llama.cpp 84.9 / 86.4 / 97.1 / 156.8, MLX 100.4 / 102.4 / 67.7 (?) /
      111.8 ms (both greedy = golden). Fastest: llama.cpp everywhere but decode 4096 / 16384 (MLX).
      Search online first: llama.cpp gemma4 Metal perf issues, mlx-lm gemma4 support, Ollama / LM Studio gemma4 31B Mac tok/s.
- [x] G4.7 basic implementation + op tests (tests/kernels/test_gemma4_gpu.py, 39 pass)
- [x] G4.8 E2E model correctness test (vs golden): opt 5 / 5 pass (--run-long, 107 s; logits rms 1.53x / 2.86x
      torch f16's, bound 4x); basic short to run once with the full suite
- [x] G4.9-10 fused kernels: Q4_0 = bits 40 of the 4/8-bit family (GEMV, GeGLU, few-row, steel, split-K, LM head,
      scaled embedding), qkv_norm_rope_kv_g4, postnorm_add(_rms)_g4 (next block's RMSNorm fused), attention_g4_dec
      (ring sliding cache, GS variants) + flash prefill lk_g4_attn_pf; opt model test 5 / 5.
- [x] G4.11-12 first optimization pass (L1 vs MLX in-process + llama.cpp kernels; profile the forward pass)
      - [x] decode L1 vs MLX: 8 / 9 win, qg loser fixed by the next-norm fusion (plain GEMVs); GEMV vs llama.cpp
        Q4_0 kernel 0.865-0.950 on all 9 shapes (bench/llama_compare/gemv_q40_vs_llama.swift)
      - [x] gpu.early_commit 0 (models/gemma4/runtime_options.json): decode C=128 67-70 -> 54.0 ms
      - [x] row kernels VEC path (1024 threads, half4): postnorm_add_rms 3.6 -> 2.0 ms, qkv_norm_rope 1.4 -> 0.8 ms per
        decode token; 676 kernel tests + opt model test 5 / 5
      - [x] Q4_0 GEMM vs llama.cpp mul_mm / mul_mv_mma (bench/llama_compare/mm_q40_vs_llama.swift): 23 / 24 faster;
        loser q 8192x5376 M=128 1.014 (32x32_hd 0.986)
      - [x] L1 vs MLX at every E2E shape: full re-race 03:01-03:16 after the cleanup, 72 / 72 cells win (ours / MLX,
        GPU time, dependent chains): projections 16 / 128 / 512 / 1024 rows 36 / 36 (0.47-0.98; closest q 128 0.983,
        qg 128 0.962), decode 9 / 9 (0.47-0.97; closest oq 0.970), sliding attention 9 / 9 (0.25-0.93), global
        attention 9 / 9 (0.19-0.97; closest 1024@1024 0.966, 128@0 0.949, 1@128 0.927). Table: diary 03:16.
        Search online first: causal block skipping in unfused attention GEMMs (MLX sdpa unfused path, llama.cpp
        flash_attn_ext tiles), Apple GPU float vs half simdgroup MMA throughput.
      Search online first: llama.cpp kernel_rms_norm_mul_add / kernel_norm vectorization (float4, ne00_4), MLX
      rms_norm "looped" vs single-pass kernels (rms_norm.metal, N_READS 4), Apple GPU latency of strided loads.
- [x] G4.13 results.html entries + homepage shapes (L2: lokinfer opt rows, bench_gemma4.py --record, A B A B vs the fastest reference)
      - [x] L2 record 03:18-03:35 (perf/summary.json): lokinfer best on 8 / 8 cases. prefill 16 / 128 / 512 / 2048
        +17.7 / +13.3 / +14.8 / +18.7 % vs llama.cpp; decode C=128 / 1024 +34.7 / +9.8 % vs llama.cpp, C=4096 +23.7 %
        vs MLX (cool A B A B: ours 64.8 / 78.2, MLX 95.8 / 96.7; MLX's old 67.7 row was an outlier), C=16384 +17.0 % vs
        MLX. Decode rows C=128 / 1024 / 16384 taken hot (pressure 2).
      - [x] G4.14-15 widen the margins (closed 2026-12-17 08:51: the user declared the perf goals reached on the recorded
        page, lokinfer #1 on 8 / 8, 1.17-1.91x vs the best reference; stop perf work, stabilize). 03:48 cool re-records (one card per session, mac_wait_cool): decode C=128 51.1
        (+66 %), C=1024 77.2 (+12 %), C=4096 78.2 (+24 %), C=16384 76.3 ms (+46 %). Variance = GPU clock after a long
        prefill (885-1040 MHz vs 1398; diary 03:36). Open: C=1024 slower than C=16384 (defect, per-op profile queued);
        L1 race dequant + f16 GEMM at 1024 rows (f16.q8_direct_max_rows 512; MLX issue #3251).
      - [x] decode GEMV exponent nibble decode (f16.q40_gemv / _geglu "4x4h"): counters gate|up GEMV ALU util 57 %,
        buffer read limiter 86 %, issue-bound at the sustained clock; decode 3.3 -> 2.1 instructions per weight
        (kernel 362 -> 320, GeGLU 647 -> 553). L1 04:09: 8 / 8 decode cells faster (1-2.5 %) -> default 4x4h;
        tests 676 + model opt 5 / 5. L2 A B A B: C=128 -1.7 %, C=1024 -7 %. Cool re-record 04:20-04:30 (page):
        decode C=128 / 1024 / 4096 / 16384 = 50.6 / 74.5 / 75.3 / 67.2 ms = +67.8 / +15.9 / +28.3 / +66.3 %.
        Page 04:31: best on 8 / 8, weakest prefill 128 +13.3 %, prefill 512 +14.8 %, decode C=1024 +15.9 %.
        Rejected 03:55: dequant + f16 GEMM at 1024 rows (within noise). C=1024 "defect" = clock drift (62 -> 75 ms).
      - [x] prefill margins (page: prefill 128 +13.3 %, 512 +14.8 %): prefill 128 = 98 % Q4_0 GEMMs at ~7.9 TF/s (f16
        ceiling ~9.5); 64-row tiles dequantize each weight tile twice at M = 128. L1 race of the existing 128x64 tile
        (f16.q8_tile_big) on q / qkv / gateup / mlp / oq / og at 128 / 512 / 1024 rows: rejected (same-session A B A B
        flat or worse); GeGLU GEMM M=128 counters ALU 88 % (MMA + dequant, near this design's roof). HX LM head
        rejected (f32 tolerance).
        Search online first: quantized GEMM tile shapes on Apple GPUs (llama.cpp mul_mm 64x32, MLX qmm_t, metalSPARSE
        P-GEMM 64x64), dequant-once-per-tile designs.
        Search online first: Apple GPU decode run-to-run variance (clock states, SLC), llama.cpp / MLX decode
        variance reports, residency-set behaviour under swap.
      Search online first: llama-bench -ub (prefill chunk parity), mlx-lm generate timing, forward-pass fusion ideas (diary 03:10).
      - [x] prefill 128 wave fill (05:05; split-K REJECTED 05:17: og 5512 -> 5729 / 5782 us, mlp 10533 -> 11034 /
        11546, q 1465 -> 1498 / 1496 at targets 336 / 672): at M = 128 the o / down GEMMs (N 5376) run 168 64x64 tiles on 30 cores
        (~7.4 TF/s, the weakest ops; q 7.7, gate|up 8.4). Screen: split-K (f16.q8_splitk 336 / 672) on og / mlp / q
        at 128 rows, ARMS in one recording (queued after the test suite). Research 05:00 (agent): dequant ~5 % of the
        GEMM's ALU (no Q4 GEMM on Apple7/8 beats the f16 one anywhere); half accumulators +2-6 % but lossy (Llama
        diary 12-01: acc16 error 7x f32 -> user's call, stays opt-in); llama.cpp mul_mm 64x32 float acc, MLX qmm 32x32.
        Search online first: split-K / stream-K for small-M GEMM on Apple GPUs (MLX steel splitk rule, llama.cpp #27441
        skinny tiles + split-K), wave quantization.
      - [x] split GeGLU float-output GEMM: half dequant + aligned variant (f16.q40_f32_hd, 05:17-05:31): Q4_0 loader
        costs 7-8 % vs f16 at the same shape; the split GeGLU used the float-convert, edge-checked kernel. L1 A B A B:
        gateup / mlp 128 / 512 / 1024 all faster (1-3 points vs MLX, gateup 1024 -3 %); tests 601 + model opt 5 / 5.
        L2 A B A B 05:32-05:43: prefill 128 -0.7 %, 512 -1.8 % -> default. Re-recorded 05:45-05:52: prefill 128 906.1,
        512 3862.8, 2048 16479.8 ms.
        Search online first: llama.cpp CUDA MMQ gate+up fusion (GLU in the write-back), metal-benchmarks conversion rates.
      - [x] fused GeGLU GEMM with a split B tile (05:47 design; 06:07 built: lk_q40_gemm_gu_geglu, L1 512 / 1024 rows
        -2 / -2.5 % vs the split path, 128 tie -> default min rows 512; tests 682 + model 5 / 5; L2 A B A B 06:10-06:24:
        prefill 512 -2.4 %, 2048 -2.6 % -> kept; re-record of 512 / 2048 next): one 64x64 tile = 32 gate rows + 32 up rows (loader
        row base N + c for the upper half), the up simdgroups pass their accumulators through threadgroup memory, the
        gate ones apply the GLU and store 64 x 32 halves: no float [M, 2N] round trip, no extra dispatch, no layout
        change (decode GEMV untouched). Upper bound: GeGLU 1024 rows ~56 ms vs plain same-shape 54.0 ms (~4 %).
        Search online first: llama.cpp CUDA MMQ gate+up fusion (GLU in the write-back, ggml-cuda mmq.cuh), arXiv
        2607.02521 (Kernel-2 [M, 2N] blocks), CUTLASS dual-GEMM (B0 / B1 in one mainloop, epilogue combine).
      - [x] 32x32x64 tile for down at 128 rows (06:24): rejected (mlp tie, og 0.950 -> 0.994).
      - [x] re-record prefill 512 / 2048 with the fused GeGLU (06:27-06:32): 3747.9 / 15664.4 ms (+20.4 / +24.9 % vs
        llama.cpp); page best 8 / 8. Weakest now: prefill 128 +14.8 %, decode C=1024 +15.9 %, prefill 16 +17.7 %.
      - [x] 32x32 tiles at 128 rows on og / mlp (f16.q8_big_min_rows 129): rejected 06:34 (mlp 0.917 -> 1.003, og 0.953 -> 0.994).
      - [x] research round (06:35, agent): 128-row Q4 GEMM efficiency on Apple GPUs + decode clock after long prefills.
        06:42 32x64 tile (llama.cpp shape) rejected (more threadgroups lost every time: not the wave tail). 06:43
        powermetrics: decode after a long prefill = P8 requested, 653-883 MHz actual -> power / thermal limiter, lever =
        fewer instructions per token. 06:51 decode GEMV -8 zero point folded into the step offset (320 -> 317 / 553 ->
        546 instructions; L1 unchanged at full clock) committed 5fd4436.
      - [x] decode re-records after the fused GeGLU (its untimed prefill) + GEMV fold (06:56-07:01, cool start each):
        C=1024 74.5 -> 69.27 ms (+24.7 % vs llama.cpp 86.4), C=4096 75.3 -> 74.26 ms (+30.2 % vs MLX 96.7).
      - [x] threadgroup swizzle for the Q4_0 GEMMs (07:00, llama.cpp PR #27529): not built. Weight traffic is ~31 GB/s
        at 128 rows and ~34 GB/s at 1024, against ~400 GB/s of DRAM bandwidth, so there is nothing to save (diary).
      - [x] 07:03-07:08 per-op profile of prefill 128 (hot): GEMMs 1144 of 1167 ms (98 %): gemm 620 ms (180x),
        GeGLU 524 ms (60x); attention 9, norms 8, LM head 3, gaps 3 ms. Only GEMM tile efficiency / energy is left.
        Back-to-back calls throttle 924 -> ~1250 ms (diary). Research agent (07:04) on small-M Q4 GEMM efficiency
        running.
      - [x] host-side overhead at prefill 16 (07:03-07:10): wall over GPU span median ~2 ms; rare 150 ms host stalls in
        both arms of a gpu.keep_alive_s 0 A B A B (2.1 / 2.5 / 2.1 / 2.1 ms) -> not the heartbeat, not a lever.
      - [x] shift-free Q4 nibble decode lk_q4_nib8 (07:10-07:15; research agent 07:04: 32-bit shifts quarter rate on
        Apple7/8, metal-benchmarks; llama.cpp keeps high nibbles in place): high nibble under 64.0h's exponent
        (0x5400) = 64 + q exactly, 1 shift per word instead of 3, bit-identical. Loader (all Q4 GEMMs) + few-row
        kernel. Tests q40 + q4 1798 passed. Race NEW / OLD / NEW / OLD builds 07:15-07:22: 16 rows (few-row kernel)
        gateup 0.796 vs 0.817 / 0.839, mlp 0.807 vs 0.830 / 0.831 (-3 %); tiled loader at 128 / 1024 no gain ->
        few-row kernel only. Tests 1798 + model opt 5 / 5 (--run-slow). L2 prefill 16 A B A B 07:36-07:45: 132.77 /
        132.69 vs 136.67 / 136.76 ms (-2.9 %) -> kept. Re-recorded 08:00 (cool): prefill 16 132.72 ms
        (+21.2 % vs llama.cpp 160.9; was 136.7, +17.7 %).
        Search online first: philipturner/metal-benchmarks per-core-cycle table, llama.cpp dequantize_q4_0 /
        mul_mv_mma.metal high-nibble handling.
      - [x] few-row kernel: simdgroup_half8x8 operands with a float accumulator (07:46; llama.cpp kernel_mul_mm /
        mul_mv_mma use half A / B + float C): today every weight and activation is converted half -> float per MMA.
        Half x half products are exact in float, so results should match. Mode 2 (half weights + activations) tests
        1798 passed. Race 07:50-07:58 (modes 0 / 1 / 2 x 2, 16 rows): identical to the us in every mode -> REJECTED,
        reverted (the compiler folds the conversions).
        Search online first: llama.cpp mul_mv_mma.metal (PR #29869 / #30065), Metal spec simdgroup_multiply_accumulate
        mixed types, metal-benchmarks conversion rates.
      - [x] 08:02-08:06 prefill 128 tile / pipelining options exhausted on this design (128x32 already lost: q 1.117;
        double buffering lost in the f16 diary); tooling: prof-lokinfer metal regs / lines fail on function-constant
        GEMMs since a toolchain update (parked, diary); runtime inspector now specializes bool constants (c3f7f0f).
        Decode attention already ~336 GB/s in chains (not a lever). docs/models/gemma4.md results table updated.
      - [x] 08:06-08:10 research agent: lossless energy-per-token levers under the power limiter (CPU / GPU shared budget,
        DRAM vs SLC energy, sustained-mode settings in llama.cpp / MLX).
        Search online first: Asahi power-management notes, powermetrics, metal-benchmarks power notes, arXiv M-series
        LLM energy measurements.
        Result: none actionable (diary): decode after a long prefill is held by the die-temperature controller;
        lossless levers already applied; lossy ones (half accumulation, KV quantization) stay user decisions.
      - [x] 08:09-08:32 full Mac test suite (scripts/test.sh) after the few-row decode + inspector change: pytest
        15912 passed / 4009 skipped, Catch2 95 / 97 (2 skipped), EXIT 0.
      - [x] few-row Q4_0 dequant as one exact float FMA (08:33-08:41): instructions -8 % but 62 -> 76 GPRs (4x2:
        128 + spills) -> 20-40 % slower at 16 rows. Rejected, reverted (diary).
      - [x] 08:41-08:44 16-row guard (qkv / qg / qkg / oq / head all improved vs earlier rows) + few-row vs tiled at
        16 rows (few-row 2.2-2.4x faster, kept).
      - [x] 08:45-09:06 few-row tile / simdgroup-count sweep at 16 rows -> Q4_0 NT capped at 2 at RT 2 (4x2 kernel
        94 GPRs / 512 threads vs 2x2 62 / 832): L1 q -8 %, qkg -6 %, oq -3 %, qkv -1 %, rest tie (diary). Tests q40 682
        passed; model opt 5 / 5 (08:56); L2 prefill 16 A B A B 132.88 vs 133.19 ms (-0.2 %, noise): kept, no re-record. Was: sweep (rule copied from llama.cpp's mul_mat few-row
        path: NT 4 -> halved, NSG 16 / 8); autotune by budget over (NT, NSG) per shape.
        Search online first: llama.cpp ggml-metal-ops.cpp few-row nsg / nr0 selection, MLX qmv / qmm small-M
        dispatch, Apple occupancy vs threadgroup size notes.
      - [ ] PARKED long-term (user 2026-12-15 08:57: not now, may revisit in some months; do NOT enable): lossy levers kept on
        file with their evidence. (1) Chunked half accumulation in the Q4_0 prefill GEMMs: Llama acc16 -19..-21 %
        energy, -5 % time, error 4.8e-4 vs 7e-5 f32 (KCH 2); prefill 2048 runs power-limited (1220-1246 MHz / 43 W).
        (2) Quantized attention / KV cache (e.g. q8): halves KV traffic (sliding decode reads ~840 MB of f16 KV per
        token at C >= 1024; attention ~4.6 ms of ~69 ms at C=1024, more at C=16384 global). llama.cpp / MLX default to
        f16 KV. Details: docs/models/gemma4.md "Parked lossy levers".
      - [x] 09:06-09:09 prefill 128 research pass (agent: MLX qmm_splitk / tile rule, MFA 48x48 + async copy,
        llama.cpp concurrency / grid order, Stream-K): every lever already raced and lost at 128 rows or does not fit
        (48x48 pads to 144 rows); prefill 128 at ~93 % of the f16 GEMM ceiling, gap = Q4_0 dequant ALU (diary).
      - [x] 09:09-09:10 48x48 Q4_0 tile (f16 48x48 lost on this chip; +33 % dequant per MMA) and lower-instruction
        decode GEMV (already one shift per 8 nibbles; rest = f32 dot converts) closed without a race (diary).
      - [x] 09:10-09:18 fresh online research pass (agent): converts already folded (disassembly), offset fold and 8-simdgroup
        tile already ours / raced; left: byte loads into 16-bit lanes (load unit does the >> 8) in the decode GEMV.
      - [x] REJECTED 22:53 (tie, L2 decode C=4096 hb 74.17 vs h 74.02 ms means) 09:18 decode GEMV byte-lane loads: lk_q40_gemv_ks_4x4hb (+ _geglu; f16.q40_gemv / _geglu = 4x4hb, opt-in):
        packed_uchar4 -> one `device_load i8 xyzw` into 16-bit halves, bfeil 12 -> 4, loads 13 -> 17, GPRs 44 -> 50
        (same 1024 class; geglu 74 -> 78, 640); tests 42 passed; L1 ARMS og / oq / mlp rows 1: tie at full clock
        (275.5 / 277.1, 144.0 / 144.9, 516.0 / 519.3 us); L2 decode C=4096 A B A B (dropped clock) started 09:25, PAUSED 09:31 by the user, RESUMED 2026-12-16 22:41 (user: "optimize all night"; rerun
        scratchpad-style hb_l2: 2 rounds hb / h, mac_wait_cool before each, LOKINFER_F16_Q40_GEMV(_GEGLU)=4x4hb). Code uncommitted.
        Search online first: dougallj applegpu device_load formats (8-bit into 16-bit), metal-benchmarks shift cost.
      - [x] REJECTED 22:57 (only 16@0 -7 %, 128@0 tie, 512+ +4-6 %; diary) sliding flash prefill BK 8 (lk_g4_attn_pf_hd256_g2_bk8, g4.pf_bk256 = 8): halves the 12.5 KB threadgroup
        tile (2 -> up to 4 threadgroups per core), the lever that won for global bk 8 (128@0 1.071 -> 0.958). Targets the
        thinnest L1 cells g4as 128@0 0.928, 16@0. Built 22:54 (LK_G4_PF(256, 2, 8), g4.pf_bk256 = "8"; Metal toolchain re-downloaded), attention tests
        36 passed with bk 8; L1 ARMS g4as 16 / 128 / 512 / 1024@0 / 1024@1024 running 22:55.
        Search online first (22:42): llama.cpp FA (NQPSG 8, NCPSG 64, device K / V = our rejected pf_dev design),
        metal-flash-sdpa hd 256 support, MFA block tables (no hd 256 small-query data).
      - [x] REJECTED 23:20 (L2 prefill 2048 auto 16240 vs default 15736 ms means, +2.7 %) swizzled Q4_0 GEMM grid as an ENERGY lever (f16.q8_swizzle = auto, opt-in): prefill 512 / 2048 run
        power-limited (43 W, 1220-1246 MHz); without swizzle each 64-row tile re-reads the weights from DRAM (16x per
        1024-row chunk, ~34 GB/s, roughly 5 W at ~20 pJ / bit); swizzled M tiles of one weight column run together.
        The 07:00 rejection was a bandwidth argument only, never measured under the power limit. Q4_0 tests 682 passed
        with auto; L1 ARMS gateup / mlp / og 1024 23:01-23:06: hot machine, mixed (4 / 6 pairs auto), no clear
        regression; L2 prefill 2048 A B A B running 23:06.
        Search online first (22:58): llama.cpp PR #27529 (threadgroup swizzle, +5-22 % M1 Max), Apple M2 Max LPDDR5
        400 GB/s (no published DRAM energy figure: measure).
      - [x] 23:21-23:25 (all five ideas already in the code, tried, or off-policy; diary) broad online research pass (agent): forward-pass / system-level lossless levers (weight repacks at
        load, kernel overlap, SLC prefetch of the next layer, LM head, Gemma-specific structure, 2025-2026 llama.cpp /
        mlx-lm Gemma PRs) after 3 local rejections tonight (hb GEMV, sliding BK 8, swizzle).
      - [x] 23:25-23:36 71 / 72 win (diary table) L1 scorecard refresh (72 cells, l1_batch.sh dec / proj / attn): kernels changed since 12-15 03:16 with
        guard races only; any cell that lost its lead becomes the next target.
      - [x] (closed 23:51, rejected) post-norm with every device load before the first reduction: per-kernel profile
        tie (diary).
      - [x] (closed 00:09, kept) decode: q / k / v norms + RoPE + new cache row folded into the decode attention kernel
        (attention_qkv_g4_dec_f16_gpu, qkv_norm_rope_kv_g4 skip_t1; -60 dependent dispatches per token). Tests 10 / 10,
        kernels 85, model 5 / 5; L2 decode C=128 49.59 / 50.16 vs 49.95 / 50.35 ms (-0.5 %).
      - [x] (closed 00:12) 8 / 8 win (0.46-0.80) L1 cell for the fused decode op (ours attention_qkv vs MLX rms_norm +
        rope + cache update + sdpa), 1@128 / 1024 / 4096 / 16384, sliding + global (g4asq / g4agq).
        Search online first: mlx-lm gemma4 attention (rope variants, KVCache / RotatingKVCache update_and_fetch).
        Search online first (23:45): llama.cpp ggml-metal-fusion.cpp + PRs 14596 / 15929 (fusion = fewer dependent
        dispatches), bloomery issue 593 (M1 Pro ~2.1 us per dependent dispatch), MLX issue 3313.
      - [x] (closed 00:29, kept) sliding decode attention at a full window: 208 keys per split (5 splits) instead of
        128 (g4.dec_full_split_keys): L1 g4asq 1@1024 / 16384 -8 %; 256 / 384 keys keep 128 (208 there +7 / +4 %).
        Search online first: MLX sdpa_vector_2pass block counts (issue #3302), llama.cpp flash_attn_ext_vec nwg.
      - [x] (closed 00:48, kept) global decode attention: 15 splits = 60 threadgroups (2 per core) at every context
        (g4.dec_min_splits 1,15, g4.dec_split_keys 128,0 = no cap): L1 g4agq 1@512 / 1024 / 4096 / 16384 -17 / -23 /
        -22 / -9..-21 %, 128 / 256 tie; few rows keep the old rule. L2 decode C=16384 A/B next.
        Search online first: MLX sdpa_vector_2pass block counts (issue #3302), llama.cpp flash_attn_ext_vec nwg.
      - [x] (closed 01:51, rejected) prefill 2048: dequant + f16 GEMM above 1024 rows (f16.q8_direct_max_rows 1024):
        L1 within ~1 %, L2 3 pairs -2.0 / -0.1 / +0.4 % (noise).
      - [x] (closed 02:06, rejected) prefill 2048: 128x64 Q4_0 tile (f16.q8_tile_big) under the power limit: L2
        +0.6 / +0.3 % (15987 / 15891, 16124 / 16082 ms). Parked: 64-key D 256 flash prefill (<= ~1.5 % at 2048).
      - [x] (closed 02:18, rejected) prefill Q4_0 GEMM with register weights (lk_q40_gemm_wr 2x8 / 2x4 / 1x8; no W
        staging, A staged [m][k] then k-major): L1 qkv / oq / og 4-15 % slower up to 1024 rows, tie at 2048; 2x8 91
        GPRs (576 threads). Code removed.
        Search online first (01:56 agent): llama.cpp mul_mm.metal, MLX quantized.h affine_qmv_mma, MFA
        GEMMKernelDescriptor, metal-benchmarks, Turner no-threadgroup-memory GEMM gist.
      - [x] (closed 02:23, recorded) decode C=1024 / 4096 re-measured with the fused decode attention + split
        rules: 66.59 / 73.89 ms (was 69.27 / 74.26).
      - [x] (closed 02:50, kept) sliding prefill attention on the blocked score + P V path (g4.pf_blocked256 1024 rows,
        pos + T > window): L1 g4as 1024@1024 0.77 -> 0.62, 2048@0 0.56 -> 0.48 (512@0 / 1024@0 keep flash); L2
        prefill 2048 -0.8 % in 2 clean pairs (one reversed); tests 88 + model 5 / 5.
      - [x] (closed 02:52, rejected) Q4_0 GEMM K step 64 at 512 / 2048 rows: qkv 512 0.795 -> 0.912, 2048 tie.
      - [x] (closed 03:05, rejected) decode weight prefetch into the SLC during attention / post-norms (prefetch_g4_gpu):
        L2 decode C=128 no effect at 4-8 MB, +4.9 ms at 32 MB. Code removed.
        Search online first (02:56): PRESERVE arXiv 2501.08192, arXiv 2504.06319, M2 Max SLC size / bandwidth.
      - [x] (closed 03:14, rejected) blocked hd 256 P V on the 64 x 128 / 256-thread kernel: 1024@1024 0.64 -> 0.75.
      - [x] (closed 03:17, no lever) 128-row Q4_0 GEMMs (tightest L1 cells: q 0.982, oq 0.967, qg 0.960, qkv 0.955):
        stream-K premise false. m=128 k=8192 scan: 168-178 tiles flat (8.3-8.7 us/tile), 336-352 and 496-512 linear
        (8.3-8.9 us/tile); the lone 180-tile jump (+23 %) = the probe re-reading one 23.6 MB weight set out of the SLC.
      - [x] 03:17 decode C=1024 / 4096 (66.6 / 73.9 ms vs C=128 49.6): kernel sums 53 / 54 ms -> post-prefill clock, same protocol
        for every framework; early_commit 64 rejected (+13 ms); post-norm prologue fold not built (230 MB L2 / GEMV). (03:38)
      - [x] (03:58, kept) Q4_0 decode GEMV subnormal nibble decode ("4x4s": masked nibbles read as f16 subnormals, no OR / 1024
        offset; 2.1 -> ~1.6 instructions per weight). L1 tie (cool, DRAM-bound); L2 decode C=1024 (hot) -2.9 % in both
        pairs, C=128 tie. Default; exponent decode removed.
      - [x] 03:58 the same subnormal decode in the prefill GEMM's Q4_0 tile loader (23 -> 13 ops per 8 weights,
        bit-identical). L1 gateup 128 -1.7 %, 512 rows -1.4 %, 2048 tie; L2 prefill 128 / 512 -1.6 / -2.0 %. Kept;
        prefill 128 recorded 892.49 ms (was 906.10). (04:22)
      - [x] 04:22 the same decode in the few-row kernel (prefill 16): L1 16 rows -3.7..-5.0 %, L2 prefill 16 -4.3 %; recorded
        126.73 ms (was 132.72). (04:46)
      - [x] 04:46 the tied LM head GEMV (lk_q40_gemv_ks_4x4_f32, mask decode) -> subnormal decode: L1 + L2 tie, reverted. (05:04)
      - [x] 05:04 decode GEMV "t": two fma chains on unscaled x (the compiler rematerialized x * 2^24 per row: fmul + fma
        per weight). L2 C=1024 / 4096 -3.7 / -3.5 %, C=128 -0.8 %; kept; recorded C=128 49.28, C=4096 71.34 ms. (05:24)
      - [x] 05:24 re-record cool L2 cases that may now beat the page (prefill 512 / 2048, decode C=1024 / 16384).
        C=16384 58.67 (was 67.21), prefill 2048 15629.46 recorded; 512 / C=1024 within 0.2 % of the page. (05:39)
      - [x] 05:39 LM head with the two-chain decode: L2 -0.7..-2.8 %, kept; recorded C=1024 64.20, C=4096 69.05 ms. (05:56)
      - [x] 05:56 decode GEMV shapes with the new decode (4x2s / 8x1s, fewer GPRs now) at L2 C=1024. Rejected: 65.60 / 70.16 / 83.67 ms. (06:06)
      - [x] 06:10 more rows per threadgroup: plain GEMV 4x8s (70 GPRs), 2x4s plain + GeGLU (llama.cpp mul_mv: 4 rows per
        simdgroup, 2 simdgroups). Plain 4x8s: L2 C=1024 -3.6 %, C=128 tie -> default; 2x4s rejected. (06:46)
      - [x] 06:46 cool decode re-measure (C=1024 / 4096 / 16384) for records. C=4096 68.56 recorded; C=16384 swings 58-79 ms with the
        post-fill clock (4x8s guard ok). (07:13)
      - [x] 07:13 next: research the post-prefill clock drop itself (energy per decode token, GPU power states). Profiled instead: walls 52 -> 103 ms
        within 10 calls (governor, not controllable); attention 4.9 ms = ~50 % of its KV bandwidth roofline. (07:16)
      - [x] 07:16 decode attention at C=1024 (sliding hd 256, 16 kv heads, G 2): not started; closed 08:51 (user: perf goals
        reached). Left as an idea in docs/models/gemma4.md (~11 us fixed cost per call vs the KV roofline, <= ~1 % / token).
      - [x] 07:20 global decode attention (hd 512, G 8; ~1 ms / token at C=4096, ~3.5 ms at 16384, 30 % of bandwidth):
        lk_g4_attn_dec_mma = the 8 heads as the 8 rows of a simdgroup matrix, S^T = K Q^T from cache-direct row-major
        K blocks, double-buffered partial S, key splits clamp(keys / 136, 15, 60) from 512 keys. L1 g4agq vs the
        vector kernel: 1024 -10 %, 4096 -20 %, 16384 -33 % (marginal cost now ~350 GB/s = DRAM roofline). L2 A B A B:
        C=4096 -1.3 %, C=16384 -3.8 %; recorded C=4096 66.23. Tests 101 + model opt 5/5. (08:35)
        Search online first: CUTLASS GQA decode (operand swap), MpFA (GQA group in MMA M), FlashInfer decode, llama.cpp
        flash_attn_ext_vec, MLX sdpa_vector (07:20 search: no head-folded MMA decode on Apple GPUs found).
      - [x] 08:35 decode attention fixed cost (~27 us per global call at L1): measured only, closed 08:51 (user: perf goals
        reached). Hot decode C=1024 profile: attention 5.5 ms of ~58 ms, gaps around it ~0.5 ms: folding the combine
        (last-split threadgroup, coherent(device) fence) would gain <= ~1 %; idea kept in docs/models/gemma4.md.
        Also measured 08:51: prefill GEMM at 128 rows = 86.6 % F32 (MMA) utilization vs 87.2 % for a plain f16 GEMM of the
        same shape (the dequant is ~free, prefill at the MMA roof); decode GeGLU GEMV ALU limiter 89 %, ~300
        instructions per 128 weights vs a ~208 floor (v32 + two-chain idea kept in docs/models/gemma4.md).
      - [x] (closed 23:44) L1 LOSER g4ag 1@128 (global decode attention, 128 keys): 1.012 vs MLX (ours 60.9 us, hot
        machine). Re-measured 0.83-0.96 over 5 recordings (ours 33-36 us); var1 / split changes rejected. L1 72 / 72.
        Search online first (23:36): MLX sdpa_vector / 2-pass decode (issue #3302: 2-pass for qL <= 8), mlx-native
        flash_attn_vec (main + reduce passes).
      - [x] (closed 09:10) next candidates (research 06:35): 48x48 Q4_0 tile (MFA's Apple7/8 choice; needs a new loader thread map),
        simdgroup async copy of raw Q4_0 blocks (MFA: helps Apple7/8), lower-energy decode GEMV variants.
        Search online first: MFA GEMMKernelDescriptor block sizes + async copy (GEMMHeaders.swift), applegpu ISA notes on
        async copy, llama.cpp mul_mv q4_0 instruction mix.
- [x] G4.14-15 beat every reference on every case (L1 then L2): recorded page lokinfer #1 on 8 / 8 (prefill 16 / 128 /
      512 / 2048 1.27 / 1.17 / 1.20 / 1.25x, decode C=128 / 1024 / 4096 / 16384 1.72 / 1.35 / 1.46 / 1.91x vs the best
      reference); the user declared the perf goals reached 2026-12-17 08:51.
- [x] G4.16 doc sweep (docs/models/gemma4.md, how-to-port-model-details.md, diaries): 04:45 docs/models/gemma4.md
      written; details doc steps 14-15 (instruction mix, decode clock, same-session A/B), benchmarking.md (pgrep
      self-match), plan status rows. Mac test suite 05:15: pytest 15831 passed (3946 skipped), Catch2 95 / 97 (2 skipped),
      EXIT 0; committed. Final pass 2026-12-17 09:23: docs/models/gemma4.md (subnormal decode, MMA decode attention, final
      table, measured ideas), guide-details + port-details tips, plan status, diary; full Mac test suite green.

## Llama 3 E2E pipeline (L)

**What "explode the references" means (user, revised 2026-12-01)** - (1) lead the fastest references on all three levels independently: kernels, forward pass, E2E pipeline (the leads compound into a faster E2E); (2) have tried really hard to beat ourselves, not only the references, and be close to the hardware ceilings (measured: bandwidth floor for decode, compute peak for prefill). A tie is acceptable only at a proven ceiling (see below).
**MLX REMOVAL (user, 2026-12-03: "remove all these mlx calls"; overrides the perf work until done):** lokinfer kernels
built on vendored / copied MLX code since 0.0.1 -> replaced by lokinfer's own code. Checklist + status per route:
docs/impl-notes/mlx-removal.md.
- [x] own GEMM core (kernels/gpu/lk_mma.h) under every former steel GEMM / conv; MLX attention ports, thin GEMM port,
      lk_steel_mix.h, third_party/mlx_steel deleted; build check
- [x] Mac kernel tests green (8773 passed)
- [x] Mac slow model goldens green, one process per file: llama3 23/23 (fixture fix: the module-scoped 1B pair stayed
      resident under the 24.6 GB 8B q8 basic graph -> class-scoped), q4 8/8, q4km 8/8, q80 8/8, mx 8/8; Qwen3-ASR /
      Kokoro / ResNet / GPT-2 green in the combined run
- [x] (done: green in the v0.0.3 T1 run 2026-12-07, C++ suite + Python kernel / model tests on the phone) iPhone device tests (attn_nax + thin GEMM gone: own tensor attention / own tensor GEMM there): C++ suite on device
      green 2026-12-03 (89 cases, 736482 assertions); Python GEMM / attention kernel tests BLOCKED: since
      16:21 the phone's server accepts TCP but never serves (local server with the same code: handshake 0.07 s; phone
      unlocked, screen on; likely LokiHost suspended behind another app) -> retry every 5 min. 2026-12-04: root cause
      Wi-Fi-only transport (scripts/ios_deploy.sh now refuses localNetwork); phone back on the cable 12:30 (wired) ->
      DEFERRED: user 2026-12-04 "dont use iphone" (phone off-limits; /tmp/lokinfer-phone-disabled set): Mac-only work
- [x] C++ unit tests on the Mac (87 passed, 2 skipped)
- [x] rest of the Mac fast suite: 16 failures = stale model-file options (f16.attn_steel) -> runtime skips unknown
      stored settings; 1B / 8B text packages re-exported (8B had no f16.attn_own); rerun green
- [x] llama.cpp audit (user question): no copied lines; lk_f16o_mm_nt (llama.cpp's names) deleted with f16.mm_nt(_wide)
- [x] other models' speed after the removal (A/B vs pre-removal ebaca42): conv regression found + fixed (masks, incremental
      offsets, Ci%16 aligned twins) -> ResNet / MobileNetV2 / DCGAN at or better than before; GPT-2 / Qwen3-ASR / Kokoro OK
- [x] quantized 8B (8 / 4-bit) prefill regression after the removal (+3.3 % / +2.6 %, cooled balanced A/B): q GEMMs fell
      from the 768- to the 704-thread register class (69 / 70 GPRs); fixed (lkm::Loader::load_rows, branchless 4-bit
      edge rows) -> 68 / 68, quantized tests 1722 passed; + aligned function-constant variant (lk_q_al, index 40:
      no edge code when M % BM == N % BN == 0) -> 64 GPRs / 832 threads; tests 1916 passed; A/B: prefill 512
      8-bit 838.8 vs 849.1 ms, 4-bit 850.3 vs 853.0 (FIXED, ae67ee2)
      - [x] quantized decode: NO regression (warm, under prof-lokinfer power, balanced): 8-bit 22.6 vs 22.6 ms (tie),
            4-bit 13.6 vs 14.8 ms (new faster, +24 % GPU power); the A/B's +2.6 % was the post-prefill clock state
  - Search online first: Apple GPU register / occupancy classes (Apple tech talk 111431, Asahi AGX notes), Metal
    compiler register pressure in tiled GEMMs, llama.cpp mul_mm function-constant specializations (done 2026-12-04)
- [x] quantized 8B forward pass re-check vs MLX + llama.cpp after the MLX removal + llama.cpp harness fix (cooled,
      per-case idle, median; 2026-12-07): 8-bit 8 / 8 #1 -- prefill 16 / 128 / 512 / 2048 x1.21 / 1.07 / 1.06 / 1.23,
      decode C=128 / 1024 / 4096 / 16384 x1.05 / 1.05 / 1.05 / 1.07 (vs the faster reference per cell); 4-bit 8 / 8 #1 --
      prefill x1.13 / 1.09 / 1.04 / 1.18; decode (a single run read -1 % on 3 cells; 3 alternating token-io rounds vs
      MLX, medians) 13.71 / 14.53 / 15.99 / 21.19 vs 14.30 / 14.98 / 16.27 / 21.34 ms = x1.04 / 1.03 / 1.02 / 1.01
  - Search online first: llama.cpp fa-vec split / reduce (mlx-native port notes), Metal per-token dispatch overhead
    (arXiv 2608.08730) (done 2026-12-07)
- [x] Mac 8B margin pass ACCEPTED by the user (2026-12-07: "ok, mac is good for me"): L2 f16 19 / 19, 8-bit 8 / 8, 4-bit
      8 / 8 #1 vs MLX + llama.cpp; L3 12 / 12; own transpose-reduce decode attention default from 2048 keys. Mac closed.
- [x] long-context decode attention at ~61 % of DRAM bandwidth (Mac margin pass; 2026-12-07): 8B decode attention alone
      (32 q / 8 kv heads, hd 128, 8 dependent calls, llama3 mac-gpu rule) 0.302 ms / layer at C=16384 = 222 GB/s vs the
      measured 361 (floor 0.186 ms; ~3.7 ms of the 4-bit 21.2 ms token); C=4096 213 GB/s, C=1024 93 GB/s. Earlier: G = 4
      took the same time as G = 2 -> not bandwidth-bound; key splits / UN / ne4 / nsg sweeps flat. Now: GPU counters
      (prof-lokinfer counters 'attention_gqa llama8b decode pos=16384', new case) -> ALU-bound (ALU limiter 79 %,
      buffer read 33 %): 39 % of the loop's cycles in simd_sum (~14.5 cycles each). Built lk_f16o_attn_decode_tr +
      rkv_tr (shuffle transpose-reduce, one exp2 per lane; f16.attn_decode_tr = N keys threshold): accuracy = plain
      kernel; kernel x0.97 / 1.20 / 1.28 / 1.23 / 1.14 at 1024 / 2176 / 4096 / 8320 / 16384 keys. NEXT: forward-pass
      balanced A/B (8B f16 decode, tr=2048 vs off): C=4096 / 8320 / 16384 x1.008 / 1.009 / 1.012, <= 2176 unchanged ->
      DEFAULT in llama3 mac-gpu (f16.attn_decode_tr = "2048"); 948 attention tests green. iPhone A/B pending
  - Search online first: Flash-Decoding parallelism at long context (arXiv 2610.28223 "the kernel does not expose
    sufficient parallelism"), split-KV on Metal (arXiv 2610.31479), llama.cpp flash_attn_ext_vec (NE / nwg / reduce)
    (done 2026-12-07)
- [x] aligned lk_f16o_gemm variant (function constant 41, f16.gemm_aligned default 1; 2026-12-06, beat ourselves):
      64x64 nt 69 -> 62 GPRs (704 -> 832 threads); in-process A/B prefill GEMMs x1.014-1.039 from 512 rows, neutral
      below; 4925 f16 tests; committed e18fdee. lokinfer forward pass being re-recorded with it
  - Search online first: Apple tech talk 111431 (peak-register allocation before family 9), llama.cpp FC_MUL_MM
    function-constant variants (done: kernel-q8-gemm-gemv.md 2026-12-04)
- [x] Level 2 Mac forward pass at all 19 E2E shapes (ACCEPTED by the user 2026-12-06: "accepteed")
      RE-VERIFYING 2026-12-06 21:30: llama.cpp's rows were measured without the per-case idle the other engines get
      (prefill 256 499 vs 415-425 ms cooled) -> harness fixed (--delay, median), llama.cpp re-recorded: still 19 / 19
      but thin -- prefill 256 x1.01, 512 x1.05, decode C=128 / 1024 / 1536 / 4096 x1.01-1.02 (bandwidth floor for both);
      corrected table shown to the user; widening: steel mid tile default (prefill 256 x1.028 -> ~x1.04 vs llama.cpp)
      + duplicate f16.lm_head_ks removed (4x2 had shadowed 8x1); lokinfer L2 re-recorded: prefill >= x1.04 everywhere;
      short-context decode x1.00-1.03 = at the measured DRAM ceiling (361 GB/s) for lokinfer and llama.cpp (user's
      call); 8B goldens 6 passed; L3 re-recorded with the new defaults: 12 / 12 (2026-12-07). Further levers tried and
      rejected (2026-12-07): decode split rule (forward-pass neutral), double-buffered K loop (x0.885), BK 16 big tile
      (x0.94-0.95), split-K (neutral / negative), bigger tiles (never win), dead epilogues (no register change);
      remaining room = a new GEMM core on the hardware SIMD async copy (MFA's M1 / M2 technique; multi-day, few %):
      PROPOSED to the user, not started; decode at the DRAM ceiling (bench_llama3.py / bench_llama3_baselines.py --record, 8 s idle per
      case): lokinfer recorded 2026-12-04 (preview vs 12-01 baselines: 19 / 19 ahead, decode vs MLX x1.04-1.07);
      MLX recorded 12-04 (AC), llama.cpp 12-06 (AC, caffeinated, no sleep): lokinfer #1 on 19 / 19 vs the fastest
      reference -- prefill x1.07-1.26, decode x1.03-1.08 (vs MLX; llama.cpp x1.10-1.40); awaiting the user's L2 gate
      (two earlier llama.cpp runs invalid: Mac asleep on battery; rows removed)
  - Search online first: mlx-lm vs llama.cpp per-step prefill / decode timing on Apple Silicon (done 2026-12-04:
    MLX leads decode at short-medium context, llama.cpp prefill; per-step GPU timing must be instrumented)
- [x] Level 3 Mac E2E session (6 scenarios x lokinfer / llama.cpp / MLX, 3 rotated rounds x 2 repeats, --record),
      split in two ~25-38 min halves (CLAUDE.md wall-time rule): RECORDED 2026-12-06 -- lokinfer #1 on 12 / 12 (TTFT
      x1.05-1.15, TPOT x1.06-1.07 vs the fastest reference); ACCEPTED by the user 2026-12-06 ("Great, I love it")
  - Search online first: arXiv 2511.05502 (TTFT / inter-token latency in multi-turn chat on Apple Silicon engines),
    arXiv 2601.19139 (vllm-mlx prefix caching distorts TTFT), Rattner's cache-artifact gist (done 2026-12-06)
- [~] Mac 8B "good but could be better" (user, 2026-12-06): a later pass to widen the margins at all three levels
      (thinnest: answer-long TTFT x1.05, decode TPOT x1.06-1.07 at the bandwidth floor, L2 decode C=4096 x1.01); after
      the iPhone 1B levels. Running in parallel (user OK'd): E2E TTFT vs forward pass (answer-long 579 vs 411 ms,
      chat-short 263 vs 208): render / tokenize / first emit < 1 ms; idle gap +7 ms (not it); testing prefill right
      after a 1024-token decode (the documented post-decode power cap)
  - Search online first: MLX / llama.cpp prefill GEMM and attention changes since mlx 0.32.5 / llama.cpp b12845,
    BaseRT (arXiv 2607.00501) decode techniques, Metal 4.1 tensor path on M-series (arXiv 2606.12765)
- [x] iPhone 1B levels 1-3 after the MLX removal (user, 2026-12-06: "do iphone now", "same 3 levels"): BLOCKED --
      iOS build fails at signing (Xcode: "No Accounts"; no provisioning profile for lariaus.lokinfer.testhost; the
      Apple Development identity is still in the keychain) -> the user signs in to Xcode Accounts. UNBLOCKED 12-06
      (signed in + profile trusted): deploy green, device C++ suite 89 cases / 736485 assertions; Python iPhone kernel
      tests 224 passed; L1 iPhone scorecard (35 cases, bench/external/iphone_kernel_race.py vs MLX Swift KernelBench)
      running 2026-12-06 19:20; lokinfer side done; MLX Swift 12 / 35 before the user took the phone: few-row GEMMs
      48-256 rows LOSE 9 / 12 (x0.36-0.66, regression from the deleted thin GEMM) -> fix written (opt-in one-simdgroup
      tensor tiles, f16.tensor_small_max_rows), A/B + remaining 23 MLX cases when the phone is back. PHONE BACK
      2026-12-07 14:40: deploy green (89 cases / 736485 assertions); small-tile A/B (5 arms x 12 cases) running.
      2026-12-07 18:20: single-call races were per-call-overhead bound (race harness +0.1-0.2 ms per call) -> raced as
      dependent chains (chainm, both frameworks). Chains (ms, best lokinfer arm / MLX Swift): attn 48 1.337 / 1.167 (x0.87),
      mlp 48 5.357 / 4.296 (x0.80), attn 128 1.727 / 1.868 (x1.08), mlp 128 6.114 / 6.658 (x1.09), attn 256 2.853 / 3.000
      (x1.05), mlp 256 10.944 / 11.763 (x1.07). Losers: 48 rows only. Profile mlp 48: fused gate|up 73 % of bandwidth, down
      59 % (K = 8192, latency-bound) -> split-K A/B (f16.tensor_splitk) running. iOS launch root cause fixed (cold console
      launch = 10002; warm plain launch first, 7cf9c76).
      2026-12-07 20:00: split-K 2 adopted for the few-row set (mlp 48 / 128 / 256 4.94 / 5.88 / 10.84 ms: 128 / 256 now
      x1.13 / x1.09 vs MLX). 48 rows still lose (attn x0.81, mlp x0.89): tried 32x128 (occupancy), 64-row tiles, tensor
      flavours, split-K on every <= 64-row GEMM, own sliced-K (correct, no gain, KS 4 hang -> opt-in only); now 64-deep
      K steps (f16.tensor_small_k64; float64 check PASS) being raced.
      2026-12-07 20:55 full L1 scorecard vs MLX Swift: 19 / 29 win. LOSERS: chains 48 rows (x0.80 / x0.84), o 1024 (x0.96),
      prefill attention 48@1199 (x0.85), 1024@0 (x0.59), 2048@2048 / 4096 / 6144 (x0.98 / x0.94 / x0.88), decode
      attention 384 / 1280 keys (x0.69 / x0.74; 384 was 0.272 ms yesterday -> re-check running).
      2026-12-07 22:30 RACE PROTOCOL FIXED (time-based warm-up / iterations; cool to nominal per case): most of those
      losers were measurement artifacts; transpose-reduce decode attention iPhone default (decode attention x1.38-1.64).
      OPEN LOSERS (5): 48-row chains attn x0.79 / mlp x0.83; prefill attention 2048 @ 2048 / 4096 / 6144 x0.96 / 0.93 /
      0.88 (own kernel ~26 % heavier per KV block). Racing the unrecorded 12-03 variants 39 / 103 / 71 (cooled).
      2026-12-08 00:10: variants 39 / 103 / 71 no gain; head-major KV + aligned twin -1.2..-3.6 % (still x0.98 / 0.95 /
      0.91 vs MLX). Open: the rest of the per-KV-block cost (no counters on the A20 from the CLI; FA4-style exp2 offload
      is borderline lossy -> needs the user's go).
      USER DECISION 2026-12-08: "Keep pushing, lossless only" -- no FA4 exp2 polynomial, no accepting the 5 losers; Level
      2 waits until all 5 win.
      2026-12-08 04:20 deep attention ROOT CAUSE (own ablation profiler): K loads 31-34 % of the kernel (latency right before
      Q K^T), V 13-15 %, exp2 ~0. Rejected: FA3 pipelined Q K^T (+10 %), K register prefetch (+22-38 %), threadgroup K
      staging (+12 %), spin-wait change, 39 / 103 / 71. Gains: head-major K / V (-2..-3 %), + aligned twin, + vector loads
      (2048 @ 2048 5.642 ms = x0.99 vs MLX); 4096 / 6144 racing. Next if not enough: head-major cache layout in the model.
      2026-12-08 23:30 (user asleep: "never give up", parity on all 5 before Level 2): K / V passed to matmul2d as device
      tensor views (MPP's own load path) -> bit-identical but +1..+7 % slower, rejected. Racing: GEMM weights as device
      views for the 48-row chains (f16.tensor_small_devb) and an own block-uniform attention following MLX nax's loop
      design (f16.attn_tensor_variant blk / blkp: TG-wide causal limit, Q re-read per chunk, diagonal-only masking).
      2026-12-09 01:30 BREAKTHROUGH (round 1, cooled): own thin GEMM (f16.tensor_thin 1-64, ONE matmul2d 32x32x64 per K
      chunk, weights as MPP device views, K split over 2 / 4 simdgroups) chainm mlp:48 4.15-4.17 ms (x1.03 vs MLX Swift
      4.296), attn:48 1.13-1.16 (x1.01-1.03 vs 1.167); own block-uniform attention blkp (lossless, f64 err = v7's)
      2048 @ 2048 5.479 (x1.016 vs 5.564), @ 6144 12.148 (x0.997 vs 12.110). Rejected: swizzle_few, small_devb.
      Queued: same-session MLX Swift confirmation for the chains; big Q K^T op (blkq / blkpq) for attention; 4096.
      2026-12-09 02:40: thin ADOPTED (f16.tensor_thin 2-64, ks 2; same-session MLX Swift confirmation x1.01-1.03 on
      both 48-row chains). Attention, one cooled round (ms, default / blkp sg4 / blkpq sg4 / blkpq sg8 / MLX Swift):
      2048 @ 2048 5.74 / 5.316 / 5.305 / 5.435 / 5.564; @ 4096 9.63 / 8.721 / 8.531 / 8.794 / 9.016; @ 6144 13.75 /
      12.147 / 12.112 / 12.160 / 12.110 -> 6144 a tie, not a win. blkq / blkpq pass the float64 check. Next (racing):
      blkpqv = the softmaxed Q K^T cooperative tensor reused as the float left input of ONE matmul2d(16, 64, 32) for P V
      (Apple WWDC26 session 330 pattern), V as a device view.
  - Search online first (blkpqv): WWDC26 330 Metal tensors attention (is_compatible_as_left_input /
    get_left_input_cooperative_tensor(ct)), mlx-mfa NAX-direct notes (done 2026-12-09)
      2026-12-09 04:30: one big P V op REJECTED in every form (direct reuse: is_compatible_as_left_input is false
      non-relaxed on the A20 -> wrong; threadgroup round trip 28.2 ms; hand-filled half P + V device view 14.1 ms).
      WIN: blkpqf = blkpq + FS (row max on raw scores, scale folded into exp2 via fma, O rescale skipped when no max
      moved): 2048 @ 2048 / 4096 / 6144 5.114-5.116 / 8.369-8.376 / 11.867-11.895 ms vs blkpq 5.31 / 8.53 / 12.05-12.12;
      MLX Swift (earlier sessions today) 5.59-5.60 / 8.73-8.78 / 12.03-12.07. Float64 check = v7's. Next: 64-key
      blocks (b64), then the same-session MLX Swift confirmation and adoption.
  - Search online first (FS / b64): FlashAttention-2 (scale fold, rescale only when the max changes), MLX issue 3826
    (NAX attention query tile 64 rows) (done 2026-12-09)
      2026-12-09 05:40 GATE MET (same session, cooled per case, 3 arms each, ms, lokinfer / MLX Swift): attention
      2048 @ 2048 5.111-5.116 / 5.561-5.596 (x1.09), @ 4096 8.399-8.406 / 8.676-8.781 (x1.03-1.05), @ 6144 11.960-11.968 /
      12.049-12.069 (x1.007-1.009); chains 48 rows (thin) x1.01-1.03. b64 (64-key blocks) 12.90 / 13.12 at 6144: rejected.
      ADOPTED: f16.attn_tensor_variant blkpqf (+ f16.attn_blk_sg 4; hd-128 keeps v7) in models/llama3/runtime_options.json.
      Running: re-record every prefill-attention E2E shape (48 @ 1199, 128 / 256 / 1024 / 2048 @ 0, 2048 @ 2k / 4k / 6k)
      after adoption; then Level 2 (forward pass at every E2E shape).
      2026-12-09 06:30 L1 CLOSED: every prefill-attention E2E shape after adoption vs MLX Swift (cooled, same session, ms):
      48@1199 0.204 / 0.283 (x1.39), 128@0 0.076 / 0.140 (x1.84), 256@0 0.171 / 0.202 (x1.18), 1024@0 0.502 / 0.732 (x1.46),
      2048@0 1.819 / 2.053 (x1.13), 2048@2k 5.130 / 5.637 (x1.10), @4k 8.387 / 8.633 (x1.03), @6k 11.948 / 12.087 (x1.012);
      chains 48 x1.01-1.03; the other kernels (decode attention chains, 128 / 256-row chains, 1024 / 2048-row GEMMs, decode
      chains) unchanged since their recorded wins. -> Level 2 started: forward pass at all 19 E2E shapes (re-record).
- [x] Level 2 iPhone 1B forward pass at every E2E shape (19: prefill 16 / 128 / 256 / 512 / 1024 / 2048, 48@1199,
      2048@2k / 4k / 6k; decode C = 128 / 384 / 1024 / 1280 / 1536 / 2176 / 4096 / 8192 / 8320) vs MLX Swift, Core AI,
      llama.cpp. Last record (2026-12-02, before the MLX removal): behind on 48@1199 x0.89, 2048@6k x0.94, prefill 128 /
      512 x0.99 / x0.98 (Core AI), decode C 128-8192 x0.98 (llama.cpp / MLX Swift). Step 1: re-record lokinfer (running).
  - 2026-12-10 cooled same-session races (ref, lk, lk, ref): prefill 128 lk 33.46-33.49 vs Core AI 35.28 (x1.05; 2 more
    Core AI arms queued, first arm lost to an expired Core AI signing profile -> re-signed) / MLX Swift 39.1-40.5; 48@1199
    lk 26.28-26.43 vs MLX Swift 26.63-26.91 (x1.01-1.02, thin); 2048@6144 563.4 vs 634.0-639.0 (x1.13); 2048@4096
    510.0 vs 577.9-582.5 (x1.13); make-up Core AI prefill 128 arms 34.05 / 33.97. Cooled re-records: 1024 200.19,
    2048@2048 455.51. RECORDED PAGE: 18 / 19 #1; prefill 128 lk 33.4625 vs Core AI's record 33.459 (tie = loser);
    48@1199 x1.006 thin -> next: per-dispatch iPhone profile of prefill 128 (prof-lokinfer --dispatch-times), then
    the fusion / grid levers below
    - profile (prof-lokinfer --dispatch-times, iPhone): GPU idle 0; gate|up 13.39 ms ~9.6 TF/s, down 8.10 + reduce 0.25
      (64x128 split-K 2, ~7.96 TF/s), qkv + o 4.76, LM head 4.69 (bandwidth) -> lever = down GEMM, not fusion
    - in-model A/B prefill 128 (cooled): default 33.10 / 33.18, splitk=0 31.39 (-5 %), splitk 4 33.27, sliced-K 2 / 4
      33.53 / 37.45, sliced-K 2 + K64 38.78, thin to 128 35.25; splitk=0 at 256: 66.92 vs 56.84 (worse) -> adding
      f16.tensor_splitk_min_rows (split K only from N rows; iPhone 129), then re-check every prefill shape + record
    - ADOPTED 2026-12-10: f16.tensor_splitk_min_rows 129 (LokiHost redeployed): prefill 128 32.86 -> 31.02-31.04,
      256 unchanged (57.09); recorded 31.03 (x1.078 vs Core AI). RECORDED PAGE: 19 / 19 #1; thinnest 48@1199 x1.006,
      512 x1.036, 16 x1.040 -> widen 48@1199 next (per-dispatch profile + research first)
    - 48@1199 profile (prof-lokinfer now takes "prefill T@P"): e2e 26.34, GPU idle 0; GEMMs memory-bound 96-100 GB/s
      (thin ks2: plain 8.94, SwiGLU 9.95 ms), LM head 4.66 (113 GB/s), attention 1.36 ms on 2x8 = 16 threadgroups
      (34 GB/s) -> A/B: xpack off (blkpqf) / blk sg 2 / 1 (more threadgroups) running; research agent running
    - ADOPTED 2026-12-10: f16.attn_blk_small 17-128:1 (LokiHost redeployed): 48@1199 26.18-26.26 -> 25.90-25.97,
      16 / 128 neutral; recorded 25.90 (x1.02 vs MLX Swift). Next: thin GEMM K split (ks 4 / 1, sw ks) A/B, then
      48-row tiles without 64-row padding, N = 2048 grid sizing for 7 GPU cores (research: MLX thin_nax, llama.cpp)
    - 2026-12-10: thin K split ks 4 / 1 / mixed: no gain (keep ks 2); f16.tensor_thin_shift (full-tile last block):
      +1.1 %, rejected (opt-in kept). L2 gate: 19 / 19 #1 on the recorded page -> Level 3 next; margin widening of
      48@1199 (x1.02) / 512 (x1.036) / 16 (x1.040) stays open for the later 'could be better' pass
- [x] Level 3 iPhone 1B E2E (6 scenarios x lokinfer / llama.cpp / MLX Swift + Core AI, rotated rounds, --record)
  - Search online first: on-device LLM E2E methodology (thermal, TTFT / TPOT, prefix caching: arXiv 2511.05502,
    2601.19139), MLX Swift / llama.cpp / Core AI changes since 2026-11, iOS GPU ramp / low-power pitfalls (agent running)
  - 2026-12-10 trial: chat-short TTFT 69 ms (record 33.9) = STALE EXPORT: ~/.cache/lokinfer/models/llama-3.2-1b-instruct
    was exported 12-03 and its graphs carry the runtime options of that day (LOAD_PIPELINE runs those, not
    runtime_options.json) -> re-export: 31.4-31.6 ms. Fixed for good: iphone_baselines re-exports before every
    session with lokinfer. Note: the Mac L3 record (12-06) also ran the 12-03 export (Mac options of 12-03-12-06 absent)
  - research (agent, 2026-12-10): llama.cpp b13037+ (#32947 chunked Metal command buffers: decode +3-35 % on Macs;
    #33050 iOS back on it; #33272 tensor-path detection by GPU family) -> llama.cpp baselines b12125 (L2 LlamaAsr) /
    b12845 (L3 LlamaE2E) -> b13039 (old trees kept as llama.cpp-b12125 / llama.cpp-e2e-b12845); MLX Swift 3.33.0 =
    latest release (no drafter); Core AI GPU-preferred (research-core-ai.md). Method checks: nominal start, rotated
    engines, equal OSL, LPM / AC logged: already in the harness
  - unrecorded lokinfer pre-check (all 6, fresh export): chat-short 32.2-32.5 / multiturn-warm 28.6 / answer-long
    58.2-58.4 / balanced 201-202 / prompt-long 406.5-406.8 / prompt-xl 1931-1939 ms TTFT; TPOT 19.6-22.1
  - ORDER: rebuild both llama.cpp apps -> re-record the 19 L2 llama.cpp rows (L2 must stay 19 / 19) -> L3 session
  - 2026-12-07 L2 llama.cpp rows re-recorded on b13039 (cooled 8 s, verify match): no forward-pass gain on the phone
    (decode 23.6-26.6 vs 23.1-26.1 ms, prefill within 1 % except 16 / 128 +10 %); L2 stays 19 / 19 #1 (x1.07 decode
    C=2176 .. x2.08 prefill 2048@6144). Log: lokinfer-baselines results/llama3_1b_llamacpp_iphone_metal_b13039.log.
    Two cold-install launches failed with 10002 'Invalid argument'; a direct launch then worked and the rerun passed.
    -> L3 recorded session started (lokinfer / llama.cpp / MLX Swift, 3 rotated rounds; Core AI rows next)
  - L3 run 1 died after round 1 (MlxE2E + CoreAIE2E profiles expired 12-05: install 0xe8008011); both re-signed
    (valid to 12-13), harness pre-flight now refuses apps expiring within 2 h; session relaunched 00:58
  - 2026-12-07 01:26 L3 RECORDED (session 2026-12-07T00-57-29, 3 rotated rounds, 18 rows): lokinfer #1 on all 6 TTFT
    and all 6 TPOT vs llama.cpp b13039 + MLX Swift. TTFT ms lk / llama.cpp / MLX: chat-short 32.3 / 46.5 / 64.8, answer-long
    58.1 / 81.5 / 98.2, balanced 201.1 / 306.0 / 265.5, prompt-long 406.3 / 647.7 / 488.8, prompt-xl 1932 / 3619 / 2151,
    multiturn-warm 28.7 / 64.3 / 52.6; TPOT 19.65-22.05 vs 23.3-27.5 (x1.17-1.25). Closest: prompt-xl TTFT x1.11 vs MLX.
    Core AI recorded 01:44 (session 2026-12-07T01-26-27): TTFT 56-2659 ms, TPOT 27.2-33.0 (slowest TPOT of the four).
    RECORDED GATE (perf/e2e-results.json, iPhone GPU, Llama 3.2 1B f16, all 4 engines measured 2026-12-07): lokinfer #1 on
    12 / 12 cells (6 TTFT + 6 TPOT); closest TTFT prompt-xl x1.11 vs MLX Swift, closest TPOT x1.19 vs MLX Swift. -> L done
    (Mac accepted by the user 12-06/07; iPhone L1 closed, L2 19 / 19, L3 12 / 12) -> T (full test) next
  - Prefill-128 levers if the margin needs widening (research 2026-12-10: Apple MPP guide postfix fusion + grid vs core
    count, MLX steel_gemm_fused_nax / splitk_nax / thin_nax PRs #4640 #3018 #3422, llama.cpp PR #16769 rope+set_rows,
    FlashNorm arXiv 2407.09577, metalBLAS float_dispatch): RMSNorm folded into the next GEMM (gamma in W, 1/rms per row
    in the epilogue), residual add in the o / down epilogue, RoPE + KV-cache write in the qkv epilogue, grid sized for
    6 GPU cores (split-K for o / down at 128 rows), fewer barriers
  - Search online first: per-dispatch overhead of short prefill chunks on Apple GPUs (llama.cpp ubatch / Metal dispatch
    notes), vllm-mlx prefix cache (arXiv 2601.19139), chunked-prefill cost model (GAUSS, arXiv 2610.37989) (done 2026-12-09)
      Ready: scripts/iphone_small_tile_ab.sh (arms: default / 32x32 / 32x64 / 16x64 + fused SwiGLU, 12 few-row cases;
      refuses while /tmp/lokinfer-phone-disabled exists)
  - Search online first: Metal 4 tensor_ops matmul2d on A19 / A20 (Apple MPP guide, tech talk 111432), Rigel (arXiv
    2606.12765), BaseRT M5 neural accelerators (arXiv 2607.19438) (done 2026-12-06)
- [x] Level 1 Mac scorecard RECORDED: docs/impl-notes/llama3-8b-mac-l1-scorecard.md -- CLOSED by the user 2026-12-04
      ("ok, good enough"; dense prefill head + RoPE tied at the DRAM ceiling, the rest ahead)
- [x] (closed: Mac L1 closed by the user 12-04, Mac accepted 12-06/07) Level 1 Mac after the removal, interleaved GPU time (bench/external/ab_gpu_time.py, ours/MLX): ALL GEMMs ahead:
      qkv 0.71-0.997, o 0.77-0.99, down 0.85-0.99, gate|up 0.90 / 0.962 / 0.963 / 0.967 / 0.960 / 0.958 (48 ... 2048 rows;
      fixed 2026-12-03 by f16.swiglu_il, the loader-interleaved one-accumulator SwiGLU). Attention: short shapes ahead
      (chained; 48@1202 0.77 via f16.attn_own_rows), 2048@0 0.975, 2048@2048 / @4096 / @6144 0.978 / 0.978 / 0.977
      (rep2mh: 16-bit lane offsets, 2026-12-03). Decode (chained, CHAIN=32): attention 1@128 / 1202 / 2048 / 4096 / 8191
      0.693 / 0.755 / 0.957 / 0.944 / 0.903; GEMV qkv 0.919, o 0.877, gate|up 0.986, gate|up+down 0.980 (single-call
      GPU time misleads for these: idle-GPU latency). LM head (both at the DRAM ceiling): dense 0.982-1.016 (lm_head_ks
      8x1); decode head: certified screen 1.70 -> f16.cert_dense (dense + argmax in the op, same token) 1.013-1.016
      (~1.9 ms / token saved). Why the screen lost (prof-lokinfer run --dispatch-times, real 8B head, BOS hidden):
      screen 1.76 ms (~220 GB/s, ceiling ~375), then FALLBACK = rescore of every row (> 256 survivors at top-2 gap
      0.72); 8B goldens' f64 top-2 margins: p25 0.86, p50 2.02 (28 % < 1) -> fallback is common. RoPE + KV write:
      f16.rope_kv_v4 (half4, bit-identical) 193 -> 143 us at 2048 rows = DRAM ceiling (MLX not like for like: 1.37 at
      pos 0 where its cache slice is free, 0.37 at 6144). Still to race: sampling; then record the scorecard page
  - [~] certified head v2 (Mac): STEP DONE 2026-12-04: survivor cap 32768 (f16.cert_k) -> 1.958 ms vs MLX 2.780 (0.704) on a
        hard real token. Screen tries 2026-12-04 (x in tg memory / registers, planar 4+2): no win, reverted. Next try only
        after reading MLX quantized.metal qmv_fast -- READ 2026-12-04: 4 rows per simdgroup, lanes sweep contiguous K, x in
        registers across the rows, one simd_sum per row at the end, and qdot multiplies MASKED weight bits by x pre-scaled
        by powers of two (no shifts; the code offset folded via sum(x)): ~2 ALU ops per value vs our ~5-6. Before a 4th
        try: GPU counters of lk_f16o_cert_screen (ALU vs memory limiter) to confirm it is compute-bound. Original item: screen + rescore only the
        candidate rows (any count, compacted) instead of all rows
    Search online first: speculative / bounded top-k in quantized LM heads (e.g. "low-precision screening exact
    rescoring vocabulary"), FlashInfer top-k / sampling kernels, MLX argpartition, Metal stream compaction
    Research done 2026-12-04: no public exact low-bit screen with a measured speedup (pypi certhead 0.52x dense on MLX);
    compaction = simdgroup ballot + one atomic per simdgroup (GPUOpen mbcnt); llama.cpp kernel_mul_mv_q6_K_f32 stores 6
    bits as a 4-bit + a 2-bit plane (mask / shift unpack per byte, activations in registers across nr0 rows) -- our
    screen unpacks a continuous 6-bit stream (cross-word shifts per value). Measured groundwork: ~8k survivors on a hard
    token (cap 256 too small), screen 1.76 ms (generic D path). Plan: (1) planar 4+2 screening codes for the f16 head
    (fold-time repack, same bound) + a Q6_K-style screen GEMV at the DRAM ceiling (~1.1 ms); (2) select with compaction
    (any count up to a large cap); (3) rescore of the compacted list over many threadgroups. Target ~1.3 ms vs MLX 2.78.
- [x] (closed: superseded by the Mac levels the user accepted 12-06/07) re-measure vs MLX (in-process A/B, bench/external/ab_vs_mlx_{gemm,attention}.py) and report; fix every regression
  - Search online first: Apple GPU simdgroup_matrix GEMM tiling (llama.cpp ggml-metal mul_mm, philipturner/metal-benchmarks,
    ThunderMittens tk-mlx), Metal 4 tensor_ops matmul2d few-row GEMMs (WWDC25 "Combine Metal 4 machine learning and graphics")

**NEVER SKIP AHEAD (user, 2026-12-01, asked many times):** Level 1 kernels at every E2E shape must win before the Level 2 forward pass starts, Level 2 before Level 3 E2E -- no "quick" E2E record with losers open; every step begins with its own online research pass; status updates go level by level with the open losers.
**Every shape, every state (user, 2026-12-01: "update the doc to mention that explicitly, that it's every shape"):** the kernel and forward-pass scorecards must cover EVERY op shape that ANY E2E scenario executes on that device -- derived from the scenarios, never hand-picked; measured the standard way (warm, steady state, idle GPU; user, 2026-12-01: kernel benches in a post-decode state are "terrible, no one does that"). Per scenario: every prefill chunk (its row count AND its cached-key position: prompt-xl = chunks at keys 0 / 2k / 4k / 6k; multiturn-warm = the new tokens over the cached prefix), every decode position up to isl + osl, every op of the layer (qkv, attention, o, gate|up + SwiGLU, down, norms, LM head, sampling) and each engine's own chunking for the reference side. A level is "led" only when every case on that list wins; a lead on a subset says nothing about E2E (2026-12-01: kernels + forward pass "all ahead" from an idle GPU and 2k-token prefills only, while the Mac long prompts tied after a decode and iPhone prompt-xl led by only x1.05 -- long-context prefill attention and the post-decode state were never raced).
**Slow E2E cell -> its shapes at kernel level first (user, 2026-12-01: "as soon as you see a slow E2E, test those shapes at kernel level and optimize them first"):** a tie or thin lead on an E2E cell is answered by racing that scenario's op shapes at kernel level against the reference and optimizing the losers there, then the forward pass at those shapes, then re-recording E2E -- never by E2E-level experiments first.
Earlier wording (2026-11-30, superseded by the above): **What "explode the references" means (user, 2026-11-30)** - a port beats the fastest reference frameworks at all three levels, each by its own margin, so the wins compound into a much larger overall lead:
1. kernel level: every kernel beats the references' kernels at every shape the scenarios use (prefill rows, KV lengths, decode), measured sustained (under the device's power cap), not only on a cool first run;
2. forward-pass level: the whole forward pass (prefill chunk, decode step) beats the references' forward pass at every shape of the scenarios;
3. E2E pipeline level: the recorded E2E scenarios beat the references' pipelines on every scenario (TTFT and TPOT).
Winning (3) alone is possible without (1) and (2), but is not the goal: a win on each level is required. A tie at any level is not done; the recorded result pages decide.
**Work the levels in order (user, 2026-12-01: "kernels first to finish, then forward pass, then E2E; do things in order to go faster"):** finish the kernel scorecard (every kernel ahead at every scenario shape), then the forward-pass scorecard, then the E2E scorecard. E2E sessions are long and noisy; a kernel or forward-pass loss shows up there anyway and is far cheaper to find and fix at its own level. Re-record E2E only once levels 1 and 2 are won.
**A tie is acceptable only at a proven hardware ceiling (user, 2026-12-01):** when a kernel is bound by a hardware limit that the references hit too (e.g. Llama 8B decode gate|up / down GEMVs: every engine streams f16 weights at ~338 GB/s vs a ~357 GB/s pure-read ceiling on the M2 Max), a tie at that level is accepted, but only when it is proven: the limit measured directly (a pure read / pure FMA kernel), the references measured at the same limit, and the best attempts (several structurally different kernels, fusions) giving no improvement beyond ~1 % (which could be noise). Otherwise a tie is not done.
 (user, 2026-11-29; NOW, in the `next` worktree; method docs/how-to-port-transformer-model.txt + -details.md; plan docs/impl-notes/llama3-e2e-plan.md)

Goal (user, both): "optimize the hell out of this model and completely explode the fastest reference frameworks, and
surpass yourself" (E2E: TTFT + TPOT on the fixed scenarios + the multi-turn one). L1 = Llama-3.1-8B-Instruct f16 on the
Mac GPU; L2 = Llama-3.2-1B-Instruct f16 on the iPhone GPU (whole pipeline on the phone). The full test + commit process restarts on next after L is
complete (T on main dropped 2026-12-06).

- [x] L0 (2026-11-29: plan docs/impl-notes/llama3-e2e-plan.md; 5 research passes in scratchpad, findings merged into the
  details doc) Plan: guide + details doc read, research pass per section, plan doc, todo items
  - Search online first: llama.cpp server / common chat, mlx-lm generate / prompt cache, vLLM detokenizer / stop
    handling, Apple on-device LLM runners (MLX Swift LM, llama.cpp iOS, ExecuTorch, Core AI), tiktoken / rust-gems bpe
- [x] L1 (2026-11-29: tests/data/text/llama3/*.json; greedy goldens reuse the forward-pass .npz with their pinned dates)
  Reference artifacts: pinned revisions, models/llama3/pipeline_reference.py, tokenizer / template / greedy
  goldens (1B + 8B, fixed date)
  - Search online first: HF apply_chat_template + generate greedy (transformers 5.20 source), llama.cpp
    convert_hf_to_gguf_update.py CHK_TXT, vLLM tests/tokenizers_, mlx-lm tests/test_tokenizers.py
- [x] L2 (2026-11-29: tokenizer 0 mismatches vs HF; C++ Jinja engine byte-identical to transformers on 10 families;
  chat-mode ids = HF sanitize_control_tokens; pipeline + lokinfer-decode 1B + 8B; all O1 tests green) Vertical slice on
  the Mac (1B, then 8B): text tokenizer (Llama 3 scheme, ignore_merges, added-token union,
  O(n log n) merge), Jinja subset, model-folder export, pipeline + greedy loop + streaming + stop ids, lokinfer-decode
  - Search online first: llama.cpp src/unicode.cpp unicode_regex_split_custom_llama3 + llama-vocab.cpp
    (ignore_merges), tiktoken src/lib.rs byte_pair_merge, HF tokenizers bpe model.rs, llama.cpp common/jinja,
    @huggingface/jinja, swift-jinja, mlx-lm generate_step / stream_generate
- [x] L3 (2026-11-29: sampler (llama.cpp / HF unit tables, chi-square, seeds), stop strings, interrupt, multi-turn
  LCP, lokinfer-chat, pipelined == sync, warm == cold, logits-path == GPU greedy, O5 teacher-forced KL gate (~4x below
  torch f16 vs f64), injected fault (O1 diverges at token 12, KL x3000): done; tiny model not needed)
  Correctness breadth: sampler set + chi-square, stop strings, interrupt, multi-turn LCP, lokinfer-chat,
  equivalent-path / self-consistency / teacher-forced gates, tiny model
  - Search online first: llama.cpp tests/test-sampling.cpp, HF test_logits_process.py, vLLM sampler tests +
    check_stop_strings, SGLang kl_test_utils.py, llama.cpp perplexity --kl-divergence
- [x] L4 (2026-11-29: LOAD_PIPELINE / GENERATE / FREE_PIPELINE work on the phone; tests/models/test_llama3_e2e.py
  --device=iphone: 9 passed in 15 s (every 1B golden, equivalences, chat mode); CANCEL (watcher thread, disconnect
  cancels) passes locally + through lokinfer-serve; 2026-11-30: on-device CANCEL passed after the redeploy) iPhone on-device pipeline: LOAD_PIPELINE / GENERATE / CANCEL / RESULT in LokiHost, C++ text suite + E2E
  goldens on the phone
  - Search online first: MLX Swift LLMEval / llama.swiftui / ExecuTorch iOS LLaMA demo (on-device loops), iOS
    os_proc_available_memory + jetsam limits for LLM apps
- [x] L5 (2026-11-29: registry, e2e_options.json, precedence + warnings, bench constraints, hash; lokinfer-decode and
  lokinfer-chat on the same resolver) Configuration: knob registry, models/llama3/e2e_options.json, precedence + override warning, config hash
  - Search online first: llama.cpp common/arg.cpp (env < CLI), vLLM generation-config handling, mlx-lm defaults
- [x] L6 (2026-11-29: scenarios, harness, dashboard page perf/e2e.html, workers for llama.cpp (Mac + iPhone app),
  MLX (Mac), MLX Swift (iPhone app), Core AI (Mac 1B + iPhone app; the 8B cannot fit Core AI's specialization on 32 GB);
  identical f16 weights verified per engine; iPhone quick session: lokinfer ahead in every cell; Core AI iPhone rows
  recorded 2026-11-30 (behind lokinfer everywhere: prompt-xl TTFT 4014 vs ~2050 ms, TPOT 27-33 vs ~20 ms); run.py
  --lk-settings fixed (was never applied); left: recorded 8B Mac session (running 2026-11-30 00:00), recorded iPhone
  session (after the variant-7 redeploy; the first one died at round 2 on a CoreDevice name failure, now retried))
  Benchmarking: scenarios with stored prompts, adapters (lokinfer, llama.cpp F16, MLX / MLX Swift fp16, Core
  AI f16), E2E dashboard page perf/e2e.html
  - Search online first: vLLM benchmarks/serve.py timing, AIPerf metric definitions, MLPerf Client ISL/OSL, mlx_lm
    benchmark.py, llama.cpp examples/simple + chat API, coreai-models InferenceEngine
  - [x] L6.1 scenarios + stored prompts + run.py harness (rounds, rotation, assertions, raw records)
  - [x] L6.2 baseline workers with identical f16 weights: llama.cpp (Mac + iPhone), MLX (Mac), MLX Swift (iPhone), Core AI (iPhone + Mac 1B)
  - [x] L6.3 quick sessions (iPhone 3 engines; 8B Mac lokinfer vs MLX): lokinfer ahead everywhere
  - [x] L6.4 Core AI iPhone rows recorded (2026-11-30)
  - [x] L6.5 recorded 8B Mac session (2026-11-30 00:41, 18 rows): TTFT first everywhere; TPOT behind MLX on 4 / 6 (L8.8)
  - [x] L6.7 re-recorded 8B Mac session with ks8x2 (15:20): TPOT ahead of MLX 4 / 6; TTFT behind on 4 / 6 (round-2 heat) -> L8.10
  - [x] L6.6 recorded 1B iPhone session (2026-11-30 01:21, 18 rows): lokinfer #1 in 6 / 6 scenarios on TTFT and TPOT
- [x] L7 (closed 2026-11-30; 2026-11-29: candidate list + sources in the plan doc; fused hd64 / hd128 decode attention kept (Mac -4.8 %
  TPOT, bit-exact); prefill_kv graph (no LM head on non-final chunks) done; steel swizzle A/B void (harness bug),
  redo queued after the recorded 8B session) Easy wins: component benches (tokenizer, sampler, detok) vs the libraries; pipelining, in-graph first-token
  argmax, prefill chunk, KV prealloc, keep-alive across pauses
  - Search online first: mlx-lm async_eval loop, SGLang overlap scheduler, llama.cpp graph reuse, Metal
    MTLSharedEvent latency, tiktoken / bpe crate benchmarks
  - [x] L7.1 fused RoPE + KV-write decode attention hd128 + hd64 (kept, bit-exact)
  - [x] L7.2 prefill_kv graph: no LM head on non-final prefill chunks
  - [x] L7.3 iPhone decode-loop levers re-A/B: no gain (spin0 / ec0 = base, ec2 +2 %), defaults kept
  - [x] L7.4 8B steel swizzle re-A/B: no gain on the throttled Mac, stays opt-in (cool-Mac retest optional)
  - [x] L7.5 8B prefill: per-op / 128x64 GEMM tiles (candidate 3): measured, +3.7 % at 2k, rejected (L8.10)
  - [x] L7.6 8B prefill: one-loop SwiGLU (candidate 4): -2 % at 1k / neutral at 2k, opt-in (L8.10)
  - [x] L7.7 GPU argmax for token 0 (candidate 9): not done, < 1 ms of TTFT (a 0.5 MB readback + vDSP argmax); dropped
- [x] L8 -- COMPLETE: iPhone 1B E2E APPROVED by the user 2026-12-07 ("iphone 1B end to end approved complete");
  Mac 8B accepted by the user 2026-12-06/07 ("ok, mac is good for me"). History: MAC 8B NOT COMPLETE (user, 2026-12-03: "mac 8b is not complete"). Its recorded wins run on MLX-derived
  kernels (vendored steel GEMM, steel attention), which the user's 2026-12-01 rule forbids ("you won't be able to use an
  MLX kernel"): our own kernels must replace them AND still beat the references at all 3 levels. Current own state:
  GEMM set = steel parity at the forward pass (plain 64x64 1-4 % behind), attention v1 6-8 % behind steel.
  History: 2026-12-01 user "mark it as complete" on these numbers (before the no-MLX rule took effect); recorded: kernels
  ahead at every E2E shape, forward pass 19 / 19 x1.03-1.28, E2E session 8 12 / 12 TTFT geomean x1.085 / TPOT x1.057,
  prefill GEMMs at the measured ceiling). iPhone 1B in progress (L8.20 + every-shape scorecards).
  (REOPENED 2026-11-30 17:40 (user): the recorded Mac 8B card is not #1 everywhere by a clear margin (tied is NOT enough): TTFT #1 on 2 / 6,
  TPOT 4 / 6; closing on separate power traces was wrong. Earlier: closed 2026-11-30 17:00: see docs/impl-notes/llama3-e2e-plan.md "Closing". Earlier status 2026-11-30 00:30. Done: (a) Mac small-T extend attention: rows for T <= 8 + key-split flash for T <= 64
  on caches >= 32 T + 1024 keys, Mac default; op -40..-84 % on 4k-8k caches; warm turn at pos 4000 TTFT 1B -12..-33 %,
  8B -19..-34 %. (b) iPhone tensor attention variant 7 (pointer advance + lazy rescale + folded scale), default: op
  -5..-12 % per prefill chunk, in-model prompt-xl TTFT -2.6 % (2112 -> 2056 ms), 120 device tests. (c) iPhone small-T
  paths measured slower (tensor kernel already fast): off on iOS. (d) Roofline: iPhone prefill GEMMs at ~9-9.4 TF/s =
  the ~1.5 TF/s-per-core peak. (e) Harness: run.py --lk-settings fixed (earlier swizzle + decode-loop A/Bs void),
  CoreDevice name-failure retry, daemons resumed on SIGTERM. Running: iPhone decode-loop re-A/B; recorded 8B Mac
  session; then 8B swizzle re-A/B, LokiHost redeploy, recorded iPhone session. Ahead of every reference in every
  cell so far (quick sessions + Core AI rows)) Beat every reference on every scenario, then keep beating ourselves (TTFT + TPOT; 8B Mac, 1B iPhone)
  - Search online first: per experiment (each gets its own targeted search: flash-decoding on Metal, prefill GEMM
    efficiency on M2 Max / A19, MLX sdpa_vector, llama.cpp Metal FA kernels, Core AI internals)
  - [x] L8.1 iPhone prefill-attention research (agent) + roofline check (GEMMs at the tensor peak)
  - [x] L8.2 iPhone tensor attention variant 7: default (prompt-xl TTFT -2.6 %)
  - [x] L8.3 Mac small-T extend attention: rows + key-split flash, default (warm TTFT 8B -19..-34 %)
  - [x] L8.4 iPhone small-T paths measured: rejected (tensor kernel already fast)
  - [x] L8.5 harness fixes: --lk-settings applied, CoreDevice name retry, daemons resumed on SIGTERM
  - [x] L8.6 LokiHost redeployed with the variant-7 default (2026-11-30 00:50)
  - [x] L8.8 Mac decode GPU clock (DVFS): lokinfer TPOT degrades more than MLX on a hot Mac (recorded round 2: 70 vs
    61-66 ms; MLX edges prompt-xl / multiturn-warm TPOT). Measure clocks under prof-lokinfer power (queued), then try
    pipeline depth 2, gpu.encode_qos, keepalive
    - Search online first: Apple forums 768160 (clock heuristic "is a command buffer saturating"), NeurIPS 2026 "The
      Gap Is the Loop" (decode GPU idle ~6 % / CPU downclock), mlx-lm async_eval loop
  - [x] L8.9 Mac 8B decode GEMV shape: ks8x2 made the Mac default (2026-11-30: ties ks8x1 cool at -6 % W, -7..-15 %
    warm); 8x4 / 16x4 only win heavily throttled
    - Search online first: MLX gemv.h (4 rows / simdgroup, x in registers), llama.cpp kernel_mul_mv_f16_f32_4 (rows per
      simdgroup, nsg), decode-energy research report
  - [x] L8.10 (closed: moved to Open / deferred X-L1) Mac long-prompt prefill (1k-8k tokens): tied with MLX cool and hot (power traces 2026-11-30; the
    session's losses were order / spread); tile threshold, one-loop SwiGLU, 128x64 tiles, chunk size, attention settings: no lead (1-2k at the GEMM
    roof); attention = 19 % of 8k prefill (3.0 s, 4.5-6.2 TF/s): K4 kernel worth ~5-6 % on >= 4k prompts. Earlier: behind MLX in the re-recorded session (heat: ± 0.4-1.5 s spreads); research done (docs/impl-notes/llama3-mac-long-prefill-research.md: kernels at ~86 % of the clock's peak,
    power-limited, energy per FLOP decides); power trace + tile A/Bs running; was: research agent (achieved TF/s vs peak, GEMM tiles at 1-2k rows, chunk size,
    8k attention, energy per prefill token), then setting A/Bs, then kernel work
    - Search online first: MLX steel GEMM tile selection + steel_attention, llama.cpp kernel_mul_mm / flash_attn_ext
      tiles on M1/M2, metal-flash-attention TFLOPS on M1/M2 Max, Apple Silicon LLM prefill benchmarks 2025-2026
  - [x] L8.7 (closed: moved to Open / deferred X-L1)
  - [~] L8.15 Scorecard 1, KERNELS (sustained under the power cap, every scenario shape), lokinfer vs MLX / llama.cpp:
    Mac 8B prefill GEMMs at 1024 / 2048 rows: lokinfer ahead 3-11 % on all 8 (qkv, o, gate|up, down; 2026-11-30 race);
    to do: attention at every scenario KV length (prefill chunks, decode), decode GEMVs, iPhone 1B shapes
    - decode GEMVs (M = 1, cold weights, 8 s, ~1390 MHz): qkv LOSE 7 %, gate|up LOSE 2 %, lm_head LOSE 1 %, o win 6 %,
      down win 2 %; lokinfer +9-29 % GPU W everywhere (ks8x2 = 1 K iteration per lane at K = 4096) -> MLX-like looped
      GEMV (rows per simdgroup, loop over K, no threadgroup reduction) next
      - [x] MLP decode GEMV tie ACCEPTED (user, 2026-12-01; proven ceiling: ~338 vs 357 GB/s read, 6 structures within
        0.5 %, fusion bound <= 0.6 %)
      - [x] dependent-chain scorecard (2026-12-01; the independent batch was biased by MLX's concurrent encoders):
        attn-side chain WIN 6 %, MLP chain TIE at the ~338 GB/s bandwidth ceiling; decode attention WIN at every length
        (16k: 0.24 vs 0.74-0.82 ms). MLP tie -> needs fewer bytes / token (lossless w12 packing: asking the user)
      - [~] root cause (counters + native code): ONE K step per thread at K = 4096 (~4 instr / MAC), 35-106 GPRs vs MLX
        24 -> V = 8 K step (`ks..v8`): ks4x4v8 -13..-15 % J per GEMV, +1-3 % time; hot forward-pass A/B a tie (+-3 %
        noise); sustained decode 42.2 ms at 0.545 J/token vs ks8x2 0.60 (MLX 0.51); slow 8B golden 10 / 10 -> Mac
        Llama default ks4x4v8 (energy gap to MLX: 20 % -> ~7 %)
  - [x] L8.15b prefill attention vs MLX (kernel scorecard): MLX steel_attention was 7-30 % ahead -> ported (f16.attn_steel,
    compile-time aligned kernels) + _sl (separate V buffer, lazy rescale): ahead of MLX on every shape (-16 / -8 / -5 %
    at T 1024 / pos 0 / 2048, level-to-ahead at 4096 / 6144); Mac default bk16_h0_sl
    - Search online first: done 2026-11-30 (MLX steel_attention.h / sdpa dispatch, llama.cpp fa kernels; impl notes
      llama3-mac-long-prefill-research.md); next: beat MLX at 6144 (K/V double-buffer, lazy rescale, exp2 folding)
  - [~] L8.18 iPhone 1B card is "? unresolved" on every scenario (user, 2026-12-01): Core AI rows are single-round, and
    lokinfer / llama.cpp long-prompt TTFT spreads are 25-51 % (2 rounds, the phone heats between them) -> re-record:
    iphone_baselines lokinfer,llamacpp,mlx-swift --rounds 3 --repeats 1 --record + coreai_iphone --rounds 3 --repeats 1
    --record. 2026-12-01 02:45: first attempt ABORTED (failed launches replayed stale result files: harness fixed);
    re-record 2 running
  - [x] L8.15c decode attention at 16k keys (forward pass decode C=16384 57.1 vs MLX 55.1 ms): race T = 1 at 8k-16k keys
    vs MLX sdpa_vector_2pass; GQA K/V sharing across the 4 q heads, split count per key length
    - Search online first: MLX sdpa_vector.h 2-pass (threadgroup (32, gqa), 64 blocks, TK 4 prefetch), llama.cpp
      kernel_flash_attn_ext_vec (nwg / nsg / C), long-context decode comparisons on M-series (research agent running)
  - [~] L8.21 every-E2E-shape scorecards (user, 2026-12-01): kernels at every scenario shape (standard warm-up), then
    forward pass at every shape (new prefill T@P case), then E2E. Mac kernels: 17 / 20 GEMMs won; gate|up / down 1024
    lost -> f16.steel_big_min_rows 1536 -> 256 (now ahead 6-14 %); attention cooled + alternating: 2048 @ 4096 21.5 vs
    22.6, @ 6144 30.1 vs 31.5 ms (WIN; the earlier 'loss' was heat) -> Mac kernels lead at every E2E shape; forward pass
    at every E2E shape recorded 08:30: 19 / 19 (x1.03-1.28); E2E session 8 recorded 09:12: 12 / 12 (TTFT geomean x1.085,
    balanced x0.99 -> x1.09; thin: prompt-long x1.04 / prompt-xl x1.03 within MLX's spread, answer-long x1.02; TPOT
    x1.05-1.07). Pipeline gaps ~0 (prompt-xl 117 CBs, 13-29 ms) -> prefill GEMM speed (55-68 % of peak) is the lever:
    tile autotune: 64x64x32 2x2 stays best; GEMM ceiling PROVEN (direct-load GEMM -16 %, Apple MPS = steel within
    +-3 %, MLX steel = ours: all ~9.0-9.4 TF/s) -> long-prompt margins come from attention + fusion; attention research
    running (MFA forward on M1/M2, hd 128). iPhone: same after the phone is back
    - Search online first: MLX steel GEMM tile selection per M (matmul.cpp), llama.cpp mul_mm tiles at 256-1024 rows
  - [~] L8.22 iPhone every-shape scorecards (2026-12-01): kernels 25 / 35 vs MLX Swift (1 round; losers re-racing), forward
    pass 18 / 19 vs all three references (loses prefill 48 @ 1199 x0.945: multiturn-warm); fix the losers at kernel
    level, then forward pass, then E2E
    - decode attention: WINS at every E2E position with 64-call chains (384 keys x1.37 ... 8320 x1.04); the x0.73 was an
      8-call artifact. Interleaved 3-round race (15:27): losers gemm qkv 2048 x0.96 (not the tile), attention 2048 @ 2048 /
      4096 x0.98 / x0.98, gemm down 1024 x0.985; @ 6144 tie; MLP decode chain now a WIN (x1.01)
      Search online first: Apple MPP programming guide "Threadgroup Walk Order" (Morton on M5), MLX swizzle TODO,
      llama.cpp #20962 tensor GEMM; next: qkv f16.tensor_swizzle sweep, then Morton walk order
      - 2026-12-01 evening: swizzle 0-3 no effect (walk order not the lever); MLX's own GEMM compiled into lokinfer at our
        tile AND at MLX's 128x128x512 tile = lokinfer's speed (2.85-2.97 ms); GPU busy 2.59 < MLX's whole call 2.75;
        per-call overhead lokinfer 0.34 vs classic queue (MLX) 0.32 ms (phone launch probe). The remaining ~3 % is a
        process-level effect, not kernel code. Same for attention 2048@2048 (MLX's attention_nax port in lokinfer 5.74
        vs MLX Swift 5.47). ROOT CAUSE (2026-12-01 evening): gpu.wait_spin_ms -- GPU busy identical (2.59-2.60 ms) at spin 2 / 10,
        but a blocking wait lets the core idle down: launch 0.24 -> 0.09 ms, wake 0.12 -> 0.03; qkv 2.96 -> 2.72 ms (MLX
        2.70-2.80). USER DECISION NEEDED: raise the spin (costs a busy core during GPU waits; 2 ms = the user's
        2026-11-18 decision). CORRECTION (evening): chained (gemmc, overhead amortized on both sides) MLX still runs
        qkv ~6 % faster on the GPU (2.54 vs 2.69 ms per GEMM); buffer allocation, the queue type (classic queue is
        slower: 2.72-2.76), app config and kernel code ruled out; a "process effect" was a probe artifact (heat): the
        same GEMM is 2.58 ms in both apps. Chained re-race (cool-downs, swapped order): x0.94-0.95 from scratch-buffer false
        dependencies (independent ops cannot overlap; a real forward pass is a dependent chain) -- kernels equal. Only
        the single-call launch / wake cost remains: the wait-spin decision (user)
      - 2026-12-02: user "do your best" -> iphone-gpu gpu.wait_spin_ms 10 + gpu.wait_spin_long 0 (no spin for waits
        predicted longer than the window). Re-race: down 1024 / attn @ 2048 / @ 4096 now WIN, qkv tie, @ 6144 lost in a
        sustained run before wait_spin_long. FINAL cooled race: qkv / down WIN, attn @ 2048 tie, @ 4096 / @ 6144 within
        the run-to-run spread (no confirmed loser) -> Level 1 iPhone CLOSED (my call); Level 2 next
      - 2026-12-03: Level 1 iPhone is NOT closed: (a) "closed" was my call, attention @ 4096 / @ 6144 only within spread;
        (b) long-chunk attention calls vendored MLX attn_nax (forbidden) -> own tensor-op long attention needed, beating
        MLX Swift at every E2E position (research agent running). Level 2 work waits for it.
      - Level 2 re-record (12-02): 11 / 19 -- regression from wait_spin_long blocking long waits at once (decode x0.98,
        prefill 48 @ 1199 x0.89); fixed (long waits spin 2 ms); forward A/B spin 2 vs fixed default running, then a
        clean re-record. The phone was disconnected 02:40-11:15 (the A/B hung; iphone_wait_nominal now has a deadline)
      - 2026-12-02 17:07: A/B done (2 rounds): fixed default = old 2 ms spin on every case (48 @ 1199 27.68 / 27.69 vs
        27.51 / 28.03) -> regression fixed; clean re-record of all 19 shapes next (after the 48-row tile try)
      - short attention shapes (chained attnpc case, both tools): 128 @ 0 and 256 @ 0 WIN, 48 @ 1199 tie (+-2 %);
        own 4-head-packed attention now the iphone-gpu default for chunks <= 128 rows (f16.attn_xpack_max_t 128)
    - prefill 48 @ 1199 (fwd x0.945): same thin structure as MLX Swift; tried 48-row few-row MMA (41 ms) and staged-activation
      fr2 (56 ms) vs 27.5: both slower, opt-in off; open
      - research 12-02 (MLX thin_nax 32x32 ks4 with an overlapping 2nd m tile = B read twice; llama.cpp pads to 128):
        trying one 48-row block per simdgroup (thin 48x32 / 48x64: weights read once) -- kernel tests on the phone
        682 tests green; A/B r1: default 29.71, 48x32_ks4 27.14, ks2 27.93, 48x64_ks1 35.46 ms (MLX Swift 26.43)
      - fused thin SwiGLU GEMM (gate + up per simdgroup, SwiGLU epilogue: no float gate|up round trip): 310 tests green;
        32x32_ks4 26.45 / 27.10 vs split 28.22 / 28.77 (-6 %; MLX Swift 26.43); 48x32 fused slower (registers);
        K-split A/B running
        Search online first: done (cuDNN gemm_swiglu / swiglu_fp4_decode, llama.cpp #29948 #26779, arXiv 2602.11808)
        Search online first: done (mlx steel_gemm_thin_nax.h, PRs #4654 #4961; llama.cpp #27441 #29743 #29869)
    - [x] multiturn TPOT 388 / 4.97 / 119 / 2582 ms = the user using the phone (not a kernel bug); nsg 8 kept
    - E2E re-record 6 running (nax prefill attention: prompt-xl 2047 -> 1936 ms in the stopped run 5)
    - Search online first: MLX Swift steel GEMM / sdpa_vector for small M and short keys; llama.cpp mul_mv_ext small batch
  - [ ] L8.24 MLX provenance audit (2026-12-03, docs/impl-notes/mlx-provenance-audit.md): MLX-derived defaults = Mac steel
    GEMM + steel attention (vendored), iPhone attn_nax (vendored), Kokoro steel_conv, 8-bit steel GEMMs. Own rewrites of
    MLX designs (iPhone tensor GEMMs, thin GEMM) are ALLOWED (user 2026-12-03: "inspiration ok, no calling MLX kernels").
    NO Llama item is complete while any of these is a default on its path. No MLX code runs in lokinfer, not even in
    experiments (user, 2026-12-03).
    Search online first: llama.cpp ggml-metal mul_mm / flash_attn_ext (non-MLX designs), Apple MPP tensor_ops docs, MFA
  - [ ] L8.23 own kernels replacing every MLX-derived default, each FASTER than the MLX one (user, 2026-12-01: "you won't be
    able to use an MLX kernel ... replicate or even improve on it ... do better than it"; MLX code = experiments only):
    Mac f16_fused steel GEMM (lk_steel_mix.h), Mac f16_attn_steel, iPhone f16_attn_nax, kokoro_lc steel conv,
    gemm.metal / gemm_steel.metal; vendored third_party/mlx_steel then only for opt-in A/B
    - Mac plain GEMM: own lk_f16g_gemm_nt (f16_gemm_own.metal, opt-in f16.gemm_own) = steel parity (in-process A/B qkv /
      down / o 2048: 0.993 / 1.004 / 1.015 time, bit-identical); own SwiGLU gate|up 1.009 (bit-identical); next: a clear
      margin over steel: DONE per op (own 32x32 plain 0.87-0.99, one-loop SwiGLU 0.97-0.98, bit-identical); 8B forward-pass
      A/B running, then default on mac-gpu
    - Mac own GEMM forward A/B #2 (own 64x64 + one-loop SwiGLU): parity (wins <= 512 rows, ~1 % behind at 1024-2048)
    - Mac own attention lk_f16g_attn_gqa (GQA-packed), fair in-process A/B: sg8 4-9 % behind steel at 128-2048 rows,
      sg4 -12 % at 48@1202 (wins), 3-5 % behind at 128 / 256; P V = ~46 % of the time; native code: dependent MMA chains
      (2 accumulator sets helped a little). Next: P V restructure, then a per-shape own rule
    Search online first: Apple MPP programming guide (GEMM tile / walk order / K-loop sync), llama.cpp ggml-metal mul_mm +
    tensor-API PR #20962, metal-flash-attention (philipturner), MLX steel source only as the reference to beat
    - Mac attention research 12-02 (steel / MFA / llama.cpp source): next tries = 4 sg x 32 rows (8 pos x 4 heads) at <= 15 KB
      tg memory (2 TGs/core), fp32 PV with P in registers, shared K/V buffer + V load before softmax (diary entry)
      - 12-02: SKV (shared K/V buffer), QTG (Q in tg memory, +2 O / 4 S sets), SGB (fences): ALL slower than v1 sg8
        (1.06-1.79x steel); 3 tries without a win -> needs a structurally different loop (research before next try)
      - 12-03: lazy rescale -1 %; split-D 1.29-1.35x (no). GPU COUNTERS vs MLX (ext: target, outside lokinfer): same ALU
        total / occupancy, ~8 % of ours is non-math ALU = the gap -> cut per-block integer / address work (find it via
        the K-loop's native instructions vs steel's)
      - 12-03 later: K path ruled out (5 transposed-K designs + lane-base reads all slower); best own = sg8_lzflf (lazy
        rescale + float fragments + longest-first); same-method vs MLX (outside lokinfer): 512@0 -17 %, 2048@0 tie,
        2048@6144 +4-14 % = the open loss (long KV, steady per-block loop)
      - PARITY PLAN (docs/impl-notes/mac-attention-parity-plan.md; user 12-03: one item until fixed, parity first, then
        beat): true gap (6 alternating rounds) 2048@6144 ours/MLX 1.046 = the only loser (2048@2048 0.980, 2048@0 0.998,
        512@0 0.829). Steps 1-3 refuted (sg4 +10 %, no-prefetch, SPL 1 neutral); long-KV split PV 48 / QK 44 / sm 8 %;
        steps 4-5 done/parked (P V order neutral; steel replica own code 1.3-1.4x, not yet faithful); in-process
        reference (ab_vs_mlx.py): 2048@6144 1.051 = open, 2048@2048 1.007, 2048@0 0.968, 512@0 0.825
      - 12-03 PARITY (own code): replica rep2hlv 2048@6144 1.010 (3 s blocks), 2048@2048 1.00-1.02, 2048@0 0.99;
        packed sg8_lzflfhv short chunks 0.82 @ 512; rule f16.attn_own "keys<=3072:packed; *:replica". Beat phase:
        rep3 / bk32 / Q-in-registers / 2-head / V-from-device / softmax-trim no; MFA tiling not adoptable (FP16 S/P).
        DEFAULT since 12-03: mac-gpu f16.attn_own rule (vendored steel attention off the Llama path); 8B goldens 6/6.
        Every E2E shape: ahead 6/9, parity 3/9 (256@0, 2048@2048-6144). Beating at long KV: open (no lever left).
        Search online first: MLX steel P V order, MFA hd128 steady state, metal-benchmarks MMA issue / latency
      - 12-03: pointer-increment fetch (lzpi) 1.006-1.013 (no). Tooling TODO: tune workloads llama*_attn_prefill copy the
        output to the CPU (noisy; make them GPU-only); per-execution native-instruction attribution of the K loop
    - Mac own plain GEMM 64x64 1-4 % behind steel at >= 1024 rows (the remaining L8.23 GEMM loser): research running
      Search online first: MFA GEMMKernel (async copy, block sizes apple7/8), MLX steel gemm loader / tuning, tinygrad
  - [~] L8.20 (nax port = iPhone default 2026-12-01: -4..-12 %; 6144 ties MLX Swift, 2048 / 4096 ~5 % behind: KV layout next) iPhone prefill attention at cached keys > 0 (prompt-xl chunks, 2026-12-01): T 2048 at keys 2048 / 4096 /
    6144 lk 6.05 / 9.97 / 13.82 vs MLX Swift 5.47 / 8.75 / 12.21 ms (LOSE 11-14 %); pos 0 wins (1.97 vs 2.07)
    - Search online first: MLX steel_attention_nax (kernels/steel/attn, NAX path, key-block size, causal block skip),
      Metal 4 tensor-op attention (MPP matmul2d for QK^T / PV), metal-flash-attention long-KV tiling
    - built 2026-12-01: f16.attn_nax = MLX v0.32.4 attention_nax body (kernels/gpu/f16_attn_nax.metal, vendored nax.h;
      research: MLX BQ 64 / BK 32 / 4 simdgroups / no threadgroup memory / mask math on diagonal blocks only); next
      (phone back): device kernel tests vs float64, A/B at T 2048 @ 0 / 2048 / 4096 / 6144 + every E2E attention shape
  - [~] L8.15d iPhone 1B prefill 128 / 512 margins (2026-12-01 fwd: x1.02 / x1.03 vs Core AI): tensor-op GEMM tiles for
    M 128-512. 128 rows per op (device-timed): qkv 0.281 ms (5.7 TF/s), o 0.272 (4.0), gate|up 1.003 (8.6), down 0.580
    (7.4), attention 0.089 -> narrow GEMMs (o, qkv) far from the ~9.9 TF/s large-M rate. 2026-12-01 sweep (8 thin tiles,
    3 tensor tiles x split-K): no setting beats the current beyond noise; next = a new small-M kernel design (direct-load
    NAX, all M in one tile, stream-K), deferred behind the Mac post-decode work
    - Search online first: MLX NAX matmul tile rules (steel_gemm_fused_nax), A19 / M5 neural-accelerator GEMM benchmarks
      (tzakharko), WWDC25 Metal 4 tensor ops (research agent running)
  - [~] L8.16 Scorecard 2, FORWARD PASS (prefill chunk + decode step at every scenario shape), both devices
    - candidate (user, 2026-12-01): prefill gate|up+SwiGLU -> down fusion: the intermediate h is 2048 x 14336 x 2 B = 58 MB
      per layer per 2048-token chunk (decode: 28 KB, in cache: nothing to gain); prefill GEMMs are compute-bound, so the
      saving is small but real -> measure after the re-record
      - Search online first: fused MLP / "fused FFN" kernels (FlashFFN-style, ThunderKittens MLP, MLX / llama.cpp
        prefill FFN), back-to-back GEMM fusion on Apple GPUs
    - [x] Mac 8B, recorded 2026-12-01 with the 8 s per-case idle (all engines): lokinfer #1 8 / 8 (prefill 16 / 128 / 512
      / 2048 x1.18 / 1.08 / 1.05 / 1.05, decode C=128 / 1024 / 4096 / 16384 x1.07 / 1.11 / 1.08 / 1.10)
    - [x] iPhone 1B: 8 / 8 re-recorded 2026-12-01 05:35 (prefill x1.02-1.11 vs Core AI, decode x1.13-1.15); the thin
      prefill 128 margin (x1.02) is L8.15d (o / qkv GEMMs at 128 rows: 4.0 / 5.7 TF/s vs ~9.9 at large M)
    - Search online first: llama.cpp small-batch prefill (mul_mm vs mul_mv_ext for 8-128 rows), MLX steel GEMM for
      small M, metal-flash-attention short-sequence attention
  - [~] L8.17 Scorecard 3, E2E (recorded scenarios): session 7 (equalized cool-down, recorded 2026-12-01): Mac 8B TTFT
    5 / 6 (balanced x0.99, prompt-long x1.004, prompt-xl x1.02 = ties with MLX), TPOT 6 / 6 (balanced x1.003) -> Mac
    long-prompt E2E prefill needs work (post-decode state); iPhone 1B 6 / 6 (re-record with 3 rounds pending)
    - [x] DROPPED (user, 2026-12-01: "fewer joules per op was terrible, don't do it"; target = time per op at the E2E
      shapes in their state): Mac post-decode prefill ENERGY per FLOP (2026-12-01 root cause: after a decode the GPU is power-limited at ~30 W;
      lokinfer 7 % fewer cycles but ~10 % more W/MHz -> 57-62 J per 1k prefill = MLX's -> tie). Cut J per GEMM /
      attention (threadgroup + device traffic, register pressure, accumulation) while keeping cycles; race J per op
      vs MLX steel at the prefill shapes, then re-record
      - Search online first: MLX steel GEMM loader / tile energy, metal-flash-attention direct-load GEMM (Philip Turner),
        tzakharko + Chips and Cheese Apple GPU microbenchmarks, GPU GEMM energy papers (research agent running)
    - [ ] scorecard gap (user, 2026-12-01: "how are you in front in kernels and forward pass but tie at E2E?"): kernel and
      forward-pass races run from an idle / cooled GPU; every E2E long-prompt TTFT runs right after a decode, in the
      ~30 W power-limited state (same code: 1k prefill lk 1565 vs MLX 1955-1971 ms fresh = x1.25, 1864-2103 vs
      1939-2095 post-decode = tie; E2E balanced lk 1948-2037 = the bare Session's post-decode prefill, so the pipeline
      adds nothing). Add a POST-DECODE condition (512-token decode, then the op / chunk, power logged) to the kernel and
      forward-pass scorecards so they measure the state E2E runs in; win there = J per op
    - [x] OS knobs ruled out (2026-12-01): NSProcessInfo latency-critical activity, command-buffer work budget 30 / 100
      GFLOP, 4 in flight: no post-decode gain (firmware DVFS, no public API)
  - [~] L8.19 iPhone 1B: same method as the Mac (user, 2026-12-01): kernels -> forward pass -> E2E in order, revised
    explode definition, ties only at a proven ceiling. Kernel race harness: MLX Swift cases (chain:mlp / chain:attn /
    gemm:M / attn:T:pos) in lokinfer-baselines/llama3-mlx-swift vs lokinfer through LokiHost
    - Search online first: MLX Swift MLXFast APIs (rmsNorm, scaledDotProductAttention), MLX NAX matmul tiles on phones,
      A19 / A20 tensor-op GEMM benchmarks (tzakharko), phone memory bandwidth measurements
    - [x] kernel scorecard (2026-12-01, vs MLX Swift): every raced kernel ahead -- decode MLP / attn-side chains 6 / 15 %,
      decode attention chains 1k / 8k 4-7 / 16 %, GEMMs 128 / 512 / 2048 rows (f16.tensor_tile_swiglu = 64x64), prefill
      attention T 2048 1.98 vs 2.05 ms (compile-time aligned tensor attention, f16.attn_tensor_aligned)
    - [x] forward pass re-record (2026-12-01 05:35, iPhone, 8 s idle, --token-io): lokinfer #1 8 / 8 -- prefill x1.02-1.11
      vs Core AI, decode x1.13-1.15 vs llama.cpp
    - [x] E2E card re-record (2026-12-01 05:46-06:40; 3 rounds, Core AI 3 rounds + 3-scenario re-run): lokinfer #1 12 / 12,
      TTFT x1.05-1.58 (geomean x1.28), TPOT x1.18-1.22 (geomean x1.20); Core AI chat-short TTFT stays "?" (its own
      117-138 ms spread, 3.6x slower than lokinfer)
    - [x] ceilings (2026-12-01): decode C=128 20.12 ms vs 19.1 ms floor (2.14 GB / 112 GB/s, ~95 %); prefill: GEMM peak
      re-measured 9.3-9.9 TF/s (perf/device_peaks.json iphone-gpu 9.0 -> 10.0), in-model gate|up 9.95 / down 9.59 TF/s,
      prefill 2048 ~10.4 effective: at the compute ceiling
  - [~] L8.14 (user, 2026-11-30: "to explode you need to also beat them at the kernel shapes of long prompts; probably
    kernel work first") kernel race at the 8B prefill shapes, sustained under the power cap (each op 8 s, power
    measured), lokinfer vs MLX: qkv / o / gate|up / down at 1024 + 2048 rows, then attention at the 8k chunk shapes;
    fix every kernel that loses until each wins clearly sustained; scenarios only after
    - Search online first: MLX steel GEMM (tile per M/N/K, device class), metal-flash-attention GEMM + attention
      kernels, llama.cpp kernel_mul_mm, ThunderMittens; energy-efficient GEMM tiling under a power cap
  - [x] L8.11 why lokinfer's TTFT degrades within a recorded session (spread +-0.4-1.5 s vs MLX +-0-30 ms): NOT weight
    eviction (0-195 MB page-ins per prefill); the decode drains the SoC's short-term power budget: 1k prefill 1567 ms
    fresh / after 5 s idle, 1978-2000 ms right after a 512-token decode -> lever: decode + prefill energy per token
    AND a harness bias: the recorded session's 2 rounds x 3 engines ran lokinfer first (round 1: competitive, e.g.
    answer-long 620 vs 628-652, prompt-long 3727-3895 vs MLX 3875) then LAST, after ~50 min of llama.cpp + MLX load
    (round 2: every TTFT +30-50 %; MLX also degraded in its late slot). Fix (all engines): Mac die-temperature
    cool-down before every engine block (scripts/mac_wait_cool.py) + --record needs rounds = multiple of the engine
    count. The real weakness stays: lokinfer's prefill loses more when hot than llama.cpp's -> energy per FLOP
    ROOT CAUSE (Metal System Trace): the decode winds the GPU power controller down; the next prefill runs in the
    Minimum / Medium performance state (never Maximum) though 99.4 % busy; 5 s idle restores Maximum. Decode energy:
    lokinfer 0.61 J/token (14.0 W, 43.8 ms) vs MLX 0.51 J/token (11 W, 46.6 ms) -> cut decode J/token (GEMV x reuse:
    ks8x4 / ks4x4 / ks4x8 A/B: -4-6 % J/token, -1-2 % TPOT, post-decode TTFT unchanged). Refined: a UTILIZATION
    governor parked low by long memory-bound decode (14 W, not a power cap); 0.5-1 s idle resets it; MLX is in the same
    state -> fair re-record running (cool-down per block, 3 rounds x 1 repeat) for the true scorecard
    - Search online first: Apple GPU DVFS / power-limit behaviour under sustained load, MLX + llama.cpp prefill power
      draw, energy-efficient GEMM tiling (bigger tiles = fewer device-memory bytes per FLOP)
  - [ ] L8.12 TPOT answer-long / balanced behind MLX by 3-6 %
  - [ ] L8.13 re-record until the Mac 8B card is #1 by a clear margin on every scenario (tied is NOT enough) (TTFT + TPOT) from the recorded sessions: pick the closest cells per device and attack them (research first)
- [x] L9 (2026-11-30: Mac release tier 19 min + runtime fix; iPhone targeted set green; doc sweep done) Release tier on both devices (<= 30 min each), docs (text-pipeline.md, models, benchmarking, correctness),
  diaries, details doc sweep
  - Search online first: none new (re-read the guide + details doc end to end)
  - [x] L9.1 Mac release tier: 19 min, 7975 passed + 1 error in the 8-bit 8B tests (not L code). Fixed the runtime bug it
    exposed (src/runtime/gpu.cpp: a dropped graph's buffers stayed allocated while a command buffer was open; the
    working-set check now finishes open work before refusing). The 8-bit 8B tests then hit a GPU timeout in their
    24.6 GB init under 5.4 GB of swap: rerun after a reboot in the full test on next (after L)
  - [x] L9.2 iPhone: targeted set (Llama 3 E2E + attention / fused kernel files touched in L) 169 + 96 passed in
    ~3.5 min after fixing a test reference (variant 7 is the default); the full --run-long tier (~2.5 h) is phase A's job
  - [x] L9.3 final doc sweep (details doc, models/llama3.md, diaries, plan closing)
  - [x] L9.4 next: (superseded 2026-12-06: T on main dropped; the full test restarts on next after L, one branch)
## Side quest: megakernels on Apple GPUs (M) (user, 2026-11-30; not part of L)

User's logic: megakernels (one persistent kernel per forward pass) win for small models at batch 1 decode when dispatch
time is the bottleneck, which fits lokinfer's small models; but on NVIDIA they rely on persistent kernels, grid sync,
async copies, warp specialization, forward-progress guarantees: are there equivalents on Apple GPUs?

- [x] M1 (2026-11-30 01:40: verdict NOT worth building now, Mac or iPhone: no forward-progress guarantee before
  Apple11 (M2 Max = Apple8; the A20's family unprobed), in-kernel barriers cost as much as dispatch boundaries on Apple
  GPUs, every published Metal attempt lost / hung / gave wrong results; ceiling 2-3 % on the iPhone 1B, 5-7 % Mac 1B,
  13 % Qwen3-ASR Mac, 20-30 % GPT-2 Mac. Report docs/impl-notes/megakernels-apple-gpu-research.md)
  Apple11 follow-up (01:55, deep search): Apple11 makes persistent kernels safe, not faster (barrier ~ dispatch
  boundary, no async copy); expected gain on Apple11 0-4 %; Apple11 today = base M6 only (Mac mini, 14" MacBook Pro,
  iMac); A20 Pro (iPhone 18 Pro Max) = Apple11, MEASURED on the device 2026-11-30 02:05 (families 1-11); M2 Max = Apple8. Research (agent, 2026-11-30 01:13): prior art (incl. any Metal attempt), NVIDIA feature -> Metal mapping,
  lokinfer's dispatch-overhead share today, theory, verdict per device (Mac / iPhone) and model class, the smallest
  settling experiment
  - Search online first: Hazy Research "No Bubbles" Llama-1B megakernel, Mirage Persistent Kernel (MPK),
    ThunderKittens, FlashInfer / TensorRT-LLM persistent kernels, Metal forward-progress / device atomics / indirect
    command buffers (Metal 4), MLX / llama.cpp Metal discussions, philipturner/metal-benchmarks

- [x] M2 (side quest closed by the user 2026-11-30: no perf work planned) (2026-11-30 02:20: A20 Pro probe DONE:
  persistent + atomic_wait pipelines compile, build and run 100x with correct results, no crash / hang; M2 Max control:
  atomic_wait pipelines do not build) Capability probe (Apple11 family, recommended persistent grid,
  atomic_wait pipeline) on both devices + microbench: 100 dependent GEMVs, one dispatch per op vs one persistent kernel
  with device-atomic barriers (+ next-op weight prefetch), checksum every run, open-ended stress loop with timeout
  fallback; keep only if the fixed cost per op drops >= 2 us with zero hangs / mismatches
  - Search online first: mpk-apple, lithos-metal, scratchy #150 / #118, Apple Metal feature set tables (forward progress)

## Test-suite audit (A) (user, 2026-11-29; after L) — DROPPED by the user 2026-12-08: "not worth it"

Goal (user): "optimize / simplify / drop tests as much as possible": tests keep being added; some are duplicates or
not useful, some do extra work and are too slow. Scope (user): the long tiers (--run-slow / --run-long) only; the
default iPhone suite is fine as it is. Targets: the release tier (--run-long) <= 30 min on the Mac (~32 now) and on the
iPhone (2 h+ on 2026-11-29), never more. Coverage that must stay: every kernel code path, every model's
golden check, the regression guards (goals, dashboard).

- [x] A1 (dropped by the user 2026-12-08) Measure: per-test durations (Mac + iPhone, `--durations=0`), per-test USB traffic (LOKINFER_TEST_TRAFFIC),
  test counts per file / parametrization (11 k kernel tests: nk 1824, q4 1953, mx 1496, q80 1279, q8 764, fused 647,
  w12 602)
  - Search online first: pytest --durations / pytest-profiling, test-impact analysis, combinatorial (pairwise) test
    reduction for shape sweeps, llama.cpp test-backend-ops case selection, MLX / PyTorch kernel-test sweep sizes
- [x] A2 (dropped by the user 2026-12-08) Find duplicates / low-value tests: same code path at many near-identical shapes, tests superseded by a newer
  one, basic-vs-opt pairs where an op test already covers the kernel, the same golden run at several tiers
- [x] A3 (dropped by the user 2026-12-08) Make the expensive ones cheap: share model loads / graph builds across tests (fixtures), compare on the device
  (checksums / max error) instead of pulling full outputs back, smaller shapes that hit the same code paths, move long
  sweeps to --run-long only
- [x] A4 (dropped by the user 2026-12-08) Drop / merge / re-tier (with a written reason per change in docs/correctness-testing.md), then re-time both
  devices and record the before / after

## Open / deferred items (carried over 2026-11-19)

- [ ] X-L1 (from L8.10, 2026-11-30) Mac 8B long-prompt prefill: an MFA-style long-key attention kernel (lko_flash3:
  64 keys / iteration, f16 Q in registers, lazy rescale, O spilled per 32-dim slice) worth ~5 % of prompt-xl TTFT;
  run experiment E1 (microbench, >= 7.5 TF/s to proceed) first
  - Search online first: philipturner/metal-flash-attention (AttentionKernel*.swift, PR #35), MLX steel_attention,
    llama.cpp fa_common.metal; docs/impl-notes/llama3-mac-prefill-attention-research.md

- [x] X1 Bug (2026-11-28 14:28: FIXED (agent): not offsets / aliasing: the two 8B 8-bit graphs need 33.5 GB of GPU memory (the basic graph's f16 weight copies were missed: 8.53 + 16.06 + 8.94 GB), above the Mac's 26.8 GB wired limit; Metal still created the buffers and the GPU read zeros. Fix in src/runtime (gpu.cpp gpuWorkingSetCheck + executable.cpp): an over-limit allocation is now an explicit error (LOKINFER_GPU_WORKING_SET_LIMIT_MB overrides; off on iOS), and freed buffers leave the residency set at once (they stayed resident until the next commit). tests/python/test_gpu_working_set.py; tests/python 260 + tests/kernels 6626 passed; 8B 8-bit slow tests 8 passed; docs/impl-notes/bug-x1-large-weights.md)
- [ ] Qwen phase 3 (DEFERRED 2026-11-14, mine: <= 56 MB of ~3.6 GB) compile the encoder and generate graphs as one
  multi-entry executable (shared arena, I4.32; phase3-plan.md F6)
- [ ] Qwen phase 3 P7 (PARKED 2026-11-15: only audio > ~5 min iPhone / > 20 min Mac is split) lockstep batched decode of split passes
  - Search online first: mlx-audio PR 783, transcribe.cpp run_batched_step_loop, MLX issues 4265 / 4819, mlx-lm PR 443
- [ ] Qwen phase 3 P10 (PARKED 2026-11-15: tooling only) iPhone sustained bench; signposts
  - Search online first: antirez qwen-asr last-layer pruning, WhisperKit sustained benchmarks, macmon
- [~] w12 dequantizing GEMM that costs ~nothing at M = 100-2048 (2026-11-10: iPhone tensor-op direct GEMM up to 112
  rows; then w12 as the Mac default: decode −15 %, memory −0.8 GB)
  - Search online first: MLX qmm loaders, llama.cpp mul_mm dequant-in-loader, Marlin / Machete / FLUTE, CUTLASS mixed-input GEMM
- [~] iPhone GPU fixed per-call latency on small models vs MLX Swift (deferred by the user 2026-11-03)
- Later (Qwen speech-to-text): speed modes (splitting with parallel / batched passes, speculative decoding) as their
  own category; iPhone binding, english-practice switch, timestamps, VAD, other languages, cold start
- CPU items: [todo-lower-priority.md](todo-lower-priority.md)
