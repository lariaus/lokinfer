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
- Gemma 4 31B QAT Q4_0 port (G4) done 2026-12-17 (Mac GPU forward pass, #1 on 8 / 8, 1.17-1.91x; archive).

## Qwen3.8 27B UD-Q5_K_M GGUF port, Mac GPU (Q38) (user, 2026-12-17 19:25)

Model: unsloth/Qwen3.8-27B-GGUF / Qwen3.8-27B-UD-Q5_K_M.gguf (19.9 GB), Mac GPU only, text decoder only (no vision
tower, no MTP head). Forward-pass port per docs/how-to-port-model.txt steps 0-16 including 14-15 ("optimize the hell
out of this model and beat the fastest reference frameworks"); user 2026-12-17: forward pass only, fully autonomous,
no questions. Plan + notes: docs/impl-notes/qwen38-27b-port-plan.md. Levels in order: L1 kernels at every shape ->
L2 forward pass. Memory: one big model job at a time, never hold the weights twice (Mac 32 GB, GPU working set 26.8 GB);
disk 74 GB free after deleting the Gemma 4 / Llama 8B derived files (19:31).
Architecture (config.json, model_type qwen3_5): 64 layers = 48 Gated DeltaNet linear-attention layers (conv1d k 4,
16 key heads / 48 value heads x 128, f32 state) + 16 full gated-attention layers (every 4th; 24 q / 4 kv heads,
head dim 256, output gate, partial RoPE 0.25, interleaved mRoPE 11/11/10, theta 1e7); dense SwiGLU 5120 -> 17408;
vocab 248320, untied LM head.
Exit criteria (as G4): L1 kernels win at every forward-pass shape + L2 forward pass #1 vs the fastest reference on
every recorded case, near the measured ceilings, all tests green, step 16 doc sweep; "done" only when the user reads
the recorded page and agrees.

- [x] Q38.0 todo list + dashboard (this section, perf/todo.json; G4 archived to todo-archive.md /
      perf/todo-gemma4-archive.json); GGUF download running
- [x] Q38.1 study the model (config, transformers modeling_qwen3_5 / qwen3_next, llama.cpp qwen35 graph, GGUF tensor
      list + quant mix of UD-Q5_K_M) -- done 19:37: plan doc "Q38.1" (6 weight formats, exact math, GGUF V-head tiling)
      Search online first: HF Qwen3.8 / Qwen3.5 model cards + blog, transformers models/qwen3_5 (Gated DeltaNet, gated
      attention), llama.cpp src/models qwen3next / qwen35 + ggml ssm ops (GATED_DELTA_NET, ssm_conv), unsloth UD docs.
- [x] Q38.2 PyTorch reference of the exact GGUF model (dequantized Q5_K / Q6_K / Q8_0 / F32 weights, per-layer upcast,
      transformers' Qwen3.5 text model; check vs llama.cpp greedy tokens)
      Search online first: gguf-py dequant (Q5_K, Q6_K), llama.cpp convert_hf_to_gguf.py Qwen3.5 class (A_log, dt_bias,
      conv1d layout, norm offsets), fla (flash-linear-attention) chunk_gated_delta_rule reference.
- [x] Q38.3 ops list + online research per op (Q5_K / Q6_K GEMV + GEMM, Gated DeltaNet prefill (chunked) + decode
      (recurrent), causal conv1d + state, gated RMSNorm, gated attention D=256 G=6, partial interleaved mRoPE, SwiGLU,
      LM head 248k)
      Search online first: llama.cpp ggml-metal gated_delta_net / ssm_conv kernels, MLX qwen3_next gated_delta kernel
      (mlx-lm), fla chunk / fused_recurrent kernels, GDN papers (Gated Delta Networks arXiv 2412.06464, DeltaNet
      chunkwise WY form arXiv 2406.06484), mul_mv_q5_K.
- [x] Q38.4 shapes: prefill 16 / 128 / 512 / 2048, decode C=128 / 1024 / 4096 / 16384 (refine from research)
      Search online first: Qwen3.5 / Qwen3-Next long-context usage, llama.cpp / MLX benchmark shapes for hybrid models.
- [x] Q38.5 golden data (docs/correctness-testing.md): torch greedy + float64 references at sampled prompts
      Search online first: docs/correctness-testing.md, G4 goldens (models/gemma4/goldens.py), recurrent-state precision.
      Done 20:43: 3 cases (short 23+64, medium 501+48, long 2104+24 tokens) in 44 min (torch f16 MPS streamed + float64
      CPU); f16 tokens = f64 argmax everywhere, min top-2 gaps 0.055 / 0.038 / 0.097. ~/.cache/lokinfer/qwen38/ref/.
- [x] Q38.6 reference frameworks on the Mac: llama.cpp master (Metal), MLX (mlx-lm qwen3_5 on an exact conversion),
      others if faster; all 8 cases on results.html
      Search online first: llama.cpp Qwen3.5 support PRs + Metal GDN perf issues, mlx-lm qwen3_5 / qwen3_next support,
      Q5_K -> MLX conversion options (affine 5-bit g32? exactness).
      Status 19:57: llama.cpp master updated to 3c7ab9a + rebuilt; bench/models/gguf_qwen38_to_mlx.py written + checked
      on random blocks (Q8_0 / Q5_K / Q4_K exact up to f16 scales; Q6_K / IQ4 requantized at the same bits); runs
      after the goldens + fold (one big job at a time). Other candidate: oMLX (tuned GDN kernels).
      20:06: bench/models/bench_qwen38_baselines.py written (llama-bench + mlx-lm, golden-token check first).
      Status 21:07: MLX checkpoint converted (20 GB, 6 min; MLX greedy = golden 64/64). Pilots: llama.cpp prefill 16 =
      299 ms, decode C=128 = 115.7 ms; MLX 202 / 88 ms. Recorded run (8 cases each) running since 21:02: llama.cpp
      prefill 296 / 1209 / 4852 / 19814 ms (16 / 128 / 512 / 2048); its decode (re-prefills the depth per repetition)
      then MLX next (~40 min total).
      21:22: llama.cpp decode 123 / 125 / 133 / 165 ms; MLX prefill 261 / 1316 / 4890 / 22483 ms (16 and 2048 measured
      under 150-330 MB/s swap-in: re-measure alone with LOKINFER_BOX_STAMP=1), MLX decode 72 / 67 / 68 ms (C=16384 running).
      2026-12-18 21:17: done. MLX + llama.cpp re-recorded in the L2 sessions (same session as ours). oMLX / Rapid-MLX
      checked: serving layers (batching, tiered KV cache) over mlx-lm's model code and MLX kernels, so a batch-1
      forward pass = the MLX row (sources: github.com/jundot/omlx releases, pypi rapid-mlx README).
- [x] Q38.6b measurement / tooling review (user request 2026-12-17): read the external measurement study, verify each
      claim against the tools here, adopt what helps as EXPERIMENTAL (diary "Measurement / tooling review")
      Search online first: macOS swap-in rate / memory pressure as benchmark noise; Metal pipeline hint
      threadGroupSizeIsMultipleOfThreadExecutionWidth; bootstrap CI for paired A/B ratios.
      Status 21:22: read fully; prof-lokinfer already beats it on registers / spills / disassembly; new experimental
      scripts/mac_box_state.py (swap-in rate, heat, busy procs; wired in bench_qwen38_baselines behind
      LOKINFER_BOX_STAMP=1) + ab_gpu_time ci95 / win_frac (AB_STATS=1). Next: prove or drop each on the Q5_K steps.
      Done 03:05 (2026-12-19): both adopted (docs/benchmarking.md "Machine-state stamp and per-race statistics"): the
      stamp reads the thermal pressure that voided the drifting races; ci95 / win_frac flagged the two anomalous guard
      runs. Hypotheses: sustained clock cap proven (L2 warm-up); hand-hoisted row bases tested 12-18, worse (GPRs);
      first-call ramp covered by the warm-up.
- [x] Q38.7 basic implementation + op tests (new ops: Q5_K GEMV / GEMM, GDN recurrence, conv1d state, gated norm,
      gated attention, mRoPE)
      Search online first: lokinfer Q4_K / Q6_K paths (bits 41 / 61 / 62), docs/correctness-testing.md.
      Done 20:56: basic kernels + op tests (64 pass); fold 19 GB in 111 s; basic graph (one op per step, matrices
      dequantized per call: the dequant ops are nohoist, hoisting them into init would need 52 GB) reproduces the
      golden greedy tokens; 2 s / token.
- [x] Q38.8 E2E forward-pass correctness test vs the goldens (tests/models/test_qwen38.py)
      Search online first: docs/correctness-testing.md "Model-level 8-bit rules", tests/models/test_gemma4.py.
      Done 20:56: tests/models/test_qwen38.py: basic short greedy 64/64 tokens = golden, logits worst 1.29x torch
      f16's error (bound 4x); medium / long run on the opt variant (basic: short only, like Gemma 4).
- [x] Q38.9-10 fused kernels (fusion plan + implementation + tests)
      Search online first: llama.cpp qwen35 graph fusions, MLX fused gated delta kernel, fla fused_recurrent.
      Research 20:05 done (plan doc "Q38.9-12 research"): references run GDN prefill sequentially; T=16 competes with
      mv_mma kernels, T >= 128 with 64x32 mul_mm; 8 ranked design ideas.
      Status 20:59: design in the plan doc (Q38.9 opt design): q4k native, q5k = BITS 51 in the k-quant templates, q6k /
      q80 reused, iq4 LUT GEMV; kernels start after the baselines run (no C++ edits during a run).
      21:07: Q5_K kernel family patch written (GEMV / few-row MMA / steel loader / dequant + host + Python ops; applied
      after the run); fold v2 (Q4_K native, reuses the q4k kernels) edited in models/qwen38/model.py.
      Status 21:36: Q5_K kernels (BITS 51) + no-residual gemm_{q4k,q5k,q6k,q80}_opt registered; op tests 2034 pass
      (q5k on every path, 0 spills in all q5k GEMVs); fold v2 done (Q4_K native, 112 s), basic = golden again; opt
      graph v1 (quantized GEMMs, residual epilogues, norms separate: f32 gains not f16-exact) under the model test;
      ab_gpu_time MODEL=qwen38 CASE=FMT:PROJ race harness written (vs MLX quantized_matmul).
- [x] Q38.11-12 first optimization (L1 vs MLX at every shape)
      Search online first: llama.cpp mul_mv q5_K / q6_K (register-spill fix PR #20399), MLX qmv 5 / 6-bit, Apple GPU
      convert cost (metal-benchmarks), own diaries (Gemma 4 subnormal decode).
      Status 22:06: decode GEMVs flipped with the subnormal decode (default 4x4s for q4k / q5k / q6k): q5k 0.85-0.91,
      q6k 0.86-0.90, q4k 0.83-0.89, q80 0.87 vs MLX at M = 1. Next: small-N pairs (k / v / alpha), iq4 GEMV,
      prefill rows 16 / 128 / 512 / 2048 (q5k 16 = 1.26), GDN / attention cells, then the full L1 sweep.
      Status 22:32: 16 rows: few-row subnormal decode on (q5k gate 1.03, q6k 0.96, q4k 0.90); prefill gate vs MLX:
      128 rows q5k 0.997 / q6k 0.999 / q4k 0.978, 512 0.962 / 0.962 / 0.943, 2048 0.80 / 0.79 / 0.87. llama.cpp
      kernel harness (bench/llama_compare/mm_qk_vs_llama.swift) built: q5k gate ours / llama.cpp 0.70 (M 1), 0.36 (16),
      0.82 (128), 0.78 (512). Counters at 128 rows: q5k loader MMA 77 % vs f16 GEMM 87.5 % -> steel subnormal loader
      (f16.qk_steel_sn) built + tests pass, racing. Leads: few-row NT 2 at 16 rows (-13 %), 128x64 tile at 512 (-8 %).
      Status 22:50: steel subnormal loader default on (128 rows q5k 0.974 / q6k 0.959 / q4k 0.956); 128x64 from 512
      rows for q5k / q6k; few-row NT 2 for q5k / q6k (16 rows q5k 0.896, q6k 0.841, q4k 0.884): no gate loser left
      at 1 / 16 / 128 / 512 / 2048 rows. IQ4 GEMV built (decode gate 0.957, z 0.906, gatedown 0.945). Next: NT 2
      guard race, GDN cells (race case built), attention, norms / head / embedding, iq4 at 16+ rows, k / v pairs.
      Status 23:19: per-op profile showed decode attention = 91 of 152 ms / token (basic kernel): attention_g4_dec now
      takes hd 256 G 6 (7 variants, g4.dec_g6, default gs2 ks2 + 15 splits): decode 1@128 / 1024 / 4096 / 16384 vs MLX
      0.79 / 0.65 / 0.72 / 0.77; prefill 16 rows 0.25, 128 / 512 / 2048 rows 1.79 / 2.47 / 2.96 (losers: G 6 flash
      prefill next). IQ4 few-row kernel (2-16 rows): iq4 16 rows gate 4.39 -> 0.885, z 0.943, gatedown 0.899. Open
      losers: attention prefill 128+, GDN core (T1 1.25, T512 6.2), iq4 17+ rows (dequant path).
      Status 23:55: G 6 flash prefill (packed rows): 512 rows 0.84, 32-64 rows 0.41-0.59; GDN recurrence v3 (prep +
      4-lane scan): GDN cell 16 / 128 / 512 tokens 0.78-0.89 / 0.93 / 0.98 vs MLX (was 3.8 / 5.9 / 6.0). Open losers:
      GDN T 1 (1.30: fuse the decode path), attention 128 rows (~1.02-1.07) / 2048 rows (1.33), iq4 17+ rows.
      Status 00:06: gdn_core_opt (conv + scan + gated norm in one op; T 1 = 2 fused dispatches): GDN cell 1 / 16 /
      128 / 512 tokens 1.05 (tie, noisy) / 0.82 / 0.91 / 0.97. Next: iq4 17+ rows (steel loader, ~4x loser), then
      attention 128 / 2048 rows, GDN T 1 (half-head + last-block norm or a 4-row ring conv state).
      Status 00:28: iq4 17+ rows on steel tiles with a direct IQ4 B loader (byte -> half2 codebook table in
      threadgroup memory): gate 32 / 128 / 512 rows 0.97 / 0.97 / 0.88, z 1.03 / 0.99 / 0.94-0.98 (was ~2.4 / 1.3 /
      0.96). Open: z 32 rows 1.03 (decode-bound), attention 128 / 2048 rows, GDN T 1.
      Status 00:51: G 6 flash prefill with hand-read fragments + pair-interleaved K + 2 S chains (g4.pf6_ml kp):
      ours / MLX 512 rows 0.84 -> 0.68, 2048 rows 1.33 -> 1.09, 128 rows ~0.88 (MLX noisy). Open: attention 2048
      (1.09), iq4 z 32 rows (1.03), GDN T 1 (tie).
      Status 00:57: bk 32 kp kernel from 512 rows: attention 2048 rows 1.09 -> 1.03, 512 0.675. Open: attention 2048
      (1.03), iq4 z 32 rows (1.03), GDN T 1 (tie).
      Status 01:15: GDN T 1 = one dispatch on a 4-row ring conv state with coalesced state rows (q38.gdn_dec ring
      default; dec_a / _b deleted): CHAIN 48 ours / MLX 0.99 -> 0.72 (21.3 vs 29.4 us). Open: attention 2048 (1.03),
      iq4 z 32 rows (1.03).
      Status 01:25: per-lane threadgroup tile index as one ushort (the compiler then folds each fragment offset into
      the load immediate; 290 -> 159 iadd per 128 MMA): attention 2048 rows 1.035 -> 0.978 (flipped), 512 0.639.
      Open: iq4 z 32 rows (1.03); then small-N pairs, norms, head, embedding, full L1 sweep.
      Status 01:28: iq4 z 32 rows parked (not the decode, not occupancy: table-free timing hack also 1.037). Full L1
      sweep started (checklist: measure everything, then rank): role x format from the GGUF header, rows 1 / 16 /
      128 / 512 / 2048, results -> perf/l1/qwen38-mac-l1.jsonl. Batch 1 = q5k / q6k gate + gate -> down.
      Status 01:50: batches 1-2 (50 cells): only 128-row k-quant cells lost (1.03-1.07) -> split-K with the subnormal
      loader, target 768 (models/qwen38/runtime_options.json): all six flipped to 0.935-0.962, 11 guard cells faster.
      Next: batch 3 (q8_0 k / v / alpha / out, iq4 gate / z / down, q4k, head, embedding, norms), then rank.
      Status 02:16: batch 3 (55 cells: q8_0 / iq4 / q4k / qo) all 0.79-0.99; tiny decode cells re-raced at CHAIN 48
      (q8_0 k 0.52, iq4 z 0.90). LM head q6k 1.045 -> 0.902 (subnormal f32 GEMV 8x2s, qwen38 runtime option).
      Open: q8_0 alpha 128 rows 1.37 (lever: one N 96 beta|alpha projection), iq4 z 32 rows 1.03 (parked);
      unmeasured: embedding, norms, elementwise, GDN 2048, attention 16 rows.
      Status 02:26: q8_0 alpha 128 rows 1.365 -> 0.810 (split-K up to 64 slices, 32x32 tiles for N <= 64); open:
      alpha decode (MLX overlap artifact; lever = beta / alpha inside the GDN decode), iq4 z 32 rows (parked).
      Status 02:44: independent GEMVs were barrier-serialized by their (idle) scratch: KernelEntry::scratchIdle for
      the q8-family GEMMs at M = 1 -> alpha decode 8.4 -> 2.9 us (5.29 -> 1.86; GDN qkv / z / beta / alpha now overlap
      in the model). Full test suite running. Next: q8_0 k 512 rows (1.01 at CHAIN 1), record GDN + attention cells.
      Status 04:06: L1 record 117 / 119 won (geomean 0.866; bench/external/l1_summary.py): GDN T 1-2048 0.70-0.96,
      attention decode 0.71-1.00 / prefill 0.22-0.98 recorded; compile-time B-loader guard (q8_0 / iq4) -> iq4 cells
      -2..-3 %. Open: q8_0 k 512 1.003, alpha decode 1.87 (48-way overlap cell). Unmeasured: rmsnorm, rope, kv write,
      sigmoid_mul, silu_mul, embedding (new harness case next).
      Status 04:48: small-op case q38s:OP (rms / qnr / knr / sigmul / silumul / kvw / emb x 5 row counts): opt rmsnorm
      (registers, half4, simd_sum) + fused head norm + RoPE op -> rms 0.47-0.67, qnr 0.24-0.57, knr 0.33-0.59 (were
      up to 2.8). Batch B losers: emb 512 / 2048 (2.0), kvw 1 / 2048 (1.48 / 1.45), sigmul 512 (1.05): vectorized
      variants (8 values / thread q4k embedding, 16-byte kv copies, half4 sigmoid_mul; options, bit-identical
      tests pass) racing.
      Status 05:11: vectorized variants recorded, picked by size (v 8 lost at <= 128 rows: launch-bound): emb 0.08-0.58,
      kvw 0.63-0.98, sigmul 0.50-0.92, silumul 0.77-0.98; decode attention 16384 keys: cap 432 keys per split (38
      splits) 0.998 -> 0.893. L1 152 / 154 won (geomean 0.772). Open: q80:alpha decode 1.866, q80:k 512 1.003.
      Status 05:42: alpha decode: early commit split the 48-call chain into 4 command buffers (GPU idle on encode; the
      L1 harness now runs our arm in one command buffer like MLX, docs/benchmarking.md); beta | alpha packed into one
      N 96 GEMM (vLLM in_proj_ba) + f16.q8_gemv_small 4x4 for N <= 128: q80:ba 0.85 / 0.14 / 0.36 / 0.93 / 0.67,
      alpha retired. L1 153 / 154 won (geomean 0.762). Open: q80:k 512 rows 1.003.
      Status 06:45: q80:k 512: ten kernel variants lost; gpu_counts showed 7 barriers between 8 independent GEMMs (the
      idle-scratch fix of 02:44 covered M = 1 only). f16.q8_overlap (direct, unsplit calls declare the scratch idle) +
      f16.q8_splitk_direct 1024:512 (qwen38): 1.018 -> 0.973 raced, ba 512 0.96 -> 0.73, guards equal or better;
      q80 tests 1199 passed (bit-identical overlap test). Next: rest of the q8-family tests, record the cells, then L2.
      Status 06:51: recorded (3860 + 1199 tests passed): L1 154 / 154 won, geomean 0.757, max 0.990. Next: L2.
      L1 ACCEPTED by the user 2026-12-18 09:27 ("you can move on to l2"). Margin widening continues alongside L2.
      User 09:35: after L2 is finished they may ask for more L2 speed, which reopens L1 first (kernels -> fwd).
- [x] Q38.13 results.html entries + homepage shapes (L2 record vs the fastest reference)
      21:15: 8 / 8 cases recorded on results.html (summary.json won 8 / 8).
- [x] Q38.14-15 beat every reference on every case (L1 then L2)
  Search online first: llama.cpp Metal decode command-buffer splitting (#32947, n_cb), GDN chunked prefill (#34615),
  mlx-lm qwen3_next gated delta kernels; Apple docs on residency sets / wired memory for multi-GB working sets.
      Status 09:20 (L2, not recorded): prefill wins all 4 (0.66-0.76 vs llama.cpp / MLX). Decode lost 1.27-1.46 on
      defaults: 6 command buffers per step cost ~27 ms of GPU idle; gpu.early_commit 0 -> steady 56-60 ms vs MLX
      67-71. Drifting slow phases traced to 18.6 GB of swap in use (gone after the 09:15 reboot). Balanced
      ours / MLX rounds (bench/l2/qwen38_fwd.py) running for decode C=1024 / 16384.
      Status 10:45: gpu.early_commit 0 default; load memory fixed (wired as it goes + uncached reads, commit a07d5b8).
      Rounds (both engines capped ~700-800 MHz): decode C=1024 0.763, C=4096 0.852, C=16384 1.015 (LOSER). Counters:
      q5k decode GEMV ALU-bound at the low clock (ALU limiter 93 %); racing 8-row GEMV variants at L2.
      PAUSED by the user 10:41. 8-row race half done (A 4x4s 76.6, B q5k 4x8s 79.0, C q5k+q6k 4x8s 79.5 ms; first
      half of A B C C B A only, not conclusive); 4x8s / 2x8s variants uncommitted.
      Status 20:20: steady-state
      racing (last 100 of 150 back-to-back calls): q5k + q6k GEMV 4x8s won 1-3 % capped but lost 9 % at L1 (full
      clock, q5k:gate 0.92 -> 1.00): reverted to 4x4s, 4x8s / 8x8s deleted;
      SwiGLU GEMV fusion raced, no gain, deleted. 20:40: both engines' timers timed the GPU clock-drop window (+-10 %);
      with LOKINFER_BENCH_WARM_S=6 (sustained state) decode C=1024 0.732, C=16384 0.796 vs MLX: no loser. Attention
      one-butterfly scores lost (2x), deleted.
      Status 21:15: L2 RECORDED (perf/results.json, both engines in one session, sustained state, warm-up 6 s): 8 / 8
      won on the results page. vs MLX: prefill 16 0.838, decode C=128 / 1024 / 4096 / 16384 0.800 / 0.818 / 0.847 /
      0.800; vs llama.cpp: prefill 128 / 512 / 2048 0.728 / 0.698 / 0.676. Not closed: the user decides. Margin
      widening continues (autonomous mode).
      Status 22:56: margin widening: Q5_K GEMV merges the 5th bits into the f16 halves (byte * 0x1001 + free iadd
      shifts, no layout change; a p-order layout for every kernel slowed 16-row kernels, reverted): decode C=1024
      median 84.9 -> 81.8 ms, L1 q5k:gate 0.941 -> 0.907, no cell worse; L1 154 / 154 (geomean 0.756). Next: same
      trick for the Q6_K GEMV high bits.
      Status 23:37: Q6_K GEMV highs merged the same way (56 -> 48 GPRs): L1 equal, sustained decode -0.9 % (ABBA).
      Status 00:10: per-op decode profile: GEMVs ~90 % (q5k 50 %, q6k 26 %); Q5_K merge rewritten with every shift
      fused (418 -> 406 instructions, L1 equal, decode ABBA slightly faster). Row-offset hoist and a Q6_K rewrite: no
      gain, dropped. Next: prefill 16 profile (smallest prefill margin, 0.838 vs MLX).
      Status 00:33: prefill 16 profile: 16-row q5k / q6k GEMMs 70 %. Few-row loader: Q6_K bits merged (16-row cells
      -2.5..-4.9 %); Q5_K merge lost (+1.7 %), kept the old path. Tiled loader (128+ rows) merge racing.
      Status 01:39: tiled loader merge equal at 128 / 512 (kept). Few-row loader ALU-bound (counters 81 %): the subnormal
      unit folded into the scale (bit-identical): 16-row q6k -7 %, q5k -0.5..-2.7 %, q4k -4 %. L1 154 / 154 (0.753).
      Next: re-measure L2 prefill 16 / 128 (both engines), then decode energy.
      Status 02:05: Q5_K bit merge in the few-row loader now wins (-1.2..-3 % at 16 rows). L2 prefill 16 check 178.0 vs
      MLX 209.8 ms. L2 re-record running (both engines, same session, sustained state).
      Status 02:36: L2 RE-RECORDED 8 / 8 on results.html: vs MLX prefill 16 0.800, decode C=128 / 1024 / 4096 / 16384
      0.765 / 0.740 / 0.718 / 0.754, prefill 128 / 512 0.762 / 0.747 (vs the fastest recorded ref); prefill 2048 vs
      llama.cpp 0.651. Not closed: the user decides. Next: direct K-quant GEMM grid order (128-512 rows).
      Status 03:52: grid swizzle and 128-row tile options: no gain (split-K path). Q8_0 decode GEMV subnormal decode
      (8x1s): ba 2.8 -> 2.0 us, decode neutral, adopted. Next: IQ4 GEMV cells (0.945-0.98), then tiled 128-512 loaders.
      Status 05:10: 128-row GEMM at ~72 % of f32 peak (split-K kept; big2 tile lost). Re-ran the reverted 8-row GEMV
      (4x8s) by mistake: same L2-win / L1-loss, reverted again. Next: ideas not yet in the diary (grep first).
      Status 06:05: Q5_K decode GEMV 32 values per lane (v32s) + one-pass NSG for K 5120 / 6144: sustained decode
      C=1024 -3.3 % (4x4v32s); L1 K 5120 cells -3..-4 %; balanced L1 guard race of qo / zout / gate / gatedown running.
      Status 06:34: DONE, user-confirmed 2026-12-19 ("perf goals reached"): L1 154 / 154, L2 8 / 8 recorded. The
      Q5_K v32s GEMV stays uncommitted pending the golden test (see diary).
- [x] Q38.16 doc sweep (docs/models/qwen38.md, how-to-port-model-details.md, diaries, guide details) + normal Mac test suite
      Status 21:28: docs swept (models/qwen38.md L2 table + measuring, port / transformer details, plan table, time
      accounting). Tests: unit 95 / 95, lit 30 / 30, tests/models/test_qwen38.py --run-slow 7 passed / 3 skipped; the
      full pytest tier projected ~2.5 h (3 % in 5 min) and was stopped: it runs at the pre-tag full test.
      Status 06:58: DONE. Docs swept again (model doc L2 table, guide / port details, plan, time accounting, test-tier
      rule in correctness-testing.md). Normal Mac suite green: unit 95 / 95, lit 30 / 30, pytest 17800 passed / 0 failed
      (3 shards by file, ~12 min). Qwen3.8 port COMPLETE (forward pass, Mac GPU), user-confirmed 2026-12-19.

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
  - [x] L8.15b prefill attention vs MLX (kernel scorecard): MLX steel_attention was 7-30 % ahead -> ported (f16.attn_steel,
    compile-time aligned kernels) + _sl (separate V buffer, lazy rescale): ahead of MLX on every shape (-16 / -8 / -5 %
    at T 1024 / pos 0 / 2048, level-to-ahead at 4096 / 6144); Mac default bk16_h0_sl
    - Search online first: done 2026-11-30 (MLX steel_attention.h / sdpa dispatch, llama.cpp fa kernels; impl notes
      llama3-mac-long-prefill-research.md); next: beat MLX at 6144 (K/V double-buffer, lazy rescale, exp2 folding)
  - [x] L8.15c decode attention at 16k keys (forward pass decode C=16384 57.1 vs MLX 55.1 ms): race T = 1 at 8k-16k keys
    vs MLX sdpa_vector_2pass; GQA K/V sharing across the 4 q heads, split count per key length
    - Search online first: MLX sdpa_vector.h 2-pass (threadgroup (32, gqa), 64 blocks, TK 4 prefetch), llama.cpp
      kernel_flash_attn_ext_vec (nwg / nsg / C), long-context decode comparisons on M-series (research agent running)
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


- [x] X1 Bug (2026-11-28 14:28: FIXED (agent): not offsets / aliasing: the two 8B 8-bit graphs need 33.5 GB of GPU memory (the basic graph's f16 weight copies were missed: 8.53 + 16.06 + 8.94 GB), above the Mac's 26.8 GB wired limit; Metal still created the buffers and the GPU read zeros. Fix in src/runtime (gpu.cpp gpuWorkingSetCheck + executable.cpp): an over-limit allocation is now an explicit error (LOKINFER_GPU_WORKING_SET_LIMIT_MB overrides; off on iOS), and freed buffers leave the residency set at once (they stayed resident until the next commit). tests/python/test_gpu_working_set.py; tests/python 260 + tests/kernels 6626 passed; 8B 8-bit slow tests 8 passed; docs/impl-notes/bug-x1-large-weights.md)
- CPU items: [todo-lower-priority.md](todo-lower-priority.md)
