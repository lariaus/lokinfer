# Gemma 4 26B-A4B E2E: explode the references (G26X)

User, 2026-12-19 16:35: "Port gemma-4-26b-a4b-it-qat GGUF UD-Q4_K_XL on Mac GPU ... with the
how-to-port-transformer-model doc. The goal is to optimize the hell out of this model and completely explode the
fastest reference frameworks, and surpass yourself." + "remember the level 1 2 3 approach".

The pipeline exists and is correct (G26E: tests 16 / 16, docs/impl-notes/gemma4-26b-e2e-plan.md); the forward pass is
optimized against the forward-pass shapes (G26: L1 51 / 51 vs MLX, L2 8 / 8). This phase is the guide's third step:
profile, benchmark and optimize every part until lokinfer leads the fastest references on all three levels, then keep
beating its own numbers, close to the measured ceilings (docs/how-to-port-transformer-model-details.md, "Overall
planning": what "explode" means; "The three levels done right").

## Rules of the phase

- **Levels in order, never skip ahead:** Level 1 kernels at EVERY E2E shape all ahead -> Level 2 forward pass at every
  E2E shape -> Level 3 E2E record. A loser at a level sends the work back to the level below it.
- **E2E shapes, not hand-picked shapes:** the scorecards come from the six recorded scenarios (trace-driven shape list,
  G26X.2). The G26 scorecards used the forward-pass shapes (prefill 16 / 128 / 512 / 2048 from an empty cache, decode
  at 128 / 1024 / 4096 / 16384): the E2E runs other shapes (chunks at cached positions, the multiturn suffix, decode
  positions up to 8320, the T = 1 decode graph's fused kernels, the head on the last row only).
- **Fastest reference per cell:** llama.cpp (fastest at L2 / E2E so far) and MLX at every level; any other Mac engine
  that runs these exact weights (G26X.1).
- Measurement method: docs/how-to-optimize-kernels.txt, the playbook, the details doc "tools and docs to use FIRST",
  docs/impl-notes/gemma4-26b-mac-l1-scorecard.md (method). GPU time, interleaved, dependent chains for short calls.
- Specialize, never regress: every change lands as a new variant selected per shape.
- Research online before every step; each todo item carries its research line.
- Lossless only (no KV quantization, no half accumulation where the reference keeps float, greedy output must match the
  goldens up to the documented near-tie rules).

## Starting point (recorded 2026-12-19 15:44, perf/e2e.html, Mac GPU, vs llama.cpp b13039 only)

| scenario | isl / osl | TTFT speedup | TPOT speedup |
|---|---|---|---|
| chat-short | 128 / 256 | 1.22x | 1.42x |
| answer-long | 256 / 1024 | 1.12x | 1.38x |
| balanced | 1024 / 512 | 1.26x | 1.41x |
| prompt-long | 2048 / 128 | 1.29x | 1.44x |
| prompt-xl | 8192 / 128 | 1.49x | 1.43x |
| multiturn-warm | 1231 / 256 (1180 cached) | 1.41x | 1.37x |

lokinfer TPOT 9.4-10.8 ms; TTFT 172 ms (128) .. 9.5 s (8192). MLX not recorded (an mlx-lm smoke run read TPOT 41 ms:
suspicious, G26X.1).

## Steps

| step | what | research first |
|---|---|---|
| G26X.0 | this plan, todo + dashboard, crons | engines + MoE optimization passes (below) |
| G26X.1 | references: fix the MLX E2E worker on this model (the 41 ms TPOT), check every other Mac engine for these weights, record the reference rows (pilot first) | mlx-lm gemma4 MoE issues, mistral.rs / Ollama / LM Studio / vllm-metal Gemma 4 MoE support |
| G26X.2 | E2E shape list: trace the six scenarios (generalize bench/e2e/asr_shapes.py to text models) -> perf/gemma4-26b-e2e-shapes.json; floors: decode bytes / token vs the measured read bandwidth, prefill FLOPs vs the measured matrix peak | trace-driven shape benchmarks, llama.cpp / MLX chunking in their servers |
| G26X.3 | L1 tool coverage: ab_gpu_time cases for every E2E kernel (decode-graph fused MoE + dense, small ops: embedding, norms, RoPE + KV write, postnorm3, head last row, argmax; attention at real T@P incl. the ring); an op-level llama.cpp reference if one exists (test-backend-ops perf) | llama.cpp test-backend-ops perf usage, MLX ops at the same shapes |
| G26X.4 | L1 scorecard at every E2E shape (sampled: min / max / even points / kernel-switch edges), losers listed | per-kernel: the previous scorecard + diaries |
| G26X.5 | L1: fix every loser, then widen the thin margins (< ~5 %) | per kernel, its own search |
| G26X.6 | L2: forward pass at every E2E shape (chunks T@P, decode positions) vs llama.cpp + MLX; losers back to L1 | llama.cpp / mlx-lm prefill chunking + decode loops |
| G26X.7 | L3: pipeline levers (prefill chunk size vs the ring, command-buffer gaps, head rows, decode pipelining, component costs), then the recorded session with all engines; losers back to L1 / L2 | E2E optimization passes of other engines (async decode, prefix reuse) |
| G26X.8 | surpass ourselves: ladder of lokinfer bests per card, distance to the floors, next levers until near the ceilings | per lever |
| G26X.9 | tests (port's slow tests + normal suite), docs, diaries, commit | none |

Each step goes through docs/implementation-instructions.txt (7 steps). Diaries: docs/optimization-diaries/
gemma4-26b-e2e-q40-mac-gpu.md (pipeline), gemma4-26b-q40-mac-gpu.md (kernels / forward pass).

## Status

**Closed 2026-12-20 10:20 by the user ("perf is good enough").** L1: 0 losers at every E2E shape. L2: 7 / 7. L3:
session 2026-12-20T09-28-15, #1 6 / 6 vs the best engine per scenario, TTFT 1.27x / TPOT 1.40x (geomean). Start was
TTFT 1.12-1.49x / TPOT 1.37-1.44x vs llama.cpp alone. Step-by-step history: docs/todo.md G26X, the two G26 diaries.

| step | status |
|---|---|
| G26X.0 | done 16:45 (research below) |
| G26X.2 | done 16:55: 88 op shapes, cells + floors below |
| G26X.1 | done: MLX worker router convention fixed (41 ms TPOT cause) |
| G26X.3-7 | done (L1 52 / 52, L2 14 / 14, L3 6 / 6) |
| G26X.8 | done (closed by the user 2026-12-20 10:20) |
| G26X.9 | tests + docs + commit |

## Research (G26X.0, 2026-12-19 16:40-16:50)

Engines (which can run these exact weights on an M2 Max):
- **llama.cpp (Metal)**: native GGUF, Gemma 4 MoE since #21309; the expected fastest for decode and prefill on M2-class
  GPUs. Recent Metal MoE work: #30373 (compact per-expert lists in kernel_mul_mm_id_map0, fixed tile bound), #28948
  (fused routing softmax / argsort / get_rows / scale, fused weighted expert sum), #34822 (mul_mv_id 4 rows per
  simdgroup, k-quants only). Ollama's GGUF path and LM Studio's GGUF runtime are llama.cpp: no separate reference.
- **mlx-lm**: lossless Q4_0 -> affine 4-bit g32. Slower on this model in community numbers too (M3 Max: llama.cpp 63.9
  tok/s vs mlx-lm 29, hiesch.eu 2026-05); on M2 the head-dim-512 global layers fall back to unfused attention (MLX
  `supports_d512 = is_nax_available()`), SwitchGLU runs gate and up as separate gather_qmm. Our smoke TPOT 41 ms vs
  llama.cpp 13 ms is consistent with that, but is checked once (G26X.1) before recording it.
- **Not eligible / not working**: mistral.rs (26B-A4B NaN logits, #2051), vllm-metal / vllm-mlx (= MLX kernels), uzu
  (no Gemma 4), Core AI (community package never generated a token; built from bf16, not the GGUF), ExecuTorch,
  Swama (nothing found).
- Kernel-level llama.cpp reference: `test-backend-ops perf` reports CPU wall time per graph with weights reused from
  cache (not comparable to a real decode); a GPU-time harness over ggml ops at our shapes is the G26X.3 question.

Optimization leads (MoE + Apple; sources in the diary entries when tried):
- Decode floor estimate: ~2.15 GB read per token (experts 8 x 3 x 2816 x 704, dense 2112 GeGLU, attention, the tied
  262144 x 2816 head) -> ~5.7-6.1 ms at 350-380 GB/s; we run 9.4-10.8 ms (~226 GB/s effective): the largest headroom
  is decode. G26X.2 computes the exact bytes from the fold.
- Prefill: rows per expert = T x 8 / 128 (64 at a 1024 chunk, 128 at 2048): pick the grouped tile height per expert
  tile (BM 64 for full tiles, 16 / 32 for tails; MLX #3925: efficiency ~min(1, rows / BM)); bigger prefill chunks
  (2048, the ring then needs window + 2048 rows); dense MLP as 3 always-on 704-wide "experts" (2112 = 3 x 704) in the
  same grouped GEMM; same-expert tiles back to back (each expert ~3.3 MB fits the SLC).
- Dispatch / barrier count per layer (concurrent dispatch with real dependencies only; llama.cpp ggml-metal mem_ranges).
- LM head: fuse softcap + argmax into the head GEMV (no 262144-float round trip).
- Cheaper Q4_0 decode: magic-number nibble -> half (`(w & 0x000F000F) | 0x6400 6400` - 1032), activation pre-scaling.
- Not taken: KV quantization (lossy); speculative decoding (the user's guide: "keep it as a TODO ... not implement it
  just yet"; MTP drafter google/gemma-4-26B-A4B-it-assistant noted for when the user asks); expert prefetch (all weights
  resident in unified memory).

## G26X.2 E2E shape list + floors (2026-12-19 16:45-16:55)

Trace: `bench/e2e/asr_shapes.py --model gemma-4-26b-a4b-it-qat-q4_0 --out perf/gemma4-26b-e2e-shapes.json` (extended
to text models: each scenario prefills as in the timed run, then ONE decode step is traced and scaled to osl - 1;
under LOKINFER_PROFILE=2 a decode step takes ~1.5 s, so the full osl would take ~1 h). 88 distinct op shapes.

What the E2E runs (Mac GPU, PREFILL_CHUNK 1024):
- **Decode step (T = 1, the decode graph): 275 dispatches / token** = per layer 9 (qkv GEMV, qkv_norm_rope_kv,
  attention_qkv_g4_dec, o GEMV, moe_postnorm_add_rms2, moe_router_opt, moe_dense_gateup_geglu (experts + dense
  gate_up in one grid), moe_dense_down_combine, moe_postnorm3) x 30 + embedding, final norm, lm_head_last, softcap,
  argmax. 2298 decode steps over the six scenarios (positions 128-383, 256-1279, 1024-1535, 2048-2175, 8192-8319,
  1231-1486).
- **Prefill chunks: 11 dispatches per layer** (qkv GEMM, qkv_norm_rope_kv, attention, o GEMM, postnorm_add_rms,
  dense gemm_geglu, dense down GEMM, router, rmsnorm, moe_experts, postnorm3) at T = 51 (multiturn suffix @ 1180),
  128 @ 0, 256 @ 0, 1024 @ 0 / 1024 / ... / 7168 (balanced, prompt-long, prompt-xl), + the embedding (T rows) and the
  head on the last row only (lm_head_last, softcap, argmax).

Level 1 cells (sampled: min / max / even points / kernel-switch edges, per the rules):
- Row-only ops (qkv s / g, o s / g, dense gate_up GeGLU, dense down, router, experts, norms, postnorms, embedding):
  T = 1 (decode graph kernels), 51, 128, 256, 1024.
- Decode attention (input + attention): sliding at positions 128, 383, 1023 (window edge), 1535 (ring wrapped), 8319;
  global at 128, 1023, 1535, 2175, 8319.
- Prefill attention T@P: sliding 51@1180, 128@0, 256@0, 1024@0, 1024@1024, 1024@7168; global 51@1180, 128@0, 256@0,
  1024@0, 1024@1024, 1024@3072, 1024@5120, 1024@7168.
- Head: lm_head_last + softcap + argmax (T = 1 row, both graphs).
- Not covered by the G26 scorecard (new cases needed, G26X.3): the decode graph's fused kernels (moe_dense_gateup_geglu,
  moe_dense_down_combine, moe_postnorm_add_rms2) vs the reference's MoE + dense MLP; the small ops at every T
  (postnorm_add_rms, postnorm3, rmsnorm, embedding, softcap, argmax); attention at the cached positions above.

### G26X.3 L1 cells, revised 17:20 (the scorecard list)

Each E2E kernel sits in exactly one cell, measured as the E2E runs it (the decode graph at T = 1, the prefill chain at
T > 1), against both references (MLX: mlx-lm gemma4_text; llama.cpp: its own ggml graph of src/models/gemma4.cpp run
on its Metal backend in the race process, bench/external/ggml_ref.py, REF=llamacpp):

| cell (ab_gpu_time MODEL=gemma4moe) | kernels | rows |
|---|---|---|
| qkv / qkg | sliding [q ; k ; v] / global [q ; k] projection | T = 1, 51, 128, 256, 1024 |
| g4asq / g4agq T:P | qkv_norm_rope_kv + attention (decode: one fused kernel) from the raw qkv row, ring on sliding layers | decode 1:128 / 383 / 1023 / 1535 / 8319; prefill sliding 51:1180, 128:0, 256:0, 1024:0, 1024:1024, 1024:7168; global 51:1180, 128:0, 256:0, 1024:0 / 1024 / 3072 / 5120 / 7168 |
| oq / og | o projection + postnorm_add_rms + the next q (overlaps qkv; kept as the G26 cell) | T = 1, 51, 128, 256, 1024 |
| ffn (new) | the whole FFN block: decode moe_postnorm_add_rms2 + router + moe_dense_gateup_geglu + moe_dense_down_combine + moe_postnorm3_add_rms; prefill postnorm_add_rms + dense GeGLU + down + router + rmsnorm + moe_experts + postnorm3 | T = 1, 51, 128, 256, 1024 |
| head | final norm + lm_head on the last row + softcap (+ argmax in the decode graph) | 1 row |
| emb | embedding_q40_scaled | T = 1, 1024 |

= 5 x 4 row cells + 10 decode + 14 prefill attention + head + 2 embedding = 47 cells, each against the faster of the
two references (llama.cpp mirrors its E2E context: flash attention on, swa_full, no kv_rows, f16 KV, n_ubatch 512 --
L1 runs its graph at our chunk's rows, so a 1024-row cell is one 1024-row llama.cpp graph, at least as fast per token as
its two 512-row ubatches). moe / mlp stay as G26 sub-cells for diagnosis.

Floors (M2 Max: DRAM read 345-364 GB/s measured, matrix peak ~10 TF/s achievable, perf/device_peaks.json):
- Decode bytes per token (from the fold): experts 803 MB (8 of 128), attention q / k / v / o 552 MB, head 415 MB,
  dense MLP 301 MB, router 44 MB (f32), norms etc 74 MB = **2.19 GB of weights** + KV (sliding 25 x min(pos, 1024) x
  8 KiB = up to 210 MB; global 5 x pos x 2 KiB). Floor at 355 GB/s: **6.2 ms** at pos 128, **6.8 ms** at pos >= 1024,
  ~7.0 ms at 8192. Recorded TPOT 9.4-10.8 ms = 65-66 % of the floor's speed: the biggest headroom.
- Prefill: ~6.1 GFLOP per token in the matmuls (3.07 B active weights x 2, head excluded) + attention (sliding
  window 1024, global quadratic): 2048 tokens ~12.9 TFLOP -> **~1.3 s** at 10 TF/s (recorded TTFT 2.18 s, 59 %);
  8192 tokens ~59 TFLOP -> **~5.9 s** (recorded 9.54 s, 62 %).
