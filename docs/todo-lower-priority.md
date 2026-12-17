# lokinfer: lower-priority todo (one day, not now)

Work that is real but parked: the user's priority is the GPU (Mac + iPhone; user, 2026-11-14: "remember GPU is what
matters", "dont worry about mac CPU"). Items move here from docs/todo.md when deferred, and back when picked up.

**Rule for every item in this file (user, 2026-11-14):** write it so someone who wasn't there can pick it up cold:
- **Issue:** what is slower / wrong / missing, with the numbers (ours vs the baseline, device, case, date measured).
- **Why it was parked:** who decided, when, and why.
- **What needs to change:** the code paths / kernels / settings involved, and what is already ruled out.
- **How to measure:** the exact bench / profile / test commands and the protocol (cool-down, rounds).
- **Search online first:** the specific projects, kernels, issues or papers to read before writing code.
- **Done when:** the target that closes it.

---

## L1. Mac CPU decode 2 s / 10 s vs llama.cpp (was I4.61)

- **Issue:** on results.html, Qwen3-ASR Mac CPU decode 2 s and 10 s are the only Qwen rows where a measured baseline
  is ahead: lokinfer 29.86 / 30.46 ms vs llama.cpp CPU 29.82 / 30.25 ms (+0.1 / +0.7 %), rows as of 2026-11-14 (ours
  recorded 2026-11-07, llama.cpp's earlier). Every other CPU decode row is ours.
- **Why parked:** user, 2026-11-14: "dont worry about mac CPU" / GPU is what matters. The gap is noise-level.
- **What needs to change:** first nothing - re-measure. If a gap remains: the CPU decode GEMV path for f16 [K, N]
  weights (kernels/cpu, the decode GEMV streaming work of 2026-11-07, docs/models/qwen3-asr.md "CPU decode GEMV
  streaming (Mac)"); thread count / pool hand-off per step; llama.cpp's NEON / SME f16 GEMV structure.
- **How to measure:** both engines interleaved with the cool-down: `LOKINFER_BENCH_COOL_S=8
  bench/llama_compare/ab_llama.sh OUT 3 "decode 2s" "decode 10s"` adapted to `--device cpu` (the lokinfer side of
  ab_llama.sh is `bench_qwen3asr.py --device gpu`: switch it to cpu), Mac on AC, display asleep, nothing else running.
- **Search online first:** llama.cpp ggml-cpu f16 mul_mat / GEMV NEON and SME paths (source), KleidiAI f16 GEMV kernels,
  Apple's AMX / SME2 f16 matrix-vector throughput posts.
- **Done when:** both rows ours under the same protocol, or documented as a tie within noise.

## L2. iPhone CPU small convnets vs ExecuTorch XNNPACK (deferred by the user 2026-11-03)

- **Issue:** iPhone CPU, small models, lokinfer vs ExecuTorch XNNPACK (measured 2026-11-03): MobileNetV2 N=1 1.61 vs
  1.49 ms, N=8 8.58 vs 7.92 ms; DCGAN D N=1 0.18-0.28 vs 0.19 ms; ResNet-18 N=8 18.96 vs 18.67 ms. (MNIST was in the
  original list too.)
- **Why parked:** user, 2026-11-03 (deferred), and CPU is low priority (guide: "Put less effort on CPU"; 2026-11-14:
  GPU is what matters).
- **What needs to change / what is known:** the gap is spread over ~35 kernels of 50-100 us each, not one hot spot. It
  is NOT the GEMM math: single-threaded Accelerate (AMX) runs MobileNetV2's pointwise shapes (K = 16-144) at
  500-1000 GFLOP/s (M2 Max microbench, 2026-11-01), so a NEON micro-kernel would be slower. Suspects: per-kernel fixed
  costs (thread-pool hand-off, separate im2col / epilogue passes), memory traffic between unfused depthwise / pointwise
  layers. Profile per-kernel time vs FLOPs on the phone before changing anything; then candidates are fusing dw + pw
  (+ bias / ReLU6) into one pass, fewer pool hand-offs per layer (whole-layer tasks), and XNNPACK-style packed weights.
- **How to measure:** `prof-lokinfer run mobilenet_v2 -d iphone-cpu` (and resnet18 / dcgan_d) for the per-kernel table;
  the dashboard benches for the rows (docs/benchmarking.md; iPhone cooled per case).
- **Search online first:** XNNPACK's conv / depthwise micro-kernels (source + design docs), the ExecuTorch XNNPACK
  delegate's partitioning, KleidiAI SME2 conv / igemm kernels, Arm's posts on SME2 convs, ncnn / MNN ARM conv tricks
  (winograd F(6,3), packing), issues on small-batch conv latency.
- **Done when:** each listed row ours (or within the dashboard's 5-10 % band for these breadth models, docs/todo.md goals).

## L3. Exact NFC for the tokenizer encode (non-English context prompts)

- **Issue:** `src/speech/tokenizer_encode.cpp` normalizes text with CoreFoundation's NFC when it has code points
  >= U+0300 (anything below is returned as is, which covers English). HF `tokenizers` 0.23.3 (the reference) uses the
  `unicode-normalization-alignments` crate with **Unicode 9.0** tables; CFStringNormalize follows newer Unicode and has
  bugs (research 2026-11-14 on 2.8 M strings: HF differs from current Unicode in ~36.8 k cases, all with characters
  added after 9.0, none below U+0590; CF drops a combining mark in some cases, mangles some supplementary code points,
  misses a Kannada composition). Encode only serves the optional `context` (hotwords) prompt.
- **Why parked:** phase 3 v1 is English only (user, 2026-11-06); English never reaches the CF path. Decided by me
  (autonomous run, 2026-11-14 night).
- **What needs to change:** own NFC (canonical decomposition, combining-class reordering, composition with the
  exclusions) with tables generated from the Unicode 9.0 data files (UnicodeData.txt, CompositionExclusions.txt,
  DerivedNormalizationProps.txt from unicode.org/Public/9.0.0/ucd/) by a script like tools/gen_unicode_tables.py, the
  Unicode version as a parameter (HF tokenizers 1.0, at rc.4, moves to Unicode 16).
- **How to measure:** tests/python/test_speech_tokenizer.py's encode fuzz with a hostile alphabet (combining marks,
  Hangul jamo, Indic scripts, characters added after Unicode 9.0) against the venv's HF tokenizer; zero mismatches.
- **Search online first:** the unicode-normalization-alignments crate source, Rust unicode-normalization's
  generator (scripts/unicode.py), utf8proc's NFC implementation, the 2.8 M-string corpus method of the research notes.
- **Done when:** the hostile-alphabet fuzz matches HF exactly.

## L4. Gemma 4 31B lossy levers: half accumulation, quantized KV cache (parked by the user 2026-12-15)

- **Issue:** two speedups that change the numerics. (1) Chunked half accumulation in the Q4_0 prefill GEMMs: on Llama
  (acc16, KCH 2) -19..-21 % GPU energy and -5 % time, error 4.8e-4 vs 7e-5 with f32 accumulators; prefill 2048 runs
  power-limited (1220-1246 MHz at ~43 W), so the energy saving would turn into speed there. (2) A quantized attention /
  KV cache (e.g. q8): halves the KV bytes read per decoded token (sliding layers read ~840 MB of f16 KV per token at
  C >= 1024; attention 5.5 ms of ~58 ms at C=1024, more at C=16384 on the global layers).
- **Why parked:** user, 2026-12-15 08:57: lossless only ("no half precision accumulation, no quantization", "no
  quantize the attention cache"); keep the idea, may revisit "in months". llama.cpp and MLX default to f32
  accumulation and f16 KV, so either lever changes accuracy relative to the references.
- **What needs to change:** (1) the Q4_0 GEMM accumulators (kernels/gpu/f16_fused.metal Q4_0 GEMM family, chunked
  f16 partials added into f32 every KCH steps), opt-in setting; (2) a q8 KV layout for the sliding ring and the global
  linear caches (attention_g4_dec / lk_g4_attn_dec_mma / flash prefill readers, the KV writers). Never default-on.
- **How to measure:** accuracy first (tests/models/test_gemma4.py goldens: logits rms + greedy tokens), then L2
  `bench/models/bench_gemma4.py --case ... --opts JSON` A B A B with scripts/mac_wait_cool.py.
- **Search online first:** llama.cpp KV cache types (-ctk / -ctv q8_0) and their perplexity reports, MLX quantized KV
  cache (mlx-lm kv_bits), KIVI / KVQuant papers, half-accumulation error studies for GEMM (Llama diary 2026-12-01).
- **Done when:** the user decides to enable them (opt-in), with the accuracy cost measured and documented.
- Details: docs/models/gemma4.md "Parked lossy levers".

## L5. Mac Llama 3 8B: wider margins at all three levels (user, 2026-12-06: "good but could be better")

- **Issue:** the Mac 8B card is #1 everywhere but by thin margins: answer-long TTFT x1.05, decode TPOT x1.06-1.07 (at
  the bandwidth floor), L2 decode C=4096 x1.01 (as of 2026-12-06). E2E TTFT vs the forward pass: answer-long 579 vs
  411 ms, chat-short 263 vs 208 ms (render / tokenize / first emit < 1 ms; idle gap +7 ms, not it; prefill right after
  a 1024-token decode runs under the post-decode power cap).
- **Why parked:** the user accepted the Mac 8B result (2026-12-06, "Great, I love it") and asked for this as a later
  pass, after the iPhone 1B levels; the Llama phase was closed and archived 2026-12-07.
- **What needs to change:** start from the thinnest cells; the TTFT-vs-forward-pass gap (post-decode power state)
  first. Own kernels only (no MLX code; docs/impl-notes/mlx-provenance-audit.md).
- **How to measure:** L1 `bench/external/ab_gpu_time.py` (MODEL=llama3), L2 forward-pass A B A B, L3 E2E sessions
  (docs/benchmarking.md); scorecard method in docs/impl-notes/llama3-8b-mac-l1-scorecard.md.
- **Search online first:** MLX / llama.cpp prefill GEMM and attention changes since mlx 0.32.5 / llama.cpp b12845,
  BaseRT (arXiv 2607.00501) decode techniques, the Metal 4.1 tensor path on M-series (arXiv 2606.12765).
- **Done when:** every Mac 8B scenario #1 by a clear margin at all three levels (recorded).

## L6. iPhone GPU fixed per-call latency on small models vs MLX Swift (deferred by the user 2026-11-03)

- **Issue:** on small models the iPhone GPU per-call fixed cost (command buffer setup, dispatch, sync) is behind MLX
  Swift; it dominates when the kernels themselves are short.
- **Why parked:** deferred by the user 2026-11-03.
- **What needs to change:** the iPhone runtime's per-call path (command buffer reuse, encoder count, residency, the
  host wait); measure before changing.
- **How to measure:** `prof-lokinfer run -d iphone-gpu` / `trace` on a small model's forward pass (per-call wall vs
  kernel sum = the fixed cost), against MLX Swift on the same model (bench/ios baselines).
- **Search online first:** MLX Swift's eval / command buffer handling, Metal command buffer reuse / indirect command
  buffers, Apple's "reducing CPU overhead" Metal guides.
- **Done when:** the small-model per-call latency matches or beats MLX Swift on the iPhone.

## L7. w12 dequantizing GEMM that costs ~nothing at M = 100-2048 (12-bit lossless weights)

- **Issue:** Qwen's 12-bit lossless weights (w12) save memory (-0.8 GB) and give decode -15 %, but the prefill GEMMs
  at M = 100-2048 pay for the dequant; w12 has been opt-in (off by default) since 2026-11-13 (user).
- **Why parked:** w12 made opt-in by the user 2026-11-13; this item would make it cheap enough to be the default.
  2026-11-10 status: the iPhone tensor-op direct GEMM covers up to 112 rows.
- **What needs to change:** a direct w12 GEMM loader that dequantizes in the tile load (as the Q4_0 GEMM loader does:
  at 128 rows the Gemma 4 Q4_0 GEMM runs at 86.6 % MMA utilization vs 87.2 % for plain f16, 2026-12-17), Mac then
  iPhone; then w12 as the Mac default if it ties f16 at prefill.
- **How to measure:** L1 races at M = 100 / 512 / 2048 vs the f16 GEMM (ab_gpu_time / iphone arms), L2 prefill A B A B.
- **Search online first:** MLX qmm loaders, llama.cpp mul_mm dequant-in-loader, Marlin / Machete / FLUTE, CUTLASS
  mixed-input GEMM.
- **Done when:** w12 prefill ties f16 at M = 100-2048 on both devices and the user agrees to make it the default.

## L8. Qwen phase 3: encoder + generate graphs as one multi-entry executable (deferred 2026-11-14)

- **Issue:** the encoder and generate graphs compile as separate executables, each with its own arena; one
  multi-entry executable with a shared arena would save memory (<= 56 MB of ~3.6 GB, measured 2026-11-14).
- **Why parked:** deferred by me (2026-11-14): small saving for the work.
- **What needs to change:** I4.32 / phase3-plan.md F6: the compiler / runtime multi-entry support and the shared
  arena; the Qwen model wiring.
- **How to measure:** peak GPU memory of a full transcription (LOKINFER_TEST_MEMLOG), plus the usual Qwen E2E tests.
- **Search online first:** multi-entry executables in other runtimes (TVM VM, ExecuTorch multi-method programs,
  Core ML multi-function models).
- **Done when:** one executable serves both graphs, memory drops by the measured amount, tests green.

## L9. Qwen phase 3 P7: lockstep batched decode of split passes (parked 2026-11-15)

- **Issue:** long audio is split into passes that decode one after another; decoding them in lockstep as a batch
  would use the GPU better.
- **Why parked:** 2026-11-15: only audio longer than ~5 min (iPhone) / ~20 min (Mac) is split, so it rarely matters.
- **What needs to change:** the Qwen generate loop (batched decode across passes, per-pass KV caches and stop
  conditions).
- **How to measure:** wall time of a > 20 min (Mac) / > 5 min (iPhone) clip, before / after.
- **Search online first:** mlx-audio PR 783, transcribe.cpp run_batched_step_loop, MLX issues 4265 / 4819, mlx-lm
  PR 443.
- **Done when:** split-audio transcription is measurably faster with identical text.

## L10. Qwen phase 3 P10: iPhone sustained bench, signposts (parked 2026-11-15, tooling only)

- **Issue:** no sustained (long, thermally loaded) iPhone benchmark for speech-to-text, and no os_signpost markers
  for profiling it in traces.
- **Why parked:** 2026-11-15: tooling only, no user-facing gain.
- **What needs to change:** a sustained-run mode in the iPhone bench scripts; signposts around encoder / decode
  stages in the runtime.
- **How to measure:** the new bench itself (repeatable numbers across runs).
- **Search online first:** antirez qwen-asr last-layer pruning, WhisperKit sustained benchmarks, macmon.
- **Done when:** a sustained iPhone run reports stable per-stage times and the stages show up in traces.

## L11. Qwen speech-to-text: later features and speed modes

- **Issue:** not done yet: speed modes as their own category (splitting with parallel / batched passes, speculative
  decoding); iPhone binding, the english-practice switch, timestamps, VAD, other languages, cold start.
- **Why parked:** phase 3 v1 scope was English, Mac + iPhone transcription (user, 2026-11-06); these came after.
- **What needs to change:** each feature as its own step (docs/how-to-port-model.txt style), starting with whichever
  the user picks.
- **How to measure:** per feature (E2E transcription tests, latency for cold start / speculative decoding).
- **Search online first:** per feature (e.g. WhisperKit timestamps / VAD, speculative decoding for ASR, Qwen3-ASR
  multilingual notes).
- **Done when:** each picked feature ships with tests.
