# Qwen3-ASR phase 2: GPU forward-pass performance (design notes)

> Profiling tools: `tools/prof-lokinfer` (Rust) is the profiler; `tools/prof-lokinfer-legacy` is the Python tool it replaced (the same commands and run format, kept as the reference of the parity tests); see [docs/profiling.md](../profiling.md) "Two profilers".

Phase 2 (2026-11-09 .. 11-10) optimized the GPU forward passes (encoder, prefill, decode) on the Mac (M2 Max) and the
iPhone (A20 Pro), without changing the end-to-end pipeline (that is phase 3). Plan and per-item verdicts:
docs/todo.md "Qwen3-ASR phase 2"; diary: docs/worklog.md; results table: docs/models/qwen3-asr.md "Phase 2".
This note records the decisions and why, by area, with pointers to the detailed docs.

## Method

- Speed of light first: every kernel's compulsory bytes and FLOPs against measured device peaks
  (perf/device_peaks.json: Mac 375 GB/s / 10 TF/s, iPhone 112 GB/s / 9.0 TF/s), in `prof-lokinfer run`.
- Every change is decided in-model, never from a microbench alone: alternating variants in one process
  (`prof-lokinfer tune`, runtime settings) or alternating rebuilds; device A/Bs alternate loaded models in one
  session. Microbenchmarks repeatedly disagreed with the model (cache-warm weights, missing prologues): w12 GEMV
  prefetch (−37 % micro, +6 % in-model), SLC-warm GEMVs (−20 to −60 % micro, prefetching them +3 %), the w12 unpack
  (+0.04 ms micro, 10 ms in-model).
- Tooling built for it: speed-of-light report, per-dispatch GPU times (`--dispatch-times`, Mac + iPhone), per-kernel
  GPU counters (`prof-lokinfer counters`), full-speed runtime overhead (`prof-lokinfer overhead`, Mac + iPhone),
  runtime settings with tuned per-model values (docs/runtime.md "Runtime options").

## Decode (bandwidth-bound)

- Lossless 12-bit weights (w12; docs/kernels/gemm.md): bf16-origin f16 weights fit 12 bits except 0.12 % (exact
  corrections). Decode −15 % Mac / −20 % iPhone; the tied embedding / LM head too (another −3 % / −6 %). The iPhone
  decode now runs at its bus limit (103–111 GB/s); the Mac at ~275 GB/s overall (LM head 99 % of SOL).
- Decode attention: auto split count (ceil(n / 128) splits, at most 16): −5.3 % at C = 15,600.
- What did not help (all measured): GEMV tile shapes, vector / two-step loads, fused rmsnorm (two designs), removing
  dispatches (no-combine attention, fused QK-norm bound), SLC prefetch during attention, more keys in flight.
  Lesson: on the M2 Max, dispatch and barrier counts are not a cost in this regime; bytes are.

## Prefill / encoder (compute-bound)

- Steel f16 GEMMs at 7–8 TF/s are faster than MPS on every Qwen shape; tile tuning found no better default.
- iPhone: tensor-op (Metal 4 `matmul2d`, MLX's `_nax` layout) flash attention (prefill 300 s −8 %, recorded −15 %
  with other changes) and a tensor-op GEMM reading the 12-bit planes directly for short prompts (prefill 2 s −35 %).
- w12's prefill cost is the whole-model unpack (Mac 10 ms, iPhone 41 ms per call); above 112 rows on the iPhone and
  50 on the Mac the unpack + f16 GEMM path stays (the direct kernels re-unpack B per row tile). The Mac direct GEMM
  adds the w12 corrections after the K loop (2026-11-11: −10..−15 %; with BK 64 it wins up to ~50 rows: prefill 2 s
  −10.5 % GPU busy).
- Encoder: conv1 with 8 channels per thread (−4.7 %), im2col 16 bytes per thread (−2 %), layernorm in registers
  (−1 %); implicit-GEMM conv bounded at ~0.5 %.
- Mac prefill attention (long contexts): six variants measured, none faster; then MLX steel_attention's register /
  ALU savings as `lko_flash2` (2026-11-11): 16-key tiles win past 2048 keys (prefill 1200 s −0.3..−4.8 % over 4
  alternating pairs), applied there by a rule on keys.
- Autotuning (2026-11-11, docs/autotuning.md): per-shape tune rules and a tuner (explicit / local / random / sweeps
  with alternating rounds, pruning, budgets); re-checks of the hand-picked settings found two iPhone rules and the
  Mac ones above, and confirmed the rest.

## Runtime / compiler / remote

- Commit growth (macOS), small inputs copied (no residency churn), scratch buffers planned by the compiler (decode
  attention partials), multi-entry graphs (`lk.compile_multi`, init CSE, remote ENTRY), one GPU wrap per constant
  memory per process (fixed an iPhone GPU timeout with several models over the same weights), threadgroup-size guard
  (an oversized dispatch now fails instead of silently doing nothing), streamed big uploads on the remote server.
- Bugs found by measuring: a test fixture leaking device models (intermittent iPhone timeouts), profiler stamps lost
  at iOS work-budget commits and above Metal's 4096-timestamp heap, battery-throttled dashboard rows (perfdb guard).
- Decode dispatch count, a third time (2026-11-11): the rmsnorm dispatches' bound is 3-6 %, but whatever replaces them
  (a device-scope fence + counter in the producer, or partials summed per consumer simdgroup) costs as much
  (`f16.rms_ss`, opt-in).
