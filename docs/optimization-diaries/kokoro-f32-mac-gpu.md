# Kokoro-82M, f32, Mac GPU build (M2 Max)

Current state (2026-11-13): hybrid graph by design (docs/models/kokoro.md): ALBERT, F0/N predictor, decoder, generator,
iSTFT on the GPU; DurationEncoder / duration / shared LSTMs, TextEncoder, harmonic source, STFT on the CPU, overlapped
where the dependencies allow. app59f 49.0 ms e2e, GPU busy 40.8 ms. Goal model: #1 in every configuration
(tests/perf/test_dashboard_goals.py). Older Kokoro experiments: docs/impl-notes/winograd-conv.md, kokoro.md,
kernels/cpu/kokoro_lstm.cpp header (LSTM split per direction: tried 2026-11-01, slower in the kernel).

## 2026-11-13 · graph-break audit (I4.36) · bounded, no change
- Method: `prof-lokinfer run kokoro -d mac-gpu` (final IR 04-hoist-init + timeline), GPU idle gaps > 0.2 ms with the
  CPU kernels running inside each gap.
- Result: 4 gpu_to_cpu + 8 cpu_to_gpu syncs, 1 dim.read (the predicted durations -> frame count F: genuinely
  data-dependent), ~50 CPU kernels. GPU idle 8.2 ms of 48.9; one gap is 7.8 ms of it: right after ALBERT, while the
  CPU runs the duration path, and 6.6 ms of that gap is `lstm_bidir_f32_cpu` (then conv1d 0.5, gemm 0.3). Other gaps
  0.2-0.35 ms.
- Decision: the bound is ~7.8 ms (16 %) only if the duration LSTMs got much faster or moved off the critical path.
  The LSTM already runs both directions concurrently and a per-direction core split lost (2026-11-01). Not pursued now.
- Retry only if: a GPU LSTM (one threadgroup per direction, h in threadgroup memory, w_hh streamed from cache) can be
  shown faster than ~55 us per step at H = 256, or the duration path can overlap with GPU work (none independent today).
- Refs: I4.36, scratch graphbreaks.txt.

## 2026-11-13 · init time (load / first call) · `gpu.resident_at_load`
- Result: first call after load 138-144 -> 92 ms, load 45-50 -> 91 ms. Details: runtime-gpu.md.

## 2026-11-13 · keep-alive heartbeat · no regression
- app59f 49.05 ms (recorded 49.12).

## 2026-11-13 · arena slack (I4.33) · kept
- Arenas held 126 -> 86 MB for 80.5 MB of plans; app59f 48.9 ms (same); varying lengths: one-off regrowth spikes in
  the first pass only. Details: runtime-gpu.md.

## 2026-11-13 · fusion audit (I4.38) · nothing left to fuse
- wino_tf_snake 4.6 ms x48 (can't fuse: needs whole-output stats), channel_stats 0.68 ms x41 (fused into the producer
  was 8-24 % slower). Details: guide-details "General kernel fusion optimization".

## 2026-12-07 · v0.0.3 gate (app47m / app59f x1.025 / x1.021 vs v0.0.2) · in progress

- ABBA x4 today: next 46.19 / 48.55 ms vs the v0.0.2 build 46.22 / 48.70 (parity); both ~2 % above the tag values
  (45.21 / 47.75, recorded 2026-11-14). Serialized profile app47m: every kernel within 0.5 % between the builds.
- Gate (> 1 % = regression to fix) -> needs a real speedup. Biggest kernels: wino_mm_res / _stats / plain /
  _res_stats = 29.4 of 46 ms. Try 1: simdgroup_barrier(mem_none) scheduling fences around the fragment loads and the
  MMAs (the fix that recovered the Qwen encoder GEMMs in lkm::BlockMMA today). Result: NEUTRAL, reverted. ABBA vs
  v002 (same session): next+fences 47.89 / 50.51, 48.00 / 50.38, 47.84 / 50.38 ms vs v002 48.23 / 50.75, 47.99 / 50.14.
  The whole session ran ~4 % slower than the morning (both builds ~48 vs ~46.2 ms after hours of back-to-back GPU
  benches). Next: both builds after 120 s idle per run (the tag's conditions), then a real speedup if still > 1 %.
- Try 2 (analysis, no change): CPU sample of app47m (prof-lokinfer sample, 20 s): inside the LSTM recurrence
  cblas_sgemv ~1805 samples vs vvtanhf / vvexpf / memmove ~100 each -> the per-step w_hh GEMV is the LSTM cost.
  Microbench (dependent steps, H = 256): Accelerate sgemv NoTrans 8.5-10.4 us / step vs the NEON transposed gemvT4
  26.5-27.2 us -> Accelerate (AMX) is already the fast path; no cheap LSTM win. Search: no published M2 sgemv
  small-shape numbers (ruvllm notes NEON for small dims, not true here).
- Try 3: Winograd input transform with 2 tiles per thread (lk_wino_tf_lc RT = 2: 10 loads + snake activations for 2
  tiles instead of 12), opt-in wino.tf_rt. Same-build A/B: RT 1 46.52 / 48.68 ms, RT 2 48.02 / 49.89 and 47.98 /
  50.05 (+3 %). FAILED (occupancy, as RT 4 in round 1), reverted. Search: Winograd transform tuning papers (Yan PPoPP'20,
  Im2col-Winograd, WinRS) give no tiles-per-thread numbers for this kernel.
- Also measured: 120 s idle before a run does not restore the tag speed (v002 46.48, next 46.27 ms).
- Three local tries without a win -> back online before the next try (rule).
