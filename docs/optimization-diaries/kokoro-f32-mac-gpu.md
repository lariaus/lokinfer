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
