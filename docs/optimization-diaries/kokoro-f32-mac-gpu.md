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
- Research (after 3 tries): MFA GEMM (48x48x24 tiles, ~6 threadgroups per core), threadgroup memory as the occupancy
  limit. Try 4: stage only the current Winograd group's B tile in threadgroup memory (13 KB -> 4.4 KB, opt-in
  wino.mm_bg; 2 extra barriers per group). Same-build A/B: off 46.67 / 48.76 ms, on 48.07 / 50.28 and 47.59 / 50.36
  (+2-3 %). FAILED: the extra barriers cost more than the occupancy gained. Reverted.
- Try 5 (structural, lossless): on the GPU build the TextEncoder (CNN + BiLSTM, ids only) ran on the CPU after the
  duration encoder, overlapped with F0 / N; moved before ALBERT's sync so it runs on the CPU while the GPU runs
  ALBERT (the runtime commits GPU work asynchronously before a CPU kernel). Opt-in LOKINFER_KOKORO_TE_EARLY;
  bit-identity check + ABBA x2 queued. Parallel online research pass on Metal GEMM tiling for the Winograd GEMMs.
- Research pass (agent, sources read): Turner's M1 Max sgemm gist (no threadgroup memory, direct simdgroup loads
  48x48x8: 7523 GFLOPS vs 6966 with async copy 48x48x24), tinygrad extra/gemm/metal_matmul.py (no threadgroup
  memory, 4x4 accumulators per simdgroup), MLX steel default for M2 Max (64x64x16, 2x2 simdgroups, 4x4 fragments),
  llama.cpp mul_mm (fragment-contiguous threadgroup layout), MFA (6 threadgroups / core with 32-bit operands),
  Apple forum 780112 (32 KB vs 8 KB threadgroup memory: 250 vs 400 GFLOPS on M1 Max). Ranked lever 1: read the
  weights straight from device memory, stage only the transformed input.
- Try 6: wino.mm_bd (opt-in): U fragments loaded from device memory (row-major U: a simdgroup's 4 fragments of one
  k row = 128 contiguous bytes), Bs dropped (threadgroup memory 15.7 -> 2.7 KB), same MMA order (bit-identical).
  Build + bit-identity + ABBA x2 queued after try 5.
- Try 5 result: bit-identical audio (word / app47m / app59f), but slower: off 46.68 / 49.18 ms, on 47.49 / 50.06 and
  47.49 / 49.63 (+1-2 %). The CPU TextEncoder is longer than the GPU ALBERT, so it delays ALBERT's sync and the
  duration encoder, and the later F0 / N GPU work loses the CPU work it was hiding. FAILED, reverted.
- Try 6 result: bit-identical (word / app47m / app59f). ABBA so far: off 46.50 / 48.62 ms, on 45.69 / 47.89 and
  45.57 / 47.98 (-1.6 to -2.0 %). WIN in progress (the first lever that moves these kernels). Try 7 queued:
  wino.mm_bd = 2, the transformed input V read from device memory too (no threadgroup memory, no barriers; Turner's
  no-threadgroup M1 sgemm was the fastest), A/B vs bd = 1.
- Try 6 full ABBA x2 (same build): bd 0 app47m 46.50 / 46.39 / 46.29 / 46.40, app59f 48.62 / 48.61 / 48.49 / 48.46;
  bd 1 app47m 45.69 / 45.57 / 45.80 / 45.65, app59f 47.89 / 47.98 / 48.10 / 48.17 ms -> medians -1.6 % / -1.0 %.
  vs the tag gate (45.66 / 48.23): app59f clears, app47m on the line -> more needed.
- Try 7 (wino.mm_bd = 2: V fragments from device memory too; no threadgroup memory, no barriers in the K loop):
  bit-identical. Same-build A/B vs bd 1: bd 1 44.56 / 47.17 ms, bd 2 41.51 / 44.03 and 41.37 / 43.29 (-7 %).
  WIN: the staging round trip + 2 barriers per 16-wide K step were the bottleneck, not DRAM (U 64 KB per point and
  the V rows stay in cache). Default on the Mac (bd 2, compile-time per device as kokoro_lc's GEMM defaults), 0 on
  the iPhone (unmeasured). 16-tile (small grid) variants added. New test test_wino_mm_bd_bit_identical (0 / 1 / 2).

## 2026-12-12 · harmonic source phase in double (accuracy fix, iPhone app47m)

- The last red test of the normal suite on the iPhone was `test_free_running_durations_match[app47m]`: 36.7 dB vs the
  f64 golden (limit 37.45; accepted since 11-07). The user asked to fix it.
- Per-stage diagnostic vs the f64 model (golden_audio now also returns F0 / N / asr): every input to the decoder was as
  accurate as torch f32's (F0 122.8 vs 122.7 dB), but the audio lost 3 dB inside the generator. The STFT phase of the
  harmonic source had ~100 bins flipped by 2 pi vs f64, in torch f32 as well.
- Torch experiment (f32 model, only m_source in f64): audio 40.5 -> 52.9 dB (app47m), 43.6 -> 66.7 (real_speed125).
  The f64 phase cumsum is the usual NSF fix (Amphion sine_excitation.py, SingingVocoders nsfunivnet.py).
- Kernel change: phase table, rad (f0 * h / sr mod 1), x300 interpolation weights and the sine's reduction by pi all in
  double (`sin4FromDouble`); only the reduced argument goes to the f32 polynomial. Each piece mattered: the double table
  alone gave 37.8 -> 41.6 dB; the double weights (l0 + l1 missed 1 by ~6e-8, x 1e6 rad) took it to 51.8.
- Audio SNR vs f64, iPhone CPU path: app47m 51.7 dB (torch f32 40.5), real_speed125 48.7 (45.1), real28 75.0 (36.3),
  rand510 39.7 (26.8). Mac: app47m 51.8, app47f 58.3. Kernel time unchanged on the Mac (0.213 -> 0.212 ms at 274
  frames, 3 s of runs each, new / old / new).
- The kernel was bit-exact with torch f32 before; its tests now compare with the float64 module (same 2e-6 bound).
- Open lead: LOKINFER_KOKORO_LSTM_T (faster LSTM GEMVs) was rejected on 11-07 for moving app47m below the limit; that
  sensitivity came mostly from this phase, so it can be re-measured.
