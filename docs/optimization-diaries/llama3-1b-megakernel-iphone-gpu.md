# Llama 3.2 1B Instruct, f16, iPhone GPU: decode megakernel (phase K, experimental)

Current state (2026-12-13): K1 infrastructure done (option-gated library, persistent pipelines, grid barrier, smoke
op, tests on Mac + phone). Next: K2 A20 Pro microbenchmarks. Baseline to beat: lokinfer's graph decode 20.05-22.53 ms
per token (docs/megakernels/llama3-1b-iphone-plan.md section 1). Docs: docs/megakernels/.

## 2026-12-13 · K1 infrastructure + smoke persistent op · done
- Research: CMake's built-in `WHOLE_ARCHIVE` link feature maps to `-force_load` on Apple
  (https://cmake.org/cmake/help/v4.0/variable/CMAKE_LINK_LIBRARY_USING_FEATURE.html). I chose an OBJECT library
  instead: it always links every object, with no linker flag. Apple's `optimizeForPersistentKernel` page: it can't be
  combined with `forwardProgressUsage = weak`; size the grid with `recommendedPersistentThreadgroupsPerGrid`
  (https://developer.apple.com/documentation/metal/mtlcomputepipelinedescriptor/optimizeforpersistentkernel).
- Built: `megakernels/` (OBJECT lib + megakernels.metallib, option LOKINFER_BUILD_MEGAKERNELS OFF), `mk_grid.h`
  (bounded-spin grid barrier, timeout flag, the last group resets the sync buffer so back-to-back runs start clean),
  `mk_pipeline` (own metallib next to lokinfer.metallib, persistent descriptor, cached PSOs), smoke op
  `mk_smoke_gpu`, pytest category `megakernels` (`--run-megakernels`), Catch2 checks in lokinfer_unit_tests / LokiHost.
- iPhone: recommended grid = 21 x 1024 threads for the smoke pipeline (the 2026-11-30 GEMV probe got 7: the count
  follows the pipeline's registers, so K2 measures it for the real kernel). 25,600 grid barriers over 200 runs, 0
  errors, 0 timeouts.
- Mac M2 Max: recommended = 0, and 2 groups deadlock until the bounded spin gives up (the second group is scheduled only
  after the first leaves). Fallback 1 group: Mac runs are functional checks only.
- Lesson: never assume co-residency off Apple11; every wait must stay bounded. The timeout flag turned a would-be hang
  into a clean test failure on the Mac on the first try.

## 2026-12-13 · K2 A20 Pro measurements: how much a megakernel can win here · done (finding)
- Research: no public grid-barrier or dependent-dispatch timings for Metal 4 / Apple10-11 (searched: Apple docs,
  WWDC25 Metal 4 sessions, forums, a cross-vendor barrier study arXiv 2607.26506 that reports only ratios). DRAM spec of
  the A20 Pro from press reports: 96-bit LPDDR5X-9600 = ~115.2 GB/s (Apple: "+50 %").
- Method: the existing bench/kernels/persistent_probe.mm (LokiHost `--run-probe`, 100 runs per variant, GPU time; raw
  rows perf/megakernels/k2-persistent-probe-iphone-2026-12-13.jsonl) + `prof-lokinfer run llama3_1b_decode_tio -d
  iphone-gpu -c "decode C=n"` (new target name for the recorded token-io graph) at C = 128 / 1536 / 8192.
- Result: barrier ~= dispatch (1.70-1.75 vs 1.81-1.84 us per tiny op); 32 dependent GEMVs at 1B layer shapes 110.3
  GB/s as dispatches vs 111.3 as one persistent grid (+0.9 %); prefetch-before-wait and atomic_wait: no gain. lokinfer's
  GEMVs: 110-112 GB/s, = the measured DRAM ceiling. Step: GEMVs 17.5-17.6 ms, certified head 2.0, attention 0.18 / 0.74
  / 2.71, idle 0.18-0.27 ms (e2e 19.97 / 20.53 / 22.49).
- Decision: the realistic target is -3..-4 % per decode row (idle + attention latency + head tail + the ~1 % chain
  gain), >= 98 % of the bytes / 111.5 GB/s floor. Mac-measured levers (68 % chain efficiency, +16 % stream shape) do
  not exist on the A20: the A20's dependent dispatch chain is already at ~96 % of DRAM spec.
- Also: results.html's C=1536 22.04 ms is not reproduced (20.53 today, same KV capacity) -> megakernel vs graph only
  interleaved in one session.

## 2026-12-13 · K3 task bodies + validator · done
- Research: an agent read the public megakernels' task bodies and validators (Hazy low-latency Llama, the Metal ones,
  AutoMegaKernel's validate(), MPK's checks). Findings used: per-unit fixed-order reductions (Hazy's down-projection
  residual uses atomics, so it is not deterministic; ours never does), the all-join + read-after-write rules, and the
  gap nobody covers: exactly-once output coverage. The Apple-focused projects chose separate dispatches after measuring
  in-kernel barriers no cheaper than dispatch boundaries, which matches K2.
- Built: a unit = one 256-thread threadgroup of the graph kernel it replaces (rmsi GEMV ks8x1, the fused hd64 decode
  attention with TR / splits, combine, ks8x1 GEMV + residual, embedding row, final rmsnorm); bodies copied under the
  same `fp math_mode(safe)` / `contract(off)` pragmas; the attention schedule (splits, TR) computed from pos on the GPU
  with the graph's rule constants; activations through `coherent(device)` pointers. Debug op stops after any phase and
  dumps the scratch.
- Result: bit for bit with the graph at every context on the first build (Mac 1 group, iPhone persistent grid); a
  sanity check confirmed the data is real (outputs non-zero, context-dependent where they should be).
- Decision: v0 keeps the certified head as the graph's op after the megakernel (its remaining loss is ~0.14 ms; moving
  it inside is lever 6).
