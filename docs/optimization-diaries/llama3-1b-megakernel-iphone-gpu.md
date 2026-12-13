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

## 2026-12-13 · K4 megakernel v0, the full step · done (correct; x0.50-0.53 of the graph)
- Research: an agent read the public megakernels on grid sizing, first-step losses, validation and timing (Hazy "No
  Bubbles" / TP follow-up, MPK paper, Cohere's post, AutoMegaKernel, lithos-metal's Apple design doc, Apple forums);
  searches on iOS GPU timeouts for persistent work (GPU progress-model paper arXiv 2109.06132: iOS has an undocumented
  watchdog; embla-metal issue #12: iPhone "progress timeout" on one long command buffer) and on dynamic caching (Apple
  tech talks 111375 / 111431: many live registers + stack spills thrash, the GPU lowers occupancy).
- Built: python/lokinfer/megakernels/llama3_1b.py (the decode graph: megakernel + the certified head), level 5-7 tests
  on the real weights (token, normed row, KV, poisoned KV, repeats, alternating inputs, golden greedy), the A/B tool
  bench/megakernels/ab_mk_iphone.py, runtime settings mk.groups / mk.spin / mk.layers_per_dispatch (K6 v1: mk.phases_per_dispatch) / mk.variant, the
  pipeline's group counts on stderr, a barrier-timeout counter reported as an op error.
- Mac: everything bit for bit at once (1 threadgroup, correctness only). iPhone: GPU timeout on every full step.
  Diagnosis, in order:
  1. Replay suspected (the address table is params data, frozen by gpu.replay) -> guard added, but replay is off by
     default: not the cause.
  2. Bisect by layer count on a fresh LokiHost each time: 2 layers ran, 3+ timed out, with distinct or repeated weights
     -> not data / addresses. Timing the 2-layer run: 317 ms. One layer was 138 ms: a step needed ~2 s and iOS killed
     it. (A failed run leaves LokiHost's queue broken: relaunch the app before the next probe, or every later probe
     fails too -- the first bisect misread "1 layer fails" that way.)
  3. Per-phase stops: every GEMV row cost ~90 us per resident group whatever its bytes (down = 4x O's bytes, same time).
     metal regs: 128 GPRs + spills (the attention body); without it 69 GPRs, recommended grid 28 instead of 14, 2-4x
     faster but still ~55 us per row. 56 groups: 2.7x faster than 28; 112: deadlock. The GPU stayed at its maximum
     performance state (xctrace) -> latency, not clocks: the graph's one-row-per-threadgroup unit hides its latency chain
     (stage x, 2 threadgroup barriers, cross-simdgroup join) only with thousands of threadgroups in flight.
  4. Rewrite: one SIMDGROUP per row, replaying the graph kernel's 8 slices (same lane mapping and per-thread order,
     simd_sum per slice, slices summed in index order) = the same bits with no barrier; the activation staged once per
     phase in threadgroup memory, the RMS scale once per group per phase. One layer 138 -> ~2.7 ms; all tests bit for
     bit on the phone.
- Result: correct everywhere; 37.2 / 40.4 / 42.4 ms vs the graph's 19.9 / 20.4 / 22.4 at C = 128 / 1536 / 8320 (x0.50 -
  0.53, spread <= 1.7 %). ~66 GB/s effective.
- Decision: no E2E record (K5) until a version beats the graph. Next levers by evidence: grid size / threadgroup shape
  (the recommended 14 x 256 is far below the 56 that ran), the attention body's registers (128 -> 69 GPRs without it),
  layers per dispatch, then weight prefetch.
- Lesson (general): a task body copied from a high-occupancy kernel is NOT a good persistent task; persistent tasks
  need many independent loads in flight per resident simdgroup and no intra-task threadgroup barriers.

## 2026-12-13 · K6 v1 (grid, dispatch length, residual staging) · x0.50 -> x0.94-0.97 of the graph
Reference arm = lokinfer's existing 1B iPhone decode graph (build_generate opt, token-io, iphone-gpu options: the graph
behind the recorded results / E2E rows), unchanged; A/B in one LokiHost session (bench/megakernels/ab_mk_iphone.py).
- Grid / dispatch sweep at C = 1536 (perf/megakernels/k6-v1-sweep-iphone-2026-12-13.jsonl): groups 14 / 21 / 28 at 2
  layers per dispatch 40.4 / 29.0 / 25.8 ms, 42+ deadlocked; 1 layer per dispatch 27.8 ms at 14 groups (2 layers
  40.4, 4 layers 53.5): long persistent dispatches get slower; splitting below a layer (3 / 2 / 1 phases) no gain.
  -> `mk.phases_per_dispatch` (flat phase index), default 6 = one layer; the last phase of a dispatch skips its grid
  barrier (the boundary orders it).
- Per-phase cost tool: `mk.skip_phases` (work skipped, barriers kept; timing only) + `ab_mk_iphone.py --normed` (no LM
  head: the certified head's cost depends on the data, so garbage rows timed the head -- skipping attention read
  +10 ms with the head, -1.3 ms without). Megakernel alone 25.76 ms: qkv 1.85 (floor 1.83), attention 1.31, O 5.0
  (floor 1.22), gate/up 11.35 (floor 9.76), down 7.2 (floor 4.88), sync + embed + norm 0.61.
- O and down were the phases reading the residual h[row] through a coherent(device) pointer once per row (lane 0, after
  the reduction). Tried first: ping-pong h / h2 (read and write in different buffers): no change -> not line
  contention. Then the residual staged once per phase in threadgroup memory (legal thanks to the ping-pong): O 5.0 ->
  1.23, down 7.2 -> 4.91 ms, both at their floors; megakernel 25.76 -> 19.63 ms. **A coherent(device) load on the
  critical path of every row costs ~10 us on the A20 Pro; bulk-stage instead.**
- After it, bigger grids are slower (21: 24.0, 28: 24.3 vs 14: 21.7 ms): the recommended 14 stays.
- Tried, dropped: x * gamma precomputed once per phase in threadgroup memory (gate/up was already at its floor once the
  residual was staged; step unchanged 19.61 vs 19.63 ms) -> reverted.
- Result: x0.975 / x0.943 / x0.948 (20.40 / 21.62 / 23.65 vs 19.89 / 20.38 / 22.40 ms at C = 128 / 1536 / 8320); 18 / 18
  device tests bit for bit on the phone, 48 / 48 on the Mac. Remaining gap at C = 1536 (~1.2 ms): attention ~1.3 ms vs
  the graph's 0.74 (14 groups for 96 attention units), and ~96 grid syncs ~0.6 ms vs the graph's ~0.25 ms of dispatch
  gaps.

## 2026-12-13 · K6 v2 (in progress) · grid barrier cost grows with its index in a dispatch
Research pass (sources read): HazyResearch/Megakernels (scheduler.py make_globals counters Bar[layer][op][idx],
attention_partial.cu wait_for_kv only on the last partial, matvec_pipeline.cuh loader warp overlapping the spin),
Mirage MPK (runtime_header.h EventDesc / TaskDesc, persistent_kernel.cuh execute_worker acquire / release counters),
arXiv 2610.31479 sec. 2.3.5 + app. B.0.3 (M4 Pro: relaxed-atomic grid barrier ~0.38 us; coherent(device) needed for
cross-threadgroup reads), Apple forum threads 771118 / 831017. Ranked leads: per-dependency counters instead of grid
barriers; next phase's first weight row loaded into registers before the wait; last-arriver split merge (stream-K
fix-up) instead of a combine phase; 56 attention tasks for 56 simdgroups.
- Empty step (every phase's work skipped, `--normed`, C = 1536), by phases per dispatch: 1 -> 0.425 ms (96 dispatches,
  ~4.4 us each), 2 -> 0.399, 3 -> 0.427, 6 -> 0.569, 12 -> 0.911, 24 -> 1.542, 96 (one dispatch) -> 6.00 ms. Fit:
  barrier i of a dispatch costs ~1.6 + 1.3 i us, so the sync time of a dispatch grows with the square of its barriers
  (this is the "long dispatches are slower" of v1). The K2 probe ran 100 barriers per dispatch at a flat 1.74 us: its
  spin polls only the counter; ours also loaded the timeout word (same cache line as the arrivals) on every poll.
- Correction: not the barriers. Same empty-step times with the spin polling only the counter (0.580 / 1.579 / 5.994 ms at
  6 / 24 / 96 phases per dispatch), with no grid barriers at all (skip bit 64: 5.90 ms at 96), with the bare loop (bit
  128: `continue` before anything: 5.84 ms), with 1, 2 or 7 groups (5.96 / 1.61 / 1.61 ms), with the 112-GPR noattn
  kernel (1.63 at 24), and as a plain `[[kernel]]` without the persistent / forward-progress attributes (5.95 / 1.57).
  Command-buffer GPU time (RUN2 cb_times): 5.777 ms per call, deterministic, for one dispatch of 96 empty phases (full
  step 19.28 ms). Mac: 0.22 ms for the same, flat. So on the A20 Pro a dispatch of this kernel costs ~0.63 us * n^2 for
  n phase-loop iterations that do nothing; still unexplained.
- Tried, dropped (no gain): the phases of a layer unrolled (compile-time phase index, no runtime switch): empty 0.576 /
  6.142 ms, full step 21.62 vs 21.62 ms (C = 1536); the split merge done by the last attention unit of each kv head
  (stream-K fix-up, one grid barrier fewer per layer, same bits): 21.78 vs 21.62 ms; the spin poll on the counter only.
- Bisect: with the phase bodies compiled out (variant minimal) one dispatch of 96 phases is 0.268 ms (24: 0.286), flat;
  with them present but skipped at run time (bit 128) 5.84 ms. Loop control made uniform (no per-thread `ok` in the
  condition, no `continue`): 5.86 ms, full step unchanged -> reverted. Open; worth <= ~0.3 ms per step at 6 phases per
  dispatch (16 x 0.63 us x 36).
- **Attention: fewer, longer units.** mk arm only (`f16.attn_keys_per_split`), C = 1536: 12 splits (the graph's rule,
  96 units) 21.62 ms; 7 splits 20.94; 4 20.84; **2 20.78**; 1 20.96; 14 21.64; 21 22.89. C = 8320: 17 (rule) 23.64; 8
  23.05; 4 22.84; 2 22.84. C = 128: 2 (rule) 20.38; 1 20.49. Each unit pays a fixed cost (RoPE angles, q / k / v
  staging, 3 threadgroup barriers, partial writes); in a 14-group grid more units only add rounds of it. ->
  `mk.attn_splits` (default 2; chunk ceil(n / 2)). Tests: the existing bit-for-bit suite pins mk.attn_splits = 0 (the
  graph's rule); new test_step_bitwise_default_splits checks the default bit for bit against the graph run at keys per
  split ceil(n / 2) (C = 128 / 1536 / 8320).
- Correction: n = C + 1 keys, so the keys-per-split rules above gave one split more than labelled: "2" at C = 1536
  (kps 768) and C = 8320 (kps 4160) was 3 splits, "4" (kps 384 / 2080) was 5. With the setting itself (A/B, 3 rounds):
  2 splits 20.39 / 20.96 / 23.40 ms (x0.975 / 0.978 / 0.962; 5 rounds), **3 splits 20.50 / 20.77 / 22.84 (x0.976 /
  0.982 / 0.984)**, 4 splits x0.970 / 0.979 / 0.979 at C = 128 / 1536 / 8320. Default mk.attn_splits = 3; the
  default-splits test compares against the graph at keys per split ceil(n / 3).
- Recorded v2 (5 rounds, perf/megakernels/k6-v2-ab-iphone-2026-12-13.jsonl): **x0.976 / x0.983 / x0.981** (20.40 /
  20.81 / 22.89 vs 19.90 / 20.46 / 22.45 ms at C = 128 / 1536 / 8320); 21 / 21 device tests bit for bit (incl. the 3
  default-splits tests), Mac 51 / 51.
- Bisect of the dispatch cost (variants pXX: only some loop parts compiled in, all skipped at run time, 96 phases in
  one dispatch): qkv 5.86, attention 5.86, combine 5.85, O 5.85, gate/up 5.86, down 5.96, grid barrier only 5.87, debug
  stop only 5.87 ms; nothing (the loop deleted by the compiler) 0.27. So any surviving phase loop costs ~0.63 us *
  n^2 on the A20, whatever its body; the K2 probe's 100-op loop did not. Next: a standalone loop probe.
