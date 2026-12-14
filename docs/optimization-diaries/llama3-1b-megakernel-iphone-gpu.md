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
- Phases per dispatch with v2's bodies (C = 1536, 3 rounds): 2 -> 20.73, 3 -> 20.77, 6 -> 20.75 ms (noise): 6 stays.
- Loop probe (mk.variant lp0 / lp1: the same params and buffers, the phase loop with a trivial body): 96 phases in one
  dispatch 0.257 ms (lp1, with the kernel's threadgroup arrays: 0.271), 24 -> 0.168 / 0.288: flat. So neither the
  loop nor threadgroup memory: something in the real loop body, even never executed. Next probes (never-taken paths
  in the trivial loop): a grid barrier, a coherent(device) load / store, a plain device load, `ok` from a barrier.
- Prologue / epilogue bisect: the real kernel with only the debug-stop tail compiled into the loop and without the
  embedding / final norm / both: 5.86 / 5.87 / 5.86 / 5.87 ms (no change). Probe ladder on the trivial loop (pos0
  range check, the prologue's never-taken dump, the real loop tail, timeout accounting, all together): 0.28 / 0.29 /
  0.32 / 0.16 / 0.32 ms, flat. So the empty-loop cost needs the whole real kernel (size / 127 GPRs), not one construct.
  **Closed as an A20 quirk that does not bind the real step**: with real work, 2 / 3 / 6 phases per dispatch time the
  same (20.73 / 20.77 / 20.75 ms), where the n^2 model predicts -0.24 ms for 2. The empty-step "sync overhead" read of
  v1 was therefore wrong; the real overhead is measured with work in place next (per-phase skips at C = 128).

## 2026-12-13 · K6 v3 (in progress) · real per-phase costs, coherent staging
- Per-phase skips with work (normed, C = 128, layers only 18.36 ms): qkv 1.83 (floor 1.81), attention 0.13, O 1.13
  (1.20), gate/up 9.87 (9.63), down 4.81 (4.82), all skipped 0.57. The graph's layers ~17.9 ms.
- 16 groups (128 simdgroups: every phase's rows divide evenly): 24.98 vs 20.79 ms: past the recommended 14 the grid
  falls apart; 14 is a hard cap.
- Tried, dropped: the 3-split merge done by every threadgroup while staging O's input (no combine phase / barrier, same
  bits): x0.965 / 0.973 / 0.973 vs x0.975 / 0.981 / 0.981 -- 16 barriers fewer gain nothing, ~26 KB more coherent
  loads per group per layer cost ~12 us per layer. With work in place, **coherent(device) loads, not barriers, are the
  overhead**: the GEMV staging itself reads ~36 KB per group per layer coherently (h, att, h2, mlp + residuals).
- Next (one deploy): mk.stage_plain (the staging through plain cached loads: sound for one-layer dispatches, every
  staged address is first read after its writer phase; forced off for longer dispatches) and mk.prefetch (one load
  per 128-byte line of the next GEMV phase's first row before each grid barrier).
- Result: mk.stage_plain x0.974 / 0.981 / 0.980, mk.prefetch x0.974 / 0.981 / 0.981, both x0.974 / 0.981 / 0.981 vs
  x0.975 / 0.981 / 0.981: neutral, both dropped (code removed). The coherent-staging hypothesis is wrong.
- Barrier cost measured directly (normed C = 128, layers only, real work): with grid barriers 18.39 ms, without
  (racy, timing only) 18.07 ms. **0.32 ms per step = ~2.7 us per barrier** (~120 barriers); without them the
  megakernel's layers are at parity with the graph. This is the remaining gap.
- Next: mk.barrier_flag: a flag-release barrier (sense-reversal style). Arrivals only add to the counter; the last
  arriver fences and stores the generation to a flag on its own 128-byte line; everyone else polls only that flag, so
  arriving atomics never compete with pollers on one line. First A/B (x0.975 / 0.982 / 0.981 both ways) was VOID: the
  host never copied the option into the params (field declared, never set), so both arms ran the counter barrier.
  Lesson: an option that shows no effect at all -> first check that it reaches the kernel (grep the host reader).
- mk.preload (split barrier): mk_grid_arrive, then every simdgroup loads one half per 128-byte line of its first N rows
  of the next GEMV phase's weights (they never depend on the step's activations), then mk_grid_wait. The earlier 4 KB
  per group prefetch ran BEFORE the barrier's threadgroup_barrier(mem_device) (likely drained there) and covered
  ~57 KB in all vs ~300 KB of DRAM time one ~2.7 us barrier wastes; N = 2 covers ~0.9-3.7 MB.
  Prior evidence against (apple-gpus.md section 5, K2 toy GEMV chain: next-op prefetch before the wait no gain at
  G = 7, -1.5 to -15 % at G = 14-28; metal-megakernels: SLC touch-prefetch slower); for: Hazy "no bubbles" (weights of
  the next instruction loaded while the previous one finishes), Cohere (QKV weights prefetched in the O-proj tail),
  LMSYS (L2 asked for the qkv weights while the norm is pending). The toy had no phase-tail imbalance; the real kernel
  has a measured 0.32 ms barrier gap, so one deploy races N = 1 / 2 / 4 / 18 (not simdgroup 0).
- Results (normed C = 128, layers only; same session): off 18.373, mk.barrier_flag 18.393 (neutral: contention is not
  the cost; dropped from consideration, option kept off), preload N = 1 / 2 / 4 = 18.345 / 18.320 / 18.365, not
  simdgroup 0 (+16): N = 1 / 2 / 3 / 4 = 18.344 / 18.292 / 18.288 / 18.323. The spinning simdgroup must not load (its
  load stall delays the wait). Full step, preload 18 vs 0: x0.979 / 0.985 / 0.984 vs x0.975 / 0.980 / 0.980 (C = 128 /
  1536 / 8320) -> **mk.preload default 18**. Gains ~0.08 ms of the 0.32 ms barrier gap.
- Next: mk.wpre: register prefetch of each simdgroup's FIRST row (all of a K = 2048 row, slices 0-1 of a K = 8192 row)
  before the phase's staging, so the loads overlap the staging + rmsnorm reduction (fully unrolled row variants at
  compile-time K, same arithmetic). Mac 51/51 with it on.
- mk.wpre result: normed 18.286 vs 18.347; full 20.285 / 20.733 / 22.801 vs 20.323 / 20.754 / 22.800 ms (ratios
  identical, -0.04 / -0.02 / 0 ms = noise) -> dropped, code removed (row variants at compile-time K = more code for
  nothing; preload already warms those lines).
- Next: mk.coop_tail (tail balance, Stream-K's wave-quantization idea at row granularity): R rows over W = 112
  simdgroups leave 48 (qkv) / 32 (O, down) / 16 (gate/up) rows for a last round where few simdgroups stream (down:
  ~16 us per layer with 32 of 112 streaming). Now every simdgroup takes floor(R / W) rows and the leftovers go to whole
  threadgroups (simdgroup s = slice s, the graph kernel's own split, partials summed in index order = same bits): a
  group's tail is <= 3/8 of a row instead of 1 row. The Mac cannot exercise it (multi-group grids time out there;
  1 group: every R divides by 8), so the phone tests run with it on by default before the A/B.
- mk.coop_tail result: phone tests 21/21 bit for bit with it on (G = 14); normed 18.320 vs 18.291, full x0.977 / 0.985 /
  0.984 vs x0.979 / 0.986 / 0.985 off -> dropped, code removed. With preload filling the wait, the per-simdgroup
  tail is not idle DRAM time; the cooperative rows' 2 threadgroup barriers + slower single-slice streaming cost more.
- mk.attn_splits at short contexts (FlashAttention-3 keeps 1 split up to ~512 keys): 1 / 2 / 3 splits at C = 128:
  x0.978 / 0.979 / 0.978, at 512: x0.976 / 0.978 / 0.980 -> 3 stays (1 split drops the combine phase + 16 barriers,
  but 8 longer attention units cost the same).
- Diagnosis against the graph's own per-kernel GPU times on the phone (prof-lokinfer run, C = 128, today's
  20261213-102400 run): graph gate/up 9.663, down 4.823, qkv 1.835, O 1.238, attention 0.175, head 1.991 ms, GPU idle
  0.25 ms. Megakernel per-phase (skip ablation): gate/up 9.87 (+0.21), down 4.81 (=), qkv 1.83 (=), O 1.13 (-0.11),
  attention 0.13 (-0.05), fixed 0.57 (all phases skipped: ~3 us per grid barrier) vs the graph's 0.25 idle (+0.32).
  The two targets: the grid-barrier latency and gate/up's streaming (109 vs 111 GB/s).
- Next deploy: mk.rms_sg (each simdgroup computes the rmsnorm scale itself: same bits, 2 threadgroup barriers fewer
  in each of the 32 rmsnorm phases) and mk.barrier_ar (MSL acquire / release atomics: release fetch_add, relaxed
  spin, one acquire load, instead of two seq_cst device fences). Both on in the phone tests first.
- mk.rms_sg x mk.barrier_ar (normed C = 128, phone tests 21/21 with both on): 1/1 18.305, 0/0 18.299, 1/0 18.296,
  0/1 18.310 ms -> both neutral, dropped. Neither the fence type nor the rmsnorm reduction's threadgroup barriers
  are where the fixed cost goes.
- Next: mk.gu2 (Little's law: ~111 GB/s x ~1.5 us DRAM latency ~ 166 KB must be in flight; 112 simdgroups with 2
  weight streams each keep only a few KB each; llama.cpp's f16 mat-vec keeps N_R0 = 4 rows per simdgroup, MLX-style
  GEMVs 4): the rmsnorm GEMV phases compute two output rows per pass (bit 1 qkv, bit 2 gate/up), same bits.
- mk.gu2 result (normed C = 128, phone tests 21/21 with it on): 1 row 18.295, qkv x2 18.273, gate/up x2 18.353, both
  18.324 ms -> the bytes-in-flight theory is wrong for gate/up (2 rows per pass is slower); qkv's -0.02 ms is not
  worth the code: dropped. The flag barrier code is removed too (valid A/B neutral).
- Takeaway: the graph's own idle time is 0.25 ms over 83 kernel boundaries (~3 us each): on the A20 a grid barrier
  costs about what a kernel boundary costs, so removing syncs cannot win by itself; the megakernel has to keep DRAM
  busy where the graph idles.
- Next: mk.preload + 32 (exit preload): one layer per dispatch, and the last phase (down) has no grid barrier, so its
  early-finishing groups idle until the slowest ends; they now touch the next layer's first qkv rows before exiting.
  The analog on NVIDIA: programmatic dependent launch (CUTLASS docs: weights prefetched in the prologue, only
  activations wait). FlashRT-PAI: a 2-3 tile prefix works best, whole next-layer prefetch slowed every variant ->
  the same 2-row prefix as preload 18.
- Exit preload result (normed C = 128, ABAB): 18 -> 18.309 / 18.282, 50 (= 18 + 32) -> 18.254 / 18.249 ms: -0.04 ms
  -> **mk.preload default 50**.
- Next: + 64 (idle-window touch): at C = 128 the 24 attention units leave groups 10-13 with one unit while the others
  run two, and the combine phase's 4 head groups leave 10 groups idle, with DRAM mostly idle at short contexts; those
  groups touch O rows past the barrier's prefix (rows 2-5 in attention, 6-9 in combine). Only groups with less work
  touch, so the critical path is not delayed.
- Idle-window touch result: normed C = 128 ABAB 50 -> 18.231 / 18.265, 114 -> 18.196 / 18.198 ms; full step 114:
  x0.983 / 0.989 / 0.988 vs 50: x0.980 / 0.987 / 0.987 -> **default 114**. Racing the idle rows (4 / 8 / 12, bits 8-11).
  The loop-probe diagnosis entries (closed empty-dispatch investigation) are removed.
- Idle rows (normed C = 128, ABAB): 4 -> 18.190 / 18.187, 8 -> 18.171 / 18.159, 12 -> 18.160 / 18.152 ms -> default
  3186 (12 rows: the idle groups touch O rows 2-13 in attention, 14-17 in combine = nearly all of a simdgroup's ~18 O
  rows). Phone tests 21/21 at 114.
- attn_splits 1 vs 3 again, now that idle groups touch O rows (1 split leaves 6 of 14 groups idle in attention):
  x0.979 / 0.978 vs x0.983 / 0.984 (C = 128 / 512, ABAB agrees) -> 3 stays.
- Committed a91b1e9 at x0.985 / 0.989 / 0.986.
- Fresh per-phase skip costs (normed C = 128, 18.157 ms): qkv 1.773 (graph 1.835), attention 0.046 (0.175), O 0.969
  (1.238), gate/up 9.831 (9.663), down 4.601 (4.823); skipping combine makes the step SLOWER (18.327: its idle groups
  prefetch O). Per-phase numbers now move cost between phases (a phase's early finishers prefetch the next one): the
  honest number is the layers total, 18.157 vs the graph's ~17.87 (layers + idle) -> 0.29 ms; the weights alone need
  17.42 ms at 111.7 GB/s.
- GPRs (prof-lokinfer metal regs, Mac arch): whole kernel 126 (reg thr 384 -> 2 groups per core = the recommended 14),
  attention alone (p02) 119, qkv (p01) 112, gate/up (p10) 81, O / down 76. gu2 left the kernel at 126 (gate/up alone
  107), so its loss was not an occupancy drop. The K2 probe's lean GEMV keeps R = 8 rows per simdgroup in flight
  (111 GB/s); our bit-exact rows keep per-slice accumulators, so more rows per pass costs registers + issue.
- Next: phases per dispatch 6 / 12 / 18 again (the v1 choice predates the barrier work).
- Phases per dispatch, with the touches (normed C = 128, ABA): 6 -> 18.110 / 18.163, 12 -> 18.373 / 18.364, 18 ->
  18.512 / 18.518 ms: longer dispatches cost ~0.2 ms per doubling even with real work now (v2's "2 / 3 / 6 the same"
  predates the touches). Racing 1 / 2 / 3 / 6: if a dispatch boundary + exit touch beats an in-kernel grid barrier,
  shorter dispatches win.
- Phases per dispatch 1 / 2 / 3 / 6 (ABAB): 18.306-18.323 / 18.141-18.149 / 18.145-18.154 / 18.147-18.160 ms: 2-6 equal,
  1 worse: on the A20 a dispatch boundary + exit touch costs about what a grid barrier + touch costs. 6 stays.

## 2026-12-14 · K6 v4 (in progress) · lean GEMV rows (tolerance-tested)
- Why: K2's lean persistent GEMV chain (bench/kernels/persistent_probe.mm: R = 8 rows per simdgroup, 16 B per row per
  lane in flight, one accumulator per row) ran dependent GEMVs WITH grid barriers at 111.3 GB/s on this phone; the
  megakernel's layers run at 1.946 GB / 18.157 ms = 107.2 GB/s, the graph's ~108.9. Barriers are not the problem;
  the bit-exact rows are (they replay the graph kernel's 8-slice reduction: per-slice accumulators, 126 GPRs ->
  2 groups per core, one row pair in flight per simdgroup). Bit equality with the graph was my test convenience, not a
  requirement (the method asks for correctness first; lokinfer tests against tolerances elsewhere).
- mk.gemv_lean: 4 hex digits = rows per simdgroup block (1 / 2 / 4) for qkv / O / gate-up / down (0 = the bit-exact
  rows, kept as the default until the lean rows win; specialize, never regress). Research: the probe's layout;
  llama.cpp's f16 mat-vec N_R0 = 4 rows per simdgroup, MLX-style dense GEMVs 4 rows per simdgroup.
- Tests: test_step_lean (C = 128 / 1536 / 8320: normed row rel L2 1.7e-3 .. 2.4e-3, KV row rel L2 5-7e-4 on the
  Mac, bounds 2e-2 / 1e-2; other KV rows bit for bit) + test_greedy_golden on the lean rows (golden sequence or a
  float64 near-tie): Mac 56/56.
- Lean rows result (normed C = 128, 2 rounds; phone tests 26/26 incl. lean: normed rel L2 1.8-2.6e-3, KV 6e-4):
  bit-exact 18.156 / 18.165, 4242 18.172 / 18.175, 4444 18.282 / 18.284, 2222 18.174 / 18.166, 4141 18.235 / 18.239,
  1111 18.264 / 18.267 ms -> the row design is NOT the bottleneck (2222 = bit-exact, the rest slower).
- What still differs from the K2 probe (barriers ~free at 111.3 GB/s): after each grid barrier a group stages x from
  coherent memory into threadgroup memory (a full load latency), threadgroup-barriers, and for rmsnorm phases runs a
  2-barrier reduction BEFORE its first weight load; the probe reads x inside its K loop next to the weight loads.
  ~64 such chains per step. Next: mk.direct_x (lean rows only): x read in the K loop, rs per simdgroup from x^2 summed
  in its first block (no threadgroup barrier), residual loaded before the K loop. Mac 56/56 + lean tests with it on.
- mk.direct_x v1 (x via coherent(device) loads inside every block's K loop): 2222 27.7, 4242 20.0, 4444 19.0 ms vs
  18.14-18.17 -> coherent loads are not cached: every block re-reads all of x from the coherence point (down at R = 2:
  ~16 MB extra per layer). Dropped.
- mk.direct_x v2: K = 2048 phases only (qkv, O, gate/up); each simdgroup loads its lanes' 64 halves of x ONCE into
  registers (4 KB per simdgroup), rs from them with one simd_sum: no staging, no threadgroup barrier. GPRs: R = 4
  spilled 801 instructions (the fully unrolled K loop hoists every weight load) -> R <= 2: 128 GPRs, 241 spill
  instructions (qkv 65, gate/up 120, O 0). Racing 2220 / 1110 / 0200 (O only, no spills) vs the bit-exact rows.
- mk.direct_x v2 result (normed C = 128, 2 rounds): bit-exact 18.204 / 18.157, 2220 19.263 / 19.257, 1110 22.000 /
  22.001, 0200 (O only, no spills) 18.850 / 18.859 ms -> holding x per simdgroup is far slower than staging it once
  per group (even O alone +0.7 ms). Dropped. Racing G = 7 (one group per core, as the K2 probe that reached 111.3 GB/s
  with barriers; v1's sweep started at 14) with bit-exact / lean 4444 / 4242 rows.
- G = 7 (normed C = 128, 2 rounds): 14 -> 18.159 / 18.160, 7 -> 18.441 / 18.441, 7 + lean 4444 -> 18.406 / 18.399,
  7 + lean 4242 -> 18.487 / 18.484 ms: worse. **v4 dropped entirely** (lean rows, direct x, G = 7; code + tests
  reverted to a91b1e9): the row layout, the staging and the group count are not where the 0.3 ms goes.
- Next (tooling first): grow the K2 probe (bench/kernels/persistent_probe.mm, 111.3 GB/s dependent GEMVs WITH grid
  barriers) toward the megakernel's layer one feature at a time (threadgroup staging, rmsnorm reduction, 2 groups per
  core / 126 GPRs, the 6-phase layer with attention-sized latency, the real matrix sizes) to find which one costs.

## 2026-12-14 · K6 v5 tooling: the megakernel feature ladder probe

- Why: the megakernel layers are 18.16 ms (normed C = 128) vs the graph's ~17.87 and the K2 probe chain's 17.50 (8.75 ms
  per 8 layers at G = 7, 111.3 GB/s). Single-lever races (v3 / v4) stopped finding the gap, so measure it instead.
- Research: arXiv 2610.31479 (megakernel probe on M-series: a variant with a larger per-thread register footprint,
  otherwise identical, stopped converging: residency depends on registers the compiler never reports); Apple's
  occupancy talk (max register use per simdgroup sets occupancy); metalSPARSE's near-ceiling GEMV uses one simdgroup
  per row and no threadgroup memory.
- Tool: bench/kernels/mk_ladder_probe.mm (LokiHost `--run-mk-ladder`, Mac CLI with -DLK_LADDER_MAIN and
  LK_LADDER_G=1 since the M2 Max gives multi-group spin grids no forward progress). One kernel source, macro sets:
  L0 K2 layout (8 rows / simdgroup) -> L1 one row / simdgroup -> L2 SwiGLU pairs -> L3 the megakernel's slice
  arithmetic -> L4 threadgroup staging -> L5 rmsnorm -> L6 + 2 barriers / layer (attention + combine), plus controls
  (K2 + staging; 2 rows + all features). 8 real layers (973 MB), G = 7 and 14, 100 runs, two passes in opposite
  orders, the megakernel's split counter barrier, nondeterminism / timeout counts.
- Run 1 (x read in place through coherent(device) half loads, like K2 but half activations): L0 (K2 layout) 64.8 ms
  per 8 layers = 15 GB/s, twice, and L1 (one row per simdgroup) hung the GPU (kIOGPUCommandBufferCallbackErrorHang; the
  process's later submissions are then "ignored"). The K2 probe rerun right after: p_spin G = 7 8.716 ms (111.6 GB/s),
  so the phone was fine (raw perf/megakernels/k6-v5-k2-control-iphone-2026-12-14.jsonl). Lesson (same as direct_x):
  in-place coherent x reads re-read x from the coherence point per row group; every ladder variant now stages x (as
  the megakernel does), and the harness stops at the first GPU error.
- Run 2, every variant staged (ms per 8 layers, G = 7 / 14, two passes agree within 0.02; 0 nondeterministic /
  timeouts / errors; raw perf/megakernels/k6-v5-ladder-iphone-2026-12-14.jsonl): K2 in place 8.72 / 8.79 ->
  L0 K2 layout + staging 9.60 / 9.64 (**staging +0.9 ms**) -> L1 one row / simdgroup 10.30 / 9.71 -> L2 SwiGLU pairs
  10.29 / 9.70 -> L3 slice arithmetic 9.48 / 9.59 -> L4 rmsnorm 9.58 / 9.62 -> L5 + 2 barriers / layer 9.49 / 9.40;
  2 / 4 rows per simdgroup 10.76 / 9.51 and 11.01 / 9.46. The megakernel's layers (~9.08 per 8) are already below every
  staged probe row (its preload touches hide part of the bubble). The cost is the staging step itself: stage x, then a
  threadgroup barrier before the first weight load, every phase, every group. Next: x read in place as FLOATS (K2's
  coherent float4 loads, which ran at 111.6 GB/s where coherent half loads ran at 15 GB/s): F0 = K2 reproduced, then
  4 / 2 / 1 rows per simdgroup with SwiGLU + rmsnorm + 6 phases.
- Run 3 (x as floats read in place, ms per 8 layers, G = 7 / 14): F0 (= K2's layout) 64.8 / 33.7, 4 rows + all
  features 222 / 103, 2 rows 264 / 124, slice rows 346 / 165: in-place reads are latency-bound per group in this
  kernel (time halves from G = 7 to 14). Yet a verbatim copy of K2's GEMV + barrier in the same harness (K2copy):
  8.715 / 8.782, as the K2 probe. So a code difference between F0 and K2's text, not the harness or the load type,
  costs 7x. Bisecting toward F0 (K2MOD bits: % ACT store index, gbar helper, inline row loop).
- Bisect (G = 7, ms per 8 layers): K2copy 8.72-8.74 (3 runs); + `% ACT` store index 8.73; + the gbar helper 8.72;
  K2's GEMV inlined into the kernel's op loop (F0's row loop) 64.8; inlined with K2's block loop 64.8; inlined with
  K2's addressing 64.8; inlined with both 64.8. So the same GEMV text is fast as a called function and 7x slower when
  written inside the persistent op loop. 64.8 ms = ~150 us per 8-row block per simdgroup = 8 K iterations x 18 loads
  x ~1 us: the loads look fully serialized (each coherent x load ordered behind the previous memory operations).
  Testing: F0's loop calling K2's function (K2m72).
- K2m72 (F0's row loop calling K2's function): 8.72 / 8.75 (2 runs) -> confirmed: written as a called function the
  in-place GEMV runs at full bandwidth, inline it is 7x slower (a compiler effect on the A20; same arithmetic).
- K2r1 (one row per simdgroup, x in place, function form): GPU hang. In-place x only works when one x load serves many
  rows (K2: 8). The megakernel's bit-exact path (one slice row per simdgroup) therefore needs the staging.
- Candidate (not bit-exact, tolerance tests as v4's lean rows): K2 layout for every GEMV, x as floats in place, the
  rmsnorm scale per simdgroup from x in place (no threadgroup barrier), SwiGLU as 4 gate + 4 up rows: probe variants
  KF / KF_x2 (+ 2 barriers per layer) vs K2m72 and the staged L5.
- KF result (2 passes, ms per 8 layers, G = 7 / 14; raw perf/megakernels/k6-v5-ladder-bisect-iphone-2026-12-14.jsonl):
  K2m72 8.75-8.76 / 8.79-8.82; **KF 8.74-8.76 / 8.79-8.82** (rmsnorm per simdgroup + SwiGLU pairs are free in this
  form); KF_x2 (+ 2 barriers per layer) 8.96-8.97 / 9.02-9.03; staged L5 9.51-9.53 / 9.41-9.45. The in-place K2-layout
  design is 0.39-0.55 ms per 8 layers faster than the staged design at the same features. The real megakernel took the
  staged design from 9.41 to 9.08 per 8 layers (preload touches in the barrier / attention windows); the same tuning
  on KF_x2 would land near 17.6 ms of layers per step vs the graph's ~17.87.
- Decision: v5 = rework the megakernel's GEMV phases to the KF form (x as floats in place, 8 weight rows per
  simdgroup in K2's lane map, written as called functions, rmsnorm scale per simdgroup, SwiGLU 4 + 4), keeping the
  preload touches. Not bit-exact vs the graph (different reduction order): tolerance + greedy-golden tests as v4.

## 2026-12-14 · K6 v6 (in progress): in-place K2-layout GEMVs

- Research (agent read the sources): llama.cpp kernel_mul_mv_f16_f32_4 (ggml/src/ggml-metal/kernels/mul_mv.metal):
  batch 1 -> 2 rows per threadgroup, 4 simdgroups splitting K, each lane 16 contiguous halves per row, x read from
  device memory into registers, never staged; simd_sum + a threadgroup reduction. MLX gemv (kernels/gemv.h, matmul.cpp
  gemv_axbpy): 4 rows per simdgroup (TM 4), 4 contiguous elements per lane, x in registers, no threadgroup memory,
  shuffle-down reduction. metal-flash-attention issue #12: staging the GEMV vector in threadgroup memory gained little
  because of the barrier. Nobody documents the coherent-load scheduling effect found here.
- Half activations in place, function form (KFh): 64.7 ms per 8 layers vs 8.74 with floats -> the fast path needs
  float activations AND the function form. Design:
  - float mirrors of the 4 GEMV inputs (h, att, h2, mlp: 14,336 floats after the attention partials in `part`),
    written by their producers as float(half(v)) (the model's f16 rounding kept), halves kept where other readers
    need them (attention reads qkv, the final norm / dump read h);
  - mk.gemv = exact (today's bit-exact rows) | inplace: every GEMV phase as a called function over 8 weight rows per
    simdgroup in K2's lane map (8 floats per lane, stride 256), rmsnorm scale per simdgroup from x in place, gamma,
    SwiGLU as 4 gate + 4 up rows, residual added from the float mirror;
  - preload touches re-mapped to the new row layout; tests: tolerance (normed / KV rel L2) + greedy golden, the
    bitwise tests kept for exact.
- Implemented (mk.gemv = inplace: bodies.h mk_ip_rms / mk_ip_rows<MODE>, float mirrors after the partials, the
  attention / combine / embedding producers writing them, preload touches remapped). Mac 57/57 (incl. new
  test_step_inplace_tolerance / _repeat, greedy golden on both modes); phone 8/8 (-k "inplace or golden").
- First A/B (normed C = 128, 3 rounds): inplace 19.14 ms vs exact 18.16 -> 1 ms SLOWER. Cause found in the probe's
  lesson: METAL_FUNC = inline + always_inline, so mk_ip_rows was inlined into the phase loop (the slow form); K2's
  fast function is a plain `inline` the compiler kept as a call. Now `__attribute__((noinline))`; Mac 57/57; re-racing.
- noinline A/B (normed C = 128, 3 rounds; exact re-measured the same session 18.20): inplace G = 14 18.52, preload off
  18.67, G = 7 18.41. Per-phase skip costs, inplace G = 7 vs exact (v3): qkv 1.77 / 1.77, O 1.06 / 0.97, gate/up
  9.85 / 9.83, down 4.65 / 4.60. The in-place rows are no faster than the real megakernel's staged rows: the probe's
  -0.4 to -0.5 ms was against a staged probe variant, and the real exact path is already tuned past it (preload
  touches, residual staging). Not bit-exact and not faster: **v6 dropped, code reverted** (lessons kept: float-only +
  function-call form for in-place coherent reads, METAL_FUNC = always_inline).
- Where the gap really is (exact, C = 128): phases 17.22 ms (gate/up 9.83, down 4.60, qkv 1.77, O 0.97, attention
  ~0.05) vs the graph's ~17.74 -> the phases already win by ~0.5 ms; the step loses ~0.8 ms in its skeleton: 96 grid
  barriers + 16 dispatches (~0.57 ms with all phase work skipped, K6 v1) vs the graph's ~0.13 ms idle. Next (v7):
  fewer / finer synchronizations -- attention + combine merged (the last unit of a head combines: per-head counter,
  one barrier less per layer), qkv -> attention per-head readiness counters instead of a grid barrier.

## 2026-12-14 · K6 v7 (in progress): the work phases, not the syncs

Bounds at C = 128 with the normed arm (exact v3, same session):

| variant | ms |
|---|---|
| exact v3 | 18.20 |
| all work, no grid barriers (skip_phases=64) | 18.05 |
| no work, barriers only (skip_phases=63) | 1.27 |
| graph layers (full step 19.90 - head 1.99) | ~17.9 |

The grid barriers cost only ~0.15 ms in total, so fewer syncs cannot close the gap. v2 also already lost the
merged combine (21.78 vs 21.62). The gap is in the work itself: gate/up costs 9.83 ms vs 9.66 for the graph,
against a DRAM floor of 9.61 (1.07 GB at 111.7 GB/s).

First lever: the exact row functions (`mk_rmsi_row`, `mk_gemv_res_row`) were `METAL_FUNC` (always_inline), so
they were inlined into the phase switch. v6 and the ladder probe showed that the fast rows were functions the
compiler kept as real calls. Now they are `__attribute__((noinline))`: same arithmetic, same bits (Mac suite 51
passed; phone deploy unit tests green). Research: the Blender Cycles Metal inlining-policy commit (rB2b88ee50fb7)
let the compiler decide instead of always-inline and measured a small speedup. Nothing Metal-specific on
noinline in GPU megakernels.

Normed C = 128, 3 rounds: **18.106 ms** (spread 0.003) vs 18.20 for exact v3 → −0.09 ms. Phone tests 21/21 bit
for bit. Full step (3 rounds): x0.986 / 0.990 / 0.986 at C = 128 / 1536 / 8320 (mk 20.139 / 20.614 / 22.708 vs graph
19.860 / 20.403 / 22.400) vs v3's x0.985 / 0.989 / 0.986 → noise. **noinline dropped, code reverted.** With the
staged rows, inlining is not what costs (v6's always_inline penalty was specific to in-place coherent reads).
- Next (tooling first): isolate each GEMV phase INSIDE the real kernel with mk.skip_phases (only gate/up: 47, and
  without barriers: 111; only down: 31; only qkv + O: 54; no work: 63) → per-phase GB/s vs the probe's 111.4, to see
  whether one phase streams below the ceiling or the loss is spread across transitions. Research: published decode
  megakernels report far lower efficiencies (AutoMegaKernel arXiv 2606.09682: GEMV ~63 % of peak; ForgeMegakernel
  arXiv 2609.12379: 35.7 % MBU), so there is no published recipe for the last 2 %.
- Phase isolation inside the real kernel (normed C = 128, 2 rounds, mk.skip_phases):

  | mask | runs | ms | streaming (minus 0.543 base) |
  |---|---|---|---|
  | 63 | no work, barriers | 1.270 | - |
  | 127 | no work, no barriers | 0.543 | base |
  | 47 / 111 | gate/up only, barriers / none | 10.776 / 10.472 | 9.93 ms = 108.2 GB/s (graph 9.663 = 111.1) |
  | 31 / 95 | down only, barriers / none | 5.591 / 5.388 | 4.845 ms = 110.9 GB/s (graph 4.823) |
  | 54 / 119 | qkv + O / O only, none | 3.877 / 2.025 | O 1.48 ms isolated (ramp; 0.97 marginal in the full kernel) |

  Down streams at the graph's rate; gate/up loses ~0.27 ms ON ITS OWN, with no barriers and no other phase: that
  is most of the step's gap. What gate/up (and qkv) have that down lacks: the rmsnorm rows re-load gamma from device
  memory for every row (K = 2048 with MK_V = 16: slices 0-3 only; per row pair each lane issues 32 weight half4,
  16 gamma half4 device loads and 16 x half4 threadgroup loads -> a third of the device load instructions are gamma).
- mk_rms_scale_xg + mk_rmsi_row_xg: the rmsnorm prologue also writes xg = float(x) * float(gamma) (the same product)
  as floats into xs's unused upper 8 KB; the rows read float4 xg, no gamma loads, no conversions. Same bits (Mac
  51/51). Research: fused rmsnorm-mul kernels (llama.cpp kernel_rms_norm_mul, mlx-native's 3-output rms_norm that
  computes the norm once for several gammas) reload gamma per row; nobody reports staging x * gamma for a GEMV.
- xg result (normed C = 128, 2 rounds each): isolated gate/up (mask 111) 10.351 vs 10.472 ms (-0.12: 109.5 GB/s), but
  the full kernel 18.141 / 18.208 vs exact 18.106-18.20 -> no gain in the real step (the preload touches + phase
  overlap already hide the gamma loads there). **Dropped, reverted.** The isolated number only says what a phase can
  do alone; only the full kernel counts.
- Accounting (C = 128): layer weights at 111.4 GB/s 17.47 ms; graph layers incl. idle ~17.9 (+0.43); megakernel
  ~18.14 (+0.67). Every per-phase lever since v3 is worth <= 0.1 ms in the full kernel.
- Next lever (K-plan lever 6, never tried): the certified head (lm_head_argmax_cert_opt: screen 6-bit codes ~206 MB ->
  select <= 256 survivors -> exact rescore -> argmax, 4 dispatches, 1.991 ms vs a 1.84 ms floor) runs as graph ops
  after the megakernel. Owning it lets the megakernel do what no kernel of the graph can: in the low-DRAM windows (the
  select / rescore / argmax tail, the embedding) stream the NEXT step's first weights (layer 0 qkv 12.6 MB + O 8.4 MB)
  into the system-level cache (A19 Pro: 32 MB SLC per Wccftech / Notebookcheck; A20 Pro presumably >= that), the
  cross-op prefetch idea of CUDA programmatic dependent launch (the next kernel's weight prefetch overlaps the previous
  kernel's tail, as in TensorRT-LLM). First: measure the head's per-kernel GPU times (prof-lokinfer run, C = 128).
- Head measured (prof-lokinfer run --dispatch-times, C = 128): screen 1.966 ms (206 MB: 104.9 GB/s), select 20 us,
  rescore 4 us, argmax 2.4 us -> the low-DRAM tail is ~26 us: SLC prefetch of the next step's weights would win
  <= 0.03 ms. Head lever closed (the screen's own 0.12 ms is the shared graph kernel: both arms).
- Dynamic rows (mk.preload + 4096: rows past the 2-round static prefix claimed one at a time from a per-phase atomic
  counter in the sync words mk_grid_reset clears, next claim issued before the current row; same bits, Mac 51/51).
  Research: persistent blocks pulling work from an atomic counter fix static imbalance (GPU butterfly counting
  arXiv 2601.17707, Atos arXiv 2112.00132); a hot counter can bottleneck (AsyncSparse arXiv 2604.17834).
  Interleaved A/B (normed C = 128, 2 rounds each): static 18.152 / 18.153, dynamic 18.136 / 18.152 -> neutral:
  per-simdgroup imbalance is not the gap. **Dropped, reverted.**
- Barrier spin: every poll also loaded the timeout flag (same 16 bytes as the arrivals the fetch_adds update);
  now the flag every 256 polls. Research: spinning on one shared atomic is the classic barrier bottleneck (Xiao &
  Feng, arXiv 1110.4623: fewer atomic accesses per operation); cache-line separation helps less than assumed on some
  hardware (KIT microbenchmarks). Measuring the no-work skeleton (mask 63, 1.270 ms before) + normed.
  Result: no-work skeleton 1.270 -> 1.214 ms (-0.6 us per barrier: the contention was real), normed 18.158 / 18.157
  vs 18.152 -> hidden under work, as the bounds predicted. **Dropped, reverted.**
- The probe chain reached 111.4 GB/s with the row forms the real kernel ran at 107 (v6), so ~0.9 ms sits in the real
  kernel's surroundings. Prime suspect: the attention body's registers (126 GPRs with it, 69 without; the grid
  recommendation 14 -> 28). Test: full kernel with the attention work skipped (mask 2, code present) vs
  mk.variant = noattn (code absent) at 14 groups, and noattn at 28.
  Result (normed C = 128, 2 rounds): mask 2 at 14 groups 18.096 / 18.143 (control, attention code present),
  noattn at 14 groups 18.105, noattn at its recommended 28 groups 21.505 -> the attention body's registers cost
  nothing at the same grid, and more groups are far worse: registers / occupancy are not the gap.
- Row-level bubble hypothesis: a persistent simdgroup computes its rows strictly in sequence; after a row's loads
  land it computes, reduces (8-16 simd_sums) and stores with NO load in flight until the next row's loads issue.
  A gate/up pair streams ~8 us per simdgroup, so ~0.25 us of bubble per row = the ~3 % gate/up deficit; the graph
  never has it (the hardware starts new threadgroups' loads while others reduce). gu2 (2 rows per pass) halved the
  bubbles but needed registers; the preload touches pipeline across phases, not rows.
- mk.preload + 8192 (row prefetch): before row u, touch the simdgroup's next row u + W (one half per 128-byte line,
  both halves of a SwiGLU pair; 1-4 extra loads per lane per row) -> its lines stream during this row's reduction.
  Loads only, same bits (Mac 51/51 default and on). Research: NVIDIA's GPU memory prefetching guidance (a rolling
  prefetch of distance 1 when warps alone don't hide latency), SAGE (arXiv 2610.14745) GEMV double-buffering the
  next weight group.
  Result 1 (touch value added to pf right after its load), normed C = 128 interleaved: static 18.119 / 18.160,
  row prefetch 18.696 / 18.713 (+0.57 ms); isolated gate/up 10.608 vs 10.472. Lesson (general, Apple GPUs): a
  thread issues in order, so an instruction that USES a load's value stalls the simdgroup for the full DRAM latency
  right there; a touch consumed immediately puts a whole DRAM round trip in front of the row's own loads. The
  barrier-window touches never paid this (the simdgroup is idle anyway). Fix: the touch values go into registers,
  the row runs, then they are folded into pf (Mac 51/51 default and on); racing again.
  Result 2 (deferred consumption): static 18.139, row prefetch 18.863 ms -> even worse. The extra touch requests
  themselves hurt, not the in-order stall: the request pipe looks saturated, so extra requests (even for lines
  needed ~8 us later) displace useful ones or are evicted before use. **Row prefetch dropped, reverted.**
- v7 status (normed C = 128, today): exact v3 18.12-18.16. Neutral or worse: noinline rows, x * gamma precompute,
  dynamic rows, barrier spin, attention-body registers (noattn), row prefetch (+0.6-0.7). Gate/up still streams ~108
  GB/s on its own vs the graph kernel's 112.4 (597 us per layer in today's profile). Back to research (agent: Apple
  GPU memory system facts, peak-streaming access patterns, persistent vs short threadgroups, Metal prefetch / async
  copy).
- Research (agent read the sources): Apple7/8 GPU cores have an 8 KB L1 with 128 B lines, the GPU L2 is 0.25-3 MB,
  and the SLC is 16-48 MB (philipturner/metal-benchmarks). DRAM latency is >342 ns, rising past 400 ns at large
  sizes, perhaps from TLB misses (Chips and Cheese, M2 Pro). device_load is at most 16 B per thread, and the ISA
  has no cache-control, no-allocate or prefetch field (dougallj applegpu docs; the MSL spec has none either).
  simdgroup_async_copy is unusable. On the A17 Pro / M3 and later, dynamic caching lets the GPU adjust occupancy
  (WWDC tech talk 111375). Per the M5 / A19 talk (111431), "when memory requests start backing up in the last level
  cache, MMU or main memory, the GPU lowers occupancy". Little's law at ~400 ns: ~45 KB in flight GPU-wide (~6 KB per
  core) covers 111.7 GB/s, while the persistent grid keeps 16 simdgroups x 8-16 KB ~ 128+ KB per core in flight,
  ~20x more. The graph's short threadgroups are throttled by the occupancy manager; a persistent grid cannot be.
  Every lever that ADDED requests lost (row prefetch, gu2, lean R = 4). The touched lines also land in an 8 KB L1
  that the other simdgroups' streams flush before use.
- mk.preload + 16384 (low in flight): mk_rmsi_row_lq / mk_gemv_res_row_lq have the slice loop (and down's K loop)
  rolled, and each slice's simd_sum is added in slice order -> ~1-2 KB in flight per simdgroup. Same bits (Mac 51/51
  default and on). Racing.
  Result (normed C = 128, interleaved, 2 rounds each): static 18.293 / 18.190 (graph 20.056 / 19.881: a slower
  phone at first), low in flight 18.169 / 18.155 (graph 19.907 / 19.889) -> ratio x1.096 / 1.093 vs x1.096 / 1.096:
  ~-0.03 ms, at noise level. Isolated gate/up (mask 111) 10.364 vs 10.472 (-0.11, like xg's -0.12).
- Gate/up IS where the step loses: full-kernel marginals vs today's graph profile give gate/up 9.83 vs 9.55
  (+0.28) and down 4.60 vs 4.79 (-0.19). Yet two row-level fixes that each save 0.11 ms in isolation barely move the
  full kernel. Test: both combined (mk.preload + 16384 + 32768: low-in-flight rows reading precomputed float
  x * gamma; Mac 51/51), plus gate/up's marginal in the full kernel (mask 16) for static vs combo. If the combo
  lowers the marginal but not the total, the time moves to gate/up's transitions.
  Result (normed C = 128, interleaved): static 18.130 / 18.161, combo 18.151 / 18.134; gate/up's marginal in the
  full kernel (mask 16) static 9.815 (8.315), combo 9.857 (8.294) -> the row code does not set gate/up's cost in
  the full kernel. **lowq + xg dropped, reverted.**
- Graph per-op GPU times (prof-lokinfer run --dispatch-times, C = 128, each incl. the idle before it): gate/up 9.592,
  O + down 6.010, qkv 1.818, attention 0.430, combine 0.036 -> 17.89 ms of layers. Megakernel full-kernel marginals:
  gate/up 9.82 (+0.23), O + down 5.57 (-0.44), qkv 1.77 (-0.05), attention + combine ~0.05 (-0.42): the phases sum to
  17.21, 0.68 ms BELOW the graph, and the step is 18.15 -> ~0.94 ms over 96 phase transitions, ~10 us per transition
  (tail + barrier + staging + ramp) vs the graph's ~3 us idle per boundary. That is an inference from marginals.
  Measuring it: mk.preload + 65536 adds one empty grid barrier halfway through each gate/up phase (16 extra
  transitions at the same bytes; Mac 51/51). No published measurement of a grid barrier's cost under memory-bound
  load exists (search: only light-kernel sync studies, arXiv 2004.05371; NCCL's >1 us barriers, arXiv 2607.16100).
- Disassembly (prof-lokinfer metal regs, applegpu_g14s): mk_llama3_1b 126 GPRs, 0 spills, 4182 instructions; the
  phase loop head (0x65E..) is a few compares plus one waited address-table load: static code does not explain the
  empty loop's quadratic cost (which v2 showed does not bind with work).
  Result (normed C = 128): run 1 (a disturbed phone, graph arm 20.1-22.1): base 18.413 / 18.173, + mid barrier
  18.446 / 18.277; run 2 (3 rounds, ABAB, clean): base 18.185 / 18.187, + mid barrier 18.251 / 18.301 -> +0.09 ms
  per 16 extra transitions = **~5.6 us per transition under streaming**. Diagnostic option reverted.
- **The gap, accounted for**: the graph issues about as many dependent dispatches per step (6 kernels x 16 layers +
  head + embedding ~ 103) as the megakernel has phase transitions (96), and a hardware kernel boundary costs ~2.6 us
  idle (0.265 ms / 103). 96 x (5.6 - 2.6) ~ 0.29 ms = the whole gap (full step 20.14 vs 19.86). The megakernel's
  work is fine (its phases' marginals sum below the graph's kernels); its software grid barrier is ~3 us dearer than
  the GPU's own boundary. The critical path of one transition is a chain of memory round trips: the last group's
  output stores acknowledged, then its fence + arrival atomic, then the spinner's next poll, then the acquire fence,
  then the coherent staging load of x, then the first weight loads (~4-5 round trips under load vs ~2-3 at a
  hardware boundary).
- **v8 plan: the data is the synchronization** (NCCL's LL protocol idea). Every activation element is stored with
  the step's epoch tag in one 32-bit word (f16 + 16-bit epoch, one atomic store, no fence, no counter); a
  consumer's staging loads read the data and its readiness at once and re-poll only stale words. This removes the
  store-ack, fence, arrival and poll round trips from every GEMV -> GEMV transition. Buffer reuse: a group cannot
  start phase P + 1 before every group's phase-P rows exist, so every group has finished reading phase P - 1's input
  -> ping-pong buffers suffice. Same arithmetic -> bit-exact. Research agent: NCCL LL / LL128 internals,
  flag-in-data sync in GPU inference kernels (e.g. TensorRT-LLM's one-shot all-reduce), Metal atomicity /
  visibility guarantees.

## 2026-12-14 · K6 v8 (in progress): the data is the synchronization

- Research (agent, sources): NCCL LL (16 B lines `data1, flag1, data2, flag2`, one volatile v4 store, readers spin on
  the flags, no fences; ~1 us per hop vs ~6 us for the fenced "Simple" protocol, arXiv 2507.04786), LL128 (120 B
  data + 8 B flag per 128 B line, needs 128 B store atomicity), TensorRT-LLM's Lamport one-shot all-reduce (-0.0
  sentinel, 3 rotating buffers, readers poll until no sentinel is left), arXiv 2607.16100 (barriers > 1 us each).
  Metal: atomic load / store exist for 32-bit types only (no 64 / 128-bit atomic store, so NCCL's packed layouts are
  out); relaxed atomics are atomic + modification-order consistent; non-atomic cross-group reads need
  coherent(device); no documented co-residency guarantee (the same assumption the grid barrier already makes).
- Design (step 1): O's output h2 and gate/up's output mlp are also published as tagged words
  `(epoch << 16) | f16 bits` (10240 words after the attention partials in `part`), one relaxed atomic store by the
  row's lane 0 next to the half store. Epoch = (step x 16 + layer) mod 65535 + 1; the step counter is sync word 17,
  bumped by the last group of the step's last dispatch (the host's dispatch list ends early at a debug stop, so the
  kernel recomputes the host's `last`). Each buffer word is rewritten every layer, so the word a consumer sees is
  either the epoch it wants or the previous layer's: never an ABA match (window 4095 steps). gate/up stages h2 and
  down stages mlp + h2 by polling: each thread issues 16 relaxed loads, then re-polls only stale words (bounded by
  spin_limit; a timeout fails the group like a barrier timeout). The grid barriers after O and after gate/up go (32
  of the step's 97); mk.preload's touches still run there. Buffer reuse needs no ping-pong: between O(L + 1) / gate/up(L + 1)
  writing again and down(L) reading there are still grid barriers (after down, qkv, attention).
- Bug on the first Mac run (70 / 8192 mlp elements wrong, even with one group): the removed grid barrier was also a
  threadgroup barrier; without it a fast simdgroup's staging overwrote xs while slower simdgroups still read it for
  their last rows. Fix: mk_stage_tagged starts with a threadgroup barrier. Then Mac 51 / 51 with v8 on
  (LOKINFER_MK_PRELOAD=134258) and off; new test test_step_v8_tagged_sync (20 back-to-back steps on one cache vs the
  default megakernel, bit for bit, + token, C = 128 / 1536 / 8320): Mac 3 / 3.
- Phone (A20): test_step_v8_tagged_sync 3 / 3 + repeat 2 / 2 bit for bit. Interleaved A/B, normed C = 128 (2 rounds
  each, same build): first poll loop (word by word) 18.055 x4 vs default 18.02 x4 (+0.035); batch re-poll (all stale
  words of a batch reloaded together: one round trip per pass) 18.04 vs 18.03 (0). Diagnosis arm, tags AND barriers
  (mk.preload + 262144): default 18.000 / tags + barriers 18.014 / tags without barriers 18.034 (3 pairs). **The
  tags cost +0.014 and removing the 32 barriers costs another +0.02: the grid barrier mechanism is not the transition
  cost.** What a transition costs is the dependency itself (every group waits for the slowest group's last rows; DRAM
  drains and refills), which data-as-sync does not remove. v8 dropped, code reverted (design kept above).
  Literature check after the result: arXiv 2611.00495 ("Why residency can mislead", H100): release fences slow down
  under saturated traffic (2.8 -> 17.2 us), ordered persistent signaling lost to separate kernels with early loads;
  our relaxed polling avoids those fences and still gained nothing, so that mechanism is not ours either.

## 2026-12-14 · K6 v9 (dropped): row placement, groups, dispatch length

- Tail rounds: O / down have 2048 rows over 112 simdgroups (18.3 rounds); tg-major round robin puts the 19th
  round's 32 rows on groups 0-3 only. Three placements, all bit-exact (Mac 51 / 51 each), interleaved A/B normed
  C = 128, 3 pairs (sources: CUTLASS persistent / Stream-K tutorial, wave quantization notes, SplitK arXiv
  2402.00025; nothing measured for memory-bound GEMV tails):
  - simdgroup-major numbering everywhere (w0 = sg x G + tg): 18.285 vs 18.16 (+0.12): a core no longer streams
    neighbouring rows;
  - contiguous block of rows per group: 18.248 vs 18.175 (+0.07);
  - only the last partial round simdgroup-major: 18.200 vs 18.174 (+0.026).
  -> the default (all 112 simdgroups sweep one contiguous window of rows together) is the best DRAM pattern, and the
  tail is not where the time goes. All reverted.
- G = 16 (W = 128 divides every phase's rows exactly): not co-resident at 126 GPRs (2 groups per core max): the
  barrier spins until iOS kills the command buffer (GPU timeout); the phone recovered at once.
- Phases per dispatch with today's bodies (normed C = 128): 1 -> 18.32, 2 -> 18.16 / 18.24, 3 -> 18.165, **6 ->
  18.15**, 12 -> 18.38, 96 -> 21.41. Extra hardware boundaries cost ~2 us each (more than a grid barrier here); above
  6 the v2 n^2 dispatch quirk binds (empty skeleton 0.52 / 0.83 / 5.87 ms at 6 / 12 / 96, the bare loop and the
  plain variant the same: v2's finding reproduced, still unexplained). 6 stays.

## 2026-12-14 · K6 v10: the A20's coherent-store loop penalty, found and removed

- Accounting that pointed here: with all work and no barriers the step is 18.05 (normed C = 128) and the empty step
  without barriers 0.52, so barriers + dependency drain cost only ~0.10 ms and the work streams at ~111 GB/s; the
  0.52 ms skeleton (16 dispatches of 6 phases) was the biggest overhead left, mostly v2's "n^2 dispatch quirk".
- Binding test (mk.preload bits 20-23, diagnosis, removed): 6 extra empty loop iterations at the end of every
  dispatch add +1.02 ms to the empty step (the n^2 model: +1.09) and **+0.54 ms to the real step**: the quirk binds
  about half under real work, so at 6 phases per dispatch it was worth ~0.15-0.2 ms.
- Bisect, corrected: the pXX diagnosis variants of v2 were confounded: in `case 3` (O) and `case 5` (down) the
  `if ((PARTS >> n) & 1u)` guard covered only the first statement, so the O and down bodies (and the attention /
  combine touches) were compiled into every variant. With the guards fixed (96 phases in one dispatch, nothing
  executed): empty loop 0.289 ms, grid barrier only 0.284, any one phase body (qkv / attention / combine / O /
  gate/up) 5.85, down 6.22. Substitutes for the combine body: one coherent load + store 5.87, a math-only value stored
  to `att` 5.86, **the same value stored to `out` 0.297, or to `att` through a non-coherent alias 0.299**. The trigger
  is a **store through a coherent(device) pointer anywhere in the loop**, executed or not; coherent loads are fine
  (the debug dump reads coherent scratch: flat). Every iteration of a dispatch then costs more than the previous one
  (~0.63 us x n^2 per dispatch of n iterations, independent of the group count, the persistent attribute and the
  shader line tables). The Mac (M2 Max) compiler does not do this (0.22 ms flat). No documentation or report of it
  found (searches: Apple forums on Metal loop slowdowns, preemption; arXiv 2611.00495).
- Fix: every scratch / partials store goes through a plain `device` alias of the same buffer (reinterpret_cast from
  the coherent(device) kernel argument); every read of another threadgroup's output stays coherent(device); the grid
  barrier (threadgroup_barrier(mem_device), then a device-scope seq_cst fence before the arrival) publishes the
  stores. Checked: Mac 54 / 54; A20 8 / 8 (incl. 20-step decode sequences at C = 128 / 1536 / 8320 bit for bit vs
  the default, 30-repeat tests, default-splits tests vs the graph).
- Results (A20, normed C = 128): empty step 0.551 -> 0.261 ms; step 18.147 -> 17.993 (3 ABAB pairs). The empty step
  is now flat in the dispatch length (0.264 at 6 phases per dispatch, 0.269 at 96), so long dispatches stop hurting:
  6 -> 18.01 / 18.00, 12 -> 17.96 / 17.91, 24 -> 17.96 / 17.95, 48 -> 17.94 / 17.94, **96 (the whole step in one
  dispatch) -> 17.94 / 17.87**. Full step vs the graph (3 rounds): 6 phases per dispatch x0.993 / 0.999 / 0.995;
  **one dispatch x0.997 / 1.001 / 0.997** (C = 128 / 1536 / 8320; was x0.986 / 0.990 / 0.986).
- Defaults now: plain stores (the only path; the coherent-store kernel is gone) and mk.phases_per_dispatch 96. Test
  test_step_decode_sequence: 20 decode steps on one cache vs the graph, bit for bit (rows and KV).
- Lesson (also in docs/megakernels/apple-gpus.md): on the A20, never store through a coherent(device) pointer inside
  a long-running loop; store through a plain alias and read through the coherent one. The v1 "shorter dispatches run
  faster" and the v2 empty-loop n^2 were this one effect; levers measured under it (v1-v9) may read differently now.
- Re-tune under v10 (normed C = 128, each against an adjacent default run ~17.94 ms): mk.preload 3185 +0.03, 3187
  +0.02, 3188 +0.06, 3170 0, 3122 (no attention-window touches) +0.04, 2162 0, 3954 0; mk.attn_splits 2: 0, 4: +0.38.
  Defaults unchanged.

## 2026-12-14 · K6 v11: raw residual out + rmsnorm folded into the certified head (mk.final_norm = 0) · dropped
- Idea: the step's last phase writes the raw residual and the head's screen normalizes it (the graph's
  rmsnorm_lm_head_argmax_cert_opt), removing the final rmsnorm phase + its grid barrier from the megakernel.
- Result: bit for bit (Mac 57 / 57, A20 3 / 3 new tests), full step 19.944 / 20.374 / 22.487 vs 19.948 / 20.387 /
  22.483 ms (C = 128 / 1536 / 8320): neutral. Dropped, code reverted.

## 2026-12-14 · Phase isolation under v10 + certified-head studies · measurements
- mk.skip_phases on the v10 kernel (normed C = 128, 2 rounds; ms): no work 0.654; gate/up only 10.436; O + down only
  6.316; qkv only 2.344; attention + combine only 0.888; everything 17.938. Marginals: gate/up 9.78 (1.07 GB: 109.8
  GB/s), O + down 5.66, qkv 1.69, attention + combine 0.23; they add up to the full step within 0.08 ms (the phases
  are independent now). Against the graph's per-op times (gate/up 9.59, O + down 6.01, qkv 1.82, attention + combine
  0.47) gate/up is the only phase still slower (+0.19 ms); the skeleton (0.65) eats the rest of the phases' lead.
- Narrower screen for the certified head (study on the 240 real decode states of the 1B goldens, scratch script,
  float64 model of the screen's bound): 6-bit survivors median / p90 / p99 / max 6 / 32 / 160 / 160; 5-bit 72 / 678 /
  47378 / 47378 (mean 1004, 1.7 % of tokens > 32k survivors = the all-rows fallback); 4-bit median 43191 (useless).
  A 5-bit screen would read 33 MB less (~0.3 ms) but pays ~0.1 ms on average in rescores / fallbacks with multi-ms
  spikes, and it is a head algorithm change the graph could take too: parked.
- Screen ALU (prof-lokinfer lines, M2 Max ISA): ~5 instructions per weight (bitfield extract, isub, s32 -> f convert,
  fmul32, fadd32). Prototype: the exact 1024 + u half trick (code | 0x6400 as a half, minus 1056, the
  FasterTransformer / Marlin "magic number" conversion) + an explicit fma: 4 instructions, no convert (fmadd32 reads
  16-bit sources directly). A20 GPU busy 1.977 / 1.991 vs 1.992 ms: the screen is not ALU-bound. 32 rows per
  simdgroup instead of 8 (x prologue amortized): 1.947 / 2.014: noise. Both reverted; the screen's 104.9 GB/s stays
  unexplained (no limiter counters on the A20 from the CLI).

## 2026-12-14 · K6 v12: certified LM head inside the persistent dispatch (mk.head = 1) · kept, default
- Idea (plan lever 6, prior art: LM head over all cores with the argmax fused in published megakernels): the graph's
  lm_head_argmax_cert_opt (6-bit screen 1.966 ms at 104.9 GB/s + select / rescore / argmax, 4 dispatches) as phases
  of the megakernel: no dispatch boundary between the last layer and the screen, the screen streamed by the
  persistent grid (one simdgroup per head row, the GEMV phases' row order), 3 more grid barriers.
- Design (megakernels/llama3_1b/head.h, new op llama3_1b_step_mk_gpu -> the token): every group normalizes the row
  itself into threadgroup memory (the final norm's arithmetic: the graph head's input bit for bit), screen ->
  barrier -> select (atomic survivor list, cap 4096; the counter is cleared by group 0 at the start of the step) ->
  barrier -> rescore (lk_f16o_cert_rescore_ks<4, 2>'s per-row arithmetic: its 4 K slices replayed by one simdgroup,
  simd_sum each, summed in slice order from 0) -> barrier -> argmax on group 0 (torch's order: NaN max, ties ->
  smallest row; a total order, so the token does not depend on the list order). No row or more than 4096 survivors
  -> every row is rescored; mk.head = 2 forces that path for the tests.
- Checks: Mac 59 / 59; A20 10 / 10 head + golden tests (20-step greedy sequences at C = 128 / 1536 / 8320 fed back
  token by token == the graph at every step, forced fallback, the short / medium goldens == the per-op decode).
- Result (A20, full step, interleaved, 2 rounds x 2 each): head inside 19.819 / 19.816, 20.242 / 20.264, 22.351 /
  22.351 ms vs head after 19.926 / 19.924, 20.356 / 20.343, 22.461 / 22.456 (C = 128 / 1536 / 8320): -0.10 / -0.10 /
  -0.11 ms. vs the graph: **x1.002 / 1.007-1.008 / 1.002** (head after: x0.997 / 1.002 / 0.997). Kept as the default.
- Where the step stands after v12 (C = 128): head = full step - normed = 19.82 - 17.94 = 1.88 ms vs its floor 1.85
  (206 MB at 111.6 GB/s): the in-kernel head is at its floor. Step floor 17.42 (layer bytes) + 1.85 (head) + 0.28 (no
  work, no barriers) = 19.55 ms; the step is at 19.82 (98.6 %). Left: barrier drains 0.14 (all work without barriers
  17.81 vs 17.94 normed), streaming 0.11 (17.53 ms of layer work = 111.0 GB/s). Plain f16 weights fix the bytes.

## 2026-12-14 · K6 v13: head code rows touched in the last layer's barrier window (mk.preload + 128) · dropped
- Idea: the last down phase's split barrier touched nothing (the next-layer touch returns after layer 15); touch each
  simdgroup's first 2 rows of the head's codes there (one word per 128-byte line), as the K6 v3 touches do for the
  next GEMV phase (the weight-prefetch-in-the-previous-kernel's-prologue idea of dependent launches, CUTLASS docs).
- Result (A20, full step, interleaved, 2 rounds x 2): 3314 19.808 / 19.820, 20.256 / 20.246, 22.364 / 22.361 vs 3186
  19.814 / 19.830, 20.245 / 20.240, 22.361 / 22.411 ms -> within 0.01 ms (the screen's first rows were a few us of a
  1.88 ms phase). Dropped, reverted. Megakernel vs the graph in these runs: x1.002-1.003 / 1.008 / 1.002.

## 2026-12-14 · Forward pass recorded (results.html "Llama-3.2-1B-Instruct f16 MegaKernel", K6 v12)
- All 9 decode contexts of the 1B forward-pass page, megakernel vs the per-op graph in one LokiHost session (ab_mk_iphone,
  3 rotated rounds; C = 128 re-run with 5 rounds twice: the session's first context had a 0.011 round spread), ms:
  | C | graph | megakernel | x |
  |---|---|---|---|
  | 128 | 19.867 | 19.841 | 1.001 |
  | 384 | 19.957 | 19.879 | 1.004 |
  | 1024 | 20.209 | 20.080 | 1.006 |
  | 1280 | 20.304 | 20.159 | 1.007 |
  | 1536 | 20.398 | 20.253 | 1.007 |
  | 2176 | 20.649 | 20.476 | 1.008 |
  | 4096 | 21.134 | 21.049 | 1.004 |
  | 8192 | 22.364 | 22.316 | 1.002 |
  | 8320 | 22.400 | 22.374 | 1.001 |
  Ahead at every context, by 0.1-0.9 %: the mid contexts gain from the 3-split attention, the short ones only from the
  head's dispatch boundaries, the longest ones least (attention streams the KV at the graph's rate).

## 2026-12-14 · Attention bound after v12 (before the split re-race)
- KV bytes per step at C: 16 layers x C x 8 KV heads x 64 x 2 (K, V) x 2 B = 32 KiB x C. Step(C) - step(128), measured
  vs that stream at 111.6 GB/s: C = 2176 0.635 vs 0.64 ms, C = 8320 2.53 vs 2.44 ms. Attention streams the KV at the
  probe ceiling already: <= ~0.1 ms left at 8320, nothing at mid contexts.
- Units = 8 KV groups x splits over 14 threadgroups: 3 splits = 24 units = 2 waves at 86 % fill; 7 splits = 56 = 4 exact
  waves. A balanced (stream-K / lean-attention-style) decomposition is not worth building for <= 0.1 ms; a short
  3 / 5 / 7 race at the long contexts checks the fill effect.

## 2026-12-14 · K5 E2E records #1-#3: harness and thermal problems (nothing recorded yet)
- #1 / #2: round 2 never started: after the round's thermal wait, every in-process `.coredevice.local` lookup failed
  (hang, then errors) and LokiHost refused connections once `timeout 300` killed the wait script mid-poll. Fixed in the
  harness: `remote._resolve` asks CoreDevice for the tunnel address first (connect 0.22 s instead of 5+ s); run.py
  relaunches the host when the post-wait reconnect fails.
- #3: the relaunch worked, but round 2 ran throttled (megakernel 25-28 ms TPOT, TTFT 1.5-2x): stopped before --record.
- Round 1 of #2 (graph first, cool): TPOT graph / megakernel 19.61 / 19.55, 19.81 / 20.04, 20.00 / 20.21,
  20.43 / 20.50, 22.07 / 22.06, 20.32 / 20.62 ms, but the megakernel block's identical prefill was 13-57 % slower:
  the second block of a round runs hot. One wait per round cannot compare engines ~0.5 % apart.
- Change: run.py's iPhone path now waits (capped) before EVERY engine block, as iphone_baselines.py already did, and
  stores the thermal state per timed run (row: worst state + thermal_mix).

## 2026-12-14 · K5 E2E recorded (record #5, paired A/B harness): 5 / 6 wins, prompt-xl x0.996
- run.py ran lokinfer (per-op graph) and the megakernel PAIRED: both pipelines loaded, every timed request an A/B
  pair with alternating order (records #1-#4 lost rounds to a hung mDNS lookup / a host killed by `timeout`'s group
  SIGTERM, or ran engine blocks on a heat-soaked phone: second block +13-57 % prefill, TPOT up to +40 %).
- 2 rounds x 3 repeats, round 1 mostly fair, round 2 serious (symmetric thermal mix per scenario). Every one of the 36
  megakernel generations equals lokinfer's ids (incl. 1024-token answer-long): long free run + soak covered.
  | scenario | graph TPOT | megakernel TPOT | x |
  |---|---|---|---|
  | chat-short | 19.65 | 19.58 | 1.003 |
  | answer-long | 22.96 | 22.72 | 1.011 |
  | balanced | 23.28 | 22.70 | 1.026 |
  | prompt-long | 23.04 | 21.46 | 1.074 |
  | prompt-xl | 24.45 | 24.56 | 0.996 |
  | multiturn-warm | 24.53 | 23.33 | 1.052 |
- Throttling favours the megakernel (round 1, fair: x1.003-1.009; round 2, serious: up to x1.11 on prompt-long),
  except at the longest context: prompt-xl tied in round 1 (22.04 vs 22.05) and lost in round 2 (27.08 vs 26.85).
  Hypothesis: at C ~ 8.2-8.3k the megakernel's 3 key splits (24 units on 14 groups) vs the graph's 17 splits; at
  lower clocks the less parallel attention stretches more. -> Level 3 loser: back to the kernel (attention splits at
  long contexts), race including a hot phone.

## 2026-12-14 · K6 v14: attention key splits at long contexts (for the E2E prompt-xl loser) · dropped
- Race (ab_mk_iphone, hot phone: `serious` throughout, 3 rounds, megakernel vs the per-op graph per arm), x:
  | mk.attn_splits | C = 4096 | C = 8320 |
  |---|---|---|
  | 3 (default) | 1.018 (spread 0.30: a throttle burst) | 1.004 (spread 0.003) |
  | 5 | 1.005 | 0.999 (spread 0.30: a burst) |
  | 7 | 1.005 | 1.005 |
  | 0 (graph rule, 16 at 8320) | 1.004 | ~0.998 |
- No split count gains on the clean cells (+-0.001), as the attention bound predicted (KV streamed at the probe
  ceiling). Dropped; 3 stays. The step A/B on a hot phone does not reproduce the E2E prompt-xl x0.996 (x1.004 here):
  E2E round 1 tied (22.04 vs 22.05), round 2's loss (27.08 vs 26.85) came from a +-5 ms throttled round. Not
  re-recorded (identical code); the cell stays a recorded loser until a long-context change lands.
- Raw: perf/megakernels/k6-v14-splits-iphone-2026-12-14.jsonl.

## 2026-12-14 · K6 v15: attention phase isolation + register double buffer (mk.attn_pf) · dropped
- Isolation (normed, mk.skip_phases; masks 63 = no work, 61 = attention only, 57 = attention + combine):
  attention = 0.18 ms at C = 128 and 2.70 ms at C = 8320; the 268 MB of extra KV in 2.52 ms = **106 GB/s, 95 % of the
  probe** (GEMV phases ~111 GB/s); combine ~0.02-0.08 ms. KV layout [pos][kv head][64]: a unit reads 128 B per key at
  a 1 KiB stride (FlashInfer reports no fp16 difference between token- and head-major layouts on its GPUs).
- v15: the transposed-reduce loop loads the next 8 keys' K / V before the current keys' math. Race (tokens checked):
  x1.002 / 1.002 / 0.998 at C = 128 / 4096 / 8320 vs the default's x1.004-1.005 at 4096 / 8320: slower (more live
  registers in the loop; on the Mac's 1-group fallback it even hit the GPU watchdog). Dropped, reverted.
- Raw: perf/megakernels/k6-v15-attnpf-iphone-2026-12-14.jsonl.

## 2026-12-14 · K7 step back: is anything left besides overhead? (bandwidth sweep + multi-token study)
- Fixed cost of a step, broken down (mk.skip_phases): the empty megakernel (mask 255, no phase work) costs 0.270 ms per
  call, the bare phase walk (mask 127) +0.014 ms; nearly all of it is host submit -> completion, which E2E pipelining
  hides. Against the byte floor (2.15 GB per token at 111.6 GB/s = 19.3 ms at C = 128), E2E TPOT chat-short shows
  ~0.34 ms of overhead for the graph and ~0.27 ms for the megakernel: removing every remaining microsecond would give
  at most x1.018 over lokinfer's graph. Why the published 20-60 % megakernel gains do not transfer: an H100 GEMV of a
  1B layer matrix takes 3-20 us, about the same as a kernel boundary; here the same matrix takes 75-600 us (DRAM ~30x
  slower), so ~100 boundaries are < 2 % of the step.
- Is 111.6 GB/s the real ceiling? New sweep bench/kernels/stream_probe.mm (LokiHost `--run-stream-probe`; Mac CLI
  with -DLK_STREAM_MAIN): 1 GiB hash-filled private buffer, 68 read patterns, 30 rotated rounds, GPU time, 0 errors.
  | pattern | GB/s (median) |
  |---|---|
  | grid-stride, 8 B per lane, 3,584 threads, 1 load in flight | 102.9 (worst) |
  | grid-stride, 16 B per lane, 1 M threads, 4 in flight (lk_probe_read) | 110.7 |
  | grid-stride, 32 B per lane, 1 M threads | **112.0** (best) |
  | 1 MiB chunks round-robin over 14 / 112 groups | 111.9 / 111.8 |
  | one simdgroup per 4 / 16 KiB row, 112 simdgroups (the megakernel's GEMV pattern) | 111.0 / 111.1 |
  | one contiguous chunk per group, 8 in flight | 103.5-105.8 |
  | 32 dependent dispatches at the layer op sizes vs 16 x 64 MiB | 110.2 / 110.4 |
  | SLC: working set 4-16 MiB re-read / 32 MiB / >= 64 MiB | ~190-207 / 117 / 110 |
  Ceiling confirmed: <= 0.9 % between the megakernel's row pattern and the best pattern; the SLC gives only ~1.9x DRAM
  and holds ~16-24 MiB. Raw: perf/megakernels/k7-stream-probe-iphone-2026-12-14.jsonl.
- So with plain f16 bytes and one token per weight pass, the megakernel is near its end (best case x1.018 + <= 0.9 %).
  The only lever in the 20-60 % class: read the 2.15 GB once for several tokens. Exact speculative decoding does that
  without changing a single output token (greedy verification keeps the drafted prefix that equals what 1-token decode
  would produce). Offline study bench/e2e/spec_acceptance.py on the 6 recorded scenarios (lokinfer's own greedy ids),
  prompt-lookup drafts (n-gram 3..1, newest match), k = 2 drafted tokens per pass:
  | scenario | tokens / pass | est. TPOT x (pass cost 1.08 / 1.11 for 2 / 4 tokens) | pessimistic (+6 % per token) |
  |---|---|---|---|
  | chat-short | 1.07 | 1.02 | 1.01 |
  | answer-long | 1.53 | 1.43 | 1.40 |
  | balanced | 1.26 | 1.18 | 1.16 |
  | prompt-long | 1.36 | 1.26 | 1.23 |
  | prompt-xl | 1.33 | 1.24 | 1.22 |
  | multiturn-warm | 1.37 | 1.30 | 1.28 |
  k = 1 gives the best worst case (chat-short x1.02), k = 2 the best average; k >= 4 loses on chat-short (drafts with
  little support). The pass-cost numbers are from another Apple GPU project (M5 Pro), not ours: K8a measures them.
- Research: prompt lookup decoding (apoorvumang/prompt-lookup-decoding: ~2.4x on summarization / context QA with a
  large model), Lookahead decoding (greedy verification bound by the acceptance rate), PROMTEC (multi-candidate
  lookup), a 2026 speculative benchmark (chat tokens ~49 % drafted vs JSON / code 88-95 %); no public head-to-head of
  chunked vs grid-stride DRAM streaming on Apple GPUs was found (hence the sweep).
- Next: K8 (multi-token verify pass), kernel level first: the m-token GEMV pass cost on the phone.
- CPU + GPU together (stream_probe.mm mix mode, LokiHost `--run-stream-mix`, 3 s windows x 3 rounds): GPU alone
  111.2 GB/s; CPU alone 61.7 (1 thread) / 79.4 (2) / 104.9 (4) / 106.7 (6, best window 112.6); GPU + 1 / 2 CPU
  threads: total 112.1 / 113.1 (best 113.3); GPU + 6 threads: 98.5 (contention). A second, unrelated client hits the
  same ~112-113 GB/s and the sum never exceeds ~113: the DRAM's deliverable ceiling is ~113 GB/s = 98 % of the
  inferred 115.2 GB/s peak (96-bit LPDDR5X-9600). A faster 10667 part (128 GB/s) is ruled out in practice (both
  clients would leave 12 % unused). Raw: perf/megakernels/k7-stream-mix-iphone-2026-12-14.jsonl.
- Theoretical TPOT bound with plain f16 bytes (2.146 GB + 32 KB per context position) at 113.3 GB/s: chat-short
  19.02 ms vs the megakernel's 19.85 step (x1.04), prompt-xl 21.35 vs 22.37 (x1.05); at the 115.2 spec x1.06-1.07.
