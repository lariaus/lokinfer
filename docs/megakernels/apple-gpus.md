# Megakernels on Apple GPUs (Metal), and the A20 Pro

What Metal offers for a persistent decode kernel, what is known about the iPhone 18 Pro Max's A20 Pro, what earlier
Apple-side attempts found, and what must be measured on the device before designing. Concepts:
[megakernels-explained.md](megakernels-explained.md); NVIDIA-side projects: [prior-art.md](prior-art.md). Tags:
**[lk]** measured by lokinfer, **[doc]** Apple documentation / SDK headers, **[ext]** measured and published by someone
else, **[U]** unverified (rumour or derived), **[inf]** our inference. Earlier study:
[../impl-notes/megakernels-apple-gpu-research.md](../impl-notes/megakernels-apple-gpu-research.md).

## 1. The A20 Pro (iPhone 18 Pro Max)

| fact | value | tag |
|---|---|---|
| GPU family | Apple11 (`supportsFamily(Apple1..11)` true; first Apple GPU family with compute forward-progress guarantees) | [lk] 2026-11-30 probe; the Oct 2026 feature tables list Apple11 = M6 and have no A20 row [doc] |
| GPU cores | 7 | [ext] (notebookcheck) |
| memory bandwidth | Apple: "+50 %" over A19 Pro (76.8 GB/s, LPDDR5X-9600 x 64 bit) and "the widest memory interface ever shipped in an iPhone"; 115.2 GB/s quoted without a source | [U] |
| bandwidth seen by lokinfer | 1B decode GEMVs ~112-126 GB/s (diary llama3-1b-e2e-f16-iphone-gpu.md); "probed 112 GB/s" | [lk], to re-measure with a clean streaming kernel (plan K2) |
| SLC | A17 Pro 24 MB, A19 Pro 32 MB [U]; A20 Pro unknown | [U] |
| threadgroup memory | 32 KB per threadgroup | [doc] |
| persistent threadgroups recommended | 238 / 56 / 28 / 7 at 32 / 128 / 256 / 1024 threads per threadgroup (`recommendedPersistentThreadgroupsPerGrid`) | [lk] |
| matrix units | `simdgroup_matrix` 8x8; MSL 4 tensor ops (MPP); neural accelerators per GPU core: no gain expected for M = 1 GEMV (decode is bandwidth-bound) | [doc] + [inf] |

## 2. Persistent kernels in Metal

- **Forward progress (Apple11)** [doc]: `MTLComputePipelineDescriptor.forwardProgressUsage` (`.automatic`, `.weak` for
  infrequent spin loops / locks, `.simdGroupParallel` for frequent blocking), the `[[persistent]]` and
  `[[forward_progress_usage(...)]]` kernel attributes, `optimizeForPersistentKernel = YES` ("long-lived kernels with
  non-specific grid sizes, such as producer-consumer models"), and
  `recommendedPersistentThreadgroupsPerGrid(forThreadsPerThreadgroup:)`. Mirrored on the MTL4 descriptors. No WWDC
  session or guide exists; the API docs and the SDK headers are all there is.
- **Atomic wait / notify** [doc, SDK headers only]: `atomic_wait_explicit_simdgroup`, `atomic_notify_all_simdgroup`
  (and `_one_`, `_value_` variants), declared under `__HAVE_ATOMIC_WAIT_NOTIFY__` for `__METAL_VERSION__ == 410`; the
  whole simdgroup waits. Builds and runs on the A20 Pro; the same pipeline fails to build on the M2 Max (Apple8)
  [lk].
- **Before Apple11 there is no guarantee**: an Apple engineer (2021) warned that threadgroups need not launch in order
  or be scheduled fairly; spin-wait scans hung; the Futhark Metal backend hung on an M5 with an inter-block lock;
  scratchy hung on an M1 Max and gave wrong logits on a base M5 under other GPU load [ext].
- **Measured in K1 (2026-12-13)** [lk]: `recommendedPersistentThreadgroupsPerGrid` follows the pipeline, not just the
  thread count: **21** groups of 1024 threads for the light smoke kernel vs **7** for the 2026-11-30 GEMV probe (more
  registers), so the grid size must be read from the real pipeline. A bounded-spin counter barrier (mk_grid.h) ran
  25,600 times on the A20 Pro at G = 21 with 0 errors. On the M2 Max (recommended 0) two 1024-thread groups never
  overlapped: the first group's barrier spun 37 s until its bound, and the second group only started once the first
  left. Off Apple11, use one group (functional runs) and keep every wait bounded.
- **Within one simdgroup, a spin handoff deadlocks** (lockstep execution); handoffs must go between simdgroups
  (142-230 ns on M3 Pro / M5 Pro) [ext, mpk-apple probes].
- **Watchdog / preemption** [ext]: a running dispatch was not preempted on an M3 Pro (work on another queue waited
  1.2-1.4 s); macOS kills compute that starves the display after ~0.5-1.2 s and a non-progressing kernel after ~5 s.
  iOS limits are not published [U]; lokinfer hit `MTL4CommandQueueErrorDomain` 1 on long command buffers [lk]. One
  dispatch per decode step (~20 ms) is safe; a whole-generation kernel is not [inf].

## 3. Memory model: how one threadgroup hands data to another

- MSL spec 4.1 [doc]: before MSL 4.1 `memory_order_relaxed` is the only order for atomic operations;
  `atomic_thread_fence(mem_flags, memory_order_seq_cst, thread_scope_device)` exists since Metal 3.2; MSL 4.1 adds
  acquire / release / acq_rel on atomics, fences and barriers.
- **Coherence** [doc]: "By default, memory in the device address space has threadgroup coherence." A buffer declared
  `coherent(device)` makes writes visible across threadgroups "if you properly synchronize them" (Apple6+).
- Field reports [ext]: on an M1 Pro a seq_cst device fence did not make plain stores visible to another threadgroup
  at large grids, `coherent(device)` fixed it (the same code worked on an A17 Pro); a barrier with neither fence nor
  `coherent` read 96 % stale data (arXiv 2610.31479); with fences on both sides and plain buffers, one project counted
  0 errors in 2.62 M handoffs (M2 Max).
- **Protocol lokinfer uses** (the 2026-11-30 probe's, to be stress-tested in K2):
  - producer: every thread stores to `coherent(device)` buffers -> `threadgroup_barrier(mem_flags::mem_device)` -> one
    thread `atomic_thread_fence(mem_device, seq_cst, thread_scope_device)` + `atomic_fetch_add_explicit(ctr, 1,
    relaxed)` (MSL 4.1: release);
  - consumer: one thread (or one simdgroup) polls `atomic_load_explicit(ctr, relaxed)` until it reaches the target
    (or `atomic_wait_explicit_simdgroup`) -> device-scope fence (acquire / seq_cst) -> `threadgroup_barrier` -> all
    threads read through `coherent(device)` pointers.
- **Measured 2026-12-14 (K6 v10), A20 Pro: a store through a `coherent(device)` pointer inside a long-running loop is
  expensive even when it never executes.** With one such store anywhere in the megakernel's phase loop, every loop
  iteration of a dispatch costs more than the previous one: ~0.63 us x n^2 per dispatch of n iterations (96 empty
  iterations: 5.9 ms instead of 0.3 ms), the same with 1 or 14 threadgroups, with or without the persistent
  attributes and shader line tables. The same value stored to a plain buffer, or to the same memory through a plain
  (reinterpret_cast) alias, is flat; coherent *loads* are flat. The M2 Max compiler does not do it. Under real work it
  bound about half (6 extra empty iterations per dispatch: +1.02 ms empty, +0.54 ms real step). **Protocol now**: stores
  through plain `device` aliases, cross-group reads through the `coherent(device)` argument, publication by the grid
  barrier (`threadgroup_barrier(mem_device)`, then a device-scope seq_cst fence before the arrival atomic). Checked bit
  for bit on the A20 (20-step decode sequences, 30-step repeats) and on the M2 Max; the M1 Pro field report above
  (plain stores not visible at large grids) is the risk to re-check on every new GPU generation.
- Device atomics: 32-bit int add / min / max; `atomic_float` add on device (Apple7+); no f16 / bf16 atomics; 64-bit
  atomics limited [doc]. Reductions therefore go through partial buffers summed in a fixed order (bitwise
  reproducible) [inf].
- Counters: monotonic, target = epoch x participants, or zeroed per command buffer.

## 4. Occupancy, caches, async copy

- Registers, threadgroup memory and stack share on-chip storage dynamically from Apple9 on ("dynamic caching"); an
  occupancy manager throttles under register / L1 / DRAM pressure [doc, tech talks 111431 / 111375]. One register
  allocation covers every op of a megakernel, so its fattest op sets the occupancy of all [ext].
- Measured elsewhere [ext]: ~12 simdgroups per core run at full speed on an M3 Pro (16: 1.5x slower, 32: 2.6x); on a
  base M5 one 1024-thread threadgroup per core was best and a second one per core starved. Must be measured on the A20.
- **No async copy** (no TMA / cp.async; `simdgroup_async_copy` is undocumented and emulated on M3 / M4) and **no
  prefetch instruction** [doc + ext]. Weights must be streamed into registers by the threads that use them.
- Threadgroup memory was measured no faster than device memory for hot reads (36 vs 37 ns, M5 Pro) [ext].
- **Prefetching the next op's weights into the SLC was slower in two projects** (mpk-apple: +27 us per layer for a
  9.4 MB slab alongside attention; metal-megakernels on an M5) [ext]. On NVIDIA the one narrow win was prefetching
  only what fits into a window where DRAM is otherwise idle (attention at short context) [ext]. To test, not assume.
- Load pattern: 16-byte lane interleave (one load instruction covers a contiguous 512 B per simdgroup) reached 93-96 %
  of nominal bandwidth vs 65-70 % for lane-contiguous sub-ranges (mpk-apple, M5 Pro); a real GEMV gained +16 % [ext].
  Dense GEMV was best with one row per step on half the simdgroups (metal-megakernels, M5: LM head 116 -> 135 GB/s)
  [ext].

## 5. What a boundary costs on Apple GPUs

| mechanism | measured | tag |
|---|---|---|
| dependent dispatch boundary (GPU side) | 1.3-1.8 us (M3 Pro / M5 Pro), 1.38-1.40 (M5 Pro), 2.3-3 us dependent tiny MLX kernels (M5), 3.04 us (M4 Pro, MLX), 4.1 us fixed cost per dependent bare GEMV (M2 Max, drain + ramp) | [ext] / [lk] |
| in-kernel barrier (static, fenced) | 1.97-2.47 us (M5 Pro), 2.1-2.6 (3.1-3.9 fenced) (M3 Pro), ~1-1.2 us (base M5), 0.38 us (256-thread threadgroups, M4 Pro) | [ext] |
| work stealing / global claim cursor | 4.25-6.1 us / 87-90 us per op | [ext] |
| **dependent-chain bandwidth bubble** | 24 dependent 2048 x 2048 matvecs ran at **68 %** of the independent rate (M4 Pro); 91 % on M2, 60 % on M3 Ultra | [ext], arXiv 2610.31479 |
| **iPhone A20 Pro, dependent dispatch** (K2, bench/kernels/persistent_probe.mm, 100 runs, GPU time) | tiny 256 x 256 chain: **1.81-1.84 us per op**; 32 dependent GEMVs at 1B layer shapes (970 MB): **110.3 GB/s** | [lk] |
| **iPhone A20 Pro, in-kernel barrier** (same probe, one persistent grid, spin or atomic_wait) | tiny chain: **1.70-1.75 us per op** at G = 7-14 (256 threads), 1.85-1.93 at G = 28; 1B layer shapes: **111.3 GB/s** at G = 7 (+0.9 % over dispatches), -3 % at G = 28 | [lk] |
| **iPhone A20 Pro, chain bubble** | almost none: the dependent dispatch chain already runs at ~96 % of the ~115.2 GB/s DRAM spec (96-bit LPDDR5X-9600, press figure) and ~98.5 % of the measured stream peak (110-112 GB/s, `prof-lokinfer peaks`). Next-op weight prefetch before the wait: no gain at G = 7, -1.5 % to -15 % at G = 14-28. atomic_wait: same as spin at G = 7, worse at G = 28 | [lk] |

So on Apple GPUs an in-kernel barrier is about as expensive as a dispatch boundary: removing launches alone buys
~1-3 % of a 20 ms step. The recoverable loss is the **ramp / tail bubble** of each dependent bandwidth-bound op and
the DRAM-idle windows (attention, norms, handoffs); a megakernel recovers it by overlapping the next op's weight
stream with the current op's tail and the dependency wait [inf].

## 6. Earlier Apple-side megakernels

| project | chip / model | design | result |
|---|---|---|---|
| KevGomes1403/metal-megakernels | base M5, dense 4-bit Qwen / Llama | 32-word instructions + `switch` interpreter, monotonic epoch barrier (fence -> relaxed add -> relaxed spin -> fence), abort word + spin cap, one 1024-thread threadgroup per core, GEMV row tickets, a GPU-side token loop | +0.3 to +8 % vs MLX; "the win was not launch removal (~1.4 of 44 ms)"; deep prefetch and SLC touch-prefetch slower; runtime stride words in inner loops cost 12 %; a hung kernel kept the GPU at 100 % after the process died |
| saurabhghatnekar/metal-megakernel | M2 Max, Qwen3-0.6B bf16 | hard-coded phases, monotonic counter polled with `fetch_or(0)`, fences both sides, bounded spin, a binary search for the largest grid that completes ("certify") | persistent 246-277 tok/s vs mlx-lm 204, but **the plain dispatch chain with the same weights won (291)** |
| lithos-metal / mpk-apple (the MPK author) | M3 Pro / M5 Pro / M5 Max | moved to "a pre-encoded, self-advancing chain of bounded whole-GPU dispatches", one megakernel per layer mixer, ICB replay, GPU-resident step state | ~1.8-2x MLX on a 27B with other techniques; "no in-kernel barrier we could build is meaningfully cheaper than a dispatch boundary" |
| arXiv 2610.31479 (Apple Silicon study) | M4 Pro, MoE block | one dispatch for a whole block | 1.8x slower (forced common geometry 78 us vs 15 us of boundaries), 96 % stale reads without fences, a register-heavier variant could not hold 64 threadgroups and hung |
| scratchy #118 / #150 | M1 Max, base M5 | grid barriers; Apple10 probe | hangs (M1 Max), wrong logits under load (M5); persistent APIs unavailable on Apple10 |
| MLX issue #3313 | — | megakernel request | closed as "not practical for generic inference engines" |

None of them had Apple11's forward-progress guarantee: the A20 Pro is the first Apple GPU where this design is
officially supported [doc + lk].

## 7. Batch-1 decode in the competition (dispatch counts) [ext, agent-read source]

llama.cpp Metal: ~17 dispatches and ~13 barriers per layer (~277 dispatches, ~210 barriers per token, concurrent
encoder with byte-range hazard tracking). MLX / mlx-lm: ~278 dispatches, ~200-210 barriers, 20-25 command buffers per
token. lokinfer's 1B decode graph: ~84 dependent dispatches per token (5 fused ops per layer + embedding, final norm,
certified head) [lk].

## 8. Measure first on the A20 Pro (plan K2)

1. Streaming read bandwidth: lane-interleaved half4 / half8 loads; 1 or 2 threadgroups per core; 256 / 512 / 1024
   threads; half or all simdgroups issuing. Sets the floor.
2. Dependent vs independent GEMV chain at the model's shapes (the bubble a megakernel can recover).
3. In-kernel counter barrier and handoff cost, idle and under a concurrent DRAM stream; vs a dispatch boundary; spin vs
   `atomic_wait`.
4. Co-resident threadgroups for the real (register-heavy) pipeline: `recommendedPersistentThreadgroupsPerGrid` + a
   certify run.
5. Staleness stress test with and without `coherent(device)` and fences (millions of handoffs, canaries).
6. Register prefetch of the next op's first weights before the wait, on a GEMV -> GEMV toy.

## Sources

- Metal Shading Language Specification 4.1; Metal Feature Set Tables (2026-10-23); MTLForwardProgressUsage,
  optimizeForPersistentKernel, recommendedPersistentThreadgroupsPerGrid, contentionRelief (developer.apple.com); Apple
  tech talks 111375 / 111431 / 111432; WWDC25 205 / 254; Apple developer forum threads 672532, 771118, 749597, 756663,
  831017, 841598, 767853, 721349.
- philipturner/metal-benchmarks; KevGomes1403/metal-megakernels; saurabhghatnekar/metal-megakernel;
  lithos-ai/lithos-metal (+ blog), jiazhihao/mpk-apple (docs/research/apple-gpu-probes.md); arXiv 2610.31479;
  scratchy #118 / #150; diku-dk/futhark PR 2577; MLX issues #3267, #3313, #4475, #4521, #5021; llama.cpp discussion
  #4508 and PRs #2358, #15929, #32947.
- A20 Pro: notebookcheck, 9to5mac, wccftech articles (2026-09).

## Measured in K4 (A20 Pro, iOS 27.2, 2026-12-13)

- **Long persistent dispatches are killed.** A persistent dispatch that ran ~0.4 s ended in a GPU timeout
  (MTL4CommandQueueErrorDomain error 1); the undocumented iOS watchdog (also seen by the GPU progress-model study, arXiv
  2109.06132, and embla-metal issue #12) applies. After it, LokiHost's queue fails every later command buffer until the
  app is relaunched. (Superseded in K6: the slowdown came from coherent(device) stores in the loop; with plain-pointer
  stores the whole step runs as one dispatch, `mk.phases_per_dispatch` default 96. See below.)
- **The recommended grid follows registers + threadgroup memory**: `recommendedPersistentThreadgroupsPerGrid(256)` =
  14 for a kernel at 128 GPRs (+ spills), 28 at 69 GPRs, 21 x 1024 for the tiny smoke kernel. 56 x 256 of the 69-GPR
  kernel still ran (2.7x faster than 28); 112 deadlocked: the recommendation is conservative, the hard limit is real.
- **Persistent tasks must carry their own memory parallelism.** A task that is one row per 256-thread threadgroup with
  threadgroup barriers inside (fine in a normal kernel with thousands of groups in flight) cost ~90 us per row per
  resident group; one simdgroup per row without barriers: ~50x faster. The GPU stayed at its maximum performance state.
- One kernel = the union of its bodies' registers: one heavy body (attention: 128 GPRs) lowers the grid of every phase.
- **coherent(device) loads are expensive on the critical path**: one per GEMV row (the residual, lane 0) cost ~10 us
  per row per simdgroup (O 4x, down 1.5x over their bytes); staging the same data once per phase into threadgroup
  memory (bulk, all threads) put both phases at the bandwidth floor (K6 v1, 2026-12-13).
- **Long persistent dispatches get slower** (not only killed): 2 layers per dispatch 40.4 ms per step vs 1 layer 27.8 ms
  at the same grid; below one layer no further gain.


## Measured in K6 (A20 Pro, 2026-12-13 / 14): corrections and what held

- **Correction to K4's "long dispatches are killed / get slower":** both were one effect, a store through a
  `coherent(device)` pointer anywhere in the persistent phase loop (executed or not) makes each loop iteration cost
  more than the last (~0.63 us x n^2 per dispatch of n iterations; the Mac compiler does not do this). With stores
  through plain `device` aliases (reads of other threadgroups' data stay `coherent(device)`, the grid barrier's
  device-scope fence publishes the stores), the whole ~20 ms step runs as ONE persistent dispatch: no watchdog kill,
  the empty step flat in the dispatch length (0.26 ms), the fastest configuration. Bisect it with the phase bodies
  really compiled out (an `if` guarding only the first statement of a `case` hid the bodies in every variant).
- **The certified LM head belongs inside the dispatch.** Screen (one simdgroup per head row) -> select (atomic list)
  -> rescore (the graph rescore's exact per-row arithmetic) -> argmax, with 3 grid barriers: -0.1 ms per step vs the
  same kernels as 4 graph dispatches after the megakernel; the in-kernel head runs at 1.88 vs a 1.85 ms floor.
- **Bounds that told where the time is** (all with `mk.skip_phases`, normed step, C = 128): no work + no barriers
  0.28 ms, no work 0.63, all work + no barriers 17.81, everything 17.94 -> barriers cost 0.14 ms under load (vs 0.35
  idle), the layer work streams at ~111 GB/s against a 111.6 GB/s probe ceiling. Per-phase marginals from skip masks
  sum to the step within 0.1 ms once the phases are independent (v10), but single-phase GB/s from marginals can read
  above the ceiling (barrier latency moves between the arms): trust the all-work bounds.
- **Things that did not pay on the A20** (each raced in the full step): tagged data-as-sync instead of barriers,
  dynamic row claiming, row prefetch (extra requests hurt: +0.6 ms), sg-major / block row placement, 16 groups (not
  co-resident), folding the final norm into the head, touching the head's first rows in the last barrier window.

## The A20 Pro bandwidth ceiling (K7 step back, 2026-12-14)

- Two very different probes agree: the stream probe `lk_probe_read` (1 M threads, 4 x 16-byte loads in flight each)
  111.7 GB/s, and the dependent persistent GEMV chain (7 x 256 threads, ~230 KB in flight across the chip) 111.3-111.6
  GB/s. Bytes in flight differ by more than 100x for the same number: the limit is DRAM, not latency hiding **[inf]**.
- Theoretical peak **[inf]**: Apple quotes +50 % bandwidth over the A19 Pro (64-bit LPDDR5X-9600, 76.8 GB/s) and "the
  widest memory interface ever shipped in an iPhone" -> 96-bit LPDDR5X-9600 = 115.2 GB/s; 111.7 = 97 % of it (Apple
  GPUs reach ~80-98 % of nominal in public measurements: M2 Pro > 200 of 204.8 GB/s, MLX M=1 GEMV ~80 % on M1 Pro).
- System-level cache: size unpublished for the A20 Pro (A19 Pro reportedly 32 MB); GPU reads allocate into it (side
  channel papers SLAC / EXAM). At 111 GB/s a 32 MB cache turns over every ~0.3 ms: weights cannot stay resident from
  one token to the next; no buffer cache hint exists in Metal.
- Not bandwidth levers on this GPU: `constant` address space, the undocumented simdgroup async copy (reported emulated
  on M3 / M4), next-op prefetch into the cache (lost in two other projects and in our K2), residency sets / hazard
  tracking (CPU-side costs only). What matters: 16-byte loads interleaved across lanes (one instruction = 512
  contiguous bytes): 110.2 vs 81.0 GB/s for row-per-lane in our probe.
- The only documented way to read fewer DRAM bytes is lossless hardware compression of private (blit-filled)
  textures. It would change the bytes read, like a lossless weight format, so it is outside the plain-f16
  scorecard rules (same bytes as the reference engines); unmeasured.
- Consequence for the 1B decode step: with plain f16 bytes fixed, the step (19.82 ms at C = 128) is at 98.6 % of the
  floor computed from the measured probe and ~95.7 % of the inferred theoretical peak.
- Measured sweep (bench/kernels/stream_probe.mm, 2026-12-14, 68 read patterns x 30 rounds on the phone): best
  112.0 GB/s (32 B per lane grid-stride; 1 MiB chunks round-robin 111.9), one simdgroup per 4 / 16 KiB row (the
  megakernel's GEMV pattern) 111.0, lk_probe_read's pattern 110.7, worst 102.9 (8 B per lane, few threads, 1 load in
  flight). The ceiling is a DRAM property, not a pattern property: <= 0.9 % left for the GEMV loads. The SLC re-read
  bandwidth is ~190-207 GB/s up to 16 MiB working sets (only ~1.9x DRAM), 117 at 32 MiB, DRAM speed from 64 MiB.
  Consequence: beyond this, a decode step only gets faster by reading each weight once for several tokens
  (docs/optimization-diaries/llama3-1b-megakernel-iphone-gpu.md, K7).
- CPU + GPU at once (stream_probe.mm mix mode, 2026-12-14): CPU alone up to 112.6 GB/s (6 threads), GPU alone 111.2,
  both together at most 113.3: the DRAM delivers ~113 GB/s to any mix of clients (98 % of the inferred 115.2 GB/s).
- Sources: Apple A20 Pro announcement / leaks (MacRumors, iClarified), TechInsights teardown,
  philipturner/metal-benchmarks, Chips and Cheese M2 Pro iGPU article, Apple tech talk 111431, WWDC22 10159.
