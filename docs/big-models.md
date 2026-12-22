# Working with large models: fast iteration

> Profiling tools: `tools/prof-lokinfer` (Rust) is the profiler; `tools/prof-lokinfer-legacy` is the Python tool it replaced (the same commands and run format, kept as the reference of the parity tests); see [docs/profiling.md](profiling.md) "Two profilers".

Lessons from bringing up Qwen3-ASR-1.7B (4 GB of f16 weights, 2026-11-05/06), the first model that is big for the
Mac's memory and for the iPhone. Everything that is cheap for a 100 MB model (rebuild, upload, a full benchmark sweep,
the test harness's conveniences) costs minutes to hours at 4 GB. Read this before porting the next large model.

## Before you launch anything

- **Estimate the wall time** (calls × runs × cases) and write the estimate down. Anything over ~20–30 min: shrink it
  (short cases first, long cases only where they matter, decision 11's slow rule: 1 warm-up + 3 runs for calls
  > 10 s) or split it into chunks. A full-dashboard sweep of every case once held the Mac for 4.5 h.
- **While it runs, look at it every 5 minutes**: its log, who holds each `/tmp/lokinfer-*.lock` (`lsof -t`), stuck
  processes, the phone reachable, swap. Never wait idle for a notification ([benchmarking.md](benchmarking.md),
  "Long runs: watch them"). A watcher loop that tests "still running?" with `pgrep -f PATTERN` matches its own
  command line and never ends: use `pgrep -f "[p]attern"` (2026-11-06).
- **One big model job at a time** (`/tmp/lokinfer-bigmodel.lock`); weights stay 2-byte and memory-mapped; f32 / f64
  references upcast per layer; long passes chunked. Check `sysctl vm.swapusage` before starting.
- **Never hold the weights twice: it is the #1 cause of thrashing** (user, 2026-11-16). A 16 GB model loaded twice
  fills a 32 GB Mac, the OS pages the weights out and in on every call, and every number is noise (or the run never
  ends). It happens in many ways, so check for each one before a big-model run:
  - numpy / torch arrays still referenced after the GPU copy is made (`sd` kept alive next to the compiled model);
  - two compiled models or graphs of the same weights in one process that don't share their constants. lokinfer
    shares them: constants are wrapped once per process by address (`wrapConstantStorage`, executable.cpp), so graphs
    built from the same arrays / blobs share one GPU copy (measured 2026-11-16, Llama 1B: prefill graph 2.57 GB
    footprint, + the token-io decode graph 2.77 GB; LokiHost: the same for blobs since 2026-11-09). Rebuilding from a
    *new* load of the weights (a second `load_weights`, fresh arrays) is a second copy; the autotuner's per-config
    copies share weights by reference. Tests too: 2026-11-17, each certified-head test called `load_weights_q8_opt()`
    for its own decode graph -> three 8.5 GB copies of the 8B, then a GPU watchdog timeout; fixed with one
    module-scoped weights fixture that every graph of the module is built from;
  - a reference framework next to ours in one process, or two frameworks' processes at once;
  - a framework that copies weights per entry point / function: Core AI specializes `main` and `prefill` each with its
    own copy (the Llama 8B: decode alone fine, 53.5 ms; the first `prefill` call loaded a second 16 GB and thrashed);
    MPSGraph executables likewise; export such models with a single entry point when two copies don't fit. Even then
    Core AI's specialized 8B f16 `main` is a 31 GB MPSGraph `resources.bin` (~2 weight copies, one per execution
    path): decode alone or one prefill shape alone fits a 32 GB Mac, both in one process page;
  - a framework that re-specializes per new input shape and keeps every version in memory: Core AI's 8B, timing the
    4 prefill shapes then decode in one process paged continuously (decode C=128 141 ms vs 56 ms in a fresh process;
    its cache grew by ~16 GB per shape). Time each shape in its own fresh process; a greedy verify (one new shape per
    step) only on a small model;
  - a mmapped file plus a full in-memory copy of it (np.load without mmap, torch.load).
  Watch it, don't infer it: the page-out rate (`vm_stat` Pageouts over 10 s: ~0 when healthy, 300k = 5 GB when
  thrashing) and the process RSS during the run, not only `vm.swapusage` (which keeps old history).
  **iPhone too:** never hold a model twice on the device. One app at a time (a baseline harness app replaces
  LokiHost, `--terminate-existing`); free a model on LokiHost (`dev.free_model`) before loading another variant of it,
  and don't load a prefill and a decode graph of the same weights as two separate models unless they share their
  weights; an iOS jetsam kill or a 2-3x slowdown is the symptom. Check `dev.state()` memory before loading.
  **The iPhone memory limit is 6.1 GB** (iPhone 18 Pro Max, 12 GB RAM): what `os_proc_available_memory()` reports to
  LokiHost with the increased-memory-limit entitlement. Budget 5.6 GB (0.5 GB margin) for weights + KV + activations +
  runtime; ~4.5 GB of weights is the practical E2E ceiling.
- **Disk is a constraint, but a manageable one** (user, 2026-11-16). One 8B f16 model takes ~80 GB across its copies
  (HF snapshot, folded weights, a .lkm, the GGUF, the MLX and Core AI exports, ~16 GB each). Only 2-4 models are in
  active work at a time, so when the disk fills up, delete old models' files (snapshots, folds, exports, .lkm) and
  download / regenerate them when they are needed again. Check `df -h ~` before an export or a download. Derived
  files (.lkm, serve-blobs, folds) go first; ask the user before deleting anything that isn't a model of ours (other
  projects' models, tool caches). Hidden caches grow fast with Apple's stacks (2026-11-16: ~170 GB in one day):
  `~/Library/Caches/coreai-cache` (Core AI specializations, one per model and input shape: 79 GB),
  `$TMPDIR/com.apple.MetalPerformanceShadersGraph` (36 GB), `$TMPDIR/coreai_export_*` (an interrupted export leaves
  its 15 GB), `$TMPDIR/pytest-of-$USER`; all regenerable. Check them after Core AI / MPSGraph work.

## Machine state (timings you can trust)

- **Display asleep → the Mac idle-sleeps** (`pmset sleep 1`): runs pause for minutes (`perf_counter` stops, the
  wall clock does not). Overnight work runs under `caffeinate -i -s` (system awake, display may sleep).
- **Display awake + aerial wallpaper → noisy GPU timings** (prefill 10 s read 64–86 ms across runs). Record GPU rows
  with the display asleep.
- **Other busy processes skew CPU medians**: with 8 pool threads on 8 P cores, any other core-hungry process (the
  editor's renderer) delays every barrier; CPU medians drift 10–15 % above p10 at times.
- **Heat drifts GPU timings ~10 % between separate runs**: only alternating A/B runs (A B A B, same process or back
  to back) decide small changes. The kernel bench reuses its weights from the 48 MB SLC: judge DRAM-bound kernels
  (decode GEMVs) in-model, not there.
- **Other jobs on the Mac poison the reference first.** An engine near the GPU allocation cliff (llama.cpp's 10 GB MoE
  cache, ~16.5 GB GPU-visible) is the first to suffer when any other process takes GPU memory or CPU: MN5 llama.cpp
  decode went 107-113 -> 161-218 ms per token while another session's short audio jobs ran, ours moved far less. A
  "win" measured then is not a win. Before and during a record, watch wired memory (`vm_stat`), foreign heavy processes
  and the reference's per-repeat spread; stop and re-record when it is not quiet.
- **GPU submit cliff (Mac, measured 2026-12-20, M2 Max 32 GB).** Past ~12.5 GB of GPU allocation
  (`MTLDevice.currentAllocatedSize`, i.e. `lk._lokinfer.gpu_allocated_bytes()`), every command-buffer submit pays
  ~1-7 ms in the kernel driver (Metal's submission thread sits in `submitCommandBuffers` -> IOKit trap; the GPU idles
  between buffers). Micro-test: a 0.15 ms op stays at 0.15 ms with 12 GB of extra buffers and goes to 0.9 ms at 14 GB;
  MN5 decode (142 command buffers per token) went 190 -> 850 ms per token from 12.3 to 13.3 GB. No residency-set
  commits, no memory pressure, 13 GB free: it is not paging. macOS exposes no value for the threshold
  (`iogpu.dynamic_lwm = 1`, `iogpu.wired_lwm_mb = 0`); raising it needs root sysctls, so a model must fit its budget
  instead. Find it with `gpu_record_cb_times` (GPU busy vs span per token) and `sample PID` (driver time), size
  caches from a measured budget (models/mn5/model.py `GPU_BUDGET_GB`), and keep the command buffers per token low.
  The threshold moves over time (the same 11.4 GB ran fast, then slow an hour later): leave a margin and cut
  submits: `gpu.early_commit = 0` for many small graphs (MN5 decode 174 -> 112 ms per token), graphs cut only at host
  syncs.
- **Many executables = many arenas.** Each separately compiled graph keeps its own grow-only arena (the Q8_0 GEMM's f16
  weight scratch is ~100 MB per block): MN5's 70 graphs held 3.9 GB. Compile them as one `lk.compile_multi` model
  (one arena pool for all entries): 10.4 -> 6.8 GB.
- **iPhone Low Power Mode** throttles CPU / GPU (iOS can switch it on at low battery): the iPhone bench refuses to time
  with it on, and the dashboard never lets an LPM row replace a faster full-power one. Keep the phone charged.
- **iPhone**: Auto-Lock **Never** (a locked phone can't launch LokiHost; `devicectl` says "could not be, unlocked");
  after ~1 h of tests the phone sits at thermal "serious" and its numbers are throttled (the dashboard keeps the
  state; re-measure cool for final rows); the weekly provisioning-trust prompt blocks launches until trusted.

## Out-of-core MoE: experts larger than RAM (MN5, 2026-12-21)

### What beat llama.cpp end to end (MN5 L3 record 5, 2026-12-22): the checklist for the next expert-streaming model

Result: 12 / 12 cells ours, TPOT 0.24-0.37x llama.cpp (2.7-4.2x faster), TTFT 0.16-0.71x, same tokens as the
reference. llama.cpp ran its real out-of-RAM mode (`-cmoe --no-repack --moe-cache-mib 10000`, direct I/O; checked in
its own log lines). What made the difference, biggest first:

1. **Layer-major prefill: each block's experts are read once per prompt.** Every chunk of the prompt goes through
   MoE block i before any chunk enters block i + 1, and the block's experts (the union of every chunk's picks) are
   read once. A chunk-major engine (llama.cpp: ubatch 512) routes each chunk to ~all experts of every block, so it
   re-reads ~the whole expert set per chunk: prompt-xl (8192 tokens) 17 s vs 108 s. Big chunks (1024 rows) for the
   grouped expert GEMMs.
2. **Prefetch the next block's experts from a cheap prediction.** Run block i + 1's router on block i's input (with
   the next block's own stream read + norm) and start those reads while block i computes: ~2 / 3 of the expert
   loads are already in flight or done when needed. llama.cpp's MoE cache is an on-demand LRU without SSD prefetch.
   Prediction is not exact: never compute with predicted experts, only prefetch them.
3. **A two-level expert cache sized from free memory.** GPU slot pool (~5 GB here, kept under the queue-residency
   cliff) + a host-RAM level sized at load (host_auto, ~11 GB) that gives memory back under pressure (WARN half,
   CRITICAL all). ~16 GB of experts vs llama.cpp's 10 GB one level: decode reads 35 experts / token from the SSD
   vs its 46. Keep the levels exclusive: an inclusive host level (keep_host) cost +37 % SSD reads, +23 % TPOT.
4. **Prompt sweeps must not flush the decode-hot experts.** Experts loaded by a prefill enter cold (first victims),
   so do mispredicted prefetches: the next prompts start with the decode set resident (carry-over TTFT -8..-15 %).
5. **Faster kernels for every op of the graph (Level 1 first).** Routed experts at decode 138-160 us vs 277 per
   token-block; decode GPU compute per token about half of the reference's.
6. **A C++ driver with few, asynchronous command buffers.** 57 buffers / token; mixers committed without a CPU wait
   (async_mix); the next block's mixer queued behind the current FFN before reading its expert ids (early_mix);
   runAsync really async (no hidden trailing sync, outputs written on the GPU). Host + submit overhead per token was
   ~9.5 ms vs ~57 ms (Python-driver era measurement; the C++ driver cut ours further).
7. **Overlap everything with the expert wait.**
   - Expert-independent FFN work (shared expert, latent projection) at the end of the mixer graph, which is
     committed before the wait (mix_shared: -3.8 % TPOT, same bits).
   - Copies on their own threads; the waiting thread helps with queued copies but not while the job it waits for
     already runs elsewhere (waiter_help 3: -2.2 %).
   - Demand reads first: the less confident SSD prefetches wait until the block's demand reads landed
     (pf_defer_rank 5: median -2.2 %); deferring all of them loses (the prefetches land too late).
8. **Measure the stage, not the total.** Split the expert wait by kind (demand SSD / prefetch in flight / host copy /
   copies the waiting thread runs), read command-buffer GPU times at full speed (never a serialized profile), and
   compare each pipeline stage against the reference with its own counters (llama.cpp's `llama_moe_cache:` exit
   lines). That found every lever above and killed the ones that only looked good: keep_host (+23 %), splitting one
   SSD read into parallel chunks (no latency gain: 0.89 ms alone, 1.83 ms with 3 other reads in flight).

Fairness to-do before quoting a final margin: llama.cpp's `--moe-cache-mib` was not swept (10 GB first setting).

The experts of a big MoE model (Mistral 5 Nano: 47.9 GB of MXFP4 experts + a 5.45 GB trunk on a 32 GB Mac) stream from
the SSD into an expert cache. At Level 3 the expert cache is usually the component that decides the race, so it gets
measured like a kernel, on both engines, per scenario:

- **Hit rate at equal memory.** Compare at the memory each engine actually uses (ours: GPU pool + host level;
  llama.cpp: its GPU MoE cache). Levers: eviction policy (LRU vs frequency-aware: oMLX reported 5-7 % fewer misses),
  pinning the hottest experts, one level vs two (below). Routing is skewed: a cache holding ~21 % of the experts (10 of
  47.9 GB) still hit 81 % in decode on llama.cpp.
- **Miss cost.** MB read per token, SSD GB/s reached, the read wait the GPU actually sees (not the total read time:
  reads that overlap compute are free). This SSD (M2 Max): ~6.6 GB/s with 2-4 parallel readers, 4.7 GB/s with one
  (bench/models/mn5_ssd_bench.py); F_NOCACHE reads, one aligned read per expert slot.
- **Overlap / prediction.** Reading the next MoE block's predicted experts while the current block runs: track the
  prediction's use rate (used / prefetched) and the exposed wait left.
- **Host round trips.** A design that reads the router's ids on the host before each MoE block pays a GPU -> host ->
  GPU round trip per block (~150 us each on the M2 Max: completion wake, Python, encode). On the 8-block file that was
  1.4 ms of a 7.45 ms decode token (19 % GPU idle). When every expert fits (Mn5(resident=True)), the GPU indexes the
  pools itself and the forward pass is one graph. With streaming, the slot lookup has to move to the GPU too (a
  device-side expert -> slot table, the host only fixing misses) to remove them.
- **Prefill traffic.** Large batches touch most experts of every block: count the experts read per prompt chunk (the
  TTFT driver). llama.cpp's MoE cache drops to a 29 % hit rate above 8 rows per batch and uploads the rest.
- **One level vs two.** On unified memory a "host level" and a "GPU level" are the same RAM; a host hit costs a copy
  (~0.3 ms per 3.3 MB expert) that one big GPU-visible cache would not. Ours has two levels only because of the GPU
  submit cliff above (GPU allocations capped at ~11 GB). Measured 2026-12-21: the cliff depends on the TOTAL GPU
  allocation only. Splitting the same total into 1 GB or 8 MB buffers changes nothing, and file-backed pages
  (wrapping the mmap'd trunk instead of copying it) count like anonymous ones. llama.cpp also sits past the cliff
  (~16.5 GB) but submits few command buffers per token. A one-level 9.9 GB pool here cut TTFT 14-20 % (more experts
  stay between prompts) but added ~28 ms per decode token (57 buffers per token on the cliff). Keep two levels until
  the per-token submit count drops.
- **The submit cliff is the queue-attached residency set (found 2026-12-22).** A metal-cpp micro-test (tiny command
  buffers each touching 3.3 MB of the held memory, back to back): 16 GB in the queue's residency set cost 0.485-0.494
  ms per buffer on the GPU vs 0.046-0.048 ms with the same 16 GB in a set attached per command buffer
  (`useResidencySet`, even one 10 GB set on every buffer) or not attached; 10 GB on the queue was free. A synchronous
  call hides the cost behind its own round trip; back-to-back commits expose it (an async mixer made the one-level
  pool 3x slower). Fix: big allocations (the expert pool) in their own set attached per command buffer. Never rely
  on a set that is only requested resident: at 15 GB the GPU silently read paged-out bytes (wrong tokens).
- **Free the prefill arenas, or decode drifts across requests (found 2026-12-22, MN5).** The executable's shared
  arena pool keeps the largest need it ever saw (a long prefill chunk), and the runtime's storage recycling pool keeps
  up to 512 MB of freed GPU storages wrapped and resident. Near the residency cliff that extra 0.5-1 GB in the
  queue-attached set slows EVERY later decode command buffer: MN5 decode graph time went 30 -> 39 ms / token after
  1-2k-token prompts, and an E2E record showed TPOT 69-79 ms against 42 in a single-request gate. Fix: after each
  prefill, `Executable::releaseArenas()` on every entry + `rt::trimStoragePool()` (MN5 runner `release_arenas`):
  GPU bytes flat across requests, TTFT unchanged. Before any record, run >= 3 mixed-shape requests in ONE process and
  watch `gpu_allocated_bytes()` and decode time per request: a single-request gate cannot see this.
- **Measure the GPU idle per command buffer before tuning kernels (2026-12-22, MN5).** Record each command
  buffer's GPU start / end at full speed (`C.gpu_record_cb_times` / `gpu_take_cb_times`, commit feedback; never the
  serialized per-kernel profile, which inflated MN5 decode to 138 ms of kernels for a 27 ms token) and print, per
  position in the token, the median gap before each buffer and its span. MN5: 51 ms / token = 28 GPU busy + 23 idle;
  0.15 ms before each of the 28 mixers (host readback round trip), 0.02-2.2 ms before each FFN (expert wait).
- **A queued command buffer can still wait on the host: check that runAsync really is async.** Two runtime
  fallbacks made an MN5 `runAsync` synchronous without a word: a trailing `sync gpu_to_cpu` in the graph (commit +
  wait inside the call) and an output that can't be written into the caller's buffer (a view at an offset of
  another output's alloc: commit + wait + memcpy). Both now stay async (the sync is skipped when no CPU kernel
  follows it; the output is copied on the GPU in the same buffer). The tell in the buffer times: a gap of the
  host's wake-up size (~0.15 ms on M2 Max) before a buffer that was 'already queued'.
- **On an SSD-backed expert cache, an SSD read is the scarce resource; a RAM copy is cheap.** Split the expert wait by
  kind (demand SSD read / prefetch still in flight / host copy / copies the waiting thread runs itself) before
  choosing a lever. MN5 decode: 15.9 ms / token = 7.0 SSD demand + 1.45 prefetch in flight + 7.4 copies run by the
  main thread. Measured on MN5 (2026-12-22):
  - an inclusive host level (a host hit keeps its copy, so the next GPU eviction skips its demotion copy): -57 %
    demotions in a trace sim and in the run, but the duplicates cost capacity: +37 % SSD reads, TPOT +23 %. Most
    demotions already ran on copier threads, off the critical path;
  - the waiting thread may run queued copies, but not while the job it waits for is already running elsewhere
    (a ~0.23 ms copy there delays its reaction): TPOT -2.2 %;
  - one 3.34 MB F_NOCACHE read takes 0.89 ms alone at queue depth 1, the same split into 2-8 parallel chunks (the
    controller already spreads it), and 1.83 ms with 3 other reads in flight: demand latency is set by the reads
    around it, so every wasted prefetch read slows the demand reads in flight.
- **Give the GPU expert-independent work for the expert wait.** In a MoE FFN the shared expert and the latent
  projection of the router input do not need the routed experts; put them at the end of the graph that is committed
  before the host waits for the experts (MN5: the block's mixer) rather than in the FFN graph that waits (Megatron
  Core's shared-expert overlap does the same with the dispatch all-to-all). Same kernels in the same order, so the same
  bits. MN5 (2026-12-22): ~0.1 ms of GPU work per block moved into the wait, TPOT -3.8 %, prompt-xl cold decode -6 %.
  Next step on the same idea: start the routed experts that are already present and add the late ones (ProMoE's
  reordered inference); exact only with per-expert partial sums combined in a fixed order.
- **Eviction policy is not the lever; capacity and pollution are.** Replay a real session trace
  (bench/models/mn5_trace.py + mn5_cache_sim.py --trace) before building a policy. LRU, llama.cpp's ClassLRU
  (frequency classes) and prefill bypass were within 0.2 pt of decode hits at every size; capacity moved it 64 -> 94 %.
  What did pay: a prompt's sweep (~all experts of every block) must not flush the decode-hot set (prefill loads
  enter cold: -8..-10 % TTFT on the next prompts), and mispredicted prefetches go first.
- **Count traffic by source, not hits.** Prefetched experts show up as hits at begin(), which hides 30 % wasted
  reads. Count slot fills from the SSD and from the host level per token. MN5 decode read 74-179 experts per token from
  the SSD where the hit-rate view suggested ~47.
- **Decode anatomy first** (lokinfer.prof.overhead.measure around one decode step: busy / gaps / buffers). MN5 at
  70 ms per token was 35 ms GPU busy + 35 ms idle; the SSD is flat at 6.6 GB/s for 2-16 readers, so the idle is reads
  that do not overlap the GPU plus host round trips. Knobs that cut SSD bytes without hiding latency (prefetch only
  the top-k predicted picks, no prefill prefetch on short prompts, predicting two blocks ahead) did not lower TPOT.

**The reference's out-of-RAM mode must be its real one.** llama.cpp: `-cmoe --no-repack --moe-cache-mib N` (E2E worker
knobs cpu_moe / repack / moe_cache_mib). `-cmoe` alone puts the experts in the CPU repack buffer type, which its MoE
cache cannot read back: the cache disables itself, the CPU computes the experts (166-372 ms / token instead of
101-106) and the model takes 100 s to load. Plain mmap without the cache swaps (27 GB of swap, ~3 tok/s). Direct I/O
turns on by itself when the experts exceed 1.2x the available memory. Check the reference's own log for "MoE cache
size", "direct I/O on" and its hit-rate lines before any timing.

**Every E2E component, not just the total** (user, 2026-12-21): a Level 3 win can hide components where the reference
is faster. Each record gets a per-component table for both engines (template + tokenize, prefill compute, expert I/O,
GPU idle / host round trips, decode compute, sampling + detokenize, per-token host overhead); any component slower than
the reference's that is a non-negligible share of E2E time is an open item, like a Level 1 kernel loser
(docs/how-to-port-transformer-model-details.md "Per-component E2E gate").

### Large GPU working sets: keep big buffers out of the queue's residency set (MN5 context size, 2026-12-22)

Symptom: decode got slower with the configured context size even with an empty context (MN5 mn5_cb TPOT: 8k 52,
128k 88, 256k 362 ms), the GPU idle ~6 ms before each of the 57 command buffers / token. `sample` on the process:
69 % of the time inside `IOGPUCommandQueueSubmitCommandBuffers` (kernel). Not memory pressure (a forced 4 GB host
level with 1 GB free was as slow) and not the KV reads (GPU busy 33 -> 48 ms only).

Cause: every allocation (trunk 5.5 GB, expert pool 5 GB, KV up to 2.7 GB) sat in the one residency set attached to the
queue. Past ~13 GB wired, macOS 27 lets part of a queue-attached set lapse and wires the whole set again before the next
command buffer. Others hit the same wall: MoltenVK issue 2890 (~13.7 GiB, 3.4x slower), slipstream PR 1 (split
size-capped sets: 0.6 -> 30 tok/s), oMLX issue 5996 (~4 ms per command buffer near the wired limit).

Fix: `gpu.detach_min_mb` (docs/runtime.md): allocations >= 64 MB go to a second set attached per command buffer
(`useResidencySet`, Metal's documented route), set by the model folder's manifest `runtime_settings`. TPOT 128k
88 -> 55 ms, 256k 362 -> 58-61 ms; 8k 52.3 / 52.2 and 32k 53.1 / 52.7 ms (ABAB x 3: equal). Check it on any model
whose GPU working set nears ~12 GB: `sample <pid> 5` and look for IOGPUCommandQueueSubmitCommandBuffers.

Also sized right now (same day): the host expert level counts only memory that is free without compressing other
apps (free + speculative + purgeable + file-backed inactive, not all inactive pages) and subtracts the session state
and the forward's own arenas (`work_gb`, 2.0; measured +1.0-2.7 GB after the first turn).

### The levers of an SSD expert path (not just "copy fast + cache well")

1. **Transfer**: reader threads, request size, direct I/O, alignment, where the bytes land (no staging copy).
2. **Caching**: capacity, eviction, what may enter (prefill sweeps enter cold), per-layer allocation. Measure the
   split before building it: on MN5 the exact best static per-block split (bench/models/mn5_cache_split.py) tied one
   global LRU (100.6 vs 101.0 misses / token), and reserving room for the shallow blocks cost the others more.
3. **Prediction / prefetch**: which experts to read before the router asks, how many (precision drops with rank),
   and which wrong guesses are worth their bytes.
4. **Overlap / scheduling**: reads hidden behind compute; the wait the GPU sees, not the read time.
5. **Memory budget / residency**: how much RAM the cache may take without the OS compressing or swapping the hot tier.
   Swap is a symptom: find which tier got paged (2026-12-21: mlock of the cold host level pushed the pressure onto the
   trunk and the GPU pool, the wrong tier to protect).
6. **Prefill regime**: large batches touch most experts; read order and what stays.
7. **Bytes per expert** (the format, below).

### Stage-by-stage vs llama.cpp (MN5, answer-long, 2026-12-21)

| Stage | lokinfer | llama.cpp | Verdict |
|---|---|---|---|
| SSD reader, batch of 1 / 3 / 6 / 12 experts | 0.76 / 1.86 / 3.39 / 6.48 ms | 0.84-0.90 / 1.97 / 3.46 / 6.5-9.2 ms | ours, 3-10 % |
| SSD reads per decode token | 66.6 (46.7 with prefetch off) | 46.3 (83.5 % hits, one level) | theirs on bytes; cache ties without prefetch |
| GPU busy per token (Metal trace) | ~39 ms | ~53 ms | ours |
| GPU idle per token | ~33 ms | ~60 ms | ours |
| Command intervals per token | ~61 | ~171 | ours |

Our extra bytes are speculative prefetch: about half of the ~104 prefetches per token are wrong. Trading them away
(threshold on the predicted weight) lowers bytes and raises TPOT, so the bytes buy latency. Both engines keep the GPU
in its lowest performance state 86-91 % of decode (idle gaps keep the clock down): a lever for later.

### Component table vs llama.cpp (MN5, 2026-12-21 21:55; bench/models/mn5_components.py)

One session per engine (load, answer-long cold, multiturn-warm, answer-long with a warm expert cache), medians of 2
rounds, identical requests; Python driver, pf_read on. GPU busy / idle from Metal traces (mn5_stage_compare --trace).

| Component | lokinfer | llama.cpp | Verdict / why |
|---|---|---|---|
| Load / cold start | 7.06 s | 3.13 s | theirs: we copy the 5.45 GB trunk to GPU memory and 4.9 GB of zeros into the pool; llama.cpp maps the file |
| Template + tokenize | 0.24 ms | 1.2 ms | ours (negligible) |
| KV reset, new prompt | 4-5 ms | 0 | theirs (fresh zeroed state tensors; negligible) |
| Prefix reuse, multiturn-warm TTFT | 2149 ms | 2245 ms | ours, both reuse 1169 rows |
| Prefill: expert wait / graphs | 3846 / 752 ms | (5.3 s total) | SSD-bound at ~6.5 GB/s: the expert wait is 82 % of our TTFT |
| Prefill expert bytes | 27.9 GB | ~23.5 GB | theirs (+19 %): prefill prefetch + two levels read more. 2026-12-22 re-measure (C++ driver, its direct-I/O counter): ours 7510 reads = the prompt's distinct experts from an empty cache; its 7032 reads + 938 reused from its load-time warm-up: a tie per needed expert |
| Carry-over (2nd prompt TTFT) | -15 % | -8 % | ours (cold prefill keeps the decode-hot set) |
| TTFT total | 4673 ms | 5545 ms | ours (0.84x) |
| Decode GPU compute / token | 37.8 ms (idle 31.7) | 53.8 ms (idle 60.0) | ours (traces 21:58, TPOT 69.5 vs 113.7) |
| Submit + completion wait + host glue / token | ~9.5 ms | ~57 ms incl. its I/O waits | ours (61 vs 171 command intervals) |
| Exposed expert wait / token | 15.3 ms (23 % of TPOT) | inside the 57 ms | our biggest lever |
| SSD bytes / token | 218 MB (65 reads) | 155 MB (46 reads) | theirs (+41 %): wrong prefetch guesses. 2026-12-22 C++ driver gate (1024 tokens): 35.2 reads = 118 MB / token, now ours (-24 %) |
| Host-level copies + demotions | ~29 ms of reader-thread time / token | none | demotions (GPU -> host copies of evicted experts) run on the 4 SSD reader threads: ~20 % of their capacity |
| Cache bookkeeping / token | 2.2 ms | inside its call | Python (C++ driver) |
| Sampling (+ loop) / token | 0.13 ms | 0.20 ms | ours (negligible) |
| Detokenize / token | 2.1 us | 1.1 us | theirs (negligible) |
| State save, multiturn | 2.2 ms | 0 (KV stays) | theirs (negligible) |
| TPOT total | 66.4 ms | 117.8 ms | ours (0.56x) |

C++ driver (MN5 L3.8, moe_stream runner; 2026-12-21 22:50, 2 rounds, same session; same tokens as the Python driver):

| Component | C++ driver | Python driver | llama.cpp | Note |
|---|---|---|---|---|
| Load | 1.46 s (0.50 s with the files in the page cache) | 7.06 s | 3.13 s | now ours: constants alias the memory-mapped fold files, the pool is not zero-filled |
| Render + tokenize | 1.3 ms | 0.24 ms | 1.2 ms | negligible (the C++ template + tokenizer) |
| KV reset | 0 | 4-5 ms | 0 | the state is never re-zeroed (the kernels reset at position 0) |
| TTFT answer-long cold | 4470 / 4499 ms | 4673 ms | 5545 ms | prefill expert wait 3.5 s = 80 % |
| Multiturn-warm TTFT | 2151 / 2159 ms | 2149 ms | 2245 ms | 1169 rows reused via the [/INST] snapshot |
| Carry-over (2nd prompt) | -5.5 % | -15 % | -8 % | to check: fewer host-level loads in R3 (495) |
| Cache bookkeeping / token | 0.5 ms | 2.2 ms | inside its call | |
| Decode graph calls / token (57 synchronous calls) | 50-52 ms | ~47 ms | — | GPU ~38 ms + ~12 ms of submit / wake: the next lever (fewer submits) |
| Exposed expert wait / token | 17-20 ms | 15.3 ms | — | |
| TPOT | 68.0-73.0 ms (gate runs 61.7-64.4) | 66.4 ms | 117.8 ms | noisy: alternated Python vs C++ A/B running |

Gotcha: llama_decode is asynchronous, so a timer around llama_sampler_sample also catches the GPU wait (8 ms / token
looked like "sampling"); call llama_synchronize first and time it separately.

### Smaller expert formats (researched 2026-12-21, NOT used: weights stay exactly as shipped for now)

Fewer bytes per expert make every miss cheaper. Four families, from lossless to lossy:

- **Lossless entropy coding of the FP4 codes.** MXFP4 codes are not uniform (values near zero are more frequent), so
  Huffman / ANS coding of the 4-bit codes plus the shared scales can shrink an expert by roughly 10-20 % with
  bit-exact output (the same idea as lossless BF16 compression for LLM weights, e.g. DFloat11 / ZipNN). Costs a decode
  step on the GPU or CPU per miss; it pays only if decoding is faster than reading the saved bytes (6.6 GB/s here).
- **Sparse partial reads of the down projection.** MN5's experts use ReLU², so many intermediate activations are
  exactly zero; the down-projection rows of zero activations are not needed. Reading only the live rows (the
  "LLM in a flash" idea: row/column bundling + a sparsity predictor) cuts the down third of each miss. First free step:
  measure the real zero rate per expert per token.
- **Lossy low-bit copies for misses** (HOBBIT-style): keep a 2-bit or 3-bit copy of each expert and use it for misses
  that would stall, the full expert for hits and important tokens. Changes output, needs accuracy checks.
- **Structural compression**: expert pruning / merging (dropping rarely used experts, merging similar ones). Changes
  the model; a research project of its own.

**What llama.cpp does** (checked in its MoE cache source, llama-moe-cache.cpp, 2026-12-21): none of the four. Its
levers are transfer (8 threads, 32 pinned 2 MiB slots, F_NOCACHE on macOS, direct I/O when the experts exceed 1.2x
the available memory), caching (a recency + frequency score, decode-only admission for large batches, pinning mmap'd
experts within a RAM budget) and one more: **`--moe-cache-cpu-share F`** (default 0), which leaves a share of the
misses to the CPU (computed from the host copy while the GPU computes the rest) instead of uploading them. It does no
prediction or prefetch. On unified memory a CPU share avoids the copy but not the SSD read; worth a reference run
before claiming the reference was at its best.

### Tuning prediction knobs: guard against overfitting

The predictor itself is not trained (it applies the model's own next-block router), but its knobs (prefetch
threshold, top-k, pinned blocks) and the probes behind them come from one scenario's prompts. Routing depends on the
text, so a knob tuned on answer-long can lose on code or another language. Rules: tune on one scenario, then check
the result on the other scenarios (held out) before making it a default; prefer knobs with a mechanism behind them
(precision by rank, a measured miss cost) over a value that just won one A/B; keep the number of knobs small.

## The iPhone: moving 4 GB around

- **Weights go up once** (split transport, [runtime.md](runtime.md) / `RemoteDevice.load`): one blob per constant,
  keyed by sha256, cached on the phone across sessions and graphs. A graph or kernel change re-sends only the
  skeleton (KB); the CPU and GPU graphs share their weights. Whole-model uploads could never work: 2 GiB frame limit,
  and macOS rejects single socket sends ≥ 2 GiB (EINVAL). Since 2026-11-06 a `CompiledModel` is split in memory
  (`lkm_split`: no .lkm written, no copy of the weights) and the device answers "which blobs do you have" in one
  round trip (BLOBS query) instead of one HAS_BLOB per constant.
- **Large mutable state (KV caches) lives on the phone**: allocate it with `dev.alloc_tensor` and call the graph with
  `dev.run2(mid, [..., kv])`. The test harness's transparent path (`--device=iphone`) used to upload a mutable host
  array and copy it back on *every* call and also re-run the graph on the Mac: for a 5 min clip's 0.5 GB cache that
  moved 39 GB each way in one test run (stopped after 39 min; the device-resident version takes 72 s). Since
  2026-11-06 it keeps a device mirror per mutable argument (re-sent only when the host contents changed) and runs the
  graph on the Mac only on a model's first call; the read-back stays, so explicit device tensors are still the fast
  path for big caches. `prof-lokinfer -d iphone-*` holds inputs ≥ 1 MB on the phone and profiles through RUN2.
- **Long `--device=iphone` test sessions**: the server keeps a connection's models until it ends; the harness frees
  each test's own models (FREE_MODEL) and reconnects after a crash so it fails one test, not all the rest. Rejected:
  a reconnect per test (5.7× slower: 3.5 → 20 min) and a reconnect above a memory threshold (it also freed the Qwen
  module fixture's own models and KV tensors).
- **Time on the device**: RUN2's per-iteration times exclude the transfers; e2e = the sum of the calls' device
  times (model time only).
- **iOS GPU time limit per command buffer** (much shorter than macOS's): the runtime's work budget splits heavy
  graphs ([runtime.md](runtime.md), "GPU work budget"). A GPU timeout on the phone = too much work per buffer, not
  necessarily a slow kernel.
- **Each client's models are freed when it disconnects** (they used to pile up in LokiHost across test runs and
  benches until the GPU timed out). Within one session, load a big model once and keep its id.
- **Never wrap `scripts/ios_deploy.sh` in `lk-lock`**: it takes the locks itself (an outer lock deadlocked for 23
  min). Its watchdog relaunches LokiHost only when the app is really gone (a dropped `devicectl` console connection
  used to kill a healthy server mid-test).

- **Memory pressure on the phone** (other apps open): a CPU model's mmapped weights are the first thing iOS evicts,
  and a decode step then re-reads them from flash (seconds per step). Check `dev.memory_check()` / MEMORY's
  `pageins` around timed regions (the Qwen iPhone bench does), close other apps, and see PIN_MODEL
  ([runtime.md](runtime.md), "Memory pressure"). Reproduce it on purpose with `pressure_qwen3asr_iphone.py`.

- **Phone disk fills silently.** Baseline apps share LokiHost's container (`Documents/baselines/`), and Core AI
  specializes a 3.2 GB `.aimodel` into a ~9 GB MPSGraph package on the phone: with < ~10 GB free the app aborts with
  "volume User is out of space" and the LokiHost reinstall after it fails too. `devicectl` cannot delete files:
  overwrite them with an empty file (`devicectl device copy to --source <empty file> --destination <path>`). Check
  the big files first (`devicectl device info files ... | grep GB`) and wipe archived baselines (2026-12-12: 24 GB).

## Benchmarks

- `bench/models/bench_qwen3asr.py` (Mac) / `bench_qwen3asr_iphone.py` (phone) are the templates: golden inputs,
  dashboard case names, decision-11 runs, `--case` to run a few, `--record` to write the dashboard.
- Reuse the caller's buffers the way the contract allows (one KV cache reused across calls and passes: a fresh 2.9 GB
  cache per call times the allocation and zeroing); don't add untimed extra calls (the golden check reuses the timed
  calls' output).
- Record the short cases first (minutes); long cases (20 min passes: ~5 min per call on the CPU) in their own run.
- **iPhone heat**: the phone reaches "serious" within minutes of model work and stays there while charging.
  `bench_qwen3asr_iphone.py` waits before every case until it is back to `--cool-to` (default nominal, at most
  `--cool-max-wait` 600 s); the baseline harness apps can't read the state, so give them a 10 min idle gap per launch.
- **`--quick`** for A/B while developing: 1 warm-up + 5 runs (3 for calls > 10 s), never recorded (seconds instead of
  minutes: 3 Mac GPU cases in 8.5 s). Record with the full protocol only.
- **Blob store on the phone**: `dev.blobs()` reports it, `dev.clear_blobs(keep=[...])` / `dev.remove_blobs([...])`
  prune it (superseded weights pile up: 4.8 GB on 2026-11-06). Removed weights go up again on the next load.

## Profiling

- `tools/prof-lokinfer run <target> -d mac-cpu|mac-gpu` with the model's targets (`qwen3asr_enc / _prefill /
  _decode`, `python/lokinfer/prof/targets.py`): per-kernel times in a minute. Per-dispatch GPU times from
  `raw_profile.json` (`[op, cpu_start, cpu_end, gpu_start, gpu_end, ints]`) show bandwidth per kernel.
- The GPU profile shows ~0.5 ms gaps at segment boundaries that unprofiled calls don't have: compare e2e with the
  kernel sum before chasing them.
- iPhone with mutable inputs: prof-lokinfer's remote path doesn't support them yet; use `dev.set_profile(mid, 1)`,
  `run2`, `dev.take_profile(mid)` directly (same record format).
- Microbenchmarks first for a new kernel idea (a standalone C++ file in the scratchpad: e.g. BNNS vs convert +
  sgemm, small concurrent sgemms), then in-model A/B.

## Correctness at this size

- Test tiers (default / `--run-slow` / `--run-long`, [correctness-testing.md](correctness-testing.md)): the default
  tier covers every code path in ~1 min per device.
- Model-level f16 rules: RMS + max on activations, argmax + loose RMS on logits, transcripts exact
  ([correctness-testing.md](correctness-testing.md), "Model-level f16 rules"). Check that a rule has power with
  injected faults (weight noise at bf16 precision, a wrong RoPE θ) before trusting it.
- No model-level E2E on the basic kernels for big models (hours): the basic kernels are proven by their op tests.

### Host-RAM second level for streamed experts (unified memory)

When the GPU pool is capped (the submit cliff above), an exclusive host-memory level behind it still pays: demote the
GPU victim into a host slot on the reader thread before the new read overwrites it, promote host hits with a memcpy
(~3 GB/s per thread is far above what the SSD gives per expert). Keep it bounded: an MN5 6 GB level cut decode 94 -> 79
ms per token, 9 GB made it slower (113 ms) from memory pressure. Replay the routing traces before picking a policy: with
layer-cyclic access LRU matched a layer-aware "least stale" policy; only capacity moved the miss count.

