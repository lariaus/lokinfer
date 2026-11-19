# Research: replay (ICB), concurrent dispatch, dispatch / barrier / encode overhead on Apple GPUs

> Profiling tools: `tools/prof-lokinfer` (Rust) is the profiler; `tools/prof-lokinfer-legacy` is the Python tool it replaced (the same commands and run format, kept as the reference of the parity tests); see [docs/profiling.md](../profiling.md) "Two profilers".

Status: research only (2026-11-11). Nothing in lokinfer was changed or run; every lokinfer number here is quoted from
docs/runtime.md, docs/todo.md (P3, P4, P5, P16), docs/impl-notes/phase2-gpu-forward-pass.md and
research-metal-runtime.md. It answers the guide sections "Optimize pure single-thread Encode time", "Consider better
encode strategies / multi-threading", "Experiment more with Apple replay", "Concurrent kernel dispatch", "General
runtime optimization" and "General graph break avoidance" (phase2-guide-audit.md: line 60, "replay: go to the end of
that story", marked *partial*).

Provenance labels:
- **[ext]**: measured by someone else and published (source given);
- **[lk]**: measured by lokinfer earlier (doc given);
- **[doc]**: Apple documentation or a WWDC transcript;
- **[inf]**: my inference. It loses by default to any measurement.

---

## 0. TL;DR

1. **The replay story has a published lead we never tested.** cubecl (tracel-ai, merged 2026-10-29, measured on an
   M2 Pro) found that *Apple's driver runs an ICB slower the more often it runs it unchanged*: a 1.7B decode step
   went from 10 to 23 ms of GPU time over 20 replays, while direct encoding stayed at 10 ms. Their fix: keep a
   shared "master" ICB that is never executed, and before every replay blit-copy it into a **private** ICB
   (`copyIndirectCommandBuffer`, a few µs), then execute the copy. Every replay then runs at the first one's speed
   [ext]. lokinfer's P4 verdict rests on a +5.5 to +7 % GPU-time penalty in steady state [lk], and our own bench1
   showed ICB chains *faster* than direct at N = 1000 (1.8-2.3 vs 2.4 µs) while the steady-state bench2 showed
   them slower (2.6-2.75 vs 2.05 µs) [lk]. That pattern fits the cubecl effect. Our replay rewrites only the
   commands whose arguments moved, and it executes a shared-storage ICB. **The P4 verdict should be re-measured
   with the copy-before-replay fix** (experiment E2).
2. **Even a perfect replay has a small ceiling on Qwen decode.** P4 traded +1.01 ms of GPU busy time for −0.8 ms
   of idle [lk]. If the GPU penalty disappears, replay reaches about parity with commit growth on the Mac (≈14.65 vs
   14.64 ms in P4's case) [inf]. It is still worth finishing, because of the guide and because the iPhone CPU is
   slower, but it is not where the big decode wins are.
3. **CUDA graphs win on NVIDIA for a reason that does not transfer.** They shrink *GPU-side* launch gaps (NVIDIA:
   "idle gaps between kernels … caused by GPU-side launch overhead"; Hazy Research: 2.1 µs stream launch vs 1.3 µs
   graph on an H100) [ext]. On Apple GPUs an ICB command costs *more* GPU time than a direct one (+~1 µs per
   dependent command [lk]; horizon-rust: ICB draws "save render-thread CPU but cost more GPU", −2 to −9 % FPS on an
   M4 Pro [ext]). So on Apple, replay is a CPU-time tool, not a GPU-time tool. The CUDA-graph lessons that do apply
   are already in lokinfer's design: static buffers, positions as device data, and a fixed KV capacity (no
   bucketing needed for decode). The rest are chunking (llama.cpp #30804: +1-2 %; this is our commit growth) and a
   private memory pool (PyTorch).
4. **Concurrent dispatch won't help Qwen decode.** llama.cpp's Metal concurrency gains (+10-17 % tg, PR #15929)
   come from overlapping its *separate* Q / K / V and gate / up mat-vecs [ext], which we already fuse. lokinfer I4.13
   confirmed that on its prefill [lk]. An Apple engineer: concurrent dispatches improving compute performance "is
   rare" on Apple GPUs [ext]. scratchy reached the same conclusion on its own decode: "the tape is a genuine serial
   chain … fewer barriers means fewer dispatches (fusion)" [ext]. That matches P5 [lk].
5. **The per-dispatch cost is real but bounded.** Published dependent-step costs: base M5 0.86-1.41 µs (0.74-0.77
   without the barrier), M5 Max 1.75-1.98 µs (1.07-1.29 without), MLX 1.30 µs on a base M5 [ext]; M2 Max (MTL4,
   ours) 2.05 µs [lk]. **Bigger GPUs pay more per dependent step.** For Qwen decode on the M2 Max, ~200 × 2 µs ≈
   0.4 ms ≈ 4 % of 9.5 ms is the ceiling of *all* dispatch-boundary work if none of it overlaps. Removing 28-57
   dispatches is ≤ 0.06-0.12 ms (≤ 1.2 %), below what our A/Bs resolve, which explains the "0 % twice" result
   [inf]. On the iPhone (smaller GPU, 25 ms step, decode at its bus limit) the ceiling is ≤ ~1 % [inf].
6. **New in the 27 SDKs: official persistent-kernel support.** `MTLComputePipelineDescriptor.optimizeForPersistentKernel`,
   `forwardProgressUsage` (automatic / weak / simdGroupParallel), `contentionRelief`,
   `-[MTLComputePipelineState recommendedPersistentThreadgroupsPerGrid…]`, MSL 4.1 `[[persistent]]`,
   `[[forward_progress_usage(simdgroup_parallel)]]` and `atomic_wait` [doc]. The Metal feature tables list "Compute
   shader forward progress guarantees" for **Apple11 only** [doc]: M6, and M5 Pro / Max / Ultra (the base M5 is
   Apple10, where scratchy's probes return 0 / fail pipeline creation [ext]). The M2 Max is Apple8, so there is no
   guarantee there. scratchy's grid-barrier megakernel hung on an M1 Max and gave wrong logits under load on a base
   M5 [ext]. Its safe "segmented" variant was −2..−6 % on a base M5 but **+10..+18 % slower on an M1 Max** [ext].
   Whether the A20 is Apple11 must be probed (`supportsFamily`).
7. **The biggest runtime-level lever for decode is still the sync between steps.** The start (0.12-0.35 ms) and the
   tail (0.04-0.14 ms) of every synchronous decode call [lk] are only hidden by device-side sampling plus
   enqueuing step N+1 before reading token N. That is exactly what mlx-lm does (`mx.async_eval(next_y)` before
   `y.item()`) [ext], and llama.cpp now has "backend sampling" [ext].
8. **Intermittent use (the app) pays an idle penalty that benchmarks never see.** After ≥ 200 ms idle, the next
   command buffer's GPU time grows (M5 Max: 0.9 → 1.6 ms for a 1 ms kernel); after ≥ 1.5 s, the host waits 6-9 ms
   more before GPU execution (metal-perf) [ext]. llama.cpp measured +3 ms per token after 200 ms pauses and
   +100-400 ms after > 1 s (wired-memory collector). It fixed the second with residency sets plus a background
   `requestResidency` heartbeat every 5 ms for up to 3 min (#10119, #11427) [ext].

---

## 1. Indirect command buffers and Metal 4 command reuse

### 1.1 Apple's rules (all [doc])
- **Metal 4 command buffers are not re-committable**: re-committing asserted in `commitFillArgs` [lk,
  research-metal-runtime §3.2]. Command allocators reuse the *memory* only: "reset allocators once the associated
  GPU commands have finished running" (WWDC25 254). So the only Apple "replay" is an ICB, or our own pre-computed
  dispatch plan re-encoded directly.
- **Residency**: "Anytime you need a resource on the GPU, add it to a residency set. This includes pipelines,
  buffers, textures" (WWDC25 254). `executeCommands(buffer:…)`: "if the indirectCommandBuffer parameter references
  any pipeline state objects, you are responsible for adding them to a MTLResidencySet". Since the 27 SDK,
  `MTLComputePipelineState` conforms to `MTLAllocation`. lokinfer already adds its ICB pipelines (`icbPipeline` →
  `makeResident`), but **not the direct-path pipelines** (gpu.cpp:171).
- **Barriers and ICBs**: `executeCommands` "don't apply to any stage, which means you can't use a barrier to wait
  for all commands in an indirect command buffer to complete. However, each command within the ICB applies to the
  same stages as when you encode the equivalent command directly" (MTL4ComputeCommandEncoder docs). ICB commands
  can carry `setBarrier` for compute (Apple3+, feature tables).
- **Metal 4 encoder ICB maintenance commands** (blit stage, on the unified compute encoder): `copyIndirectCommandBuffer`
  (`copyCommands(sourceBuffer:sourceRange:destinationBuffer:destinationIndex:)`), `optimizeIndirectCommandBuffer`,
  `resetCommandsInBuffer`, and `executeCommands(buffer:indirectBuffer:)` (GPU-chosen range).
- **ICB descriptor knobs**: `inheritBuffers`, `inheritPipelineState`, `maxKernelBufferBindCount`,
  `maxKernelThreadgroupMemoryBindCount`; command types `ConcurrentDispatch` / `ConcurrentDispatchThreads`.

### 1.2 Who uses ICBs for compute, and what they found
| project | use | result | provenance |
|---|---|---|---|
| tinygrad (`MetalGraph`, now `ops_metal.py`) | every JIT'd graph runs as one ICB: `ConcurrentDispatch` + `setBarrier` on **every** command (a fully serial chain), **one** kernel-buffer bind per command (an offset into one argument buffer holding all addresses), inputs patched by `setKernelBuffer` | Their motivation is Python launch overhead. No GPU-time A/B was published. Pitfalls: (a) on **M1/M2 (AGX G13/G14)** the ICB's pipelines had to be "used" by the encoder first (a zero-size dispatch per pipeline, "O(n) sadly"), or the GPU crashed, and "useResources on the pipelines fails with InvalidResource"; not needed on M3+ (PRs #6313, #10366); (b) a second `useResources` call overwrites the first (PR #2604); (c) paravirtualized Metal (CI VMs) asserts inside ICB resource code (PR #10182); (d) waiting on the previous replay before the next cost 1.05 s → 0.146 s once skipped for static replays, M4 Pro (PR #16358) | [ext] |
| cubecl (`cubecl-metal`, PR #1962, merged 2026-10-29) | CUDA-graph-like capture → one ICB, one `executeCommandsInBuffer` per replay, `setBarrier` on every command, all metadata in one graph-owned buffer, pipelines with `supportIndirectCommandBuffers` | **The driver slows down unchanged ICBs: 1.7B decode 10 → 23 ms GPU over 20 replays**. Fix: master ICB in shared storage, a private ICB rewritten from it by a blit before each replay. Decode vs host launch (M2 Pro): 1.7B NVFP4 90.1 → 96.1 tok/s; 0.6B NVFP4 116.6 → 194.7; 1.7B f16 44.0 → 45.0 (their host launch path is slow, so these gains are mostly CPU) | [ext] |
| horizon-rust #1241 (render, M4 Pro) | GPU-generated ICB multi-draws | Saves render-thread CPU but costs GPU: −2 to −9 % FPS; closed. The wgpu contributor's A10X / A15 tests: CPU −11 %, FPS unchanged | [ext] |
| wgpu #9640 (render) | ICB for multi-draw-indirect | `optimizeIndirectCommandBuffer` halves ICB time on Apple3 but costs 5-10 % on Apple4+, so they skip it | [ext] |
| FlashRT #246/247 (Pi0.5, M5 Pro) | 2,665 dispatches in one fixed-shape ICB | 276 ms (Torch MPS) → 141 ms, but that is a whole native runtime vs MPS, not an isolated ICB A/B | [ext] |
| btb #27 (MLX "megakernel") | per-shape ICB replay, barriers only on RAW, every buffer through a GPU address table | Qwen3-0.6B: −16..−31 % per step at 1-8 rows vs MLX's step. Python host, so mostly CPU savings | [ext] |
| fak #12587 (Go) | ICB decode replay | Host encode 1.15 → 0.018 ms for 962 dispatches (M3 Pro); no end-to-end GPU number | [ext] |
| MLX, llama.cpp Metal, PyTorch MPS | **no ICB**. Direct encoding; llama.cpp commits early and encodes the rest on 1-2 extra threads; MLX on CUDA uses CUDA graphs | — | [ext] |
| IREE #17875 | reusable / indirect command buffers via binding tables (HAL design) | Record 1-2 ms vs submit 10-50 µs for ~1000 commands; CPU motivation | [ext] |

### 1.3 What this means for lokinfer's P4
- P4 (Qwen decode C = 480, Mac): replay 15.66 ms vs single command buffer 15.42 vs commit growth 14.64. GPU busy
  14.99 vs 13.98 ms (+7 %), idle −0.8 ms. The root cause found on 2026-11-02: ~1 µs more GPU time per indirect
  command; ruled out: ICB-capable pipelines, `optimizeIndirectCommandBuffer`, ICB barriers [lk].
- Not tested: **the ICB's storage mode (we create it `Shared`), whether the per-command cost grows with the replay
  count, and rewriting before each replay**. Also not tested: one binding per command (tinygrad) vs our up to
  `kSlots` `setKernelBuffer` per command.
- A possible mechanism [inf, unverified]: the driver may lazily translate or "optimize" an ICB it sees executed
  repeatedly, or keep CPU-written shared-storage commands in a slower path. The copy into a private ICB gives the
  driver a fresh GPU-written command stream each time. No Apple statement exists; cubecl's is the only measurement.

## 2. CUDA graphs for LLM decode: what transfers
- **llama.cpp CUDA graphs** (PR #6766; NVIDIA blog): capture once, reuse across tokens, update only the KV-related
  kernel parameters with `cudaGraphExecUpdate`, re-capture when the topology changes; up to 1.2x (7B on H100). The
  gain is **GPU-side gaps**, because the CPU was already ahead [ext]. Later: chunked graphs to start earlier
  (#30804, +1-2 % tg), graph shape keying against thrashing (#31004, open), per-size graph arenas (#31156, open)
  [ext].
- **vLLM**: graphs captured for a list of batch sizes, each batch padded up to the next captured size; FULL vs
  PIECEWISE (attention outside the graph) modes; one shared graph memory pool [ext].
- **PyTorch**: capture bakes in addresses, so graph allocations come from a graph-private pool kept at its
  high-water mark; CUDAGraph Trees share one pool across graphs [ext].
- **MLX CUDA** (issues #2358, #2359): a graph cache that makes arrays get the same addresses on every iteration, so
  graphs replay without updates [ext].
- **lokinfer already has the equivalent design** [inf]: decode's KV cache is a caller-owned mutable input with a
  fixed capacity P, `pos` is device data (no `dim.read`), and the memory plan is cached per shape signature, so one
  recording serves every step. Moved inputs and outputs are patched per command (= `cudaGraphExecUpdate`). Nothing
  like vLLM's bucketing is needed for decode. Prefill would need buckets (T varies), but prefill is GPU-bound and
  dispatch-light per FLOP.
- **What does not transfer**: NVIDIA's graph launch lowers GPU-side per-kernel cost (1.3 vs 2.1 µs on an H100,
  Hazy Research). Apple's ICB raises it (§1). So on Apple, replay can only win where CPU encode or submission is on
  the critical path.

## 3. Concurrent dispatch
- **Metal 4**: all dispatches of one compute encoder run concurrently unless a barrier separates them ("Do all your
  compute work in one encoder and use barriers to express data dependencies", WWDC25 254) [doc]. **Fences do not
  order dispatches inside one MTL4 encoder** (scratchy: fence pairs between two dispatches of one encoder gave
  deterministic all-zero logits; fences only order across encoders) [ext].
- **Visibility**: scratchy measured `VisibilityOptions::None` beating `Device` for intra-encoder dispatch barriers on
  M5 decode, TPOT 9.8 / 14.7 / 19.0 vs 10.1 / 15.6 / 20.9 ms at concurrency 1 / 2 / 4 [ext]. lokinfer already uses
  `None` inside the encoder and `Device` only on the queue barrier at segment starts (gpu.cpp:221, 233) [lk].
- **Older measurements**: classic serial encoder 3.0 µs, concurrent + `memoryBarrier` 3.9 µs, MTL4 2.05 µs per
  dependent dispatch on the M2 Max [lk]. MLX: one concurrent encoder, `memoryBarrier(BarrierScopeBuffers)` only when
  an input is a previous output (per-`MTLBuffer` sets), plus `start_concurrent()` regions for multi-output ops
  [ext, mlx/backend/metal/device.cpp].
- **llama.cpp** (`ggml-metal-common.cpp`, PRs #2358 → #15929 → #19555): a `ggml_mem_ranges` tracker (a src may not
  overlap any recorded dst; a dst may not overlap anything) decides concurrency. `ggml_metal_graph_optimize_reorder`
  then greedily pulls up to 64 nodes ahead into the current concurrent set if they are (a) concurrent with it and
  (b) concurrent with every skipped node, restricted to a whitelist of "safe" ops (MUL_MAT, ROPE, norms,
  elementwise, GET/SET_ROWS, CPY…). Measured (Apple GPU): tg +10 % (gemma3 1B), +17 % (270M), +11 % (4B), +10 %
  (gpt-oss 20B); pp +1-6 %. #19555 (more ops, further look-ahead): mostly ±2 %, qwen3next tg +11 %. The 2023
  version: 7B −6 % ms/tok on an M1 Max. The overlapped nodes in its own example are the separate Q / K / V mat-vecs
  and the two SET_ROWS. `GGML_METAL_CONCURRENCY_DISABLE` / `GRAPH_OPTIMIZE_DISABLE` toggle it [ext]. lokinfer's
  barrier tracker is the same byte-range idea [lk]; lokinfer has no reordering pass, and on its decode chain there is
  nothing to reorder (P5).
- **Hardware**: concurrency happens only among commands of the same compute encoder. An M1 Max runs up to 96
  concurrent compute commands, but across queues only 2x (philipturner/metal-benchmarks) [ext]. An Apple engineer:
  concurrent dispatch helps when one dispatch's memory latency can be hidden by another's math; "the case where
  concurrent dispatches improve overall compute performance is rare" on Apple GPUs (forums 721349) [ext].

## 4. Dispatch, barrier and encode overhead; fewer and bigger kernels
- **Dependent-step costs** (one tiny kernel after another, GPU time): base M5 0.86 µs (0.77 without barrier) at 2,816
  elements, 1.41 (0.74) at 32,768; M5 Max 1.75-1.96 (1.07-1.16) and 1.86-1.98 (1.28-1.29); MLX's own runtime on a
  base M5: 1.30 µs (scratchy #220) [ext]. M2 Max MTL4: 2.05 µs dependent, 0.19 µs independent; ICB chain 2.6-2.75 µs
  [lk]. Takeaways [inf]: (a) the barrier is only ~40 % of the step cost; the rest (dispatch setup, wave launch, the
  drain of the last threadgroups) stays even with no barrier; (b) the cost grows with core count, so fusion matters
  more on the Max-class Mac than on the iPhone.
- **NVIDIA analogue** (Hazy Research "No Bubbles", Llama-1B batch 1): three bubble sources (stragglers / tail,
  launch + teardown, load latency at kernel start). With 5 µs of stall per kernel, H100 passes drop from ~1,350/s to
  ~770/s. Their megakernel prefetches the next instruction's weights while the previous one stores: 1.5x vs SGLang,
  2.5x vs vLLM [ext]. lokinfer tried the Apple analogue (SLC prefetch of the next GEMV during attention, P5): +0.6 to
  +3.2 %, removed [lk].
- **Persistent kernels on Apple**:
  - Before the 27 SDK, nothing guaranteed co-residency or forward progress across threadgroups (forums 831017, 672532).
  - The 27 SDK added the controls listed in §0.6. Forward-progress guarantees are Apple11 only (feature tables).
  - scratchy #150: a grid-barrier megakernel was 2-6 % faster on a base M5 but hung on an M1 Max (threadgroups started
    100+ ms late; macOS killed it) and gave wrong logits under other GPU load on the M5. The safe version ("segmented":
    generated kernels, each a run of steps with no cross-threadgroup waits, boundaries chosen from measured costs) was
    −6.2 % (Llama-3.2-3B) / −2.3 % (Gemma-4-26B) on a base M5, and **+10 % / +18 % slower on an M1 Max** in interleaved
    A/Bs.
  - scratchy #118: `atomic_wait` pipelines fail to build and `recommendedPersistentThreadgroupsPerGrid` returns 0 on a
    base M5 (Apple10); relaxed `threadgroup_barrier` (MSL 4.1) is 1.76x cheaper where no data crosses it [ext].
- **Encode time**:
  - Raw MTL4 direct encoding is 0.13-0.47 µs per dispatch (independent) and ~0.29 µs (chain); 1000-dispatch ICB replay
    CPU is 0.02-0.05 ms [lk, bench1].
  - lokinfer's Qwen decode encodes 200 dispatches in 0.43 ms ≈ 2.1 µs per dispatch: ~7x Metal's own cost, i.e. the
    interpreter (adapters, dims, hazard tracking, params ring). It is fully overlapped on the Mac (P3) [lk].
  - Apple: "Creating argument tables before encoding lets you move resource binding off of your critical path"; "Prefer
    having fewer residency sets with more resources each" (WWDC25 254) [doc].
  - llama.cpp encodes the first `max(64, 0.1·n_nodes)` nodes on the calling thread and commits them. 1-2 extra threads
    encode the rest in parallel command buffers ("optimal values for n_cb are 1 or 2", M1 Pro / M2 Ultra; > 2 "can
    degrade") [ext].
  - PyTorch MPS reduced command buffers with `commitAndContinue` [ext].
- **MPSGraph**: compiles a graph into an `MPSGraphExecutable` (fusing regions) and may `commitAndContinue` the
  caller's command buffer. It does not publish a dispatch-overhead mechanism beyond fusion [ext, docs mirror]. It is
  not a replay model to copy.

## 5. Idle, residency and first-call effects
- llama.cpp #10119 (M1 Pro / M2 Ultra / M4 Pro): after 200 ms of sleep, a decode token costs +3 ms (26 → 29 ms); after
  ≥ 1.2 s, +100-400 ms. The second came from the GPU wired-memory collector and was fixed by residency sets
  (#11427) plus a heartbeat thread calling `requestResidency` every 5 ms for `keep_alive_s` (default 180 s) after
  the last compute (`ggml_metal_device_rsets_keep_alive`) [ext].
- metal-perf (M5 Max, build 26A434): ≤ 50 ms idle, no change; 200 ms-1 s, the next command buffer's GPU time grows
  (35.4 → 40.3 ms; 0.9 → 1.6 ms), smaller while another process keeps the GPU busy; ≥ 1.5 s, also 6-9 ms more host
  time before GPU execution [ext]. Their hypothesis (unproven): a GPU power-state ramp.
- lokinfer: commit → GPU start ~0.2 ms on Qwen decode vs ~0.08 on MNIST, "not the residency set, not DVFS" [lk].
  Direct-path PSOs are not in the residency set (§1.1) [lk, code read]. Whether that matters is unknown [inf].

---

## 6. Ranked experiments

Ranked by expected value for Qwen3-ASR decode (Mac M2 Max 9.5 ms, iPhone 25 ms per step), then by effort. Every
A/B must alternate variants in one process (prof-lokinfer `--ab` / tune), as the project's method requires.

### E1. Pipelined decode: device-side argmax, enqueue step N+1 before reading token N
- **Expected effect**: Mac −2 to −4 % per step (the 0.12-0.35 ms start + 0.04-0.14 ms tail of each synchronous call,
  P3 / P16 [lk]); iPhone ~−1 % (same absolute time, 25 ms steps) [inf]. The largest measured runtime-level lever left.
- **Effort**: M (phase 3 scope: an argmax kernel into a device token buffer that feeds the next step's `ids`, a
  double-buffered `pos`, an EOS check one step late, a readback of step N while step N+1 runs).
- **Evidence**: lokinfer's own start / tail measurements [lk]; mlx-lm's `generate_step` does exactly this with
  `mx.async_eval` [ext]; llama.cpp backend sampling [ext]. Not a forward-pass optimization (P16): benchmark it as E2E
  only, next to the synchronous number.
- **Search online first**: mlx-lm `generate_step` / `async_eval` source and issues on its pipelining; llama.cpp
  "backend sampling" PRs (#28305, #29576, #31672) and how the sampled token feeds the next ubatch; vLLM "async
  scheduling" / overlapped output processing; SGLang "overlap scheduler" (zero-overhead batch scheduler) posts;
  speculative / MTP pipelines that chain steps on the device.

### E2. Replay, re-done with cubecl's fix (finish the P4 story)
- **Step 1 (microbench, S)**: a chain of N = 200 dependent tiny dispatches, plus a Qwen-decode-shaped chain. Replay 50
  times and record the GPU time per replay index (commit feedback). Variants:
  - (a) today's: one shared ICB, executed repeatedly;
  - (b) a shared master ICB + `copyIndirectCommandBuffer` into a private ICB before every replay (the cubecl fix),
    with a dispatch→blit barrier;
  - (c) a private ICB, written once;
  - (d) `resetCommandsInBuffer` + CPU re-encode;
  - (e) one kernel-buffer binding per command (a per-command argument struct of GPU addresses, as tinygrad / btb do)
    vs our up to `kSlots` bindings;
  - (f) direct MTL4 encoding.

  Compare µs per dependent command in steady state, not only on the first replay.
- **Step 2 (M)**: if (b) / (c) / (e) reach direct-encoding GPU time, port the winner into `gpu_replay.cpp` and re-run
  P4's alternating A/B on Qwen decode C = 480, GPT-2 decode and MNIST, Mac and iPhone. Also try replaying in
  commit-growth ranges: `executeCommandsInBuffer` over [0, 2), [2, 10), … across 2 in-flight command buffers, so the
  GPU starts early as with commit growth.
- **Expected effect**: removes up to the +5.5-7 % GPU penalty. Net Mac decode 0 to −3 % vs today's default (P4
  arithmetic: replay 15.66 − 1.01 ≈ 14.65 vs 14.64) [inf]. Possibly more on the iPhone, where the CPU is slower and
  commit growth gave nothing [inf]. Closes the guide item either way.
- **Evidence**: cubecl measured the degradation and the fix on an M2 Pro [ext]; our bench1 vs bench2 discrepancy
  [lk]. The mechanism is unexplained. Note: the cubecl fix also re-copies commands our replay doesn't patch.
- **Search online first**: cubecl `crates/cubecl-metal/src/compute/capture.rs` and PR #1962's discussion (any
  follow-up issue); Apple forums / Feedback reports on "indirect command buffer slower over time" or "ICB performance
  degrades"; tinygrad PRs touching `MetalGraph` timing (#16358, #18762 "metal icb rm nolru"); Apple docs for
  `copyIndirectCommandBuffer` / `optimizeIndirectCommandBuffer` / `MTLIndirectCommandBuffer` storage modes; WWDC
  sessions on GPU-driven pipelines (WWDC19 601 "Modern Rendering with Metal", WWDC22 "Go bindless") for ICB
  storage-mode advice.

### E3. Dependent-step cost table on both devices (the ceiling for everything dispatch-related)
- **What**: extend the bench1 microbench to the iPhone and to a matrix: barrier vs none; `VisibilityOptions` None vs
  Device; 2,816 / 32,768 / Qwen-GEMV-sized grids; ICB vs direct; 1 vs 8 argument-table slots; pipelines in the
  residency set or not. Same shapes as scratchy #220, so the numbers compare with M5 / M5 Max / MLX.
- **Expected effect**: no speedup by itself. It turns "removing dispatches gave 0 %" into a number: Mac ≤ ~0.4 ms /
  step (4 %) total, iPhone probably ≤ ~1 %. That decides whether E5 / E6 and further fusion are worth anything
  [inf].
- **Effort**: S.
- **Evidence**: scratchy #220 [ext], bench1 / bench2 [lk].
- **Search online first**: scratchy issue #220 (its bench script measures dependent steps; it also has an MLX
  variant), philipturner/metal-benchmarks, computer-graphics-tools/metal-perf (book chapters "scheduler", "telemetry"),
  Asahi Linux AGX docs on compute dispatch / barriers, Apple "Resource synchronization" and `MTLStages` docs.

### E4. Residency and idle: pipelines in the residency set, a requestResidency keep-warm, first-call-after-idle bench
- **What**:
  - Add every direct-path PSO to the residency set (Apple: "This includes pipelines") and A/B the start latency
    (commit → GPU start, `prof-lokinfer overhead`).
  - Add a bench that sleeps 0 / 50 / 200 / 500 / 1000 / 2000 ms between decode calls and reports the first call
    after idle separately (metal-perf's method).
  - Try `requestResidency()` before a call that follows idle, and an optional keep-warm (llama.cpp's heartbeat) for
    the app's ASR session.
- **Expected effect**: steady-state benchmarks unchanged, or a few tens of µs of start latency if the PSOs matter
  [inf]. App-level (english-practice ASR, calls separated by user pauses): up to +0.7 ms per ~1 ms of GPU work after
  200 ms-1 s idle, and 6-9 ms host time after > 1.5 s, per metal-perf [ext]. That is real E2E latency that the
  dashboard never shows.
- **Effort**: S.
- **Evidence**: llama.cpp #10119 / #11427, metal-perf idle table [ext]; WWDC25 254 residency advice [doc].
- **Search online first**: llama.cpp `ggml_metal_rsets_*` (ggml-metal-device.m) and later issues on residency keep-alive
  power cost; metal-perf issue #8 (cause of the 200 ms penalty); Apple `MTLResidencySet.requestResidency` /
  `endResidency` docs; PyTorch issue #124056 (MPS idle slowdown); forum threads on "first command buffer after idle
  slow".

### E5. A flat pre-computed dispatch plan (CPU encode without the interpreter)
- **What**: per shape signature, record the resolved dispatch list once (PSO, argument-table addresses, params bytes,
  grid, barrier flags, work budget), as the replay recorder already does. Re-encode it **directly** (no ICB) in a
  tight loop: `setComputePipelineState`, `setAddress`… on a pre-built argument table, `dispatchThreadgroups`,
  barrier. Patch only moved inputs / outputs. Keep the interpreter for non-GPU instructions, as replay does.
- **Expected effect**: CPU encode for Qwen decode 0.43 → ~0.06-0.1 ms (Metal's own 0.29 µs per chained dispatch
  [lk]), with **no GPU penalty** (direct commands). Mac decode ≈ 0 % (encode is overlapped, P3). The win is iPhone CPU
  time / energy / thermals during long ASR sessions, CPU-bound tiny graphs (MNIST B = 1), and a shorter "binding +
  plan ~50 µs to first encode" [inf]. It answers the guide's "pure single-thread encode time" section with a number.
- **Effort**: M (reuses `GpuReplay`'s recorder; the replay ICB build step is swapped for an encode loop).
- **Evidence**: P3 (2.1 µs per dispatch in our encoder vs 0.29 µs raw) [lk]; "precomputed flat plan" was already the
  recommendation of research-metal-runtime §3.2 [lk]; WWDC25 254 on argument tables [doc].
- **Search online first**: llama.cpp `ggml_metal_op_encode` / `ggml_metal_encode_node` per-node CPU cost; MLX
  `CommandEncoder::set_input_array` / `dispatch_threadgroups` overhead and their command-buffer policy
  (`max_ops_per_buffer`); IREE reusable command buffers (#17875); WebGPU Dawn Metal backend's argument-table use;
  WWDC25 254 / 205 sections on argument tables and multithreaded encoding.

### E6. Probe 27-SDK persistent kernels on both devices, then decide (probably "no")
- **What**:
  - On the iPhone and the Mac, query `supportsFamily(Apple11)` and `recommendedPersistentThreadgroupsPerGrid` for a
    `[[persistent]]` kernel with `optimizeForPersistentKernel = true`.
  - Check whether an `atomic_wait` / `simdgroup_parallel` pipeline builds.
  - Only if the iPhone is Apple11 and the probe passes: a bounded experiment fusing one decode layer's short chain
    (attention-combine → o-proj GEMV → residual + rms partials) into one persistent kernel with device-scope counters
    (Hazy-style), alternating with today's path.
- **Expected effect**: Mac (Apple8): unsupported, and scratchy's safe segmented variant lost 10-18 % on an M1 Max
  [ext] → skip. iPhone: ≤ ~1 % ceiling (decode already at 103-111 of 112 GB/s; per-step dispatch cost ≤ ~1 %) [inf].
  Probe S; build L.
- **Evidence**: Apple docs (27 SDK), feature tables (Apple11 only) [doc]; scratchy #118 / #150 [ext]. The A20's family
  is unknown [inf].
- **Search online first**: WWDC26 Metal sessions on persistent kernels / forward progress (transcripts); MSL 4.1 spec
  sections on `[[persistent]]`, `forward_progress_usage`, `atomic_wait`; Apple docs for `optimizeForPersistentKernel`,
  `MTLForwardProgressUsage`, `MTLContentionRelief`; scratchy #125 (family-11 re-measure) for any later numbers;
  Mirage Persistent Kernel (MPK, arXiv 2512.22219) and Hazy "No Bubbles" for the counter / instruction design.

### E7. Concurrency / reordering: keep it closed for decode, re-check only where graphs are not chains
- **What**: none for Qwen decode (P5: 195 / 200 dispatches depend on their predecessor; scratchy found the same on
  its tape). If an unfused variant is ever preferred for speed (e.g. `f16.swiglu_split` from I4.13, or split-K
  partials), port llama.cpp's 64-node look-ahead reorder over our byte-range tracker and A/B it with the tracker
  on / off. Do the same for Kokoro, whose graph is wider.
- **Expected effect**: decode 0 % [inf, from P5 + llama.cpp's own attribution]; Kokoro or unfused prefill variants:
  unknown, llama.cpp saw +1-6 % on prefill with unfused Q / K / V [ext].
- **Effort**: S to measure the tracker's parallelism on Kokoro (count concurrent groups); M to port the reorder.
- **Evidence**: llama.cpp #15929 / #19555 numbers and node logs [ext]; Apple engineer "rare" [ext]; I4.13 [lk].
- **Search online first**: `ggml_metal_graph_optimize_reorder` and `ggml_mem_ranges_check` (ggml-metal-common.cpp)
  history; llama.cpp CUDA stream-based concurrency (#16991) for the same idea on NVIDIA; mlx-native's Rust port
  (`graph.rs` `reorder()`, `mem_ranges.rs`) for a second reading; MLX `ConcurrentContext`.

### Already settled, no experiment needed
- **`VisibilityOptions::None` for intra-encoder barriers**: already used. scratchy's M5 measurement confirms it
  [ext, lk].
- **Fences instead of barriers inside one encoder**: invalid in MTL4 (scratchy) [ext].
- **Multi-threaded encoding**: llama.cpp gains only with 1-2 extra threads and from overlapping a CPU-bound encode.
  Ours is overlapped (P3) [lk, ext]. E5 removes most of the CPU cost anyway.
- **`optimizeIndirectCommandBuffer`**: no gain [lk]; −5-10 % on Apple4+ for draws (wgpu) [ext].

---

## 7. Sources

ICB / replay:
- Apple, MTL4ComputeCommandEncoder (stages, ICB copy / optimize / reset / execute): https://developer.apple.com/documentation/metal/mtl4computecommandencoder
- Apple, executeCommands(buffer:indirectBuffer:) (PSO residency note): https://developer.apple.com/documentation/metal/mtl4computecommandencoder/executecommands(buffer:indirectbuffer:)
- Apple, MTLAllocation (pipelines conform): https://developer.apple.com/documentation/metal/mtlallocation
- Apple, MTLIndirectCommandBufferDescriptor: https://developer.apple.com/documentation/metal/mtlindirectcommandbufferdescriptor
- Apple, optimizeIndirectCommandBuffer: https://developer.apple.com/documentation/metal/mtlblitcommandencoder/optimizeindirectcommandbuffer(_:range:)
- WWDC25 254 "Explore Metal 4 games" (single compute encoder, barriers, argument tables, residency, allocators): https://developer.apple.com/videos/play/wwdc2025/254/
- WWDC25 205 "Discover Metal 4": https://developer.apple.com/videos/play/wwdc2025/205/
- Metal Feature Set Tables (GPU families, ICB rows, Apple11 forward progress): https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf
- tinygrad ops_metal.py (ICB path): https://github.com/tinygrad/tinygrad/blob/master/tinygrad/runtime/ops_metal.py ; v0.11 MetalGraph: https://github.com/tinygrad/tinygrad/blob/v0.11.0/tinygrad/runtime/graph/metal.py
- tinygrad PRs: M1/M2 ICB fix https://github.com/tinygrad/tinygrad/pull/6313 ; M3+ https://github.com/tinygrad/tinygrad/pull/10366 ; useResources once https://github.com/tinygrad/tinygrad/pull/2604 ; paravirtualized Metal https://github.com/tinygrad/tinygrad/pull/10182 ; static replay wait https://github.com/tinygrad/tinygrad/pull/16358
- cubecl PR #1962 (ICB graph capture; replay slowdown + private-copy fix): https://github.com/tracel-ai/cubecl/pull/1962 ; source: https://github.com/tracel-ai/cubecl/blob/main/crates/cubecl-metal/src/compute/capture.rs
- horizon-rust #1241 (ICB slower GPU on M4 Pro): https://github.com/horizon-rust/horizon/pull/1241
- wgpu #9640 (ICB MDI, optimize pass per family): https://github.com/gfx-rs/wgpu/pull/9640
- FlashRT #247 (Pi0.5 ICB pipeline): https://github.com/flashrt-project/FlashRT/pull/247
- btb #27 (MLX megakernel replayed from an ICB): https://github.com/EvanDarwin/btb/pull/27
- fak #12587 (ICB decode host-encode numbers): https://github.com/anthony-chaudhary/fak/issues/12587
- lattice #172 (dispatch count + ICB plan): https://github.com/ohdearquant/lattice/issues/172
- IREE #17875 (reusable indirect command buffers): https://github.com/iree-org/iree/issues/17875
- Apple forums: compute ICBs https://developer.apple.com/forums/thread/708064 ; ICB at large sizes https://developer.apple.com/forums/thread/710382

CUDA graphs:
- NVIDIA, "Optimizing llama.cpp AI Inference with CUDA Graphs": https://developer.nvidia.com/blog/optimizing-llama-cpp-ai-inference-with-cuda-graphs/
- llama.cpp #6766 (CUDA graphs), #30804 (chunked graphs): https://github.com/ggml-org/llama.cpp/pull/6766 , https://github.com/ggml-org/llama.cpp/pull/30804
- vLLM CUDA graph dispatcher: https://docs.vllm.ai/en/latest/api/vllm/v1/cudagraph_dispatcher/
- MLX CUDA graph issues: https://github.com/ml-explore/mlx/issues/2358 , https://github.com/ml-explore/mlx/issues/2359 (cites PyTorch CUDACachingAllocator graph pools and CUDAGraph Trees)
- Hazy Research, "Look Ma, No Bubbles!": https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles
- MPK (Mirage Persistent Kernel): https://arxiv.org/abs/2512.22219

Concurrency:
- llama.cpp #15929 (ops concurrently + graph optimize): https://github.com/ggml-org/llama.cpp/pull/15929 ; #19555: https://github.com/ggml-org/llama.cpp/pull/19555 ; #2358 (2023): https://github.com/ggml-org/llama.cpp/pull/2358
- llama.cpp Metal source (ggml-metal-common.cpp, ggml-metal-context.m, ggml-metal-device.m): https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-metal
- MLX Metal device.cpp / device.h (barriers, concurrent context): https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/device.cpp
- mlx-native graph.rs (llama.cpp reorder port): https://docs.rs/mlx-native/0.6.2/src/mlx_native/graph.rs.html
- Apple forums, concurrent kernels on M1 Ultra (engineer: "rare"): https://developer.apple.com/forums/thread/721349
- philipturner/metal-benchmarks (96 concurrent commands per encoder, 2x across queues): https://github.com/philipturner/metal-benchmarks

Dispatch / barrier / persistent / encode:
- scratchy #220 (dependent-step costs, base M5 vs M5 Max, MLX): https://github.com/AI-native-Systems-Research/scratchy/issues/220
- scratchy commit 8822b93c07 (fences vs barriers in MTL4, VisibilityOptions None vs Device): https://github.com/AI-native-Systems-Research/scratchy/commit/8822b93c07
- scratchy #118 (Metal 4.1 on M5, forward progress probes, relaxed barriers): https://github.com/AI-native-Systems-Research/scratchy/issues/118
- scratchy #150 (megakernel hang, segmented kernels, M1 Max regression): https://github.com/AI-native-Systems-Research/scratchy/pull/150
- Apple, optimizeForPersistentKernel: https://developer.apple.com/documentation/metal/mtlcomputepipelinedescriptor/optimizeforpersistentkernel
- Apple, MTLForwardProgressUsage: https://developer.apple.com/documentation/metal/mtlforwardprogressusage ; MTLContentionRelief: https://developer.apple.com/documentation/metal/mtlcontentionrelief ; MTLComputePipelineState (recommendedPersistentThreadgroupsPerGrid): https://developer.apple.com/documentation/metal/mtlcomputepipelinestate
- Apple forums, forward progress for persistent threads: https://developer.apple.com/forums/thread/831017
- computer-graphics-tools/metal-perf (scheduler controls, idle-gap table): https://github.com/computer-graphics-tools/metal-perf ; issue #8: https://github.com/computer-graphics-tools/metal-perf/issues/8
- PyTorch forum, sequential throughput of GPU execution (Metal POC 80 → 2 µs per op): https://discuss.pytorch.org/t/sequential-throughput-of-gpu-execution/156303
- Apple forums, Metal compute overhead (0.12 ms empty-kernel wait, M2 Max): https://developer.apple.com/forums/thread/767853

Idle / residency / decode pipelining:
- llama.cpp #10119 (GPU idle analysis): https://github.com/ggml-org/llama.cpp/pull/10119 ; #11427 (residency sets): https://github.com/ggml-org/llama.cpp/pull/11427
- mlx-lm generate.py (`async_eval` pipelining): https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/generate.py
- llama.cpp backend sampling (e.g. #28305): https://github.com/ggml-org/llama.cpp/pull/28305

## Known bug found 2026-11-14 (I4.51)

Replay is wrong for Qwen3-ASR decode: the decode attention's host code reads the position input to size its key
splits at encode time, so a replayed command list keeps the first call's value (iPhone greedy transcript diverged at
token 2, while timings looked -51 % e2e). Before replay can be on for any model, eligibility must reject graphs whose
encode reads input values (or those values must move to GPU-side arguments). See runtime.md and
optimization-diaries/runtime-gpu.md.
