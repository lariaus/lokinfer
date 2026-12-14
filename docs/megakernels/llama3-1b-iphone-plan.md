# Plan: Llama-3.2-1B-Instruct f16 decode megakernel, iPhone GPU (phase K)

User request (2026-12-13): "implement Llama-3.2-1B-Instruct f16 MegaKernel for iPhone only. Try to really do your
best and optimize the hell out of the model. It's clear that you should beat the best lokinfer version, but hopefully
do even better, based on your estimate of the perf you could theoretically reach." Method:
[how-to-optimize-megakernels-experimental.txt](how-to-optimize-megakernels-experimental.txt) (user), docs/how-to-port-
transformer-model.txt, docs/implementation-instructions.txt (each big task), docs/how-to-optimize-kernels.txt and the
other optimization docs ("should still apply strongly"). Knowledge: [README.md](README.md). Todo: docs/todo.md section
"(K)" and the dashboard TODO.

## 1. Goal, baseline, target

- **Model / device**: Llama-3.2-1B-Instruct, f16 weights (the same folded checkpoint as lokinfer's 1B), batch 1,
  greedy, iPhone 18 Pro Max GPU (A20 Pro, Apple11, 7 GPU cores). Decode only; prefill stays lokinfer's normal path.
- **Baseline to beat (best lokinfer version)**: the recorded iPhone GPU 1B rows.
  - results.html "decode C=..." (forward pass, token-in / token-out step): C=128 20.08 ms, 384 20.05, 1024 20.43,
    1280 20.41, 1536 22.04, 2176 22.16, 4096 21.33, 8192 22.53, 8320 22.51 (2026-12-06).
  - e2e.html TPOT (6 scenarios): chat-short 19.65, answer-long 19.84, balanced 19.96, multiturn-warm 20.24,
    prompt-long 20.28, prompt-xl 22.05 ms (2026-12-07). Best reference engine: MLX Swift 23.3-27.5 ms.
- **Speed of light** (to be fixed by measurement in K2): bytes per step = 16 layers x 121.6 MB + the certified head
  X
  ~0.21 GB: 197 MB of 6-bit codes + 8 MB scales + 1 MB norms + the survivors' rows, vs 0.525 GB dense) + 32 KiB x C of
  KV. ~2.16 GB at short context (1.946 GB of layer weights). At the probed 112 GB/s: 19.1 ms; at
  126 GB/s (what the GEMVs were seen reading): 17.0 ms; if the A20 sustains ~130+ GB/s with a lane-interleaved
  stream, ~16.5 ms. lokinfer is at 20.08 ms (C=128): the theoretical headroom is between ~5 % (if 112 GB/s is the
  peak) and ~18 % (if ~130 GB/s is reachable). **Target**: beat lokinfer on every decode row and every E2E TPOT row
  first; then approach >= 90 % of the measured floor.
- **Where the gain must come from** (research, [apple-gpus.md](apple-gpus.md) section 5): not launch removal (~84
  boundaries x ~2 us = ~1 %), but (a) the ramp / tail bubble of every dependent bandwidth-bound op (68 % chain
  efficiency on an M4 Pro), (b) DRAM-idle windows (attention, norms, handoffs, the head's tail), (c) a better stream
  shape (lane-interleaved loads reached 93-96 % of nominal on an M5 Pro), (d) per-context work splits (C=1536 jumps
  +1.6 ms today).

## 2. Constraints (user + lokinfer rules)

- Experimental and isolated: new top-level directory `megakernels/` (C++ + Metal + Python), its own CMake library
  `lokinfer_megakernels` and metallib `megakernels.metallib`, built only with `-DLOKINFER_BUILD_MEGAKERNELS=ON`
  (default OFF; LokiHost links it only when ON). Tests: pytest marker `megakernels`, skipped unless
  `--run-megakernels`; Catch2 tests under the same option.
- Hand-written kernels only (no generator / compiler). Python / host tools that build the static schedule offline are
  fine.
- No external kernel code copied (lokinfer rule): own implementation; ideas credited to public sources in the docs.
- **Never hold the weights twice on the phone**: the megakernel reads the same weight blobs and the same KV buffer as
  lokinfer's 1B graphs (prefill writes the KV it reads). A repacked weight layout is allowed only if the prefill graph
  can read the same repacked buffers (one copy), decided by measurement.
- New result entries: model "Llama-3.2-1B-Instruct f16 MegaKernel", device iPhone GPU, decode cases only, on
  results.html and e2e.html (TPOT; TTFT = lokinfer's prefill, not this work).
- Docs, diaries, todos, dashboard updated continuously; never mention the private project named by the user; public
  sources only.

## 3. Architecture (v0, refined by measurement)

### 3.1 Integration

```
megakernels/
  CMakeLists.txt                      lokinfer_megakernels (OBJECT lib: its static registrations always link) +
                                      megakernels.metallib (next to lokinfer.metallib; LokiHost Resources)
  common/mk_grid.h                    MSL grid barrier (bounded spin, timeout flag, reset-on-exit sync buffer)
  common/mk_pipeline.{h,cpp}          metallib loading + persistent pipelines (recommended grid, fallback 1 group)
  smoke/mk_smoke.{metal,cpp}          K1 smoke op mk_smoke_gpu (64 x 2 grid barriers, slot-sum check)
  tests/test_mk_unit.cpp              Catch2 (lokinfer_unit_tests + LokiHost when ON)
  llama3_1b/
    mk_llama3_1b.metal                the persistent kernel + its task bodies (device functions)
    mk_llama3_1b.cpp                  registerKernel("llama3_1b_decode_mk_gpu", ...): PSO build (persistent descriptor,
                                      forward progress), address table, counters, dispatch
  probes/                             K2 microbenchmarks (extend bench/kernels/persistent_probe.mm)
python/lokinfer/megakernels/          op definitions (@kernel_op type rules) + model builder
models/llama3/export_text.py          --megakernel: a "llama-3.2-1b-instruct-mk" folder: prefill graph unchanged,
                                      decode graph = one llama3_1b_decode_mk_gpu op (same blobs)
tests/megakernels/                    pytest category "megakernels" (pyramid levels, section 5)
```

- The op: `llama3_1b_decode_mk_gpu(ids i64[1] (GPU-resident previous token), pos i64[1], kv f16[16, 2, P, 512],
  weights...) -> i64[1]` (token in, token out, the same contract as today's decode graph), registered by the
  megakernel library at static init (`registerKernel`, like kernels/gpu/f16_gpu.cpp). The graph holds the weight
  constants; the kernel receives them as `KernelArgs.bufs` and writes their GPU addresses (+ offsets) once into a
  device address table (all buffers are already in the runtime's residency set, src/runtime/gpu.cpp), so the kernel
  binds 4-5 buffers: address table, state (pos / token / counters), KV, scratch.
- Runs everywhere the decode graph runs today: Python (`lk.load`), the E2E pipeline (`src/text/pipeline.cpp`), the
  phone (LokiHost GENERATE) — no new runtime path.

### 3.2 The persistent kernel (v0 = the simplest correct design: "phase program", option A of the research)

- Grid: G threadgroups = co-resident count from `recommendedPersistentThreadgroupsPerGrid` for the real pipeline,
  validated by a certify run (K2); threads per threadgroup chosen in K2 (expect 7 x 1024 or 14 x 512). Pipeline:
  `optimizeForPersistentKernel = YES`, `forwardProgressUsage = simdGroupParallel`, `[[persistent]]`.
- Per layer, phases separated by a device counter barrier (monotonic, target = phase index x G):
  1. RMSNorm (recomputed per threadgroup) + QKV GEMV rows (row-split over threadgroups) + RoPE + KV write.
  2. Attention: (KV head x key chunk) work items over all simdgroups, f32 online-softmax partials (+ merge).
  3. O GEMV + residual (merge of attention partials folded into its prologue when it pays).
  4. RMSNorm + gate|up GEMV + SwiGLU.
  5. down GEMV + residual.
  Then: final RMSNorm + certified head screen (all threadgroups) -> survivors rescore -> argmax (integer keys) -> token
  written to the GPU-resident token buffer. ~5 barriers per layer, ~85 per step.
- Arithmetic: v0 reuses the exact arithmetic of lokinfer's decode kernels (same weight layout, same accumulation
  order where possible) so per-op outputs can be compared bit for bit with the graph; f32 accumulators and sums of
  squares.
- Safety: bounded spins with an abort word and an error code (debug), the host checks the abort word after each
  command buffer; `coherent(device)` on every buffer written by one threadgroup and read by another.

### 3.3 Optimization levers (versions v1+, each one measured; order set by K2's numbers)

1. Split barrier: issue the first weight loads of the next phase into registers before waiting (one chunk; deeper
   prefetch lost elsewhere).
2. Fine-grained counters (option B): per KV head between QKV and attention, attention streams the cached KV before
   waiting for the new K / V; per chunk between gate|up and down; drop full barriers where the data allows.
3. GEMV stream shape: lane-interleaved 16-byte loads, rows per simdgroup step, half vs all simdgroups issuing, per op
   (QKV 3072 rows, O / down 2048, gate|up 16384, head 128256).
4. DRAM-idle windows: at short context attention leaves DRAM idle; threadgroups without attention work stream their
   share of the O / gate|up weights (into registers, or a cache touch if it measures positive).
5. Per-context-bucket schedules (attention splits by C; the 1536 jump), function-constant specialized pipelines.
6. Certified head inside the kernel: screen streamed by all threadgroups with no tail; survivors rescored in the same
   dispatch.
7. Control experiment (option D): bounded per-layer persistent dispatches chained in one command buffer, to know
   what the single-dispatch design buys.

## 4. Milestones (each big task through implementation-instructions.txt; research online before each step)

| step | what | gate | est. |
|---|---|---|---|
| **K0** | research, knowledge docs (README, explained, prior art, Apple GPUs, testing), this plan, verify vs code | docs written, plan checked | 3 h (done 2026-12-13) |
| **K1** | infrastructure: `megakernels/` dir + CMake option (OFF) + metallib + LokiHost link when ON; pytest marker `megakernels` (+ `--run-megakernels`), Catch2 under the option; result-entry names; empty op registered end to end (a trivial persistent kernel returning the input token) on Mac build + phone | default build unchanged (no new target, tests unchanged); `--run-megakernels` runs 1 smoke test on the phone | 3 h |
| **K2** | device microbenchmarks on the A20 Pro (extend bench/kernels/persistent_probe.mm, run in LokiHost): stream bandwidth (shapes / thread counts / lane interleave), dependent vs independent GEMV chain at model shapes, counter barrier + handoff cost idle and under load, co-resident TG count for a register-heavy pipeline, staleness stress (with / without `coherent(device)` + fences), register prefetch before wait | numbers in apple-gpus.md + the floor and the target in this plan | 4 h |
| **K3** | task bodies + per-task tests: rms+GEMV slice (plain, +residual, +SwiGLU), attention work item + merge, RoPE + KV write, head screen + rescore + argmax, embedding row; static schedule + validator (Python) | each task == lokinfer's kernel output (bitwise where same arithmetic, else tolerance); validator rejects injected faults | 8 h |
| **K4** | megakernel v0 (phase program), one decode step | pyramid levels 1-7 green at every plan context (token, KV rows, poisoned KV, bitwise repeat); first speed number vs lokinfer | 8 h |
| **K5** | (after K6+: E2E is recorded only once the forward pass beats the graph) E2E: megakernel model folder, greedy E2E correctness on the 6 scenarios (+ long free run, soak), result entries recorded (results.html decode rows, e2e.html TPOT) = version v0 | E2E tokens == lokinfer's / reference; rows recorded; diary | 4 h |
| **K6+** | versions v1, v2, ...: levers of 3.3 in K2-measured order, each: research -> change -> pyramid (cheap levels each change, full at the version) -> record -> diary + docs | every version: correct; records only go up | until >= 90 % of floor or stuck (the user decides done) |

## 5. Tests (pyramid; all in the `megakernels` category; same shapes at every level)

Contexts: sampled from the recorded decode rows: 128, 1024, 1536, 4096, 8320 (fast loops); all of 128, 384, 1024,
1280, 1536, 2176, 4096, 8192, 8320 at a version. Levels (detail: [testing-and-benchmarking.md](testing-and-benchmarking.md)):
1. schedule validator (host, no GPU); 2. primitives on the device (barrier / handoff stress, co-residency, timeout path);
3. per-task vs lokinfer kernels; 4. one layer vs the per-op graph's layer; 5. forward pass (one step) vs the per-op
graph: token + KV rows, KV poisoned past C; 6. bitwise repeatability; 7. E2E greedy tokens (6 scenarios) vs lokinfer
and the reference goldens (near-tie rule); 8. long free run (1,000+ tokens) + soak (repeated generations compared);
9. critic review of the kernel against the rules at each version.

## 6. Benchmarks

- Forward pass (results.html): `bench/models/bench_llama3_iphone.py` gains a `--megakernel` arm (same cases, same
  method: GPU time on the device, decode C=..., token-in / token-out step), recorded as model "Llama-3.2-1B-Instruct
  f16 MegaKernel", impl "lokinfer megakernel" on the iPhone GPU card.
- E2E (e2e.html): the iPhone E2E harness (`bench/e2e/run.py`, the lokinfer side through LokiHost GENERATE) runs the megakernel model folder on the 6 scenarios; TPOT rows under the new
  model name; lokinfer's normal 1B rows stay as they are.
- Fast loop: in-process A/B of megakernel versions vs the normal decode graph, alternated, GPU time, contexts 128 /
  1536 / 8320 (minutes), following docs/benchmarking.md; MBU against the K2-measured bandwidth; reject any time under
  the floor.

## 7. Risks

- The gain may be small (Apple results 0-21 %, one chain beat its persistent twin): mitigated by measuring the bubble
  first (K2) and by the option-D control.
- Silent ordering bugs: stress tests + bitwise repeat + soak before any record.
- Register pressure of one big kernel lowers occupancy for every phase: keep bodies lean, measure after each change.
- iOS watchdog / app lifecycle: one dispatch per step (~20 ms), bounded spins, abort word.

## 8. Status

| step | state | notes |
|---|---|---|
| K0 | done 2026-12-13 | docs/megakernels/*.md; two research passes (doc folder: public projects; upstream source + Apple GPU) |
| K1 | done 2026-12-13 | see "K1 results" below |
| K2 | done 2026-12-13 | see "K2 results" below; co-resident count of the real pipeline moves to K4 (read at build) |
| K3 | done 2026-12-13 | bodies.h + mk_llama3_1b.{metal,cpp} (v0 phase program incl. the debug stop), schedule model + validator; tests: 5 contexts x every task bit for bit vs the graph + a 2-layer full step (Mac 1 group, iPhone persistent grid), 30 validator tests incl. 8 fault injections |
| K4 | done 2026-12-13 | see "K4 results" below: levels 5-7 bit for bit on the iPhone + Mac; first speed x0.50-0.53 of the graph (correct, not yet fast); E2E (K5) moved after the optimization versions (never record E2E behind a losing forward pass) |
| K6 v1 | done 2026-12-13 | one layer per dispatch, residual ping-pong + staged in threadgroup memory (a coherent load per GEMV row cost ~10 us): x0.94-0.97 of the graph, every GEMV phase at the bandwidth floor; left: attention (+0.6 ms) and grid syncs (+0.35 ms). Diary 2026-12-13 K6 v1 |
| K6 v2-v15 | done 2026-12-13/14 | split barrier, preload touches, plain-pointer stores, one dispatch per step, certified head inside (v12 kept); attention splits / double buffer dropped. Diary |
| K5 | done 2026-12-14 | forward pass recorded (results.html, 9 contexts x1.001-1.009); E2E recorded paired A/B (e2e.html, 12 rows, ids equal): x1.003-1.074 on 5 scenarios, prompt-xl x0.996 |
| K7 | done 2026-12-14 | DRAM ceiling: 112.0 GB/s best pattern, 113.3 with CPU + GPU together; theoretical TPOT bound x1.04-1.06 ([theoretical-limits.md](theoretical-limits.md)) |
| **phase K** | **complete 2026-12-14 (user)** | stopped at the hardware limit: at most x1.04-1.06 left (DRAM-bound), "not worth it" vs the hoped-for NVIDIA-class 20-60 %; see [theoretical-limits.md](theoretical-limits.md) "Why phase K stopped here" |

### K4 results (2026-12-13)

- **Correct**: the whole decode step (embedding, 16 layers, final norm in the megakernel; the graph's certified head
  after it) equals the per-op decode graph BIT FOR BIT on the real weights, iPhone and Mac
  (tests/megakernels/test_mk_llama3_1b_step.py, 10 tests): token + final normed row + every KV row at C = 128 / 1024 /
  1536 / 4096 / 8320, the same with the rows past C poisoned (NaN), 30 repeats, one model on alternating caches /
  positions / ids, greedy golden short + medium == the per-op decode's tokens.
- **First speed** (bench/megakernels/ab_mk_iphone.py, one LokiHost session, 5 rotated rounds x (20 warm + 40 timed),
  token-in / token-out, synthetic KV; perf/megakernels/k4-ab-iphone-2026-12-13.jsonl; per-round spread <= 1.7 %):

  | C | per-op graph | megakernel v0 | speedup |
  |---|---|---|---|
  | 128 | 19.86 ms | 37.19 ms | x0.53 |
  | 1536 | 20.39 ms | 40.38 ms | x0.50 |
  | 8320 | 22.41 ms | 42.38 ms | x0.53 |

  The graph rows match K2's profile (19.97 / 20.53 / 22.49 ms). v0 reads ~66 GB/s vs the graph's ~110.
- **What K4 found** (each measured on the A20 Pro; details in the diary):
  1. *iOS kills a long persistent dispatch*: one dispatch of 3+ layers (then ~0.4 s) ended in "GPU timeout"; a step is
     now `mk.phases_per_dispatch` (default 6 = one layer, K6 v1) persistent dispatches; boundaries cost about a grid barrier (K2).
  2. *The graph's units do not survive persistence*: a unit = one row per 256-thread threadgroup (K split over 8
     simdgroups, joined through threadgroup memory + barriers) is built for thousands of short threadgroups in flight;
     run back to back by 14-56 resident groups it cost ~90 us per row whatever its bytes (one layer 138 ms). Fix: one
     SIMDGROUP per row replaying the 8 slices itself (same lane mapping, simd_sum per slice, slices summed in index
     order -> the same bits), activation staged once per phase in threadgroup memory, RMS scale once per group per
     phase: one layer 138 -> ~2.7 ms.
  3. *Registers decide the grid*: the one kernel holds every body's registers (128 GPRs + spills, set by the
     attention body; 69 without it). The driver recommends 14 groups x 256 (28 without attention); 56 groups ran,
     112 deadlocked (not co-resident). Dynamic caching (Apple 9+) thrashes with many live registers (Apple tech talk 111375).
  4. Record / replay (gpu.replay, off by default) would freeze the operand addresses kept in the params block: the
     megakernel turns it off for its executable (GpuContext::disableReplay).
- Next (versions, section 3.3 + these findings): grid size + threadgroup shape (1024-thread groups, `mk.groups`), the
  attention body's registers (lean body or its own pipeline), layers per dispatch, weight prefetch across barriers.

### K2 results (2026-12-13)

- **DRAM**: spec ~115.2 GB/s (96-bit LPDDR5X-9600; press figure, Apple only says "+50 %"). Measured streaming ceiling
  110-112 GB/s at every grid (`prof-lokinfer peaks`, 2026-11-18, 111.7 max); the decode GEMVs already run at 110-111.
  **So the stream shape has ~no headroom on the A20: the floor is bytes / ~111.5 GB/s.**
- **Boundaries** (bench/kernels/persistent_probe.mm, raw rows perf/megakernels/k2-persistent-probe-iphone-2026-12-13.jsonl):
  dependent dispatch 1.81-1.84 us per tiny op vs in-kernel barrier 1.70-1.75 us (G = 7-14). At 1B layer shapes (32
  dependent GEMVs, 970 MB) dispatch chain 110.3 GB/s vs persistent 111.3 GB/s (G = 7): **+0.9 %**. Next-op prefetch
  before the wait: no gain at G = 7, losses at G = 14-28. atomic_wait = spin at G = 7.
- **Where lokinfer's decode step goes** (`prof-lokinfer run llama3_1b_decode_tio -d iphone-gpu`, serialized profile):

  | C | e2e (ms) | GEMVs (ms, GB/s) | cert. head | attention | GPU idle |
  |---|---|---|---|---|---|
  | 128 | 19.97 | 17.56 (110-111) | 1.99 | 0.18 | 0.25 |
  | 1536 | 20.53 | 17.61 (110-111) | 2.00 | 0.74 | 0.18 |
  | 8192 | 22.49 | 17.53 (110-112) | 1.99 | 2.71 (99 GB/s; 268 MB of KV = 2.41 at 111) | 0.27 |

  The recorded 22.04 ms at C=1536 (results.html, 2026-12-06) is not reproduced today (20.53, same KV capacity):
  phone state. **Every megakernel comparison runs interleaved with the graph in one session**, never against old rows.
- **What the megakernel can win** (C=128): GPU idle 0.25 + attention 0.18 (overlap with weight streaming) + head tail
  (~0.14: 1.99 ms for ~0.21 GB = 105 GB/s) + the ~1 % chain gain = **~0.6 ms, ~3 % -> ~19.4 ms**. At C=1536: + most
  of attention's 0.74 ms if it overlaps with streaming (its KV reads are DRAM bytes too: 50 MB = 0.45 ms at 111 GB/s,
  so ~0.3 ms is latency) -> ~19.9 ms (-3 %). At C=8192: idle 0.27 + attention 0.3 + head 0.14 + chain ~0.17 =
  ~0.85 ms -> ~21.6 ms (-4 %).
- **Target, revised from measurement**: every decode row ~3-4 % under the graph measured in the same session
  (C=128 ~19.4, C=1536 ~19.9, C=8192 ~21.6 ms); the floor itself (bytes / 111.5 GB/s) is 19.4 / 19.8 / 21.8 ms, so
  this is >= 98 % of it. The bigger gains the K0 plan hoped for (chain bubble 68 %, stream shape 93-96 %) were measured
  on Macs; the A20 does not have them.


### K3 design (2026-12-13, from lokinfer's iPhone decode kernels)

What today's graph runs per decode step on the iPhone (models/llama3/runtime_options.json "iphone-gpu"):

| graph op | kernel | unit of work = one 256-thread threadgroup (8 simdgroups) |
|---|---|---|
| rmsnorm + QKV (`f16.rms_gemv_fused = 2`) | `lk_f16o_rmsi_gemv_ks<8, 1>` | one of 3072 output rows; norm folded in (each threadgroup re-reads x, sum of squares in the same pass) |
| attention + RoPE + KV write | `lk_f16o_attn_decode_qkr<G, false, 64, TR>` (+ `lk_f16o_attn_combine` when splits > 1) | one (q-head group G, key split); TR (transpose-reduce loop) from 1024 keys; split count from `f16.attn_keys_per_split` |
| O + residual, down + residual (`f16.gemv_nk = ks8x1`) | `lk_f16o_gemv_ks<8, 1>` | one of 2048 output rows |
| rmsnorm + gate/up + SwiGLU | `lk_f16o_rmsi_gemv_ks<8, 1, SWIGLU>` | one of 8192 output rows (reads its gate and up rows) |
| final rmsnorm, certified head | `rmsnorm_f16_gpu`, `lm_head_argmax_cert_opt` (screen / select / rescore / argmax) | unchanged in v0 (below) |

Every unit reduces in a fixed order (simd_sum, then the 8 simdgroup partials in index order), so a task that runs
the same body on the same inputs gives the same bits. Decisions:

1. **Task = one 256-thread unit of today's kernels**, persistent threadgroups of 256 threads (grid from
   `recommendedPersistentThreadgroupsPerGrid(256)`, ~84 expected; K4 also tries 1024-thread groups holding 4 units).
   Bodies are copied from lokinfer's own kernels into `megakernels/llama3_1b/bodies.h` (each with its source
   kernel's name); a test checks every body bit for bit against the graph kernel on the same inputs, so any drift fails.
2. **v0 stops before the head**: the megakernel op returns the final normalized row f16[1, 2048] and the graph keeps
   `lm_head_argmax_cert_opt` (4 dispatches, ~2.0 ms; its remaining loss vs the floor is ~0.14 ms). The head moves
   inside in a later version (lever 6). The op: `llama3_1b_layers_mk_gpu(ids i64[1], pos i64[1], kv f16[16, 2, P, 512]
   (inout), embed, per-layer weights...) -> f16[1, 2048]`. **Done in K6 v12 (default):** `llama3_1b_step_mk_gpu(...,
   codes, scales, norms) -> i64[1]` runs the certified head as the dispatch's last phases (megakernels/llama3_1b/
   head.h: per-group final norm in threadgroup memory, screen -> select -> rescore -> argmax, 3 grid barriers), the
   graph's token bit for bit, -0.1 ms per step.
3. **Phases per layer** (v0: a full grid barrier between phases): QKV rows -> attention units (+ combine units when
   splits > 1) -> O rows (+ residual) -> gate/up rows -> down rows (+ residual). Embedding row before layer 0, final
   norm after layer 15. Residual stream, qkv, attention output and the FFN activation live in a device scratch
   (`coherent(device)`).
4. **Static schedule** (Python, `python/lokinfer/megakernels/llama3_1b_schedule.py`): for a context bucket, the list of phases and
   their unit counts (split count and TR from the same rules as the graph); units go round robin over threadgroups.
   The kernel computes its own unit index ranges from small per-phase descriptors (no per-task instruction stream in
   v0). **Validator**: every output element of every phase written exactly once; every read after its producer's
   barrier; barrier targets consistent with the phase count; KV row `pos` written before any read. Fault injection
   tests (drop a unit, duplicate a unit, move a read before its barrier, wrong split count) must all be rejected.
5. **Per-task tests** (pytest `megakernels`, phone + Mac 1-group): a debug op runs ONE phase of the megakernel on given
   inputs and returns its output; compared bit for bit with the graph kernel on the same inputs at the plan's shapes
   (QKV / O / gate-up / down rows, attention at C = 128 / 1024 / 1536 / 4096 / 8320 incl. TR and multi-split).
6. Validator rules taken from the research pass (agent read of the public megakernels' source, 2026-12-13): the
   all-join rule and read-after-write ancestry of the most complete public validator, plus exactly-once coverage, which
   none of them checks; tested by hand-made mutations (drop / duplicate a unit, wrong split count, a phase merged
   without its barrier, uneven barrier counts, the KV row not written, a unit outside the grid).
### K1 results (2026-12-13)

- Build: `-DLOKINFER_BUILD_MEGAKERNELS=ON` (default OFF; the default build has no megakernel target: build.ninja has 0
  matches). Python dev build: `cmake -DLOKINFER_BUILD_MEGAKERNELS=ON build/py-<tag>` once (the cache keeps it); iPhone:
  `LOKINFER_BUILD_MEGAKERNELS=ON scripts/ios_deploy.sh` once (same). Tests: `pytest tests/megakernels
  --run-megakernels [--device=iphone]`; without the flag they skip.
- iPhone (A20 Pro): `recommendedPersistentThreadgroupsPerGrid` = **21** at 1024 threads for the smoke pipeline (3 per
  core; the 2026-11-30 probe's register-heavier GEMV kernel got 7), so the grid size depends on each pipeline's
  registers: K2 measures it for the real kernel. 200 runs x 128 grid barriers (25,600 barriers): 0 slot-sum
  mismatches, 0 timeouts; Catch2 on LokiHost 99 cases / 739,776 assertions pass.
- Mac M2 Max (Apple8): recommended = 0. 2 x 1024-thread groups stalled a barrier (37 s at a 2^28-poll bound): the
  second group was never scheduled until the first left (no co-residency, as documented for Apple8). Fallback = 1
  group: correct on the Mac (functional tests only), no performance meaning.
- Result-entry names (results.html, e2e.html): "Llama-3.2-1B-Instruct f16 MegaKernel" (decode only, iPhone GPU).
