# Megakernels: prior art (NVIDIA / AMD side)

Who built decode megakernels, how, with what result, and every trick they used mapped to Apple GPUs. Apple-side
attempts (mpk-apple, lithos-metal, scratchy, ...) and the Metal facts are in [apple-gpus.md](apple-gpus.md). Concepts:
[megakernels-explained.md](megakernels-explained.md). Research notes behind this doc were taken from each project's
public paper / blog / repo (sources at the end); numbers are the projects' own unless marked **[inf]** (our inference).

## 1. Projects at a glance

| project | target | design | headline result (batch 1 unless noted) |
|---|---|---|---|
| **Hazy Research "No Bubbles"** (Stanford, 2025) + ThunderKittens | Llama-3.2-1B bf16, H100 / B200 | hand-written; per-SM static instruction queues run by an interpreter; 20 warps per SM with roles (16 consumers, loader, storer, launcher, controller); 13 x 16 KiB shared-memory pages; cross-SM int32 counters, zeroed per launch | H100 ~1,010 forward passes / s (74-78 % of HBM bandwidth), 2.1x vLLM, 1.46x SGLang; B200 ~1,495 / s (< 680 us). Later: tensor-parallel Llama-70B megakernel, +22 % throughput over SGLang |
| **MPK** (Mirage Persistent Kernel, CMU; OSDI '26, arXiv 2512.22219) | Qwen3 0.6B-30B MoE, Llama-1B, A100 / H100 / B200 | compiler: Python builder -> task graph -> generated CUDA; worker SMs + scheduler SMs with event counters; tasks per op tile | 1.0-1.7x over the best of SGLang / vLLM; Llama-1B 1.3-1.5x (bs 1); Qwen3-8B A100 14.5 -> 12.5 ms / token (10 ms floor). Code keeps a barrier before every GEMM and no cross-task prefetch, so most of its gain is launch / CPU removal **[inf, from the notes]** |
| **Cohere megakernel** (North Mini Code MoE, 3.3B active; blog Sep 2026, repo cohere-ai/cohere-megakernel) | H100, bs 1-8, serving | hand-written, ThunderKittens tiles; static waves of tasks, round-robin cursor carried across layers; claimers for attention / experts; dropped shared-memory paging ("steady source of bugs") | bs 1 292 tok/s vs vLLM 185 (1.58x), 62 % of speed of light (vLLM 39 %). Ablation: attention-first (kernel-per-op) task order -19 % at bs 1 |
| **ForgeMegakernel** (arXiv 2609.12379) | agent-written megakernels, 13 model / batch cells, H100 | an agent writes the kernel inside a fixed harness: instruction stream, counters, buffer pool; gated by correctness tests | kernel-level 50.5-85.9 % MBU, 1.10-1.61x SGLang; Llama-1B 74.0 % MBU (the hand-written Hazy kernel: 74.6 %) = 1.37x SGLang, 1.84x llama.cpp. Gives the byte model and the boundary-cost model (4.63 us per GEMV launch) |
| **"One Megakernel is Not Enough: Predicting Where to Cut"** (arXiv 2610.35336) | TTS + LLM pipelines, H100 | a planner deciding how many megakernels and where to cut | 13 / 13 correct picks; separate prefill and decode megakernels beat a combined one (register spills, ~15 %) |
| **AutoMegaKernel / AMK** (arXiv 2606.09682, public code) | small Llama-shaped models, many NVIDIA cards | generator + autotuner; static validator for schedules (0 false accepts on 6,091 unsafe schedules); reference VM | sync-bound (7-18 % of bandwidth on 1B shapes); int8 W8A16 megakernel 1.18-1.33x over cuBLAS bf16 on an L4. Lessons: coalesced 16-byte loads 2.36x; per-tile cross-SM sync is "the structural binder" |
| **The MegaKernel Zoo** (Xingyu Dang, Nov 2026, repo dangxingyu/megakernel-zoo) | one agent-written engine per checkpoint per GPU (Qwen3 8B-32B, gpt-oss, MoE), H100 / B200 | one persistent launch per step, op table walked by every block (no per-SM streams), dataflow counters + split barrier, fixed-order reductions (bitwise A/B acceptance), dense weights streamed straight to registers | track A (same precision) 1.13-1.77x the fastest general engine at batch 1; dense GEMMs reach the byte floor in the median block; the loss is a ~5-7 us fixed tax per op |
| **TileRT** (DeepSeek-V3.2) | multi-GPU decode | prefill by vLLM, KV shipped and injected into the megakernel's cache | no tests in the public repo |

## 2. Converging design (all five dense-decode projects)

1. One persistent block per SM (or the co-resident maximum), one launch per step.
2. A static task list built on the host once per model / device (per context bucket at most), reused every token;
   position and KV length read at run time.
3. Cross-SM dependency counters in global memory instead of kernel boundaries; monotonic (layer and op in the index,
   or epoch-tagged), zeroed once per launch.
4. Weight loads issued **before** the dependency wait (Hazy: "the most important scheduling idea in the kernel"; the
   Zoo's "split barrier": -120..-180 us per step).
5. Tiny ops fused: RMSNorm recomputed by every consumer (or sum of squares published by producers), RoPE + KV append
   in the QKV epilogue, SiLU x up with interleaved gate / up rows, residual add in the O / down epilogues, argmax in
   the LM head with integer keys.
6. Fine-grained edges where the data allows (per KV head between QKV and attention: 8 counters per layer for
   Llama-1B; per chunk between gate / up and down), a full "all producers done" counter between consecutive GEMVs.

## 3. Task split examples (Llama-3.2-1B)

- **Hazy (H100, 132 SMs)**: matvec block = 16 output rows x 2048 inputs = 64 KiB = 4 shared-memory pages; per layer
  QKV 132 + attention 8 (one per KV head) + O 128 + up / gate 132 + down 132 = 532 instructions, + LM head 132:
  8,644 instructions per step, ~4 per SM per layer. Attention: partial (per KV head, split over the KV length) +
  reduction instructions. 3 pipeline stages x 4 pages = 192 KiB of weights in flight per SM.
- **MPK (B200, 128 workers)**: ~35 tasks per op, 1,870 events for Qwen3-1.7B; LM head split into 128 tasks (the
  "pipelining" ablation is really this task count).
- **Zoo**: contiguous row ranges with equal bytes per block for dense GEMVs, attention per KV head with split-KV at long
  context, LM head over all SMs with argmax fused.

## 4. Results that matter for us

- Llama-1B megakernels reach **74-78 % of HBM bandwidth** on H100 (Hazy 74.6-78 %, Forge 74.0 %); the remaining 22 %
  is the dependency chain: Hazy's B200 600 us step = 250 us handoffs + 200 us compute + 30 us weight wait + 40 us warp
  sync + 80 us setup.
- Gains shrink with model size (MPK: 1.1-1.7x below 2B parameters, 1.0-1.5x at 8B, 1.0-1.2x MoE) and with step length:
  "host round trip / launch gaps matter once a step is under ~1.5 ms" (Zoo).
- Where the gain comes from (Forge's breakdown on H100): launch ramp / drain 301-653 us per token (4.63 us x 65-141 GEMV
  launches), small near-zero-byte kernels 17-21 % of the step, dependency waits; intermediate traffic only 0.8-43 us.
- Best practical stream ceiling is 88-92 % of nominal bandwidth (Zoo; measured copy peaks: H100 3,089 of 3,350 GB/s,
  B200 7.3-7.6 of 8 TB/s): always quote MBU against a **measured** peak.

## 5. Tricks table, mapped to Apple GPUs

Keys: H = Hazy, M = MPK, C = Cohere, F = Forge, X = Where to Cut, A = AMK, Z = Zoo. Apple column = **[inf]** unless a
measurement is cited; Apple constraints: few GPU cores, unified LPDDR, no TMA / async bulk copy / L2 prefetch hint /
cluster shared memory, 32 KiB threadgroup memory, 32-lane simdgroups, device atomics, forward progress for persistent
threadgroups only on Apple11 ([apple-gpus.md](apple-gpus.md)).

| # | trick | who | measured gain | needs | on Apple / Metal |
|---|---|---|---|---|---|
| 1 | one persistent launch per step | H M C F A Z | Z: -12.2 % (Qwen3-8B); F: removes 4.63 us x 65-141 launches | co-residency | yes: one dispatch, threadgroups = measured co-resident count (Apple11 `recommendedPersistentThreadgroupsPerGrid`) |
| 2 | token loop on the GPU (argmax + embed) | M Z | Z: -1.1 % | none | ~0 at 20 ms steps; keep a single-step mode |
| 3 | static per-core task list / interpreter | H C F A | F: without it 26.5 vs 35.7 % MBU | none | yes: per-threadgroup queue or a shared op table; `switch` on a uniform opcode |
| 4 | small descriptors read in place, never copied to the stack | H C Z | Z: empty op 5.2 -> 0.8 us | registers | yes: read fields from a constant / device buffer |
| 5 | counters instead of grid barriers | all | F: 29.6 vs 35.7 % MBU; Z -4.3 % | atomics + ordering | yes: device `atomic_uint`, fences with `mem_device` / `thread_scope_device`; ordering to verify on the device |
| 6 | fine-grained edges (per KV head, per chunk) | H M C Z | C: kernel-per-op order -19 % | atomics | yes: 8 KV heads per layer = 8 counters |
| 7 | full counter barrier between consecutive GEMVs | M Z | Z: 1.17-1.25 us per barrier on B200 | atomics | yes; its cost on the A20 must be measured |
| 8 | monotonic / epoch-tagged counters | M Z | avoids reset races | atomics | yes (32-bit, zeroed per command buffer) |
| 9 | weight loads before the wait (split barrier) | H C Z | H: exposed weight wait 30 of 600 us; Z -120..-180 us | async copy or L2 prefetch | the key lever: issue the next task's first weight loads into registers before polling; bounded by registers |
| 10 | cross-op prefetch by idle blocks | Z C | Z: -0.2 ms per step (27B); C: QKV prefetches 31 % of its weights before the layer counter | L2 prefetch, TMA | partial: no prefetch instruction; a plain load into registers or threadgroup memory only helps the loading threadgroup; a "touch" load may pull lines into the SLC **[inf, to measure]** |
| 11 | round-robin cursor carried across layers | C H | unattributed | none | yes (host side) |
| 12 | paged shared memory | H (F pool) | F: 34.0 vs 35.7 % without pool; C dropped it; Z: dead end | 227 KB smem + TMA | no: 32 KiB threadgroup memory, no async copy; stream weights into registers |
| 13 | warp specialization | H C | H: boundary gap 3.4 vs 10.2 us | setmaxnreg, mbarrier, TMA | weak fit: uniform load-and-compute simdgroups (Zoo dense style) |
| 14 | RMSNorm recomputed in each consumer | H Z | Z: 6.14 -> 5.95 ms | none | yes (2048 MACs per tile; lokinfer's rms_gemv already does it) |
| 15 | RoPE + KV append in the QKV epilogue | H C Z | not isolated | shuffles | yes (lokinfer already fuses RoPE + KV write into decode attention's prologue) |
| 16 | SiLU x up with interleaved gate / up rows | H M C Z | not isolated | none | yes (lokinfer's fused gate / up SwiGLU) |
| 17 | residual add in the O / down epilogue, single writer | H C Z | — | none | yes (lokinfer gemm_add) |
| 18 | split-K only where it doubles as a dependency edge | C | — | reduce-add | yes, with a partials buffer + fixed-order sum |
| 19 | attention per KV head, stream old KV before waiting for the new K / V | H C Z | — | none | yes: 8 tasks per layer, the cached KV prefix does not depend on this step |
| 20 | split-KV + LSE combine at long context | C Z A | A: regressed at short context | none | yes, by context bucket |
| 21 | thin output tiles for memory-level parallelism | A Z | A: 1.22x | many SMs | re-tune: with few cores, bytes in flight per core matter more than tile count |
| 22 | coalesced 16-byte loads, pre-permuted weights | A Z | A: 2.36x | vector loads | yes: half8 per lane, weights stored in the order the kernel reads them |
| 23 | CUDA cores vs tensor cores for GEMV | H C Z | H: CUDA cores better on H100 | mma | measure SIMD FMA + simd_sum vs simdgroup_matrix at batch 1 |
| 24 | independent accumulators | C Z | — | — | yes |
| 25 | fixed-order reductions (bitwise reproducible) | Z | enables bitwise A/B acceptance | — | yes: per-simdgroup partials, fixed-order sums, no float atomics |
| 26 | integer-key argmax | Z | 1.7 vs 9.3 us | 64-bit max | yes: packed keys, ties -> lowest index |
| 27 | LM head over all cores, argmax fused | H M C Z | Z: head 214 us per step | — | yes: 21 % of the 1B's bytes must stream with no tail |
| 28 | certified low-bit LM-head screen + exact rescore | Z | head 165 -> 106 us, -4-5 % | int8 mma | lokinfer already has it (6-bit screen, exact rescore, same token) |
| 29 | cache hints (evict-first weights) | H C Z | Z: -1.0 to -4.8 % | PTX cache operators | no MSL equivalent known |
| 30 | small shared-memory reservation (L1 / smem split) | Z | -2.2 to -11.4 % | unified L1 / smem | analog: threadgroup memory and registers share on-chip storage; minimize both, measure |
| 31 | no integer division on the handoff path | Z | -3.8 %, 1.5-2.2 us per handoff | — | yes: host-precomputed strides |
| 32 | shape / bucket specialization, separate compiles | Z C F X | Z: register-allocation variance of 100s of us | compiler | yes: function constants per context bucket |
| 33 | schedules per context bucket | C F | F: 79.6-83.7 vs 72.8-74.1 % MBU | — | yes |
| 34 | bounded spin + abort flag + watchdog | A H C Z | backoff costs up to 4 us | nanosleep | bounded spin with an iteration cap, abort flag, error code (debug builds) |
| 35 | global work queue / claimers | H C | H: +14.2 % only at huge batch | atomics | not needed for dense batch-1 Llama |
| 36 | lossless 12-bit weights | Z | -9 to -15 % | ALU | out of scope (plain f16 entry) |
| 37 | separate prefill path, decode megakernel reads the same KV | H M C F X | X: separate beats combined | — | yes: lokinfer's prefill writes the KV buffer the megakernel reads |

## 6. What did not pay (so we do not retry it blindly)

- Dynamic load balancing / work stealing for dense batch-1 decode (Zoo, Hazy).
- Deeper prefetch, prefetch warps, deeper TMA rings; TMA ring + grid barriers streamed slower (6.3-7.0 TB/s) than plain
  loads (7.6 TB/s) because the producer ran ahead (Zoo).
- Shared-memory paging (Cohere, Zoo); cp.async rings on an int8 megakernel (AMK, 0.82-0.87x).
- A naive agent kernel with 225 grid-wide barriers per step through one counter was slower than SGLang (Forge).
- Split-KV at short context (AMK).

## Sources

- Hazy Research, "Look Ma, No Bubbles! Designing a Low-Latency Megakernel for Llama-1B" (blog, 2025-05-27) and the
  tensor-parallel Llama-70B follow-up (2025-09-28); code: github.com/HazyResearch/Megakernels, ThunderKittens
  (github.com/HazyResearch/ThunderKittens).
- Mirage Persistent Kernel: arXiv 2512.22219 (OSDI '26); github.com/mirage-project/mirage (branch mpk).
- Cohere, "Inside the megakernel serving engine for North Mini Code" (blog, Sep 2026); github.com/cohere-ai/cohere-megakernel.
- ForgeMegakernel: arXiv 2609.12379.
- "One Megakernel is Not Enough: Predicting Where to Cut": arXiv 2610.35336.
- AutoMegaKernel (AMK): arXiv 2606.09682.
- Xingyu Dang, "A Megakernel per Model" (The MegaKernel Zoo, 2026-11-18); github.com/dangxingyu/megakernel-zoo.
- TileRT: its public repo (prefill / decode disaggregation code).
