> **Measured 2026-11-30 02:05 on the device (every statement below now uses this result):** the iPhone 18 Pro Max (iPhone19,3)
> reports `Apple A20 Pro GPU`, `supportsFamily(MTLGPUFamilyApple1..Apple11)` all true (probed upward to Apple20 through
> LokiHost's HELLO info, which now carries `gpu_name` / `gpu_apple_families` / `gpu_metal4`), Metal 4 true. **The A20 Pro
> is Apple11.** The M2 Max control reports Apple1..Apple8 with the same probe.

## On-device results (A20 Pro, 2026-11-30 02:20): persistent kernels compile and run, no crash

Probe: bench/kernels/persistent_probe.mm (MSL 4.1 compiled at run time), launched in LokiHost with `--run-probe`
(on demand only; `devicectl device process launch ... -- --run-probe`); Mac control: the same file built as a CLI.

| check | iPhone 18 Pro Max (A20 Pro, Apple11) | Mac M2 Max (Apple8) control |
|---|---|---|
| `[[persistent]] forward_progress_usage(simdgroup_parallel)` kernels with spin barriers: pipeline builds | yes | yes (but no progress guarantee) |
| the same with `atomic_wait_explicit_simdgroup` / `atomic_notify_all_simdgroup`: pipeline builds | **yes** | **no**: "Encountered unlowered function call to air.atomic.global.notify.all.simdgroup.i32. Verify device or GPU architecture supports this feature" |
| resolved forwardProgressUsage | 2 (SIMD-group parallel) | 2 for the spin kernels |
| `optimizeForPersistentKernel = YES` + `recommendedPersistentThreadgroupsPerGrid` (32 / 128 / 256 / 1024 threads) | 238 / 56 / 28 / 7 | 0 / 0 / 0 |
| real runs: one persistent grid (7 threadgroups) through 100 dependent ops (32 at Llama-1B shapes) with a cross-threadgroup barrier between ops (atomic_wait or spin, +/- next-op prefetch), 100 runs per variant | **0 mismatches, 0 timeouts, 0 GPU errors: no crash, no hang** | not run with atomic_wait (does not build) |

Conclusion: on the user's iPhone the persistent-kernel feature set works end to end (compile, pipeline build, correct
multi-threadgroup execution with in-kernel barriers). Performance analysis deliberately not done yet (user, 2026-11-30).


# Megakernels for lokinfer's decode on Apple GPUs (Mac M-series, iPhone A-series)

Research only (2026-11-30). Nothing was built, run or benchmarked. No lokinfer lock was taken and no git command was run.
lokinfer numbers are quoted from lokinfer's `docs/` (file named next to each one). Every other number comes from
the published source listed in §9.

Provenance labels: **[lk]** measured by lokinfer; **[ext]** measured and published by someone else; **[doc]** Apple or NVIDIA
documentation, or the Metal SDK headers on this Mac (MacOSX27.2.sdk, Metal toolchain 32023); **[inf]** my inference, which
loses to any measurement.

---

## 0. TL;DR

1. **No mechanism transfers whole.** Metal can express a persistent kernel: device-scope atomics, MSL 4.1
   acquire/release, `coherent(device)` buffers, and spin loops all exist. What Metal lacks on lokinfer's two devices is the
   thing NVIDIA megakernels depend on: a **guarantee that the threadgroups of one dispatch are co-resident and keep making
   progress**. Apple added this in the 27 SDK (`forwardProgressUsage`, `optimizeForPersistentKernel`,
   `recommendedPersistentThreadgroupsPerGrid`, MSL `[[persistent]]`, `atomic_wait_explicit_simdgroup`). The Metal Feature
   Set Tables (2026-10-23) list "Compute shader forward progress guarantees" for **Apple11 only**, and Apple11 = M6-series
   in that table [doc].
   - The M2 Max is Apple8, so it has no guarantee.
   - The A20 Pro (iPhone 18 Pro Max) is **not in the table**. The A19 is listed as Apple10. Whether the A20 is Apple11 is
     unknown until probed. lokinfer never ran the `supportsFamily(Apple11)` probe (E6 in research-runtime-replay-concurrency.md
     is still open).
   - On a base M5 (Apple10), `recommendedPersistentThreadgroupsPerGrid` returns 0, and any pipeline using `atomic_wait` fails
     to build [ext, scratchy #118].
2. **Every published Metal megakernel attempt says the same thing: in-kernel barriers are no cheaper than dispatch
   boundaries on Apple GPUs.**
   - mpk-apple (Zhihao Jia's Apple MPK port, probes on M3 Pro / M5 Pro): dispatch boundary 1.4-2.7 µs; in-kernel barrier
     2.0-2.6 µs (static slices), 3.1-3.9 µs (spec-compliant fenced), 4.7-6.1 µs (work stealing). Its conclusion: "no
     in-kernel barrier we could build is meaningfully cheaper than a dispatch boundary". It rejected a persistent kernel for
     a pre-encoded ICB chain of ~330 fused dispatches [ext].
   - lithos-metal (M5 Max): "in-kernel global barriers were no cheaper than dispatch boundaries", so it fuses per mixer, not
     per model [ext].
   - abhishek.it (M5 Max, 27B): a persistent FFN→GDN megakernel came out **2.7 % slower** than the optimized separate
     kernels [ext].
   - scratchy #150: a grid-barrier megakernel **hung on an M1 Max** (threadgroups started 100+ ms late, and macOS killed
     the process). On a base M5 it gave **wrong logits with no error** under other GPU load. Its safe "segmented" variant
     was −2..−6 % on a base M5 but **+10..+18 % slower on an M1 Max** [ext].
3. **For lokinfer the gain is bounded by its measured dependent-dispatch "drain + ramp" cost**, and that is small where it
   matters:
   - **iPhone Llama 3.2 1B f16 decode** (19.6 ms TPOT, 2.47 GB read per token, ~126 GB/s against a probed 112 GB/s): already
     at the bandwidth floor. Loop levers measured 0 % [lk]. Ceiling **≤ ~2-3 %** [inf]. Not worth it.
   - **iPhone Qwen3-ASR decode**: 96 % of speed of light [lk]. Not worth it.
   - **Mac decode** (M2 Max): ~5-7 µs per dependent dispatch, of which the bare GEMV's serial fixed cost is 4.1 µs [lk I4.35].
     That is ~13 % of the Qwen3-ASR decode step (~200 dispatches, 9.3 ms), ~5-7 % of the 1B step (~100 dispatches,
     ~9.5 ms), and **~20-30 % of the GPT-2 f32 decode step** (86 dispatches, 2.0 ms against a ~1.37 ms bandwidth floor).
     But a megakernel recovers only the part that an in-kernel barrier does *not* re-pay (point 2). On Apple8 it also runs
     without any correctness guarantee.
4. **Verdict:**
   - **Don't build a megakernel**, on either device or for any model class.
   - Spend ~1 h on two things that settle it for good:
     - a capability probe (Apple11 on the A20?);
     - one microbenchmark on the only lever prior art hasn't measured: issuing the *next* op's weight loads into registers
       *before* a device-atomic barrier (an emulation of NVIDIA's programmatic dependent launch, PDL).
   - Reopen only if:
     - the A20 reports Apple11 and `recommendedPersistentThreadgroupsPerGrid > 0`, **and**
     - the microbench cuts the per-op fixed cost by ≥ 2 µs with zero timeouts under load.
   - Even then, the target is small fused segments (2-4 ops), not a whole forward pass, and it pays mainly for GPT-2-class
     tiny models. §7 gives the experiment.

---

## 1. What megakernels are and why they win on NVIDIA

A megakernel is one long-lived ("persistent") kernel, launched with about one thread block per SM. It runs a whole forward
pass (or a whole layer) as a sequence of "instructions" or tasks. Dependencies are enforced by counters or flags in global
memory instead of kernel boundaries.

**Where the gain comes from at batch 1** (Hazy Research "No Bubbles", Llama-1B; Cohere; MPK):
1. **Launch / teardown cost.** H100 dummy kernel: ~2.1 µs per stream launch, ~1.3 µs with CUDA graphs. A Llama-1B forward
   pass is ~100 kernels (~7 per layer × 16). Hazy estimates ~5 µs of stall per kernel, which caps H100 at ~770 forward
   passes/s against a ~1,350/s bandwidth limit [ext].
2. **Tail effects / wave quantization.** Example: 512 blocks on 148 SMs leave 80 SMs idle at the end [ext].
3. **Load latency at kernel start, i.e. memory-pipeline ramp.** The megakernel starts loading the next instruction's
   weights while the current one finishes or stores. This is the real win: weights don't depend on activations [ext].
4. **Fine-grained dependencies.** For example, Hazy splits the down-projection into 4 chunks, each with its own counter, so
   it can start before the whole gate|up is done.

**Results:**
| Work | Gain |
|---|---|
| Hazy Llama-1B | < 1 ms per forward on H100 (78 % of bandwidth vs ≤ 50 % for baselines; 1.5× SGLang, 2.5× vLLM); B200 < 680 µs (≥ 3.5× vLLM). Of the 600 µs B200 breakdown, 250 µs are still activation store / consistency wait / load, and 40 µs are cross-warp sync |
| Hazy TP Llama-70B (Sep 2025) | > 22 % throughput over SGLang |
| Mirage MPK (OSDI'26) | 1.0-1.7× over SGLang / vLLM at batch 1. Qwen3-8B on A100: 14.5 → 12.5 ms per token. Largest gains on small models and new GPUs |
| Cohere (North Mini Code, 3.3B active, H100) | batch 1: 292 tok/s (62 % of SoL) vs vLLM 185 (1.58×) |
| AMK (2606.09682) | int8 megakernel up to 1.33× over CUDA-graphed cuBLAS on an L4 |

**The NVIDIA features they rely on:**
- **Co-residency + forward progress.** One block per SM (MPK: "fixed at kernel-launch time and matches the GPU's physical
  SM count"), plus CUDA's guarantee that a started block keeps running, and cooperative launch (`cudaLaunchCooperativeKernel`
  fails if the grid can't be co-resident, which makes `grid.sync()` legal).
- **Global-memory atomics with acquire/release semantics at GPU scope.**
- **TMA / cp.async / mbarrier**: asynchronous global→shared copies that let a block prefetch the next weights while
  computing. Shared memory is paged: Hazy uses 13 × 16 KiB pages, MPK 32 KB pages.
- **Warp specialization**: loader, compute and storer warps, plus scheduler warps in MPK.
- **Tensor cores driven from inside the persistent kernel** (wgmma).
- **The NVIDIA kernel-launch alternatives are themselves strong**: CUDA graphs lower GPU-side launch cost, and PDL lets the
  next kernel start its prologue / weight loads during the previous kernel's tail. Megakernels beat even that.

---

## 2. Prior art on Apple / Metal (everything found)

| Project | What | Sync mechanism | Result | Lesson |
|---|---|---|---|---|
| **scratchy #150** (closed, not merged) | Whole-token megakernel with grid barriers (M1 Max, base M5). Later "segmented": generated kernels with no cross-threadgroup waits | Grid barrier via device atomics; ticket check-in; tested MSL 4.1 `[[persistent]]` / `atomic_wait` | M1 Max: threadgroups started 100+ ms late, hang, process killed. Base M5 under foreign GPU load: **wrong logits, no error**. Segmented: Llama-3.2-3B 15.90 → 15.09 ms (−5 %) on base M5; on M1 Max Llama-1B **−10 % tok/s**, Gemma-4 **−18 %**. First grid barrier had only 30-31 of 32 threadgroups checked in; some started 1.6-2.3 M polls late | Grid barriers on pre-Apple11 hardware hang or silently corrupt |
| **scratchy #118** (base M5, Apple10, macOS 27) | Metal 4.1 feature probe | — | `recommendedPersistentThreadgroupsPerGrid` = 0 in all 12 descriptor combinations; `atomic_wait_explicit_simdgroup` → "SIMDGroupParallelForwardProgress feature is used in an unsupported shader stage and/or device"; spin grid barrier 1.9-5 µs per phase, "risks deadlock"; MTL4 dispatch 1.66 µs, 3.5 µs with a dispatch→dispatch barrier; relaxed `threadgroup_barrier` 1.76× cheaper; `contentionRelief` no effect. Verdict: "~0.5 ms saved per decode step, which only matters for tiny models"; "Not worth it on the base M5" | The 27-SDK persistent APIs are dead on Apple10 |
| **mpk-apple** (jiazhihao; M3 Pro, M5 Pro; target M5 Max) | MPK re-derived for Apple: "a pre-encoded, self-advancing chain of bounded whole-GPU dispatches … **not** one never-returning kernel" (~330 fused dispatches in one ICB, GPU-resident `StepState`) | Dispatch boundaries + ICB replay | Probes: dispatch boundary 1.6-2.7 µs (M3 Pro), 1.38-1.40 (M5 Pro); in-kernel static-slice barrier 2.1-2.6 / 1.97-2.47; fenced 3.1-3.9; steal 4.7-6.1 / 4.25-4.78; global claim cursor 87-90 µs. With ~30 µs ops, every variant is 92-96.5 µs per op (M3 Pro). Same-SIMD-group handoff deadlocks; cross-SIMD-group handoff 142-230 ns. 1,536 co-resident SIMD-groups see each other, most of 2,048 time out. A running dispatch is never preempted on Apple9 and only unreliably on Apple10 (second-queue work waited 1.2-1.4 s behind one long dispatch). GPU cost per dispatch 1.3-1.8 µs; ICB replay CPU 0.01-0.02 ms for 1,240 dispatches | "Co-residency is a performance property, not a correctness requirement"; "Rely on none of it" |
| **lithos-metal** (M5 Max, Qwen3.8-27B) | Layer-wise megakernels: one per GDN / attention mixer, MLP separate; persistent threadgroup workers with atomic task queues | Device fences + "bounded barriers" | ~1.8-2× MLX / Ollama at short context (vendor claim, partly "projected"). "In-kernel global barriers were no cheaper than dispatch boundaries" (M3 Pro, M5 Pro) | Gains come from fusion / packing, not from removing launches |
| **abhishek.it** (M5 Max, 27B) | Persistent FFN→GDN megakernel | Queues, completion flags, tickets | Separate kernels 407.6 µs vs persistent 428.0 µs; final megakernel **2.7 % slower** than optimized separate kernels; inter-kernel gaps only 7.7 µs of a 521 µs window (1.5 %); 24 / 160 workers idle ~205 µs on tickets; threadgroup staging of weights +20.7 µs per projection | Sync, work distribution and in-kernel norms ate the savings |
| **vamsi-aribandi/metal-megakernel** (M4) | Toy: one persistent kernel trains and generates a tiny LM | Uses "an undocumented Metal compiler feature" for CPU↔GPU communication | Demo, no perf comparison | Not an inference reference |
| **btb #27, cubecl #1962, tinygrad, fak** | "Megakernel" in the ICB-replay sense: one ICB per step | Dispatch boundaries | Mostly CPU-side wins (Python hosts); cubecl found the driver slows an unchanged ICB (10 → 23 ms over 20 replays) and fixed it with a private copy per replay | Already covered in lokinfer research-runtime-replay-concurrency.md |
| **BaseRT** (M4 Pro) | Fused kernels + low-overhead dispatch, not a megakernel | — | Qwen3-0.6B Q4 1.56× llama.cpp, 1.35× MLX; Llama-3.2-1B Q4 1.28× / 1.15×; Q8 1.14× / 1.15× | Small-model wins come from fusion and a lean host path |
| **arXiv 2610.31479** (MacPaw; M2 Pro / M3 Ultra / M4 Pro) | Which CUDA optimizations transfer to Apple | — | "public Metal lacks asynchronous copy, and batch-one decode makes several serving-oriented mechanisms inapplicable"; transferable parts ≤ 1.20× decode | Consistent with the above |
| **ThunderMittens** (Hazy, Nov 2024, M2 Pro) | ThunderKittens tile abstractions ported to MSL (8×8 tiles) | — | GEMM ~+9 %, attention ±15 % of MLX | No megakernel / persistent work on Metal by Hazy |
| **MLX, llama.cpp Metal, PyTorch MPS** | No persistent / megakernel decode path found (searched issues and discussions) | — | — | — |
| **Decoupled look-back scans on Apple** (Gridwise, Vello, forums 672532, Decoupled Fallback paper) | Single-pass scans that spin on a predecessor | Spin-wait across threadgroups | Gridwise: "On Apple hardware … this locks up the entire machine". Apple's forum reply: use a traditional scan. Decoupled Fallback (waiter recomputes the stalled tile) reaches near-memcpy speed on M1 Max / M3 | Spin-waiting on other threadgroups is unsafe on Apple even with ID claiming. The proven safe pattern is "never wait without a fallback" |

**Summary of prior art:** nobody has shown a whole-forward-pass megakernel beating well-fused dispatches on Apple GPUs.
The serious Apple-specific efforts (mpk-apple, lithos-metal, scratchy) all measured, then retreated to fused dispatch
chains (± ICB). The two that tried a persistent design for real either lost a few % or hung or corrupted results.

---

## 3. Apple GPU feature mapping (NVIDIA feature → Metal)

| NVIDIA megakernel ingredient | Metal / Apple equivalent | Status on M2 Max (Apple8) | Status on iPhone 18 Pro Max (A20 Pro) |
|---|---|---|---|
| Persistent blocks, 1 per SM | Any dispatch can loop. Size the grid to cores × occupancy. `recommendedPersistentThreadgroupsPerGrid…` (27 SDK) gives the size | Grid sizing by hand; no API answer (returns 0 on Apple10, so probably 0 here) [ext/inf] | **Unknown: probe** |
| Co-residency guarantee (cooperative launch) | None documented before the 27 SDK. MSL spec: no statement about threadgroup co-residency. 2021 progress-model paper: "could not find any Metal documentation about allowed number of threadgroups" [doc/ext] | **None** | None, unless Apple11 |
| Forward progress of started blocks | "Compute shader forward progress guarantees": **Apple11 only** (Feature Set Tables 2026-10-23). `MTLForwardProgressUsage {Automatic, Weak, SIMDGroupParallel}` on pipeline descriptors (macOS / iOS 27). `optimizeForPersistentKernel` can't be combined with `Weak` [doc]. MSL guarantees only that **SIMD-groups of one threadgroup** make independent progress relative to each other (absent threadgroup barriers) [doc §4.x] | **None** across threadgroups; intra-threadgroup simdgroup handoffs are fine (scratchy: 142-230 ns) | Unknown. The table lists A19 = Apple10 and has **no A20 row**; lokinfer's "A20 is most likely Apple11" is an inference |
| Grid-wide sync (`grid.sync()`) | None. Must be built from device atomics + spinning | Measured cost ≥ a dispatch boundary (mpk-apple, scratchy, lithos) and deadlock-prone | Same |
| Global-memory atomics with acquire / release | Device-scope atomics (`thread_scope_device` default). **Acquire / release / acq_rel orders are new in MSL 4.1** (Apple7+ per the tables; earlier only relaxed + `seq_cst` fences). **Device memory is threadgroup-coherent by default**: cross-threadgroup visibility needs the `coherent(device)` qualifier (MSL 3.2+ §4.8). Without it, an M1 Pro saw stale reads despite `atomic_thread_fence(mem_device, seq_cst)` (forums 771118) [doc/ext] | Available (macOS 27, Metal 4.1). The cost of `coherent(device)` loads is unmeasured (probably L1 bypass) [inf] | Available |
| Blocking wait instead of spin | MSL 4.1 headers: `atomic_wait_explicit_simdgroup`, `atomic_notify_{one,all}_simdgroup` (`__HAVE_ATOMIC_WAIT_NOTIFY__`), `critical_section(pred, body)` (`__HAVE_CRITICAL_SECTION__`), `yield_simdgroup`. **Not in the MSL 4.1 PDF** (2026-06-04), only in the SDK headers [doc] | Pipeline build fails on Apple10 → assume unsupported on Apple8 [ext/inf] | Unknown |
| TMA / cp.async (async global → shared) | **No public async copy.** `simdgroup_async_copy` is a private AIR intrinsic: slow on M4 (ALU utilization ~61 % vs ~91 % without it, per Philip Turner), reportedly replaced on M4 by workgroup-level builtins absent from the backend. `__asm` declarations were disabled in a macOS Tahoe beta. Only option: ordinary loads into registers / threadgroup memory issued early [ext] | Register prefetch only | Same |
| Shared-memory paging | 32 KB threadgroup memory; dynamic caching (Apple9+) allocates on-chip memory per occupancy | Doable by hand; tiny compared with H100's 227 KB | Same |
| Warp specialization | SIMD-group roles inside a threadgroup (32-wide). Legal: simdgroups progress independently. lokinfer kernels already split roles per simdgroup | Yes | Yes |
| Tensor cores inside the persistent kernel | MPP / TensorOps `matmul2d` and cooperative tensors run inside the shader (no separate engine launch), so they are usable in a persistent kernel. Neural Accelerators: Apple10+ (M5 / A19+) [doc] | No NA (shader fallback); irrelevant for GEMV | Yes (A20 has NA), but decode GEMVs are bandwidth-bound |
| On-GPU scheduler / instruction interpreter | Doable in MSL (`switch` over an instruction stream; MPK-style queues with atomics). GPU-driven dispatch alternative: compute **ICBs**, GPU-encodable (`metal_command_buffer`) and executable over a GPU-chosen range (`executeCommands(buffer:indirectBuffer:)`), plus indirect dispatch by GPU address (MTL4) [doc] | ICB costs ~+1 µs GPU per dependent command (lokinfer P4) [lk] | Same (replay +0.6..+1.3 % on iPhone decode, I4.54) [lk] |
| CUDA graphs (lower GPU launch cost) | ICB replay; **raises** GPU cost on Apple | Measured loss +3-7 % [lk] | +0.6..+4 % [lk] |
| PDL (next kernel's prologue overlaps previous tail) | **No equivalent.** Only concurrent dispatch (no barrier) or serial dispatch (barrier) | lokinfer: "Metal has no equivalent", SLC-prefetch emulation lost +0.6-3.2 % [lk] | Same |
| Preemption / fairness for long kernels | A running dispatch is not preempted on Apple9 and only unreliably on Apple10 (mpk-apple). macOS kills compute that starves the display after ~0.5-1.2 s and any command buffer at ~5 s (3rd-party report). iOS aborts long command buffers (lokinfer: `MTL4CommandQueueErrorDomain` 1, hence the 2e11-FLOP work budget) | A per-token persistent kernel (~10 ms) is short enough; a whole-generation kernel is not | Same |
| Dispatch / launch cost | M2 Max MTL4: 2.05 µs per dependent tiny dispatch, 0.19 µs independent; **4.1 µs fixed cost per dependent bare GEMV** (drain + ramp), ~0 when concurrent [lk]. M3 Pro 1.3-1.8 µs, M5 Pro 1.3-1.6 µs, base M5 0.86-1.41 (MTL4 1.66, 3.5 with barrier), M5 Max 1.75-1.98 µs [ext] | — | iPhone dependent-step cost **never measured** by lokinfer (E3 open) |

**What this table says:** the *language* now has almost everything a megakernel needs: atomics with acquire/release,
device coherence, simdgroup roles, in-shader tensor ops, and wait/notify. The *execution model* guarantee is missing on
Apple8 / Apple10 and possibly on the A20. Async copy, the hardware piece that makes NVIDIA's prefetch-across-dependency
cheap, is missing everywhere.

---

## 4. lokinfer today: how a decode step is encoded, and how much is overhead

### 4.1 Encoding (docs/runtime.md, docs/optimization-diaries/runtime-gpu.md)
- **Direct MTL4 encoding**: one compute encoder, barriers only where the byte-range hazard tracker needs them
  (`VisibilityOptions::None` inside the encoder).
- **Commit strategy**:
  - Mac: early commit 2 + commit growth 4.
  - iPhone: early commit 16 (I4.50). The 2-kernel first segment had left the phone's GPU idle 2.4-3.4 ms per Qwen decode
    step.
  - 2 command buffers in flight.
- **Decode loop is pipelined** (step N+1 encoded and committed before token N is read; token stays on the GPU).
- **CPU encode**: 1.1-1.5 µs per lokinfer kernel, ~0.26 ms per Qwen decode call. It is overlapped, ≤ 2 % of every call
  (2026-11-13 audit).
- **Per-call runtime overhead**: ≈ 94 µs on the M2 Max, hidden by pipelining.
- **Replay (`gpu.replay`, ICB record / replay)** is opt-in and loses:
  - Mac: +3 % MobileNetV2, +2.7-4.7 % Qwen decode;
  - iPhone: +4 % / +0.6-1.3 %;
  - cause: ≈ 1 µs more GPU time per indirect command (≈ 2.6 vs 2.05 µs per dependent dispatch).
- **Chains are strictly serial**: Qwen decode 195 / 200 dispatches wait on their predecessor, GPT-2 decode 82 / 86 (P5).
  Concurrency has nothing to overlap.

### 4.2 Dispatch counts per step
| Model | Dispatches / decode step | Source |
|---|---|---|
| Qwen3-ASR decoder (28 layers) | ~200 (195 dependent) | P5 [lk] |
| GPT-2 small | 86 (82 dependent) | P5 [lk] |
| Llama 3.2 1B (16 layers) | **~100 (estimate, not counted)**: per layer rms+QKV GEMV, fused RoPE+KV-write+attention (hd64 rkv), maybe a combine, o GEMV+residual, rms+gate\|up+SwiGLU, down+residual; plus norm + LM head | docs/models/llama3.md "Graph" [inf] |
| Kokoro | ~170 per forward (not a decode loop) | kokoro-port-plan.md [lk] |

### 4.3 The overhead share (the megakernel's ceiling)
lokinfer's key measurement (I4.35, guide-details "Where the Mac decode step stands"):
- On the M2 Max, a bare dependent GEMV costs **t = 4.1 µs + bytes / 392 GB/s** with a barrier after every dispatch, vs
  **~0 + bytes / 390 GB/s** when dispatched concurrently.
- In-model, each dependent dispatch costs **~5-7 µs of drain + ramp**. That is exactly NVIDIA's bubble sources 2 + 3 (tail
  and load-latency ramp).
- Removing dispatches was tried (rms_ss I3.7, no-combine attention I2.12). The replacements (device fence + atomic,
  per-threadgroup re-reduction) "cost about what they saved".

| Model / device | Step | Bandwidth floor | Gap | Dependent dispatches × fixed cost | Share of step | Source |
|---|---|---|---|---|---|---|
| Qwen3-ASR decode, Mac | 9.24-9.38 ms (C=480) | ~77 % SOL | — | ~200 × ~6 µs ≈ 1.2 ms | **~13 %** | guide-details [lk] |
| Qwen3-ASR decode, iPhone | ~33 ms | 96 % SOL | ~4 % | iPhone "doesn't show it" (GEMVs 3.4× longer at 112 GB/s) | ≤ ~2-4 % | guide-details [lk] |
| Llama 1B f16, iPhone | TPOT 19.56-19.83 ms (chat-short / answer-long) | 2.14-2.47 GB / 112 GB/s → 19.1-22.1 ms; diary: "reads 2.47 GB at ~126 GB/s" | ≈ 0-3 % | ~100 × (unmeasured; 1.5-5 µs) = 0.15-0.5 ms | **≤ ~2-3 %** | llama3-1b-e2e-f16-iphone-gpu.md [lk] + [inf] |
| Llama 1B f16, Mac | TPOT ~9.5 ms (fused-attn A/B, noisy) | 5.9-6.8 ms at 364 GB/s | ~2.7-3.6 ms | ~100 × 5-7 µs ≈ 0.5-0.7 ms | **~5-7 %** | same diary [lk] + [inf]. The rest of the gap is attention / other, not dispatch |
| GPT-2 124M f32, Mac | 2.006 ms (P=512) | ~0.50 GB / 364 GB/s ≈ 1.37 ms | 0.64 ms (31 %) | 86 × 5-7 µs ≈ 0.43-0.60 ms | **~20-30 %** | perf/summary.json, gpt2.md [lk] + [inf] |
| GPT-2 124M f32, iPhone | 5.67 ms (P=512) | ~0.50 GB / 112 GB/s ≈ 4.4 ms | 1.2 ms (22 %) | unknown split | ≤ ~20 % | perf/summary.json [lk] + [inf] |
| Kokoro, Mac | ~49-57 ms | compute-bound (conv) | — | ~170 × 2-6 µs ≈ 0.3-1 ms | ~1-2 % | runtime-gpu.md, kokoro diary [lk] + [inf]. The real gap is the 7.8 ms of CPU LSTMs |

Reading of the table:
- **The ceilings are upper bounds.** A megakernel replaces each dispatch boundary with an in-kernel barrier, and Apple
  in-kernel barriers cost the same as dispatch boundaries (§2). So the only removable part is what a barrier does *not*
  re-pay: the memory ramp, if the next op's weight loads can be issued before the barrier. The realistic capture is some
  fraction of the column above, possibly zero [inf].
- **The iPhone's ceiling is small because each step is long and bandwidth-limited.** A per-dispatch cost of a few µs
  disappears against 0.2 ms GEMVs. The 1B decode loop's host levers measured 0 % with one step in flight (2026-11-30
  redo) [lk].
- **The Mac is where the bubble is relatively large**, but the M2 Max is Apple8 (no guarantee), and the 1B is "not the
  Mac target" (diary). GPT-2 f32's bubble is real (~25 %), but GPT-2 is a test model [inf].

---

## 5. Theory: what could a Metal megakernel do, and how would it break

### 5.1 What is implementable on Metal today
1. **Persistent loop over layers with a device-atomic barrier between ops.**
   - Grid = (cores × threadgroups per core), each threadgroup owning a static slice of every op's output rows.
   - After each op: write activations to `coherent(device)` buffers, do a release-increment of a phase counter, then spin
     on an acquire-load until it reaches `phase × nTG`.
   - Weights stay non-coherent (read-only).
   - Cost per barrier on Apple: 2-2.6 µs at best (mpk-apple static slices), the same as a dispatch boundary.
2. **Prefetch across the barrier (PDL emulation).** Before spinning on op i's barrier, each threadgroup issues the loads
   for its slice of op i+1's weights into registers. This needs no async copy, just ordinary loads whose results are
   consumed later. The spin then overlaps DRAM latency.
   - This is the only mechanism that can beat a dispatch boundary on Apple, and **nobody has measured it**:
     - lokinfer's prefetch went into the SLC from a *concurrent* kernel;
     - abhishek staged into *threadgroup memory* (+20.7 µs per projection);
     - Hazy's version uses TMA.
   - Limits:
     - registers: Apple GPUs have a large register file, but holding a GEMV slice's next weights (e.g. 8-16 KB per
       threadgroup) lowers occupancy [inf];
     - activation-dependent ops (attention's KV reads depend on pos only, so they can be prefetched too) [inf].
3. **Task queue (MPK-style JIT)** with atomically claimed tasks. mpk-apple measured a global claim cursor at 87-90 µs per op
   on an M3 Pro, so it is unusable at decode granularity.
4. **Fine-grained counters instead of full barriers** (Hazy's 4-chunk down projection; lokinfer's own "last threadgroup
   merges" split-attention already uses a device atomic without waiting).
   - **Chunked consumers** wait only on the producer chunk they need. They need a wait, so they share the deadlock risk
     below.
   - **"Last one done does the next step" tail fusion** never waits, so it is deadlock-free. It is the only cross-threadgroup
     pattern that is safe without a guarantee, and lokinfer already uses it.

### 5.2 Deadlock and correctness risks without forward-progress guarantees
1. **Not all threadgroups start.** Even with grid ≤ capacity, some threadgroups can start 100+ ms late (scratchy, M1 Max)
   or not until others finish. Other processes, the display compositor and our own previous command buffer occupy cores.
   Result: spinners hold every slot and the stragglers never run → hang → macOS kills the process, or the iOS command
   buffer is aborted.
2. **Spinning starves producers on the same core.** The machine-wide lock-ups with decoupled look-back on Apple (Gridwise)
   happened even though look-back claims IDs in order. That means even "only wait on already-started work" is not enough
   on Apple [ext/inf].
3. **Same-SIMD-group handoff always deadlocks** (lockstep), on both M3 Pro and M5 Pro [ext].
4. **Silent wrong results.**
   - scratchy base M5 under load: wrong logits, no error.
   - forums 771118 (M1 Pro): stale reads across threadgroups with fences but no `coherent(device)`. Default device memory
     is only threadgroup-coherent [doc].
   - Every handoff buffer therefore needs `coherent(device)` + acquire/release (MSL 4.1) or `seq_cst` fences. Their
     load-path cost is unmeasured.
5. **No preemption.** A persistent kernel blocks other GPU clients for its duration (Apple9 never yields mid-dispatch).
   That is fine at ~10-20 ms per token, but rules out a whole-generation kernel (watchdogs at ~0.5-1.2 s display
   starvation and ~5 s per command buffer).
6. **Thermals / energy on the iPhone.** Spinning threadgroups keep ALUs and the memory system busy while waiting. On a
   phone that turns into heat, then clock loss [inf]. `atomic_wait` (non-spinning) exists only where forward progress is
   supported.

**Safe-design rules if anyone ever tries it:**
- Size the grid from `recommendedPersistentThreadgroupsPerGrid`, only on Apple11.
- Spin with a **bounded** count; on timeout, set an error flag, let every threadgroup exit, and have the host re-run the
  step on the normal dispatch path. This keeps correctness deterministic and turns a hang into a perf hit.
- Keep handoff buffers `coherent(device)`.
- Never hand off within a SIMD-group.

### 5.3 What it could bring, per device and model class
| Case | Theoretical ceiling (§4.3) | Realistic, given Apple barrier costs | Notes |
|---|---|---|---|
| (a) 1B LLM decode, iPhone (bandwidth-bound) | ≤ 2-3 % | ~0-1 % [inf] | Already at the probed bandwidth; loop levers 0 % |
| (a) 1B LLM decode, Mac M2 Max (~364-392 GB/s) | ~5-7 % | 0 to ~3 % only if register prefetch recovers the ramp [inf] | No guarantee on Apple8; 1B isn't the Mac target |
| (a') 3B / 8B decode | smaller still (longer GEMVs) | ~0 | — |
| (b) GPT-2 small (dispatch-dominated), Mac | ~20-30 % | 0 to ~10-15 % if prefetch works [inf] | Best case, but a test model. For scale, halving its bytes (f16 weights) would move the floor from 1.37 to ~0.7 ms, a bigger lever than any megakernel [inf] |
| (b) GPT-2 small, iPhone | ≤ ~20 % | unknown; needs the iPhone dependent-step number (E3) | — |
| (c) Qwen3-ASR decoder, Mac | ~13 % | 0 to ~6 % [inf] | 200-dispatch chain; mpk-apple / abhishek suggest ~0 |
| (c) Qwen3-ASR decoder, iPhone | ≤ 2-4 % | ~0-1 % | 96 % SOL |
| (c) Kokoro | ~1-2 % | ~0 | Compute-bound; the LSTM is the one place where a *legal* multi-threadgroup persistent loop (Apple11) could change a design decision (design-decisions.md: "a persistent GPU kernel cannot sync threadgroups per step") |

### 5.4 Cheaper alternatives (already done or cheaper to try)
| Alternative | Status in lokinfer | Expected value |
|---|---|---|
| Fewer / fused kernels | Done (rms folded into GEMVs, fused SwiGLU, fused RoPE+KV+attention). Remaining removals bounded ≤ 3 % (I4.55: only the attention combine) | Exhausted for 1B / Qwen |
| Command-buffer replay / ICB | Built, loses +3-7 % (Mac) / +0.6-4 % (iPhone). cubecl's private-copy fix tried (`gpu.replay=2`): still slower and buggy | No |
| Concurrent dispatch | Chains are strictly serial | No |
| Pipelined decode, early commit, commit growth | Done; iPhone 1B: one step in flight keeps the GPU fed | Done |
| Keep the GPU clock up / residency heartbeat | Done (`gpu.keep_alive_s`); GPU wake ~35 ms after idle remains (app-side warm-up) | App-level only |
| "Last threadgroup does the next step" tail fusion (no waits) | Used in split attention; tried for rmsnorm (I3.7, ~0) | Safe pattern; small gains |
| Lower-precision weights (fewer bytes) | Separate model variants exist (q8, q4, mx) | The real decode lever on a bandwidth-bound device |

---

## 6. Verdict

| Device | Model class | Verdict |
|---|---|---|
| **iPhone (A20 Pro)** | Llama 3.2 1B / 3B decode | **No.** At the bandwidth floor; ≤ 2-3 % ceiling; correctness guaranteed by Apple11 (measured on the device); spinning costs thermals |
| iPhone | Qwen3-ASR decoder | **No.** 96 % SOL |
| iPhone | GPT-2-class tiny models | **Probe first.** The A20 is Apple11 (measured); only if the microbench wins; ceiling ≤ ~20 % on a test model |
| iPhone | Kokoro | **No** for the forward pass. Keep "persistent multi-threadgroup LSTM" as the one design idea Apple11 would unlock |
| **Mac (M2 Max, Apple8)** | 1B / 8B decode | **No.** No forward-progress guarantee, and published attempts hung or corrupted on pre-Apple11 hardware; ≤ 5-7 % ceiling on a non-target model |
| Mac | Qwen3-ASR decoder | **Not as a megakernel.** The ~13 % drain+ramp is the biggest bubble lokinfer has, so run the microbench (§7) to see whether register prefetch across a barrier recovers any of it. Ship only as small segments with a bounded-spin fallback |
| Mac | GPT-2 | Same as Qwen: microbench decides. Bigger relative ceiling, lower importance |
| Mac | Kokoro | **No** |

**Overall: not worth pursuing as a megakernel on either device.** The cheap probe + one microbench (~1 h total) is worth
doing because:
- it closes the open E6 item;
- it measures the one Apple-specific lever nobody has published (register prefetch across a device-atomic barrier);
- it records the iPhone's dependent-dispatch cost (open E3), which lokinfer has never measured.

---

## 7. The smallest experiment that settles it

### Step 0: capability probe (~10 min, zero risk)
Run on the Mac and on the iPhone (LokiHost / the existing remote executor):
- `device.supportsFamily(MTLGPUFamilyApple10 / Apple11)`.
- Build a pipeline with `optimizeForPersistentKernel = YES`, `forwardProgressUsage = SIMDGroupParallel` for a
  `[[persistent]]` kernel. Record `recommendedPersistentThreadgroupsPerGrid(forThreadsPerThreadgroup:)` at 256 and 1024
  threads.
- Try compiling a kernel that calls `atomic_wait_explicit_simdgroup` / `atomic_notify_all_simdgroup`, and one using
  `critical_section`. Record the build error, if any.
- Compile with `xcrun metal -std=metal4.1` (the repro flags scratchy used).

**Decision:** iPhone not Apple11, or recommended grid = 0 → the iPhone has no supported persistent-kernel path. Megakernels
stay closed on the iPhone, and step 1 only runs on the Mac, as a pure performance question.

### Step 1: dependent-chain microbench (~30-45 min to write; seconds per variant to run)
- **Chain:** N = 100 dependent GEMV-shaped ops, each with **distinct** weights so reads come from DRAM (the I4.35 setup).
  Shapes from the real models:
  - GPT-2 f32: 768→2304, 768→3072, 3072→768;
  - Llama 1B f16: 2048→3072, 2048→16384, 8192→2048.
  - Each op reads the previous op's output vector.
- **Variants** (alternating within one process; lokinfer's A/B rule; warm-up, ≥ 30 runs, median):
  - **A: one dispatch per op + barrier.** Today; the reference.
  - **A0: same, concurrent (no barrier).** Wrong results; gives the bandwidth-only floor.
  - **B: one persistent kernel.** Grid = cores × k. Static row slices. Release-increment / acquire-spin device-atomic
    barrier per op. `coherent(device)` activations. **No prefetch.**
  - **B+P:** B, plus each threadgroup issues its slice of op i+1's weight loads into registers before spinning on op i's
    barrier.
  - **B+P+W (Apple11 only):** `atomic_wait_explicit_simdgroup` instead of spinning.
  - All B variants: bounded spin (e.g. 2^22 polls). On timeout, write an error flag and exit; the host counts timeouts and
    re-runs the chain with A.
- **Measure:**
  - per variant, fit t(op) = c + bytes / BW (as in I4.35). The **fixed cost c** is the number that matters: A ≈ 4.1 µs on
    the M2 Max today;
  - GPU time from the commit feedback;
  - correctness: a checksum against A, every run;
  - timeouts.
- **Stress mode** (correctness, deadlock): loop the B variants open-ended (until stopped, per the project's no-fixed-duration
  rule for driven tests), with a second process loading the GPU (e.g. a concurrent compute loop) and the display active.
  Print counts of runs / timeouts / checksum mismatches every few seconds.
- **Win condition:** c(B+P) ≤ c(A) − 2 µs on the Mac. That recovers half the ramp, i.e. ≈ 0.4 ms on Qwen decode, ≈ 0.17 ms
  (~8 %) on GPT-2. It also needs **zero** timeouts and zero mismatches under load.
  - If B ≈ A and B+P ≈ A, which is what mpk-apple / lithos / abhishek predict: close the megakernel question for good. Record
    the iPhone dependent-step c as a by-product (open E3).
  - If B+P wins on the Mac only: a narrow follow-up. Fuse 2-4-op segments inside a layer (e.g. o-proj → residual + rms
    partials → gate|up) in Qwen decode on the Mac, behind a setting, with the bounded-spin fallback. It can't be default-on
    on Apple8 (no guarantee).
- **Wall time:** writing ~45 min; Mac runs < 5 min; iPhone runs < 5 min plus deploy. No model weights, no locks beyond
  lokinfer's normal macbench / iPhone locks.

---

## 8. Things I could not settle (open)
- **The A20 Pro's GPU family.** The Feature Set Tables list A19 = Apple10 and M6 = Apple11, with no A20 row. scratchy says
  Apple11 "needs an M5 Pro, M5 Max or M5 Ultra", but the tables list the M5-series as Apple10. Those two sources disagree.
  Only a probe answers it. (Partly resolved in §10.4: the M5 Pro / Max / Ultra are measured Apple10, and the A20 Pro
  is GPU generation G19P, one past the M6; it still needs the probe.)
- **Exact semantics of `MTLForwardProgressUsage` values and `contentionRelief`.** There is no header documentation, and the
  MSL 4.1 PDF (2026-06-04) doesn't mention `[[persistent]]`, `forward_progress_usage`, `atomic_wait` or
  `critical_section`. They exist only in the SDK headers and Apple's API reference pages. No WWDC26 session covering them
  was found (WWDC26 330 is about tensors).
- **The load-path cost of `coherent(device)` buffers** on Apple GPUs: unmeasured anywhere found.
- **iPhone dependent-dispatch cost**: not measured by lokinfer or anyone else for the A20.

---

## 9. Sources

NVIDIA megakernels:
- Hazy Research, "Look Ma, No Bubbles! Designing a Low-Latency Megakernel for Llama-1B" (2025-05-27): https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles
- Hazy Research, TP Llama-70B throughput megakernel (2025-09-28): https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-main ; intro https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-intro
- MPK: A Compiler and Runtime for Mega-Kernelizing Tensor Programs (arXiv 2512.22219, OSDI'26): https://arxiv.org/html/2512.22219v1 ; https://www.usenix.org/conference/osdi26/presentation/cheng ; code https://github.com/mirage-project/mirage
- Cohere, decode megakernel (2026-09-08): https://cohere.com/blog/megakernels
- FlashFormer, whole-model kernels: https://arxiv.org/html/2505.22758v1
- AMK, auto-generated megakernels (arXiv 2606.09682): https://arxiv.org/html/2606.09682v1
- Kernel Looping (arXiv 2410.23668): https://arxiv.org/html/2410.23668v1
- NVIDIA programmatic dependent launch: https://docs.nvidia.com/cuda/archive/13.3.0/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html
- CUDA cooperative groups / grid synchronization: https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#grid-synchronization
- ThunderMittens (ThunderKittens on Metal): https://hazyresearch.stanford.edu/blog/2024-11-28-tk-mlx

Apple documentation and SDK:
- `optimizeForPersistentKernel`: https://developer.apple.com/documentation/metal/mtlcomputepipelinedescriptor/optimizeforpersistentkernel
- Metal Feature Set Tables (2026-10-23; "Compute shader forward progress guarantees" Apple11; family → chip table): https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf
- Metal Shading Language Specification 4.1 (2026-06-04; §1.3 New in 4.1, §4.8 Memory Coherency, §6.16.1 Memory Order, SIMD-group forward-progress sentence): https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf
- Local SDK headers: MacOSX27.2.sdk Metal.framework `MTLPipeline.h` (`MTLForwardProgressUsage`), `MTLTypes.h` (`MTLContentionRelief`), `MTLComputePipeline.h` / `MTL4ComputePipeline.h`; Metal toolchain 32023 `metal_atomic` (`atomic_wait_explicit_simdgroup`, `atomic_notify_*_simdgroup`, `__HAVE_ATOMIC_WAIT_NOTIFY__`), `metal_compute` (`critical_section`, `yield_simdgroup`)
- dotnet/macios Xcode 27 bindings (lists the new APIs): https://github.com/dotnet/macios/pull/26594
- WWDC26 Metal guide: https://developer.apple.com/wwdc26/guides/metal/
- Apple forums: forward-progress question, unanswered (831017) https://developer.apple.com/forums/thread/831017 ; M1 stale reads across threadgroups → `coherent(device)` (771118) https://developer.apple.com/forums/thread/771118 ; chained scan hang on M1 (672532) https://developer.apple.com/forums/thread/672532 ; `__asm` disabled for Metal (794587) https://developer.apple.com/forums/thread/794587

Metal / Apple-GPU megakernel attempts and probes:
- scratchy #118, "what Metal 4.1 actually buys us on M5 (measured)": https://github.com/AI-native-Systems-Research/scratchy/issues/118
- scratchy #150, segmented decode / grid-barrier megakernel: https://github.com/AI-native-Systems-Research/scratchy/pull/150
- mpk-apple: https://github.com/jiazhihao/mpk-apple ; probes https://raw.githubusercontent.com/jiazhihao/mpk-apple/main/docs/research/apple-gpu-probes.md ; design https://raw.githubusercontent.com/jiazhihao/mpk-apple/main/docs/design/design.md
- lithos-metal: https://www.lithosai.com/blog/lithos-metal ; https://github.com/lithos-ai/lithos-metal
- "Megakernels on Mac: What Fusion Saves and What It Costs": https://abhishek.it/blog/how-megakernels-work-and-how-to-build-kernels-for-mac
- metal-megakernel (toy): https://github.com/vamsi-aribandi/metal-megakernel
- metal-perf scheduler-under-contention plan (#7): https://github.com/computer-graphics-tools/metal-perf/issues/7
- Evaluating the Applicability of LLM Inference Optimizations on Apple Silicon (arXiv 2610.31479): https://arxiv.org/pdf/2610.31479v1
- BaseRT release: https://huggingface.co/blog/basecompute/basert-release
- Gridwise scan (Apple lock-up with decoupled look-back): https://gridwise-webgpu.github.io/gridwise/scan-and-reduce
- Decoupled Fallback (scans without forward progress; M1 Max / M3): https://escholarship.org/uc/item/0bk9z4bt
- Specifying and Testing GPU Workgroup Progress Models (no Metal threadgroup docs): https://arxiv.org/html/2109.06132
- simdgroup_async_copy reverse engineering: https://gist.github.com/philipturner/fe0621333ab6a827ed0d35c5fa226be6 ; https://ighoshsubho.bearblog.dev/reverse-engineering-apples-simdgroup-async-copy-on-m4/
- cubecl ICB replay (driver slowdown + private copy): https://github.com/tracel-ai/cubecl/pull/1962

lokinfer (read, not run): `docs/runtime.md` (replay, early commit, commit growth);
`docs/optimization-diaries/runtime-gpu.md`; `docs/optimization-diaries/llama3-1b-e2e-f16-iphone-gpu.md`;
`docs/how-to-port-transformer-model-details.md` ("Host gaps between steps", "Command-buffer reuse / replay on Metal",
§12); `docs/model-inference-optimization-guide-details.txt` ("A word about MegaKernels", "Where the Mac decode step
stands", I4.35); `docs/impl-notes/research-runtime-replay-concurrency.md` (E3, E6); `docs/impl-notes/research-metal-runtime.md`
§2.1, §9.6; `docs/impl-notes/research-attention-kv-fusion.md`; `docs/todo-archive.md` (P4, P5, I4.28, I4.35, I4.55);
`docs/models/gpt2.md`, `docs/models/llama3.md`; `perf/summary.json`.

---

## 10. Apple11 follow-up (2026-11-30)

The user's question: "it's not that bad, we just need Apple11, and Apple11 = M6-series." This section answers two
things: (1) whether a megakernel / persistent-kernel decode becomes worth it on Apple11, and (2) which devices are Apple11
today, including the user's own. Everything is read-only: no GPU run, build, lock or git command. Labels as before:
[doc] Apple doc or SDK, [ext] someone else's measurement, [lk] lokinfer's measurement, [inf] my inference.

### 10.1 Short answers
1. **Apple11 fixes the *correctness* problem, not the *performance* problem.**
   - What it plausibly provides: it makes a spin / wait-based persistent kernel legal and predictable, through a pipeline
     mode for blocking sync across SIMD groups, a driver-recommended persistent grid size, and `atomic_wait` instead of
     raw spinning.
   - What nothing in it suggests:
     - in-kernel barriers getting cheaper than a dispatch boundary;
     - an async copy appearing;
     - the one-grid "geometry penalty" going away.
   - Expected decode gain on Apple11 hardware is small:
     - **1B / 3B LLM: ~0-1 %** (ceiling ≤ ~2 %);
     - **Qwen3-ASR: ~1-2 %** (ceiling ~3-4 %);
     - **GPT-2-class tiny models: ~2-5 %** (ceiling ~5-8 %);
     - **Kokoro: ~0**.
   - That holds on both an M6 Mac and the A20 Pro iPhone (Apple11, measured 2026-11-30). The gain can easily be **negative**: the
     only published Apple megakernel measurements lost 2.7 % (M5 Max) and 1.8× on compute (M4 Pro, one-grid penalty).
   - Worth a bounded microbench on Apple11, not a megakernel project.
2. **Apple11 today = the M6 (one chip) per Apple's table.** Possibly also the **A20 Pro**, which Apple's table doesn't list
   yet.
   - **M6 products:** Mac mini (M6), 14-inch MacBook Pro (M6), 24-inch iMac (M6).
   - **No M6 Pro / Max / Ultra exist.**
   - **Not Apple11:** the whole M5 family (M5 / M5 Pro / M5 Max / M5 Ultra, iPad Pro M5, Vision Pro M5) and the A19 / A19 Pro.
   - **The user's devices:**
     - M2 Max MacBook Pro: Apple8, **no**.
     - iPhone 18 Pro Max: A20 Pro (T8160, AGX G19P). **Apple11: measured on the device 2026-11-30 (supportsFamily Apple1..Apple11 true).**
       A 10-minute on-device probe (§10.5) settles it.

### 10.2 What does the Apple11 "forward progress guarantee" actually provide?

**What is documented** [doc]:
- **Feature Set Tables** (PDF generated 2026-11-12, page footers 2026-10-23): the row "Compute shader forward progress
  guarantees | Metal 3 & 4 | Apple11". No footnote and no definition anywhere in the table.
  https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf
- **MSL 4.1 spec (2026-06-04)**: no section defines it. `[[persistent]]`, `forward_progress_usage`, `atomic_wait*` and
  `critical_section` are absent from the PDF. The only progress statement is the old one: "SIMD-groups execute
  concurrently within a given threadgroup and make independent forward progress with respect to each other, in the
  absence of threadgroup barrier operations." §1.3 "New in Metal 4.1" lists acquire / release memory orders for barriers
  and atomics, nothing about forward progress.
  https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf
- **API reference pages (27 SDK)**:
  - `MTLForwardProgressUsage`: "Options for how a pipeline depends on blocking synchronization **across SIMD groups**.
    These options tune the GPU scheduler for different synchronization patterns."
    - `.simdGroupParallel`: "Tunes the pipeline for programs that frequently impede forward progress, such as spin
      loops or locks."
    - `.weak`: same text with "infrequently".
    - `.automatic`: the compiler decides from the program.
  - `MTLComputePipelineDescriptor.forwardProgressUsage`: "A scheduling strategy for code that blocks across SIMD groups"
    (default automatic; the `[[forward_progress_usage]]` attribute can also set it).
  - `optimizeForPersistentKernel`: "tune the pipeline for long-lived kernels with non-specific grid sizes, such as
    producer-consumer models … can't be true when forwardProgressUsage is weak".
  - `recommendedPersistentThreadgroupsPerGrid(forThreadsPerThreadgroup:)`: "the number of threadgroups per grid that
    **achieves the best throughput**". It is worded as a throughput recommendation, **not** as a co-residency promise.
  - `MTLContentionRelief`: "whether the compiler inserts contention relief" (`.automatic`: "Adds contention relief when
    the kernel lacks other forms").
  - URLs: https://developer.apple.com/documentation/metal/mtlforwardprogressusage ,
    …/mtlforwardprogressusage/simdgroupparallel , …/mtlforwardprogressusage/weak ,
    …/mtlcomputepipelinedescriptor/forwardprogressusage , …/mtlcomputepipelinestate/forwardprogressusage ,
    …/mtlcomputepipelinedescriptor/optimizeforpersistentkernel ,
    …/mtlcomputepipelinestate/recommendedpersistentthreadgroupspergrid(forthreadsperthreadgroup:) , …/mtlcontentionrelief
- **SDK headers** (local MacOSX27.2.sdk + Metal toolchain 32023):
  - `MTLForwardProgressUsage {Automatic, Weak, SIMDGroupParallel}` and `MTLContentionRelief {Automatic, None}`.
  - MSL `atomic_wait_explicit_simdgroup` / `atomic_wait_value_*` / `atomic_wait_with_predicate_*`,
    `atomic_notify_{one,all}_simdgroup` (`__HAVE_ATOMIC_WAIT_NOTIFY__`), `critical_section(pred, body)`
    (`__HAVE_CRITICAL_SECTION__`), `yield_simdgroup`.
  - The same inventory appears in stambha's metal_suite availability.json.
- **No WWDC26 session or tech talk covers any of this.** The WWDC26 Metal guide lists sessions 330 (tensors) and 357, plus
  tech talks 111431 / 111432 (M5 / A19 graphics and ML); talk 111432 only discusses SIMD-group sync *inside* a
  threadgroup. Apple forum thread 831017, which asks exactly this, is unanswered.

**What is measured** [ext]:
- **Base M5 (Apple10)**: `recommendedPersistentThreadgroupsPerGrid` = 0 in all 12 descriptor combinations. Any pipeline
  calling `atomic_wait_explicit_simdgroup` fails with "**SIMDGroupParallelForwardProgress** feature is used in an
  unsupported shader stage and/or device". `contentionRelief`: no measurable effect (scratchy #118).
  - The error message names the hardware feature: **SIMD-group-parallel forward progress**.
- **No published measurement of any of these APIs on Apple11 hardware** (M6) was found anywhere:
  - scratchy #125 (the "family 11 re-measure") closed with no numbers;
  - splash #36 / #207 only fixed their family probe;
  - lithos-metal's probe results cover only M3 Pro, M5 Pro and M3 Ultra.

**What the drivers suggest** [inf, reverse-engineering, weak evidence]:
- The macOS / iOS 27 AGX driver diffs (ipsw-diffs) add
  `AGX::ComputePipeline<…>::getIdealPersistentThreadgroupsPerGrid(MTLSize, Device*)::allowPersistentWithoutSF` and the
  strings `agx_forward_progress_mode` (plus vertex / fragment / mesh / object variants).
- This holds in **every** generation's driver, including AGXMetalG14X (M2 Max class) and AGXMetalG18P (A19).
- My reading: persistence is gated on an "SF" capability (plausibly the SIMD-group forward-progress hardware), with an
  internal override. That would explain recommended = 0 on non-Apple11 chips. Unverified.

**So the guarantee most plausibly means** [inf]:
- (a) A SIMD-group that spins or waits cannot starve other SIMD-groups indefinitely. The scheduler interleaves them fairly,
  or the hardware parks waiters (`atomic_wait`). This is roughly NVIDIA's "independent thread scheduling" at SIMD-group
  granularity.
- (b) With `optimizeForPersistentKernel`, a driver-chosen grid size that fits.
- It is **not documented** that every threadgroup of that grid is launched up front (CUDA cooperative-launch semantics).
  It is also not documented how the guarantee interacts with other processes, the display compositor, or the GPU watchdog.
  Under (a), a correctly written wait-based barrier (or a ticket / work-claiming scheme) can't deadlock even if some
  threadgroups start late, because resident waiters yield. That is the real unlock.

**What the guarantee does *not* change** [inf from measurements]:
1. **Barrier cost ≈ a dispatch boundary.** A device-scope barrier still needs every threadgroup to finish phase i (the
   tail stays) plus a device-atomic round trip.
   | Device | Dispatch boundary | In-kernel barrier | Source |
   |---|---|---|---|
   | M4 Pro (MLX) | 3.04 µs | hand-rolled `grid.sync` 0.38 µs (toy 256-thread TGs) | arXiv 2610.31479 |
   | M4 | — | 1.37-1.44 µs (2-10 workgroups) | jitllm #89 |
   | M3 Pro | 1.6-2.7 µs | 2.1-2.6 µs (static), 3.1-3.9 µs (fenced), 4.7-6.1 µs (stealing) | mpk-apple |
   | M5 Pro | 1.38-1.40 µs | 1.97-2.47 µs (static) | mpk-apple |
   | base M5 | 1.66 µs, 3.5 µs with barrier | spin barrier 1.9-5 µs | scratchy #118 |
   - `atomic_wait` replaces spinning: it frees issue slots and power, which matters for thermals on a phone. Its wake-up
     latency is unknown, and nothing suggests it is faster than a spin.
   - **Expected net saving per removed boundary: ~0-2.5 µs at best.**
2. **No async copy** (no public cp.async / TMA; `simdgroup_async_copy` is private). Prefetching the next op's weights
   behind a barrier is **register-only**. MacPaw's probe: "no prefetch across a barrier". Apple11 makes the trick *safe
   to try*, not cheaper. Its value is still unmeasured anywhere, and it costs registers, i.e. occupancy.
3. **The one-grid geometry penalty.** All phases must share one grid shape and the union of their resources. MacPaw
   (M4 Pro, one MoE block, barrier disabled): one-dispatch megakernel compute 174 µs vs 96 µs for the stock chain (1.8×
   slower). "Shape-optimal grids are worth 78 µs on this block, against the 15 µs that removing every boundary
   recovers". `recommendedPersistentThreadgroupsPerGrid` gives the missing occupancy query (MacPaw's v2 variant hung
   silently because of an invisible register footprint), but not a better shape per phase.
4. **The bubble is smaller on small GPUs.** MacPaw Fig. 8: a dependent chain of 24 matvecs reaches 91 % of independent-chain
   bandwidth on an M2 (base), 76 % on an M2 Pro, 68 % on an M4 Pro, 60 % on an M3 Ultra.
   - The M6 is a base chip (12 cores, ~150 GB/s measured streaming; arXiv 2609.32237). The A20 Pro has 7 cores and
     ~112 GB/s [lk].
   - Both are in the regime where dispatch bubbles are smallest, and decode steps are longer, being lower-bandwidth.

### 10.3 Expected gain per model class on Apple11 hardware
Method [inf]:
- Ceiling = (dependent dispatches per step) × (per-boundary bubble), against the bandwidth floor of the step.
- Per-boundary bubble on base-class GPUs: ~2-3 µs. Evidence: MLX 3.04 µs on M4 Pro; M2's 9 % loss on 24 ≈50 µs matvecs
  ≈ 4.5 µs per matvec + interstitial pair; M5 / M5 Pro dispatch 1.4-1.7 µs [ext]. The M2 Max's 4.1 µs [lk] is for a
  38-core GPU.
- Realistic = ceiling minus the in-kernel barrier cost minus the risk of a geometry penalty: about ⅓-½ of the ceiling,
  possibly negative.

Floors:
- M6 at ~150 GB/s measured streaming [ext]; Apple quotes up to 170 GB/s.
- iPhone at 112 GB/s probed [lk].
- Bytes per step from §4.3:
  - 1B: 2.14-2.47 GB;
  - 3B f16: ~6.4 GB [inf];
  - Qwen3-ASR decode: ~2.6 GB, back-computed from 9.3 ms at ~77 % SOL on 364 GB/s [inf];
  - GPT-2 f32: ~0.50 GB.

| Model class | Apple11 Mac (M6: 12 cores, ~150 GB/s) | Apple11 iPhone (A20 Pro *if* Apple11: 7 cores, ~112 GB/s) | Basis |
|---|---|---|---|
| Llama 3.2 1B decode (f16) | floor ~14-16 ms; ~100 boundaries × 2-3 µs = 0.2-0.3 ms → **ceiling ~1.5-2 %, realistic ~0-1 %** | measured 19.6 ms ≈ at the probed bandwidth; loop levers 0 % [lk] → **ceiling ~1-1.5 %, realistic ~0-1 %** | [lk] + [inf] |
| Llama 3.2 3B decode | floor ~43 ms; ~170 boundaries → 0.35-0.5 ms → **ceiling ~1 %, realistic ≤ 0.5 %** | floor ~57 ms → **≤ ~1 %, realistic ~0** | [inf] |
| Qwen3-ASR decoder | floor ~17 ms; ~200 boundaries → 0.4-0.6 ms → **ceiling ~3-4 %, realistic ~1-2 %** | ~33 ms, 96 % SOL [lk] → **ceiling ≤ 2 %, realistic ~0-1 %** | [lk] + [inf] |
| GPT-2-class tiny (124M f32) | floor ~3.3 ms; 86 boundaries → 0.17-0.26 ms → **ceiling ~5-8 %, realistic ~2-4 %** | 5.67 ms vs 4.4 ms floor [lk]; boundaries ≈ 0.17-0.26 ms of the 1.2 ms gap → **ceiling ~4-5 %, realistic ~2-3 %** | [lk] + [inf] |
| Kokoro (forward pass) | ~170 dispatches in a compute-bound ~50+ ms pass → **≤ 1 %, ~0** | same → **~0** | [lk] + [inf] |
| Kokoro LSTMs (CPU today) | The one *design* Apple11 could change: a legal multi-threadgroup persistent LSTM with a per-timestep device barrier. Each step pays a ~0.4-2.5 µs barrier, against the CPU's 8-12 µs per step [lk]. Worth a look only if the barrier proves ≤ ~2 µs on the device | same | [inf] |

Notes:
- **All numbers except the [lk] step times are estimates.** No Apple11 megakernel or persistent-kernel measurement exists
  publicly.
- For comparison, on the M2 Max (no Apple11), the ceilings were larger (Qwen ~13 %, GPT-2 ~20-30 %) because a 38-core GPU
  pays ~4-7 µs per boundary [lk]. Apple11 is currently only available on *small* GPUs, where the bubble is small. If a
  future large Apple11 GPU ships (an M6 Pro / Max does not exist; M7 Pro / Max rumored for 2027), the Mac ceilings would
  rise again.
- The closest "big win" claim, Rapid-MLX #3142 (whole-token persistent kernel, M5 Max, Apple10: 59.5 vs 33.8 tok/s), is
  measured against stock eager mlx-lm `generate_step`, whose host path lokinfer already removed (pipelining, early commit).
  It was closed unmerged (numerical divergence after 128 tokens, per-device calibration). It doesn't transfer to lokinfer
  as a kernel-boundary gain.
  https://github.com/raullenchai/Rapid-MLX/pull/3142

### 10.4 Which devices are Apple11 today (2026-11-30)

| Chip (internal ID / AGX gen) | Metal family | Products and dates | Evidence |
|---|---|---|---|
| **M6** (T8152 / AGX G18G) | **Apple11** | **Mac mini (M6)**: announced 2026-08-25 (with M5 Ultra), on sale 2026-09-22 (Mac18,5). **14-inch MacBook Pro (M6)**: announced 2026-10-27, available 2026-11-06 (Mac18,1). **24-inch iMac (M6)**: announced 2026-10-27, available 2026-11-06 (Mac18,2). 12-core GPU with Neural Accelerators, up to 170 GB/s | Apple table "M6-series | Apple11" [doc]. Apple newsroom 2026-08 and 2026-10 [doc]. splash #36 / #207: "an M6, which supports Apple11, reported family 10" until their probe counted up; full Metal tests on the M6 labelled Apple11 [ext]. Local macOS 27.0.1 `AGXG18G.kext` matches `gpu,t8152` [local]. The Apple Wiki maps T8152 → M6 and Mac18,5 / 18,1 / 18,2 → M6 [ext] |
| M6 Pro / M6 Max / M6 Ultra | — | **Do not exist.** Apple skipped them; the M5 Pro / Max / Ultra fill the high end. M7 Pro / Max rumored for 1H 2027 | MacRumors / 9to5Mac reports [ext] |
| M5, M5 Pro, M5 Max, M5 Ultra (T8142 / G17G; T6050-52 / G17X; G17D) | **Apple10** | MacBook Pro, iPad Pro (M5), Vision Pro (M5), Mac Studio (M5 Max / Ultra, 2026-08-25), Mac mini (M5 Pro) | Apple table "M5-series | Apple10" [doc]. pie #819: "On an M5 Max, `supportsFamily(.apple10)` returns true (verified; apple11 is false)" [ext]. splash #36: "On an M5 Pro the Apple11 query returns no" [ext]. Apple Wiki: M5 Ultra "Apple GPU Family 10" [ext]. scratchy #125's claim that M5 Pro / Max / Ultra are family 11 is **contradicted** by all of these |
| A19 / A19 Pro (G18P) | **Apple10** | iPhone 17 family / iPhone Air (2025) | Apple table "A19-series | Apple10" [doc] |
| **A20 Pro** (T8160 / AGX **G19P**) | **Not listed by Apple; Apple11 measured on the device (2026-11-30)** | **iPhone 18 Pro / 18 Pro Max**: announced 2026-09-09, available 2026-09-18. **iPhone Duo** (foldable, same event). **iPad mini (A20 Pro)**: available 2026-11-06. 7-core GPU, "up to 40 percent faster than A19 Pro", "50 percent more memory bandwidth" | Apple newsroom / support 149482 [doc]. The Feature Set Tables, regenerated 2026-11-12, still end at "A19-series" [doc]. Local macOS 27.0.1 `AGXG19P.kext` matches `gpu,t8160` [local]; iOS 27 ships `AGXMetalG19P` and `applegpu_g19p` metallibs (ipsw-diffs) [ext]; lokinfer compiles the phone's kernels for `applegpu_g19p` [lk] |
| A20 (non-Pro) | — | Not released; iPhone 18 / 18e rumored for spring 2027 | reports [ext] |

**Inference for the A20 Pro** [inf, moderately strong]:
- Each year's base M chip shares the previous year's phone GPU generation:
  - M5 = G17G, same generation as A18 Pro = G17P;
  - M6 = G18G, same generation as A19 = G18P.
- The "G" (Mac) part maps to one family higher than its "P" sibling:
  - G17P (A18) = Apple9 vs G17G (M5) = Apple10;
  - G18P (A19) = Apple10 vs G18G (M6) = Apple11.
- So the A20 Pro's G19P is one GPU generation *newer* than the M6. By the pattern it is **Apple11 (or higher)**, and
  most likely has the SIMD-group forward-progress hardware.
- Apple hasn't published it, so it **must be probed**.

**Conflicting report:** arXiv 2609.32237 (FFT on Apple M6, macOS 27.0 26A428) lists its M6 as "Metal 4, family apple10".
This is most likely the same probe bug splash fixed (probes that stop at Apple10 report 10 on an M6) [inf].

**The user's devices:**
- **M2 Max MacBook Pro**: Apple8 (`applegpu_g14s`; lokinfer measured `supportsFamily(Apple9) = 0`). **No.**
- **iPhone 18 Pro Max**: A20 Pro, `applegpu_g19p`, 7-core GPU, ~112 GB/s measured. **Apple11, measured on the device (2026-11-30).**

### 10.5 The 10-minute probe that settles it (both devices; read-only for lokinfer; no models, no locks needed)
On each device (Mac: a tiny metal-cpp / Swift CLI; iPhone: one LokiHost command), print:
1. `device.name`, and `supportsFamily(.apple8 … .apple11)` (count up and report every value, so the result can't hit the
   splash / arXiv "stops at 10" bug).
2. Compile with `-std=metal4.1` (iOS / macOS 27 deployment target). A kernel
   `[[kernel, persistent, forward_progress_usage(simdgroup_parallel)]] void k(device atomic_uint* c [[buffer(0)]], …)`
   that does `atomic_fetch_add_explicit(c, 1, memory_order_relaxed)` then
   `atomic_wait_explicit_simdgroup(c, old, memory_order_acquire)` / `atomic_notify_all_simdgroup(c)`. Also a second kernel
   using `critical_section`.
   - Build the pipeline with `MTLComputePipelineDescriptor.optimizeForPersistentKernel = YES` and
     `forwardProgressUsage = .simdGroupParallel`.
   - Record success or the exact error. Apple10 gives "SIMDGroupParallelForwardProgress feature is used in an unsupported
     shader stage and/or device".
3. `pipeline.forwardProgressUsage` (the resolved mode) and
   `recommendedPersistentThreadgroupsPerGrid(forThreadsPerThreadgroup:)` for 32, 128, 256 and 1024 threads.
   - 0 means unsupported.
   - Compare the value with core count × threadgroups per core, to see whether it looks like a co-residency size.
4. Only if all of the above pass: one dispatch of the recommended grid, where every threadgroup increments a counter and
   waits (via `atomic_wait`) until it equals the grid size.
   - Bounded: a 2^24-iteration guard writes an error flag and returns.
   - Repeated in an open-ended loop while another queue submits work, until stopped (the project's rule for driven tests),
     printing count / timeouts / max latency every few seconds.
   - Gives the barrier cost on Apple11 and whether the co-residency / forward-progress claim holds in practice.

**Decision:**
- If the iPhone reports Apple11 and steps 2-4 pass: run §7's dependent-chain microbench (variant B+P+W) on the phone.
- Pursue fused 2-4-op segments only if the fixed cost per op drops by ≥ 1.5-2 µs. GPT-2-class first, then Qwen3-ASR decode.
  Even then, expect the low single-digit % of §10.3.
- If the phone is not Apple11: megakernels are closed on both of the user's devices until they own Apple11 hardware.

### 10.6 Sources for this section (each next to the claims above)
- Apple: Metal Feature Set Tables PDF https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf ; capabilities page https://developer.apple.com/metal/capabilities/ ; MSL 4.1 spec https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf ; MTLGPUFamily https://developer.apple.com/documentation/metal/mtlgpufamily ; API pages listed in §10.2 ; WWDC26 Metal guide https://developer.apple.com/wwdc26/guides/metal/ ; tech talk 111432 https://developer.apple.com/videos/play/tech-talks/111432
- Apple product pages: M6 + M5 Ultra newsroom https://apple.com/newsroom/2026/08/apple-introduces-m6-and-m5-ultra-for-a-big-leap-in-performance-and-ai-compute ; MacBook Pro M6 newsroom https://apple.com/newsroom/2026/10/apple-introduces-the-new-14-inch-macbook-pro-with-m6 ; iPhone 18 Pro newsroom https://apple.com/newsroom/2026/09/apple-debuts-iphone-18-pro-and-iphone-18-pro-max/ ; iPad mini (A20 Pro) specs https://support.apple.com/149482
- Product / ID cross-checks: TidBITS (MacBook Pro + iMac M6) https://tidbits.com/2026/10/27/m6-comes-to-the-14-inch-macbook-pro-and-imac/ ; TechCrunch https://techcrunch.com/2026/10/27/apple-unveils-new-14-inch-macbook-pro-with-m6-chip/ ; Apple Wiki Mac18,5 / 18,1 / 18,2 / T8152 / A20 Pro (T8160) https://theapplewiki.com/wiki/Mac18,5 , https://theapplewiki.com/wiki/T8152 , https://theapplewiki.com/wiki/A20_Pro ; Mac Studio M5 Ultra (family 10) https://theapplewiki.com/wiki/Mac_Studio_(M5_Ultra) ; MacRumors "Which Macs will get M6" https://macrumors.com/2026/08/28/m6-chip-macs ; iPhone 18 non-Pro timing https://www.macrumors.com/roundup/iphone-18/
- Family measurements: pie #819 https://github.com/pie-project/pie/issues/819 ; splash #36 https://github.com/jianc99/splash-public/pull/36 ; splash #207 https://github.com/incoai/splash/pull/207 ; scratchy #118 https://github.com/AI-native-Systems-Research/scratchy/issues/118 ; scratchy #125 https://github.com/AI-native-Systems-Research/scratchy/issues/125 ; M6 FFT paper (reports "apple10") https://arxiv.org/pdf/2609.32237
- Barrier / dispatch costs: arXiv 2610.31479 (§2.3.5, App. B.0.3, Fig. 8-9) https://arxiv.org/pdf/2610.31479 ; jitllm #89 https://github.com/jitllm/jitllm/pull/89 ; mpk-apple probes https://raw.githubusercontent.com/jiazhihao/mpk-apple/main/docs/research/apple-gpu-probes.md ; abhishek.it https://abhishek.it/blog/how-megakernels-work-and-how-to-build-kernels-for-mac
- Driver evidence: ipsw-diffs AGXMetalG14X (macOS 27.0) https://github.com/ipsw-diffs/macos-27/blob/main/diffs/27_0_26A5425a_vs_27_0_26A428/DYLIBS/System/Library/Extensions/AGXMetalG14X.bundle/Contents/MacOS/AGXMetalG14X.md ; AGXMetalG18P (iOS 27.0) https://github.com/blacktop/ipsw-diffs/blob/main/iOS/27_0_24A5430a_vs_27_0_24A435/DYLIBS/System/Library/Extensions/AGXMetalG18P.bundle/AGXMetalG18P.md ; local `/System/Library/Extensions/AGXG18G.kext` and `AGXG19P.kext` Info.plist IONameMatch (read with plutil)
- Other: Rapid-MLX #3142 https://github.com/raullenchai/Rapid-MLX/pull/3142 ; Vulkan-Docs #2233 (Khronos still can't specify workgroup forward progress; "Apparently apple already shipped something usable", 2026-11-15) https://github.com/KhronosGroup/Vulkan-Docs/issues/2233 ; forum 831017 (unanswered) https://developer.apple.com/forums/thread/831017

---

## Appendix A. Search log

### A.1 First pass (megakernel report, §0-9)
Web searches:
| # | Query | Yield |
|---|---|---|
| 1 | Metal forwardProgressUsage optimizeForPersistentKernel recommendedPersistentThreadgroupsPerGrid (extended) | metal-perf #7, dotnet/macios #26594, scratchy #118 / #150, arXiv 2610.31479 |
| 2 | WWDC26 Metal persistent kernels forward progress threadgroups | Apple optimizeForPersistentKernel doc, forum 831017; no WWDC session |
| 3 | megakernel Metal Apple Silicon LLM decode persistent kernel (extended) | lithos-metal, mpk-apple, vamsi metal-megakernel, abhishek.it, opf-metal-megakernel, arXiv 2610.31479 |
| 4 | Hazy Research megakernel follow-up 2025 2026 | TP Llama-70B, Cohere, AMK, FlashFormer, Kernel Looping |
| 5 | Mirage Persistent Kernel MPK paper arXiv | arXiv 2512.22219, OSDI'26 page |
| 6 | MLX github issue megakernel persistent kernel Metal grid sync decode | nothing in MLX itself; mlx-native, MLX #3402 / #3789 (fusion / sync, not persistent) |
| 7 | Metal Shading Language specification 4.1 forward progress … atomic_wait (extended) | MSL PDF, Feature Set Tables PDF, progress-models paper |
| 8 | simdgroup_async_copy Metal undocumented AIR async copy | Philip Turner gist, ighoshsubho post, forum 794587 |
| 9 | decoupled fallback prefix sum Apple M1 forward progress … | Decoupled Fallback paper, Gridwise, forum 771118, Vello |
| 10 | philipturner metal-benchmarks dispatch latency … | dead end: no latency number in the snippets |
| 11 | ThunderMittens Hazy Research Apple Metal | Hazy blog 2024-11-28 |
| 12 | llama.cpp Metal megakernel OR persistent kernel … | BaseRT; no llama.cpp megakernel |
| 13 | "A20" Apple GPU family "Apple11" MTLGPUFamilyApple11 iPhone 18 | A20 Pro specs only; dead end on the family |
| 14 | FlashInfer persistent kernel … cooperative … | flash-comm paper; dead end on FlashInfer specifics |
| 15 | WWDC 2026 "What's new in Metal" persistent threadgroups … | WWDC26 guide; nothing on persistence |

Pages read:
| Page | Yield |
|---|---|
| Apple optimizeForPersistentKernel doc | read |
| forum 831017 | question only, 0 replies |
| arXiv 2610.31479 | PDF pp. 1-8 read |
| lithosai.com blog | barriers no cheaper than dispatch |
| mpk-apple README + docs/research/apple-gpu-probes.md + docs/design/design.md | probe table, design rationale |
| abhishek.it | megakernel −2.7 % |
| scratchy #118, #150 | read |
| vamsi metal-megakernel | toy |
| metal-perf #7 | plan only, no numbers |
| Hazy No Bubbles | read |
| MPK arXiv HTML | read |
| Cohere megakernels | read |
| forum 771118 | coherent(device) |
| Gridwise scan | Apple lock-up |
| HF BaseRT blog | read |
| MSL 4.1 PDF and Feature Set Tables PDF | downloaded, pdftotext, grepped |

Local reads: SDK headers (MTLPipeline.h, MTLTypes.h, MTLComputePipeline.h, MTL4ComputePipeline.h); Metal toolchain
`metal_atomic` / `metal_compute` / `metal_types`; lokinfer docs listed in §9.

### A.2 Apple11 follow-up (§10)
Web searches (31):
| # | Query | Yield |
|---|---|---|
| 1 | MTLGPUFamily apple11 documentation (extended) | MTLGPUFamily page; no apple11 detail page content; Feature Set Tables |
| 2 | Apple M6 chip MacBook Pro release 2026 GPU | newsroom 2026-10 and 2026-08, TechCrunch, MacRumors (no M6 Pro / Max) |
| 3 | M5 Pro M5 Max Apple11 … forward progress persistent kernel (extended) | scratchy #125, pie #819, splash #36, Asahi M5 page |
| 4 | Apple newsroom iPhone 18 Pro A20 Pro GPU … September 2026 | newsroom 2026-09, MacRumors, Notebookcheck |
| 5 | "Mac18,5" OR "Mac18,1" model identifier M6 | Apple Wiki Mac18,5 / 18,1 / 18,2, EveryMac |
| 6 | theapplewiki A20 Pro T8160 GPU AGX G19P | Apple Wiki A20 Pro = T8160; nothing on G19P (resolved locally instead) |
| 7 | WWDC26 session compute Metal forward progress OR persistent … (extended) | no Apple session; jitllm #89, AiDotNet #1451, arXiv 2611.17294, xgpui #198 |
| 8 | "atomic_wait" Metal shading language simdgroup spin lock GPU 2026 | dead end: forums only |
| 9 | "apple11" metal M6 supportsFamily true (extended) | splash #36 / #207, munim-metalkit, pie #819 |
| 10 | iPhone 18 Pro A20 Pro Metal GPU family Apple11 or Apple10 supportsFamily (extended) | dead end: specs only; no family stated anywhere |
| 11 | M6 Mac mini GPU compute benchmark MLX llama.cpp tokens per second | blog-level LLM numbers; MacRumors M6 / M5 Ultra GPU benchmarks |
| 12 | reddit OR news.ycombinator Metal persistent kernel forward progress … 2026 | no HN / Reddit threads; ringkernel-metal docs, capabilities page |
| 13 | "Compute shader forward progress guarantees" Metal (extended) | only the Feature Set Tables row; Vulkan-Docs #2233; progress-models paper |
| 14 | "persistent threadgroups" Metal Apple GPU | dead end: tile-shading "persistent threadgroup memory" only |
| 15 | MLX persistent kernel Metal "forward progress" OR "grid barrier" … (extended) | btb #27, MLX #4717 (unrelated), vllm-metal #188, arXiv 2610.31479 megakernel passage |
| 16 | Apple M6 GPU architecture new shader core what's new compute developers Metal | newsroom wording only; no compute detail |
| 17 | "T8152" Apple M6 | Apple Wiki T8152 → M6 |
| 18 | Apple M6 products list 2026 … | Mac mini, MacBook Pro 14, iMac (M6); Air / iPad Pro 2027 rumors |
| 19 | iPhone 18 standard A20 chip release date 2027 iPhone Duo … | non-Pro iPhone 18 rumored spring 2027 |
| 20 | new iPad mini October 2026 chip A20 Pro | support 149482: iPad mini (A20 Pro) |
| 21 | megakernel M6 OR Apple11 Metal persistent decode results (extended) | Rapid-MLX #3142, fak #8324, luce-megakernel; no M6 data |
| 22 | Metal grid barrier cost microseconds Apple M4 M5 relaxed atomics … | dead end: forums only |
| 23 | ggml llama.cpp metal MTLGPUFamilyApple11 M6 support PR | dead end: no llama.cpp Apple11 work found |
| 24 | "MTLForwardProgressUsage" | dead end: only the optimizeForPersistentKernel page |
| 25 | Apple GPU independent thread scheduling simdgroup divergence forward progress … | forums 672532 / 743710; no Apple statement |
| 26 | M5 Ultra Mac Studio Metal GPU family Apple10 supportsFamily | Apple Wiki: M5 Ultra G17D, family 10 |
| 27 | Metal 4.1 threadgroup_barrier memory_order relaxed acquire release … | forum 841598 (4.1 memory orders) |
| 28 | persistent kernel iPhone Metal iOS GPU spin wait watchdog … | forum anecdotes on the watchdog; no A-series numbers |
| 29 | Apple Vision Pro M5 chip GPU Metal family 2025 | Vision Pro uses M5 (→ Apple10) |
| 30 | Metal occupancy query resident threadgroups per GPU core register footprint … | WWDC22 10159 occupancy, dynamic caching; no query API |
| 31 | dependent matvec chain bandwidth loss Apple GPU M2 M4 Pro M3 Ultra … | arXiv 2610.31479 Fig. 8, M6 FFT paper 2609.32237 |

GitHub code searches (gh api search/code):
| Query | Hits / yield |
|---|---|
| forwardProgressUsage | 293: bindings, SDK mirrors, ipsw-diffs; no real user code |
| optimizeForPersistentKernel | 108: same; no real user code |
| recommendedPersistentThreadgroupsPerGrid | 107: same; no real user code |
| atomic_wait_explicit_simdgroup | 10: stambha inventory, GPUCompiler diffs |
| MTLGPUFamilyApple11 | 246: lithos probe files, floor, metalinfo, aminfer ADR 0021, tensorcore config |
| AGXMetalG19P, AGXMetalG18G, applegpu_g19p, applegpu_g18g, applegpu_g18p | driver / metallib presence by OS version: g18p already in iOS 26.2 (A19); g19p from iOS 27.0 (A20) |
| allowPersistentWithoutSF | 16: every AGX driver generation in macOS / iOS 27 |
| agx_forward_progress_mode | 49 |
| repo:jiazhihao/mpk-apple Apple11 | 0 |
| "M6" recommendedPersistentThreadgroupsPerGrid | 22: no M6 results |

GitHub files read via the API:
- Averyy/apple-dev-docs mtlgpufamily/apple11.md (mirror; no description);
- garvitsurana271/stambha metal_suite/availability.json (API inventory);
- tsotchke/tensorcore configs/apple_family_runtime.json (based on the 2026-05-21 tables: "No current public Apple
  MTLGPUFamilyApple11 contract exists");
- ipsw-diffs AGXMetalG14X and AGXMetalG18P diffs (persistent / forward-progress symbols);
- lithos-metal probes/results listing (M3 Pro, M3 Ultra, M5 Pro only).

Pages read end to end:
| Page | Yield |
|---|---|
| splash-public #36 | M5 Pro apple11 = no; M6 supports Apple11 |
| pie #819 | M5 Max apple11 = false |
| Apple newsroom 2026-08 (M6 + M5 Ultra) | read |
| Apple docs: MTLForwardProgressUsage, .simdGroupParallel, .weak, descriptor.forwardProgressUsage, pipelineState.forwardProgressUsage, recommendedPersistentThreadgroupsPerGrid, MTLContentionRelief | 7 pages |
| Apple newsroom 2026-10 (MacBook Pro M6) | read |
| jitllm #89 | M4 barrier 1.37-1.44 µs |
| AiDotNet #1451 | Metal has no cooperative launch; no numbers |
| arXiv 2611.17294 | not relevant |
| incoai/splash #207 | M6 Apple11 tests |
| scratchy #125 | no family-11 numbers; closed |
| Apple tech talk 111432 | intra-threadgroup sync only |
| blakecrosley.com | nothing relevant |
| ringkernel-metal docs | "no true persistent kernels" |
| WWDC26 Metal guide | session list |
| Rapid-MLX #3142 | read |
| fak #8324 | resident decode without a persistent kernel |
| TidBITS M6 | read |
| support.apple.com 149482 | read |
| Apple newsroom 2026-09 (iPhone 18 Pro) | read |
| Vulkan-Docs #2233 | read |
| arXiv 2609.32237 (M6 FFT) | PDF via pdftotext |
| arXiv 2610.31479 | re-read §2.3.5 / §2.3.6 / App. B.0.3 via pdftotext |

Dead ends: theapplewiki.com Mac_mini_(M6) (HTTP 403); NamuWiki Apple GPU page (HTTP 403); the capabilities page
(returns the same PDF).

Local, read-only:
- `/System/Library/Extensions` AGX kext Info.plists (plutil): AGXG18G → `gpu,t8152`; AGXG19P → `gpu,t8160`; AGXG17P →
  `gpu,t8140`; AGXG17G → `gpu,t8142`; AGXG17X → `gpu,t6050-6052`; AGXG14X → `gpu,t6020-6022`;
- lokinfer docs (`applegpu_g19p` = A20 Pro: docs/prof-lokinfer.md, worklog 2026-11-18);
- the Metal Feature Set Tables PDF metadata (created 2026-11-12).
