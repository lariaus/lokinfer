# Megakernels explained

What a decode megakernel is, why it can be faster than a chain of kernels, what it costs, and what that means for
lokinfer on Apple GPUs. Companion docs: [prior-art.md](prior-art.md) (who built what, measured results, every trick in
one table), [apple-gpus.md](apple-gpus.md) (Metal features, memory model, Apple-side prior attempts),
[testing-and-benchmarking.md](testing-and-benchmarking.md) (the test pyramid, failure modes, how to time them), and the
user's method doc [how-to-optimize-megakernels-experimental.txt](how-to-optimize-megakernels-experimental.txt).
Sources are listed at the end of [prior-art.md](prior-art.md). Statements marked **[inf]** are our inference; numbers
without a tag were measured and published by the project named next to them; **[lk]** = measured by lokinfer.

## 1. The idea in one paragraph

A normal inference engine runs one decode step (one new token) as a chain of kernels: for Llama-3.2-1B about 7 per
layer x 16 layers plus the embedding and the LM head, ~100-130 launches. Each kernel boundary is a full stop: the
GPU drains (the last blocks of kernel N finish while most cores sit idle), then ramps (kernel N+1's blocks start,
issue their first loads, wait a DRAM latency before any useful work). A **megakernel** is one long-lived kernel
("persistent": about one block / threadgroup per core, launched once per step or once per generation) that runs the
whole step itself. It walks a list of tasks (tiles of every op), and replaces kernel boundaries with fine-grained
dependency counters in device memory: a task waits only for the specific producer tiles it reads, and can start loading
its own weights before that wait, since weights never depend on the previous op. The memory system then streams
weights continuously across what used to be op boundaries.

## 2. Where the time goes at batch 1 decode

Batch-1 decode is memory-bandwidth bound: every step reads every weight once (plus the KV cache), and does ~2 FLOPs per
weight. So the speed of light is

    t_floor = (weight bytes read per step + KV bytes read) / sustained DRAM read bandwidth

Llama-3.2-1B f16: 2.4715 GB of weights per step (16 layers x 121.6 MB + the tied 128256 x 2048 LM head, 525 MB, read
once; the embedding table is not counted, one row is read), plus 32 KiB per context token of KV (16 layers x 8 KV heads
x 64 x 2 (K, V) x 2 B): 1.4 % of the bytes at 1024 tokens, 5.4 % at 4096 (Forge's byte model, arXiv 2609.12379).

A kernel chain loses time on top of that floor in four places:
1. **Launch / boundary fixed cost**: each dependent launch pays a host or front-end cost plus the drain + ramp of the
   memory pipeline. Forge measured 4.63 us per GEMV launch on an H100, 65-141 launches per token (301-653 us); Hazy
   estimated ~5 us stall per kernel, capping an H100 at ~770 forward passes / s against a ~1350 / s bandwidth limit.
2. **Tails / wave quantization**: the last wave of blocks of each op leaves cores idle (e.g. 512 blocks on 148 SMs:
   the last wave uses 68 of 148).
3. **Tiny ops** (norms, RoPE, attention at short context, residual adds, argmax) move almost no bytes but each still
   costs a full boundary: 17-21 % of the step in Forge's H100 traces.
4. **Serial dependency latency**: the next op cannot start any load until the previous op's last block has stored.

Not a major term: the intermediate activations round-tripping through memory (0.8-43 us per step, Forge).

## 3. How a megakernel removes those costs

| cost | megakernel answer | who does it |
|---|---|---|
| launches | one launch per step (or per generation, with the token loop on the GPU) | everyone |
| drain + ramp at op boundaries | issue the next task's weight loads **before** waiting on its input counter ("split barrier"); Hazy calls this "the most important scheduling idea in the kernel" | Hazy, Cohere, Zoo |
| coarse dependencies | per-tile / per-head counters: attention for KV head h waits only for the QKV tiles of head h; down-proj chunk c waits only for its gate/up chunk | Hazy, MPK, Cohere |
| tiny ops | fused into neighbours: RMSNorm recomputed by every consumer tile, RoPE + KV append in the QKV epilogue, SiLU x up in the gate/up epilogue, residual add in the O / down epilogues, argmax in the LM head | everyone |
| tails | tasks of the next op fill cores idle at the end of the current one (no global stop) | everyone |

What remains after a good megakernel is the **dependency chain itself**: each hop is a store, a counter increment, a
poll, and a reload of the activation. Hazy's B200 step (600 us) splits into 250 us of activation handoffs, 200 us of
compute, 30 us of exposed weight wait, 40 us of warp sync and 80 us of setup. With ~81 hops per Llama-1B step at ~2 us
each, the chain is the next floor.

## 4. The building blocks

- **Persistent grid**: as many threadgroups as can be co-resident (normally one per core); each loops over its share
  of the step's tasks. Correctness needs a **forward-progress / co-residency guarantee**: a threadgroup that spins on
  a counter must not block the producer from ever being scheduled. NVIDIA gives it through cooperative launch and
  one block per SM; on Apple GPUs it exists only from the Apple11 family on (see [apple-gpus.md](apple-gpus.md)).
- **Task list**: built once on the host for a fixed model and device (static), reused every token. Either a per-core
  queue of small fixed-size instructions run by an interpreter (`switch` on an opcode; Hazy: 32 x int32 per
  instruction, 8 opcodes for Llama), or one op table that every threadgroup walks, deriving its share from its index
  (Zoo; fewer descriptors). Position-dependent values (position, KV length) are read from device memory at run time, so
  the schedule never changes between tokens.
- **Dependency counters**: monotonic device-memory integers. A producer stores its outputs, makes them visible
  (fence), then increments the counter; a consumer polls until the counter reaches its target, fences, then reads.
  Never reset mid-step (epoch-tagged targets or zeroed once per launch). The memory ordering around them is the #1 bug
  source in every project (section 6).
- **Split barrier / weight prefetch**: a task's weight loads are issued before its input wait, so DRAM keeps streaming
  while the dependency resolves. On NVIDIA the weights land in shared memory through TMA / cp.async; on Apple (no async
  copy) they can only land in the waiting threads' own registers **[inf]**.
- **Fused epilogues / prologues**: RMSNorm statistics recomputed by each consumer (2048 MACs per tile is free next to
  the weight stream), RoPE on the Q / K tiles before they are written, the KV append, SiLU x up, residual adds with a
  single writer per output slice, argmax with integer keys.
- **On-GPU token loop** (optional): argmax and the next token's embedding on the GPU, so the host only reads tokens;
  worth ~0 at 20+ ms steps, useful for testing a long generation in one dispatch.

## 5. Pros and cons

Pros:
- Removes launch and boundary costs entirely; keeps the memory pipeline busy across op boundaries.
- Fine-grained dependencies let independent work overlap (attention of head 0 while QKV of head 7 still streams).
- Exact control of the whole step: fusion choices, order of tasks per core, cache-friendly ordering, fixed-order
  reductions (bitwise reproducible results).
- Biggest wins where steps are short and boundaries many: small models, fast GPUs, batch 1 (Hazy 1.5x SGLang and 2.5x
  vLLM on H100 for Llama-1B; MPK 1.2-1.7x; Cohere 1.58x over vLLM on an MoE).

Cons:
- One kernel's register budget is the max over every op it contains ("register-allocation lottery": never-run code
  moved a step from 1,481 to 2,005 us in the Zoo).
- Memory-ordering bugs are silent and rare (2.6 % wrong generations in Hazy issue #15; fixing them cost 4.9-9.2 %).
- Deadlocks when a code path forgets an arrival, or when co-residency is not guaranteed.
- Hard to profile: tools show one long bar; in-kernel timestamps become the main tool.
- Specific to one model, one device, often one context bucket: much more code per model than a kernel library.
- The gain shrinks as steps get longer (big models, slow memory): fixed costs become a small share.

## 6. The correctness traps (summary; details in testing-and-benchmarking.md)

1. Cross-core memory ordering: relaxed atomics + plain loads are not acquire / release; L1 / per-core caches may hold
   stale data. Every project hit it.
2. Co-residency / forward progress: more threadgroups than fit, or a platform without the guarantee, hangs or silently
   corrupts (Apple pre-Apple11 attempts: hangs on an M1 Max, wrong logits on a base M5).
3. Arrival-count drift: a path that skips an increment (e.g. 1-split attention) hangs every later consumer.
4. RoPE layout mistakes (five Forge kernels got RoPE wrong while being race-free).
5. Nondeterministic reduction order breaks bitwise comparisons; fixed-order sums restore them.

## 7. What this means for lokinfer's iPhone 1B **[inf] + [lk]**

- The A20 Pro (iPhone 18 Pro Max) reports Apple11 **[lk]** (docs/impl-notes/megakernels-apple-gpu-research.md): it
  is the first Apple GPU where a persistent kernel with in-kernel waits is legal; a probe ran 100 dependent ops in one
  persistent grid 100 times with no mismatch and no hang **[lk]**.
- lokinfer's current decode is already close to the bandwidth floor: C=128 20.08 ms vs 2.14 GB (certified LM head:
  6-bit screen + exact rescore) / 112 GB/s probed = 19.1 ms **[lk]**, with ~84 dependent dispatches per step.
- So the classic megakernel win (launch overhead: 20-45 % of an H100 step) is small here: ~84 boundaries x a few us =
  ~1-2 % of a 20 ms step. The real levers on the phone are (a) streaming without drain / ramp at every boundary,
  (b) keeping every core streaming during the latency-bound pieces (attention, norms, the LM head's tail), and
  (c) whether 112 GB/s is really the sustained peak (the GEMVs were seen reading at ~126 GB/s): the ceiling is
  set by a measured bandwidth, not a guess. The plan ([llama3-1b-iphone-plan.md](llama3-1b-iphone-plan.md)) measures
  these first.
- Outcome so far (K6 v12, 2026-12-14) **[lk]**: one persistent dispatch per step with the certified head inside: x1.002
  / 1.007 / 1.002 of the graph at C = 128 / 1536 / 8320, the step at 98.6 % of its DRAM floor (19.82 vs 19.55 ms at
  C = 128: layer bytes at 111.6 GB/s + the head's 206 MB + 0.28 ms fixed). On a phone whose graph already streams at
  the floor, a megakernel buys ~1 %, not the 20-45 % of datacenter GPUs; what is left are barrier drains (0.14 ms)
  and the per-token host turnaround (E2E).
- Final (K7, 2026-12-14) **[lk]**: the phone's DRAM delivers at most ~113 GB/s to any mix of readers (CPU + GPU
  together, 98 % of the 115.2 GB/s spec); the megakernel's loads stream at 111. The fastest possible 1B f16 decode
  is x1.04 (measured ceiling) to x1.06 (paper spec) faster than today: [theoretical-limits.md](theoretical-limits.md).
  The "~126 GB/s" above counted bytes the certified head never reads.
