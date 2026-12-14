# Megakernels: failure modes, testing pyramid, benchmarking

How megakernels break, how the published projects test and time them, and the pyramid lokinfer uses. Concepts:
[megakernels-explained.md](megakernels-explained.md); projects and sources: [prior-art.md](prior-art.md). **[inf]** =
our inference.

## 1. Failure modes

**Memory ordering / visibility (the most frequent bug class, usually silent):**
- A relaxed atomic increment plus a plain or volatile poll is not release / acquire. Hazy issue #15: 2.6 % of 1,000
  generations wrong on one H100, a canary run 93 / 100; the fix cost +4.9 %; issue #16 found 7 racing pairs in a
  4-token run, fix +9.2 %, full fences +15.5 %.
- Zoo: L1 is not coherent across SMs (100 % stale re-reads with default loads); weak loads on a sentinel poll 16-35 %
  stale on B200; a plain store not ordered before the later atomic made ~8 % of 600-token generations differ.
- AMK: a consumer's `atomicAdd(c, 0)` is relaxed although the header claims acquire; it only works because every
  buffer is written once per launch. Hazy #17: a page released before its LSE write (write-after-write).
- **[inf] Metal**: device atomics are relaxed by default; ordering comes from `atomic_thread_fence` with
  `mem_flags::mem_device` and `thread_scope_device` (MSL 3.2+ / 4), and data written by another threadgroup may need
  `coherent(device)` buffers on the reading side. lokinfer's persistent probe uses exactly that pattern (fence +
  relaxed fetch_add on the producer side, relaxed poll + fence on the consumer side, `coherent(device)` activations).
  It must be stress-tested on the device, not assumed ([apple-gpus.md](apple-gpus.md)).

**Deadlock / hang:**
- Every path must arrive on every counter it owns (Cohere: a 1-split attention path skipped its combine barrier ->
  hang; minimum 2 splits). Counter targets drift when one opcode changes its tile count.
- Queue order: a consumer queued before its producer on the same core, or a cross-core queue inversion (AMK's validator
  misses it). Safe rule: every per-core queue is a subsequence of one global topological order.
- Co-residency: more threadgroups than can be resident, or a register increase that drops occupancy (MPK: 166 -> 255
  registers broke co-residency), or a platform without forward progress (Apple pre-Apple11: hangs, wrong logits).
- Counters left over from a hung or aborted launch (Cohere's persistent generation counter).

**Numerics:**
- RoPE is a top bug site: "a race-free schedule alone does not establish correctness of the rotary embedding, as five
  kernels in our experiments show" (Forge). Hazy permutes q / k rows so RoPE pairs are adjacent and asserts it.
- Nondeterministic reduction order (store-add, float atomics) makes bitwise comparisons impossible; fixed-order sums
  restore them (Zoo).
- f16 (not bf16) has a 5-bit exponent: keep sums of squares and accumulators in f32 **[inf]**.

**Performance traps:**
- One kernel's register budget is the max over all its ops; never-run code changed a step by 35 % in the Zoo
  ("register-allocation lottery"). Re-measure after every structural change, never trust a single build.
- Descriptor structs copied to thread stacks (Zoo: 5.2 vs 0.8 us per empty op); noinline helpers +4.5 % each.
- A barrier before every GEMM with no cross-task prefetch leaves the weight stream idle at each boundary (MPK code).
- Under a full memory stream, every small access waits in the same queue: a resident load 3 us, an atomic 2.3 us, a
  store + fence 10-13 us vs 0.2-0.45 us when quiet (Zoo).
- Hot spinning steals bandwidth; sleeping too long adds latency (AMK backoff: up to 4 us late).

## 2. Debugging methods

- **In-kernel timestamps** per task / phase (Hazy `clock64` slots, Cohere's profiler to Perfetto, MPK per-task
  begin / end, the Zoo's per-phase work / wait / span / imbalance). Tools show a megakernel as one bar.
  **[inf] Metal**: no global timer in MSL; options are a logical clock (atomic ticket counter), per-task order logs, and
  `MTLCounterSampleBuffer` timestamps at dispatch / stage boundaries (A20: `GPUTimestamp` only, lokinfer probe 12-11).
- **Skeleton runs**: interpreter with no-op tasks (fixed cost alone), constant weights, counters off ("barrier mode")
  to time ops apart.
- **Op slicing**: run up to / from task N, one layer alone, null counter pointers to run one op in isolation.
- **Poisoning / canaries**: fill the KV cache past the current length with large noise (logits must not change); fill
  intermediates with a sentinel value (1e4) to expose reads before writes.
- **Race hunting**: repeated generations compared token by token (Hazy #15: 1,000 generations), soak runs, strict
  counter targets (equality) turning over-counts into hangs, bounded spins that write the counter name and value on
  timeout.
- **Microbenchmarks of each primitive** on the target device: stream bandwidth, counter barrier, handoff latency,
  pointer-chase latency.
- **Ledger discipline**: write the hypothesis and expected number before the result, one idea per version, interleaved
  A/B on the same device, bitwise identity as the default acceptance for pure speed changes (Zoo, Forge).

## 3. The testing pyramid lokinfer uses (all in the `megakernels` pytest category, not run by default)

Run them by path: `pytest tests/megakernels --run-megakernels` (Mac) and the same with `--device=iphone` (the
LokiHost build has the megakernels). `-m megakernels` alone selects nothing. Mac GPUs have no persistent support, so
the Mac runs one threadgroup and one layer per dispatch by default (a whole step per dispatch hit the GPU watchdog
under load, 2026-12-14).

Cheapest first; a level runs only when every level below passes. Shapes are the same at every level (the plan's
decode contexts), never random ones.
1. **Static schedule validator** (host, no GPU): every counter target satisfiable and reached by exactly the declared
   producers; no cycle; every read of a buffer happens after its producer's counter; per-core queues follow one global
   topological order; counter indices unique per step. Fails only on a certain violation.
2. **Primitive tests on the device**: counter barrier / handoff stress test (canary values, millions of handoffs,
   stale-read count must be 0), co-residency (all threadgroups check in), bounded-spin timeout path.
3. **Per-task tests** vs the existing lokinfer kernels / NumPy references (one task type at a time: GEMV slice,
   attention head, RMSNorm + GEMV, LM-head slice + argmax).
4. **Reference VM**: the same task list executed op by op on the CPU (NumPy), with the same decomposition and counter
   assertions; checks the schedule, not races.
5. **One layer** with reference inputs vs the lokinfer per-op graph's layer (tolerance + max error).
6. **Forward pass** (one decode step) vs the per-op lokinfer graph at every plan context: logits / token, KV rows
   written (bitwise where the arithmetic is the same), KV poisoned past the length.
7. **Bitwise repeatability**: the same input twice -> identical outputs (fixed-order reductions).
8. **E2E greedy tokens** vs the reference engine on the scenario prompts (prefill by lokinfer's normal path, decode by
   the megakernel): identical greedy tokens, with lokinfer's near-tie rule.
9. **Long free runs and soak**: 1,000+ greedy tokens; many repeated generations, compared stream by stream.
10. **Critic review** (the user's doc): an independent reviewer checks the kernel against the rules (no loopholes, no
    special-casing of test inputs).

## 4. Benchmark method

- Declare the timing scope (kernel only | decode step | E2E TPOT) and never mix them (Forge).
- Decode only, as the user's doc asks: synthetic or prefilled KV at the plan's contexts, time decode steps only. A slope
  over two run lengths removes fixed costs (Forge: t = (t(80) - t(16)) / 64).
- MBU against a **measured** bandwidth peak (a read-only streaming kernel on the same device), with the tied LM head
  counted once and the embedding table not counted. Reject any time below the physical floor (AMK caught a bogus
  87.6 us against a 695 us floor).
- Interleave candidate and incumbent in one process (lokinfer's rule: alternate A B A B, record thermal state per row,
  never wait for cool-downs), median of round medians, keep only if >= 1 % faster after repeats.
- lokinfer's own rules apply in full: docs/how-to-optimize-kernels.txt, docs/benchmarking.md, docs/profiling.md,
  docs/prof-lokinfer.md (GPU time, dependent chains for short calls, sanity checks that time scales with work).
- **E2E on the phone (measured in K5, 2026-12-14):** engine *blocks* (all scenarios of engine A, then all of B), even
  with a cool-down before each block, cannot compare a megakernel and the per-op graph that are ~0.5 % apart: a phone
  that ran for ~1 h reaches `serious` within minutes of any wait, so the second block's identical prefill ran 13-57 %
  slower and its TPOT up to 40 % higher. Running both pipelines in one host session (the megakernel folder shares the
  graph's weight files: memory-mapped once) and timing every request as an A/B pair with alternating order gave
  19.62 ± 0.02 vs 19.68 ± 0.00 ms TPOT on chat-short, with the tokens identical. Paired interleaving is the
  same idea as Google Benchmark's random interleaving (~40 % less run-to-run variance by its own data).
- E2E TTFT of the second request of a pair is higher (~41 vs ~32 ms on chat-short: the first request after switching
  pipelines); alternating the order makes it symmetric, but read TTFT gaps between paired engines with that in mind.
