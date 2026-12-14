# Theoretical limits of 1B f16 decode on the iPhone (A20 Pro)

How fast can a Llama-3.2-1B f16 decode step possibly get on the iPhone 18 Pro Max GPU, and how far is lokinfer's
megakernel from it? Research + experiments, 2026-12-14 (phase K, step K7). Tags: [lk] measured by lokinfer,
[ext] published elsewhere, [inf] inference.

## 1. The answer

**Memory bandwidth (GB/s)**

| today | theoretical | speedup |
|---|---|---|
| 108.5 | 115.2 | x1.06 |

**TPOT (ms per token)**

| scenario | today | theoretical | speedup |
|---|---|---|---|
| chat-short | 19.85 | 18.70 | x1.06 |
| answer-long | 19.98 | 18.85 | x1.06 |
| balanced | 20.16 | 18.99 | x1.06 |
| multiturn-warm | 20.19 | 19.02 | x1.06 |
| prompt-long | 20.48 | 19.25 | x1.06 |
| prompt-xl | 22.37 | 21.00 | x1.07 |

- "Today" = the megakernel's recorded decode step (perf/megakernels/k6-v12-fwd-iphone-2026-12-14.jsonl, host-timed per
  call, at the scenario's mean decode context), and its effective bandwidth (2.15 GB / 19.82 ms at C = 128).
- "Theoretical" = bytes read per token / 115.2 GB/s, the paper peak of the memory (section 2).
- The measured deliverable ceiling is **113.3 GB/s** (section 3): against it the reachable speedup is **~x1.04**.
- lokinfer's per-op graph runs within ~0.5 % of the megakernel at every context, so the same bound applies to it.
- With plain f16 weights (the same bytes as the reference engines) and one token per step, nothing on this phone can
  decode more than ~4-6 % faster than lokinfer does today.

## Why phase K stopped here (user, 2026-12-14)

The user's goal for the megakernel was a large speedup like the 20-60 % megakernels give on NVIDIA GPUs. The
measurements show that is not possible on this phone: the decode step is already at the memory's hardware limit, and
the most any implementation could still gain is ~x1.04 (measured ceiling) to x1.06 (paper spec). In the user's words:
"going after just x1.06 isn't worth it for me. I was hoping megakernels to give huge perf improvement, like on nvidia
gpus, and that's not the case apparently, and it's HW limits." The experiment was closed as complete with the recorded
results (forward pass x1.001-1.009 vs the per-op graph, E2E x0.996-1.074).

## 2. Research: the theoretical peak

| source | what it says | kind |
|---|---|---|
| Apple (announcement) | A20 Pro: "+50 %" memory bandwidth over A19 Pro; no GB/s, bus width or memory type | claim |
| TechInsights teardown | "Preliminary analysis points to a 96-bit LPDDR5X interface" | teardown (preliminary) |
| Notebookcheck, MacRumors, iClarified | 96-bit LPDDR5X, up from 64-bit on A19 Pro | leaks |
| A19 Pro | 64-bit LPDDR5X-9600 = 76.8 GB/s | published spec |
| arithmetic | 76.8 x 1.5 = 96 bit x 9600 MT/s / 8 = **115.2 GB/s** | [inf] |
| other leaks | 96-bit LPDDR5X-8533 = 102 GB/s; ~85 GB/s (back-computed from M6) | leaks, ruled out: we measure 112-113 |
| LPDDR6 rumours | 96-bit LPDDR6 | not confirmed by the teardown |

What other Apple chips reach against their spec [ext]: M2 Pro > 200 of 204.8 GB/s (~98 %, Chips and Cheese), M4
~100 of 120 GB/s (arXiv 2502.05317), M4 Max GPU 408 of 546 GB/s, MLX M = 1 GEMV ~80 % on M1 Pro. 93-98 % is what
good streaming code gets.

## 3. Experiments on the phone

All with `bench/kernels/stream_probe.mm` (LokiHost `--run-stream-probe` / `--run-stream-mix`; Mac CLI with
`-DLK_STREAM_MAIN` for a compile check only), GPU time, 1 GiB hash-filled buffers (no cache can hold them).

1. **Access-pattern sweep** (68 read patterns x 30 rotated rounds, 0 errors; raw
   perf/megakernels/k7-stream-probe-iphone-2026-12-14.jsonl) [lk]:

   | pattern | GB/s |
   |---|---|
   | best: 32 B per lane grid-stride, 1 M threads | 112.0 |
   | 1 MiB chunks round-robin over the threadgroups | 111.9 |
   | the megakernel's GEMV pattern: one simdgroup per 4 / 16 KiB row, 112 simdgroups | 111.0 |
   | worst: 8 B per lane, 3,584 threads, 1 load in flight | 102.9 |
   | 32 dependent dispatches at the 1B layer op sizes | 110.2 |
   | SLC: re-reading a 4-16 MiB working set / >= 64 MiB | ~190-207 / 110 |

   The megakernel's loads are within 0.9 % of the best pattern; the system cache is only ~1.9x DRAM and holds
   ~16-24 MiB, far from the 2.15 GB a token reads.

2. **Is the GPU the limit, or the DRAM?** CPU threads and the GPU stream at the same time (3 s windows x 3 rounds; raw
   perf/megakernels/k7-stream-mix-iphone-2026-12-14.jsonl) [lk]:

   | reader | GB/s |
   |---|---|
   | GPU alone | 111.2 |
   | CPU alone, 6 threads | up to 112.6 |
   | GPU + 1-2 CPU threads together | 112.1-113.3 |
   | GPU + 6 CPU threads | 98.5 (contention) |

   A second, unrelated client hits the same ceiling and the sum never passes ~113 GB/s: the limit is the memory
   itself, **113.3 GB/s = 98 % of 115.2**. A faster part (LPDDR5X-10667, 128 GB/s) would leave 12 % unused by both
   clients: ruled out in practice.

## 4. Bytes per token

- Weights of the 16 layers + the certified LM head's screen: 2.146 GB per token (the head reads a 6-bit screen of the
  128,256 x 2,048 matrix, then rescores a few exact rows), plus 32 KB of KV per context position (16 layers x 8 KV
  heads x 64 x K + V x 2 B).
- Theoretical step at context C = (2.146 GB + 32,768 B x C) / bandwidth.
- At C = 128: 19.27 ms at 111.6 GB/s, 18.98 ms at 113.3, 18.66 ms at 115.2; today 19.82 ms per call (incl. ~0.27 ms
  of host submit / wait per call, mostly overlapped during generation: E2E TPOT chat-short 19.58 ms).

## 5. Why the 20-60 % megakernel gains of datacenter GPUs do not transfer

- On an H100 a 1B decode step is ~1 ms: one layer GEMV takes 3-20 us, about the same as a kernel boundary (drain +
  ramp + launch, ~5 us), and ~100 boundaries cost 0.3-0.65 ms, 30-60 % of the step. A megakernel removes most of it.
- On the A20 Pro DRAM is ~30x slower: the same GEMVs take 75-600 us, the boundaries cost about the same few us, so
  ~100 boundaries are < 2 % of a ~19.5 ms step. Saturating the memory also needs only ~50-60 KB in flight (112 GB/s x
  ~0.5 us) instead of ~2 MB: a new kernel reaches full bandwidth almost at once.
- lokinfer's graph already fuses the norms / RoPE / residuals into the GEMVs and encodes the whole token into one
  command buffer, so its overhead above the byte floor is ~0.34 ms (1.7 %); the megakernel's is ~0.27 ms.

## 6. What is NOT counted as a speedup

- Fewer bytes than plain f16: lossless weight formats (w12), quantization, or hardware texture compression of the
  weights. The scorecard rule is plain f16, the same bytes as the reference engines (user, 2026-12-01).
- Changing the decoding algorithm: a multi-token speculative verify pass (prompt-lookup drafts verified greedily) was
  studied offline and dropped (user, 2026-12-14): its gain comes from drafting, not from the megakernel, and the
  per-op graph could do the same.

## Sources

- [TechInsights: Apple A20 Pro analysis](https://www.techinsights.com/blog/apple-a20-pro-tsmc-2nm-processor-analysis)
- [Notebookcheck: A20 Pro, 50 % more memory bandwidth](https://www.notebookcheck.net/Apple-A20-Pro-debuts-with-7-core-GPU-32-core-Neural-Engine-and-50-more-memory-bandwidth.1395027.0.html)
- [note.com: the A20 Pro's 50 % bandwidth increase (115.2 GB/s arithmetic)](https://note.com/ktcrs1107/n/ne15e62302247?hl=en)
- [wccftech: 96-bit memory report](https://wccftech.com/apples-a20-pro-to-break-a-13-year-convention-with-the-96-bit-lpddr6-but-pinches-pennies-on-the-iphone-18-pro-duos-nand-as-a-counter/)
- [Wikipedia: Apple A19 (A19 Pro LPDDR5X-9600, 76.8 GB/s)](https://en.wikipedia.org/wiki/Apple_A19)
- [arXiv 2502.05317: Apple vs. Oranges (M-series measured bandwidth)](https://arxiv.org/html/2502.05317v1)
- [Chips and Cheese: Apple M2 Pro iGPU](https://chipsandcheese.com/2023/10/31/a-brief-look-at-apples-m2-pro-igpu/)
- lokinfer: perf/megakernels/k7-*.jsonl, docs/megakernels/apple-gpus.md, the diary
  docs/optimization-diaries/llama3-1b-megakernel-iphone-gpu.md (K7).
