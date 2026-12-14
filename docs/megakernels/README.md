# Megakernels in lokinfer (experimental)

A megakernel runs a whole decode step (or a whole generation) as one persistent GPU kernel instead of a chain of
dispatches. lokinfer's first one: **Llama-3.2-1B-Instruct f16 decode on the iPhone GPU (A20 Pro, Apple11)**, complete 2026-12-14
(user): forward pass x1.001-1.009 vs the per-op graph, E2E x0.996-1.074, the step within x1.04 of the measured DRAM
ceiling ([theoretical-limits.md](theoretical-limits.md)).
Experimental: its code lives apart from the rest of lokinfer, is not built by default, and its tests form their own
`megakernels` category that does not run by default.

| doc | what |
|---|---|
| [how-to-optimize-megakernels-experimental.txt](how-to-optimize-megakernels-experimental.txt) | the user's method doc (goals, ideas, test pyramid, process); read first |
| [megakernels-explained.md](megakernels-explained.md) | what a megakernel is, where the time goes at batch 1, building blocks, pros / cons, what it means for the iPhone 1B |
| [prior-art.md](prior-art.md) | Hazy, MPK, Cohere, Forge, Where-to-Cut, AMK, the Zoo, TileRT: designs, results, a 37-row tricks table mapped to Apple GPUs, what did not pay |
| [apple-gpus.md](apple-gpus.md) | Metal persistent kernels (Apple11 forward progress, atomics, fences, coherence), Apple-side attempts and measurements, the A20 Pro |
| [testing-and-benchmarking.md](testing-and-benchmarking.md) | failure modes, debugging methods, lokinfer's test pyramid, benchmark method |
| [llama3-1b-iphone-plan.md](llama3-1b-iphone-plan.md) | the implementation plan, milestones and status |
| [theoretical-limits.md](theoretical-limits.md) | how fast 1B f16 decode can possibly get on the A20 Pro: bandwidth + TPOT today vs theoretical (x1.04-1.06), research + phone experiments |

Related: [../impl-notes/megakernels-apple-gpu-research.md](../impl-notes/megakernels-apple-gpu-research.md) (the
2026-11-30 feasibility study and the A20 Pro persistent-kernel probe), the optimization diary
[../optimization-diaries/llama3-1b-megakernel-iphone-gpu.md](../optimization-diaries/llama3-1b-megakernel-iphone-gpu.md),
and the general kernel docs (docs/how-to-optimize-kernels.txt, docs/benchmarking.md, docs/profiling.md), which apply
to megakernels in full.
