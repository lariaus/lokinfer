# Optimization diaries

> **Before any kernel work, read [how-to-optimize-kernels.txt](../how-to-optimize-kernels.txt)** (the user's kernel optimization checklist).

**Done means the recorded results meet the goal on every card.** A phase or perf item is complete only when the recorded result pages (perf/e2e.html, perf/results.html) show the goal met on every cell (for a "beat the references" goal: lokinfer #1 on every scenario / case, by a clear margin). Before marking anything done, open the page, quote its #1 counts and compare them with the goal. Side measurements, roofline or "hardware limit" arguments and "no levers left" never substitute; if blocked, say so and ask. (2026-11-30: the Llama 3 E2E phase was closed while perf/e2e.html showed the Mac card at 2 / 6, and had to be reopened.)

A diary is a dated log of every optimization experiment on one subject: what was tried, how it was measured, the
numbers, and the decision. Its job is memory: before trying an idea, read the diary and skip what already failed
(or know exactly what would have to be different to retry it). Started 2026-11-13 (user request).

## Which file

One file per subject, named `<subject>.md`:

| kind | name | example |
|---|---|---|
| a model on a device (whole-model work: settings, paths, fusion, end-to-end A/Bs) | `<model>-<dtype>-<device>.md` | `qwen3-asr-f16-iphone-gpu.md` |
| a kernel family (kernel-level variants, tiles, loads, layouts; any device) | `kernel-<family>.md` | `kernel-decode-attention.md` |
| the runtime / compiler (replay, commit strategy, residency, encode) | `runtime-<topic>.md` | `runtime-gpu.md` |
| an E2E text pipeline of a model on a device (loop, sampling placement, KV policy, scenarios) | `<model>-e2e-<dtype>-<device>.md` | `llama3-8b-e2e-f16-mac-gpu.md` |
| a pipeline component shared across models (tokenizer, sampler, KV cache, generation loop, detokenizer) | `pipeline-<component>.md` | `pipeline-sampler.md` |

An experiment that is about one kernel goes in the kernel diary; the model diary then gets a one-line pointer only if
it changed the model's numbers or settings. Create a new file when a subject has no diary yet; split a file when it
mixes two devices or two kernel families. Every file starts with a short "current state" paragraph (what runs today,
how close to the limit it is) and keeps it up to date.

## Entry format

Newest entries at the bottom, one `##` heading each:

```
## 2026-11-13 · <what was tried> · <kept | reverted | opt-in | bounded, not built | closed>
- Idea: the hypothesis and where it came from (paper, project, profile).
- Method: how it was measured (tool, cases, alternating rounds, in-model or isolated; build verified live?).
- Result: the numbers (both sides, units, noise level).
- Decision: what stays, and "retry only if ..." (what would have to change for a different outcome).
- Refs: todo item, commit-free code paths, impl notes, sources.
```

Write numbers, not adjectives. Record failures with the same care as wins: they are the main reason the diary
exists. An entry is written right after the experiment's decision, not at the end of the day.

## When to use them

- Before starting an optimization step: read the subject's diary (and the kernel diaries it touches).
- After every experiment that produced a decision (including "no gain" and "bounded, not built"): add an entry.
- When a tuned setting changes (models/<model>/runtime_options.json): add an entry with the before / after.

## How they relate to the other docs

- `docs/todo.md`: the plan and status per item (I4.xx ids); the diary entry links the id.
- `docs/worklog.md`: chronological, all work, with wall times; the diary is per subject and keeps only experiments.
- `docs/model-inference-optimization-guide-details.txt`: per guide section, the synthesized knowledge and advice;
  the diaries hold the raw experiment trail it is built from.
- `docs/impl-notes/`: long research write-ups and designs; a diary entry links them instead of repeating them.

## Files

| file | subject |
|---|---|
| [kernel-decode-attention.md](kernel-decode-attention.md) | decode attention (T = 1), incl. the GQA group size (2026-11-17) |
| [kernel-prefill-attention.md](kernel-prefill-attention.md) | prefill attention |
| [kernel-f16-gemv-gemm.md](kernel-f16-gemv-gemm.md) | f16 GEMV / GEMM on [N, K] weights (Mac steel, iPhone tensor / thin) |
| [kernel-w12-gemm-gemv.md](kernel-w12-gemm-gemv.md) | 12-bit lossless weights |
| [kernel-q8-gemm-gemv.md](kernel-q8-gemm-gemv.md) | 8-bit and 4-bit (MLX affine) GEMV / GEMM / certified LM head (2026-11-17; 4-bit from 2026-11-18) |
| [runtime-gpu.md](runtime-gpu.md) | GPU runtime: commits, residency, replay, encode |
| [kokoro-f32-mac-gpu.md](kokoro-f32-mac-gpu.md) | Kokoro-82M f32, Mac GPU |
| [qwen3-asr-f16-mac-gpu.md](qwen3-asr-f16-mac-gpu.md) / [-iphone-gpu](qwen3-asr-f16-iphone-gpu.md) / [-iphone-cpu](qwen3-asr-f16-iphone-cpu.md) | Qwen3-ASR-1.7B f16 |
| [llama3-f16-mac-gpu.md](llama3-f16-mac-gpu.md) | Llama 3.1 8B f16, Mac GPU (port 2026-11-15; early 1B iPhone entries too) |
| [llama3-f16-iphone-gpu.md](llama3-f16-iphone-gpu.md) | Llama 3.2 1B f16, iPhone GPU (2026-11-17) |
| [llama3-q8-mac-gpu.md](llama3-q8-mac-gpu.md) | Llama 3.1 8B 8-bit, Mac GPU (port 2026-11-17) |
| [llama3-q8-iphone-gpu.md](llama3-q8-iphone-gpu.md) | Llama 3.2 3B 8-bit, iPhone GPU (port 2026-11-17) |
| [llama3-q4-mac-gpu.md](llama3-q4-mac-gpu.md) | Llama 3.1 8B 4-bit, Mac GPU (port 2026-11-18) |
| [llama3-q4-iphone-gpu.md](llama3-q4-iphone-gpu.md) | Llama 3.2 3B 4-bit, iPhone GPU (port 2026-11-18) |
| [llama3-q80-mac-gpu.md](llama3-q80-mac-gpu.md) | Llama 3.1 8B Q8_0 (GGUF), Mac GPU (port 2026-11-19) |
| [llama3-q80-iphone-gpu.md](llama3-q80-iphone-gpu.md) | Llama 3.2 3B Q8_0 (GGUF), iPhone GPU (port 2026-11-19) |
| [llama3-q4km-mac-gpu.md](llama3-q4km-mac-gpu.md) | Llama 3.1 8B Q4_K_M (GGUF), Mac GPU (port 2026-11-19) |
| [llama3-q4km-iphone-gpu.md](llama3-q4km-iphone-gpu.md) | Llama 3.2 3B Q4_K_M (GGUF), iPhone GPU (port 2026-11-19) |
| [llama3-mxfp8-iphone-gpu.md](llama3-mxfp8-iphone-gpu.md) | Llama 3.2 3B MXFP8 (MLX microscaling), iPhone GPU (port 2026-11-28) |
| [llama3-mxfp4-iphone-gpu.md](llama3-mxfp4-iphone-gpu.md) | Llama 3.2 3B MXFP4 (MLX microscaling), iPhone GPU (port 2026-11-28) |
| [pipeline-tokenizer.md](pipeline-tokenizer.md) | E2E pipeline: the tokenizer (shared across models) |
| [pipeline-audio-frontend.md](pipeline-audio-frontend.md) | E2E pipeline: the audio front end (decode, resample, log-mel, streaming) |
| [llama3-8b-e2e-f16-mac-gpu.md](llama3-8b-e2e-f16-mac-gpu.md) | Llama 3.1 8B f16 E2E pipeline, Mac GPU |
| [llama3-1b-e2e-f16-iphone-gpu.md](llama3-1b-e2e-f16-iphone-gpu.md) | Llama 3.2 1B f16 E2E pipeline, iPhone GPU |
