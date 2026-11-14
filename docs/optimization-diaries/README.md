# Optimization diaries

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
