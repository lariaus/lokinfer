# Level 1 + 2 scorecard -- Qwen3-ASR-1.7B f16, iPhone GPU (iPhone 18 Pro Max), lokinfer vs the fastest reference

S10 / S11 of docs/impl-notes/qwen3-asr-e2e-plan.md. L1 was closed by the user on 2026-12-11 at 23:05 ("good enough").
L2 was recorded on 2026-12-12. lokinfer runs only its own kernels. The references run in their own apps on the phone.

## Level 1: kernels at every E2E shape (vs MLX Swift)

### Method
- Cells: bench/l1/iphone_cells.py. These are the Mac cells (bench/l1/qwen_cells.py: every traced shape of every E2E
  scenario) minus clip-20min, which runs on the Mac only. The total is 775 cells.
- Race: bench/l1/run_iphone.py.
  - lokinfer runs through bench/external/iphone_kernel_race.py (LokiHost).
  - MLX Swift runs through KernelBench.swift (lokinfer-baselines/llama3-mlx-swift).
  - Both use the same case names and are timed on the phone's clock.
  - Each chunk of cases runs back to back (one MLX app launch + one lokinfer run), and the order alternates per chunk.
- Small ops race as dependent chains, because MLX Swift has no GPU timestamps:
  - GEMMs: 8 calls;
  - decode attention: 32 calls;
  - prefill / window attention: 4 calls;
  - emb / scatter / addpos / rms: 8 calls.
  Single calls on an idle GPU run at low clocks and gave false losers (see the playbook).
- Rows count only when both sides ran at thermal state nominal or fair. A cell's score is the median ratio of its rows.
  Later race files override earlier ones, and rows of reverted rules are voided.
- Per-cell results: perf/l1/qwen3asr-iphone-l1.jsonl (`ratio_ours_over_mlx` < 1 = lokinfer faster; `speedup` = 1 / ratio).

### Final scorecard (2026-12-11 23:05)

**L1 iPhone: 765 / 775 won** | speedup vs MLX Swift: min 0.94 / avg 1.33 / geomean 1.29 / max 3.57

| op | won / cells | speedup range vs MLX | losers (shape speedup) |
|---|---|---|---|
| addpos (encoder) | 14 / 14 | 1.06 .. 3.57 | - |
| cnn (encoder) | 14 / 14 | 1.51 .. 2.94 | - |
| down | 84 / 87 | 0.94 .. 1.99 | 88 0.94, 90 0.96, 1167 0.98 |
| emb | 85 / 86 | 0.97 .. 2.61 | 508 0.97 |
| embdev | 1 / 1 | 2.53 | - |
| fc1 (encoder) | 18 / 18 | 1.03 .. 1.47 | - |
| fc2 (encoder) | 18 / 18 | 1.02 .. 1.79 | - |
| gateup | 87 / 87 | 1.00 .. 2.04 | - |
| lmattn | 94 / 94 | 1.00 .. 3.14 | - |
| o | 87 / 87 | 1.01 .. 2.00 | - |
| o (encoder) | 18 / 18 | 1.07 .. 1.50 | - |
| proj1 (encoder) | 18 / 18 | 1.01 .. 1.67 | - |
| proj2 (encoder) | 18 / 18 | 1.00 .. 1.26 | - |
| qkv | 81 / 87 | 0.97 .. 1.69 | 200 0.98, 1167 0.99, 1459 0.97, 1473 0.97, 1872 0.99, 2048 0.98 |
| qkv (encoder) | 18 / 18 | 1.03 .. 1.94 | - |
| qkvattn (encoder) | 18 / 18 | 1.00 .. 2.72 | - |
| rmshead | 1 / 1 | 1.85 | - |
| scatter | 91 / 91 | 1.01 .. 3.25 | - |

The 10 open losers are all within 6 %: LM qkv at 1024+ rows, and LM down at thin and 1167 rows.

There is one lead that is not shipped because it was never raced: MPS off at LM 1024+ rows. The g58 tune measured it
at down x0.91-0.94, o x0.93-0.99, and unfused qkv 1459 x0.95. The diary qwen3-asr-f16-iphone-gpu.md has the history
of each rule.

## Level 2: forward pass at every shape (vs the fastest reference per shape)

### Method
- Driver: bench/l2/qwen_iphone_fwd.py. It uses the 38 cells of the Mac L2 list (bench/l2/qwen_fwd.py), minus
  clip-20min (iPhone KV cap).
- Blocks: clip, ctx, and live. In each block every engine gets one launch, the order rotates, there is a 30 s settle,
  and the thermal state is recorded.
- Each cell races its fastest recorded references (from the S7 E2E record):

  | cells | references |
  |---|---|
  | encoder; prefill < 1000 rows | MLX Swift |
  | prefill >= 1000 rows | MLX Swift, Core ML, Core AI |
  | decode | llama.cpp Metal, MLX Swift |

- A ctx decode at context C is raced as the clip decode at C (same work). A live tail of R rows at position 9 is
  raced against a reference prefill of R rows.
- Rows: perf/l2/qwen3asr-iphone-l2.jsonl.

### Result (2026-12-12)

**L2 iPhone: 38 / 38 won** | speedup vs best ref: min 1.004 / avg 1.19 / geomean 1.16 / max 2.11

| pass | speedup vs best ref |
|---|---|
| encoder | 1.44 - 2.11x (MLX Swift) |
| prefill | 1.03 - 1.21x (MLX Swift was faster than Core ML / Core AI on every long prefill) |
| live tails | 1.02 - 1.15x |
| decode | 1.004 - 1.04x (llama.cpp Metal / MLX Swift; bound by weight reads, so every engine is close) |

The thinnest cells are decode s2 @51 (1.004x vs llama.cpp Metal), prefill s2 (1.03x), and the 44-row tail (1.02x).

## Level 3 (E2E)

perf/e2e-results.json, session 2026-12-12T19-37-40: lokinfer is #1 on 11 / 11 iPhone cards for both TTFT
(1.56 - 2.88x) and TPOT (1.15 - 1.20x).
