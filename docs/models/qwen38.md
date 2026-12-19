# Qwen3.8 27B (UD-Q5_K_M GGUF) on lokinfer, Mac GPU

`unsloth/Qwen3.8-27B-GGUF` / `Qwen3.8-27B-UD-Q5_K_M.gguf`: the text decoder of Qwen3.8 27B, forward pass on the Mac
GPU (M2 Max, 30 GPU cores). Plan, status and the step-by-step port: `docs/impl-notes/qwen38-27b-port-plan.md`; every
optimization experiment (kept and rejected): `docs/optimization-diaries/qwen38-27b-q5km-mac-gpu.md`; the Level 1
kernel record: `perf/l1/qwen38-mac-l1.jsonl` (`python bench/external/l1_summary.py perf/l1/qwen38-mac-l1.jsonl`).
Status (2026-12-19, perf goal met, user-confirmed): Level 1 recorded 154 / 154 cells ahead of MLX (geomean 0.753);
Level 2 recorded 8 / 8 cases ahead of the fastest reference (perf/results.html, table below). Forward pass only (no E2E).

| Level 2 case (Mac GPU) | lokinfer ms | fastest reference | ms | lokinfer / ref |
|---|---|---|---|---|
| prefill 16 | 201.8 | MLX | 252.2 | 0.800 |
| prefill 128 | 1003.0 | MLX | 1315.8 | 0.762 |
| prefill 512 | 3653.9 | MLX | 4890.3 | 0.747 |
| prefill 2048 | 14094.8 | llama.cpp | 21667.4 | 0.651 |
| decode C=128 | 91.7 | MLX | 119.9 | 0.765 |
| decode C=1024 | 89.4 | MLX | 120.8 | 0.740 |
| decode C=4096 | 89.4 | MLX | 124.6 | 0.718 |
| decode C=16384 | 99.8 | MLX | 132.3 | 0.754 |

Both engines in one session, ours / ref / ref / ours, each case timed after 6 s of back-to-back calls (the sustained GPU
clock, see "Measuring this model").

## The model

| | value |
|---|---|
| layers | 64: every 4th layer (3, 7, ..., 63) full attention (16), the rest Gated DeltaNet (48) |
| hidden | 5120; RMSNorm eps 1e-6 |
| attention layers | 24 query / 4 KV heads, head dim 256, q / k per-head RMSNorm, partial RoPE (64 of 256 dims, theta 1e7), output gate `o * sigmoid(gate)` (q_proj emits [q, gate] per head), scale 1/16 |
| GDN layers | 16 key / 48 value heads, head dims 128; qkv projection -> causal conv1d (kernel 4) + SiLU -> L2-normed q / k, delta-rule recurrence with gates beta = sigmoid(b), decay = exp(-exp(A_log) softplus(a + dt)); gated RMSNorm with silu(z) -> out |
| MLP | 17408, `down(silu(gate x) * up x)` |
| embedding / head | 248320 x 5120, untied (Q4_K embedding, Q6_K head) |

Weight formats (UD-Q5_K_M mixes them per tensor; counts per role over the 64 layers): qkv q5k 29 / q6k 15 / q4k 2 /
q8_0 2; z q5k 24 / q6k 15 / q8_0 5 / iq4 3 / q4k 1; beta, alpha q8_0 48; out q6k 28 / q5k 13 / q8_0 7; q, gate (rows
of attn_q) q5k 11 / q6k 4 / q4k 1; k q8_0 12 / q6k 3 / q5k 1; v q8_0 13 / q5k 2 / q6k 1; o q6k 12 / q8_0 3 / q5k 1;
gate q5k 44 / q6k 9 / iq4 9 / q4k 2; up q5k 40 / q6k 16 / iq4 7 / q8_0 1; down q5k 32 / q6k 25 / q4k 3 / iq4 2 /
q8_0 2. Every format is run natively (planar repack, lossless), never dequantized to f16 in the opt graph.

## Files

- `models/qwen38/reference_gguf.py`: the reference model over the GGUF (dequantized weights, per-layer upcast).
- `models/qwen38/goldens.py`: torch greedy + float64 references at sampled prompts.
- `models/qwen38/model.py`: the fold (`load_weights`: memory-mapped planar `.npy` built once from the GGUF, ~19.6 GB),
  the `basic` graph (one op per reference step, matrices dequantized: the correctness baseline) and the `opt` graph,
  `state`, `forward_logits`, `greedy`. Prompts run in 2048-row chunks.
- `models/qwen38/runtime_options.json`: the tuned settings per target, each with a `_why_` entry (the race behind it).
- Kernels: `kernels/gpu/f16_fused.metal` + `f16_gpu.cpp` (the quantized GEMV / few-row / steel / split-K family: q4k,
  q5k (BITS 51), q6k, q8_0, iq4), `kernels/gpu/qwen38_basic.metal` / `qwen38_opt.metal` + `qwen38_gpu.cpp` (norms,
  fused head norm + RoPE, GDN conv / prep / scan / gated norm / fused decode, sigmoid_mul), `gemma4_gpu.cpp` (the
  hd 256 G 6 decode and flash-prefill attention kernels).

## Using it

```python
from models.qwen38 import model as M
sd = M.load_weights()
gen = M.build_generate(sd, "opt", options=M.runtime_options("mac-gpu"))
st = M.state(4096)                                   # (kv, conv ring, ssm) persistent GPU state
toks = M.greedy(gen, ids, 64, st)
```

One big-model job at a time (`scripts/lk-lock /tmp/lokinfer-bigmodel.lock`); the weights are memory-mapped and
uploaded once.

## E2E pipeline (text in, text out; Q38E, 2026-12-19)

```
.venv/bin/python -m models.qwen38.export_text          # ~/.cache/lokinfer/models/qwen3.8-27b-q5_k_m (~31 MB)
build/lokinfer-decode -m qwen3.8-27b-q5_k_m -p "Explain how a bicycle stays upright." --think off
build/lokinfer-chat -m qwen3.8-27b-q5_k_m --think on    # thoughts shown dimmed, kept out of the history
```

- Folder: the three graphs (prefill, prefill_kv without the head, decode with token in / token out) reference the
  fold's `.npy` files in place (`models/text_export.py`): no second copy on disk or in memory. Re-export after a
  re-fold.
- State: `kv_groups` = the 16 attention layers' KV (linear over the context, 8448 on the Mac) + two `"kind": "state"`
  groups (the Gated DeltaNet conv ring f16[48, 4, 10240] and recurrent state f32[48, 6144, 128]). The recurrent state
  cannot rewind: a request reuses the cache only as an exact continuation, or from the one snapshot the prefill takes
  after the prompt's last `<|im_start|>assistant\n` (~150 MB copy), else starts over.
- Multi-turn: with thinking off, the template keeps the empty `<think>\n\n</think>\n\n` on history turns, so the next
  turn is an exact continuation (nothing re-prefilled but the new message). With thinking on, the history drops the
  reasoning: the next turn restores the snapshot and re-prefills the previous answer. `/regen` also uses the snapshot.
- Tokenizer: byte-level BPE with the Qwen3.5 split (combining marks inside letter runs, `kTokMarks`), NFC; 0 mismatches
  vs HF `tokenizers` incl. fuzz. Template: the repo's `chat_template.jinja`, identical to HF on 50 cases × thinking
  default / on / off. Thinking on adds the template's own "Reasoning effort" system message.
- Tests: `tests/models/test_qwen38_e2e.py` (slow, ~2.7 min): greedy goldens identical on short / medium / long (2104
  tokens, two prefill chunks), KL at the torch f16 level (short 1.3e-6 vs 5.9e-6, long 1.4e-5 vs 1.8e-5), every reuse
  path (continuation, snapshot restore, branch) equal to a cold run, thinking split, cancel, injected fault caught.
- Speed: first run TTFT 279 ms (23-token prompt), decode 17.9 tok/s; a 2104-token prompt prefills in ~13.7 s (the
  forward pass's own prefill speed: no host overhead).

## The opt forward pass (per layer)

- Norms: `rmsnorm_q38` opt (x in registers, half4, one simdgroup reduction; 256-wide head groups on one simdgroup).
- GDN layer: qkv / z projections, the packed `[beta | alpha]` q8_0 projection (one N 96 GEMM, rows concatenated at
  build), `gdn_core_opt` (T = 1: one dispatch on a 4-row ring conv state; T > 1: conv, prep, the 4-lane v3 scan,
  gated norm), out projection with the residual add in its epilogue.
- Attention layer: q, gate, k, v projections; `rmsnorm_rope_q38` (head norm + RoPE in registers) on q and k;
  `kv_write` (16-byte copies from 32768 halves); decode = the key-split G 6 kernel (at most 432 keys per split),
  prefill = the packed-row flash kernel; `sigmoid_mul` gate; o projection + residual.
- MLP: gate / up GEMMs, `silu_mul`, down + residual.
- GEMM routing by rows: M = 1 GEMVs (subnormal decode for k-quants and q8_0; Q5_K with 32 values per lane, one whole
  sub-block, and 5 / 6 simdgroups when K = 5120 / 6144 so every lane takes one step; small-N shape for N <= 128), 2-16 rows
  few-row kernels, then steel tiles with a native B loader, split K toward 768 threadgroups when the tile grid is
  small; LM head = the subnormal f32 GEMV 8x2s on the last row.

## Measuring this model

- Level 1: `MODEL=qwen38 CHAIN=48 python bench/external/ab_gpu_time.py CASE ROWS PAIRS` (cases `FMT:PROJ`, `gdn`,
  `q38a`, `q38s:OP`; `RESULTS=perf/l1/qwen38-mac-l1.jsonl` records). Rows <= 128 at CHAIN 48, larger at CHAIN 4-8.
  Our arm runs its chain in one command buffer (docs/benchmarking.md). Race new arms first (later arms drift up with
  ~1 GB of weights). Race arms in both orders (A B / B A): the clock drifts within a race and the later arm is often
  slower on both engines. `SAVE_LKM=path` writes the cell for `prof-lokinfer trace path.lkm --inputs path.npz`.
- Level 2: `LOKINFER_BENCH_WARM_S=6 scripts/lk-lock /tmp/lokinfer-bigmodel.lock python bench/l2/qwen38_fwd.py --ref MLX
  --case "decode C=1024" ... [--record]` (one process per engine, ours / ref / ref / ours; `--record` writes both
  engines' medians to perf/results.json). The M2 Max drops the GPU clock (~1.4 -> ~0.7-0.8 GHz) about 1 s into
  sustained work on this 20 GB model, for every engine; without the 6 s warm-up the timer straddles the drop and a decode
  median moves +-10 % per run. `bench/models/prof_qwen38_decode.py --series 150 --tail 100` times back-to-back decode
  steps (median of the last 100 = the sustained state) for A / B races of one option.
- Loading: the weights (~19.9 GB) are read uncached (F_NOCACHE) into wired GPU buffers that are made resident every
  1 GB (gpu.resident_chunk_mb); without that the load pushed ~18 GB into compressed memory and froze the desktop.
- One command buffer per decode step (gpu.early_commit 0 for this model): the default early commits split a step into
  6 command buffers with ~5 ms of GPU idle between them on this working set.
