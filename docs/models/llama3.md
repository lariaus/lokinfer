# Llama 3 (f16) on lokinfer

## Supported variants

The exact checkpoints lokinfer supports (model, precision lokinfer computes in, device; GPU only here, other devices in the text below):

- llama-3.1-8b-instruct f16 on Mac GPU (meta-llama/Llama-3.1-8B-Instruct, bf16 checkpoint folded to f16)
- llama-3.2-1b-instruct f16 on iPhone GPU (meta-llama/Llama-3.2-1B-Instruct, bf16 checkpoint folded to f16)

Meta Llama 3 decoder-only LMs, f16 weights (the checkpoints ship bf16; folded to f16 offline), forward pass only: no
tokenizer, sampling or chat pipeline in the graph. Two sizes, one code path (`models/llama3/`):

| size | HF repo (pinned revision) | target | config |
|---|---|---|---|
| 8B | `meta-llama/Llama-3.1-8B-Instruct` (`0e9e39f`) | Mac GPU | D 4096, FFN 14336, 32 layers, 32 q / 8 kv heads, head_dim 128, untied head, RoPE llama3 factor 8 |
| 1B | `meta-llama/Llama-3.2-1B-Instruct` (`9213176`) | iPhone GPU | D 2048, FFN 8192, 16 layers, 32 q / 8 kv heads, head_dim 64, tied head, RoPE llama3 factor 32 |

Both: vocabulary 128256, RoPE θ 5e5, rmsnorm eps 1e-5, EOS {128001, 128008, 128009}. Plan, status and the port's
history: [impl-notes/llama3-f16-port-plan.md](../impl-notes/llama3-f16-port-plan.md); optimization diary:
[optimization-diaries/llama3-f16-mac-gpu.md](../optimization-diaries/llama3-f16-mac-gpu.md).

8-bit (MLX affine int8) port of the same graph — Mac 8B, iPhone 3B: [llama3-8bit.md](llama3-8bit.md); 4-bit (MLX
affine 4-bit): [llama3-4bit.md](llama3-4bit.md). llama.cpp GGUF Q8_0 files: [llama3-q8_0.md](llama3-q8_0.md); Q4_K_M files:
[llama3-q4_k_m.md](llama3-q4_k_m.md). MLX microscaling (iPhone 3B): [llama3-mxfp8.md](llama3-mxfp8.md),
[llama3-mxfp4.md](llama3-mxfp4.md).

Status (2026-11-17, port closed): **built and tested on the Mac GPU (1B, 8B) and the iPhone GPU (1B)**; ahead of the fastest
baseline (llama.cpp, MLX / MLX Swift, Core AI, torch MPS) on every dashboard case of both devices.

## Using it

```python
from models.llama3 import model as M
sd = M.load_weights("8b")                       # folded f16 weights (M.fold_checkpoint("8b") once; ~16 GB)
gen = M.build_generate(sd, "8b", "gpu", "opt", options=M.runtime_options("mac-gpu"))
kv = M.kv_cache("8b", capacity, "gpu")          # f16[layers, 2, P, 8 * head_dim], the caller's (mutable)
logits = gen(ids, np.array([pos], np.int64), kv)   # ids i64[T <= 2048] at pos .. pos + T - 1 -> f32[1, V] (last row)
toks = M.greedy(gen, prompt_ids, max_new, kv=kv)    # chunked prefill (2048) + greedy decode
# decode on the token-in / token-out graph (certified LM head: same token, fewer bytes; the iPhone default):
dec = M.build_generate(sd, "8b", "gpu", "opt", options=..., token_io=True)   # i64[1] -> i64[1] on the GPU
toks = M.greedy_dec(gen, dec, prompt_ids, max_new, kv=kv)
```

`M.load_model(size)` saves / loads a `.lkm` (weights mmapped; the tuned runtime options stored in it). Variants:
`basic` (one op per reference step: embedding, rmsnorm, gemm, rope_tab, kv_write, attention_gqa, silu_mul, lm_head)
and `opt` (below).

## E2E pipeline (chat / completion)

The f16 1B and 8B run end to end through the text layer (docs/text-pipeline.md; plan docs/impl-notes/llama3-e2e-plan.md):

```
.venv/bin/python -m models.llama3.export_text 1b|8b     # model folder in ~/.cache/lokinfer/models/llama-3.x-...-instruct
build/lokinfer-chat -m llama-3.2-1b-instruct
build/lokinfer-decode -m llama-3.1-8b-instruct -p "..." -n 256 --dump-stats
```

- Tokenizer: Llama 3's tiktoken-style BPE (`\p{N}{1,3}` digit runs, `ignore_merges`), identical to HF; chat template:
  the checkpoint's Jinja template (3.1 and 3.2 differ: 3.2 renders today's date unless `date_string` is passed; tests and
  benchmarks pin it). Stop ids: 128001, 128008, 128009. Defaults from `generation_config.json`: temperature 0.6, top-p 0.9.
- Decode: the token-in / token-out graph (certified-head argmax on the GPU), one step in flight; RoPE + the KV write
  fused into the decode attention (head dim 128 and 64). Prefill: chunks of 2048 on the prefill graph.
- Correctness: tests/models/test_llama3_e2e.py (greedy goldens with teacher-forced near-tie continuation, teacher-forced
  KL ~4x below torch f16's own vs f64, equivalence and stop tests; `--device=iphone` runs them on the phone).
- Benchmarks: bench/e2e (scenarios chat-short 128/256, answer-long 256/1024, balanced 1024/512, prompt-long 2048/128,
  prompt-xl 8192/128, multiturn-warm), dashboard page perf/e2e.html.

## Graph (opt)

Per layer: rmsnorm + QKV GEMM (one [q; k; v] weight), `rope_kv_opt` (RoPE from a precomputed f32 `inv_freq` table +
the K / V cache write, one kernel), GQA attention (flash prefill, split-key decode), o GEMM + residual, rmsnorm +
gate|up GEMM + SwiGLU, down GEMM + residual; the last layer runs only its last row past attention. Then rmsnorm and
the K-split LM head over the last row (or the certified head with `token_io`). Weights in the [N, K] (HF Linear)
layout.

GEMM paths by row count (all [N, K]):
- 1 row (decode): K-split GEMVs (`f16.gemv_nk = ks8x1`, rmsnorm folded into the GEMV, `f16.rms_gemv_fused = 2`);
- 2-16 rows: `lk_f16o_gemm_fr`, llama.cpp's few-row 8x8 simdgroup-MMA structure (`f16.gemm_few_max_rows = 16`);
- more: steel tiles on the Mac (64x64x32 from 1536 rows), the thin tensor-API GEMM up to 128 rows and MPS from 1024
  on the iPhone.

The tuned settings per device: `models/llama3/runtime_options.json` (each with a `_why_` note); notably on the Mac
`gpu.early_commit = 0` + `gpu.work_budget_gflop = 1000` (decode steps of ~40 ms were bimodal with early commit).

## Correctness

`tests/models/test_llama3.py` against golden data from `models/llama3/goldens.py` (torch f16 MPS greedy tokens +
teacher-forced float64 logits at 80 rows per case; cases short / medium / long / xlong up to 8100 tokens):
- greedy tokens = the reference's, or the first difference at a float64 near-tie (top-2 gap < 0.05): 1B basic + opt,
  8B opt, the certified-head decode; iPhone through `bench/models/bench_llama3_iphone.py` (verify cases);
- logits at every golden row: RMS error vs float64 <= 4x torch f16's own (worst 2.1x on the 1B, 1.5x on the 8B), and
  the argmax unless a near-tie or torch f16 takes the same other token (the BOS-only row: an f16 effect).

## Performance

Benches: `bench/models/bench_llama3.py` (Mac), `bench/models/bench_llama3_iphone.py` (iPhone, `--token-io` for the
certified-head decode), `bench/models/bench_llama3_baselines.py` (llama.cpp, MLX, torch MPS on the Mac); iPhone
baselines in lokinfer-baselines (`llamacpp-ios --llama-llm`, `llama3-mlx-swift`). Protocol: 8 s idle before each case
(`LOKINFER_BENCH_COOL_S=8`) for every engine; Mac prefill 512: 30 s idle, median of 3 interleaved rounds (the ~1 s case depends on the GPU's thermal start state). Median ms (2026-11-15 / 16):

| 8B, Mac GPU (M2 Max) | lokinfer | llama.cpp | MLX | Core AI |
|---|---|---|---|---|
| prefill 16 | 44.3 | 53.8 | 103.1 | 64.3 |
| prefill 128 | 201.6 | 221.9 | 242.0 | 233.5 |
| prefill 512 | 777.9 | 929.0 | 857.3 | (823 min, pages) |
| prefill 2048 | 3706.8 | 4346.7 | 3968.4 | 4659.6 |
| decode C=128 | 40.3 | 48.5 | 44.2 | 54.6 |
| decode C=1024 | 41.1 | 57.9 | 45.1 | 56.4 |
| decode C=4096 | 42.4 | 61.0 | 46.2 | (58 min, pages) |
| decode C=16384 | 49.3 | 64.2 | 51.6 | (63 min, pages) |

| 1B, iPhone GPU | lokinfer | llama.cpp | MLX Swift | Core AI |
|---|---|---|---|---|
| prefill 16 | 23.3 | 29.0 | 32.9 | 26.2 |
| prefill 128 | 32.4 | 46.7 | 40.1 | 33.5 |
| prefill 512 | 109.7 | 156.0 | 128.5 | 110.7 |
| prefill 2048 | 425.0 | 649.4 | 454.8 | 449.2 |
| decode C=128 | 19.9 | 23.1 | 23.3 | 26.4 |
| decode C=1024 | 20.4 | 23.4 | 23.9 | 27.0 |
| decode C=4096 | 21.4 | 24.8 | 25.0 | 29.3 |
| decode C=8192 | 22.7 | 26.1 | 26.7 | 32.1 |

(2026-11-17: Core AI's iPhone prefill re-timed with one `main` call over the whole prompt; lokinfer's prefill 128
then needed the thin tensor GEMM without K split (`f16.gemm_thin_tile`), and decode gained from full-GQA attention.)

Core AI: Apple's exporter has no Llama module; exported through its Mistral path with Llama 3's RoPE table, one `main`
entry point returning last-row logits (`lokinfer-baselines/coreai-llama3/export_llama3.py`), verified against the
golden tokens. On the 32 GB Mac its 8B specialization is a 31 GB MPSGraph package: three cases page and are not
recorded (their fastest single calls, shown, are still slower than lokinfer's medians).

Where the time goes: Mac decode streams the 16 GB of weights at ~405 GB/s (the M2 Max's bandwidth); the Mac's large
prefills are 94 % GEMMs at ~7.8 TF/s; iPhone prefill 128 is GEMM-bound with a 4.7 ms LM head (the full logits row).
