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

The f16 Llama 3 models run end to end through lokinfer's text layer: messages or raw text in, streamed text out, on the
Mac GPU (L1: Llama-3.1-8B-Instruct) and fully on the iPhone GPU (L2: Llama-3.2-1B-Instruct, everything inside LokiHost).
Generic design: docs/text-pipeline.md; method: docs/how-to-port-transformer-model.txt + -details.md; plan and
status: docs/impl-notes/llama3-e2e-plan.md; diaries: docs/optimization-diaries/llama3-8b-e2e-f16-mac-gpu.md,
llama3-1b-e2e-f16-iphone-gpu.md, pipeline-tokenizer.md.

### Quick start

```
.venv/bin/python -m models.llama3.export_text 1b     # ~/.cache/lokinfer/models/llama-3.2-1b-instruct (~1 min, 2.5 GB)
.venv/bin/python -m models.llama3.export_text 8b     # ~/.cache/lokinfer/models/llama-3.1-8b-instruct (~4 min, 15 GB)
build/lokinfer-chat -m llama-3.2-1b-instruct          # interactive; Ctrl+C stops an answer, twice (or Ctrl+D) exits
build/lokinfer-decode -m llama-3.1-8b-instruct -p "Explain how a bicycle works." -n 256 --dump-stats
build/lokinfer-decode -m llama-3.2-1b-instruct --raw -f prompt.txt --greedy --stats-json -
build/lokinfer-decode -m llama-3.2-1b-instruct --print-config --mode bench
```

Python: `C.text.TextModel.load(dir, ctx_size=, pipeline_depth=, warmup=, settings=)`, `C.text.Session(m).generate(
messages=json, max_output_tokens=, temperature=, top_p=, seed=, stop=[...], top_logprobs=, on_delta=...)`. iPhone:
`lokinfer.remote.RemoteDevice`: `load_pipeline(folder)` uploads only the blobs the phone lacks, `generate(pid, ...)`
takes the same fields and returns device-clock stamps.

### Model folder (format `lokinfer-text/1`, written by models/llama3/export_text.py)

| file | content |
|---|---|
| `manifest.json` | HF id + pinned revision (1B `9213176...`), stop ids 128001 / 128008 / 128009, bos `<\|begin_of_text\|>`, eos `<\|eot_id\|>`, vocab 128256, max positions 131072, prefill chunk 2048, KV geometry (1B: 16 layers x 8 kv heads x hd 64; 8B: 32 x 8 x 128; layout [layers, 2, P, kv_heads*hd] f16), sha256 of tokenizer.json / tokenizer_config.json / generation_config.json / config.json |
| `tokenizer.lktok` | the compact BPE file (converter `python/lokinfer/text/tokenizer_data.py`) |
| `chat_template.jinja` | the checkpoint's template, verbatim |
| `e2e_options.json` | model defaults (below) |
| `prefill.gpu.skel` | prefill graph (chunk rows -> KV writes + last-row logits for token 0) |
| `prefill_kv.gpu.skel` | non-final prefill chunks: KV writes only (no final norm / LM head / logits copy; `model.no_head`) |
| `decode.gpu.skel` | token-in / token-out decode step (certified-head argmax on the GPU, sampled path keeps logits) |
| `blobs/<sha256>` | weights, shared by the three graphs (no weight held twice) |

### Tokenizer and chat template

- Byte-level BPE, Llama 3 split (`\p{N}{1,3}` digit runs), `ignore_merges`, added-token union, O(n log n) heap merge;
  0 mismatches vs HF tokenizers over 56k fuzz strings.
- Two special-token modes: raw text merges special-token strings through like ordinary text (HF
  `split_special_tokens`); chat user text isolates control tokens as their own segments (HF `sanitize_control_tokens`),
  so `<|eot_id|>` typed by a user never becomes the control id.
- Template: the checkpoint's Jinja rendered by lokinfer's interpreter (byte-identical to transformers on 10 families).
  3.1 and 3.2 differ: 3.2 renders today's date unless `date_string` is passed; tests and benchmarks pin
  `date_string = "26 Jul 2024"`. A template that fails to parse makes chat mode fail with a clear error; raw mode still works.

### Generation (one `Session::generate`)

1. Render the template (or take raw text / ids), tokenize. `t_submit` is taken before the template.
2. Prefix reuse: longest common prefix of the new ids with the cached ids (capped at P - 1: a forward needs one query
   row); the cache is truncated there (`keep_cache=False` disables reuse).
3. Prefill of the remaining ids in chunks of 2048: non-final chunks on `prefill_kv`, the final chunk on `prefill`
   (last-row logits -> token 0 by argmax or the sampler).
4. Decode: pipelined token_io loop with one step in flight (the next step is launched before the previous token is
   committed on the CPU); commit = append, stop ids, detokenize (StreamDecoder with UTF-8 hold-back), stop strings
   (KMP with hold-back), emit delta. TTFT ends at the first non-empty text delta; TPOT = (last emit - first emit) / (n - 1).
5. Finish: `stop` (stop id / stop string), `length` (max_output_tokens or context), `interrupt` (CANCEL / Ctrl+C).

Sampler (CPU, HF order): logit bias, repetition / presence / frequency penalties (stop ids never penalized),
temperature, top-k, top-p (fp32 ascending-cumsum rule, HF-identical at the threshold), min-p, Gumbel-max with a counter
RNG keyed by (seed, position, token) so a seed reproduces on every device; `top_logprobs` from the full row.

### Configuration

Knob registry `include/lokinfer/text/options.h`; precedence built-in < model `e2e_options.json` < `--config` file <
`LOKINFER_E2E_*` env < CLI, with a warning per override and a config hash in the stats. Llama 3 defaults:

| section | values |
|---|---|
| `*` | sampler.temperature 0.6, sampler.top_p 0.9 (imported from generation_config.json, sha-pinned) |
| `*/bench` | temperature 0, stop.ignore_eos true (bench mode rejects other overrides) |
| `*/chat` | gen.max_output_tokens 4096 |
| `mac-gpu`, `iphone-gpu` | ctx.size 8448 (largest scenario 8192 + 128 + margin; 1B KV 264 MiB, 8B 1.03 GiB) |

Runtime (kernel) settings pass through `settings=` / LOAD_PIPELINE; the E2E-relevant ones are in "Kernel paths" below.

### On the iPhone (LokiHost)

Remote messages LOAD_PIPELINE (24: files -> sha map, settings, ctx, depth), GENERATE (25: JSON request / reply with
device stamps and deltas, sampling, stop, top_logprobs, add_generation_prompt), FREE_PIPELINE (26), CANCEL (27: a
watcher thread during GENERATE; a disconnect cancels too). Newest client wins. Every stamp is the phone's
CLOCK_UPTIME_RAW. The CoreDevice tunnel can drop after a thermal event: `RemoteDevice.connect` retries name failures
for 3 min and pokes devicectl.

### Kernel paths used by the E2E graphs

- Decode attention: RoPE + KV write fused into the key-split decode attention (head dim 128 and 64, bit-exact vs the
  two-kernel path; Mac -4.8 % TPOT on the 1B).
- Mac decode GEMV: `f16.gemv_nk` = ks4x4v8 (2026-11-30 late; 4 simdgroups split K, 4 rows per threadgroup, 8 halves
  per lane per K step): same sustained decode speed as ks8x2 at -10 % GPU energy per token (0.545 vs 0.60 J; MLX
  0.51). GPU counters + native code showed ks8x2 ran ONE K step per thread at K = 4096 (~4 instructions per MAC,
  35-66 GPRs vs MLX's 24); the x loads are one half4 load (were 4 scalar loads). Decode energy per token decides
  sustained TPOT on a laptop AND the next prompt's TTFT (below). History: ks8x1 -> ks8x2 (-6 % W) -> ks4x4v8. The
  iPhone keeps ks8x1 (8x4 was +1.6 % there).
- Mac, small T on a long cache (warm turns): `f16.attn_small_t_rows` = 8 (T rows of the key-split decode) and
  `f16.attn_split_flash_max_t` = 64 (key-split flash, only on caches >= 32 T + 1024 keys). The unsplit flash kernel ran
  ~15x off bandwidth there. Warm turn after 4000 cached tokens: TTFT 1B -12..-33 %, 8B -19..-34 % (T = 4..48).
  Off on the iPhone (its tensor-op kernel is already fast at small T; both paths measured slower there).
- iPhone prefill attention: tensor-op kernel, `f16.attn_tensor_variant` = 7 (block pointer advance + lazy rescale
  + scale folded into the exp2 fma): op -5..-12 % per 2048-row chunk, prompt-xl TTFT -2.6 % (2112 -> 2056 ms).
- iPhone prefill GEMMs run at 9-9.4 TF/s, at the ~1.5 TF/s-per-core peak of the GPU neural accelerators: TTFT work
  there is attention and non-GEMM overheads.
- Details: docs/kernels/attention.md, docs/runtime.md (settings table).

### Correctness

tests/models/test_llama3_e2e.py (local and `--device=iphone`):
- O1 greedy goldens (HF, pinned revision and date) with teacher-forced continuation at logged near-ties (tau 0.05);
- O2 equivalent paths: pipelined == sync, warm == cold, logits path == GPU greedy;
- O5 teacher-forced KL against float64 (top-64 + lumped tail): ~4x below torch f16's own KL;
- injected fault (`LOKINFER_TEXT_FAULT=pos+1`) must fail O1 (diverges at token 12) and O5 (KL x3000);
- chat templates + sanitized ids, stop ids / strings, context limit, sampled seeds, CANCEL.
Plus tests/python/test_text_{tokenizer,jinja,sampler,cli,config}.py, tests/unit/test_text_jinja.cpp, and the kernel
tests of every path above (tests/kernels/test_f16_fused_gpu.py, test_attention_rope_kv_gpu.py).

### Benchmarks (bench/e2e, dashboard perf/e2e.html)

Scenarios (stored prompt ids, exact ISL / OSL, greedy + ignore-EOS):

| scenario | ISL | OSL | stresses |
|---|---|---|---|
| chat-short | 128 | 256 | latency floor: template, tokenize, small prefill, short-context decode |
| answer-long | 256 | 1024 | sustained decode, KV growth, thermals (phone) |
| balanced | 1024 | 512 | middle of the distribution |
| prompt-long | 2048 | 128 | prefill throughput |
| prompt-xl | 8192 | 128 | long-context prefill + attention; decode at a deep KV |
| multiturn-warm | 1247 (1B) / 1250 (8B) | 256 | prefix reuse (~1200 cached): TTFT should scale with the new tokens |

Engines, identical f16 weights (sha-checked): lokinfer; llama.cpp b12845 (Mac worker + iPhone app); MLX 0.32.5 /
mlx-lm 0.32.2 (Mac); MLX Swift 3.33.0 (iPhone app); Core AI ca2aecf (Mac 1B + iPhone app; it cannot run the 8B f16 on
the 32 GB Mac). Protocol: `bench.e2e.run` (Mac) / `bench.e2e.iphone_baselines` (iPhone): rounds with rotated engine
order, warm-up, cool-down to thermal nominal, assertions (identical input ids, exact OSL, cache hits), raw records in
perf/e2e-raw/, `--record` into perf/e2e-results.json. `--quick` runs are correctness checks, never rankings;
`--lk-settings k=v,...` runs settings A/B arms (logged per load, never recorded).

### E2E results (status 2026-11-30; recorded sessions land on perf/e2e.html)

TTFT from before the chat template to the first streamed text, TPOT over the streamed output; median ms.

- 1B, iPhone, recorded 2026-11-30 (lokinfer / llama.cpp / MLX Swift 2 rounds x 2 repeats + Core AI): lokinfer #1 in
  6 / 6 scenarios on both metrics. TTFT / TPOT lokinfer vs best baseline: chat-short 33.5 / 19.6 vs 48.4 / 23.0,
  answer-long 60.5 / 19.8 vs 76.9 / 23.5, balanced 273 / 20.7 vs 333 / 24.4, prompt-long 568 / 21.0 vs 766 / 25.3,
  prompt-xl 2641 / 22.4 vs 3321 / 26.7, multiturn-warm 40.4 / 20.8 vs 67.6 / 24.6 (TTFT 1.3-1.7x, TPOT 1.13-1.19x).
- 8B, Mac, recorded 2026-11-30 18:57 (session 18-57-17) with a FAIR protocol (die-temperature cool-down before every
  engine block, 3 balanced rounds x 1 repeat; ks8x2 GEMV, scalar x loads): TTFT lokinfer #1 on 4 / 6 (chat-short 268
  vs 292 llama.cpp, balanced 2011 vs 2093 MLX, prompt-long 3842 vs 4023, multiturn-warm 142 vs 150), behind on
  answer-long (637 vs 630 llama.cpp) and prompt-xl (17478 vs 17327 MLX); TPOT #1 on 6 / 6 (x1.026-1.055). Not
  "explode" yet: two losses and thin margins.
- Why the earlier sessions were noisy: (1) position bias: 2 rounds x 3 engines ran lokinfer last in round 2 after
  ~50 min of the others' load (+30-50 % TTFT); (2) a long memory-bound decode parks the GPU governor in Minimum /
  Medium (Metal System Trace: the next prefill never reaches Maximum while 99 % busy; 0.5-1 s idle resets it), shared
  by every engine since each timed prefill follows a decode. Scripts: scripts/mac_soc_temp.py, mac_wait_cool.py.
- Forward pass (perf/results.json, re-recorded 2026-11-30 with a cool-down before each engine): prefill 16 / 512 /
  2048 ahead (x1.20 / 1.02 / 1.06), prefill 128 behind llama.cpp (239 vs 223; 202 when it runs first), decode behind
  MLX after the prefill cases (47.4 vs 47.2 at C=128; isolated + cool 40.8 vs 47.2): the hot / parked state.
- 8B, Mac, recorded 2026-11-30 15:20 with the ks8x2 decode GEMV (lokinfer / llama.cpp / MLX, 2 rounds x 2 repeats;
  perf/e2e.html): TPOT ahead of MLX on 4 / 6 (chat-short 43.6 vs 44.7, prompt-long 41.7 vs 45.9, prompt-xl 46.2 vs
  49.0, multiturn-warm 44.6 vs 45.2 ms), behind on answer-long / balanced (47.4 / 48.4 vs 45.0 / 45.5); ahead of
  llama.cpp everywhere (52.6-59.2 ms). TTFT ahead on short prompts and warm turns (chat-short 359 vs 422,
  multiturn-warm 151 vs 244 ms), behind MLX on the long prompts in this session (balanced 2599 vs 2058, prompt-long
  4564 vs 4266, prompt-xl 17959 vs 17500), lokinfer's round 2 having run last on the hottest Mac (spread +-0.4-1.5 s).
- Mac long-prompt prefill, measured outside the session (power traces, alternating, cool and hot): lokinfer vs MLX at
  1024 tokens 1561 vs ~1662 ms cool (+6 %), 2048 tokens tied (3.25 vs 3.26-3.69 s, equal energy), hot back to back
  tied (1.57-1.96 vs 1.68-1.81 s; 3.63-3.82 vs 3.69-3.89 s). The GEMMs run at ~86 % of the clock's FP16 peak and
  prefill is power-limited: setting levers (tile threshold, 128x64 tiles, swizzle, one-loop SwiGLU, chunk size,
  attention variants) give no lead; 8k attention is 19 % of prompt-xl (3.0 s, 4.5-6.2 TF/s), an MFA-style kernel is
  worth ~5 % there (docs/impl-notes/llama3-mac-prefill-attention-research.md).
- 8B, Mac, first recorded session (2026-11-30 00:41, throttled Mac, ks8x1): TTFT first everywhere, TPOT behind MLX
  on 4 / 6 with a 10x wider spread: led to the decode-energy work (ks8x2).
- 8B, Mac (earlier quick, lokinfer vs MLX; MLX ran second on a hot Mac): TTFT / TPOT chat-short 297 / 46.1 vs 657 / 61.2,
  answer-long 640 / 49.6 vs 1326 / 69.5, balanced 2497 / 51.0 vs 3787 / 67.0, prompt-long 4809 / 49.4 vs 6441 / 61.9,
  prompt-xl 20099 / 58.0 vs 21992 / 62.0, multiturn-warm 171 / 59.1 vs 275 / 59.6. The recorded 3-engine session
  (with llama.cpp) is running. Warm-turn TPOT above the cold scenarios is the decode GPU clock after a short prefill
  (cold 63.1 vs warm 67.3 ms at equal context, alternating), not the warm path.

### Known facts and gotchas

- Llama 3.2's template inserts the current date: pin `date_string` anywhere outputs are compared.
- Warm-cache hits can exceed the stored history by 1-4 tokens (the prime's last generated token can equal the next
  template token): assert `cached >= expected`.
- Never hold the 8B weights twice (A/Bs on the 8B run one arm per process).
- Phone test steps compute float64 references on the Mac CPU (275 % for minutes): never under a recorded Mac session.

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

**Status 2026-12-01:** Mac 8B f16 COMPLETE (user): kernels ahead at every E2E shape, forward pass 19 / 19 (x1.03-1.28), E2E session 8 12 / 12 (TTFT geomean x1.085, TPOT x1.057), prefill GEMMs at the measured ceiling. iPhone 1B: E2E 12 / 12 (TTFT x1.28, TPOT x1.20), forward pass 18 / 19 at every E2E shape (loses prefill 48 @ 1199 x0.945), kernel losers being fixed (L8.22).

**What "explode the references" means (user, revised 2026-12-01):** (1) lead the fastest references on all three levels independently -- kernels, forward pass, E2E pipeline -- so the leads compound into a faster E2E; (2) have tried really hard to beat ourselves, not only the references, and be close to the measured hardware ceilings (decode: bytes per token vs practical read bandwidth; prefill: TF/s vs sustained compute peak). A tie only at a proven ceiling.
**NEVER SKIP AHEAD (user, 2026-12-01, asked many times):** Level 1 kernels at every E2E shape must win before the Level 2 forward pass starts, Level 2 before Level 3 E2E -- no "quick" E2E record with losers open; every step begins with its own online research pass; status updates go level by level with the open losers.
**Every shape, every state (user, 2026-12-01: "update the doc to mention that explicitly, that it's every shape"):** the kernel and forward-pass scorecards must cover EVERY op shape that ANY E2E scenario executes on that device -- derived from the scenarios, never hand-picked; measured the standard way (warm, steady state, idle GPU; user, 2026-12-01: kernel benches in a post-decode state are "terrible, no one does that"). Per scenario: every prefill chunk (its row count AND its cached-key position: prompt-xl = chunks at keys 0 / 2k / 4k / 6k; multiturn-warm = the new tokens over the cached prefix), every decode position up to isl + osl, every op of the layer (qkv, attention, o, gate|up + SwiGLU, down, norms, LM head, sampling) and each engine's own chunking for the reference side. A level is "led" only when every case on that list wins; a lead on a subset says nothing about E2E (2026-12-01: kernels + forward pass "all ahead" from an idle GPU and 2k-token prefills only, while the Mac long prompts tied after a decode and iPhone prompt-xl led by only x1.05 -- long-context prefill attention and the post-decode state were never raced).
**Slow E2E cell -> its shapes at kernel level first (user, 2026-12-01: "as soon as you see a slow E2E, test those shapes at kernel level and optimize them first"):** a tie or thin lead on an E2E cell is answered by racing that scenario's op shapes at kernel level against the reference and optimizing the losers there, then the forward pass at those shapes, then re-recording E2E -- never by E2E-level experiments first.
