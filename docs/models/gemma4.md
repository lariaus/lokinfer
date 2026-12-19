# Gemma 4 31B QAT (Q4_0 GGUF) on lokinfer, Mac GPU

`unsloth/gemma-4-31B-it-qat-GGUF` / `gemma-4-31B-it-qat-UD-Q4_K_XL.gguf` (17.3 GB): the text decoder of Gemma 4 31B,
forward pass on the Mac GPU (M2 Max). Plan, status and the step-by-step port: `docs/impl-notes/gemma4-31b-port-plan.md`;
every optimization experiment (kept and rejected): `docs/optimization-diaries/gemma4-31b-q40-mac-gpu.md`.

## The model

| | value |
|---|---|
| layers | 60, pattern 5 sliding + 1 global (global layers 5, 11, ..., 59) |
| hidden | 5376; RMSNorm eps 1e-6, gain used as is (`x rsqrt(mean(x^2) + eps) g`, no `1 + g`) |
| query heads | 32 in every layer |
| sliding layers (50) | head dim 256, 16 KV heads (GQA 2), window 1024, RoPE theta 1e4 over the full head |
| global layers (10) | head dim 512, 4 KV heads (GQA 8), RoPE theta 1e6 "proportional": 64 of 256 frequency pairs rotate, the rest are identity; **k_eq_v**: no v_proj, V = rmsnorm(raw k rows) without gain |
| attention | q = rope(q_norm(Wq x)), k = rope(k_norm(Wk x)), v = rms(Wv x); scale 1 (the QK norms replace 1/sqrt(d)) |
| block | `h += post_attn_norm(attn(in_norm(h)))`; `h += post_ffn_norm(mlp(pre_ffn_norm(h)))`; `h *= layer_scalar` |
| MLP | 21504, `down(gelu_tanh(gate x) * up x)` (GeGLU) |
| embedding / head | 262144 x 5376, `embed[t] * sqrt(5376)`; tied head; logits = 30 tanh(z / 30) |

The file: despite the "UD-Q4_K_XL" name, **every matrix is Q4_0** (file_type 2, "smart Q4_0, QAT-lossless"): 411
Q4_0 tensors (f16 scale + 32 nibbles per block, w = d (q - 8)) incl. the embedding, 422 f32 tensors (norm gains, the
per-layer `layer_output_scale`, `rope_freqs`). Layer scalars range 0.03 .. 0.97, so they matter.

## Files

- `models/gemma4/reference_gguf.py`: transformers' own `Gemma4ForCausalLM` on the meta device, every Linear a Q4_0
  module dequantizing the memory-mapped file on the fly (bit-equal to gguf-py). CPU f32.
- `models/gemma4/goldens.py`: short (23-token prompt, 64 generated), medium (503, 64), long (2100, 32); torch f16
  greedy + teacher-forced rows, float64 passes on the exact and the f16-rounded weights
  (`~/.cache/lokinfer/gemma4/ref/q4_0_31b_<case>.npz`).
- `models/gemma4/model.py`: the fold (`load_weights`: memory-mapped `.npy`, built once from the GGUF), the `basic`
  graph (one op per reference step, every matrix dequantized: correctness baseline) and the `opt` graph, `kv_cache`,
  `forward_logits`, `greedy`. Prompts run in 1024-row chunks (`PREFILL_CHUNK`).
- `models/gemma4/runtime_options.json`: the tuned settings per target (mac-gpu: `gpu.early_commit 0`, a 1000 GFLOP
  work budget per command buffer for long prefills).
- Kernels: `kernels/gpu/f16_fused.metal` (Q4_0 = `BITS 40` of the 4 / 8-bit family), `kernels/gpu/gemma4_basic.metal`
  + `gemma4_gpu.cpp` (Gemma row kernels and attention), `kernels/gpu/lk_mma.h` (the shared GEMM core used by the
  head-dim-512 score GEMM).

## Using it

```python
from models.gemma4 import model as M
sd = M.load_weights()                                    # fold once (~/.cache/lokinfer/gemma4/weights_31b_q4_0)
gen = M.build_generate(sd, "opt", options=M.runtime_options("mac-gpu"))
kv = M.kv_cache(4096, "opt")                             # (sliding ring, global cache)
toks = M.greedy(gen, ids, 64, kv)
```

Weights are memory-mapped and uploaded once; never hold a second copy (17.3 GB on a 32 GB Mac). One 17 GB model job
at a time (`scripts/lk-lock /tmp/lokinfer-bigmodel.lock`).

## E2E pipeline (text in, text out; G31E, 2026-12-19)

```
.venv/bin/python -m models.gemma4.export_text          # ~/.cache/lokinfer/models/gemma-4-31b-it-qat-q4_0 (~10 MB)
build/lokinfer-decode -m gemma-4-31b-it-qat-q4_0 -p "Explain how a bicycle stays upright." --think off
build/lokinfer-chat -m gemma-4-31b-it-qat-q4_0 --think on # thoughts shown dimmed, kept out of the history
```

- Folder: the three graphs (prefill, prefill_kv without the head, decode with token in / token out) reference the
  fold's `.npy` files in place (`{file, offset, size}` constants): no second copy on disk or in memory. Re-export
  after a re-fold.
- KV: `kv_groups` = the 50 sliding layers in a 2048-row ring (window 1024, chunk 1024) + the 10 global layers linear
  over the context (8448 on the Mac). Prefix reuse keeps the common prefix while the ring still holds the window before
  it, else starts over (`ringReusablePrefix`).
- Tokenizer: SentencePiece-style BPE with byte fallback (`kTokSpm`), 0 mismatches vs HF `tokenizers`; template: the
  repo's `chat_template.jinja` rendered by the C++ Jinja engine, identical to HF on 58 cases (tools, thinking, history).
- Thinking: `--think on|off|auto` (knob `template.thinking`); the thought channel goes to `result.reasoning`, the
  answer to `text`. Multi-turn reuse stops right after `<|turn>model\n` (the generation prompt's empty thought channel
  is not in the re-rendered history): the previous answer is re-prefilled (tens of tokens).
- Tests: `tests/models/test_gemma4_31b_e2e.py` (slow, ~3.5 min): greedy goldens identical on short / medium / long
  (2100 tokens, past the ring), equivalences (pipelined, split prefill across the ring, warm vs cold, ring
  invalidation), KL at the torch f16 level (short 1.03e-5 vs 8.7e-6), thinking split, cancel, injected fault caught.
- Speed (perf/e2e.html, 2026-12-19, 2 rounds): #1 on 6 / 6 scenarios vs llama.cpp b13039 on the same GGUF (TTFT
  0.75-0.97x, TPOT 0.68-0.76x). That session ran with the GPU held at ~970 MHz (97 % active), both engines alike:
  standalone decode is 46-49 ms per token (20-21 tok/s), prefill ~135 tok/s.

## The opt forward pass

Per layer, decode (7 dispatches on sliding layers; llama.cpp runs ~22):

1. `gemm_q40_opt` on `[q ; k ; v]` (global: `[q ; k]`), input = the RMSNorm row written by the previous kernel.
2. `qkv_norm_rope_kv_g4`: q / k RMSNorm + RoPE (full or proportional table) + v norm (k_eq_v on global layers) + the
   KV write (sliding layers: a 2048-row ring = window 1024 + one 1024-row prefill chunk), one launch. Decode (T = 1,
   `model.fuse_qkv 1`, 2026-12-17): `skip_t1`, nothing dispatched; `attention_qkv_g4_dec` does this work in the
   attention kernel (each simdgroup norms + ropes its own q heads, RoPE partner = lane ^ 16; the threadgroup whose
   split holds the new key writes the K / V row first): 6 dispatches per sliding layer.
3. `attention_g4_dec` / `attention_qkv_g4_dec`: decode = key-split kernel with GQA sharing (splits: global layers 15 =
   60 threadgroups = 2 per core at every context >= 240 keys; sliding layers 128 keys per split, 208 once the
   1024-key window is full). Global layers at one row from 512 keys (`g4.dec_mma`, 2026-12-17): `lk_g4_attn_dec_mma`,
   the 8 heads of a kv head = the 8 rows of a simdgroup matrix, 4 simdgroups x 128 dims, S^T = K Q^T from row-major K
   blocks loaded straight from the cache, partial S summed through a double-buffered threadgroup buffer, O += P V,
   clamp(keys / 136, 15, 60) key splits (`g4.dec_mma_splits`) + the shared combine kernel; marginal cost ~350 GB/s
   (the DRAM roof). Prefill = flash kernels (head dim 256: BK 16;
   head dim 512: BK 8 below 512 rows) or, for head dim 512 from 512 rows, the blocked path (score GEMM per query head
   on the `lkm::Gemm` 64x64x32 core storing float exp(S - tile max) + tile stats, then P V with 64x64 or 64x128 tiles).
4. `gemm_q40_opt` (o) -> `postnorm_add_rms_g4`: post-attention norm + residual, and the pre-FFN RMSNorm of the result.
5. `gemm_geglu_q40_opt` (gate | up + GeGLU).
6. `gemm_q40_opt` (down) -> `postnorm_add_rms_g4`: post-FFN norm + residual + layer scalar + the next layer's input
   RMSNorm (`model.next_norm 1`).

Head: `lm_head_last_q40_opt` (tied 262144-row Q4_0 GEMV, f32 logits) + `softcap_f32`.

Q4_0 kernels by rows M:
- M = 1: `lk_q40_gemv_ks_4x8s` (plain; 8 rows per threadgroup), `lk_q40_gemv_ks_4x4s_geglu` (GeGLU),
  `lk_q40_gemv_ks_4x4s_f32` (tied LM head): 4 simdgroups split K, 16 values per lane per step. The **subnormal nibble
  decode** (2026-12-17, `lk_q40_sn2_acc8`): `as_type<half2>(w & 0x000F000F)` is exactly q * 2^-24 (an f16 subnormal;
  verified exact on the M2, MSL only permits flushing), bits 4-7 give q * 2^-20: one AND per two weights, no convert,
  no offset. Two fma chains on the unscaled x (lo: 2^-24 lanes seeded with -8 * sum(x) * 2^-24 for the zero point,
  hi: 2^-20 lanes), d = fma(lo, 16, hi), x 2^20 once after the K loop (pre-scaling x made the compiler rematerialize
  x * 2^24 per row). Replaced the exponent decode (`1024 + q` halves, 2.1 instructions per weight).
- 2-16 rows: few-row MMA kernels `lk_q40_gemm_fr_*` (Q4_0: the same subnormal decode, f32 fma with the scale).
- 17-1024 rows: direct GEMM `lk_q40_gemm_*` (B loader dequantizes Q4_0 tiles exactly into halves with the subnormal
  decode: fma(scale * 2^24 | 2^20, nibble, -8 * scale)); 32x32x64 aligned
  tile when the 64x64 grid has 200..384 threadgroups (`f16.q40_k64_tiles`), else 64x64x32 / 32x32x32. GeGLU GEMMs
  write f32 and run `lk_f16o_geglu_rows`.

## Correctness

- `tests/kernels/test_q40_gpu.py` (Q4_0 GEMV / GEMM / few-row / head / embedding vs dequantized references),
  `tests/kernels/test_gemma4_gpu.py` (row kernels, attention decode / flash / blocked paths, ring cache).
- `tests/models/test_gemma4.py --run-long -k opt`: the opt graph vs the goldens (5 cases: greedy tokens + logits rms).
- Precision rules learned here: `postnorm_add_g4` needs `math_mode(safe)` (fast math drops the inner half rounding);
  the blocked attention keeps scores / probabilities in float (half fails the tests); GeGLU as `x sigmoid(2z)`.

## Baselines and results (Mac GPU, M2 Max 30-core, ms, median)

References: llama.cpp master (Metal, flash attention, f16 KV) and MLX (mlx-lm on an exact Q4_0 -> affine-4-bit
conversion, `bench/models/gguf_q40_to_mlx.py`). `bench/models/bench_gemma4_baselines.py` / `bench_gemma4.py`
(`--record` -> perf/results.json). Recorded 2026-12-15 .. 2026-12-17 (only a faster row replaces a recorded one;
decode rows from a cool start, one card per session, engines alternated):

| case | lokinfer | llama.cpp | MLX | lokinfer vs fastest |
|---|---|---|---|---|
| prefill 16 | 126.7 | 160.9 | 320.7 | +27.0 % |
| prefill 128 | 892.5 | 1040.0 | 1723.5 | +16.5 % |
| prefill 512 | 3747.9 | 4512.9 | 6634.6 | +20.4 % |
| prefill 2048 | 15629.5 | 19558.7 | 25896.9 | +25.1 % |
| decode C=128 | 49.3 | 84.9 | 100.4 | +72.3 % |
| decode C=1024 | 64.2 | 86.4 | 102.4 | +34.6 % |
| decode C=4096 | 66.2 | 97.1 | 96.7 | +46.0 % |
| decode C=16384 | 58.7 | 156.8 | 111.8 | +90.6 % |

The user declared the performance goals reached on this page (2026-12-17). Decode C=16384's 58.7 ms was taken at a
high post-fill clock; same-session A B A B runs on 2026-12-17 measured 74-77 ms (the post-prefill clock varies, the
same for every engine).

Level 1 (kernels vs MLX by GPU time, every E2E shape): 72 / 72 cells win (diary scorecard, 2026-12-15 03:16).

## Parked lossy levers (user 2026-12-15: parked long-term, may revisit in some months; never enabled by default)

- Half-precision accumulation in the Q4_0 prefill GEMMs (chunked, e.g. KCH 2): Llama 8B diary 2026-12-01 measured
  -19..-21 % GPU energy and -5 % time, at 4.8e-4 error vs 7e-5 with f32 accumulators. Prefill 512 / 2048 run under
  the power limiter, so the energy saving would turn into speed there. References (llama.cpp, MLX) accumulate in f32.
- Quantized attention (KV) cache (q8 or lower): would halve the KV bytes read per decoded token (sliding layers
  ~840 MB of f16 KV at C >= 1024; global layers grow with the context). llama.cpp and MLX use f16 KV by default, so
  this changes accuracy relative to the references.

## Measuring this model

- Kernels: `MODEL=gemma4 bench/external/ab_gpu_time.py <case> <rows>` (cases q qkv qg qkg oq og gateup mlp head g4as
  g4ag). Compare a variant with a same-process or back-to-back A B A B: cross-session ratio changes of 2-3 % were
  noise here (the 128x64 tile, 2026-12-15).
- Decode speed depends on the GPU clock left by the preceding prefill: a 4096-token prefill leaves the M2 Max at
  885-1040 MHz (vs 1398) and per-token decode drifts 62 -> 75 ms over 20 calls. Record decode cards in their own
  session after `scripts/mac_wait_cool.py`, alternate engines, read the clock with powermetrics when rows disagree.
- Counters: `prof-lokinfer counters 'gemv_q40 g4 gateup M=1 [5376x2x21504]'` / `'gemm_q40 g4 gateup M=128 ...'` /
  `'attention_g4 global T=1024 pos=1024'` (bench/kernels/bench_f16_fused_gpu.py).

## Where the time goes and what is left

- Decode (C=128, ~50 ms): Q4_0 GEMVs ~46 ms (17.3 GB per token; ~365 GB/s at full clock = the read peak), at the
  sustained clock they become issue-bound (hence the subnormal two-chain decode). Floor ~45 ms at full clock.
- Prefill: 98 % Q4_0 GEMMs at ~7.9 TF/s (128 rows) to ~9.1 TF/s (1024 rows) vs ~9.5-9.7 TF/s for plain f16 GEMMs on
  this chip; counters: ALU-bound (MMA + dequant). Kept: half dequant + aligned float GEMMs for the split GeGLU
  (f16.q40_f32_hd), the fused GeGLU GEMM from 512 rows (f16.q40_geglu_gu), the shift-free nibble decode in the
  few-row kernel (16 rows, lk_q4_nib8). Rejected at 128 rows: split-K, 32x32 / 32x64 / 64x32 / 128x64 / 128x32
  tiles, swizzle (weights stream at ~31 GB/s, far from the DRAM limit), half MMA operands in the few-row kernel
  (identical code), dequant + f16 GEMM at 1024 rows. Left: half accumulation (lossy, a user decision).
- Power: long prefills and the decodes after them run under the power / thermal limiter (P8 requested, 1220-1246 MHz
  at ~43 W during prefill 2048; 653-883 MHz in decode after a 1024-token prefill; back-to-back prefill 128 calls
  drift 924 -> ~1250 ms). Energy per token sets sustained speed.
- Idea not tried: global layers store only V (k_eq_v: K = rope(V * k_norm gain)), halving long-context KV reads.
- Decode C=128 (2026-12-17, 49.6 ms): GEMVs 45.3 ms (DRAM peak), LM head 2.0, post-norms 1.65 (120 one-threadgroup
  launches), attention + q / k / v prologue 1.7, gaps ~2-3 ms. Rejected: post-norm loads hoisted before the first
  reduction (the compiler already overlaps them), the last-arriving-threadgroup post-norm (fence + atomic cost what the
  launch saves, Qwen I3.7). Decode at C >= 1024 runs at the post-prefill limited clock (C=16384: kernel sum 58 -> 86
  ms over 10 calls), so attention gains there show at L1 more than at L2.
- Prefill attention: sliding flash (head dim 256, 104 GPRs, BK 16) 4.4-4.95 TF/s = 0.52 s of prefill 2048; global
  blocked path 7.45 TF/s at 2048 rows. Not done: a 64-128-key D 256 flash kernel (MFA-style O in threadgroup memory,
  llama.cpp-style K / V from device): <= ~1.5 % of prefill 2048. Rejected at 2048 rows: dequant + f16 GEMM (L2 noise).
- Measured 2026-12-17 (decode C=1024 hot profile, counters), left as ideas when the perf goals were declared reached:
  - Prefill GEMMs are at the MMA roof: 128 rows, F32 (MMA) utilization 86.6 % vs 87.2 % for a plain f16 GEMM of the
    same shape (the Q4_0 dequant costs ~nothing).
  - Decode GeGLU GEMV: ALU limiter 89 %, F32 utilization 33 %, ~300 instructions per K step of 128 weights vs a ~208
    floor (one fma per weight + the masks): per-row scale load / index math every 16 weights. Idea: the 32-values-per-
    lane layout (`v32`, one whole Q4_0 block per lane per step) with the two-chain subnormal decode, halving that
    per-step overhead (more registers: check the occupancy class).
  - Decode attention fixed cost: global `lk_g4_attn_dec_mma` fits ~27 us + 23.4 ns per key at L1 (norm + RoPE, the
    combine dispatch, short split chains); sliding attention 59 us at 1024 keys vs ~48 us at the KV roof. Attention is
    5.5 ms of ~58 ms per hot C=1024 token, gaps around it ~0.5 ms: folding the combine into the last split's
    threadgroup (atomic ticket + `coherent(device)` fence; Apple forum threads 771118 / 756663 warn about fences across
    threadgroups) would gain <= ~1 %.
