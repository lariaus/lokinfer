# Gemma 4 31B QAT UD-Q4_K_XL port (Mac GPU): plan and status

User goal (2026-12-14): port `unsloth/gemma-4-31B-it-qat-GGUF` / `gemma-4-31B-it-qat-UD-Q4_K_XL.gguf` on the Mac GPU
with `docs/how-to-port-model.txt`, "optimize the hell out of this model and beat the fastest reference frameworks"
(steps 14-15 required). Forward pass only. Todo: `docs/todo.md` section G4 + the dashboard TODO.

## Status

| step | status |
|---|---|
| G4.0 todo + plan | done 2026-12-14 (this doc) |
| G4.1 study | done 2026-12-14 (below) |
| G4.2 reference | done 2026-12-14 |
| G4.3 ops + research | done 2026-12-14 (research report below) |
| G4.4 shapes | done |
| G4.5 goldens | done (torch f16 + float64 passes; tests/models/test_gemma4.py) |
| G4.7 basic kernels + op tests | done (tests/kernels/test_gemma4_gpu.py: 39 pass) |
| G4.9 Q4_0 kernel family (bits 40) | first version done 2026-12-14 23:20 (tests/kernels/test_q40_gpu.py: 532 pass); "opt" graph written |
| G4.6 baselines | done 2026-12-14 (perf/results.json: llama.cpp + MLX, 8 cases) |
| G4.11-12 first optimization, L1 | done 2026-12-15 03:16: full re-race 72 / 72 cells win vs MLX (diary scorecard) |
| G4.13 results + homepage | done 2026-12-15 03:35: 8 cases on results.html / the homepage summary (all 8 under the 15-shape limit) |
| G4.14-15 beat everyone (L1 + L2) | done 2026-12-17: recorded page lokinfer #1 on 8 / 8 (prefill 1.17-1.27x vs llama.cpp, decode 1.35-1.91x vs the best reference); the user declared the perf goals reached (2026-12-17 08:51). History: diary docs/optimization-diaries/gemma4-31b-q40-mac-gpu.md |
| G4.16 doc sweep | done 2026-12-15 04:45, final pass 2026-12-17: docs/models/gemma4.md, how-to-port-model-details.md, guide-details doc, diary; full Mac test suite |

## G4.1: the model

Text decoder of `Gemma4ForConditionalGeneration` (`gemma4_text`; the vision tower is not part of the forward pass).
Sources: HF `google/gemma-4-31B-it` config.json, transformers 5.20.2 `models/gemma4/modeling_gemma4.py`,
llama.cpp `src/models/gemma4.cpp` (same math, checked line by line).

| | value |
|---|---|
| layers | 60: pattern 5 sliding + 1 global (global = 5, 11, ..., 59: 10 layers) |
| hidden | 5376, RMSNorm eps 1e-6, gain used as is (`x * rsqrt(mean(x^2) + eps) * w`, no `1 + w`) |
| attention heads | 32 query heads in every layer |
| sliding layers | head_dim 256, 16 KV heads (GQA 2), window 1024, RoPE theta 1e4 (full rotate-half) |
| global layers | head_dim 512, 4 KV heads (GQA 8), RoPE theta 1e6 "proportional": the first 64 of 256 frequency pairs rotate (`inv_freq_i = theta^(-2i/512)`, i < 64), the other 192 pairs are identity; **k_eq_v**: no v_proj, V = the k_proj output before k_norm / RoPE |
| attention | q = rope(q_norm(Wq x)), k = rope(k_norm(Wk x)), v = rmsnorm_noscale(Wv x or Wk x); scale 1.0 (the QK norms replace 1/sqrt(d)); causal (+ window on sliding layers) |
| block | `h += post_attn_norm(attn(input_norm(h)))`; `h += post_ffn_norm(mlp(pre_ffn_norm(h)))`; `h *= layer_scalar` (per-layer scalar from the file, `layer_output_scale`) |
| MLP | intermediate 21504, `down(gelu_tanh(gate x) * up x)` |
| embedding | vocab 262144, `embed[tok] * sqrt(5376)`; tied head (LM head = embedding matrix) |
| head | final RMSNorm, logits = 30 * tanh(logits / 30) |

Weights per layer (sliding): q 8192x5376, k 4096x5376, v 4096x5376, o 5376x8192, gate / up 21504x5376, down
5376x21504. Global: q 16384x5376, k 2048x5376, o 5376x16384. Embedding / head 262144x5376 (1.41 G params).

**The file (G4.1, read with gguf-py and models/llama3/gguf.py):** "UD-Q4_K_XL" is unsloth's name; the content is
`general.name` "Gemma-4 31B IT (smart Q4_0, QAT-lossless)", file_type 2: **every matrix is Q4_0** (411 tensors incl.
the 262144 x 5376 embedding = the tied head) + 422 F32 (norms, `layer_output_scale` [1] per layer, `rope_freqs` [256] =
64 x 1.0 then 1e30). No `attn_v` on the 10 global layers. Norm gains: |g| 1.8e-6 .. 1248, all exactly representable
in f16 (checked at fold time). Layer scalars 0.03 .. 0.97 (layer 0: 0.0986, layer 59: 0.0317): far from 1.
Q4_0 block: f16 d + 16 bytes, value j < 16 = low nibble of byte j, 16 + j = high nibble; w = d (q - 8).

## G4.2: reference (done 2026-12-14)

`models/gemma4/reference_gguf.py`: transformers' own `Gemma4ForCausalLM` (text) built on the meta device, every
Linear replaced by a Q4_0 module dequantizing on the fly (the mmapped file: no second copy; bit-equal to gguf-py's
dequantize), norms / scalars from the file, the embedding scale sqrt(5376) in f32 (llama.cpp; transformers rounds it
to bf16 = 73.5 in its own embedding module, bypassed by passing inputs_embeds). CPU f32: prefill 25 tokens 23 s, decode
~8 s / token. Greedy on "What is the capital of France? Answer in one word." = `Paris<turn|>` for the reference,
llama.cpp master (1c67757) on the file, and MLX on `bench/models/gguf_q40_to_mlx.py`'s exact conversion (Q4_0 = MLX
affine 4-bit, group 32, scale d, bias -8 d; f16 scales so d stays exact; 18 GB).

## G4.4: shapes

prefill 16 / 128 / 512 / 2048 (2048 crosses the 1024 window: masking + two sliding regimes in one call), decode
C=128 / 1024 (window edge) / 4096 / 16384 (sliding layers read at most 1024 keys; global KV 2.7 GB at 16384). Same
case names as the Llama ports. f16 activations (the torch f16 reference stays finite on all three golden cases).

## G4.5: golden data

`python -m models.gemma4.goldens`: short (23-token prompt, 64 generated), medium (503, 64), long (2100, 32); torch
f16 on MPS (f16-rounded weights) greedy + teacher-forced rows, float64 CPU passes on the exact (G-true) and the
f16-rounded (G-f16w) weights. Output ~/.cache/lokinfer/gemma4/ref/q4_0_31b_<case>.npz.

## G4.3: ops (lokinfer) and design

Basic graph (G4.7, `models/gemma4/model.py`, ops in `kernels/gpu/gemma4_basic.metal` / `gemma4_gpu.cpp`):
`dequant_q40` (nohoist: the f16 weights would be 62 GB if hoisted into init), `rmsnorm_g4` (Gemma's single rounding
`half(x r g)`; per head for q_norm / k_norm, gain ones for v_norm), `attention_g4` (head dims up to 512, explicit scale,
sliding window), `gelu_tanh_mul` (computed as x sigmoid(2z): `1 + tanh(z)` cancels in float for x << 0), `scale`,
`softcap`; reused: `gemm`, `rope_tab` (the proportional table: 64 non-zero inverse frequencies of 256; zero angles are
exact identities), `kv_write`, `embedding`, `lm_head_last`, `add`. KV: two caches, sliding f16[50, 2, P, 4096], global
f16[10, 2, P, 2048] (V = rms(raw k rows), K = rope(k_norm(raw k rows))).

Optimized (G4.9+), first design:
- Q4_0 = `BITS 40` on the 4 / 8-bit kernel family (as MXFP4 = 84 was added): group 32 (`lk_qgs`), the same nibble
  pair order as BITS 4, accumulation `acc += d (dot(x, q) - 8 sum(x))` (no bias plane: 4.5 bits / weight read).
  Decode GEMV, rms-folded GEMV, few-row, GEMM loaders, embedding gather, LM head (tied, 262144 rows, + softcap).
- Per decode layer: rmsnorm_gemm(qkv) -> q/k/v norm + RoPE + KV write (one kernel) -> attention (D 256 / 512) ->
  o GEMV -> post-attn norm + residual -> rmsnorm_gemm_geglu(gate|up) -> down GEMV -> post-FFN norm + residual + layer
  scalar. The post-norms need the whole GEMV output row (5376) before the add: a separate small kernel, or folded into
  the next op's prologue (each threadgroup recomputes rms(o): 10 KB).
- Decode floor: 17.3 GB of weights per token; at ~380 GB/s that is ~45 ms (22 tok/s). Research (agent): MLX 4-bit
  ~15 tok/s on M2 Max at 1k context (~66 ms).

### Implemented (2026-12-14 23:20): Q4_0 = bits 40 of the 4 / 8-bit family
- `kernels/gpu/f16_fused.metal`: `lk_qgs(40) = 32`; `lk_q8_gemv_ks<.., 40, VPL>` (16 or 32 values per lane: one 32-value
  lane slice = one Q4_0 block) accumulates `fma(d, fma(-8, sum x, sum x q), acc)` (llama.cpp's `block_q_n_dot_y`
  form `d (sumy * -8 + acc)`, reached independently from the BITS 4 design); `lk_q4_rmsi_gemv_ks<.., 40>` (the
  rmsnorm folded into the GEMV); `LkQ4LoaderB<.., Q40>` (steel GEMM loader: one scale per 32, `b = -8 s`, also the
  exact half path); `lk_q8_gemm_fr<.., 40>` (few-row); split-K; a `GELU` template flag on the gated variants
  (`lko_glu<GELU>`: GeGLU for Gemma, SwiGLU otherwise) + `lk_f16o_geglu_rows` for the split path; `lk_f16_dequant_q40`.
  Names `lk_q40_*`, gated ones `*_geglu`.
- Host: `prepareQBits(40)` (keys `f16.q40_gemv` / `f16.q40_gemv_geglu` / `f16.q40_half_dequant` (default 1) /
  `f16.q40_rms_gemv_fused` (default 1); no tensor (Apple10) kernels; the M > 1 rmsnorm is `lk_g4_rmsnorm`).
  Ops: `gemm_q40_opt` (no residual: Gemma's projections feed a post-norm), `gemm_add_q40_opt`,
  `rmsnorm_gemm_q40_opt`, `rmsnorm_gemm_geglu_q40_opt`, `lm_head_last_q40_opt` (f32, + `softcap_f32`),
  `embedding_q40_scaled` (Gemma's sqrt(D) folded in, float math).
- "opt" graph (`models/gemma4/model.py _build_opt`): per layer 3 (sliding) / 2 (global) rms-GEMVs for q / k / v
  (each re-reads the 10 KB row; one qkv op + a split is the next step), q / k norms + rope + kv write as in basic,
  `attention_g4` (basic), o GEMM + post-norm + add, rms-GeGLU, down + post-norm + add + layer scalar.

### Fused Gemma kernels (2026-12-14 23:38)

- `qkv_norm_rope_kv_g4`: q / k RMSNorm + rope (sliding: full table; global: proportional table) + v_norm (k_eq_v on
  global layers) + KV write (linear or ring), one 256-thread threadgroup per row.
- `postnorm_add_g4`: h = half(h + half(x * r * g)) [* layer_scalar], bit-exact vs the basic ops. Needs the file's
  `math_mode(safe)`: under the default fast math the compiler drops the inner half rounding (~1 % elements off).
- `attention_g4_dec`: key-split decode (one simdgroup per q head, lane = HD / 32 dims) + combine; ring sliding cache
  of 2048 rows (window 1024 + a 1024-row prefill chunk). Used for prefill chunks too until a flash prefill exists.
- Smoke race vs MLX sdpa (CPU goldens job running, indicative): sliding 1@3000 1.565x slower (83.8 vs 53.6 us),
  global 1@3000 1.150x slower (241 vs 210 us): L1 losers, research pass on llama.cpp FA vec / MLX sdpa_vector running.

### L1 cells (every E2E shape; 2026-12-14)

Tool: bench/external/ab_gpu_time.py MODEL=gemma4 (GPU time, dependent chains, both engines in one process) vs MLX;
llama.cpp kernels via bench/llama_compare/{gemv,mm}_vs_llama.swift (cold weights).

| op (ab case) | rows / shapes |
|---|---|
| q, qkv (sliding rms + qkv), qg, qkg (global) | 1, 16, 128, 512, 2048 |
| oq, og (o-proj + next rms-gemm) | 1, 16, 128, 512, 2048 |
| gateup (rms + gate/up + GeGLU), mlp (+ down) | 1, 16, 128, 512, 2048 |
| head (final norm + tied head + softcap, last row) | 1, 16, 128, 512, 2048 |
| g4as (sliding attention) | decode 1@128, 1@1024, 1@4096, 1@16384; prefill 16@0, 128@0, 512@0, 1024@0, 1024@1024 (PREFILL_CHUNK 1024: a 2048-token prompt runs as two 1024-row chunks) |
| g4ag (global attention) | decode 1@128, 1@1024, 1@4096, 1@16384; prefill 16@0, 128@0, 512@0, 1024@0, 1024@1024 |

### First optimization pass (G4.11-12, 2026-12-15 00:00-)

- L1 decode vs MLX (ab_gpu_time rows 1): q 0.747, qkv 0.887, qg 1.046, qkg 0.999, oq 0.785, og 0.877, gateup 0.895,
  mlp 0.882, head 0.537. vs llama.cpp's Q4_0 GEMV (bench/llama_compare/gemv_q40_vs_llama.swift): ours 0.865-0.950 on
  all 9 decode shapes (273-389 GB/s vs 236-370).
- qg loser: the rms-folded GEMV (lk_q4_rmsi_gemv, BITS 40) re-reads x and gamma in every 4-row threadgroup (as many
  bytes as the rows' weights). Fix: postnorm_add_rms_g4 writes the next block's RMSNorm y (bit-exact with
  rmsnorm_g4), the projections run as plain GEMVs (gemm_q40_opt, gemm_geglu_q40_opt). Decode C=128 79.9 -> 74.2 ms.
- Forward-pass profile (decode C=128, profile level 1): 484 kernels, kernel sum 54.8 ms, GPU span 57.8 ms, call
  74 ms: the default early commit (2 kernels, growth 4) left the GPU waiting between command buffers ->
  gpu.early_commit 0: 54.0 ms (A B A B: 70.3 / 67.0 vs 54.1 / 54.0). Kernel split: GEMVs 46.1 ms, head 2.1,
  postnorm_add_rms 3.6 (120 x 30 us), attention 1.5, qkv_norm_rope 1.4.
- Row kernels (postnorm, rmsnorm): one 256-thread threadgroup walked a 5376-wide row in 21 dependent strided steps
  per pass -> VEC path: up to 1024 threads, two half4 chunks per thread kept in registers across the passes (MLX's
  single-pass rms_norm keeps N_READS = 4 values per thread up to 4096 columns, looped above; ours covers 8192).
- qkv_norm_rope_kv: grid (rows, slot groups of 8): decode ran its 40-64 head slots 8 deep in one threadgroup.
- Q4_0 GEMM at 128 rows (q 8192 x 5376 tied MLX on every tile): aligned 32x32x64 tile when the 64x64 grid has
  200..384 threadgroups (f16.q40_k64_tiles): 0.982.
- Attention prefill: sliding flash BK 16 (g4.pf_bk256); global flash BK 8 below 512 rows (g4.pf_bk512); global
  512+ rows on the blocked path (g4.pf_blocked512): scores per query head on the stock lkm::Gemm 64x64x32 loop
  (lk_g4_gqk_hm, g4.pf_bq_hm) stored as float exp(S - tile max) + tile stats, then P V (lk_g4_gpv / lk_g4_gpv8 64 x 128
  from 1536 keys). Global decode: at least 8 splits (g4.dec_min_splits). Numbers and the rejected designs:
  docs/optimization-diaries/gemma4-31b-q40-mac-gpu.md.

### Research report (G4.3, 2026-12-14; agent read llama.cpp master ca230f7 and MLX main 30cf178 source)
- **llama.cpp Q4_0 GEMV** (`kernels/mul_mv.metal`, `mul_vec_q_n_f32_impl`): `N_R0_Q4_0 = 4` rows per simdgroup,
  `N_SG_Q4_0 = 2` simdgroups (8 rows / threadgroup); each thread half a block (16 values), y pre-scaled by 1, 1/256,
  1/16, 1/4096 and the quants masked as uint16 without shifts; `d * (sumy * -8 + acc)`; simd_sum. Old Apple table
  (discussion #4167, Llama-2 7B, M2 Max 30-core): Q4_0 tg 61 t/s ~ 230 GB/s vs F16 325 GB/s: the Q4_0 GEMV is
  ALU / dequant bound on Apple8 -> headroom.
- **MLX** `qmv_fast` (2 simdgroups x 4 rows, 16 values per thread, needs K % 512 == 0 else `qmv`): K = 5376 is not a
  multiple of 512 (5376 = 10.5 x 512) -> MLX runs the slower `qmv` on q / k / v / gate / up (K 5376); down (K 21504 =
  42 x 512) and o (8192 / 16384) take qmv_fast.
- **Prefill on Apple8**: llama.cpp rows 2-16 `kernel_mul_mv_mma_q4_0_f32_nt{1,2,4}_rt{1,2}` (8x8 simdgroup MMA, K split
  over simdgroups, `as_type<half2>(q | 0x6400)` exact nibble -> half), >= 17 rows `kernel_mul_mm` (64 x 32 x 32 tiles,
  4 simdgroups, Q4_0 dequantized into threadgroup memory). MLX: `qmv` up to 6 rows (M2 Max, big layers), then
  `qmm_t` 32 x 32 x 32 (2 x 2 simdgroups).
- **Attention**: llama.cpp decode = flash-attn vec kernel (32 lanes per KV row at D 256 / 512, nwg 32 KV splits + a
  reduce; master reads KV once per query head, the GQA-sharing PR #30728 is opt-in); prefill = 8x8 MMA FA, Q 8 x C 64,
  nsg 8 at D 512 (~28 KB smem). MLX: `sdpa_vector` D 256 / 512 (threadgroup = the G query heads of one KV head: KV read
  once per group); 2-pass only from 4096 keys; D 512 prefill on Apple8 = unfused (GEMM + softmax) or blocked from 1024
  rows -> our D 512 prefill attention is a likely big win over MLX.
- **Fusions in the references**: llama.cpp fuses RMS_NORM + MUL (+ ADD) (the post-norms + residual), GeGLU is one op
  separate from the GEMMs, softcap = 3 ops, layer scalar = 1 MUL, no QK-norm + RoPE fusion. mlx-lm: rms_norm /
  quantized_matmul per Linear / gelu_approx * up / softcap uncompiled for the text model: everything separate.
- Reported numbers: none credible for 31B Q4_0 on M2 Max; the agent's scaling estimate ~13 tok/s decode, pp512
  ~100-115 tok/s for llama.cpp (to be measured, G4.6).
- Next design steps from this: (1) GEMV shape at K 5376 (21 x 256: 168 lanes of 32 values -> 4 simdgroups x 32 lanes
  leave 40 lanes in a second pass; try 7 x 32 x 24 splits / VPL 16 / 3 simdgroups); (2) one qkv rms-GEMV + a fused
  q / k / v norm + rope + kv write; (3) post-norm + residual + layer scalar in one kernel (or folded into the next
  rms-GEMV's prologue); (4) GQA-sharing decode attention for D 256 (G 2) / D 512 (G 8: 8x less KV traffic per query
  head than a per-head kernel); (5) a D 512 prefill flash kernel (MLX has none on Apple8).
