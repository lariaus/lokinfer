# Qwen3.8 27B UD-Q5_K_M port (Mac GPU): plan and status

User goal (2026-12-17 19:25): port `unsloth/Qwen3.8-27B-GGUF` / `Qwen3.8-27B-UD-Q5_K_M.gguf` on the Mac GPU with
`docs/how-to-port-model.txt`, "optimize the hell out of this model and beat the fastest reference frameworks" (steps
14-15 required). Forward pass only (L1 kernels, then L2 forward pass; no E2E). Todo: `docs/todo.md` section Q38 + the
dashboard TODO. Diary: [optimization-diaries/qwen38-27b-q5km-mac-gpu.md](../optimization-diaries/qwen38-27b-q5km-mac-gpu.md).

## Status

| step | status |
|---|---|
| Q38.0 todo + plan | done 2026-12-17 (this doc) |
| Q38.1 study | done 2026-12-17 19:37 (below) |
| Q38.2 reference | done 2026-12-17 19:43 (below) |
| Q38.3 ops + research | done 2026-12-17 19:45 (below; f32 gains, partial RoPE by permutation) |
| Q38.4 shapes | done 19:45: prefill 16 / 128 / 512 / 2048, decode C=128 / 1024 / 4096 / 16384 (bench/perfdb.py) |
| Q38.5 goldens | in progress (models/qwen38/goldens.py; 1st run killed 19:53: swap, fixed) |
| Q38.6 baselines | in progress: llama.cpp 3c7ab9a built; MLX converter written (bench/models/gguf_qwen38_to_mlx.py) |
| Q38.7 basic kernels + op tests | kernels + 64 op tests pass 19:57; model.py (fold + basic graph) written, fold pending |
| Q38.8 E2E forward-pass test | |
| Q38.9-10 fused kernels | |
| Q38.11-12 first optimization (L1) | |
| Q38.13 results + homepage | |
| Q38.14-15 beat everyone (L1 + L2) | |
| Q38.16 doc sweep | |

## Q38.1: the model

Text decoder of `Qwen3_5ForConditionalGeneration` (`qwen3_5_text`; the vision tower and the MTP head are not part of
the forward pass). A hybrid: 64 layers, pattern 3 Gated DeltaNet ("linear_attention") + 1 gated full attention
(layers 3, 7, ..., 63: 16 layers; 48 GDN layers).

| | value |
|---|---|
| hidden | 5120, RMSNorm eps 1e-6 |
| MLP | dense SwiGLU, intermediate 17408 |
| full attention | 24 query heads, 4 KV heads (GQA 6), head_dim 256, QK RMSNorm, output gate (q_proj emits q + gate), partial RoPE: 64 of 256 dims, theta 1e7, mRoPE sections [11, 11, 10] (text: one position id) |
| Gated DeltaNet | 16 key heads x 128 (q, k), 48 value heads x 128 (v), causal conv1d kernel 4 on q|k|v (10240 channels), per-head state 128 x 128 f32, gated RMSNorm (gain [128]) times silu(z), output 6144 -> 5120 |
| embedding / head | vocab 248320, untied |

**The file** (read with gguf-py, arch `qwen35`, 19.87 GB, imatrix "UD" mix, file_type 17 = Q5_K_M): block_count 65 =
64 layers + the MTP layer (`nextn.*`, skipped). A mixed file, the format varies per layer and per matrix:

| matrix | formats (count) |
|---|---|
| attn_qkv (GDN q|k|v, 5120 -> 10240) | Q5_K 29, Q6_K 15, Q4_K 2, Q8_0 2 |
| attn_gate (GDN z, 5120 -> 6144) | Q5_K 24, Q6_K 15, Q8_0 5, IQ4_XS 3, Q4_K 1 |
| ssm_alpha / ssm_beta (5120 -> 48) | Q8_0 |
| ssm_out (6144 -> 5120) | Q6_K 28, Q5_K 13, Q8_0 7 |
| attn_q (5120 -> 12288 = q + gate) | Q5_K 11, Q6_K 5, Q4_K 1 (incl. MTP) |
| attn_k / attn_v (5120 -> 1024) | mostly Q8_0 |
| attn_output (6144 -> 5120) | Q6_K 13, Q8_0 3, Q5_K 1 |
| ffn_gate / ffn_up / ffn_down | Q5_K most, Q6_K, a few IQ4_XS / IQ4_NL / Q4_K / Q8_0 |
| token_embd | Q4_K; output (head) Q6_K |
| norms, ssm_a, ssm_dt.bias, ssm_conv1d, ssm_norm | F32 |

Bytes: Q5_K 9.46 GB, Q6_K 7.33, Q4_K 1.08, Q8_0 1.07, IQ4_XS 0.76, IQ4_NL 0.15, F32 0.01. New weight formats for
lokinfer: Q5_K, IQ4_XS, IQ4_NL (Q4_K, Q6_K, Q8_0 exist). Decode streams ~18.8 GB per token (all but the embedding and the
MTP layer): the DRAM floor at ~364 GB/s is ~52 ms per token.

### Exact math (transformers 5.20.2 `models/qwen3_5/modeling_qwen3_5.py`, llama.cpp `src/models/qwen35.cpp` +
`delta-net-base.cpp`, converter `conversion/qwen.py`)

Top level: `h = embd[ids]` (no scale); per layer `h += mixer(rms(h) * attn_norm)`, `h += down(silu(gate x) * up x)`
with `x = rms(h) * post_attention_norm`; head = `output @ (rms(h) * output_norm)`. RMS statistics in f32, eps 1e-6.

**Norm gains in the GGUF are plain `x * w`**: HF's Qwen3_5RMSNorm is zero-centred (`x * (1 + w)`), and the converter
adds the 1 to every `*norm.weight` except the GDN output norm (`ssm_norm`, HF's RMSNormGated `w * x`). File check:
attn_norm mean 0.97, output_norm 1.94, ssm_norm 0.87.

Full attention (16 layers): `attn_q` emits 12288 = per head [q (256) | gate (256)] interleaved (HF
`view(..., -1, 512).chunk(2)`); q / k RMSNorm per head (256) before RoPE; NeoX RoPE on dims 0..63 only, pairs
(d, d + 32), `inv_freq_i = 1e7^(-2i/64)`, dims 64..255 unrotated (interleaved mRoPE = plain RoPE for text: T / H / W
positions equal); GQA 6 (head h uses KV head h // 6); scale 1/16; `o *= sigmoid(gate)` (sigmoid, both engines; the
config's output_gate_type "swish" is not read by HF); `attn_output` 6144 -> 5120.

Gated DeltaNet (48 layers), per token:
1. `qkv = attn_qkv x` [10240] = q (16 x 128) | k (16 x 128) | v (48 x 128); `z = attn_gate x` [48 x 128];
   `b = ssm_beta x`, `a = ssm_alpha x` [48].
2. Causal depthwise conv over the 10240 channels, kernel 4, zero history, then SiLU:
   `y[c, t] = silu(sum_k w[c, k] x[c, t - 3 + k])` (`ssm_conv1d` [10240, 4] F32, tap 3 = the current token). State =
   the last 3 pre-conv inputs per channel.
3. q, k: L2 norm in f32, `x * rsqrt(sum(x^2) + 1e-6)` (eps inside the sqrt); q scaled by 1/sqrt(128).
4. `beta = sigmoid(b)`; `g = softplus(a + ssm_dt.bias) * ssm_a` (`ssm_a` = -exp(A_log), stored by the converter,
   all negative); decay `exp(g)`.
5. **Head mapping in GGUF order: value head j uses key head j % 16 (tiled).** The converter reorders HF's grouped V
   heads (HF: j // 3) to tiled order in v rows, conv V channels, z rows, beta / alpha rows, ssm_a, dt bias, and the
   ssm_out columns, so the layer output is unchanged. Using `j // 3` on the GGUF is the trap.
6. State `S_j` [128 (k) x 128 (v)] f32, zero at the start: `S *= exp(g)`; `delta = beta (v - S^T k)`;
   `S += k delta^T`; `o = S^T q`.
7. `o = rms(o_j) * ssm_norm * silu(z_j)` per head (128, gain shared by the heads); `ssm_out` 6144 -> 5120.

Prefill can run the chunked form (fla / HF `torch_chunk_gated_delta_rule`, chunk 64: within-chunk decays
Gamma_ij = exp(cum_i - cum_j), a unit lower-triangular solve for the WY factors, then one state update per chunk);
it must equal the recurrence up to rounding. The MTP layer (`blk.64`, `nextn.*`) is skipped.

Weight decoders (`models/llama3/gguf.py`, 2026-12-17): Q5_K / IQ4_NL / IQ4_XS added, bit-equal to gguf-py's
`dequantize` on the first 64 rows of a tensor of each of the file's six formats.

## Q38.2: reference (done 2026-12-17 19:43)

`models/qwen38/reference_gguf.py`: the file's arithmetic in plain torch (float64 / float32 CPU, float16 MPS), GGUF
head order, weights dequantized on the fly from the mmapped file (one copy), layer-major forward, the exact GDN
recurrence token by token, caller contract `State` (KV caches + conv history + f32 states), `greedy`. Not
transformers' modules: those hardcode float32 inside the GDN (no float64 truth).
- Checked against transformers 5.20.2's own `Qwen3_5TextModel` on the real weights of layers 0-3 converted back to
  HF order (norm gains - 1, tiled -> grouped value heads, A_log = log(-ssm_a), ssm_out columns),
  `tests/models/test_qwen38_reference.py` (long): prefill 70 tokens (crosses HF's 64-token GDN chunk) + 3 cached
  decode steps, max relative error 1.6e-7 .. 4.5e-7 (f32 level; HF runs its chunked GDN, ours the recurrence).
- Torch dequantizers bit-equal to the numpy ones (= gguf-py) for all six formats.
- Greedy, chat prompt "What is the capital of France? Answer in one word." (24 tokens, thinking off): reference f16
  MPS `Paris<|im_end|>` = llama.cpp master 3c7ab9a (Metal) `Paris` + end of text; same 24 prompt ids. The MPS
  reference: load 14 s, ~3.5 s per decode token (every matrix dequantized per call), and it pushes the Mac into swap
  (raw bytes on the GPU + the file cache): goldens use it sparingly.

## Q38.3 research (2026-12-17, agents reading llama.cpp / MLX / oMLX / fla source)

- No Metal engine runs a chunked GDN: llama.cpp (`kernels/gated_delta_net.metal`, PR #20361: one fused recurrent
  kernel for every batch, one simdgroup per state row, 4 f32 state values per lane, two simd_sum per token), mlx-lm
  (`kernels/gated_delta.py`: packed variant 4 lanes per row x 32 contiguous f32, 8 rows per simdgroup), oMLX
  (`gated_delta_pipelined`: 8 lanes per row, 12-token blocks staged in threadgroup memory, software-pipelined; its
  chunked WY experiment was not adopted). llama.cpp PR #33645 (open): 8 lanes per row for prefill, GDN 1.4-3.4x
  faster, end-to-end +4-12 %.
- fla chunk_gated_delta_rule (C = 64): UT transform T = (I + strict_lower(K_beta K^T . Gamma))^-1, U = T beta V,
  W = T (K_beta . exp(gamma)), then per chunk V_new = U - W S, O = (Q . exp(gamma)) S + tril(Q K^T . Gamma) V_new,
  S = exp(gamma_C) S + (K . exp(gamma_C - gamma))^T V_new: ~83 k multiply-adds per token per head as 8x8 MMAs vs
  ~65.5 k scalar for the recurrence.
- Cost split: the GDN core is ~0.3 GFLOP per token vs ~54 GFLOP of matmuls (~0.6 %); prefill = quantized GEMMs over
  six formats, decode = GEMV bandwidth (~18.8 GB per token). GDN state 151 MB read + written per decode token.
- llama.cpp Q5_K GEMV (`mul_mv.metal` kernel_mul_mv_q5_K_f32_impl): 2 simdgroups, 1 row each; nibbles unshifted
  (`& 0x0F`, `& 0xF0` / 16); the 5th bit in a separate accumulator x 16; the min once per block from sum(y). Rows
  2-16: `mul_mv_mma.metal` kernel_mul_mv_mma_q5_K_f32 (8x8 MMA, 0x6400 bias trick); above: mul_mm 64x32 tiles,
  dequantized to half in threadgroup memory.
- Published numbers: llama.cpp PR #27390, M2 Ultra, qwen35 27B Q8_0: pp2048 ~400 t/s, tg32 ~21.6. oMLX community
  page, M2 Max 30-core, Qwen3.5-27B 4-bit: ~89 pp / 13 tg tok/s (end to end); Qwen3.6-27B: ~90 pp / 20.8 tg.
- Baseline candidates: llama.cpp on the file itself (exact); MLX (mlx-lm 0.32.2, qwen3_5) and oMLX on a conversion
  (no exact MLX form for IQ4 / Q5_K mins: caveat); Ollama / LM Studio wrap llama.cpp or MLX (not separate).

## Q38.3: ops (2026-12-17 19:45)

Per token (D = 5120). Reuse = existing lokinfer op as is; param = existing op with another parameter / layout; new.

| op | shapes | lokinfer |
|---|---|---|
| embedding (Q4_K table 248320 x 5120) | ids [T] -> [T, 5120] | reuse: embedding_qk_opt("q4k") (planar Q4_K) |
| RMSNorm, **f32 gain** | [T, 5120] | new variant: the gains are 1 + bf16 in f32, NOT f16-exact (4.9e-4 off); kernels take f32 g |
| matrices, six formats | 5120 -> 10240 / 6144 / 48 / 12288 / 1024 / 17408; 6144 -> 5120; 17408 -> 5120 | Q6_K / Q4_K / Q8_0: reuse (qk / q80 families); **Q5_K, IQ4_XS, IQ4_NL: new** (dequant first, then GEMV / GEMM kernels). Lossless reductions: Q4_K -> Q5_K (high bit 0), IQ4_NL + IQ4_XS -> one IQ4 layout (nibbles + per-32 f32 scale d (ls - 32), exact) |
| q / gate split | [T, 12288] interleaved per head | fold: q rows and gate rows as two row views (row permutation, exact on quantized rows) |
| q_norm / k_norm per head (256, f32 gain) | [T, 24 x 256], [T, 4 x 256] | param (f32 gain) |
| partial RoPE (dims 0..63 of each 256 head, pairs (d, d + 32)) | q, k | param: rope_tab with head_dim 256 and a 128-entry table (32 frequencies, 96 zeros = identity pairs) after a fold-time permutation of q / k head dims (orig 32..63 -> 128..159, 64..159 -> 32..127): rope_tab rotates pairs (j, j + 128); q . k and the per-head norm are invariant under the same permutation of q and k, v is untouched |
| KV write + causal GQA attention (24 / 4 heads, 256, scale 1/16) | caches [C, 1024] | reuse: kv_write + attention_g4 (head dim <= 512, any GQA) |
| sigmoid(gate) * attn | [T, 6144] | new elementwise (fused into attention / o GEMV later) |
| GDN causal conv (kernel 4, state 3 rows) + SiLU | [T, 10240], weights f32 [10240, 4] (tiny taps underflow f16) | new |
| GDN q / k L2 norm, q / sqrt(128), beta = sigmoid(b), decay = exp(softplus(a + dt) ssm_a) | | new (one op with the recurrence) |
| GDN recurrence, state f32 [48, 128, 128] per layer | [T, 48 x 128] | new |
| gated RMSNorm (per 128 head, f32 gain) x silu(z) | [T, 6144] | new |
| SwiGLU | [T, 17408] | reuse silu_mul (fused later) |
| final norm + LM head (Q6_K 248320 x 5120) | last row | reuse: lm_head_last_qk_opt("q6k") |

Caller contract: `(ids i64[T], pos i64[1], kv f16[16, 2, P, 1024], conv f16[48, 3, 10240], ssm f32[48, 48, 128, 128])`
-> last-row logits; pos = 0 starts a sequence (the GDN ops read zero history instead of the state then: chunked
prefill and benchmark calls at position 0 need no reset).

## Q38.6: baselines (in progress, 19:57)

- llama.cpp master 3c7ab9a (2026-12-17), Metal, on the GGUF itself: llama-bench prefill `-p 16,128,512,2048 -n 0`,
  decode `-p 0 -n 16 -d 128,1024,4096,16384`, flash attention on.
- MLX (mlx 0.32.5, mlx-lm 0.32.2 qwen3_5) on `bench/models/gguf_qwen38_to_mlx.py`'s conversion, the same bits per
  matrix: Q8_0 -> 8-bit g32 (exact), Q5_K / Q4_K -> 5 / 4-bit g32 with scale f16(d sc), bias f16(-dmin m); Q6_K (per-16
  scales) and IQ4 (non-linear codebook) have no MLX form -> requantized at 6 / 4 bits g32. MLX packing = LSB-first
  bitstream (checked with mx.dequantize). Value heads un-tiled to HF's grouped order (MLX's kernel: key head = j / 3).
  Verify = the goldens' first words (values are close, not identical).
- oMLX (tuned GDN kernels): candidate, to check after MLX.

## Q38.9-12 research (2026-12-17 20:05, agent reading llama.cpp master kernels/ + MLX / mlx-lm source; design only)

Sources: llama.cpp `ggml/src/ggml-metal/kernels/{mul_mv,mul_mm,mul_mv_mma,gated_delta_net,ssm}.metal`,
`ggml-metal-{ops,common,fusion}.cpp`, PRs #20361 / #20437 / #25788; MLX `backend/metal/kernels/quantized.h` +
`quantized.cpp`, PR ml-explore/mlx#4860 (qmv_mma) and #5040; mlx-lm `kernels/gated_delta.py`, PR #1870; oMLX
benchmark https://omlx.ai/benchmarks/rnj92ss2.

- llama.cpp Q5_K GEMV: 1 row / simdgroup, 2 simdgroups; 8 lanes per 256-block, 4 blocks in flight; 5th bit as a
  second accumulator (sum of y where the bit is set, x16), mins via precomputed sum(y) per 8; byte loads.
  Q6_K: 2 rows / simdgroup, 16 lanes per block, int8 rebuild. Routing: T 2-16 -> mul_mv_mma (8x8 simdgroup tiles,
  K split over simdgroups, weights read once for all tokens; dedicated Q5_K kernel); T > 8-16 -> mul_mm 64x32, NK 32,
  half dequant into 6 KB threadgroup memory. So our T=16 competes with mv_mma, T >= 128 with mul_mm.
- GDN: llama.cpp and mlx-lm both run prefill as the sequential per-token recurrence (no chunked kernel).
  llama.cpp: one simdgroup per value row, 4 f32 per lane, transposed state. mlx-lm "packed" (default Dk=128): 4 lanes
  per value row, 8 rows per simdgroup, 32 state floats per lane, 2 shuffles per reduction.
- MLX qmv_fast 8 rows / TG, x pre-scaled by 1/16/256 to skip shifts; qmv_mma for 3-16 rows on large shapes
  (1.5-1.8x over qmv at 8-16 rows per #4860).
- Published: llama.cpp 27B Q8_0 (likely M2 Ultra) pp2048 407, tg 20.4 t/s; oMLX M2 Max 38-core 27B 4-bit
  PP 115.9, TG 20.8 (~78 % of peak bandwidth).

Ranked design ideas (ours to write; nothing copied):
1. Chunked GDN prefill (WY form, chunk 64, simdgroup-matrix) for T >= 128: neither reference has one.
2. Fold-time lossless repack of Q5_K / Q6_K for wide (16 B) loads: nibble + high-bit planes, planar meta.
3. Few-row MMA GEMV for T=16 (weights dequantized once, 8x8 MMA, split K).
4. Fused input projections: GDN qkv+z+beta+alpha, attention q+gate+k+v, FFN gate+up with SwiGLU epilogue.
5. One fused GDN decode kernel: conv + SiLU + L2 norms + g/beta + packed recurrence + gated norm.
6. Prefill GEMM with larger tiles than 64x32 (64x64 / 128x64), double-buffered dequant.
7. Split-K / occupancy for down-proj (K=17408) and the 1 GB Q6_K lm_head; barrier-free independent dispatches.
8. Epilogue fusions (residual + RMSNorm), split-K flash-decode for the 16 attention layers at 4k-16k.
