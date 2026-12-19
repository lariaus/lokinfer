# Gemma 4 26B-A4B QAT (UD-Q4_K_XL GGUF) port, Mac GPU (G26)

User, 2026-12-19: port `unsloth/gemma-4-26B-A4B-it-qat-GGUF` / `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` on the Mac GPU
with docs/how-to-port-model.txt and beat the fastest reference frameworks. Forward pass only (Level 1 kernels, Level 2
forward pass). Status / todo: docs/todo.md "G26"; experiments: docs/optimization-diaries/gemma4-26b-q40-mac-gpu.md.

## Status

| step | status |
|---|---|
| G26.0 todo + dashboard | done 07:04 |
| G26.1 study | done: below |
| G26.2 PyTorch GGUF reference | done: models/gemma4moe/reference_gguf.py (greedy "The capital of France is Paris.") |
| G26.3 ops + research | done: below; source map [gemma4-26b-moe-research.md](gemma4-26b-moe-research.md) |
| G26.4 shapes | done: the 8 cases of the 31B port (prefill 16 / 128 / 512 / 2048, decode C=128 / 1024 / 4096 / 16384) |
| G26.5 goldens | done: models/gemma4moe/goldens.py (+ g_true_router_gap) |
| G26.6 baselines | (user 2026-12-19: references run on this model's exact weights only, no other community checkpoints) done: llama.cpp prefill 53.6 / 168.4 / 502.9 / 2709.6 ms, decode 11.30 / 12.09 / 12.63 / 14.65 ms; MLX (mlx-lm router convention) 67.0 / 233.4 / 648.1 / 2612.5, 15.29 / 16.07 / 16.49 / 19.60 ms. 11:15: llama.cpp master 53e4a1a, prefill best of -ub 512 / 2048: prefill 2048 2420.7 ms (fastest reference now), decode 11.29 / 11.97 / 12.54 ms |
| G26.7 basic implementation | done: moe_router_g4 / moe_gemm_q40 / moe_wsum (22 op tests), models/gemma4moe/model.py |
| G26.8 E2E test | done: tests/models/test_gemma4_26b.py, basic 6 / 6 (MoE router near-tie rules) |
| G26.9-10 fusion design + opt kernels | done: router_opt, fused decode expert GEMVs, postnorm3, grouped expert GEMMs (moe_map + tiled BM 16 + wsum) |
| G26.11 L1 | done 08:41: 51 / 51 E2E cells vs MLX ([scorecard](gemma4-26b-mac-l1-scorecard.md)); moe re-raced 10:26 (0.501 .. 0.903) |
| G26.12-13 L2 record + results page | done 08:56: 8 / 8 ahead of the fastest reference |
| G26.14-15 widen the margins | closed 16:20 (user: "good enough, stop opti"): T = 1 decode graph, subnormal expert GEMVs, row-skipping grouped GEMMs, router MMA, k64 / split-K dense tiles, ML / KP flash attention (diary); final page 8 / 8, L1 51 / 51 |
| G26.16 docs + normal suite | done 16:31: [docs/models/gemma4-26b.md](../models/gemma4-26b.md), scorecard, diary; normal suite green 16:14; forward-pass model tests (26B + 31B, --run-slow) 19 passed, 3 skipped (31B basic: short only) 16:31 |

## G26.1 The model

| | value |
|---|---|
| layers | 30: 5 sliding + 1 global, repeated (global = 5, 11, 17, 23, 29) |
| hidden | 2816; RMSNorm eps 1e-6, gain as is |
| attention | 16 q heads; sliding: head 256, 8 KV heads, window 1024, RoPE 1e4; global: head 512, 2 KV heads, k_eq_v (no attn_v), proportional RoPE 1e6 (rope_freqs) |
| dense MLP | GeGLU 2112 (gate / up / down) |
| MoE block | 128 experts, top 8, expert GeGLU 704 (`ffn_gate_up_exps` [128, 1408, 2816] = gate rows 0-703, up 704-1407; `ffn_down_exps` [128, 2816, 704]) |
| embedding / head | 262144 x 2816 Q4_0, tied, x sqrt(2816) in f32; logits 30 tanh(z / 30) |
| file | every matrix Q4_0 (14.19 GB, experts 12.8 GB), F32 norms / router (0.05 GB) |

Layer (transformers Gemma4TextDecoderLayer, checked against the file):

    h += post_attn_norm(attn(attn_norm(h)))
    m1 = post_ffw_norm_1(mlp(ffn_norm(h)))
    w, idx = router(h)                      # on the residual h, not the normed one
    m2 = post_ffw_norm_2(sum_k w_k expert_{idx_k}(pre_ffw_norm_2(h)))
    h += post_ffw_norm(m1 + m2)
    h *= layer_output_scale

Router: `softmax(W_r (rms(h) * scale / sqrt(2816)))` in f32 (rms without gain, W_r = `ffn_gate_inp` f32 [128, 2816],
scale = `ffn_gate_inp.scale` = 31.25 everywhere: the file holds transformers' raw scale, the 1/sqrt(D) is NOT folded,
checked by greedy output), top 8, renormalized to sum 1, times `ffn_down_exps.scale[e]` (per-expert scale, 0.98-1.02).

Bytes per decode token: attention + dense MLP + head row ~0.5 GB (embedding row only; the tied head reads 0.41 GB), the 8
selected experts x 30 layers ~0.8 GB: ~1.3 GB per token plus the LM head = ~1.7 GB -> a ~5-6 ms decode floor at
~300 GB/s. Prefill: each token touches 8 experts; at 128+ tokens almost every expert is used per layer (grouped GEMM).

## G26.3 Ops (what is reused, what is new) and research

Reused from the 31B port (models/gemma4, kernels/gpu/gemma4_*.metal, f16_fused.metal BITS 40): Q4_0 GEMV / few-row /
steel GEMMs, the q / k / v norm + RoPE + KV write kernel, sliding (ring) and global attention (head 256 / 512, k_eq_v),
rmsnorm variants, GeGLU, embedding x sqrt(D), the tied Q4_0 head + soft cap. Different shapes: hidden 2816 (was 5376),
16 q heads (32), 8 / 2 KV heads (16 / 4), dense MLP 2112 (21504).

New (the MoE block), per layer:

| op | decode (T = 1) | prefill (T rows) |
|---|---|---|
| router: rms (no gain) x scale / sqrt(D), f32 GEMV [128, 2816], softmax, top 8, renorm | one fused kernel (one simdgroup per row: llama.cpp kernel_topk_moe_f32) | same, per row |
| pre_ffw_norm_2 (second norm of the same residual) | fused with the router / the dense pre-norm (one read of h) | same |
| expert gate_up GEMV + GeGLU, 8 experts | one launch over 8 x 704 outputs (gather by id), GeGLU in the epilogue (no engine fuses this on Metal) | grouped GEMM: rows sorted per expert (id map pre-pass), small tiles at few rows per expert (128 experts x top 8: T = 32 -> 2 rows per expert) |
| expert down GEMV x (w_k x per_expert_scale) + sum over 8 | one launch, weighted sum in the epilogue (no atomics: one threadgroup owns an output slice for all 8 experts) | grouped GEMM + per-row weighted gather-sum |
| post_ffw_norm_1 / _2, add, post_ffw_norm, residual, layer scalar | one row kernel | same |

Research (2026-12-19, sources read; details in the diary):
- llama.cpp src/models/gemma4.cpp: router on the post-attention residual: rms (no weight) x 1/sqrt(2816) x
  ffn_gate_inp.scale -> f32 logits; build_moe_ffn(GELU, norm_w, SOFTMAX, merged gate_up; per-expert scale as a weight
  scale on ffn_down_exps, PR #28898). Metal: mul_mv_id at < 32 tokens (Q4_0: 4 rows / simdgroup, 2 simdgroups, no
  gate_up fusion), mul_mm_id + map0 pre-pass from 32 tokens (64 x 32 tiles: experts padded to 32 rows), fused
  topk_moe + moe_reduce (PR #28948: +7 % tg; M2 Ultra 26B.A4B Q4_0: tg32 115.7 t/s, pp2048 2223 t/s). Open PR #30047
  (few-row MMA for mul_mat_id: 1.4-2.4x at 32-192 tokens) shows the padding waste master still has.
- MLX (mlx-lm gemma4_text, SwitchGLU): top 8 on logits then softmax over 8 (same math), gather_qmv / gather_qmm_rhs
  (sorted from 8 tokens, rhs kernel from 4 rows per expert), gate and up separate. Baseline repo:
  mlx-community/gemma-4-26B-A4B-it-qat-q4_0-mlx-aligned (group 32, the QAT scales, 15.8 GB).
- vLLM / SGLang fused_moe: moe_align_block_size (sort per expert, pad to BLOCK_M), routed weight in the down epilogue.
- Numerics: router in f32, ties to the lowest index (llama.cpp #31084); expert activations can overflow f16 in prefill
  (llama.cpp #26223 / #30896): keep f32 accumulators and check the expert GEMM output range.

## G26.7 Basic implementation plan

Research (2026-12-19 07:13): llama.cpp tests/test-backend-ops.cpp `test_mul_mat_id` (n_mats 1-160, n_used 1-128, b
broadcast or per-slot input rows, n 1-33, k 32-7168, quantized A) and `test_topk_moe` (softmax gating, norm over the
selected weights, unique logits so ties do not flake): the test grid below copies that spread.

Three new basic ops (kernels/gpu/gemma4moe_basic.metal, host kernels/gpu/gemma4moe_gpu.cpp, Python
python/lokinfer/ops/f16_gpu.py "Gemma 4 MoE"; float math, one rounding at each f16 output):

| op | contract |
|---|---|
| `moe_router_g4_f32_gpu(h f16[T, D], w f32[E, D], scale f32[D], pes f32[E], k, eps)` | -> (ids i32[T, k], wts f32[T, k]): x = h rsqrt(mean(h^2) + eps) scale D^-1/2, logits = w x (f32), top k by logit (descending, ties to the lowest index), wts = softmax over the k logits x pes[id]. One threadgroup per row. |
| `moe_gemm_q40_f16_gpu(x f16[R, K], q u8[E Nt, K / 2], s f16[E Nt, K / 32], ids i32[T, k], experts, row0, rows)` | -> f16[T k, rows]: out[t k + j, n] = x[r] . W_{ids[t, j]}[row0 + n] with r = t (R = T, the input shared by the k slots) or t k + j (R = T k). One simdgroup per output. row0 / rows select gate (0, 704) or up (704, 704) inside the stacked gate_up without a copy. |
| `moe_wsum_f16_gpu(y f16[T k, N], wts f32[T, k])` | -> f16[T, N] = sum_j wts[t, j] y[t k + j] (f32, j order). |

Fold (models/gemma4moe/model.py, ~/.cache/lokinfer/gemma4moe/weights_26b_q4_0, planar Q4_0 like the 31B fold): per
layer qkv / qk, o, gateup (dense), down, exps_gu (128 x 1408 rows), exps_dn (128 x 2816 rows), router.w / router.scale /
router.pes (f32), norms ln1, post_attn, ln2, post_ffn, post_ffn1, post_ffn2, ln2b (pre_ffw_norm_2), q_norm, k_norm.
Basic graph = the 31B basic graph (shapes from Config) + the MoE block:

    m1 = rmsnorm(gemm(gelu_mul(gemm(rmsnorm(h, ln2), gate), ...), down), post_ffn1)
    ids, wts = moe_router(h, router.*)
    x2 = rmsnorm(h, ln2b)
    e = gelu_tanh_mul(moe_gemm(x2, exps_gu, ids, 0, 704), moe_gemm(x2, exps_gu, ids, 704, 704))
    m2 = rmsnorm(moe_wsum(moe_gemm(e, exps_dn, ids, 0, 2816), wts), post_ffn2)
    h = scale(h + rmsnorm(m1 + m2, post_ffn), layer_scalar)

Tests: tests/kernels/test_gemma4moe_gpu.py vs float64 (router: ids exact on unique logits, wts ~f32; gemm / wsum: one
f16 rounding + f32 term), experts {1, 4, 8, 128}, k {1, 2, 8}, T {1, 3, 9, 33}, K {32, 96, 704, 2816}, shared and
per-slot inputs, row0 > 0.

## G26.9 Fusion design (2026-12-19 07:51)

Research: [gemma4-26b-moe-research.md](gemma4-26b-moe-research.md) (three agents + the first pass: llama.cpp Metal /
CUDA / Vulkan, MLX, vLLM, SGLang, TRT-LLM, Marlin, mistral.rs, uzu, papers). Dispatch count is the decode lever
(llama.cpp Metal ~20 dispatches per layer, ~10 for the MoE block; MoE decode reaches only ~34-50 % of the roofline in
published traces because of the dependent single-token chain).

Reused from the 31B opt graph (models/gemma4/model.py `_build_opt`, at D 2816 / 16 q heads / 8 + 2 KV heads):
gemm_q40_opt (qkv, o; dense gate_up via gemm_geglu_q40_opt, dense down), qkv_norm_rope_kv_g4 + attention_qkv_g4_dec /
attention_g4_dec + the prefill flash paths, postnorm_add_rms_g4, embedding_q40_scaled, lm_head_last_q40_opt + softcap.

Decode layer (T = 1), target 8 dispatches (llama.cpp ~20):

| # | kernel | does |
|---|---|---|
| 1 | gemm_q40_opt (reuse) | qkv from y (the previous layer's fused next-norm) |
| 2 | attention_qkv_g4_dec (reuse) | q / k norms, RoPE, cache row, attention |
| 3 | gemm_q40_opt (reuse) | o |
| 4 | postnorm_add_rms2_g4 (new) | h += rms(o, post_attn); y_dense = rms(h, ln2), x_moe = rms(h, ln2b) (one rms, two gains, bit-exact with rmsnorm_g4) |
| 5 | moe_router_g4 (opt, new) | logits f32 = W_r (h r scale / sqrt(D)) over many threadgroups (1.44 MB f32: one TG per 4-8 experts), last-arriving TG (atomic counter) does top 8 + softmax x pes -> ids, wts |
| 6 | moe_gateup_geglu (new) | ONE grid: dense gate_up rows (2 x 2112, from y_dense) + 8 experts x (gate r, up r + 704) (from x_moe), GeGLU in the epilogue -> m_dense f16[2112], e f16[8, 704] |
| 7 | moe_down_combine (new) | ONE grid: dense down rows (K 2112) -> m1 raw; expert rows: each simdgroup loops the 8 experts (K = 8 x 704 = 176 blocks: full lanes), sum w_k y_k in registers in fixed order -> m2 raw (f32 or f16 + check range) |
| 8 | moe_postnorm3_add_rms (new) | h = (h + rms(rms(m1, post_ffn1) + rms(m2, post_ffn2), post_ffn)) x scalar; y = rms(h, next ln1) |

Options to race (specialize per shape): router top-k in a separate tiny kernel vs last-arriver; top-k recomputed in
the gate_up prologue from the 128 logits (each TG, 512 bytes) vs read ids; gate / up rows interleaved offline vs two
streams; expert dedup only matters at T 2-8 (not an E2E shape: decode is T 1).

Prefill (T 16..2048 rows, chunks of 1024):

| kernel | does |
|---|---|
| postnorm_add_rms2_g4, moe_router_g4 | as decode, per row (router: one simdgroup per (row, expert group)) |
| moe_map (new) | counts per expert, simdgroup prefix sum, per-expert row lists (token, slot) in a fixed order (atomic-free: scan by token), tile list (expert, row0, rows) for the chosen tile height |
| dense MLP | reuse gemm_geglu_q40_opt / gemm_q40_opt (31B GEMMs at 2816 / 2112) |
| moe_gemm_gateup_geglu (new) | grouped Q4_0 GEMM over the tile list, A rows gathered by index (no permuted copy), gate and up columns in one tile, GeGLU epilogue -> e f16[T 8, 704] (sorted order) |
| moe_gemm_down (new) | grouped GEMM over the same tiles, routed weight (w x pes) in f32 in the epilogue, f32 or range-checked f16 output per (token, slot) |
| moe_postnorm3_add_rms (prefill) | sums the 8 slots per token in fixed order + the norms + residual + next rms |
| few-row (T 16: ~1 row per expert) | weight-stationary: per expert tile all its rows; the GEMV-like path (llama.cpp mv_id re-reads per pair; MLX gather_qmv per row) |

Tile height by rows per expert (Marlin rule: the smallest of 8 / 16 / 32 / 64 with avg / BM < 0.9; T 128 -> 8, 512 ->
32-48, 2048 -> 64); autotune per shape. Numerics: f32 accumulation, routed weight in f32 before the cast (vLLM), check
the expert activation range (llama.cpp #26223: f16 overflow of expert activations in prefill).

Order (never skip ahead): G26.10 implement opt graph v0 (reuse + basic MoE ops) -> E2E pass -> new decode MoE kernels
-> prefill grouped kernels, each with op tests + E2E; G26.11 L1 cells (ab_gpu_time MODEL=gemma4moe: dense + attention
+ MoE cases at every E2E shape) vs MLX; G26.12 L2 forward pass vs llama.cpp / MLX.
