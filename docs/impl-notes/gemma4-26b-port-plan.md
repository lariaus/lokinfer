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
| G26.6 baselines | done: llama.cpp prefill 53.6 / 168.4 / 502.9 / 2709.6 ms, decode 11.30 / 12.09 / 12.63 / 14.65 ms; MLX (mlx-lm router convention) 67.0 / 233.4 / 648.1 / 2612.5, 15.29 / 16.07 / 16.49 / 19.60 ms |
| G26.7 basic implementation | done: moe_router_g4 / moe_gemm_q40 / moe_wsum (22 op tests), models/gemma4moe/model.py |
| G26.8 E2E test | done: tests/models/test_gemma4_26b.py, basic 6 / 6 (MoE router near-tie rules) |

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
