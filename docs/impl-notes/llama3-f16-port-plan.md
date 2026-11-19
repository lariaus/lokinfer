# Llama 3 f16 port: plan and status

> Profiling tools: `tools/prof-lokinfer` (Rust) is the profiler; `tools/prof-lokinfer-legacy` is the Python tool it replaced (the same commands and run format, kept as the reference of the parity tests); see [docs/profiling.md](../profiling.md) "Two profilers".

User request (2026-11-15): port Llama 3 in f16 with `docs/how-to-port-model.txt` — Mac
`meta-llama/Llama-3.1-8B-Instruct`, iPhone `meta-llama/Llama-3.2-1B-Instruct`. Forward pass only (no tokenizer,
sampling or chat pipeline). Todo: `docs/todo.md` "Llama 3 f16 port" (L0-L16) + the dashboard TODO. **Closed 2026-11-17: every step done.**

## Status

| step | status |
|---|---|
| L0 todo + plan | done 2026-11-15 |
| L1 study | done 2026-11-15 (below) |
| L2 reference | done: reference greedy loop = `generate` (1B 80 / 80, 8B 60 / 60 tokens, f16 MPS) |
| L3 study for the port | done (section below) |
| L4 shapes | done: 8B Mac prefill 16 / 128 / 512 / 2048, decode C 128 / 1024 / 4096 / 16384; 1B iPhone the same, decode up to C 8192 (perfdb DEFAULT_META); GPU only |
| L5 goldens | done: 1B 4 cases (3.2 min), 8B 4 cases (~15 min); f16 vs f64 differ only at near-ties |
| L6 baselines | done: Mac 8B llama.cpp, MLX, torch MPS, Core AI; iPhone 1B llama.cpp, MLX Swift, Core AI (baselines.md § 9). Core AI iPhone re-timed 2026-11-17 with the one-call prefill: prefill 16 / 128 / 512 / 2048 = 26.15 / 33.46 / 110.70 / 449.16 ms (was 55.9 / 61.9 / 143.1 / 488.0) |
| L7 basic | done: models/llama3/model.py; new op rope_tab; 1B basic on the Mac GPU = the golden tokens on 4 / 4 cases |
| L8 model test | done: tokens (near-tie rule) Mac 1B basic + opt, 8B opt, certified-head decode; iPhone 1B opt; logit bounds at 80 golden rows per case vs f64 (worst 2.1x torch f16's RMS on the 1B, 1.5x on the 8B) |
| L9-L10 fused | done: Qwen's optimized LM minus QK-norm + new rope_kv_opt (bit-identical to rope_tab + kv_write) |
| L11 kernel pass | done: profiles (prof-lokinfer llama3 targets); worst = the 2-16-row GEMMs -> lk_f16o_gemm_fr |
| L12 model pass | done: runtime_options.json (gpu.early_commit 0 + work budget on the Mac: bimodal decode fixed); .lkm findings were swap artifacts |
| L13 dashboard | done: every case recorded for lokinfer and the baselines; main page Llama 8B Mac + 1B iPhone |
| L14-L15 | lokinfer ahead of the fastest baseline on all 16 cases (models/llama3.md). Few-row MMA GEMM: 8B prefill 16 69 -> 44.4 ms, iPhone 24.0 -> 23.3; certified LM head on the iPhone decode: -12 %. Tried, no gain: steel tiles, MPS, llama.cpp-structured mm, certified head on the Mac (diary). Thinnest margins: iPhone prefill 128 (-3 % vs MLX Swift), Mac decode C=16384 (-4 % vs MLX) 2026-11-17: the Core AI re-time put it ahead at iPhone prefill 128 (33.46 vs 38.89) -> thin tensor GEMM without K split (`f16.gemm_thin_tile = "*:32x32_ks1"` on iphone-gpu): 32.44 ms; full-GQA decode attention (f16.attn_decode_full_gqa, iPhone): decode C=8192 23.48 -> 22.72 ms. Ahead of every baseline on all 16 cases; prefill 512 on the iPhone by 0.9 % (compute peak for both) |
| L16 doc sweep | done 2026-11-17 (plan closed; docs/models/llama3.md, README, baselines.md § 9, kernel docs) |

## L1: the two models (configs at the pinned revisions)

| | 8B (Mac) | 1B (iPhone) |
|---|---|---|
| repo @ revision | `meta-llama/Llama-3.1-8B-Instruct` @ `0e9e39f2` | `meta-llama/Llama-3.2-1B-Instruct` @ `92131767` |
| hidden D / FFN / layers | 4096 / 14336 / 32 | 2048 / 8192 / 16 |
| Q heads / KV heads / head_dim | 32 / 8 / 128 | 32 / 8 / **64** |
| vocab / head | 128256, **untied** lm_head (1.05 GB f16) | 128256, **tied** to the embedding |
| RoPE | theta 5e5, llama3 scaling factor 8 | theta 5e5, llama3 scaling factor **32** |
| other | RMSNorm eps 1e-5, no biases, SwiGLU, 3 EOS ids (128001 / 128008 / 128009) | same |
| weights | bf16, 16.06 GB | bf16, 2.47 GB |

Reference semantics (transformers 5.20.2 modeling_llama / modeling_rope_utils, read in source):
- RMSNorm: f32 statistics, the normalized value rounded to the input dtype, then x the gain (lokinfer's rmsnorm contract).
- RoPE llama3: inv_freq = theta^(-2i/d) in f32, then per frequency: wavelength > 8192 / low_freq_factor -> / factor;
  < 8192 / high_freq_factor -> unchanged; in between: smooth interpolation. The angle = f32(pos x inv_freq), cos / sin
  cast to f16, rotate_half. -> lokinfer needs RoPE from a precomputed f32 inv_freq table (Qwen's derives it from theta).
- Attention: eager, scale head_dim^-0.5, softmax in f32 cast back to f16, GQA 4:1 (Qwen: 2:1).
- The reference keeps buffers exact (f32 inv_freq): f16-rounding them moves long-context angles (the Qwen lesson).

## L3: study for the port

What lokinfer already had (Qwen3-ASR's LM is a Qwen3 decoder: same block structure):
- rmsnorm fused into the next GEMM, one QKV GEMM, residual adds fused into the o / down GEMMs, gate|up as one GEMM
  with SwiGLU, [N, K] decode GEMVs (K split across simdgroups), steel prefill GEMMs, GQA decode / prefill attention
  (flash, split keys), the K-split LM head over the last row, last-layer tail pruning, the certified LM head.
New for Llama 3:
- no QK-norm (Qwen3 normalizes q / k per head before RoPE): RoPE + KV write fused on their own (rope_kv_opt);
- RoPE frequencies from the llama3 scaling rule (factor 8 / 32, low / high frequency bands): precomputed f32
  inv_freq table from transformers' ROPE_INIT_FUNCTIONS["llama3"], angles in f32 on the GPU (rope_tab);
- head_dim 64 on the 1B (Qwen: 128): attention kernels instantiated for 64 too;
- untied 128256 x 4096 head on the 8B (1 GB of the 16 GB read per decode step), tied on the 1B;
- no biases; 128k vocabulary; three EOS ids.
Risks: memory on the 8B (16 GB weights + references on a 32 GB Mac: one model per process, swap checks), f16
overflow in the residual stream (none seen: logits within 1.5-2.1x torch f16's error), the 1B's head_dim 64 paths.

## The caller contract

ids i64[T] (T <= 2048 new tokens per call), pos i64[1], kv f16[layers, 2, P, 8 x head_dim] (mutable) -> f32[1, 128256]
logits of the last row. Prefill in chunks of <= 2048, then one token per decode step. Prompts: the HF chat template
(models/llama3/reference.py prompt_ids).

## Golden data plan (L5)

Tokens: a torch f16 greedy run (MPS). Then ONE teacher-forced float64 pass over prompt + generated tokens per case
(streamed upcast, peak = the 2-byte model + one f64 layer): per position the f64 argmax and its top-2 gap (near-tie
rule), the final normed hidden rows (sampled), the last-row logits per chunk. Plus the same on f16-rounded weights
(G-f16w) and torch f16's own errors for the calibrated bounds (docs/correctness-testing.md).
