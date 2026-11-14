# Kernel: decode attention (T = 1), `lk_f16o_attn_decode` + combine (kernels/gpu/f16_fused.metal)

Current state (2026-11-13): key-split (auto splits = ceil(n / 128) capped at 16; iPhone 512 keys per split above
4096), 8 B per lane, 4 keys' K / V loads issued before the math (UN = 4), duplication-free GQA (2 q heads per
threadgroup), one softmax update per 4-key tile. Mac C = 480 / 4096 / 15600: 19.4-20 / 66 / 204 us per call (100 /
254 / 313 GB/s; the LM head reaches 375). iPhone 103-108 GB/s = at bandwidth. Disassembly: 59 registers, 0 spills.
Research: docs/impl-notes/research-decode-attention.md.

## 2026-11-09 / 10 · keys per split 32-512, more splits, UN = 8 / 2 · reverted
- Result: auto + UN = 4 best (UN = 8 +3-10 %, 11 splits +4-7 %, 19 splits no better).

## 2026-11-10 · no combine dispatch (last split merges) · reverted
- Result: 0 % on Mac and iPhone (I2.12).

## 2026-11-10 · SLC prefetch of the next GEMV's weights during attention · reverted
- Result: +0.6 to +3.2 % in-model (P5).

## 2026-11-12 · int32 offsets · reverted
- Result: 59 -> 56 registers, time in noise (I4.21).

## 2026-11-13 · head-major K / V layout ([kv head][pos][hd]) · closed, no gain
- Idea: each threadgroup works on one kv head; token-major gives it 256 B every 2 KB, head-major one contiguous
  stream (MLX's layout).
- Method: address-only prototype (`LKO_KV_HM`: same bytes read, writer unchanged, so timing is valid), A B A with the
  per-kernel profile (scratch attn_dec.sh).
- Result: C = 480 19.8 vs 20.2 / 20.0 us; 4096 66.0 vs 67.8 / 65.7; 15600 204.3 vs 207.1 / 201.3: noise.
- Decision: not built (would also change the caller's KV shape). Retry only if KV goes 8-bit (128 B rows + scales).

## 2026-11-13 · 16-byte K / V loads · not tried (evidence)
- MLX (main and PR 4294) and llama.cpp use 8 B per lane at head dim 128; 16 B only at 256. Skipped.

## 2026-11-13 · 4 keys per simdgroup step (lk_f16o_attn_decode_ne4, llama.cpp's NE = 4) · kept opt-in (Mac: no gain)
- Method: lane = 8 * key group + il, 16 dims (32 B of K and V) per lane, 3-level reductions, per-group online softmax
  merged in-simdgroup (2 shuffle rounds), then the usual cross-simdgroup merge / combine. Tests: GQA attention
  --run-slow 235 passed with it forced (LOKINFER_F16_ATTN_DECODE_NE4=1).
- Result (in-model, process-level A/B, cooled, 2 rounds): C = 480 / 1882 / 4096 +0.5 / +1.1 / +1.3 % median.
  Matches llama.cpp's tuning: NE = 1 on Apple8 (M2), NE = 4 only on Apple10 from 1024 keys.
- Retry: on the iPhone (Apple10) at C >= 1024 (f16.attn_decode_ne4 = 1 in iphone-gpu if it wins there).

## 2026-11-13 · QK-norm + RoPE + KV write folded into decode attention (attention_qkv_opt) · kept (default on)
- Bound first (timing-only hack skipping the qknorm_rope_kv dispatch at T = 1): decode -1.7..-2.3 %.
- Built: op attention_qkv_opt_f16_gpu (qkv, qg, kg, pos, kc, vc) -> out: T > 1 runs the two kernels as before (q via
  a scratch); T = 1 runs lk_f16o_attn_decode_qkr: per threadgroup the 64 RoPE cos / sin, q normalized + rotated into
  threadgroup memory (qknorm_rope_kv's exact roundings), the split holding the new position writes k / v, then the
  unchanged decode body + combine. Output and caches bit-identical to the two-op path (test_attention_qkv_opt, 12
  cases incl. fused off); CPU: the composition in lk.ops.f16. Setting f16.attn_fuse_qkr (default 1).
- Result in-model: -0.3 / -0.6 % at C = 480 / 1882 (median): the per-threadgroup prologue (sin / cos of 64 angles + q
  norm) gives back most of the saved dispatch. Retry: compute the cos / sin table once per step (e.g. in the qkv GEMV
  epilogue's spare threads) if the prologue shows up in a capture.


## 2026-11-14 · I4.52 MLX-style small decode threadgroups (f16.attn_decode_nsg = 4) · no gain on the iPhone
- Source: MLX sdpa_vector_2pass (scaled_dot_product_attention.cpp: 32 blocks per kv head on iPhone-class GPUs,
  threadgroups of 32 x gqa threads) vs ours (8 simdgroups x <= 16 splits).
- Change: setting f16.attn_decode_nsg (4 / 8, default 8) for both decode kernels; tests: test_attention_gqa_decode_nsg
  + test_attention_qkv_opt[nsg 4] (fused vs split bit-identical).
- Result (iPhone, 2 rounds, decode 30 / 111 / 300 s): nsg 4 -0.1 / +0.1 / +0.1 %, + kps 152 (32 splits at C = 4860)
  -0.1 / -0.1 / +0.7 %, + kps 64 0 / +0.4 / +0.7 %. Kept 8. Long-context attention is at ~90 % of peak; the
  split / threadgroup shape is not what limits it.
