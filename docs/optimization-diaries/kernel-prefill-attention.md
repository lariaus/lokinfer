# Kernel: prefill attention (T > 1), `lko_flash` / `lko_flash2` (kernels/gpu/f16_fused.metal)

Current state (2026-11-14): iPhone tensor-op attention with unguarded full-block K / V loads and 8 simdgroups per
threadgroup (iphone-gpu f16.attn_tensor_sg = 8); GQA-paired variant opt-in only (f16.attn_tensor_gqa2, slower); Mac
lko_flash overhead cuts vs MLX steel gave nothing (I4.58 closed). Earlier (2026-11-13): Mac `f16.attn_flash2 keys<=2048:off; *:bk16_q0_f0` (lko_flash up to 2048 keys, the
MLX-steel-like lko_flash2 beyond); iPhone tensor-op attention (docs/kernels/attention.md). Mac per layer: T = 401
172 us (3.8 TF/s), T = 2048 3.28 ms (5.3 TF/s). Reference (I4.7, docs/impl-notes/research-apple-kernel-libs.md): MLX
steel 139 us / 2.90 ms (19 / 12 % faster); MFA ~8.6 TF/s per block non-causal. Attention is 3 % of prefill 30 s,
12.5 % of a 2048-row prefill chunk.

## 2026-11-11 · lko_flash2 (MLX steel_attention structure) · kept beyond 2048 keys
- Result: prefill 1200 s -0.3 to -4.8 %; whole model within +-1 % at <= 2048 keys (off there).

## 2026-11-12 · int32 K / V tile offsets in lko_flash · kept
- Result: prefill 300 s attention -5.2 / -2.3 % (2 pairs). Refs: I4.21.

## 2026-11-13 · flash2 forced at <= 2048 keys · rule unchanged
- Result: attention -4 % at T = 2048 (88.5 vs 91.8 ms per call), +14 % at T = 401; e2e within noise.

## 2026-11-13 · K stored transposed in threadgroup memory (MLX's layout), `_t1` variants · reverted
- Idea: MLX keeps K transposed so its fragments load without `transpose=true`.
- Method: KT template param (Ks [HD][BK + 8]); bk16 / bk32 x q0f0 / q1f1, per-kernel attention time.
- Result: T = 2048 93.5-116 ms vs 88.5 (bk16_q0_f0); T = 401 5.7-6.0 vs 5.0-5.8 ms: slower (4 scalar scatter stores
  per half4 into threadgroup memory).
- Decision: reverted. Next attempt only after `prof-lokinfer counters` on MLX's kernel vs ours (occupancy, limiters),
  e.g. MLX's V load issued before the softmax, MFA's D-blocked S with 128-key traversal.

## 2026-11-14 · iPhone tensor-op attention: unguarded K / V loads for full blocks · kept (default)
- Why: Core AI on the iPhone beats our prefill 300 s (1512 vs 1570 ms); the profile of the 2048-row chunk shows the
  GEMMs at ~105 % of the measured peak and attention at ~4.3 TF/s (15.8 % of the chunk; the second chunk, 1872 rows
  over 2048-3920 keys, ~2.7x more attention work). Every K / V fragment went through lkt_fload_safe (per-element
  bounds checks, scalar loads) even inside the causal range; MLX's NAX attention uses unguarded loads for aligned blocks.
- Change: lk_f16t_attn_gqa_nax uses lkt_fload for blocks fully inside k_end (bit-identical results).
- Result (iPhone, one cooled run vs the base of the same morning): prefill 111 s 499 -> 482 ms (-3.4 %), 300 s
  1574 -> 1537 ms (-2.4 %); attention tests on the phone 64 passed (slow tier).
- Also measured (tile A/B, 1 round): 64-key blocks +8.8 / +16.4 % (111 / 300 s), 8 or 2 simdgroups per threadgroup
  -1.0..-1.3 % at 300 s (noise-level).
- Next: GQA-paired variant (both q heads of a kv head per simdgroup, sharing each K / V load: f16.attn_tensor_gqa2).

## 2026-11-14 · iPhone tensor-op attention: GQA-paired simdgroups (f16.attn_tensor_gqa2) · much slower, opt-in only
- Idea: both q heads of a kv head in one simdgroup (template G = 2), each K / V fragment loaded once for both
  (FlashAttention-style GQA packing; halves K / V loads).
- Result (iPhone, 1 round, cooled): prefill 30 / 111 / 300 s +4.1 / +19.5 / +37.8 % (2117 vs 1536 ms at 300 s). Twice
  the accumulators (2 x 16 x 128 floats of O + 2 S tiles per simdgroup) most likely spill or cut occupancy (the
  register tool can't disassemble tensor-op kernels: air-tt fails). Tests passed (39).
- Decision: kept as an opt-in setting, not pursued. Retry only with a smaller per-head footprint (e.g. 8 query rows per
  head, or O in threadgroup memory as MFA spills it).

## 2026-11-14 · iPhone tensor-op attention: 8 simdgroups per threadgroup · kept (iphone-gpu default)
- Two A/Bs (2 rounds each, cooled): prefill 300 s -1.8 % (1511 / 1509 vs 1539 / 1536 ms), 111 s -0.9 %, 30 s +0.0 %.
- With the unguarded full-block loads: prefill 300 s 1574 -> ~1510 ms, level with Core AI's 1512 (I4.60f).

## 2026-11-14 · iPhone tensor-op attention: fast::exp2 softmax (MLX's choice) · no gain, reverted to precise
- 1 round (the phone was taken back mid-A/B): prefill 30 / 111 / 300 s 140.8 / 479.3 / 1515.6 ms vs 141.5 / 480.6 / 1512.5
  recorded the same hour with precise exp2: within noise. Default back to precise exp2; `LKT_ATTN_FAST_EXP2` keeps the
  variant (compile-time). The phone still runs the fast build until the next deploy (the next deploy reverts it).

## 2026-11-14 · I4.58 Mac lko_flash vs MLX steel attention: counters, then overhead cuts · no gain, reverted; closed
- Baseline: MLX `mx.fast.scaled_dot_product_attention` causal, T = 2048, 16 / 8 heads, hd 128, f16: 2.75 ms median per
  layer (scratch mlx_attn_loop.py); ours (kernel bench `attention_gqa prefill T=2048 pos=0`) 3.4-3.8 ms.
- GPU counters, same recording for both (Metal System Trace + Metal GPU Counters; ours via `prof-lokinfer counters`,
  MLX via xctrace --launch + prof's summarize_trace): compute occupancy 12.3 vs 13.2 % (same), ALU utilization 71.9 vs
  76.9 %, F32 utilization 56.7 vs 69.7 % -> ~15 % of our ALU is non-math (MLX ~7 %).
- Tried (change 3 of mlx-attention-vs-lokinfer.md): per-thread loader coordinates (no div / mod per element), bounds
  checks only on the tail tile, -FLT_MAX running max without the "none" selects; also fast::exp2 (separate A/B).
  A/B via a second metallib (scratch altlib.sh + LOKINFER_METALLIB, one process per variant): in-model prefill 149 /
  401 / 1473 / 2048 rows and enc 10 / 30 / 111 s within +-1.2 % (best calls equal); kernel bench at T = 2048: new
  3.67-3.83 vs old 3.42-3.83 ms (no gain). fast::exp2: same (no gain). All reverted.
- Decision: I4.58 closed. The removed overhead is not MLX's edge; what's left is structural (Q staged in threadgroup
  memory, BK = 16: change 1 of the note), bounded at <= 0.6 % (prefill 30 s) / ~1.5 % (300 s) of e2e prefill. Retry
  only if prefill attention becomes a larger share (e.g. much longer prompts per chunk).

## 2026-12-03 18:00 -- re-race after the MLX removal (Mac, own kernels only, rule keys<=3072:sg8_lzflfhv; *:rep2hlv)
ours / MLX in-process: 128@0 1.167-1.179 (30 blocks; MLX 0.208 ms, ours 0.244 ms), 256@0 0.995, 512@0 0.819, 1024@0 0.921,
48@1202 1.004, 2048@0 0.970, 2048@2048 1.005, 2048@4096 1.012, 2048@6144 1.016. The noon table (128@0 0.744, 48@1202
0.873) had MLX in its slow mode; our times are unchanged. Variants at 128@0: sg8_lzflfhv 1.167, sg8_lzflf 1.179,
rep2hlv 1.275, sg4_lzflf 1.294, sg8_lz 1.420 -> every own variant loses there. Hypothesis to check (research agent):
occupancy -- 16 threadgroups (8 kv heads x 2 blocks of 64 tokens) on 38 cores. Lesson: print MLX's absolute time with
the ratio and repeat short shapes until MLX's mode is stable.

## 2026-12-03 22:30 -- WIN: rep2mh (16-bit lane offsets), long attention ahead of MLX
Disassembly of the key-block loop (prof-lokinfer lines; MLX's steel attention compiled OUTSIDE lokinfer with its function
constants fixed, read-only): rep2hlv 367 instructions / 106 iadd / 80 threadgroup loads from 51 base registers, all with
immediate -8; MLX 298 / 34 / 18 bases with immediates up to 722. Cause: threadgroup addresses are 16-bit; our lane
offsets were `int` (and the simdgroup_load intrinsic re-derives lane addresses per call), so the compiler could not fold
the compile-time fragment offsets into the load immediates (possible 16-bit wrap). rep2mh: per-lane half2 loads at
`short` lane offsets (koff + short(constant)) -> 286 / 32 / 18 bases. GPU time vs MLX: 2048@2048 / @4096 / @6144
0.978 / 0.978 / 0.977 (rep2hlv 1.004 / 1.007 / 1.010). Default mac-gpu rule keys<=3072:sg8_lzflfhv; *:rep2mh.
Lesson: threadgroup indexing in hot loops uses 16-bit (`short`) offsets; check `threadgroup_load` base-register count.
