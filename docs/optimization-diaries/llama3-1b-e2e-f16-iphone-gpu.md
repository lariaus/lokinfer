# Llama 3.2 1B Instruct, f16, iPhone GPU: E2E pipeline

Current state (2026-11-29): forward pass ported and tuned (decode 19.9-22.7 ms, ~96 % of the 19.1 ms floor for
2.14 GB read per token at ~112 GB/s; prefill 2048 in 425 ms). The E2E pipeline will run wholly on the phone (LokiHost
LOAD_PIPELINE / GENERATE); not built yet (todo L4).

Known levers to try (2026-11-29 research pass): pipelined loop (expected 2-5 % here: per-commit idle is larger on the
phone), commit granularity under pipelining, block-not-spin waits (thermals), hd64 fused RoPE + KV-write decode
attention, prefill attention at long prompts (~37 % of an 8k prefill), check background state before each launch.

## 2026-11-29 · fused RoPE + KV-write decode attention at head dim 64 · kept (iPhone confirmation pending)
- Idea: the KV/prefill research pass found the f16 graph never used the fused decode attention (quantized graphs did,
  -2.5 % on the 8B 4-bit); the kernel existed for hd 128 only. New lk_f16o_attn_decode_rkv_hd64_g1..4 (rope_kv<64>'s
  exact arithmetic in the prologue), bit-exact vs the two-kernel path on 18 hd64 op cases.
- Method: Mac in-process A/B (f16.attn_fuse_qkr 1 vs 0, same folder), medium golden (515-token prompt), 256 tokens,
  6 alternating rounds, macbench lock held (other agents' jobs queued but the Mac was shared earlier in the evening).
- Result: TPOT median fused 9.48 vs split 9.96 ms (-4.8 %), identical tokens; spread > 10 % (7.67-11.28 ms): by the
  plan's rule unresolved on the Mac (the 1B is not the Mac target anyway).
- Decision: kept (bit-exact, never slower in any round pair by more than noise); the iPhone E2E session decides the
  gain. Retry only if the iPhone shows a loss.
- Refs: todo L7, plan candidate 1, tests/kernels/test_attention_rope_kv_gpu.py.

## 2026-11-29 · first quick E2E session vs llama.cpp + MLX Swift (+ Core AI separately) · baseline
- Interleaved quick session (1 round x 2 repeats, rotated): lokinfer leads every TTFT and TPOT cell against llama.cpp
  b12845 and MLX Swift 3.33.0 (identical f16 weights, sha-checked on the phone); closest: MLX Swift prompt-xl TTFT
  2151 vs 2131 ms (+1 %, a tie under the noise rule). TPOT 19.6-22.4 (lokinfer) vs 23.0-27.4. Core AI (pipelined engine,
  single-entry export) also behind everywhere (TPOT 26.9-32.5).
- Next: the recorded 3-round session; then prompt-xl TTFT (attention at deep positions: ~37 % of an 8k prefill).
