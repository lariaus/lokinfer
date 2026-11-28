# Optimization diary: Llama 3.2 3B Q4_K_M (llama.cpp GGUF), iPhone GPU (A20 Pro)

The GGUF Q4_K_M port (docs/impl-notes/llama3-gguf-port-plan.md "Q4_K_M (F)"); the Mac diary
(llama3-q4km-mac-gpu.md) has the shared kernel changes. Every experiment, wins and failures, newest last.

## 2026-11-19 · baselines and first run
- llama.cpp (LlamaAsr app, Metal) on the same file: prefill 57.12 / 124.63 / 465.77 / 1986.56, decode 20.37 / 21.20 /
  24.16 / 28.46 ms. Its greedy tokens = the golden short sequence up to token 62 (checked 2026-11-28): the same near-tie as our basic
  graph's (gap 0.0017), so its rows are valid.
- lokinfer first run (recorded): prefill 41.72 / 143.89 / 562.15 / 1409.35, decode 20.13 / 21.23 / 24.54 / 28.72:
  behind at prefill 128 / 512 and decode C=1024 / 4096 / 8192 (0.1-1.6 %).
- Prefill 512 is 1.7x the Q8_0 port's (337 ms) while prefill 2048 (dequant + f16 GEMM above 1024 rows) is fine:
  the K-quant tensor loader (lkt_fload_q8 BITS 41 / 61) is the gap. Research (agent, 2026-11-19: llama.cpp
  mul_mm.metal tensor path, MLX quantized_nax.h QuantizedBlockLoaderStaged, CUDA mmq): our loader decodes every weight
  twice per threadgroup (WM = 2 simdgroups along M load the same B columns) and redoes the 6-bit scale decode for
  every 4 values; llama.cpp / MLX dequantize each weight once into threadgroup memory per K step.

## 2026-11-28 · unpacked Q4_K scales (the Mac's decode fix) + the dequant-path A/B
- The Mac's fold change (Q4_K meta with unpacked (sc, m) bytes) applies here too: in-model numbers in the next entry,
  with the A/B tensor loader vs dequant + f16 GEMM at M = 16 / 128 / 512.
- Fold v2 (unpacked Q4_K scales / mins), round 1 (A = the tensor loaders): prefill 16 / 128 / 512 = 44.56 / 119.50 /
  439.04 ms (was 41.72 / 143.89 / 562.15; llama.cpp 57.12 / 124.63 / 465.77): ahead at 128 / 512 now. The cheaper
  per-4-value scale decode in lkt_fload_q8 was most of the loader gap.
- B = every M > 16 through dequant + the f16 GEMM (f16.q8_tensor_max_rows = f16.q8_direct_max_rows = 16): 43.55 /
  285.73 / 833.32: much slower (the fallback is the steel f16 GEMM, not the tensor one). Rejected; round 2 skipped.

## 2026-11-28 · decode: fold v2, cool-phone problem, fused qkv, research
- Decode tune (f16.q4k_gemv, C=1024, 4 rounds): 4x4 22.45 ms best; 4x2v32 +11 %, 8x2v32 +14 %, 3x4v32 +16 %, 4x4v32
  +25 % (the Mac's v32 win does not carry over).
- Profile decode C=1024: e2e 25.40 ms (thermal fair), busy 23.42, idle 1.98, SOL 21.13 (83 %): SwiGLU / gemm_add Q4_K
  GEMVs 111 GB/s (99 %), lm_head_last_q6k 3.26 ms at 100 GB/s (90 %), gemm_add_q6k 98 GB/s (88 %), rmsnorm_gemm_q4k
  (qkv) 2.93 ms at 89 GB/s (79 %), attention 1.66 ms (64 %), rmsnorm_gemm_q6k (v) 66 GB/s.
- The phone stayed at "thermal fair" all afternoon (even after 9 idle minutes): decode compared in interleaved rounds.
  3 rounds (13:35-13:37, before the fused qkv): 19.77-19.78 / 20.84 / 24.19-24.20 / 28.40-28.54 ms; llama.cpp's rounds
  failed: its app's provisioning profile expired (0xe8008011; also the cause of the 2026-11-19 launch failure).
- Masked Q6_K high-bit dot + lk_qkv_rmsi_gemv (rmsnorm folded, q|k Q4_K + v Q6_K / Q4_K in one dispatch, written as
  qkv: replaces rmsnorm + 2 GEMVs + concat_cols): kernel test 27 passed; iPhone numbers next.
- Research (agent, llama.cpp source): llama.cpp's per-token idle is not lower (1 command buffer + a helper thread,
  host sync per token); its edge is concurrency (barriers only between overlapping memory ranges, PR 15929: +10 %
  tg on 3B Q4_0) and fusions (PR 14596). Ranked: (1) certified Q6_K head on re-split planes (top 4 bits screen = 4.625
  bits / weight, exact rescore with both planes, no extra memory): ~-0.8 ms if the candidate count stays small
  (count offline first); (2) qkv without the concat / barrier (done above as one dispatch); (3) Q6_K GEMV shape for
  K = 3072 (4x4 leaves simdgroups 2-3 with one step of two: 3x4 / 6x2), attention split A/B at C=1024 / 8192.

## 2026-11-28 · interleaved decode vs llama.cpp (cut short)
- The llama.cpp app (LlamaAsr) rebuilt with -allowProvisioningUpdates (profile now valid to 2026-12-05).
- Round 1: llama.cpp 24.67 / 21.62 / 24.14 / 29.17 ms (C=128 / 1024 / 4096 / 8192); lokinfer (fused qkv on, thermal
  fair) 19.84 / 20.86, then hung at C=4096. Round 2: llama.cpp 20.54 / 21.33, then the phone dropped off
  ("unavailable") at 13:58.
- Probable cause: the Mac was swapping (4 -> 14.5 GB) under a parallel 8B 8-bit bug repro (X1); both drops came while
  swap climbed. Rule (benchmarking.md): no big-model Mac job while the iPhone is benchmarked.

## 2026-11-28 · the launch bug, then a clean interleaved round
- The llama.cpp harness failed to launch (CoreDevice 10002 / EINVAL) in every chain started detached with
  `( ... & )`, and worked from the foreground and from a tracked background job: root cause = the detached launch
  context (docs/impl-notes/iphone-baselines.md). scripts/ios_stop_host.sh now also stops the watchdog's console session.
- Round 1 (thermal nominal), decode C=128 / 1024 / 4096 / 8192 ms: llama.cpp 20.27 / 21.09 / 24.09 / 28.31; lokinfer
  (fused qkv) 19.59 / 20.68 / 24.04 / 28.35. Ahead at 3 / 4; C=8192 within 0.04 ms: the decode attention (research
  agent on llama.cpp's flash_attn_ext_vec started).
- Rounds 2 / 3 (nominal; C=8192 of round 3 fair): lokinfer 19.73 / 20.85 / 24.28 / 28.25 and 19.63 / 20.95 / 24.14 /
  28.33; llama.cpp 20.51 / (28.73: the console dropped) and 20.36 / 21.19, both lost their console at decode:4096
  (a CoreDevice tunnel reset ~30-60 s after the round's killapp signalled the watchdog's live devicectl console:
  iph_interleave3.sh now ends sessions by terminating the app on the device instead).
- Medians (3 rounds): lokinfer 19.63 / 20.85 / 24.14 / 28.33 vs llama.cpp 20.36 / 21.14 / 24.09-24.16 / 28.31-28.46:
  ahead at C=128 (-3.6 %) and 1024 (-1.4 %), tied at 4096 / 8192.
- Attention research (agent, llama.cpp flash_attn_ext_vec): ours reads each K/V row once per kv group (llama.cpp:
  once per q head, nwg = 32 interleaved splits, a separate reduce); our streaming runs at ~97 % of bandwidth from
  C=4096 to 8192 (+4.31 ms for +0.47 GB); the gap is a ~0.6 ms fixed cost per token. Ranked: split sweep at C=4096
  (384 / 512 / 768; Mac 768 was -14 %), cos/sin once per token (not per layer x split), fold the combine into the
  o_proj GEMV prologue, a lighter intra-threadgroup merge (12 KB tacc).
- Tunes (prof-lokinfer tune, 4 rounds, decode C=1024 unless noted): f16.qk_head_gemv 3x4 20.696 / 4x4 20.698 / 3x2 /
  8x2 / 6x2 within 0.2 % (head shape is not the lever; 4x4 stays); f16.q6k_gemv all within 0.05 %; attention split at
  C=1024: *:512 20.673 vs current 20.734 (-0.3 %); at C=8192 the current rule wins (28.291; 768 +0.3 %, 256 +0.3 %,
  1024 +0.5 %). Split tuning cannot win the 4096 / 8192 ties by itself.
- Split sweep at C=4096: *:384 24.079 vs current 24.091 (noise), *:512 +0.5 %, *:768 +8.6 %, *:1024 +18.7 %: the
  current rule stays. Recorded on the dashboard (3-round medians): decode C=128 / 1024 / 8192 best, C=4096 near
  (24.14 vs 24.10, 0.17 %). Next: the certified Q6_K head on a 5 + 1-bit plane split (agent; ~-0.4 ms at every C).
- Fused qkv A/B (alternating, 2 rounds, thermal serious): off 20.94 / 24.19 and 21.33 / 24.60, on 20.68 / 23.98 and
  20.76 / 24.00 ms (C=1024 / 4096): -0.2 to -0.6 ms -> model.qk_qkv_fused = 1 in iphone-gpu (Mac: 0, no gain there).

## 2026-11-28 · certified Q6_K head (q6h: 5-bit screen + 1-bit plane, one copy)
- Built by an agent (fold version 3 for the 3B: head = tied embedding in the q6h layout + per-row norms;
  lm_head_argmax_cert_q6h_opt: screen on the 5-bit plane, <= 512 candidates, rescore with the dense head's arithmetic).
- iPhone A/B (alternating, verify short = the goldens' token-62 near-tie both ways): cert off 21.63 / 24.98 and
  21.60 / 24.96, cert on 20.32 / 23.67 and 20.38 / 23.63 ms (C=1024 / 4096): -1.3 ms vs the q6h dense head and
  ~-0.5 ms vs this morning's q6k dense head (20.85 / 24.14). model.qk_cert_head = 1 on iphone-gpu.
- Interleave with the fixed session handling (killapp ends sessions by terminating the app): llama.cpp round 1 ran
  all four cases, no lost console: 20.34 / 21.14 / 24.11 / 28.35.
- Interleave 14:51-14:57 heated the phone (fair -> serious): lokinfer round 1 (fair) 21.47 / 22.24 / 25.79 / 30.55,
  llama.cpp round 2 40.73 (outlier) / 23.08 / 26.26 / 30.78: lokinfer ahead at 1024 / 4096 / 8192 in the same heat;
  lokinfer round 2 (serious: 38.30 at C=1024) throttled -> stopped. Back-to-back runs heat this phone within ~5 min:
  the final rounds get 3 min pauses before each half (iph_interleave3.sh COOL_S) after a 15 min rest.
- Measurement hygiene (15:05-15:15): a killed bench left LokiHost busy with its request (one client at a time; the
  server does not notice a dead client mid-request), so the next client blocked in recv and the phone kept heating
  ("serious" while nominally idle). scripts/iphone_wait_nominal.py now restarts the host (fast deploy) and then polls
  the thermal state with a fresh connection per reading; the bench only starts on "nominal" (&&, not ;).

## 2026-11-28 15:50 · recorded at nominal (fused qkv + certified head)
- After the phone restart (cool) and a clean host relaunch with its console logged: decode C=128 / 1024 / 4096 =
  19.44 / 20.78 / 23.79 ms vs llama.cpp 20.36 / 21.14 / 24.10: best; C=8192 three runs 28.52 / 28.07 / 29.30
  (median 28.52, recorded) vs llama.cpp 28.31-28.46: near, within the run-to-run spread (+-0.6 ms) at this length.
  Dashboard iPhone: 7 / 8 best, 8192 near. The lever left at 8192 is the decode attention's fixed cost (research:
  ~0.6 ms / token: cos/sin once per token, a lighter merge, the combine).
- Hygiene: a host launched during the phone's reboot window accepted connections but never answered (benches blocked
  in recv for minutes): relaunch the host after any restart, always with its console logged to a file.

## 2026-11-28 16:00 · final: all 8 iPhone cases ahead
- Root cause of the afternoon's connection drops (macOS log via /usr/bin/log; zsh's `log` is a builtin, which is why
  earlier searches came back empty): remotepairingd cancels the USB tunnel 10-15 s after the last devicectl session
  holding a usage assertion ends ("No active usage assertions"); plain launches and killed console sessions left none.
  With a LokiHost --console session alive: no drop.
- The decode scatter (C=8192 28.07-29.30) was the bench's 20 runs after 3 warm-ups; prof-lokinfer's 71-call median was
  27.70 ms (speed of light). The bench now times 80 runs after 40 warm-ups.
- Recorded (nominal): decode 19.18 / 20.26 / 23.63 / 27.91 ms vs llama.cpp 20.36 / 21.14 / 24.10 / 28.33 (vs this
  morning's 19.63 / 20.85 / 24.14 / 28.33: the certified head + fused qkv); with prefill, 8 / 8 best.
