# Gemma 4 26B-A4B QAT Q4_0, Mac GPU: E2E pipeline

Goal (user, 2026-12-19): working correctly E2E with every test passing; little optimization ("ok to be slower than the
references for now"). Forward pass: docs/models/gemma4-26b.md (its optimization is paused by the user).

## 2026-12-19 · first E2E run
- Nothing new in C++: the 31B's kv_groups / ring reuse and the shared exporter (models/text_export.py). model.py gained
  token_io / no_head on the opt graphs (the T = 1 graph becomes the decode graph).
- First greedy run identical to the 65-token reference: TTFT 90 ms for 23 tokens, decode 116 tok/s (TPOT 8.6 ms).
- Goldens pitfall: the 26B's reference run (torch f16 greedy, the sequence every reference row is teacher-forced on)
  leaves the f64 argmax at router near-ties (long: 17, 22). greedy_*.json now stores that sequence as gen_ids and the
  f64 argmax apart; before, the KL gate compared rows on the wrong context (0.96 instead of 9.4e-4).

## 2026-12-19 · recorded session (lokinfer + llama.cpp, same GGUF, 2 rounds)
- MLX not recorded (decision 15:43): the goal accepts being slower than references, so its ranking changes no decision
  now; 3 engines need 3 rounds (~35 min). A 1-scenario MLX smoke run gave TPOT 41 ms on chat-short (vs lokinfer 8.6
  ms standalone): suspicious, unverified, not quoted as a result.
- Result (session 2026-12-19T15-44-35, 736 s, recorded): lokinfer #1 on 6 / 6 vs llama.cpp b13039. TTFT ratio
  (ours / llama.cpp) 0.67-0.89 (chat-short 172 / 211 ms, prompt-xl 9.5 / 14.3 s, multi-turn warm 109 / 153 ms), TPOT
  0.69-0.73 (9.4-10.8 vs 13.3-15.4 ms).
