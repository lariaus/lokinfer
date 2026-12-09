# S10 shape list: every kernel shape the Qwen3-ASR E2E scenarios run (2026-12-08)

Derived from the recorded scenario files (bench/e2e/scenarios/qwen3-asr-1.7b/*.json: ISL / OSL / seconds) and the
model (HF config.json + manifest recipe). The L1 scorecards race these shapes, all of them, and only these (plus the
live tail shapes once build_live has written the live records).

Model: LM D 2048, 28 layers, 16 q heads / 8 kv heads x 128, FF 6144 (fused qkv N 4096, o K 2048, gate|up N 12288,
down K 6144), vocab head N 151936 (last row only); prefill chunk 2048 rows. Audio encoder: d 1024, 24 layers,
16 heads, FF 4096, out proj 2048; window 800 mel frames -> 104 tokens (n_window_infer 800), conv stem hidden 480.

| scenario | audio s | enc windows | enc rows (x104) | prefill rows (ISL) | decode C range (ISL .. ISL+OSL) |
|---|---|---|---|---|---|
| clip-2s | 2.4 | 1 | 32 (partial) | 50 | 50 .. 59 |
| clip-5s | 5.5 | 1 | 72 (partial) | 90 | 90 .. 111 |
| clip-10s / auto-lang | 10.1 | 2 | 131 | 149 / 146 | ~150 .. 171 |
| ctx-short | 10.1 | 2 | 131 | 225 | 225 .. 247 |
| tts-dictation | 17.6 | 3 | 229 | 247 | 247 .. 310 |
| clip-30s | 29.5 | 4 | 383 | 401 | 401 .. 481 |
| ctx-long | 10.1 | 2 | 131 | 1167 | 1167 .. 1189 |
| clip-2min | 111.9 | 14 | 1455 | 1473 | 1473 .. 1883 |
| clip-5min | 300.2 | 38 | 3902 | 3920 (2048 + 1872 chunks) | 3920 .. 4861 |
| clip-20min | 1199.8 | 150 | 15597 | 15615 (7 x 2048 + 1279) | 15615 .. 19584 |

(enc rows = ISL minus the 18 template tokens (recipe prefix 9 + suffix 9), minus the context tokens for ctx-*; partial windows have fewer rows.)

Kernel families and their shape sets:
- LM prefill GEMMs: M in {50, 90, 146, 149, 225, 247, 401, 1167, 1473, 1279 (tail chunk), 1872 (tail chunk), 2048},
  for the qkv / o / gate|up / down shapes above. S10 lead (s10-prefill-mid-m.md): M 150-450.
- LM prefill attention: rows M at KV position P (chunked: 2048 rows at P = 0, 2048, ... 14336, then the tail).
- LM decode: GEMV M = 1 for the 4 GEMMs + head; attention at C from 50 to 19584 (S10 lead: TPOT at C ~19k).
- Encoder: GEMMs with M = 104 x windows (32 .. 15597 rows; it runs batched per encoder pass), D 1024 / FF 4096;
  windowed attention 104 x 104 per window; the conv stem (hidden 480) on the mel.
- Live (S8, after build_live): per update the tail prefill on cached KV (rows = new audio tokens of the last window +
  the prefix tail, at P = cached tokens) and the re-encoded last window (1 window); listed here when the records exist.
