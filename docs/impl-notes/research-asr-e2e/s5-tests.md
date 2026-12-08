# S5 research: how ASR engines test correctness end to end (2026-12-08)

Sources read (raw files, main / master on 2026-12-08): huggingface/open_asr_leaderboard (`qwen/run_eval.py`,
`normalizer/normalizer.py`, `normalizer/data_utils.py`, `normalizer/eval_utils.py`), huggingface/evaluate
`metrics/wer/wer.py`, vllm-project/vllm (`tests/models/utils.py`, `tests/models/multimodal/generation/test_whisper.py`,
`test_qwen3_asr.py`, `tests/entrypoints/speech_to_text/correctness/test_transcription_api_correctness.py`),
huggingface/transformers (`tests/models/qwen3_asr/test_modeling_qwen3_asr.py` + fixtures, whisper tests),
QwenLM/Qwen3-ASR (README, `qwen_asr/inference/*`, the vLLM streaming example), Qwen3-ASR technical report
(arXiv 2601.21337), collabora/WhisperLive `tests/test_server.py`, ufal/whisper_streaming README, sgl-project/sglang
`python/sglang/test/runners.py`, ggml-org/llama.cpp (`test-backend-ops.cpp`, `perplexity.cpp`), whisper.cpp
`tests/librispeech/eval.py`, ml-explore/mlx-lm tests.

## Findings
- Normalizer: the Open ASR Leaderboard ships its own EnglishTextNormalizer (Whisper's + filler removal, extra
  contractions, compounds); vLLM, whisper.cpp and WhisperLive use Whisper's (transformers
  `models/whisper/english_normalizer.py`). Qwen3-ASR's published WER (1.7B LibriSpeech clean / other 1.63 / 3.38
  offline, 1.95 / 4.51 streaming; vLLM, bf16, greedy, max_new 1024, language not forced) names no normalizer.
- WER: corpus level everywhere (sum of S + D + I over all utterances / reference words; evaluate `wer` with
  `concatenate_texts=False`, jiwer lists); the leaderboard averages datasets unweighted.
- Engine parity: vLLM `check_logprobs_close` walks the greedy ids and at the FIRST mismatch requires each side's token
  in the other side's top-5, then stops (continuations free); optional `near_tie_tol`. transformers' Qwen3-ASR test
  pins exact ids + text (0.6B, bf16, 32 tokens). SGLang: logprobs within 5e-2 / 6e-2 of HF. llama.cpp: per-op NMSE,
  whole-model KL / top-token agreement (no gate).
- WER gates: vLLM `wer <= expected + 0.1 + 1 % relative` (points), WhisperLive `< 5 %` on one clip; no published gate
  for TTS audio.
- Streaming: no project tests push-size invariance or stability; Qwen3-ASR's streaming re-feeds the accumulated audio
  every 2 s chunk with the previous text minus `unfixed_token_num` tokens as the prefix (package defaults
  unfixed_chunk_num 2, unfixed_token_num 5).

## Adopted for S5
- Whisper's EnglishTextNormalizer (already the harness's), corpus WER per kind (TTS / clip / edge / recording) plus
  per-item WER for the outlier list.
- Ids gate: equal, or the first difference at a reference near-tie (top-1 - top-2 logit < 0.05, our golden rule: a
  stricter form of vLLM's top-k membership), continuation free after it; one divergence elsewhere fails.
- Agreement / accuracy: kept the bf16-baseline yardstick (WER vs the reference <= bf16's + 0.01) and the accuracy rule
  (WER vs the original text <= the reference's + 0.01), now over TTS + LibriSpeech clips.
- Language gate for detected-language requests; edge clips through the ids gate (no runaway output).
- Break-it-on-purpose: `compare.py --inject` (word / ids / empty / missing / language / accuracy) + a missing device,
  each must FAIL (tests/python/test_qwen_asr_e2e_compare.py). Model-level faults (weights, mel, RoPE, KV, masks) are
  already caught by the golden tests' ids rule; the streaming faults (tail flush, prefix rollback) belong to S8.
