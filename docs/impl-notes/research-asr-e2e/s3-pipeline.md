# S3 research: audio in the text pipeline (2026-12-08)

Sources read (source code + issues): vLLM (vllm/multimodal/processing/processor.py, multimodal/inputs.py,
model_executor/models/qwen3_asr.py, model_executor/models/utils.py, v1/core/kv_cache_utils.py), llama.cpp tools/mtmd
(mtmd.h, mtmd.cpp, mtmd-audio.cpp, mtmd-helper.cpp, models/qwen3a.cpp, tools/server/server-common.cpp; ideas only),
transformers models/qwen3_asr (processing, modeling, configuration), QwenLM/Qwen3-ASR transformers backend.

## Findings
- Placeholders: vLLM `PromptReplacement` [audio_pad] -> [audio_pad] * N (`_get_prompt_updates`, raises when N == 0);
  `PlaceholderRange(offset, length, is_embed)`; start / end markers stay ordinary text tokens (vLLM, mtmd, HF).
- N formula (vLLM `_get_feat_extract_output_lengths`, HF `_get_audio_token_length`): 13 * (L // 100) + c(c(c(L % 100)))
  with c(x) = (x - 1) // 2 + 1 and 0 for x == 0 (C++ truncation needs the guard; lk::audio::qwenAudioTokens has it).
  N comes from the real frame count, never the padded one (llama.cpp #32689: up to 12 extra tokens from padding).
- Splice: vLLM `_merge_multimodal_embeddings` (inputs_embeds[is_multimodal] = flat, count mismatch -> error); HF
  `masked_scatter` after `get_placeholder_mask` ("Audio features and audio tokens do not match"). Our generate graph
  splices in-graph (rows taken by the chunk's pad ids, in order).
- Positions: Qwen3-ASR's thinker declares 3-D interleaved mrope but `get_rope_index` = cumsum(mask) - 1 on all 3 rows
  (vLLM `get_mrope_input_positions` delta 0; HF port uses a plain `qwen3` text model): ordinary 1-D RoPE.
- Decoder attention over the audio span is causal (mtmd non-causal only for Gemma3/4-style projectors): any prefill
  chunking of the span is valid.
- Encoder: 100-frame conv chunks (pos emb 0..12 per chunk, padded outputs dropped), bidirectional attention within
  800-frame / 104-token windows (HF cu_seqlens); llama.cpp encodes each 800-frame window as its own media chunk.
- Prefix cache: vLLM adds ("mm", media hash, offset) to every KV block hash the span overlaps; llama.cpp server stores
  media positions as null tokens and matches only whole chunks with equal id and length. Known bug class: vLLM #51374 /
  #51376 (realtime Qwen3-ASR under KV reuse repeats the previous transcription).
- Prompt: context in the system turn (llama.cpp #33075: context in the user turn gets echoed), user turn = audio only,
  optional assistant prefix `language {Name}<asr_text>` (clients strip it: #32547, #26749).
- Embedding injection pitfalls: llama.cpp #33526 (a wrapper copying n_embd instead of n_vocab logits).

## Implications (adopted in the plan's S3 design)
Prompt segments text | media{hash, n}; N on the host before the encoder; rows == N checked before the prefill;
plain positions; media-keyed prefix reuse of whole spans only; encoder output cache by hash; context in the system turn.
