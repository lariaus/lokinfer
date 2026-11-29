// The tokenizer moved to the text layer (lokinfer/text/tokenizer.h, 2026-11-29: the E2E text pipeline,
// docs/impl-notes/llama3-e2e-plan.md); the speech names stay as aliases. The Qwen3-ASR output post-processing is here.
#pragma once
#include <string>
#include <string_view>

#include "lokinfer/text/tokenizer.h"

namespace lk::speech {

using text::StreamDecoder;
using text::Tokenizer;
using text::convertTokenizerJson;
using text::utf8Lossy;

// transformers' Qwen3-ASR decode(return_format="transcription_only") after the tokenizer decode (_parse_single_output):
// strip, keep what follows "assistant\n", the repetition fix, keep what follows "<asr_text>", strip (Python
// str.strip() whitespace).
std::string transcriptionOnly(std::string_view text, bool fixRepetitions = true);
// qwen-asr's _detect_and_fix_repetitions(text, threshold) on Unicode code points: a character repeated more than
// `threshold` times -> once; then a pattern of 1..20 characters repeated >= threshold times -> once (and the rest of
// the text processed again).
std::string fixRepetitions(std::string_view text, int threshold = 20);

}  // namespace lk::speech
