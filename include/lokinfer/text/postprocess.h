// Output post-processors a model folder names in its manifest ("post_process"), applied by the text pipeline to the
// generated text (the raw text stays in GenerateResult::text). S3, docs/impl-notes/qwen3-asr-e2e-plan.md.
#pragma once
#include <string>
#include <string_view>

#include "lokinfer/ir/status.h"

namespace lk::text {

struct PostProcessed {
  std::string text;      // the cleaned output (Qwen3-ASR: the transcription)
  std::string language;  // detected / forced language ("" when none)
};

// "qwen3_asr": transformers' Qwen3-ASR _parse_single_output (= qwen-asr parse_asr_output). When `assistantPrefix`
// (part of the prompt) already holds "<asr_text>" (a forced language), the output is qwen-asr's forced path: strip +
// repetition fix, no marker split (the S1 reference, models/qwen3_asr/pipeline_reference.parse); the language comes
// from the prefix. Unknown names fail.
Expected<PostProcessed> postProcess(const std::string& name, std::string_view assistantPrefix, std::string_view output);

// transformers' Qwen3-ASR decode(return_format="transcription_only") after the tokenizer decode (_parse_single_output):
// strip, keep what follows "assistant\n", the repetition fix, keep what follows "<asr_text>", strip (Python
// str.strip() whitespace).
std::string transcriptionOnly(std::string_view text, bool fixRepetitions = true);
// qwen-asr's _detect_and_fix_repetitions(text, threshold) on Unicode code points: a character repeated more than
// `threshold` times -> once; then a pattern of 1..20 characters repeated >= threshold times -> once (and the rest of
// the text processed again).
std::string fixRepetitions(std::string_view text, int threshold = 20);

}  // namespace lk::text
