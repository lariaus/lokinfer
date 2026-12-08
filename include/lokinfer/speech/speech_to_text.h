// Speech to text (phase 3 F3; design docs/impl-notes/speech-to-text-design.md, plan docs/impl-notes/phase3-plan.md):
// audio in, text out, with the reference behavior by default (transformers Qwen3-ASR: English, greedy, one pass unless
// the device can't hold the input, max_new_tokens = 128 + 8 s, transcription_only with the repetition fix).
#pragma once
#include <TargetConditionals.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "lokinfer/ir/status.h"

namespace lk::speech {

enum class Device { Auto, Gpu, Cpu };

struct LoadOptions {
  Device device = Device::Auto;  // Auto = the GPU when the model folder has GPU graphs
  // One throwaway pass at load (0.5 s of silence, 2 tokens) so the first real call runs at warm speed: on macOS the
  // first GPU use after load pays ~40-50 ms of driver wiring (I4.39; measured again 2026-11-14: first call 304 vs
  // 255-264 ms on a 5 s clip). Off on iOS by default: there it made the first real call slower (I4.40).
#if defined(__APPLE__) && TARGET_OS_IPHONE
  bool warmup = false;
#else
  bool warmup = true;
#endif
  // S6 knobs (lk::text::E2EConfig: ctx.size, decode.pipeline_depth; defaults in the folder's e2e_options.json):
  int ctxSize = 0;         // KV capacity in positions = the longest one pass; 0 = the manifest's per-device value
  int pipelineDepth = -1;  // 0 / 1 (queue one decode step ahead, P5); -1 = LOKINFER_STT_PIPELINE=1, else 0
};

struct Progress {
  int pass = 0, passes = 0;   // 0-based pass index / count
  double audioSeconds = 0;    // of this pass
  int tokens = 0;             // generated so far in this pass
};

struct TranscribeOptions {
  std::string language = "English";  // forced language (a name as Qwen3-ASR writes it: "English", "French", ...);
                                     // "auto" (or ""): detected by the model (S4; GPU text-pipeline path only)
  std::string context;               // optional system prompt (hotwords / domain words), as the reference's `prompt`
  int maxNewTokens = 0;              // per pass; 0 = maxNewBase + maxNewPerSecond * seconds (the reference rule)
  int maxNewBase = -1, maxNewPerSecond = -1;  // the rule's terms; -1 = the manifest's (128, 8)
  bool mediaCache = false;           // reuse the encoder output of an identical clip (S6 knob media.cache)
  double maxPassSeconds = 0;         // 0 = the device's capacity; otherwise split longer audio at quiet points
  bool fixRepetitions = true;        // the reference's transcription_only post-processing
  bool keepTokenIds = false;         // fill Pass::tokens
  // Callbacks run on the calling thread while the instance's lock is held: don't call transcribe() from them.
  std::function<bool(const Progress&)> onProgress;  // per generated token; return false to cancel
  std::function<void(const std::string&)> onText;   // raw text deltas as tokens arrive (before post-processing)
  const std::atomic<bool>* cancel = nullptr;
};

struct Timings {  // milliseconds, summed over passes
  double frontEnd = 0, encoder = 0, prefill = 0, decode = 0, total = 0;
  int decodeSteps = 0;
};

struct Pass {
  double startSeconds = 0, seconds = 0;
  int promptTokens = 0, generated = 0;
  std::string stop;  // "eos", "max_new_tokens", "cancelled"
  std::string text;  // this pass's transcription
  std::string language;  // forced, or detected (language "auto")
  std::vector<int32_t> tokens;
};

struct Transcription {
  std::string text;  // passes joined with a space
  std::string language;  // the first pass's (forced or detected)
  std::vector<Pass> passes;
  Timings timings;
  bool truncated = false;  // a pass hit max_new_tokens
  bool cancelled = false;
};

class SpeechToText {
 public:
  // `dir`: a model folder (manifest.json, tokenizer.lktok, <graph>.<device>.skel, blobs/), e.g. written by
  // models/qwen3_asr/export.py. Never touches the network.
  static Expected<std::unique_ptr<SpeechToText>> load(const std::string& dir, const LoadOptions& opts = {});
  ~SpeechToText();

  // Interleaved float32 PCM, any rate / channel count (downmixed + resampled to 16 kHz). Calls are serialized.
  Expected<Transcription> transcribe(const float* pcm, size_t frames, int sampleRate, int channels,
                                     const TranscribeOptions& opts = {}) const;
  // One pass from precomputed features ([chunks, 128, 100], `frames` valid), for golden tests.
  Expected<Pass> transcribeFeatures(const float* features, int chunks, int frames, double seconds,
                                    const TranscribeOptions& opts = {}) const;

  bool usesGpu() const;
  // Positions the device's KV cache can hold in one pass (prompt + generated).
  int maxPositions() const;

 private:
  struct Impl;
  explicit SpeechToText(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace lk::speech
