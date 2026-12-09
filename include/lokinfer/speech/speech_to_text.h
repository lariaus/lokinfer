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

namespace lk::text {
class Tokenizer;
class TextModel;
}
namespace lk::audio {
class MelExtractor;
struct Features;
}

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
  // An already loaded text pipeline of the same folder (e.g. the remote server's): used instead of loading the weights a
  // second time (its own KV capacity then bounds a pass)
  std::shared_ptr<text::TextModel> textModel;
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
  // Text the assistant turn starts with after "language X<asr_text>" (forced) or alone (auto): the streaming rollback's
  // fixed prefix (S8; the model continues it). GPU text-pipeline path only.
  std::string assistantPrefix;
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
  std::string raw;   // the generated tokens decoded (special tokens skipped), before any post-processing
  std::string language;  // forced, or detected (language "auto")
  std::vector<int32_t> tokens;
  std::vector<int32_t> promptIds;  // keepTokenIds, GPU text-pipeline path
  int cachedTokens = 0;            // prompt positions whose KV was reused (transcribeWindows)
  int encodedMedia = 0, cachedMedia = 0;  // media items / windows run through the encoder / served from its cache
};

struct Transcription {
  std::string text;  // passes joined with a space
  std::string language;  // the first pass's (forced or detected)
  std::vector<Pass> passes;
  Timings timings;
  bool truncated = false;  // a pass hit max_new_tokens
  bool cancelled = false;
};

// One encoder window of a pass's audio (S8): its features ([chunks, 128, 100], at most the model's window, 8 s for
// Qwen3-ASR) and a content key (non-zero; equal keys = equal features).
struct AudioWindow {
  const audio::Features* features = nullptr;
  uint64_t key = 0;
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

  // Exactly one pass over 16 kHz mono PCM (no resampling, no splitting; generation stops at the KV capacity): the
  // engine of StreamingTranscriber's updates.
  Expected<Pass> transcribePass(const float* pcm16k, size_t samples, const TranscribeOptions& opts = {}) const;

  std::shared_ptr<const text::Tokenizer> tokenizer() const;
  std::shared_ptr<const audio::MelExtractor> melExtractor() const;  // the model's front end (StreamingLogMel uses it)
  // One pass whose audio is given per encoder window (S8 levers; GPU text pipeline): windows and KV positions seen in
  // the previous call with the same keys are reused (a finished window's encoder rows and the causal KV before the
  // first changed position don't depend on what follows), only the rest is encoded / prefilled.
  Expected<Pass> transcribeWindows(const std::vector<AudioWindow>& windows, double seconds,
                                   const TranscribeOptions& opts = {}) const;

  bool usesGpu() const;
  // Positions the device's KV cache can hold in one pass (prompt + generated).
  int maxPositions() const;

 private:
  struct Impl;
  explicit SpeechToText(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// Real-time transcription (S8, docs/impl-notes/research-asr-e2e/s8-streaming.md): qwen-asr 0.0.6's streaming
// algorithm (streaming_transcribe / finish_streaming_transcribe; reference models/qwen3_asr/pipeline_reference.py).
// Audio is buffered; per full chunk, one pass re-reads all audio so far with the previous output minus its last
// `unfixedTokens` tokens fed back as the assistant prefix (the first `unfixedChunks` chunks: no prefix). finish()
// flushes the tail (< one chunk) with the finish rollback. Not thread-safe; one stream per instance.
struct StreamOptions {
  double chunkSeconds = 2.0;
  int unfixedChunks = 2, unfixedTokens = 5;
  std::string language = "English";  // or "auto"
  std::string context;
  int maxNewTokens = 4096;           // per update (qwen-asr's streaming max_new_tokens)
  bool keepTokenIds = false;
  const std::atomic<bool>* cancel = nullptr;
  // S8 levers (exact; off = the reference's uncached update, for A/B runs):
  bool incrementalMel = true;  // audio::StreamingLogMel: finished mel rows computed once (bit-identical features)
  // encoder-window media items + kept KV (SpeechToText::transcribeWindows): finished windows skip the encoder and their
  // prompt positions skip the prefill (needs incrementalMel and the GPU text pipeline)
  bool windowReuse = true;
};

struct StreamUpdate {
  int chunk = 0;            // 0-based update index
  size_t samples = 0;       // 16 kHz samples heard so far
  bool final = false;       // the finish() update
  std::string prefix;       // fed back (the previous raw output minus its rollback)
  std::string raw;          // prefix + this update's generated text
  std::string text;         // the whole transcript so far (post-processed raw)
  std::string language;
  // `text` split for display: the part this update was forced to keep (from the prefix: it changes only if the
  // post-processing does) and the part still open to revision.
  std::string stableText, volatileText;
  int promptTokens = 0, generated = 0;
  std::string stop;
  std::vector<int32_t> promptIds, tokens;  // keepTokenIds
  double ms = 0;            // wall time of the update
  double melMs = 0;         // of which the front end
  int windows = 0, encodedWindows = 0;  // windowReuse: encoder windows of this update / of them run through the encoder
  int cachedTokens = 0;                 // prompt positions whose KV was reused
};

class StreamingTranscriber {
 public:
  explicit StreamingTranscriber(const SpeechToText& stt, StreamOptions opts = {});
  ~StreamingTranscriber();
  // Interleaved float32 PCM at any rate / channel count (downmixed, then resampled to 16 kHz by a streaming resampler;
  // the rate and channel count must stay the same for the whole stream). Runs one update per full chunk now
  // available; returns them (often none).
  Expected<std::vector<StreamUpdate>> push(const float* pcm, size_t frames, int sampleRate = 16000, int channels = 1);
  // Flushes the tail: returns the final update, or none when no audio is pending. The stream can't be pushed to after.
  Expected<std::vector<StreamUpdate>> finish();
  const std::string& text() const;      // the latest transcript
  const std::string& language() const;
  size_t samples() const;               // 16 kHz samples accepted so far

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace lk::speech
