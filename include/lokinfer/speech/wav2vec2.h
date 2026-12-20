// wav2vec2 CTC acoustic model (facebook/wav2vec2-base-960h, docs/models/wav2vec2.md): one mono 16 kHz waveform in,
// per-frame CTC logits + natural-log probabilities [frames, 32] out (the forced aligner's input). A lokinfer-ctc/1
// package folder (models/wav2vec2/export.py), Mac GPU, no Python at run time.
//
// The input contract is the Python model's (models/wav2vec2/model.py `validate`): f32 samples on the PCM16 grid
// (int16 / 32768), finite, 400 (one frame) to 480000 (30 s, one attention context) samples. The per-waveform
// normalization runs inside the graph: pass raw samples. Longer audio is refused, never split here.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "lokinfer/ir/status.h"

namespace lk::speech {

struct CtcOutput {
  int64_t frames = 0;           // (samples - 400) / 320 + 1
  std::vector<float> logits;    // [frames, 32], row-major
  std::vector<float> logProbs;  // [frames, 32], log_softmax(logits) per row
};

class Wav2Vec2Ctc {
 public:
  // The default package folder: ~/.cache/lokinfer/models/wav2vec2-base-960h (export.py's default output).
  static std::string defaultDir();
  // Loads a complete package (manifest format lokinfer-ctc/1, `.complete` present); one GPU executable, weights held once.
  static Expected<std::unique_ptr<Wav2Vec2Ctc>> load(const std::string& dir = defaultDir());
  ~Wav2Vec2Ctc();

  // One call = one waveform (any length in the contract, in any order: no state is kept between calls).
  Expected<CtcOutput> run(const float* samples, size_t n) const;

  const std::vector<std::string>& vocab() const;  // 32 tokens, id order (0 = "<pad>" = blank, 4 = "|")
  int blank() const;
  size_t minSamples() const;
  size_t maxSamples() const;
  static int64_t framesFor(size_t samples);  // 0 below 400 samples

 private:
  Wav2Vec2Ctc();
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Greedy CTC decode (argmax per frame, merge repeats, drop blanks, "|" -> space): a quick transcript for logs.
std::string ctcGreedy(const CtcOutput& out, const std::vector<std::string>& vocab, int blank);

}  // namespace lk::speech
