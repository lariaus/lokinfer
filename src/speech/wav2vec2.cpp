// wav2vec2 CTC model (docs/models/wav2vec2.md): a lokinfer-ctc/1 package -> one Mac GPU executable.
#include "lokinfer/speech/wav2vec2.h"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <mutex>

#include "lokinfer/ir/binary.h"
#include "lokinfer/runtime/runtime.h"
#include "lokinfer/text/json.h"

namespace lk::speech {
namespace {
constexpr int kVocab = 32;
constexpr size_t kField = 400, kStride = 320;
}  // namespace

struct Wav2Vec2Ctc::Impl {
  std::shared_ptr<rt::Executable> exe;
  mutable std::mutex mu;  // one call at a time (the executable reuses its buffers)
  std::vector<std::string> vocab;
  int blank = 0;
  size_t minSamples = kField, maxSamples = 480000;
};

Wav2Vec2Ctc::Wav2Vec2Ctc() : impl_(std::make_unique<Impl>()) {}
Wav2Vec2Ctc::~Wav2Vec2Ctc() = default;

std::string Wav2Vec2Ctc::defaultDir() {
  const char* home = std::getenv("HOME");
  return std::string(home ? home : ".") + "/.cache/lokinfer/models/wav2vec2-base-960h";
}

int64_t Wav2Vec2Ctc::framesFor(size_t samples) {
  return samples < kField ? 0 : static_cast<int64_t>((samples - kField) / kStride + 1);
}

Expected<std::unique_ptr<Wav2Vec2Ctc>> Wav2Vec2Ctc::load(const std::string& dir) {
  namespace fs = std::filesystem;
  if (!fs::exists(fs::path(dir) / ".complete"))
    return Status::error(dir + ": not a complete wav2vec2 package (no .complete; run models/wav2vec2/export.py)");
  auto man = json::parseFile(dir + "/manifest.json");
  if (!man) return man.status();
  const json::Value& m = *man;
  if (m["format"].asString() != "lokinfer-ctc/1")
    return Status::error(dir + ": manifest format '" + m["format"].asString() + "', expected lokinfer-ctc/1");
  if (m["sample_rate"].asInt() != 16000 || m["frames"]["field"].asInt() != int64_t(kField) ||
      m["frames"]["stride"].asInt() != int64_t(kStride) || m["vocab"].array.size() != size_t(kVocab))
    return Status::error(dir + ": unexpected manifest (sample rate / frame geometry / vocabulary)");
  const json::Value& g = m["graphs"]["forward.gpu"];
  if (!g.isObject()) return Status::error(dir + ": manifest has no forward.gpu graph");
  std::vector<std::string> consts;
  for (const auto& c : g["constants"].array) consts.push_back(dir + "/" + c.asString());
  auto model = readModelSplit(dir + "/" + g["skeleton"].asString(), consts);
  if (!model) return model.status();
  rt::RuntimeOptions ro;
  ro.enableGpu = true;
  auto exe = rt::Executable::create(std::shared_ptr<const Model>(model.take()), {}, ro);
  if (!exe) return exe.status();
  std::unique_ptr<Wav2Vec2Ctc> w(new Wav2Vec2Ctc());
  w->impl_->exe = std::shared_ptr<rt::Executable>(exe.take());
  for (const auto& t : m["vocab"].array) w->impl_->vocab.push_back(t.asString());
  w->impl_->blank = static_cast<int>(m["blank"].asInt(0));
  w->impl_->minSamples = static_cast<size_t>(m["min_samples"].asInt(kField));
  w->impl_->maxSamples = static_cast<size_t>(m["max_samples"].asInt(480000));
  return w;
}

Expected<CtcOutput> Wav2Vec2Ctc::run(const float* samples, size_t n) const {
  if (n < impl_->minSamples)
    return Status::error("wav2vec2: " + std::to_string(n) + " samples, need at least 400 samples (one frame)");
  if (n > impl_->maxSamples)
    return Status::error("wav2vec2: " + std::to_string(n) + " samples is longer than 30 s (" +
                         std::to_string(impl_->maxSamples) + "); split it first (this model never splits audio itself)");
  for (size_t i = 0; i < n; ++i)
    if (!std::isfinite(samples[i])) return Status::error("wav2vec2: the waveform has NaN / inf samples");
  rt::TensorView in;
  in.data = const_cast<float*>(samples);
  in.dtype = DType::F32;
  in.shape = {static_cast<int64_t>(n)};
  std::vector<rt::OwnedTensor> outs;
  {
    std::lock_guard<std::mutex> lock(impl_->mu);
    Status s = impl_->exe->run(std::span<const rt::TensorView>(&in, 1), outs);
    if (!s.ok()) return s;
  }
  const int64_t T = framesFor(n);
  if (outs.size() != 2) return Status::error("wav2vec2: graph returned " + std::to_string(outs.size()) + " outputs");
  CtcOutput r;
  r.frames = T;
  for (int k = 0; k < 2; ++k) {
    const auto& o = outs[k];
    int64_t count = 1;
    for (int64_t d : o.shape) count *= d;
    if (o.dtype != DType::F32 || count != T * kVocab)
      return Status::error("wav2vec2: unexpected output shape");
    const float* p = static_cast<const float*>(o.data());
    (k == 0 ? r.logits : r.logProbs).assign(p, p + count);  // copies: the runtime reuses its buffers
  }
  return r;
}

const std::vector<std::string>& Wav2Vec2Ctc::vocab() const { return impl_->vocab; }
int Wav2Vec2Ctc::blank() const { return impl_->blank; }
size_t Wav2Vec2Ctc::minSamples() const { return impl_->minSamples; }
size_t Wav2Vec2Ctc::maxSamples() const { return impl_->maxSamples; }

std::string ctcGreedy(const CtcOutput& out, const std::vector<std::string>& vocab, int blank) {
  std::string s;
  int prev = -1;
  for (int64_t t = 0; t < out.frames; ++t) {
    const float* row = out.logits.data() + t * kVocab;
    int best = 0;
    for (int v = 1; v < kVocab; ++v)
      if (row[v] > row[best]) best = v;
    if (best != prev && best != blank && size_t(best) < vocab.size()) {
      const std::string& tok = vocab[best];
      if (tok == "|") {
        if (!s.empty() && s.back() != ' ') s += ' ';
      } else if (tok.size() == 1 || tok[0] != '<') {
        s += tok;
      }
    }
    prev = best;
  }
  while (!s.empty() && s.back() == ' ') s.pop_back();
  return s;
}

}  // namespace lk::speech
