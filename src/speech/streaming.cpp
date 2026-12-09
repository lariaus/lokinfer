// Real-time transcription (S8): qwen-asr 0.0.6's streaming algorithm on SpeechToText::transcribePass. The reference is
// models/qwen3_asr/pipeline_reference.py (stream_prefix / _update / stream_push / stream_finish); its traces are the
// goldens tests/data/audio/qwen3_asr/st_*.json (tests/python/test_speech_streaming.py). Design and levers:
// docs/impl-notes/research-asr-e2e/s8-streaming.md.
#include <chrono>
#include <atomic>
#include <cmath>
#include <cstring>
#include <optional>

#include "lokinfer/speech/audio.h"
#include "lokinfer/speech/speech_to_text.h"
#include "lokinfer/speech/tokenizer.h"
#include "lokinfer/text/postprocess.h"

namespace lk::speech {
namespace {

constexpr std::string_view kReplacement = "\xEF\xBF\xBD";  // U+FFFD: a UTF-8 character cut in two
// Qwen3-ASR's encoder attention window in mel frames (n_window_infer 800 = 8 conv chunks of 100 frames = 104 audio
// tokens): a window's encoder rows depend on its own frames only (transformers get_audio_cu_seqlens; s8-streaming.md).
constexpr int kWindowFrames = 800;

uint64_t mix(uint64_t h, uint64_t v) {
  h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
  h *= 0xFF51AFD7ED558CCDULL;
  return h ^ (h >> 33);
}

uint64_t hashFloats(const float* x, size_t n, uint64_t seed) {
  uint64_t h = seed;
  size_t i = 0;
  for (; i + 2 <= n; i += 2) {
    uint64_t w;
    std::memcpy(&w, x + i, 8);
    h = mix(h, w);
  }
  if (i < n) {
    uint32_t w;
    std::memcpy(&w, x + i, 4);
    h = mix(h, w);
  }
  return h | 1;  // never 0 (0 = "hash the data" in the pipeline)
}

std::atomic<uint64_t> gStreamNonce{1};

bool blank(std::string_view s) {
  for (unsigned char c : s)
    if (!(c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v')) return false;
  return true;
}

// stream_prefix: the previous raw output minus its last `unfixedTokens` tokens (re-encoded), the cut moved left while
// it splits a UTF-8 character; finish: keep >= 1 token, no loop. Encode / decode as the HF tokenizer's defaults
// (special tokens recognized in the text, not skipped when decoding).
std::string streamPrefix(const text::Tokenizer& tok, const std::string& raw, int chunkId, int unfixedChunks,
                         int unfixedTokens, bool final) {
  if (chunkId < unfixedChunks) return {};
  const std::vector<int32_t> cur = tok.encode(raw, true);
  const long n = static_cast<long>(cur.size());
  if (final) {
    const long end = std::min(n, std::max(1L, n - unfixedTokens));
    return tok.decode(cur.data(), static_cast<size_t>(end), false);
  }
  for (long k = unfixedTokens;; ++k) {
    const long end = std::max(0L, n - k);
    std::string prefix = end > 0 ? tok.decode(cur.data(), static_cast<size_t>(end), false) : std::string();
    if (prefix.find(kReplacement) == std::string::npos) return prefix;
    if (end == 0) return {};
  }
}

}  // namespace

struct StreamingTranscriber::Impl {
  Impl(const SpeechToText& s, StreamOptions opts) : stt(s), o(std::move(opts)), tok(s.tokenizer()) {
    chunkSamples = std::max<size_t>(1, static_cast<size_t>(std::llround(o.chunkSeconds * kModelRate)));
    if (o.incrementalMel || o.windowReuse) mel.emplace(s.melExtractor());
    nonce = gStreamNonce.fetch_add(1);
  }
  void append(const float* x, size_t n) {
    accum.insert(accum.end(), x, x + n);
    if (mel) mel->push(x, n);
  }
  const SpeechToText& stt;
  StreamOptions o;
  std::shared_ptr<const text::Tokenizer> tok;
  std::optional<audio::StreamingLogMel> mel;  // incrementalMel: fed with every sample appended to accum
  size_t chunkSamples = 0;
  std::vector<float> buffer, accum;  // 16 kHz: not yet a full chunk / heard so far
  std::optional<audio::ResamplerStream> rs;
  int rate = 0, channels = 0;
  int chunkId = 0;
  bool finished = false;
  std::string raw, text, lang;
  // windowReuse: the per-window features handed to transcribeWindows and their keys (a window's copy is refreshed only
  // when its key changes: the open window, or every window when a louder frame moves the mel's max clamp)
  uint64_t nonce = 0;
  std::vector<Features> winFeats;
  std::vector<uint64_t> winKeys;

  // the AudioWindow list of features `f` (all audio so far); counts windows whose key changed
  std::vector<AudioWindow> windowsOf(const Features& f, int& changed) {
    const int n = (f.frames + kWindowFrames - 1) / kWindowFrames, perChunk = 128 * 100;
    const int chunksPerWin = kWindowFrames / 100;
    winFeats.resize(static_cast<size_t>(n));
    winKeys.resize(static_cast<size_t>(n), 0);
    uint32_t maxBits;
    const float mx = mel->maxLog();
    std::memcpy(&maxBits, &mx, 4);
    changed = 0;
    std::vector<AudioWindow> out;
    for (int w = 0; w < n; ++w) {
      const int fr = std::min(kWindowFrames, f.frames - w * kWindowFrames);
      const int ch = (fr + 99) / 100;
      const float* src = f.data.data() + static_cast<size_t>(w) * chunksPerWin * perChunk;
      const bool finished = fr == kWindowFrames && (w + 1) * kWindowFrames <= mel->cachedFrames();
      // finished: its raw rows are final, so (stream, index, max clamp) identifies its features; else hash the data
      const uint64_t key = finished ? mix(mix(mix(nonce, static_cast<uint64_t>(w)), maxBits), 0xF1) | 1
                                    : hashFloats(src, static_cast<size_t>(ch) * perChunk, mix(nonce, fr));
      Features& wf = winFeats[static_cast<size_t>(w)];
      if (winKeys[static_cast<size_t>(w)] != key || wf.frames != fr) {
        wf.frames = fr, wf.chunks = ch;
        wf.data.assign(src, src + static_cast<size_t>(ch) * perChunk);
        winKeys[static_cast<size_t>(w)] = key;
        ++changed;
      }
      out.push_back(AudioWindow{&wf, key});
    }
    return out;
  }

  bool forced() const { return !(o.language.empty() || o.language == "auto"); }

  // (language, text) as pipeline_reference.parse
  Status parse(const std::string& r, std::string& language, std::string& out) const {
    if (blank(r)) {
      language.clear(), out.clear();
      return Status::ok();
    }
    auto pp = text::postProcess("qwen3_asr", forced() ? "language " + o.language + "<asr_text>" : std::string(), r);
    if (!pp) return pp.status();
    language = forced() ? o.language : pp->language;
    out = pp->text;
    return Status::ok();
  }

  Expected<StreamUpdate> update(bool final) {
    const auto t0 = std::chrono::steady_clock::now();
    StreamUpdate u;
    u.chunk = chunkId, u.samples = accum.size(), u.final = final;
    u.prefix = streamPrefix(*tok, raw, chunkId, o.unfixedChunks, o.unfixedTokens, final);
    TranscribeOptions to;
    to.language = o.language, to.context = o.context, to.maxNewTokens = o.maxNewTokens;
    to.assistantPrefix = u.prefix, to.keepTokenIds = o.keepTokenIds, to.cancel = o.cancel;
    Expected<Pass> p = Status::error("unset");
    const double seconds = static_cast<double>(accum.size()) / kModelRate;
    if (mel) {
      const auto m0 = std::chrono::steady_clock::now();
      const Features& f = mel->features();
      u.melMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - m0).count();
      if (o.windowReuse && stt.usesGpu()) {
        int changed = 0;
        const std::vector<AudioWindow> ws = windowsOf(f, changed);
        u.windows = static_cast<int>(ws.size());
        p = stt.transcribeWindows(ws, seconds, to);
      } else {
        p = stt.transcribeFeatures(f.data.data(), f.chunks, f.frames, seconds, to);
      }
    } else {
      p = stt.transcribePass(accum.data(), accum.size(), to);
    }
    if (!p) return p.status();
    raw = u.prefix + p->raw;
    LK_RETURN_IF_ERROR(parse(raw, lang, text));
    u.raw = raw, u.text = text, u.language = lang;
    std::string stableLang;
    LK_RETURN_IF_ERROR(parse(u.prefix, stableLang, u.stableText));
    if (text.compare(0, u.stableText.size(), u.stableText) == 0) {
      u.volatileText = text.substr(u.stableText.size());
    } else {  // the post-processing changed the kept part (e.g. a repetition fix across the cut)
      u.stableText.clear();
      u.volatileText = text;
    }
    u.promptTokens = p->promptTokens, u.generated = p->generated, u.stop = p->stop;
    u.encodedWindows = p->encodedMedia, u.cachedTokens = p->cachedTokens;
    u.promptIds = std::move(p->promptIds), u.tokens = std::move(p->tokens);
    ++chunkId;
    u.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return u;
  }

  Status drain(std::vector<StreamUpdate>& out) {
    size_t at = 0;
    while (buffer.size() - at >= chunkSamples) {
      append(buffer.data() + at, chunkSamples);
      at += chunkSamples;
      auto u = update(false);
      if (!u) {
        buffer.erase(buffer.begin(), buffer.begin() + static_cast<long>(at));
        return u.status();
      }
      out.push_back(u.take());
      if (o.cancel && o.cancel->load()) break;
    }
    buffer.erase(buffer.begin(), buffer.begin() + static_cast<long>(at));
    return Status::ok();
  }
};

StreamingTranscriber::StreamingTranscriber(const SpeechToText& stt, StreamOptions opts)
    : impl_(std::make_unique<Impl>(stt, std::move(opts))) {}

StreamingTranscriber::~StreamingTranscriber() = default;

Expected<std::vector<StreamUpdate>> StreamingTranscriber::push(const float* pcm, size_t frames, int sampleRate,
                                                               int channels) {
  Impl& m = *impl_;
  if (m.o.chunkSeconds <= 0) return Status::error("chunkSeconds must be > 0");
  if (m.finished) return Status::error("push after finish()");
  if (sampleRate <= 0 || channels <= 0) return Status::error("bad sample rate / channel count");
  if (m.rate && (m.rate != sampleRate || m.channels != channels))
    return Status::error("the sample rate and channel count must stay the same for the whole stream");
  m.rate = sampleRate, m.channels = channels;
  if (sampleRate == kModelRate && channels == 1) {
    m.buffer.insert(m.buffer.end(), pcm, pcm + frames);
  } else {
    if (!m.rs) {
      auto r = Resampler::create(sampleRate, kModelRate);
      if (!r) return r.status();
      m.rs.emplace(r.take());
    }
    const std::vector<float> mono = channels == 1 ? std::vector<float>(pcm, pcm + frames) : downmix(pcm, frames, channels);
    m.rs->push(mono.data(), mono.size(), m.buffer);
  }
  std::vector<StreamUpdate> out;
  LK_RETURN_IF_ERROR(m.drain(out));
  return out;
}

Expected<std::vector<StreamUpdate>> StreamingTranscriber::finish() {
  Impl& m = *impl_;
  std::vector<StreamUpdate> out;
  if (m.finished) return out;
  m.finished = true;
  if (m.rs) {  // the resampler's tail can complete a chunk: those run as regular updates first
    m.rs->finish(m.buffer);
    LK_RETURN_IF_ERROR(m.drain(out));
  }
  if (m.buffer.empty()) return out;
  m.append(m.buffer.data(), m.buffer.size());
  m.buffer.clear();
  auto u = m.update(true);
  if (!u) return u.status();
  out.push_back(u.take());
  return out;
}

const std::string& StreamingTranscriber::text() const { return impl_->text; }
const std::string& StreamingTranscriber::language() const { return impl_->lang; }
size_t StreamingTranscriber::samples() const { return impl_->accum.size() + impl_->buffer.size(); }

}  // namespace lk::speech
