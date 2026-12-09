// lokinfer speech-to-text C API (include/lokinfer/c/stt.h): a thin wrapper over lk::speech (S9).
#include "lokinfer/c/stt.h"

#include <atomic>
#include <filesystem>
#include <memory>
#include <string>

#include "../runtime/gpu_internal.h"
#include "lokinfer/speech/model_store.h"
#include "lokinfer/speech/speech_to_text.h"

using namespace lk::speech;

namespace {
thread_local std::string gError;

template <class T>
T fail(const std::string& msg, T value) {
  gError = msg;
  return value;
}
}  // namespace

struct lk_stt {
  std::unique_ptr<SpeechToText> stt;
  std::string text;  // the last lk_stt_transcribe result
};

struct lk_stt_stream {
  std::atomic<bool> cancel{false};
  std::unique_ptr<StreamingTranscriber> st;
  StreamUpdate latest;
  bool any = false;
};

extern "C" {

const char* lk_stt_last_error(void) { return gError.c_str(); }

void lk_stt_set_metallib(const char* path) {
  if (path) lk::rt::setMetallibPath(path);
}

lk_stt* lk_stt_load(const char* model, const char* cache_dir, int offline, int warmup) {
  if (!model || !*model) return fail("lk_stt_load: no model", static_cast<lk_stt*>(nullptr));
  std::string dir = model;
  std::error_code ec;
  if (!std::filesystem::is_directory(dir, ec)) {
    StoreOptions so;
    if (cache_dir) so.cacheDir = cache_dir;
    so.offline = offline != 0;
    auto d = ModelStore::ensure(model, so);
    if (!d) return fail(d.status().message(), static_cast<lk_stt*>(nullptr));
    dir = *d;
  }
  LoadOptions lo;
  lo.warmup = warmup != 0;
  auto s = SpeechToText::load(dir, lo);
  if (!s) return fail(s.status().message(), static_cast<lk_stt*>(nullptr));
  auto* h = new lk_stt;
  h->stt = s.take();
  return h;
}

void lk_stt_free(lk_stt* stt) { delete stt; }

const char* lk_stt_transcribe(lk_stt* stt, const float* pcm, size_t frames, int sample_rate, int channels,
                              const char* language, const char* context) {
  if (!stt || !pcm) return fail("lk_stt_transcribe: null argument", static_cast<const char*>(nullptr));
  TranscribeOptions o;
  if (language) o.language = std::string(language) == "auto" ? std::string() : std::string(language);
  if (context) o.context = context;
  auto t = stt->stt->transcribe(pcm, frames, sample_rate, channels, o);
  if (!t) return fail(t.status().message(), static_cast<const char*>(nullptr));
  stt->text = t->text;
  return stt->text.c_str();
}

lk_stt_stream* lk_stt_stream_new(lk_stt* stt, const lk_stt_stream_options* opts) {
  if (!stt) return fail("lk_stt_stream_new: no model", static_cast<lk_stt_stream*>(nullptr));
  auto* h = new lk_stt_stream;
  StreamOptions o;
  if (opts) {
    if (opts->chunk_seconds > 0) o.chunkSeconds = opts->chunk_seconds;
    if (opts->unfixed_chunks >= 0) o.unfixedChunks = opts->unfixed_chunks;
    if (opts->unfixed_tokens >= 0) o.unfixedTokens = opts->unfixed_tokens;
    if (opts->language) o.language = opts->language;
    if (opts->context) o.context = opts->context;
  }
  o.cancel = &h->cancel;
  h->st = std::make_unique<StreamingTranscriber>(*stt->stt, o);
  return h;
}

void lk_stt_stream_free(lk_stt_stream* s) { delete s; }

int lk_stt_stream_push(lk_stt_stream* s, const float* pcm, size_t frames, int sample_rate, int channels) {
  if (!s || (!pcm && frames)) return fail("lk_stt_stream_push: null argument", -1);
  auto u = s->st->push(pcm, frames, sample_rate, channels);
  if (!u) return fail(u.status().message(), -1);
  if (!u->empty()) s->latest = std::move(u->back()), s->any = true;
  return static_cast<int>(u->size());
}

int lk_stt_stream_finish(lk_stt_stream* s) {
  if (!s) return fail("lk_stt_stream_finish: null stream", -1);
  auto u = s->st->finish();
  if (!u) return fail(u.status().message(), -1);
  if (u->empty()) return 0;
  s->latest = std::move(u->back()), s->any = true;
  return s->latest.final ? 1 : 0;
}

lk_stt_update lk_stt_stream_latest(const lk_stt_stream* s) {
  lk_stt_update r{"", "", "", 0, 0.0, 0.0};
  if (!s || !s->any) return r;
  const StreamUpdate& u = s->latest;
  r.text = u.text.c_str();
  r.stable_text = u.stableText.c_str();
  r.volatile_text = u.volatileText.c_str();
  r.final = u.final ? 1 : 0;
  r.audio_seconds = static_cast<double>(u.samples) / 16000.0;
  r.update_ms = u.ms;
  return r;
}

void lk_stt_stream_cancel(lk_stt_stream* s) {
  if (s) s->cancel.store(true);
}

}  // extern "C"
