// SpeechToText (phase 3 F3): a model folder -> audio in, text out (docs/impl-notes/phase3-plan.md "F3 plan").
#include "lokinfer/speech/speech_to_text.h"

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include <TargetConditionals.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <mutex>
#include <span>

#include "../runtime/gpu_internal.h"
#include "lokinfer/ir/binary.h"
#include "lokinfer/runtime/runtime.h"
#include "lokinfer/speech/audio.h"
#include "lokinfer/speech/json.h"
#include "lokinfer/speech/tokenizer.h"
#include "lokinfer/text/pipeline.h"
#include "lokinfer/text/postprocess.h"

namespace lk::speech {
namespace {

using Clock = std::chrono::steady_clock;
double ms(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

rt::TensorView view(void* data, DType dt, std::vector<int64_t> shape) {
  rt::TensorView v;
  v.data = data;
  v.dtype = dt;
  v.shape = std::move(shape);
  return v;
}

std::vector<int32_t> intList(const json::Value& v) {
  std::vector<int32_t> out;
  for (const auto& x : v.array) out.push_back(static_cast<int32_t>(x.asInt()));
  return out;
}

Expected<std::shared_ptr<rt::Executable>> loadGraph(const std::string& dir, const json::Value& g, bool gpu) {
  std::vector<std::string> consts;
  for (const auto& c : g["constants"].array) consts.push_back(dir + "/" + c.asString());
  auto m = readModelSplit(dir + "/" + g["skeleton"].asString(), consts);
  if (!m) return m.status();
  rt::RuntimeOptions ro;
  ro.enableGpu = gpu;
  auto e = rt::Executable::create(std::shared_ptr<const Model>(m.take()), {}, ro);
  if (!e) return e.status();
  return std::shared_ptr<rt::Executable>(e.take());
}

}  // namespace

struct SpeechToText::Impl {
  std::string dir;
  bool gpu = false;
  // S3 (docs/impl-notes/qwen3-asr-e2e-plan.md): on the GPU with a lokinfer-text/1 folder, every pass is a request to the
  // generic text pipeline (chat template, media placeholder, encoder, prefill, decode); the graphs below then stay
  // unloaded. The CPU device and older lokinfer-speech/1 folders keep this file's own loop.
  std::shared_ptr<text::TextModel> tm;
  mutable std::unique_ptr<text::Session> ts;
  std::shared_ptr<const Tokenizer> tok;
  std::shared_ptr<rt::Executable> enc, gen;
  std::shared_ptr<MelExtractor> mel;
  // recipe (manifest)
  std::vector<int32_t> prefix, suffix, eos;
  int32_t audioPad = 0;
  int audioStart = 0, chunk = 2048, lmDim = 2048, layers = 28, kvWidth = 1024, maxPos = 0, newBase = 128, newPerSec = 8;
  std::string ctxPrefix, ctxSuffix;
  // the KV cache (grown on demand, reused) and the call lock
  mutable std::mutex mu;
  mutable std::shared_ptr<rt::Storage> kv;
  mutable int kvCap = 0;
  // the generate graph's logits f32[1, V], written by the model straight into this reused buffer (callerOutputs): no
  // 594 KB output allocation per decode step (phase 3 F4)
  mutable std::shared_ptr<rt::Storage> logits;
  mutable int64_t vocab = 0;
  // Pipelined greedy decode (phase 3 P5, docs/impl-notes/phase3-perf-ideas.md; opt-in, see load()): the decode-step graph
  // whose token stays on the GPU (manifest graph "decode.gpu"; null: the synchronous loop). One step is queued before the previous
  // token is read, so the GPU never waits for the CPU between steps. `ring`: kRing token slots then kRing position
  // slots (i64, GPU-visible); step i reads token slot (i-1) % kRing and writes slot i % kRing.
  static constexpr int kRing = 4;
  std::shared_ptr<rt::Executable> dec;
  bool pipelined = false;  // LOKINFER_STT_PIPELINE=1: one step queued ahead (else each step is waited for)
  mutable std::shared_ptr<rt::Storage> ring;
  // A queued step still running when a call returned (the token before it was EOS): waited for before the ring or the
  // KV cache is touched again, and at destruction.
  mutable uint64_t pendingTicket = 0;
  // Per token id: its text ends a sentence ('.', '?', '!', and the CJK forms): EOS usually follows, so the next step is
  // not queued ahead (a queued step after EOS can't be cancelled: ~one decode step of GPU time wasted). Scheduling only:
  // the tokens are the same either way.
  std::vector<uint8_t> sentenceEnd;

  ~Impl() {
    if (dec && pendingTicket) (void)dec->wait(pendingTicket);
  }
  void waitPending() const {
    if (dec && pendingTicket) {
      (void)dec->wait(pendingTicket);
      pendingTicket = 0;
    }
  }
  rt::TensorView ringView(int slot) const {  // slot in [0, 2 * kRing): tokens, then positions
    rt::TensorView v;
    const size_t off = static_cast<size_t>(slot) * 8;
    v.data = static_cast<char*>(ring->data) + off;
    v.dtype = DType::I64;
    v.shape = {1};
    v.mtlBuffer = ring->mtlBuffer;
    v.mtlOffset = off;
    v.owner = ring;
    return v;
  }

  rt::TensorView kvView(int cap) const {
    const size_t bytes = static_cast<size_t>(layers) * 2 * static_cast<size_t>(cap) * kvWidth * 2;
    if (cap > kvCap) {
      kv.reset();
      rt::GpuContext* g = nullptr;
      if (gpu) {
        auto sh = rt::GpuContext::shared();
        if (sh) g = *sh;
      }
      kv = rt::allocateStorage(bytes, g);
      std::memset(kv->data, 0, bytes);
      kvCap = cap;
    }
    rt::TensorView v;
    v.data = kv->data;
    v.dtype = DType::F16;
    v.shape = {layers, 2, kvCap, kvWidth};
    v.mtlBuffer = kv->mtlBuffer;
    v.owner = kv;
    return v;
  }

  // The ids before the audio pads: the fixed prefix, or with a context <|im_start|>system\nCTX<|im_end|>\n...
  // <|audio_start|> (longer: the audio rows then start later than the manifest's audio_start).
  std::vector<int32_t> promptPrefix(const std::string& context) const {
    return context.empty() ? prefix : tok->encode(ctxPrefix + context + ctxSuffix);
  }
  std::vector<int32_t> promptIds(int nAudio, const std::string& context, int* padStart) const {
    std::vector<int32_t> ids = promptPrefix(context);
    *padStart = static_cast<int>(ids.size());
    ids.insert(ids.end(), static_cast<size_t>(nAudio), audioPad);
    ids.insert(ids.end(), suffix.begin(), suffix.end());
    return ids;
  }

  int maxNew(double seconds, const TranscribeOptions& o) const {
    const int base = o.maxNewBase >= 0 ? o.maxNewBase : newBase, perSec = o.maxNewPerSecond >= 0 ? o.maxNewPerSecond : newPerSec;
    return o.maxNewTokens > 0 ? o.maxNewTokens : static_cast<int>(base + perSec * seconds);
  }

  // One pass over one piece's features.
  // One pass through lk::text: same prompt ids, same graphs, same greedy tokens (tests/python/test_text_audio.py).
  Expected<Pass> runPassText(const Features& f, double seconds, const TranscribeOptions& o, int passIdx, int passes,
                             Timings& t) const {
    return runPassText(&f, nullptr, seconds, o, passIdx, passes, t);
  }
  // `windows` (S8 levers): the audio as one media item per encoder window, each with its content key; the prompt then
  // holds one placeholder per window (the same ids once expanded) and the session's KV is kept, so finished windows
  // (same key) reuse their encoder rows and their KV, and only the tail is prefilled.
  Expected<Pass> runPassText(const Features* f, const std::vector<AudioWindow>* windows, double seconds,
                             const TranscribeOptions& o, int passIdx, int passes, Timings& t) const {
    Pass p;
    p.seconds = seconds;
    json::Value msgs;
    msgs.kind = json::Value::Kind::Array;
    auto msg = [](const char* role, json::Value content) {
      json::Value m, r;
      m.kind = json::Value::Kind::Object;
      r.kind = json::Value::Kind::String;
      r.string = role;
      m.object["role"] = r;
      m.object["content"] = std::move(content);
      return m;
    };
    if (!o.context.empty()) {
      json::Value c;
      c.kind = json::Value::Kind::String;
      c.string = o.context;
      msgs.array.push_back(msg("system", c));
    }
    {
      json::Value part, type, parts;
      part.kind = json::Value::Kind::Object;
      type.kind = json::Value::Kind::String;
      type.string = "audio";
      part.object["type"] = type;
      parts.kind = json::Value::Kind::Array;
      parts.array.push_back(part);
      msgs.array.push_back(msg("user", parts));
    }
    text::GenerateRequest r;
    const bool detect = o.language.empty() || o.language == "auto";
    r.assistantPrefix = (detect ? std::string() : "language " + o.language + "<asr_text>") + o.assistantPrefix;
    if (!windows) {
      r.messages = std::move(msgs);
      text::Media md;
      md.features = f;
      r.media.push_back(md);
      r.keepCache = false;          // every pass from position 0 (the behavior and timing of this class before S3)
      r.mediaCache = o.mediaCache;  // off by default: every pass through the encoder
    } else {
      if (windows->empty()) return Status::error("no audio windows");
      auto ids = tm->renderIds(msgs, json::Value(), true, false);
      if (!ids) return ids.status();
      const auto at = std::find(ids->begin(), ids->end(), audioPad);
      if (at == ids->end() || std::count(ids->begin(), ids->end(), audioPad) != 1)
        return Status::error("the rendered prompt must hold exactly one audio placeholder");
      ids->insert(at, windows->size() - 1, audioPad);
      tok->encodeAppend(r.assistantPrefix, true, *ids);  // as the pipeline appends it (allowSpecial)
      r.assistantPrefix.clear();
      r.promptIds = std::move(*ids);
      for (const AudioWindow& w : *windows) {
        text::Media md;
        md.features = w.features;
        md.key = w.key;
        r.media.push_back(md);
      }
      r.keepCache = true;
      r.mediaCache = true;
    }
    const int mx = maxNew(seconds, o);
    r.maxOutputTokens = mx;
    r.cancel = o.cancel;
    int generated = 0;
    r.onToken = [&](int32_t) {
      ++generated;
      return !(o.onProgress && !o.onProgress(Progress{passIdx, passes, seconds, generated}));
    };
    if (o.onText) r.onDelta = [&](std::string_view d) { o.onText(std::string(d)); };
    auto res = ts->generate(r);
    if (!res) return res.status();
    const text::Stamps& s = res->stats.t;
    const auto d = [](uint64_t a, uint64_t b) { return a && b && b > a ? (b - a) / 1e6 : 0.0; };
    t.encoder += d(s.rendered, s.encoded);
    t.prefill += d(s.encoded ? s.encoded : s.tokenized, s.prefillDone);
    t.decode += d(s.prefillDone, s.done);
    t.decodeSteps += std::max(0, res->stats.outputTokens - 1);
    p.promptTokens = res->stats.promptTokens;
    p.cachedTokens = res->stats.cachedTokens;
    p.encodedMedia = res->stats.encodedMedia, p.cachedMedia = res->stats.cachedMedia;
    p.tokens = res->outputIds;
    p.generated = static_cast<int>(p.tokens.size());
    switch (res->finish) {
      case text::Finish::Eos: p.stop = "eos"; break;
      case text::Finish::Interrupt: p.stop = "cancelled"; break;
      default: p.stop = "max_new_tokens"; break;
    }
    const std::string raw = tok->decode(p.tokens);
    p.raw = raw;
    if (o.keepTokenIds) p.promptIds = res->promptIds;
    p.text = transcriptionOnly(raw, o.fixRepetitions);  // detected: splits at the model's "<asr_text>" too
    if (detect) {
      auto pp = text::postProcess("qwen3_asr", "", raw);
      if (!pp) return pp.status();
      p.language = pp->language;
    } else {
      p.language = o.language;
    }
    if (!o.keepTokenIds) p.tokens.clear();
    return p;
  }

  Expected<Pass> runPass(const Features& f, double seconds, const TranscribeOptions& o, int passIdx, int passes,
                         Timings& t) const {
    if (tm) return runPassText(f, seconds, o, passIdx, passes, t);
    if (!o.assistantPrefix.empty()) return Status::error("assistantPrefix needs the GPU text pipeline");
    waitPending();  // a step queued by the previous call must finish before the KV cache / ring are reused
    Pass p;
    p.seconds = seconds;
    const int nAudio = qwenAudioTokens(f.frames);
    const auto t0 = Clock::now();
    // encoder: features f32[n, 128, 100] + N_a i64[1] -> audio f16[N_a, 2048]
    int64_t na = nAudio;
    rt::TensorView fv = view(const_cast<float*>(f.data.data()), DType::F32, {f.chunks, 128, 100});
    rt::TensorView nv = view(&na, DType::I64, {1});
    std::vector<rt::OwnedTensor> eo;
    LK_RETURN_IF_ERROR(enc->run(std::vector<rt::TensorView>{fv, nv}, eo));
    const rt::OwnedTensor audio = eo.at(0);
    const auto t1 = Clock::now();
    t.encoder += ms(t0, t1);

    int padStart = 0;  // where this prompt's audio pads start (2026-11-15 review: a context moved them)
    const std::vector<int32_t> ids32 = promptIds(nAudio, o.context, &padStart);
    const int T = static_cast<int>(ids32.size());
    const int mx = maxNew(seconds, o);
    p.promptTokens = T;
    if (T + 1 > maxPos)
      return Status::error("this pass needs " + std::to_string(T + 1) + " positions; the device holds " +
                           std::to_string(maxPos) + ": shorten max_pass_seconds or the context");
    const int cap = std::min(maxPos, T + mx);
    rt::TensorView kvv = kvView(std::max(cap, 1024));
    std::vector<int64_t> ids(ids32.begin(), ids32.end());
    std::vector<uint16_t> dummy(static_cast<size_t>(lmDim), 0);
    std::vector<rt::OwnedTensor> go;
    rt::TensorView lv;  // the reused logits buffer (bound after the first call reveals V)
    auto step = [&](const int64_t* idp, int n, const rt::TensorView& rows, int64_t pos) -> Status {
      rt::TensorView iv = view(const_cast<int64_t*>(idp), DType::I64, {n});
      rt::TensorView pv = view(&pos, DType::I64, {1});
      go.clear();
      const std::vector<rt::TensorView> in{iv, rows, pv, kvv};
      if (!lv.data) return gen->run(in, go);
      return gen->run(in, go, std::span<const rt::TensorView>(&lv, 1));
    };
    rt::TensorView dummyRows = view(dummy.data(), DType::F16, {1, lmDim});
    for (int s = 0; s < T; s += chunk) {
      const int e = std::min(T, s + chunk);
      const int k0 = std::clamp(s - padStart, 0, nAudio), k1 = std::clamp(e - padStart, 0, nAudio);
      rt::TensorView rows = dummyRows;
      if (k1 > k0) {
        rows.data = static_cast<char*>(audio.data()) + static_cast<size_t>(k0) * lmDim * 2;
        rows.shape = {k1 - k0, lmDim};
        rows.mtlBuffer = audio.storage->mtlBuffer;
        rows.mtlOffset = audio.byteOffset + static_cast<uint64_t>(k0) * lmDim * 2;
        rows.owner = audio.storage;
      }
      LK_RETURN_IF_ERROR(step(ids.data() + s, e - s, rows, s));
    }
    const auto t2 = Clock::now();
    t.prefill += ms(t1, t2);
    // the first logits came in a fresh output: copy them to the reused buffer, which the decode steps then write to
    vocab = go.at(0).shape.back();
    if (!logits || logits->size < static_cast<size_t>(vocab) * 4) {
      rt::GpuContext* g = nullptr;
      if (gpu)
        if (auto sh = rt::GpuContext::shared()) g = *sh;
      logits = rt::allocateStorage(static_cast<size_t>(vocab) * 4, g);
    }
    std::memcpy(logits->data, go[0].data(), static_cast<size_t>(vocab) * 4);
    lv = view(logits->data, DType::F32, {1, vocab});
    lv.mtlBuffer = logits->mtlBuffer;
    lv.owner = logits;

    StreamDecoder stream(tok);
    int64_t pos = T;
    std::string raw;
    // Records one generated token; true = stop here (p.stop set). The checks and their order are the synchronous
    // loop's: eos, cancel / progress, max_new_tokens or capacity (`g` tokens so far, the next step at T + g - 1).
    auto emit = [&](int32_t tok32) -> bool {
      p.tokens.push_back(tok32);
      ++p.generated;
      if (o.onText) {
        std::string d = stream.push(tok32);
        if (!d.empty()) o.onText(d);
      }
      const bool isEos = std::find(eos.begin(), eos.end(), tok32) != eos.end();
      bool cancelled = o.cancel && o.cancel->load();
      if (o.onProgress && !o.onProgress(Progress{passIdx, passes, seconds, p.generated})) cancelled = true;
      if (isEos) { p.stop = "eos"; return true; }
      if (cancelled) { p.stop = "cancelled"; return true; }
      if (p.generated >= mx || T + p.generated >= cap) { p.stop = "max_new_tokens"; return true; }
      return false;
    };
    if (dec) {
      // token 0: the prefill's last row (host argmax, torch's first-index rule); then step i (i >= 1) at position
      // T + i - 1 reads token i - 1 from the ring and writes token i, all on the GPU
      float mxv;
      vDSP_Length mi = 0;
      vDSP_maxvi(static_cast<const float*>(logits->data), 1, &mxv, &mi, static_cast<vDSP_Length>(vocab));
      const auto first = static_cast<int32_t>(mi);
      if (!emit(first)) {
        if (!ring) {
          rt::GpuContext* g = nullptr;
          if (auto sh = rt::GpuContext::shared()) g = *sh;
          ring = rt::allocateStorage(static_cast<size_t>(2 * kRing) * 8, g);
          if (!ring || !ring->mtlBuffer) return Status::error("out of GPU memory for the decode ring");
        }
        auto* toks = static_cast<int64_t*>(ring->data);
        auto* poss = toks + kRing;
        toks[0] = first;
        std::array<uint64_t, kRing> tick{};
        const auto allowed = [&](int i) { return i < mx && T + i < cap; };  // step i makes token i (i + 1 tokens)
        const auto enqueue = [&](int i) -> Status {
          poss[i % kRing] = T + i - 1;
          const std::array<rt::TensorView, 3> in{ringView((i - 1) % kRing), ringView(kRing + i % kRing), kvv};
          const std::array<rt::TensorView, 1> out{ringView(i % kRing)};
          auto tk = dec->runAsync(in, out);
          if (!tk) return tk.status();
          tick[i % kRing] = *tk;
          return Status::ok();
        };
        const bool ahead = pipelined;  // queue a step before reading the previous token (opt-in)
        int next = 1;  // the next step to queue
        LK_RETURN_IF_ERROR(enqueue(next++));
        for (int i = 1;; ++i) {
          // keep one step queued ahead unless the last token read ends a sentence (EOS likely next)
          const auto prev = static_cast<size_t>(toks[(i - 1) % kRing]);
          if (ahead && next == i + 1 && allowed(i + 1) && !(prev < sentenceEnd.size() && sentenceEnd[prev]))
            LK_RETURN_IF_ERROR(enqueue(next++));
          LK_RETURN_IF_ERROR(dec->wait(tick[i % kRing]));
          ++t.decodeSteps;
          if (emit(static_cast<int32_t>(toks[i % kRing]))) break;
          if (next == i + 1) LK_RETURN_IF_ERROR(enqueue(next++));
        }
        // a step queued after the last token read is still running: the next call (or the destructor) waits for it
        if (next - 1 > static_cast<int>(p.generated) - 1) pendingTicket = tick[(next - 1) % kRing];
      }
      if (o.onText) {
        std::string d = stream.flush();
        if (!d.empty()) o.onText(d);
      }
      t.decode += ms(t2, Clock::now());
      p.raw = tok->decode(p.tokens);
      p.text = transcriptionOnly(p.raw, o.fixRepetitions);
      if (!o.keepTokenIds) p.tokens.clear();
      return p;
    }
    while (true) {
      const float* lg = static_cast<const float*>(logits->data);
      // torch.argmax: the first index of the maximum (vDSP_maxvi returns the first one too)
      float mxv;
      vDSP_Length mi = 0;
      vDSP_maxvi(lg, 1, &mxv, &mi, static_cast<vDSP_Length>(vocab));
      int64_t best = static_cast<int64_t>(mi);
      const auto tok32 = static_cast<int32_t>(best);
      p.tokens.push_back(tok32);
      ++p.generated;
      if (o.onText) {
        std::string d = stream.push(tok32);
        if (!d.empty()) o.onText(d);
      }
      const bool isEos = std::find(eos.begin(), eos.end(), tok32) != eos.end();
      bool cancelled = o.cancel && o.cancel->load();
      if (o.onProgress && !o.onProgress(Progress{passIdx, passes, seconds, p.generated})) cancelled = true;
      if (isEos) { p.stop = "eos"; break; }
      if (cancelled) { p.stop = "cancelled"; break; }
      if (p.generated >= mx || pos + 1 >= cap) { p.stop = "max_new_tokens"; break; }
      LK_RETURN_IF_ERROR(step(&best, 1, dummyRows, pos));
      ++pos;
      ++t.decodeSteps;
    }
    if (o.onText) {
      std::string d = stream.flush();
      if (!d.empty()) o.onText(d);
    }
    t.decode += ms(t2, Clock::now());
    p.raw = tok->decode(p.tokens);
    p.text = transcriptionOnly(p.raw, o.fixRepetitions);
    if (!o.keepTokenIds) p.tokens.clear();
    return p;
  }
};

SpeechToText::SpeechToText(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
SpeechToText::~SpeechToText() = default;
bool SpeechToText::usesGpu() const { return impl_->gpu; }
std::shared_ptr<const text::Tokenizer> SpeechToText::tokenizer() const { return impl_->tok; }
std::shared_ptr<const audio::MelExtractor> SpeechToText::melExtractor() const { return impl_->mel; }
int SpeechToText::maxPositions() const { return impl_->maxPos; }

Expected<std::unique_ptr<SpeechToText>> SpeechToText::load(const std::string& dir, const LoadOptions& opts) {
  // LOKINFER_STT_LOAD_TIMES=1: per-stage load times on stderr (perf plan P2)
  const char* lt = std::getenv("LOKINFER_STT_LOAD_TIMES");
  const bool times = lt && std::string(lt) == "1";
  auto tl = Clock::now();
  auto stage = [&](const char* what) {
    if (!times) return;
    const auto now = Clock::now();
    std::fprintf(stderr, "stt load: %-28s %8.2f ms\n", what, ms(tl, now));
    tl = now;
  };
  auto man = json::parseFile(dir + "/manifest.json");
  if (!man) return man.status();
  const json::Value& m = *man;
  // lokinfer-text/1 with a speech recipe (S3: one folder serves lk::text and this class) or the older lokinfer-speech/1
  const std::string fmt = m["format"].asString();
  if (!(fmt == "lokinfer-speech/1" || (fmt == "lokinfer-text/1" && m["recipe"].isObject())))
    return Status::error(dir + ": not a lokinfer speech model folder (manifest format '" + fmt + "')");
  auto impl = std::make_unique<Impl>();
  impl->dir = dir;
  const bool haveGpu = m["graphs"].object.count("encoder.gpu") && m["graphs"].object.count("generate.gpu");
  impl->gpu = opts.device == Device::Gpu || (opts.device == Device::Auto && haveGpu);
  const std::string dev = impl->gpu ? "gpu" : "cpu";
  if (!m["graphs"].object.count("encoder." + dev) || !m["graphs"].object.count("generate." + dev))
    return Status::error(dir + ": no " + dev + " graphs in the model folder");
  auto tok = Tokenizer::load(dir + "/" + m["tokenizer"].asString());
  if (!tok) return tok.status();
  impl->tok = *tok;
  {  // token ids whose text ends a sentence (the pipelined decode doesn't queue ahead after them)
    const size_t n = impl->tok->size();
    impl->sentenceEnd.assign(n, 0);
    for (size_t id = 0; id < n; ++id) {
      std::string_view b = impl->tok->tokenBytes(static_cast<int32_t>(id), true);
      while (!b.empty() && (b.back() == ' ' || b.back() == '"' || b.back() == '\'' || b.back() == ')')) b.remove_suffix(1);
      if (b.empty()) continue;
      const char c = b.back();
      const bool cjk = b.size() >= 3 && (b.substr(b.size() - 3) == "\xE3\x80\x82" || b.substr(b.size() - 3) == "\xEF\xBC\x9F" ||
                                          b.substr(b.size() - 3) == "\xEF\xBC\x81");  // 。？！
      impl->sentenceEnd[id] = c == '.' || c == '?' || c == '!' || cjk;
    }
  }
  stage("manifest + tokenizer");
  const char* dg0 = std::getenv("LOKINFER_STT_DECODE_GRAPH");
  const char* legacy = std::getenv("LOKINFER_STT_LEGACY");  // 1: this file's own loop on the GPU too (A/B runs)
  const bool useText = impl->gpu && fmt == "lokinfer-text/1" && !(dg0 && std::string(dg0) == "0") &&
                       !(legacy && std::string(legacy) == "1");
  if (!useText) {
    auto enc = loadGraph(dir, m["graphs"]["encoder." + dev], impl->gpu);
    stage("encoder graph");
    if (!enc) return enc.status();
    auto gen = loadGraph(dir, m["graphs"]["generate." + dev], impl->gpu);
    stage("generate graph");
    if (!gen) return gen.status();
    impl->enc = *enc;
    impl->gen = *gen;
  }
  // The decode-step graph (token in, token out; its head is the certified 6-bit screen, P11): used for every GPU
  // decode step. Queuing a step ahead (P5) is OPT-IN (LOKINFER_STT_PIPELINE=1), 2026-11-15 A/B on the Mac M2 Max
  // (optimization diary qwen3-asr-f16-mac-gpu.md "P5"): same tokens, decode -1..-3 % per step, but an idle-free decode
  // spends the GPU's power budget sooner (the next compute-bound stages slow down). LOKINFER_STT_DECODE_GRAPH=0: the
  // generate graph's logits + host argmax (A/B runs).
  const char* pipe = std::getenv("LOKINFER_STT_PIPELINE");
  impl->pipelined = opts.pipelineDepth >= 0 ? opts.pipelineDepth > 0 : pipe && std::string(pipe) == "1";
  if (!useText && impl->gpu && m["graphs"].object.count("decode.gpu") && !(dg0 && std::string(dg0) == "0")) {
    auto dg = loadGraph(dir, m["graphs"]["decode.gpu"], true);
    stage("decode graph");
    if (!dg) return dg.status();
    impl->dec = *dg;
  }
  const json::Value& r = m["recipe"];
  MelSpec ms;
  ms.sampleRate = static_cast<int>(r["sample_rate"].asInt(16000));
  ms.nMels = static_cast<int>(r["n_mels"].asInt(128));
  ms.nFft = static_cast<int>(r["n_fft"].asInt(400));
  ms.hop = static_cast<int>(r["hop"].asInt(160));
  ms.minSamples = static_cast<int>(r["min_samples"].asInt(8000));
  ms.padFrames = static_cast<int>(r["pad_frames"].asInt(100));
  impl->mel = std::make_shared<MelExtractor>(ms);
  impl->prefix = intList(r["prefix"]);
  impl->suffix = intList(r["suffix"]);
  impl->eos = intList(r["eos"]);
  impl->audioPad = static_cast<int32_t>(r["audio_pad"].asInt());
  impl->audioStart = static_cast<int>(r["audio_start"].asInt(9));
  impl->chunk = static_cast<int>(r["prefill_chunk"].asInt(2048));
  impl->lmDim = static_cast<int>(r["lm_dim"].asInt(2048));
  impl->layers = static_cast<int>(r["lm_layers"].asInt(28));
  impl->kvWidth = static_cast<int>(r["kv_heads"].asInt(8) * r["head_dim"].asInt(128));
#if TARGET_OS_IPHONE
  impl->maxPos = static_cast<int>(r["max_positions"]["iphone"].asInt(6656));
#else
  impl->maxPos = static_cast<int>(r["max_positions"]["mac"].asInt(25600));
#endif
  if (opts.ctxSize > 0) impl->maxPos = opts.ctxSize;
  impl->newBase = static_cast<int>(r["max_new_tokens"]["base"].asInt(128));
  impl->newPerSec = static_cast<int>(r["max_new_tokens"]["per_second"].asInt(8));
  impl->ctxPrefix = r["context_prefix"].asString();
  impl->ctxSuffix = r["context_suffix"].asString();
  if (impl->prefix.empty() || impl->suffix.empty() || impl->eos.empty() || !impl->audioPad)
    return Status::error(dir + ": manifest recipe incomplete");
  stage("recipe");
  if (useText) {
    text::LoadOptions lo;
    lo.ctxSize = impl->maxPos;
    lo.pipelineDepth = impl->pipelined ? 1 : 0;
    lo.warmup = false;  // the speech warm-up below (a 0.5 s pass) covers the encoder too
    if (opts.textModel) {
      impl->tm = opts.textModel;
      impl->maxPos = std::min(impl->maxPos, impl->tm->ctxSize());
    } else {
      auto tm = text::TextModel::load(dir, lo);
      if (!tm) return Status::error("text pipeline: " + tm.status().message());
      impl->tm = *tm;
    }
    impl->ts = std::make_unique<text::Session>(impl->tm);
    stage("text pipeline (encoder + prefill + decode graphs)");
  }
  if (opts.warmup) {
    std::vector<float> silence(static_cast<size_t>(ms.minSamples), 0.0f);
    Features f = impl->mel->extract(silence.data(), silence.size());
    TranscribeOptions wo;
    wo.maxNewTokens = 2;
    Timings t;
    auto p = impl->runPass(f, 0.5, wo, 0, 1, t);
    if (!p) return Status::error("warm-up pass failed: " + p.status().message());
  }
  stage("warm-up");
  return std::unique_ptr<SpeechToText>(new SpeechToText(std::move(impl)));
}

Expected<Pass> SpeechToText::transcribeFeatures(const float* features, int chunks, int frames, double seconds,
                                                const TranscribeOptions& opts) const {
  if (chunks <= 0 || frames <= 0 || frames > chunks * 100)
    return Status::error("features: need 0 < frames <= chunks * 100 (got frames " + std::to_string(frames) + ", chunks " +
                         std::to_string(chunks) + ")");
  std::lock_guard<std::mutex> lock(impl_->mu);
  Features f;
  f.frames = frames;
  f.chunks = chunks;
  f.data.assign(features, features + static_cast<size_t>(chunks) * 128 * 100);
  Timings t;
  return impl_->runPass(f, seconds, opts, 0, 1, t);
}

Expected<Pass> SpeechToText::transcribePass(const float* pcm16k, size_t samples, const TranscribeOptions& opts) const {
  if (!samples) return Status::error("transcribePass: no audio");
  std::lock_guard<std::mutex> lock(impl_->mu);
  if (!impl_->tm && opts.language != "English")
    return Status::error("language \"" + opts.language + "\" needs the GPU text pipeline (this path: English only)");
  Timings t;
  Features f = impl_->mel->extract(pcm16k, samples);
  return impl_->runPass(f, static_cast<double>(samples) / kModelRate, opts, 0, 1, t);
}

Expected<Pass> SpeechToText::transcribeWindows(const std::vector<AudioWindow>& windows, double seconds,
                                               const TranscribeOptions& opts) const {
  std::lock_guard<std::mutex> lock(impl_->mu);
  if (!impl_->tm) return Status::error("transcribeWindows needs the GPU text pipeline");
  for (const AudioWindow& w : windows)
    if (!w.features || w.features->frames <= 0 || !w.key) return Status::error("transcribeWindows: bad window");
  Timings t;
  return impl_->runPassText(nullptr, &windows, seconds, opts, 0, 1, t);
}

Expected<Transcription> SpeechToText::transcribe(const float* pcm, size_t frames, int sampleRate, int channels,
                                                 const TranscribeOptions& opts) const {
  std::lock_guard<std::mutex> lock(impl_->mu);
  if (!impl_->tm && opts.language != "English")  // the own loop (CPU, old folders): the reference prompt only
    return Status::error("language \"" + opts.language + "\" needs the GPU text pipeline (this path: English only)");
  const auto t0 = Clock::now();
  Transcription out;
  auto x = toModelInput(pcm, frames, sampleRate, channels);
  if (!x) return x.status();
  const double total = static_cast<double>(x->size()) / kModelRate;
  // one pass when the whole input fits the device's KV cache (prompt + generated), else quiet-point pieces of at
  // most maxPassSeconds (the largest length that fits: 18 + N_a + max_new <= maxPos, N_a ~ 13 / s, max_new = 128 + 8 s)
  // KV positions a pass of s seconds needs: the actual prompt (incl. the context's tokens) + N_a + max_new
  const int fixedIds = static_cast<int>(impl_->promptPrefix(opts.context).size() + impl_->suffix.size());
  const auto positions = [&](double s) {
    const int frames100 = static_cast<int>(s * 100);
    return fixedIds + qwenAudioTokens(frames100) + impl_->maxNew(s, opts);
  };
  constexpr double kSearch = 5.0;  // splitQuiet looks this far past the boundary: a piece can be that much longer
  double fit = 0;                  // the longest pass the device holds
  {
    double lo = 0, hi = std::max(total, 1.0) + kSearch;
    if (positions(hi) <= impl_->maxPos) lo = hi;
    while (hi - lo > 0.25) (positions((lo + hi) / 2) <= impl_->maxPos ? lo : hi) = (lo + hi) / 2;
    fit = lo;
  }
  double maxSec = opts.maxPassSeconds;
  if (maxSec > 0 && positions(maxSec + kSearch) > impl_->maxPos)
    return Status::error("max_pass_seconds " + std::to_string(maxSec) + " exceeds what this device holds in one pass (~" +
                         std::to_string(static_cast<int>(fit - kSearch)) + " s with these options)");
  if (maxSec <= 0) {
    if (positions(total) <= impl_->maxPos) maxSec = total + 1;  // one pass (the reference behavior)
    else maxSec = fit - kSearch;
    if (maxSec < 1) return Status::error("the context leaves no room for audio on this device");
  }
  std::vector<size_t> cuts{0, x->size()};
  if (total > maxSec)
    cuts = splitQuiet(x->data(), x->size(), static_cast<size_t>(maxSec * kModelRate), 5 * kModelRate, kModelRate / 10);
  const int passes = static_cast<int>(cuts.size()) - 1;
  out.timings.frontEnd += ms(t0, Clock::now());
  for (int i = 0; i < passes; ++i) {
    const auto f0 = Clock::now();
    Features f = impl_->mel->extract(x->data() + cuts[i], cuts[i + 1] - cuts[i]);
    out.timings.frontEnd += ms(f0, Clock::now());
    const double sec = static_cast<double>(cuts[i + 1] - cuts[i]) / kModelRate;
    auto p = impl_->runPass(f, sec, opts, i, passes, out.timings);
    if (!p) return p.status();
    p->startSeconds = static_cast<double>(cuts[i]) / kModelRate;
    out.truncated |= p->stop == "max_new_tokens";
    out.cancelled |= p->stop == "cancelled";
    if (!p->text.empty()) {
      if (!out.text.empty()) out.text += ' ';
      out.text += p->text;
    }
    if (out.passes.empty()) out.language = p->language;
    out.passes.push_back(p.take());
    if (out.cancelled) break;
  }
  out.timings.total = ms(t0, Clock::now());
  return out;
}

}  // namespace lk::speech
