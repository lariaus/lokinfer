// The E2E text pipeline (docs/impl-notes/llama3-e2e-plan.md L2): model folder loading, prompt -> ids (chat template or
// raw), KV prefix reuse (longest common token prefix), chunked prefill, the decode loop (token in / token out on the
// GPU, one step in flight), streaming detokenization, stop ids, stamps. Design: docs/how-to-port-transformer-model-
// details.md "The Generation Loop" (§1 invariant, §8 pipelining), "The KV Cache" (LCP reuse), "CLI Tool: Decode"
// (measurement points).
//
// Invariant (checked in debug builds): kvIds = the ids whose K/V the cache holds; the next forward writes at position
// kvIds.size(). After a request the committed output's last token may or may not be in kvIds: with pipelining the
// step that fed it has run (its K/V is written), synchronously it has not.
#include "lokinfer/text/pipeline.h"

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <time.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

#include "../runtime/gpu_internal.h"
#include "lokinfer/ir/binary.h"
#include "lokinfer/runtime/runtime.h"
#include "lokinfer/text/jinja.h"
#include "lokinfer/text/stop.h"

namespace lk::text {

uint64_t nowNs() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

const char* finishName(Finish f) {
  switch (f) {
    case Finish::None: return "none";
    case Finish::Eos: return "eos";
    case Finish::Stop: return "stop";
    case Finish::Length: return "length";
    case Finish::Context: return "context";
    case Finish::Interrupt: return "interrupt";
    case Finish::Error: return "error";
  }
  return "?";
}

double GenerateStats::ttftMs() const { return t.firstEmit ? (t.firstEmit - t.submit) / 1e6 : -1.0; }
double GenerateStats::tpotMs() const {
  if (outputTokens <= 1 || !t.firstEmit || t.lastEmit <= t.firstEmit) return -1.0;
  return (t.lastEmit - t.firstEmit) / 1e6 / (outputTokens - 1);
}
double GenerateStats::prefillTokPerS() const {
  if (!t.prefillDone || prefilledTokens <= 0) return -1.0;
  return prefilledTokens / ((t.prefillDone - t.tokenized) / 1e9);
}

namespace {

rt::TensorView view(void* data, DType dt, std::vector<int64_t> shape) {
  rt::TensorView v;
  v.data = data;
  v.dtype = dt;
  v.shape = std::move(shape);
  return v;
}

rt::TensorView storageView(const std::shared_ptr<rt::Storage>& s, size_t off, DType dt, std::vector<int64_t> shape) {
  rt::TensorView v;
  v.data = static_cast<char*>(s->data) + off;
  v.dtype = dt;
  v.shape = std::move(shape);
  v.mtlBuffer = s->mtlBuffer;
  v.mtlOffset = off;
  v.owner = s;
  return v;
}

Expected<std::shared_ptr<rt::Executable>> loadGraph(const std::string& dir, const json::Value& g,
                                                    const std::map<std::string, std::string>& settings) {
  std::vector<std::string> consts;
  for (const auto& c : g["constants"].array) consts.push_back(dir + "/" + c.asString());
  auto m = readModelSplit(dir + "/" + g["skeleton"].asString(), consts);
  if (!m) return m.status();
  rt::RuntimeOptions ro;
  ro.enableGpu = true;
  for (const auto& [k, v] : settings) ro.settings[k] = v;
  auto e = rt::Executable::create(std::shared_ptr<const Model>(m.take()), {}, ro);
  if (!e) return e.status();
  return std::shared_ptr<rt::Executable>(e.take());
}

Expected<std::string> readFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return Status::error("cannot open " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

rt::GpuContext* gpu() {
  auto sh = rt::GpuContext::shared();
  return sh ? *sh : nullptr;
}

}  // namespace

struct TextModel::Impl {
  std::string dir;
  json::Value man;
  std::shared_ptr<const Tokenizer> tok;
#ifdef LK_TEXT_HAVE_CHAT_TEMPLATE
  std::shared_ptr<const ChatTemplate> tmpl;
#endif
  std::shared_ptr<rt::Executable> prefill, decode;
  std::shared_ptr<rt::Executable> prefillKv;  // optional: non-final prefill chunks without the LM head
  std::vector<int32_t> stop;
  std::vector<uint8_t> isStop;  // by id
  int layers = 0, kvWidth = 0, chunk = 2048, ctx = 8192, maxPos = 131072, depth = 1;
  int64_t vocab = 0;
  std::string bos, eos, tmplError;
  int faultPosShift = 0;  // LOKINFER_TEXT_FAULT=pos+1 (tests only: "break it on purpose", details doc): RoPE positions
                          // shifted by one in the prefill, the gates must catch it
  double loadMs = 0;
};

TextModel::TextModel(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
TextModel::~TextModel() = default;
const std::shared_ptr<const Tokenizer>& TextModel::tokenizer() const { return impl_->tok; }
const json::Value& TextModel::manifest() const { return impl_->man; }
const std::vector<int32_t>& TextModel::stopIds() const { return impl_->stop; }
int TextModel::ctxSize() const { return impl_->ctx; }
int TextModel::pipelineDepth() const { return impl_->depth; }
double TextModel::loadMs() const { return impl_->loadMs; }

Expected<std::shared_ptr<TextModel>> TextModel::load(const std::string& dir, const LoadOptions& opts) {
  const uint64_t t0 = nowNs();
  auto man = json::parseFile(dir + "/manifest.json");
  if (!man) return man.status();
  if ((*man)["format"].asString() != "lokinfer-text/1")
    return Status::error(dir + ": not a lokinfer text model folder (manifest format '" + (*man)["format"].asString() +
                         "')");
  auto impl = std::make_unique<Impl>();
  Impl& m = *impl;
  m.dir = dir;
  m.man = std::move(*man);
  auto tok = Tokenizer::load(dir + "/" + m.man["tokenizer"].asString());
  if (!tok) return tok.status();
  m.tok = *tok;
#ifdef LK_TEXT_HAVE_CHAT_TEMPLATE
  if (!m.man["chat_template"].isNull()) {
    auto src = readFile(dir + "/" + m.man["chat_template"].asString());
    if (!src) return src.status();
    auto t = ChatTemplate::parse(*src);
    if (t) m.tmpl = *t;
    else m.tmplError = t.status().message();  // raw / ids requests still work; chat requests report this
  }
#endif
  m.bos = m.man["special_tokens"]["bos_token"].asString();
  m.eos = m.man["special_tokens"]["eos_token"].asString();
  for (const auto& v : m.man["stop_ids"].array) m.stop.push_back(static_cast<int32_t>(v.asInt()));
  m.isStop.assign(m.tok->size() + 1, 0);
  for (int32_t id : m.stop)
    if (id >= 0 && static_cast<size_t>(id) < m.isStop.size()) m.isStop[static_cast<size_t>(id)] = 1;
  const json::Value& kv = m.man["kv"];
  m.layers = static_cast<int>(kv["layers"].asInt());
  m.kvWidth = static_cast<int>(kv["kv_heads"].asInt() * kv["head_dim"].asInt());
  m.vocab = m.man["vocab"].asInt();
  m.chunk = static_cast<int>(m.man["prefill_chunk"].asInt(2048));
  m.maxPos = static_cast<int>(m.man["max_positions"].asInt(131072));
  m.ctx = std::min(opts.ctxSize > 0 ? opts.ctxSize : 8192, m.maxPos);
  m.depth = std::clamp(opts.pipelineDepth, 0, 1);
  if (const char* f = std::getenv("LOKINFER_TEXT_FAULT"); f && std::string(f) == "pos+1") m.faultPosShift = 1;
  if (!gpu()) return Status::error("the text pipeline needs a GPU");
  auto pf = loadGraph(dir, m.man["graphs"]["prefill.gpu"], opts.settings);
  if (!pf) return Status::error("prefill graph: " + pf.status().message());
  m.prefill = *pf;
  if (!m.man["graphs"]["prefill_kv.gpu"].isNull()) {
    auto pk = loadGraph(dir, m.man["graphs"]["prefill_kv.gpu"], opts.settings);
    if (!pk) return Status::error("prefill_kv graph: " + pk.status().message());
    m.prefillKv = *pk;
  }
  auto dc = loadGraph(dir, m.man["graphs"]["decode.gpu"], opts.settings);
  if (!dc) return Status::error("decode graph: " + dc.status().message());
  m.decode = *dc;
  m.loadMs = (nowNs() - t0) / 1e6;
  auto model = std::shared_ptr<TextModel>(new TextModel(std::move(impl)));
  if (opts.warmup) {  // shaders, residency, clocks: one short untimed request through every path
    Session s(model);
    GenerateRequest r;
    r.raw = true;
    r.text = "Hello";
    r.maxOutputTokens = 4;
    r.ignoreEos = true;
    auto res = s.generate(r);
    if (!res) return Status::error("warm-up: " + res.status().message());
  }
  return model;
}

#ifdef LK_TEXT_HAVE_CHAT_TEMPLATE
Expected<std::string> TextModel::render(const json::Value& messages, const json::Value& kwargs,
                                        bool addGenerationPrompt) const {
  if (!impl_->tmpl)
    return Status::error(impl_->tmplError.empty() ? "this model folder has no chat template (use raw mode)"
                                                  : "chat template: " + impl_->tmplError);
  TemplateOptions o;
  o.addGenerationPrompt = addGenerationPrompt;
  o.kwargs = kwargs;
  o.bosToken = impl_->bos;
  o.eosToken = impl_->eos;
  return impl_->tmpl->renderText(messages, o);
}

Expected<std::vector<int32_t>> TextModel::renderIds(const json::Value& messages, const json::Value& kwargs,
                                                    bool addGenerationPrompt, bool allowSpecialInUser) const {
  if (!impl_->tmpl)
    return Status::error(impl_->tmplError.empty() ? "this model folder has no chat template (use raw mode)"
                                                  : "chat template: " + impl_->tmplError);
  TemplateOptions o;
  o.addGenerationPrompt = addGenerationPrompt;
  o.kwargs = kwargs;
  o.bosToken = impl_->bos;
  o.eosToken = impl_->eos;
  auto segs = impl_->tmpl->render(messages, o);
  if (!segs) return segs.status();
  // Template text: special tokens parsed; user text: plain text unless allowed (details doc "Special-token injection
  // policy"). Encoding per segment equals encoding the whole text when no added token spans a segment boundary
  // (verified on 81-message conversations, details doc "Segment cache for chat").
  std::vector<int32_t> ids;
  std::string run;  // adjacent template segments are encoded together (a BPE piece may span them)
  bool runUser = false;
  auto flush = [&]() {
    if (run.empty()) return;
    if (!runUser || allowSpecialInUser) impl_->tok->encodeAppend(run, true, ids);
    else impl_->tok->encodeUserTextAppend(run, ids);
    run.clear();
  };
  for (const auto& s : *segs) {
    if (!run.empty() && s.user != runUser) flush();
    runUser = s.user;
    run += s.text;
  }
  flush();
  return ids;
}

#else
Expected<std::string> TextModel::render(const json::Value&, const json::Value&, bool) const {
  return Status::error("chat templates are not built into this lokinfer (use raw mode)");
}
Expected<std::vector<int32_t>> TextModel::renderIds(const json::Value&, const json::Value&, bool, bool) const {
  return Status::error("chat templates are not built into this lokinfer (use raw mode)");
}
#endif

// ---------------------------------------------------------------------------------------------------------------------

struct Session::Impl {
  std::shared_ptr<TextModel> model;
  std::vector<int32_t> kvIds;
  std::shared_ptr<rt::Storage> kv, logits, ring;
  static constexpr int kRing = 4;
  std::shared_ptr<rt::Executable> pendingExec;
  uint64_t pendingTicket = 0;

  ~Impl() { drain(); }
  void drain() {
    if (pendingExec && pendingTicket) (void)pendingExec->wait(pendingTicket);
    pendingTicket = 0;
  }

  Status ensureBuffers() {
    const TextModel::Impl& m = model->impl();
    if (!kv) {
      // not zero-filled: kernels read only the first pos + T rows of each plane (details doc "Measured-memory
      // budgeting"); the pages become resident as they are written
      const size_t bytes = static_cast<size_t>(m.layers) * 2 * static_cast<size_t>(m.ctx) * m.kvWidth * 2;
      kv = rt::allocateStorage(bytes, gpu());
      if (!kv || !kv->mtlBuffer) return Status::error("out of GPU memory for the KV cache");
    }
    if (!logits) {
      logits = rt::allocateStorage(static_cast<size_t>(m.vocab) * 4, gpu());
      if (!logits || !logits->mtlBuffer) return Status::error("out of GPU memory for the logits row");
    }
    if (!ring) {
      ring = rt::allocateStorage(static_cast<size_t>(2 * kRing) * 8, gpu());
      if (!ring || !ring->mtlBuffer) return Status::error("out of GPU memory for the decode ring");
    }
    return Status::ok();
  }
  rt::TensorView kvView() const {
    const TextModel::Impl& m = model->impl();
    return storageView(kv, 0, DType::F16, {m.layers, 2, m.ctx, m.kvWidth});
  }
  rt::TensorView ringView(int slot) const { return storageView(ring, static_cast<size_t>(slot) * 8, DType::I64, {1}); }
};

Session::Session(std::shared_ptr<TextModel> model) : impl_(std::make_unique<Impl>()) { impl_->model = std::move(model); }
Session::~Session() = default;
void Session::reset() {
  impl_->drain();
  impl_->kvIds.clear();
}
const std::vector<int32_t>& Session::cachedIds() const { return impl_->kvIds; }

Expected<GenerateResult> Session::generate(const GenerateRequest& req) {
  Impl& s = *impl_;
  const TextModel::Impl& m = s.model->impl();
  GenerateResult res;
  GenerateStats& st = res.stats;
  st.t.submit = nowNs();
  s.drain();  // a step still running from the previous request writes the KV: finish it first
  LK_RETURN_IF_ERROR(s.ensureBuffers());

  // 1. prompt -> ids
  if (!req.promptIds.empty()) {
    st.t.rendered = nowNs();
    res.promptIds = req.promptIds;
  } else if (req.raw) {
    res.prompt = req.text;
    st.t.rendered = nowNs();
    res.promptIds = m.tok->encode(req.text, true);
  } else {
    auto text = s.model->render(req.messages, req.templateKwargs, req.addGenerationPrompt);
    if (!text) return text.status();
    res.prompt = std::move(*text);
    st.t.rendered = nowNs();
    auto ids = s.model->renderIds(req.messages, req.templateKwargs, req.addGenerationPrompt, req.allowSpecialInUser);
    if (!ids) return ids.status();
    res.promptIds = std::move(*ids);
  }
  const auto& prompt = res.promptIds;
  const int P = static_cast<int>(prompt.size());
  st.promptTokens = P;
  if (P == 0) return Status::error("empty prompt");
  if (P + 1 > m.ctx)
    return Status::error("the prompt has " + std::to_string(P) + " tokens; the context holds " + std::to_string(m.ctx) +
                         " (raise --ctx-size)");

  // 2. longest common prefix with the cache, capped at P - 1 (a forward needs at least one query row for logits)
  size_t lcp = 0;
  if (req.keepCache) {
    const size_t n = std::min(s.kvIds.size(), prompt.size() - 1);
    while (lcp < n && s.kvIds[lcp] == prompt[lcp]) ++lcp;
  }
  s.kvIds.resize(lcp);
  st.cachedTokens = static_cast<int>(lcp);
  st.prefilledTokens = P - static_cast<int>(lcp);
  st.t.tokenized = nowNs();

  // 3. chunked prefill of prompt[lcp:]; the last chunk's last-row logits pick token 0
  rt::TensorView kvv = s.kvView();
  rt::TensorView lv = storageView(s.logits, 0, DType::F32, {1, m.vocab});
  std::vector<int64_t> ids64(prompt.begin(), prompt.end());
  std::vector<rt::OwnedTensor> out;
  for (int b = static_cast<int>(lcp); b < P; b += m.chunk) {
    if (req.cancel && req.cancel->load()) {
      res.finish = Finish::Interrupt;
      st.t.done = nowNs();
      return res;
    }
    const int e = std::min(P, b + m.chunk);
    int64_t pos = b + m.faultPosShift;
    const std::array<rt::TensorView, 3> in{view(ids64.data() + b, DType::I64, {e - b}),
                                           view(&pos, DType::I64, {1}), kvv};
    out.clear();
    if (e < P && m.prefillKv)  // a non-final chunk: KV writes only (no LM head, no logits copy)
      LK_RETURN_IF_ERROR(m.prefillKv->run(in, out));
    else
      LK_RETURN_IF_ERROR(m.prefill->run(in, out, std::span<const rt::TensorView>(&lv, 1)));
    s.kvIds.insert(s.kvIds.end(), prompt.begin() + b, prompt.begin() + e);
    ++st.prefillChunks;
  }
  st.t.prefillDone = nowNs();
  if (req.topLogprobs > 0) {  // the prefill's last-row logits: log-softmax over the full row, top k
    const auto* lg = static_cast<const float*>(s.logits->data);
    double mx = -1e300;
    for (int64_t i = 0; i < m.vocab; ++i) mx = std::max(mx, static_cast<double>(lg[i]));
    double z = 0;
    for (int64_t i = 0; i < m.vocab; ++i) z += std::exp(static_cast<double>(lg[i]) - mx);
    res.logsumexp = mx + std::log(z);
    std::vector<int32_t> idx(static_cast<size_t>(m.vocab));
    for (int64_t i = 0; i < m.vocab; ++i) idx[static_cast<size_t>(i)] = static_cast<int32_t>(i);
    const size_t k = std::min<size_t>(static_cast<size_t>(req.topLogprobs), idx.size());
    std::partial_sort(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(k), idx.end(),
                      [&](int32_t a, int32_t b) { return lg[a] != lg[b] ? lg[a] > lg[b] : a < b; });
    for (size_t i = 0; i < k; ++i)
      res.topLogprobs.emplace_back(idx[i], static_cast<float>(lg[idx[i]] - res.logsumexp));
  }
  SamplingParams sp = req.sampling;
  sp.noPenalty.insert(sp.noPenalty.end(), m.stop.begin(), m.stop.end());  // a penalized stop id can make a model unable to stop
  const bool sampled = sp.needsLogits();
  std::vector<int32_t> history;  // what the penalties look at (prompt + output), only kept when they are on
  if (sampled) history = prompt;
  int32_t tok0;
  if (sampled) {
    tok0 = sampleToken(static_cast<const float*>(s.logits->data), m.vocab, sp, P, history);
    if (tok0 < 0) return Status::error("sampling: every token is banned");
  } else {
    float mxv;
    vDSP_Length mi = 0;
    vDSP_maxvi(static_cast<const float*>(s.logits->data), 1, &mxv, &mi, static_cast<vDSP_Length>(m.vocab));
    tok0 = static_cast<int32_t>(mi);
  }
  st.t.firstToken = nowNs();

  // 4. decode: commit(token) = append, stop check, detokenize, emit
  StreamDecoder stream(m.tok, true);
  StopMatcher stops(req.stopStrings);
  const int maxOut = req.maxOutputTokens < 0 ? INT32_MAX : req.maxOutputTokens;
  auto emit = [&](std::string_view d) {
    if (d.empty()) return;
    const uint64_t now = nowNs();
    if (!st.t.firstEmit) st.t.firstEmit = now;
    st.t.lastEmit = now;
    res.text.append(d);
    if (req.onDelta) req.onDelta(d);
  };
  // returns true when the request is finished after committing `tok`
  auto commit = [&](int32_t tok) -> bool {
    res.outputIds.push_back(tok);
    st.outputTokens = static_cast<int>(res.outputIds.size());
    const bool stop = !req.ignoreEos && tok >= 0 && static_cast<size_t>(tok) < m.isStop.size() && m.isStop[tok];
    if (stop) {
      res.finish = Finish::Eos;
      res.stopId = tok;
      return true;
    }
    emit(stops.feed(stream.push(tok)));
    if (stops.done()) {
      res.finish = Finish::Stop;
      res.stopString = stops.matched();
      return true;
    }
    if (sampled) history.push_back(tok);
    if (st.outputTokens >= maxOut) {
      res.finish = Finish::Length;
      return true;
    }
    if (P + st.outputTokens > m.ctx) {  // the next step would write at position P + n - 1 >= capacity
      res.finish = Finish::Context;
      return true;
    }
    if (req.cancel && req.cancel->load()) {
      res.finish = Finish::Interrupt;
      return true;
    }
    return false;
  };

  if (sampled) {
    // synchronous logits path: each step runs the prefill graph on one token and samples on the CPU (the GPU sampler
    // tail is an L7 item); kvIds follows each fed token
    int32_t tok = tok0;
    for (bool finished = commit(tok); !finished; finished = commit(tok)) {
      int64_t id64 = tok, pos = P + st.outputTokens - 1;
      const std::array<rt::TensorView, 3> in{view(&id64, DType::I64, {1}), view(&pos, DType::I64, {1}), kvv};
      out.clear();
      LK_RETURN_IF_ERROR(m.prefill->run(in, out, std::span<const rt::TensorView>(&lv, 1)));
      s.kvIds.push_back(tok);
      ++st.sampledSteps;
      tok = sampleToken(static_cast<const float*>(s.logits->data), m.vocab, sp, pos + 1, history);
      if (tok < 0) return Status::error("sampling: every token is banned");
    }
  } else if (!commit(tok0)) {
    auto* toks = static_cast<int64_t*>(s.ring->data);
    auto* poss = toks + Impl::kRing;
    toks[0] = tok0;
    std::array<uint64_t, Impl::kRing> tick{};
    // step i feeds token i - 1 (at position P + i - 1) and produces token i
    const auto mayLaunch = [&](int i) { return i < maxOut && P + i - 1 < m.ctx; };  // writes P + i - 1, makes token i
    const auto enqueue = [&](int i) -> Status {
      poss[i % Impl::kRing] = P + i - 1;
      const std::array<rt::TensorView, 3> in{s.ringView((i - 1) % Impl::kRing), s.ringView(Impl::kRing + i % Impl::kRing),
                                             kvv};
      const std::array<rt::TensorView, 1> outs{s.ringView(i % Impl::kRing)};
      auto tk = m.decode->runAsync(in, outs);
      if (!tk) return tk.status();
      tick[i % Impl::kRing] = *tk;  // (the token it feeds is recorded in kvIds after the loop: with a step in flight,
      return Status::ok();          // its ring slot is not written yet when the next step is launched)
    };
    int next = 1;  // the next step to launch
    LK_RETURN_IF_ERROR(enqueue(next++));
    for (int i = 1;; ++i) {
      // one step in flight beyond the token being committed: launch step i + 1 before reading token i
      if (m.depth >= 1 && next == i + 1 && mayLaunch(i + 1)) {
        LK_RETURN_IF_ERROR(enqueue(next++));
        ++st.pipelinedSteps;
      }
      auto w = m.decode->wait(tick[i % Impl::kRing]);
      if (!w.isOk()) {
        s.drain();
        return w;
      }
      if (commit(static_cast<int32_t>(toks[i % Impl::kRing]))) break;
      if (next == i + 1) {
        LK_RETURN_IF_ERROR(enqueue(next++));
        ++st.syncSteps;
      }
    }
    // steps 1 .. next - 1 ran (or run): step j fed token j - 1 at position P + j - 1, so the cache holds those tokens
    s.kvIds.insert(s.kvIds.end(), res.outputIds.begin(), res.outputIds.begin() + (next - 1));
    if (next - 1 > st.outputTokens - 1) {  // a launched step whose token is discarded (it still wrote K/V: keep it)
      s.pendingExec = m.decode;
      s.pendingTicket = tick[(next - 1) % Impl::kRing];
    }
  }
  // end of stream: chat policy drops an incomplete trailing character; parity tests use decode() on the ids
  emit(stops.feed(stream.flush(false)));
  if (res.finish != Finish::Stop) emit(stops.finish());
  if (!st.t.lastEmit) st.t.lastEmit = st.t.firstEmit;
  st.t.done = nowNs();
  return res;
}

}  // namespace lk::text
