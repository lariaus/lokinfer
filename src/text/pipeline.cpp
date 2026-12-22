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
#include <optional>
#include <sstream>

#include "../runtime/gpu_internal.h"
#include "lokinfer/ir/binary.h"
#include "lokinfer/runtime/runtime.h"
#include "lokinfer/text/jinja.h"
#include "lokinfer/text/postprocess.h"
#include "lokinfer/text/reasoning.h"
#include "lokinfer/text/stop.h"
#include "runners/moe_stream.h"

namespace lk::text {

size_t ringReusablePrefix(size_t lcp, size_t live, const std::vector<KvRing>& rings) {
  for (const KvRing& g : rings)
    if (g.rows > 0 && std::max<int64_t>(0, static_cast<int64_t>(lcp) - g.window + 1) < static_cast<int64_t>(live) - g.rows)
      return 0;
  return lcp;
}

size_t stateReusablePrefix(size_t lcp, size_t live, size_t snap) {
  if (lcp == live) return lcp;
  return snap > 0 && snap <= lcp ? snap : 0;
}

size_t stateSnapshotPoint(const std::vector<int32_t>& ids, const std::vector<int32_t>& marker, size_t lo, size_t hi) {
  const size_t n = marker.size();
  if (n == 0 || hi > ids.size()) return 0;
  for (size_t end = hi; end >= n && end > lo; --end)
    if (std::equal(marker.begin(), marker.end(), ids.begin() + static_cast<std::ptrdiff_t>(end - n))) return end;
  return 0;
}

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
  // a constant is a blob file of the folder ("blobs/<sha256>") or a byte range of another file ({"file", "offset",
  // "size"}: the fold's own weight files, absolute or relative to the folder; no second copy of the weights)
  std::vector<ConstantRange> consts;
  for (const auto& c : g["constants"].array) {
    if (c.isString()) {
      consts.push_back({dir + "/" + c.asString()});
      continue;
    }
    const std::string& f = c["file"].asString();
    if (f.empty()) return Status::error("graph constant: a blob path or {file, offset, size} is expected");
    consts.push_back({f[0] == '/' ? f : dir + "/" + f, static_cast<uint64_t>(c["offset"].asInt()),
                      static_cast<uint64_t>(c["size"].asInt())});
  }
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

// Content key of a media item (prefix reuse + encoder cache): 64-bit multiply-rotate over the words, plus the format.
uint64_t mediaKey(const void* data, size_t bytes, uint64_t seed) {
  uint64_t h = 0x243F6A8885A308D3ULL ^ seed ^ (bytes * 0x9E3779B97F4A7C15ULL);
  const auto* p = static_cast<const unsigned char*>(data);
  size_t i = 0;
  for (; i + 8 <= bytes; i += 8) {
    uint64_t w;
    std::memcpy(&w, p + i, 8);
    h = ((h ^ w) * 0x9E3779B97F4A7C15ULL);
    h ^= h >> 29;
  }
  for (; i < bytes; ++i) h = (h ^ p[i]) * 0x100000001B3ULL;
  return h ? h : 1;  // 0 means "text"
}

bool graphTakesMedia(const json::Value& g) {
  for (const auto& v : g["inputs"].array)
    if (v.asString() == "media") return true;
  return false;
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
  // manifest "runner": {"kind": "moe_stream"} (MN5 L3.8): the forward pass is a host-driven chain of graph entries with
  // experts streamed from the SSD (src/text/runners/moe_stream.h); no prefill / decode graph roles. Every step takes the
  // synchronous logits path (prefill chunks and decode steps call runner->forward).
  std::shared_ptr<MoeStreamRunner> runner;
  // optional (lokinfer-server S5.4): decodeB[n] = the "decode_b<n>" graph, the token-io decode step of n sessions as
  // one forward (Generation::stepBatch); empty / null below 2
  std::vector<std::shared_ptr<rt::Executable>> decodeB;
  std::shared_ptr<rt::Executable> prefillKv;  // optional: non-final prefill chunks without the LM head
  // optional (S10, 2026-12-10): the final prefill chunk of a greedy request without logprobs, token 0 (i64[1]) out of
  // the GPU instead of the logits row (the certified fused head; 8 bytes back instead of vocab x 4)
  std::shared_ptr<rt::Executable> prefillTok;
  std::vector<int32_t> stop;
  std::vector<uint8_t> isStop;  // by id
  // KV groups, one graph input each, in order (manifest "kv_groups"; the older "kv" object = one linear group):
  // f16[layers, 2, rows, width]; rows 0 = the context (linear), else a ring of `rows` rows whose layers attend over the
  // last `window` positions (sequence position p at row p % rows)
  // "kind": "state" = a recurrent state (lokinfer/text/pipeline.h stateReusablePrefix): any dtype / shape, not per
  // position
  struct KvGroup {
    int layers = 0, width = 0, rows = 0, window = 0;
    bool state = false;
    bool positional = false;  // a state group whose rows are per position: not snapshotted (overwritten on reuse)
    DType dtype = DType::F16;
    std::vector<int64_t> shape;  // the graph input's shape
    size_t bytes(int ctx) const {
      size_t n = dtype == DType::F32 ? 4 : 2;
      for (int64_t d : shape) n *= static_cast<size_t>(d > 0 ? d : ctx);  // -1 = the context ("ctx" rows)
      return n;
    }
  };
  std::vector<KvGroup> kv;
  bool hasState = false;
  std::vector<int32_t> snapMarker;  // manifest "state_snapshot.after" (stateSnapshotPoint)
  int chunk = 2048, ctx = 8192, maxPos = 131072, depth = 1;
  int64_t vocab = 0;
  std::string bos, eos, tmplError;
  // Audio input (manifest inputs.audio + inputs.audio_encoder; docs/impl-notes/qwen3-asr-e2e-plan.md "S3 design").
  struct Audio {
    audio::AudioSpec spec;
    std::shared_ptr<const audio::MelExtractor> mel;
    std::shared_ptr<rt::Executable> encoder;  // features f32[chunks, n_mels, pad_frames] + N i64[1] -> rows f16[N, dim]
    int32_t placeholder = -1;                 // the id the chat template emits once per audio item
    int dim = 0;
  };
  std::unique_ptr<Audio> audio;
  bool prefillMedia = false, prefillKvMedia = false, prefillTokMedia = false;  // inputs (ids, media rows, pos, kv)
  std::shared_ptr<rt::Storage> dummyRow;              // the 1-row media input of chunks without placeholders
  ReasoningFormat reasoning;  // manifest "reasoning" (lokinfer/text/reasoning.h); invalid = no split
  std::string postProcess;  // manifest "post_process" (lokinfer/text/postprocess.h); "" = none
  int mediaDim = 0;                                   // its width (the storage may be rounded up)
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
int TextModel::maxDecodeBatch() const {
  for (size_t n = impl_->decodeB.size(); n-- > 2;)
    if (impl_->decodeB[n]) return static_cast<int>(n);
  return 1;
}
double TextModel::loadMs() const { return impl_->loadMs; }
std::string TextModel::runnerStatsJson(bool reset) const {
  if (!impl_->runner) return "{}";
  MoeStreamStats& s = impl_->runner->stats();
  char buf[2048];
  std::snprintf(buf, sizeof buf,
                "{\"hits\": %lld, \"misses\": %lld, \"host_hits\": %lld, \"ssd_loads\": %lld, \"host_loads\": %lld, "
                "\"pf_reads\": %lld, \"pf_used\": %lld, \"pf_wasted\": %lld, \"forwards\": %lld, \"graph_calls\": %lld, "
                "\"wait_ms\": %.3f, \"cache_ms\": %.3f, \"graph_ms\": %.3f, \"prefill_wait_ms\": %.3f, "
                "\"prefill_graph_ms\": %.3f, \"prefill_ms\": %.3f, \"prefill_ssd_loads\": %lld, \"prefill_host_loads\": %lld, "
                "\"pf_skipped\": %lld, \"pf_cancelled\": %lld, \"gpu_slots\": %lld, \"host_slots\": %lld, \"pressure_events\": %lld, \"helped\": %lld, \"helped_ms\": %.1f, \"demotions\": %lld, \"wait_kind_ms\": [%.1f, %.1f, %.1f, %.1f], \"wait_kind_n\": [%lld, %lld, %lld, %lld], \"wait_queued_ms\": %.1f}",
                (long long)s.hits, (long long)s.misses, (long long)s.hostHits, (long long)s.ssdLoads,
                (long long)s.hostLoads, (long long)s.pfReads, (long long)s.pfUsed, (long long)s.pfWasted,
                (long long)s.forwards, (long long)s.graphCalls, s.waitNs / 1e6, s.beginNs / 1e6, s.graphNs / 1e6,
                s.prefillWaitNs / 1e6, s.prefillGraphNs / 1e6, s.prefillNs / 1e6, (long long)s.prefillSsdLoads,
                (long long)s.prefillHostLoads, (long long)s.pfSkipped, (long long)s.pfCancelled,
                (long long)s.gpuSlots, (long long)s.hostSlots, (long long)s.pressureEvents, (long long)s.helped, s.helpedNs / 1e6, (long long)s.demotions, s.waitKindNs[0] / 1e6, s.waitKindNs[1] / 1e6,
                s.waitKindNs[2] / 1e6, s.waitKindNs[3] / 1e6, (long long)s.waitKindN[0], (long long)s.waitKindN[1],
                (long long)s.waitKindN[2], (long long)s.waitKindN[3], s.waitQueuedNs / 1e6);
  if (reset) {
    const int64_t g = s.gpuSlots, h = s.hostSlots;
    s = MoeStreamStats{};
    s.gpuSlots = g;
    s.hostSlots = h;
  }
  return buf;
}
const audio::AudioSpec* TextModel::audioSpec() const { return impl_->audio ? &impl_->audio->spec : nullptr; }
Expected<int> TextModel::audioTokens(size_t samples16k) const {
  if (!impl_->audio) return Status::error("this model takes no audio input");
  return audio::audioTokens(impl_->audio->spec.tokens, impl_->audio->mel->frameCount(samples16k));
}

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
  // manifest "runtime_settings": the folder's runtime defaults (e.g. MN5's gpu.detach_min_mb); the caller's settings
  // and an explicit environment variable win
  std::map<std::string, std::string> settings = opts.settings;
  for (const std::string* k : m.man["runtime_settings"].keys()) {
    if (settings.count(*k)) continue;
    if (*k == "gpu.detach_min_mb" && std::getenv("LOKINFER_GPU_DETACH_MIN_MB")) continue;
    const json::Value& v = m.man["runtime_settings"][*k];
    settings[*k] = v.isString() ? v.string : json::dump(v, -1);
  }
  m.bos = m.man["special_tokens"]["bos_token"].asString();
  m.eos = m.man["special_tokens"]["eos_token"].asString();
  for (const auto& v : m.man["stop_ids"].array) m.stop.push_back(static_cast<int32_t>(v.asInt()));
  m.isStop.assign(m.tok->size() + 1, 0);
  for (int32_t id : m.stop)
    if (id >= 0 && static_cast<size_t>(id) < m.isStop.size()) m.isStop[static_cast<size_t>(id)] = 1;
  const json::Value& kv = m.man["kv"];
  if (m.man["kv_groups"].isArray()) {
    for (const auto& g : m.man["kv_groups"].array) {
      Impl::KvGroup k;
      if (g["kind"].asString() == "state") {
        k.state = m.hasState = true;
        k.positional = g["positional"].kind == json::Value::Kind::Bool && g["positional"].boolean;
        const std::string& dt = g["dtype"].asString();
        if (dt != "f32" && dt != "f16") return Status::error(dir + ": manifest kv_groups: a state group needs dtype f16 or f32");
        k.dtype = dt == "f32" ? DType::F32 : DType::F16;
        for (const auto& d : g["shape"].array) k.shape.push_back(d.asInt());
        if (k.shape.empty() || std::any_of(k.shape.begin(), k.shape.end(), [](int64_t d) { return d <= 0; }))
          return Status::error(dir + ": manifest kv_groups: a state group needs a shape of positive sizes");
        m.kv.push_back(std::move(k));
        continue;
      }
      k.layers = static_cast<int>(g["layers"].asInt());
      k.width = static_cast<int>(g["width"].asInt());
      k.rows = g["rows"].isNumber() ? static_cast<int>(g["rows"].asInt()) : 0;  // "ctx" = linear
      k.window = static_cast<int>(g["window"].asInt(0));
      if (k.layers <= 0 || k.width <= 0 || k.rows < 0 || (k.rows > 0 && k.window <= 0))
        return Status::error(dir + ": manifest kv_groups: layers, width > 0; a ring (rows > 0) needs a window");
      k.shape = {k.layers, 2, k.rows ? k.rows : -1, k.width};
      m.kv.push_back(std::move(k));
    }
  } else {
    Impl::KvGroup k;
    k.layers = static_cast<int>(kv["layers"].asInt());
    k.width = static_cast<int>(kv["kv_heads"].asInt() * kv["head_dim"].asInt());
    k.shape = {k.layers, 2, -1, k.width};
    m.kv.push_back(std::move(k));
  }
  for (const auto& v : m.man["state_snapshot"]["after"].array) m.snapMarker.push_back(static_cast<int32_t>(v.asInt()));
  m.vocab = m.man["vocab"].asInt();
  m.chunk = static_cast<int>(m.man["prefill_chunk"].asInt(2048));
  m.maxPos = static_cast<int>(m.man["max_positions"].asInt(131072));
  m.ctx = std::min(opts.ctxSize > 0 ? opts.ctxSize : 8192, m.maxPos);
  m.depth = std::clamp(opts.pipelineDepth, 0, 1);
  if (const char* f = std::getenv("LOKINFER_TEXT_FAULT"); f && std::string(f) == "pos+1") m.faultPosShift = 1;
  if (!gpu()) return Status::error("the text pipeline needs a GPU");
  if (const json::Value& rn = m.man["runner"]; rn.isObject()) {
    if (rn["kind"].asString() != "moe_stream")
      return Status::error(dir + ": unknown runner kind '" + rn["kind"].asString() + "'");
    auto g = loadGraph(dir, m.man["graphs"][rn["graph"].asString()], settings);
    if (!g) return Status::error("runner graph: " + g.status().message());
    auto r = MoeStreamRunner::create(rn, *g, m.man["state"], gpu());
    if (!r) return Status::error(dir + ": " + r.status().message());
    m.runner = std::shared_ptr<MoeStreamRunner>(r.take());
    // the state tensors are built for the export's capacity (positional KV rows); one call per prompt (the runner
    // chunks it layer-major itself)
    m.ctx = static_cast<int>(m.man["capacity"].asInt(m.ctx));
    m.chunk = m.ctx;
    auto rf = ReasoningFormat::fromJson(m.man["reasoning"], *m.tok);
    if (!rf) return Status::error(dir + ": " + rf.status().message());
    m.reasoning = *rf;
  }
  if (!m.runner) {  // graph roles
  auto pf = loadGraph(dir, m.man["graphs"]["prefill.gpu"], settings);
  if (!pf) return Status::error("prefill graph: " + pf.status().message());
  m.prefill = *pf;
  if (!m.man["graphs"]["prefill_kv.gpu"].isNull()) {
    auto pk = loadGraph(dir, m.man["graphs"]["prefill_kv.gpu"], settings);
    if (!pk) return Status::error("prefill_kv graph: " + pk.status().message());
    m.prefillKv = *pk;
  }
  if (!m.man["graphs"]["prefill_tok.gpu"].isNull() && !std::getenv("LOKINFER_NO_PREFILL_TOK")) {
    auto pt = loadGraph(dir, m.man["graphs"]["prefill_tok.gpu"], settings);
    if (!pt) return Status::error("prefill_tok graph: " + pt.status().message());
    m.prefillTok = *pt;
  }
  {
    auto rf = ReasoningFormat::fromJson(m.man["reasoning"], *m.tok);
    if (!rf) return Status::error(dir + ": " + rf.status().message());
    m.reasoning = *rf;
  }
  m.postProcess = m.man["post_process"].asString();
  if (!m.postProcess.empty())
    if (auto t = text::postProcess(m.postProcess, "", ""); !t) return Status::error(dir + ": " + t.status().message());
  m.prefillMedia = graphTakesMedia(m.man["graphs"]["prefill.gpu"]);
  m.prefillKvMedia = m.prefillKv && graphTakesMedia(m.man["graphs"]["prefill_kv.gpu"]);
  m.prefillTokMedia = m.prefillTok && graphTakesMedia(m.man["graphs"]["prefill_tok.gpu"]);
  if (!m.man["inputs"]["audio"].isNull()) {
    auto spec = audio::AudioSpec::fromJson(m.man["inputs"]["audio"]);
    if (!spec) return Status::error(dir + ": " + spec.status().message());
    const json::Value& ae = m.man["inputs"]["audio_encoder"];
    if (ae.isNull() || !m.prefillMedia)
      return Status::error(dir + ": inputs.audio needs inputs.audio_encoder and a prefill graph with a media input");
    m.audio = std::make_unique<Impl::Audio>();
    m.audio->spec = *spec;
    m.audio->mel = std::make_shared<const audio::MelExtractor>(spec->mel);
    m.audio->placeholder = static_cast<int32_t>(ae["placeholder_id"].asInt(-1));
    m.audio->dim = static_cast<int>(ae["rows_dim"].asInt(0));
    if (m.audio->placeholder < 0 || m.audio->dim <= 0)
      return Status::error(dir + ": inputs.audio_encoder needs placeholder_id and rows_dim");
    auto enc = loadGraph(dir, m.man["graphs"][ae["graph"].isString() ? ae["graph"].asString() : std::string("encoder.gpu")], settings);
    if (!enc) return Status::error("audio encoder graph: " + enc.status().message());
    m.audio->encoder = *enc;
  }
  if (m.prefillMedia) {
    const int dim = m.audio ? m.audio->dim : static_cast<int>(m.man["inputs"]["audio_encoder"]["rows_dim"].asInt(0));
    if (dim <= 0) return Status::error(dir + ": a prefill graph with a media input needs inputs.audio_encoder.rows_dim");
    m.dummyRow = rt::allocateStorage(static_cast<size_t>(dim) * 2, gpu());
    if (!m.dummyRow || !m.dummyRow->mtlBuffer) return Status::error("out of GPU memory for the media dummy row");
    std::memset(m.dummyRow->data, 0, static_cast<size_t>(dim) * 2);
    m.mediaDim = dim;
  }
  auto dc = loadGraph(dir, m.man["graphs"]["decode.gpu"], settings);
  if (!dc) return Status::error("decode graph: " + dc.status().message());
  m.decode = *dc;
  for (int nb = 2; nb <= 8; ++nb) {
    const json::Value& g = m.man["graphs"]["decode_b" + std::to_string(nb) + ".gpu"];
    if (!g.isObject()) continue;
    if (m.hasState) return Status::error("decode_b" + std::to_string(nb) + ": no state KV groups");
    auto e = loadGraph(dir, g, settings);
    if (!e) return Status::error("decode_b" + std::to_string(nb) + " graph: " + e.status().message());
    if (m.decodeB.size() <= static_cast<size_t>(nb)) m.decodeB.resize(static_cast<size_t>(nb) + 1);
    m.decodeB[static_cast<size_t>(nb)] = *e;
  }
  }  // not a runner model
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
  return encodeTemplateSegments(*impl_->tok, *segs, allowSpecialInUser);
}

std::vector<int32_t> encodeTemplateSegments(const Tokenizer& tok, const std::vector<TemplateSegment>& segs,
                                            bool allowSpecialInUser) {
  // Template text: special tokens parsed; user text: plain text unless allowed (details doc "Special-token injection
  // policy"). Only user text that holds a special-token string needs its own encoding (sanitized); any other user
  // text joins the template text around it, so a BPE piece may span the boundary as in HF's whole-text encode
  // (Q38E.7: a tool description "...city." followed by the template's '",' is one piece '.",').
  std::vector<int32_t> ids;
  std::string run;  // adjacent segments encoded together
  bool runUser = false;  // the run is sanitized user text
  auto flush = [&]() {
    if (run.empty()) return;
    if (!runUser) tok.encodeAppend(run, true, ids);
    else tok.encodeUserTextAppend(run, ids);
    run.clear();
  };
  for (const auto& s : segs) {
    const bool sanitize = s.user && !allowSpecialInUser && tok.containsSpecialText(s.text);
    if (!run.empty() && sanitize != runUser) flush();
    runUser = sanitize;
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
  std::vector<uint64_t> kvKeys;  // media key per cached position (0 / absent = text): prefix reuse compares both
  std::vector<std::shared_ptr<rt::Storage>> kv;  // one per KV group
  // the state groups at position snapPos (stateSnapshotPoint), the ids they hold (snapPos 0 = none); null for KV groups
  std::vector<std::shared_ptr<rt::Storage>> snap;
  std::vector<int32_t> snapIds;
  std::shared_ptr<rt::Storage> logits, ring;
  // encoder outputs of recent media items by content key (a repeated clip / the next real-time update skips the encoder)
  // (LRU, most recent last; S8: a real-time stream hits every finished window at every update, so it is bounded by
  // bytes, not by a count of items)
  std::vector<std::pair<uint64_t, rt::OwnedTensor>> encCache;
  static constexpr size_t kEncCacheBytes = size_t{256} << 20;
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
    if (kv.empty()) {
      // not zero-filled: kernels read only the first pos + T rows of each plane (details doc "Measured-memory
      // budgeting"); the pages become resident as they are written
      // (state groups: the graphs reset them at position 0)
      for (const auto& g : m.kv) {
        auto st = rt::allocateStorage(g.bytes(m.ctx), gpu());
        if (!st || !st->mtlBuffer) return Status::error("out of GPU memory for the KV cache");
        kv.push_back(std::move(st));
        std::shared_ptr<rt::Storage> sn;
        if (g.state && !g.positional && !m.snapMarker.empty()) {
          sn = rt::allocateStorage(g.bytes(m.ctx), gpu());
          if (!sn || !sn->mtlBuffer) return Status::error("out of GPU memory for the state snapshot");
        }
        snap.push_back(std::move(sn));
      }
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
  std::vector<rt::TensorView> kvViews() const {
    const TextModel::Impl& m = model->impl();
    std::vector<rt::TensorView> v;
    for (size_t i = 0; i < m.kv.size(); ++i) {
      std::vector<int64_t> shape = m.kv[i].shape;
      for (int64_t& d : shape) d = d > 0 ? d : m.ctx;
      v.push_back(storageView(kv[i], 0, m.kv[i].dtype, std::move(shape)));
    }
    return v;
  }
  // copy the state groups into / out of the snapshot (shared memory, after the graphs finished: host copies)
  void copyState(bool save) {
    const TextModel::Impl& m = model->impl();
    for (size_t i = 0; i < m.kv.size(); ++i)
      if (snap[i]) {
        const size_t b = m.kv[i].bytes(m.ctx);
        save ? std::memcpy(snap[i]->data, kv[i]->data, b) : std::memcpy(kv[i]->data, snap[i]->data, b);
      }
  }
  rt::TensorView ringView(int slot) const { return storageView(ring, static_cast<size_t>(slot) * 8, DType::I64, {1}); }
};

Session::Session(std::shared_ptr<TextModel> model) : impl_(std::make_unique<Impl>()) { impl_->model = std::move(model); }
Session::~Session() = default;
void Session::reset() {
  impl_->drain();
  impl_->kvIds.clear();
  impl_->kvKeys.clear();
  impl_->snapIds.clear();
}
const std::vector<int32_t>& Session::cachedIds() const { return impl_->kvIds; }

size_t Session::copyPrefixFrom(const Session& src, size_t n) {
  Impl& s = *impl_;
  const Impl& o = *src.impl_;
  if (&s == &o || s.model != o.model) return 0;
  const TextModel::Impl& m = s.model->impl();
  if (m.hasState) return 0;
  std::vector<KvRing> rings;
  for (const auto& g : m.kv) {
    if (g.state) return 0;
    rings.push_back({g.rows, g.window});
  }
  n = std::min(n, o.kvIds.size());
  for (size_t i = 0; i < n && i < o.kvKeys.size(); ++i)
    if (o.kvKeys[i] != 0) {  // media positions: not copied (their keys would have to follow)
      n = i;
      break;
    }
  // a ring group must still hold what continuing at n reads (the in-place reuse rule on the source's cache)
  n = ringReusablePrefix(n, o.kvIds.size(), rings);
  if (n == 0 || o.kv.size() != m.kv.size()) return 0;
  s.drain();  // a discarded step of this session's last request may still write its rows
  if (!s.ensureBuffers().isOk()) return 0;
  // [layers, 2, rows, width] per group (rows = ctx when linear): 2 x layers planes; linear: rows [0, n) of each; ring:
  // positions max(0, n - rows) .. n - 1 at row p % rows (at most two runs), what the source holds of them (checked)
  for (size_t gi = 0; gi < m.kv.size(); ++gi) {
    const auto& g = m.kv[gi];
    const size_t rows = g.rows > 0 ? static_cast<size_t>(g.rows) : static_cast<size_t>(m.ctx);
    const size_t es = g.dtype == DType::F32 ? 4 : 2, row = static_cast<size_t>(g.width) * es, plane = rows * row;
    const size_t lo = n > rows ? n - rows : 0;
    auto* d = static_cast<char*>(s.kv[gi]->data);
    const auto* f = static_cast<const char*>(o.kv[gi]->data);
    for (size_t p = 0; p < static_cast<size_t>(2 * g.layers); ++p) {
      for (size_t q = lo; q < n;) {  // a run of positions q .. e - 1 on consecutive rows
        const size_t r = q % rows, e = std::min(n, q + (rows - r));
        std::memcpy(d + p * plane + r * row, f + p * plane + r * row, (e - q) * row);
        q = e;
      }
    }
  }
  s.kvIds.assign(o.kvIds.begin(), o.kvIds.begin() + static_cast<std::ptrdiff_t>(n));
  s.kvKeys.clear();
  s.snapIds.clear();
  return n;
}

size_t Session::reusablePrefix(const std::vector<int32_t>& prompt) const {
  // the same rules as generate() step 2, for a text prompt (no media keys)
  const Impl& s = *impl_;
  const TextModel::Impl& m = s.model->impl();
  if (prompt.empty()) return 0;
  const size_t n = std::min(s.kvIds.size(), prompt.size() - 1);
  size_t lcp = 0;
  while (lcp < n && s.kvIds[lcp] == prompt[lcp] && (lcp >= s.kvKeys.size() || s.kvKeys[lcp] == 0)) ++lcp;
  std::vector<KvRing> rings;
  for (const auto& g : m.kv)
    if (!g.state) rings.push_back({g.rows, g.window});
  lcp = ringReusablePrefix(lcp, s.kvIds.size(), rings);
  if (m.hasState) {
    const size_t sp = s.snapIds.size();
    const bool snapOk = sp > 0 && sp <= lcp && std::equal(s.snapIds.begin(), s.snapIds.end(), prompt.begin());
    lcp = stateReusablePrefix(lcp, s.kvIds.size(), snapOk ? sp : 0);
  }
  return lcp;
}

// A request in progress (S5): the former body of Session::generate split at its natural yield points (after each
// prefill chunk, after each committed token) so a server can interleave several sessions on one thread. Every step
// runs the same code as the one-shot loop did, in the same order: Session::generate (begin + step until done) is
// unchanged for every caller (goldens, CLI, E2E worker).
struct Generation::Impl {
  Session::Impl& s;
  const TextModel::Impl& m;
  GenerateRequest req;
  GenerateResult res;
  GenerateStats& st = res.stats;
  const std::vector<int32_t>& prompt = res.promptIds;
  enum class Phase { Prefill, Decode, Done } phase = Phase::Prefill;
  Status err = Status::ok();

  // prompt / media / prefix (begin)
  std::vector<uint64_t> keys;  // per prompt position: the media key (0 = text); empty without media
  rt::OwnedTensor rows;        // f16[sum N_k, dim]
  int nRows = 0;
  int P = 0;
  size_t lcp = 0;

  // prefill
  std::vector<rt::TensorView> kvv;
  rt::TensorView lv, dummyRows, tokView;
  std::vector<int64_t> ids64;
  std::vector<rt::OwnedTensor> out;
  int32_t phId = -1;
  int k = 0;  // placeholder rows consumed
  SamplingParams sp;
  bool sampled = false, tokOut = false;
  bool syncLogits = false;  // sampled, or a runner model: each decode step returns the logits row
  int64_t tok64 = -1;
  int snapAt = 0;
  int b = 0;  // the next prompt position to prefill

  // decode
  std::optional<StreamDecoder> stream, rstream;
  ReasoningSplitter rs;
  std::optional<StopMatcher> stops;
  int maxOut = INT32_MAX;
  std::vector<int32_t> history;  // what the penalties look at (prompt + output), only kept when they are on
  int32_t cur = -1;              // sampled path: the token the next step feeds
  bool ring = false;             // greedy path: the token-in / token-out ring is running
  int64_t* toks = nullptr;
  int64_t* poss = nullptr;
  std::array<uint64_t, Session::Impl::kRing> tick{};
  std::array<std::shared_ptr<rt::Executable>, Session::Impl::kRing> tickExec{};  // the graph that runs each step
  int next = 1, i = 1;  // the next step to launch; the step whose token is committed next

  Impl(Session::Impl& s_, const GenerateRequest& r) : s(s_), m(s_.model->impl()), req(r) {}

  Status begin();
  Status prefillChunk(int cap);
  Status afterPrefill();
  Status decodeStep();
  Status waitCommit();  // greedy ring: wait for step i's token and commit it
  static Status launchGroup(const std::vector<Impl*>& gens);
  void finalize();
  bool batchable() const { return phase == Phase::Decode && ring && m.decodeB.size() > 2 && m.depth >= 1; }

  rt::TensorView rowsView(int k0, int k1) const {  // the rows input of a graph that takes media
    if (k1 <= k0) return dummyRows;
    const size_t rb = static_cast<size_t>(rows.shape[1]) * 2;
    rt::TensorView v;
    v.data = static_cast<char*>(rows.data()) + static_cast<size_t>(k0) * rb;
    v.dtype = DType::F16;
    v.shape = {k1 - k0, rows.shape[1]};
    v.mtlBuffer = rows.storage->mtlBuffer;
    v.mtlOffset = rows.byteOffset + static_cast<uint64_t>(k0) * rb;
    v.owner = rows.storage;
    return v;
  }
  void syncKeys() {
    s.kvKeys.resize(s.kvIds.size(), 0);
    for (size_t q = 0; q < s.kvIds.size() && q < keys.size(); ++q) s.kvKeys[q] = keys[q];
  }
  void emit(std::string_view d) {
    if (d.empty()) return;
    const uint64_t now = nowNs();
    if (!st.t.firstEmit) st.t.firstEmit = now;
    st.t.lastEmit = now;
    res.text.append(d);
    if (req.onDelta) req.onDelta(d);
  }
  // reasoning text (manifest "reasoning"): its own decoder and channel; it counts as emitted text for the stamps (TTFT
  // is the first text out, reasoning or answer, as vLLM / the OpenAI streaming API count it)
  void emitReasoning(std::string_view d) {
    if (d.empty()) return;
    const uint64_t now = nowNs();
    if (!st.t.firstEmit) st.t.firstEmit = now;
    st.t.lastEmit = now;
    res.reasoning.append(d);
    if (req.onReasoningDelta) req.onReasoningDelta(d);
  }
  // commit(token) = append, stop check, detokenize, emit; true when the request is finished after `tok`
  bool commit(int32_t tok) {
    res.outputIds.push_back(tok);
    st.outputTokens = static_cast<int>(res.outputIds.size());
    const bool cancelled = req.onToken && !req.onToken(tok);  // every token, the stop id included
    const bool stop = !req.ignoreEos && tok >= 0 && static_cast<size_t>(tok) < m.isStop.size() && m.isStop[tok];
    if (stop) {
      res.finish = Finish::Eos;
      res.stopId = tok;
      return true;
    }
    if (cancelled) {
      res.finish = Finish::Interrupt;
      return true;
    }
    switch (rs.route(tok)) {
      case ReasoningSplitter::Channel::Marker:
        emitReasoning(rs.reasoningText(rstream->flush(false)));  // a block ends: drop an incomplete trailing character
        break;
      case ReasoningSplitter::Channel::Reasoning:
        emitReasoning(rs.reasoningText(rstream->push(tok)));
        break;
      case ReasoningSplitter::Channel::Answer:
        emit(stops->feed(stream->push(tok)));
        break;
    }
    if (stops->done()) {
      res.finish = Finish::Stop;
      res.stopString = stops->matched();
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
  }
  // greedy ring: step q feeds token q - 1 (at position P + q - 1) and produces token q
  bool mayLaunch(int q) const { return q < maxOut && P + q - 1 < m.ctx; }  // writes P + q - 1, makes token q
  Status enqueue(int q) {
    poss[q % Session::Impl::kRing] = P + q - 1;
    std::vector<rt::TensorView> in{s.ringView((q - 1) % Session::Impl::kRing),
                                   s.ringView(Session::Impl::kRing + q % Session::Impl::kRing)};
    in.insert(in.end(), kvv.begin(), kvv.end());
    const std::array<rt::TensorView, 1> outs{s.ringView(q % Session::Impl::kRing)};
    auto tk = m.decode->runAsync(in, outs);
    if (!tk) return tk.status();
    tickExec[q % Session::Impl::kRing] = m.decode;
    tick[q % Session::Impl::kRing] = *tk;  // (the token it feeds is recorded in kvIds at the end: with a step in flight,
    return Status::ok();                   // its ring slot is not written yet when the next step is launched)
  }
};

Status Generation::Impl::begin() {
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
  if (!req.assistantPrefix.empty() && req.promptIds.empty()) {
    res.prompt += req.assistantPrefix;
    const auto pre = m.tok->encode(req.assistantPrefix, true);
    res.promptIds.insert(res.promptIds.end(), pre.begin(), pre.end());
  }

  // 1b. media: one placeholder per item -> N_k copies (the formula on the feature frames, known before the encoder),
  // front end + encoder (or the session's encoder cache), one rows tensor whose row r is the r-th placeholder's
  {
    const int32_t ph = m.audio ? m.audio->placeholder : -1;
    const size_t nPh = ph < 0 ? 0 : static_cast<size_t>(std::count(res.promptIds.begin(), res.promptIds.end(), ph));
    if (!req.media.empty() && !m.audio) return Status::error("this model takes no media input");
    if (nPh != req.media.size())
      return Status::error("the prompt has " + std::to_string(nPh) + " audio placeholder(s) for " +
                           std::to_string(req.media.size()) + " media item(s)");
    if (nPh) {
      const audio::AudioSpec& spec = m.audio->spec;
      const int M = spec.mel.nMels, PF = std::max(spec.mel.padFrames, 1);
      std::vector<rt::OwnedTensor> parts;
      std::vector<int> counts;
      std::vector<uint64_t> itemKeys;
      for (const Media& md : req.media) {
        audio::Features own;
        const audio::Features* f = md.features;
        uint64_t key = md.key;
        if (!f) {
          if (!md.pcm || !md.frames) return Status::error("a media item has no audio");
          if (!key)
            key = mediaKey(md.pcm, md.frames * static_cast<size_t>(std::max(md.channels, 1)) * sizeof(float),
                           static_cast<uint64_t>(md.sampleRate) * 64 + static_cast<uint64_t>(md.channels));
        } else if (!key) {
          key = mediaKey(f->data.data(), f->data.size() * sizeof(float), 0xFEA7ULL + static_cast<uint64_t>(f->frames));
        }
        if (req.mediaCache) {
          auto it = std::find_if(s.encCache.begin(), s.encCache.end(), [&](const auto& e) { return e.first == key; });
          if (it != s.encCache.end()) {
            std::rotate(it, it + 1, s.encCache.end());  // most recently used last
            const rt::OwnedTensor& hit = s.encCache.back().second;
            parts.push_back(hit);
            counts.push_back(static_cast<int>(hit.shape.at(0)));
            itemKeys.push_back(key);
            ++st.cachedMedia;
            continue;
          }
        }
        if (!f) {
          auto x = audio::toModelInput(md.pcm, md.frames, md.sampleRate, md.channels);
          if (!x) return x.status();
          own = m.audio->mel->extract(x->data(), x->size());
          f = &own;
        }
        auto n = audio::audioTokens(spec.tokens, f->frames);
        if (!n) return n.status();
        if (*n <= 0) return Status::error("a media item is too short (0 audio tokens)");
        st.t.features = nowNs();
        int64_t n64 = *n;
        const std::array<rt::TensorView, 2> ein{
            view(const_cast<float*>(f->data.data()), DType::F32, {f->chunks, M, PF}), view(&n64, DType::I64, {1})};
        std::vector<rt::OwnedTensor> eo;
        LK_RETURN_IF_ERROR(m.audio->encoder->run(ein, eo));
        if (eo.empty() || eo[0].shape.size() != 2 || eo[0].shape[0] != *n || eo[0].shape[1] != m.audio->dim)
          return Status::error("audio encoder: expected " + std::to_string(*n) + " rows of " +
                               std::to_string(m.audio->dim));
        ++st.encodedMedia;
        if (req.mediaCache) {
          s.encCache.emplace_back(key, eo[0]);
          size_t bytes = 0;
          for (const auto& e : s.encCache) bytes += e.second.storage ? e.second.storage->size : 0;
          while (s.encCache.size() > 1 && bytes > Session::Impl::kEncCacheBytes) {
            bytes -= s.encCache.front().second.storage ? s.encCache.front().second.storage->size : 0;
            s.encCache.erase(s.encCache.begin());
          }
        }
        parts.push_back(eo[0]);
        counts.push_back(*n);
        itemKeys.push_back(key);
      }
      // expand the placeholders
      std::vector<int32_t> ids;
      ids.reserve(res.promptIds.size());
      size_t item = 0;
      for (int32_t id : res.promptIds) {
        if (id != ph) {
          ids.push_back(id);
          keys.push_back(0);
          continue;
        }
        ids.insert(ids.end(), static_cast<size_t>(counts[item]), ph);
        keys.insert(keys.end(), static_cast<size_t>(counts[item]), itemKeys[item]);
        nRows += counts[item++];
      }
      res.promptIds = std::move(ids);
      st.mediaTokens = nRows;
      if (parts.size() == 1) {
        rows = parts[0];
      } else {  // one contiguous rows tensor (shared memory: a host copy)
        const size_t rb = static_cast<size_t>(m.audio->dim) * 2;
        rows.storage = rt::allocateStorage(static_cast<size_t>(nRows) * rb, gpu());
        if (!rows.storage || !rows.storage->mtlBuffer) return Status::error("out of GPU memory for the media rows");
        rows.dtype = DType::F16;
        rows.shape = {nRows, m.audio->dim};
        size_t off = 0;
        for (const auto& t : parts) {
          const size_t b = static_cast<size_t>(t.shape[0]) * rb;
          std::memcpy(static_cast<char*>(rows.storage->data) + off, t.data(), b);
          off += b;
        }
      }
      st.t.encoded = nowNs();
    }
  }
  P = static_cast<int>(prompt.size());
  st.promptTokens = P;
  if (P == 0) return Status::error("empty prompt");
  if (P + 1 > m.ctx)
    return Status::error("the prompt has " + std::to_string(P) + " tokens; the context holds " + std::to_string(m.ctx) +
                         " (raise --ctx-size)");

  // 2. longest common prefix with the cache, capped at P - 1 (a forward needs at least one query row for logits)
  lcp = 0;
  if (req.keepCache) {
    const size_t n = std::min(s.kvIds.size(), prompt.size() - 1);
    const auto keyAt = [](const std::vector<uint64_t>& k, size_t i) { return i < k.size() ? k[i] : 0; };
    while (lcp < n && s.kvIds[lcp] == prompt[lcp] && keyAt(s.kvKeys, lcp) == keyAt(keys, lcp)) ++lcp;
    // ring groups: start over when a ring no longer holds the window before lcp (ring snapshots would avoid it:
    // details doc "Multi-turn reuse")
    std::vector<KvRing> rings;
    for (const auto& g : m.kv)
      if (!g.state) rings.push_back({g.rows, g.window});
    lcp = ringReusablePrefix(lcp, s.kvIds.size(), rings);
    if (m.hasState) {  // recurrent state: an exact continuation, or back to the snapshot (stateReusablePrefix)
      const size_t snp = s.snapIds.size();
      const bool snapOk = snp > 0 && snp <= lcp && std::equal(s.snapIds.begin(), s.snapIds.end(), prompt.begin());
      const size_t r = stateReusablePrefix(lcp, s.kvIds.size(), snapOk ? snp : 0);
      if (r > 0 && r != s.kvIds.size()) {
        s.copyState(false);
        ++st.stateRestores;
      }
      lcp = r;
    }
  }
  if (!req.keepCache || lcp == 0) s.snapIds.clear();
  s.kvIds.resize(lcp);
  s.kvKeys.resize(std::min(s.kvKeys.size(), lcp));
  st.cachedTokens = static_cast<int>(lcp);
  st.prefilledTokens = P - static_cast<int>(lcp);
  st.t.tokenized = nowNs();

  // 3. chunked prefill of prompt[lcp:] (prefillChunk); the last chunk's last-row logits pick token 0
  kvv = s.kvViews();
  lv = storageView(s.logits, 0, DType::F32, {1, m.vocab});
  ids64.assign(prompt.begin(), prompt.end());
  dummyRows = m.dummyRow ? storageView(m.dummyRow, 0, DType::F16, {1, m.mediaDim}) : rt::TensorView{};
  phId = m.audio ? m.audio->placeholder : -1;
  k = nRows ? static_cast<int>(std::count(prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(lcp), phId)) : 0;
  sp = req.sampling;
  sp.noPenalty.insert(sp.noPenalty.end(), m.stop.begin(), m.stop.end());  // a penalized stop id can make a model unable to stop
  sampled = sp.needsLogits();
  syncLogits = sampled || m.runner;
  tokOut = m.prefillTok && !sampled && req.topLogprobs <= 0;  // token 0 straight from the GPU
  tokView = view(&tok64, DType::I64, {1});
  // state snapshot point: a chunk boundary, the state groups copied after it (no snapshot: snapAt 0)
  snapAt = m.hasState && !m.snapMarker.empty() && req.keepCache
               ? static_cast<int>(stateSnapshotPoint(prompt, m.snapMarker, lcp, static_cast<size_t>(P)))
               : 0;
  b = static_cast<int>(lcp);
  return Status::ok();
}

Status Generation::Impl::prefillChunk(int cap) {
  if (req.cancel && req.cancel->load()) {
    res.finish = Finish::Interrupt;
    syncKeys();
    st.t.done = nowNs();
    phase = Phase::Done;  // (no end-of-stream emission: nothing was generated)
    return Status::ok();
  }
  const int chunk = cap > 0 ? std::min(cap, m.chunk) : m.chunk;
  int e = std::min(P, b + chunk);
  if (b < snapAt && snapAt < e) e = snapAt;
  int64_t pos = b + m.faultPosShift;
  const int nk = nRows ? static_cast<int>(std::count(prompt.begin() + b, prompt.begin() + e, phId)) : 0;
  const bool kvOnly = e < P && m.prefillKv;  // a non-final chunk: KV writes only (no LM head, no logits copy)
  // the final chunk of a greedy request, and (no prefill_kv graph) its non-final chunks too: their token is
  // overwritten by the next chunk's (2026-12-10: they ran the logits head and discarded it)
  const bool tokChunk = tokOut && (e == P || !kvOnly);
  if (m.runner) {
    LK_RETURN_IF_ERROR(m.runner->forward(ids64.data() + b, e - b, pos, kvv, lv));
    s.kvIds.insert(s.kvIds.end(), prompt.begin() + b, prompt.begin() + e);
    ++st.prefillChunks;
    if (e == snapAt) {
      s.copyState(true);
      ++st.stateSnapshots;
      s.snapIds.assign(prompt.begin(), prompt.begin() + e);
    }
    b = e;
    if (b == P) return afterPrefill();
    return Status::ok();
  }
  std::vector<rt::TensorView> in{view(ids64.data() + b, DType::I64, {e - b}), view(&pos, DType::I64, {1})};
  in.insert(in.end(), kvv.begin(), kvv.end());
  if (kvOnly ? m.prefillKvMedia : tokChunk ? m.prefillTokMedia : m.prefillMedia) in.insert(in.begin() + 1, rowsView(k, k + nk));
  out.clear();
  if (kvOnly)
    LK_RETURN_IF_ERROR(m.prefillKv->run(in, out));
  else if (tokChunk)
    LK_RETURN_IF_ERROR(m.prefillTok->run(in, out, std::span<const rt::TensorView>(&tokView, 1)));
  else
    LK_RETURN_IF_ERROR(m.prefill->run(in, out, std::span<const rt::TensorView>(&lv, 1)));
  k += nk;
  s.kvIds.insert(s.kvIds.end(), prompt.begin() + b, prompt.begin() + e);
  ++st.prefillChunks;
  if (e == snapAt) {
    s.copyState(true);
    ++st.stateSnapshots;
    s.snapIds.assign(prompt.begin(), prompt.begin() + e);
  }
  b = e;
  if (b == P) return afterPrefill();
  return Status::ok();
}

Status Generation::Impl::afterPrefill() {
  syncKeys();
  st.t.prefillDone = nowNs();
  if (req.topLogprobs > 0) {  // the prefill's last-row logits: log-softmax over the full row, top k
    const auto* lg = static_cast<const float*>(s.logits->data);
    double mx = -1e300;
    for (int64_t q = 0; q < m.vocab; ++q) mx = std::max(mx, static_cast<double>(lg[q]));
    double z = 0;
    for (int64_t q = 0; q < m.vocab; ++q) z += std::exp(static_cast<double>(lg[q]) - mx);
    res.logsumexp = mx + std::log(z);
    std::vector<int32_t> idx(static_cast<size_t>(m.vocab));
    for (int64_t q = 0; q < m.vocab; ++q) idx[static_cast<size_t>(q)] = static_cast<int32_t>(q);
    const size_t kk = std::min<size_t>(static_cast<size_t>(req.topLogprobs), idx.size());
    std::partial_sort(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(kk), idx.end(),
                      [&](int32_t x, int32_t y) { return lg[x] != lg[y] ? lg[x] > lg[y] : x < y; });
    for (size_t q = 0; q < kk; ++q)
      res.topLogprobs.emplace_back(idx[q], static_cast<float>(lg[idx[q]] - res.logsumexp));
  }
  if (sampled) history = prompt;
  int32_t tok0;
  if (sampled) {
    tok0 = sampleToken(static_cast<const float*>(s.logits->data), m.vocab, sp, P, history);
    if (tok0 < 0) return Status::error("sampling: every token is banned");
  } else if (tokOut) {
    tok0 = static_cast<int32_t>(tok64);
  } else {
    float mxv;
    vDSP_Length mi = 0;
    vDSP_maxvi(static_cast<const float*>(s.logits->data), 1, &mxv, &mi, static_cast<vDSP_Length>(m.vocab));
    tok0 = static_cast<int32_t>(mi);
  }
  st.t.firstToken = nowNs();

  // 4. decode
  stream.emplace(m.tok, true);
  rstream.emplace(m.tok, true);
  rs = ReasoningSplitter(m.reasoning, prompt);
  stops.emplace(req.stopStrings);
  maxOut = req.maxOutputTokens < 0 ? INT32_MAX : req.maxOutputTokens;
  phase = Phase::Decode;
  if (syncLogits) {
    // synchronous logits path: each step runs the prefill graph on one token and samples on the CPU (the GPU sampler
    // tail is an L7 item); kvIds follows each fed token
    cur = tok0;
    if (commit(tok0)) finalize();
    return Status::ok();
  }
  if (commit(tok0)) {
    finalize();
    return Status::ok();
  }
  toks = static_cast<int64_t*>(s.ring->data);
  poss = toks + Session::Impl::kRing;
  toks[0] = tok0;
  ring = true;
  next = 1;
  i = 1;
  return enqueue(next++);
}

Status Generation::Impl::decodeStep() {
  if (syncLogits) {
    int64_t id64 = cur, pos = P + st.outputTokens - 1;
    if (m.runner) {
      LK_RETURN_IF_ERROR(m.runner->forward(&id64, 1, pos, kvv, lv));
    } else {
      std::vector<rt::TensorView> in{view(&id64, DType::I64, {1}), view(&pos, DType::I64, {1})};
      in.insert(in.end(), kvv.begin(), kvv.end());
      if (m.prefillMedia) in.insert(in.begin() + 1, dummyRows);
      out.clear();
      LK_RETURN_IF_ERROR(m.prefill->run(in, out, std::span<const rt::TensorView>(&lv, 1)));
    }
    s.kvIds.push_back(cur);
    ++st.sampledSteps;
    if (sampled) {
      cur = sampleToken(static_cast<const float*>(s.logits->data), m.vocab, sp, pos + 1, history);
    } else {  // greedy: the first maximum (= the GPU argmax's tie rule)
      float mxv;
      vDSP_Length mi = 0;
      vDSP_maxvi(static_cast<const float*>(s.logits->data), 1, &mxv, &mi, static_cast<vDSP_Length>(m.vocab));
      cur = static_cast<int32_t>(mi);
    }
    if (cur < 0) return Status::error("sampling: every token is banned");
    if (commit(cur)) finalize();
    return Status::ok();
  }
  // one step in flight beyond the token being committed: launch step i + 1 before reading token i
  if (m.depth >= 1 && next == i + 1 && mayLaunch(i + 1)) {
    LK_RETURN_IF_ERROR(enqueue(next++));
    ++st.pipelinedSteps;
  }
  LK_RETURN_IF_ERROR(waitCommit());
  if (phase == Phase::Done) return Status::ok();
  if (next == i + 1) {
    LK_RETURN_IF_ERROR(enqueue(next++));
    ++st.syncSteps;
  }
  ++i;
  return Status::ok();
}

Status Generation::Impl::waitCommit() {
  auto w = tickExec[i % Session::Impl::kRing]->wait(tick[i % Session::Impl::kRing]);
  if (!w.isOk()) {
    s.drain();
    return w;
  }
  if (commit(static_cast<int32_t>(toks[i % Session::Impl::kRing]))) finalize();
  return Status::ok();
}

// One step q = next for each of these generations as one forward: decode_b<n> (n = gens.size(), loaded), else each
// its own decode step. Every input token is the previous step's output in the session's own ring (in-order GPU queue).
Status Generation::Impl::launchGroup(const std::vector<Impl*>& gens) {
  if (gens.empty()) return Status::ok();
  const TextModel::Impl& mm = gens[0]->m;
  const size_t n = gens.size();
  if (n == 1 || n >= mm.decodeB.size() || !mm.decodeB[n]) {
    for (Impl* g : gens) LK_RETURN_IF_ERROR(g->enqueue(g->next++));
    return Status::ok();
  }
  constexpr int R = Session::Impl::kRing;
  std::vector<rt::TensorView> in, outs;
  for (Impl* g : gens) in.push_back(g->s.ringView((g->next - 1) % R));
  for (Impl* g : gens) {
    g->poss[g->next % R] = g->P + g->next - 1;
    in.push_back(g->s.ringView(R + g->next % R));
  }
  for (Impl* g : gens) in.insert(in.end(), g->kvv.begin(), g->kvv.end());
  for (Impl* g : gens) outs.push_back(g->s.ringView(g->next % R));
  const auto& ex = mm.decodeB[n];
  auto tk = ex->runAsync(in, outs);
  if (!tk) return tk.status();
  for (Impl* g : gens) {
    g->tickExec[g->next % R] = ex;
    g->tick[g->next % R] = *tk;
    ++g->next;
    ++g->st.batchedSteps;
  }
  return Status::ok();
}

void Generation::Impl::finalize() {
  if (ring) {
    // steps 1 .. next - 1 ran (or run): step j fed token j - 1 at position P + j - 1, so the cache holds those tokens
    s.kvIds.insert(s.kvIds.end(), res.outputIds.begin(), res.outputIds.begin() + (next - 1));
    if (next - 1 > st.outputTokens - 1) {  // a launched step whose token is discarded (it still wrote K/V: keep it)
      s.pendingExec = tickExec[(next - 1) % Session::Impl::kRing];
      s.pendingTicket = tick[(next - 1) % Session::Impl::kRing];
    }
  }
  // end of stream: chat policy drops an incomplete trailing character; parity tests use decode() on the ids
  emitReasoning(rs.reasoningText(rstream->flush(false)));
  emitReasoning(rs.finish());
  emit(stops->feed(stream->flush(false)));
  if (res.finish != Finish::Stop) emit(stops->finish());
  if (!st.t.lastEmit) st.t.lastEmit = st.t.firstEmit;
  res.output = res.text;
  if (!m.postProcess.empty()) {
    auto pp = text::postProcess(m.postProcess, req.promptIds.empty() ? req.assistantPrefix : "", res.text);
    if (!pp) {
      err = pp.status();
    } else {
      res.output = std::move(pp->text);
      res.language = std::move(pp->language);
    }
  }
  st.t.done = nowNs();
  phase = Phase::Done;
}

Generation::Generation(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Generation::~Generation() {
  // abandoned mid-request (a server shutting down): let the in-flight step finish before the session is reused
  if (impl_ && impl_->phase == Impl::Phase::Decode && impl_->ring) {
    for (int q = impl_->i; q < impl_->next; ++q)
      if (const auto& ex = impl_->tickExec[q % Session::Impl::kRing]) (void)ex->wait(impl_->tick[q % Session::Impl::kRing]);
  }
}
bool Generation::prefilling() const { return impl_->phase == Impl::Phase::Prefill; }
int Generation::prefillLeft() const { return impl_->phase == Impl::Phase::Prefill ? impl_->P - impl_->b : 0; }
bool Generation::done() const { return impl_->phase == Impl::Phase::Done; }
const GenerateStats& Generation::stats() const { return impl_->res.stats; }

Status Generation::step(int maxPrefill) {
  Impl& g = *impl_;
  if (g.phase == Impl::Phase::Done) return g.err;
  Status st = g.phase == Impl::Phase::Prefill ? g.prefillChunk(maxPrefill) : g.decodeStep();
  if (!st.isOk()) {
    g.err = st;
    g.phase = Impl::Phase::Done;
  }
  return st;
}

bool Generation::batchable() const { return impl_->batchable(); }

Status Generation::stepBatch(const std::vector<Generation*>& gens) {
  std::vector<Impl*> all;
  for (Generation* g : gens)
    if (!g->done()) {
      if (!g->batchable()) return Status::error("Generation::stepBatch: a generation is not in greedy decode");
      all.push_back(g->impl_.get());
    }
  // 1. the step after the committed one, for every generation that has none in flight yet (pipelined: launched
  //    before waiting, like decodeStep), as one forward
  std::vector<Impl*> launch;
  for (Impl* g : all)
    if (g->next == g->i + 1 && g->mayLaunch(g->i + 1)) launch.push_back(g);
  Status ls = Impl::launchGroup(launch);
  if (!ls.isOk()) {
    for (Impl* g : all) g->err = ls, g->phase = Impl::Phase::Done;
    return ls;
  }
  for (Impl* g : launch) ++g->st.pipelinedSteps;
  // 2. each generation's token i
  Status first = Status::ok();
  for (Impl* g : all) {
    Status w = g->waitCommit();
    if (!w.isOk()) {
      g->err = w;
      g->phase = Impl::Phase::Done;
      if (first.isOk()) first = w;
      continue;
    }
    if (g->phase != Impl::Phase::Done) ++g->i;
  }
  return first;
}

Expected<GenerateResult> Generation::finish() {
  Impl& g = *impl_;
  if (g.phase != Impl::Phase::Done) return Status::error("Generation::finish before done()");
  if (!g.err.isOk()) return g.err;
  return std::move(g.res);
}

Expected<std::unique_ptr<Generation>> Session::begin(const GenerateRequest& req) {
  auto impl = std::make_unique<Generation::Impl>(*impl_, req);
  LK_RETURN_IF_ERROR(impl->begin());
  return std::unique_ptr<Generation>(new Generation(std::move(impl)));
}

Expected<GenerateResult> Session::generate(const GenerateRequest& req) {
  auto g = begin(req);
  if (!g) return g.status();
  while (!(*g)->done()) LK_RETURN_IF_ERROR((*g)->step());
  return (*g)->finish();
}

}  // namespace lk::text
