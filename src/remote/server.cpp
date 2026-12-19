#include "lokinfer/remote/server.h"
#include "lokinfer/speech/speech_to_text.h"

#include <CommonCrypto/CommonDigest.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <mach/mach.h>
#include <dispatch/dispatch.h>
#include <TargetConditionals.h>
#include <unistd.h>
#if TARGET_OS_IPHONE
#include <os/proc.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <ctime>
#include <fstream>
#include <cmath>
#include <csignal>
#include <span>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <deque>
#include <condition_variable>
#include <filesystem>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "lokinfer/ir/binary.h"
#include "lokinfer/ir/verify.h"
#include "lokinfer/text/json.h"
#include "lokinfer/text/pipeline.h"
#include "lokinfer/runtime/runtime.h"
#include "../runtime/gpu_internal.h"

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

namespace lk::remote {

// Wall-clock stamp for the connection log lines (2026-11-30: a client hung 6.5 min after a killed client's session;
// the console had no times to tell whether the server was still finishing the old session's request).
static std::string logStamp() {
  std::time_t t = std::time(nullptr);
  char b[16];
  std::strftime(b, sizeof b, "%H:%M:%S", std::localtime(&t));
  return b;
}

namespace {

struct Header {
  uint32_t magic;
  uint16_t version;
  uint16_t type;
  uint32_t requestId;
  uint32_t flags;
  uint64_t payloadLen;
};
static_assert(sizeof(Header) == 24);

constexpr uint64_t kMaxPayload = uint64_t(1) << 31;  // 2 GiB per frame
constexpr uint64_t kStreamMin = uint64_t(16) << 20;    // PUT_BLOB / WRITE_TENSOR above this stream to their destination
constexpr uint64_t kStreamChunk = uint64_t(4) << 20;

bool readAll(int fd, void* p, size_t n) {
  auto* c = static_cast<char*>(p);
  while (n) {
    ssize_t r = ::recv(fd, c, n, 0);
    if (r <= 0) return false;
    c += r;
    n -= static_cast<size_t>(r);
  }
  return true;
}

bool writeAll(int fd, const void* p, size_t n) {
  auto* c = static_cast<const char*>(p);
  while (n) {
    ssize_t w = ::send(fd, c, n, 0);
    if (w <= 0) return false;
    c += w;
    n -= static_cast<size_t>(w);
  }
  return true;
}

// Payload cursor helpers.
struct In {
  const uint8_t* p;
  const uint8_t* end;
  bool ok = true;
  template <typename T>
  T get() {
    T v{};
    if (end - p < static_cast<ptrdiff_t>(sizeof(T))) {
      ok = false;
      return v;
    }
    std::memcpy(&v, p, sizeof(T));
    p += sizeof(T);
    return v;
  }
  const uint8_t* take(size_t n) {
    if (static_cast<size_t>(end - p) < n) {
      ok = false;
      return nullptr;
    }
    const uint8_t* r = p;
    p += n;
    return r;
  }
};

struct Out {
  std::vector<uint8_t> b;
  template <typename T>
  void put(T v) {
    size_t at = b.size();
    b.resize(at + sizeof(T));
    std::memcpy(b.data() + at, &v, sizeof(T));
  }
  void bytes(const void* p, size_t n) {
    const auto* c = static_cast<const uint8_t*>(p);
    b.insert(b.end(), c, c + n);
  }
};

std::string sha256Hex(const uint8_t* p, size_t n) {
  unsigned char d[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256(p, static_cast<CC_LONG>(n), d);
  static const char* hex = "0123456789abcdef";
  std::string s;
  for (unsigned char c : d) {
    s += hex[c >> 4];
    s += hex[c & 15];
  }
  return s;
}

bool validSha(const std::string& s) {
  if (s.size() != 64) return false;
  for (char c : s)
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
  return true;
}


// System memory pressure, process-wide (DISPATCH_SOURCE_TYPE_MEMORYPRESSURE: the level iOS / macOS signal to apps
// before jetsam). The source only fires on transitions, so the level starts at "normal" (1). `events` counts the
// warn / critical notifications since the process started (clients diff it around a timed region).
struct PressureMonitor {
  std::atomic<unsigned> level{DISPATCH_MEMORYPRESSURE_NORMAL};
  std::atomic<uint64_t> events{0};
  dispatch_source_t src = nullptr;
  static void onEvent(void* ctx) {
    auto* m = static_cast<PressureMonitor*>(ctx);
    const unsigned l = static_cast<unsigned>(dispatch_source_get_data(m->src));
    if (l & DISPATCH_MEMORYPRESSURE_CRITICAL) m->level = DISPATCH_MEMORYPRESSURE_CRITICAL;
    else if (l & DISPATCH_MEMORYPRESSURE_WARN) m->level = DISPATCH_MEMORYPRESSURE_WARN;
    else m->level = DISPATCH_MEMORYPRESSURE_NORMAL;
    if (l & (DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL)) ++m->events;
  }
  static PressureMonitor& get() {
    static PressureMonitor* m = [] {
      auto* p = new PressureMonitor;  // never destroyed: the source's handler may run at exit
      p->src = dispatch_source_create(DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
                                      DISPATCH_MEMORYPRESSURE_NORMAL | DISPATCH_MEMORYPRESSURE_WARN |
                                          DISPATCH_MEMORYPRESSURE_CRITICAL,
                                      dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
      if (p->src) {
        dispatch_set_context(p->src, p);
        dispatch_source_set_event_handler_f(p->src, &PressureMonitor::onEvent);
        dispatch_activate(p->src);
      }
      return p;
    }();
    return *m;
  }
  static const char* name(unsigned l) {
    return l == DISPATCH_MEMORYPRESSURE_CRITICAL ? "critical" : l == DISPATCH_MEMORYPRESSURE_WARN ? "warn" : "normal";
  }
};

// The page-aligned ranges of a model's constants (memory-mapped blobs / .lkm), for mincore / mlock / madvise.
std::vector<std::pair<uintptr_t, size_t>> constantPages(const Model& m) {
  const uintptr_t pg = static_cast<uintptr_t>(getpagesize());
  std::vector<std::pair<uintptr_t, size_t>> r;
  for (const ConstantData& c : m.constants) {
    if (!c.bytes || !c.size) continue;
    const uintptr_t a = reinterpret_cast<uintptr_t>(c.bytes) & ~(pg - 1);
    const uintptr_t e = (reinterpret_cast<uintptr_t>(c.bytes) + c.size + pg - 1) & ~(pg - 1);
    r.emplace_back(a, e - a);
  }
  std::sort(r.begin(), r.end());
  std::vector<std::pair<uintptr_t, size_t>> merged;  // constants of one whole-.lkm mapping can share pages
  for (const auto& [a, n] : r) {
    if (!merged.empty() && a <= merged.back().first + merged.back().second) {
      merged.back().second = std::max(merged.back().second, a + n - merged.back().first);
    } else {
      merged.emplace_back(a, n);
    }
  }
  return merged;
}

// Resident bytes of the ranges (mincore, in 64 MiB steps).
uint64_t residentBytes(const std::vector<std::pair<uintptr_t, size_t>>& ranges) {
  const size_t pg = static_cast<size_t>(getpagesize());
  std::vector<char> vec;
  uint64_t res = 0;
  for (const auto& [a, n] : ranges) {
    for (size_t off = 0; off < n; off += size_t(64) << 20) {
      const size_t len = std::min(n - off, size_t(64) << 20);
      vec.assign(len / pg, 0);
      if (::mincore(reinterpret_cast<void*>(a + off), len, vec.data()) != 0) continue;
      for (char v : vec) res += (v & MINCORE_INCORE) ? pg : 0;
    }
  }
  return res;
}

// PIN_MODEL mode 3: no-copy MTLBuffers over the pages in a residency set of their own, committed and kept resident
// with requestResidency() until dropped (endResidency). Resident Metal memory is wired by the kernel without being
// charged to the app's phys_footprint. Adding the buffers to the GPU queue's shared set was not enough (iPhone
// 2026-11-07): that set is only made resident while GPU work runs, so a CPU-only model's pages still got evicted.
struct GpuPinSet {
  MTL::ResidencySet* set = nullptr;
  std::vector<MTL::Buffer*> buffers;
  ~GpuPinSet() {
    if (set) {
      set->endResidency();
      set->removeAllAllocations();
      set->commit();
      set->release();
    }
    for (MTL::Buffer* b : buffers) b->release();
  }
};

std::unique_ptr<GpuPinSet> gpuPin(const std::vector<std::pair<uintptr_t, size_t>>& ranges, std::string& err) {
  auto g = rt::GpuContext::shared();
  if (!g) {
    err = g.status().message();
    return nullptr;
  }
  NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
  MTL::Device* dev = (*g)->device();
  auto pin = std::make_unique<GpuPinSet>();
  MTL::ResidencySetDescriptor* d = MTL::ResidencySetDescriptor::alloc()->init();
  d->setInitialCapacity(ranges.size());
  NS::Error* e = nullptr;
  pin->set = dev->newResidencySet(d, &e);
  d->release();
  if (!pin->set) err = "newResidencySet failed";
  for (const auto& [a, n] : ranges) {
    if (!err.empty()) break;
    MTL::Buffer* b = dev->newBuffer(reinterpret_cast<void*>(a), n, MTL::ResourceStorageModeShared, nullptr);
    if (!b) {
      err = "newBufferWithBytesNoCopy failed";
      break;
    }
    pin->buffers.push_back(b);
    pin->set->addAllocation(b);
  }
  if (err.empty()) {
    pin->set->commit();
    pin->set->requestResidency();
  }
  pool->release();
  if (!err.empty()) return nullptr;  // the destructor undoes the partial set
  return pin;
}

class Session {
 public:
  Session(const ServerOptions& o) : opts_(o) { PressureMonitor::get(); }

  // Returns false to stop the server.
  bool serve(int fd) {
    while (true) {
      Header h;
      if (!readAll(fd, &h, sizeof h)) return true;  // client gone
      if (h.magic != kMagic || h.version != kVersion) return true;
      fd_ = fd;
      if (static_cast<MsgType>(h.type) == MsgType::Cancel) {  // nothing running: nothing to cancel, no reply
        std::vector<uint8_t> skip(h.payloadLen);
        if (h.payloadLen && !readAll(fd, skip.data(), skip.size())) return true;
        continue;
      }
      if (h.payloadLen > kMaxPayload) return true;  // drop the client, never allocate attacker-sized buffers
      // Big uploads go straight to their destination (2026-11-10: buffering a 512 MiB WRITE_TENSOR raised LokiHost's
      // footprint ~1 GB transiently): PUT_BLOB streams into the file (hashed as it goes), WRITE_TENSOR into the tensor.
      if (h.payloadLen > kStreamMin &&
          (static_cast<MsgType>(h.type) == MsgType::PutBlob || static_cast<MsgType>(h.type) == MsgType::WriteTensor)) {
        Out out;
        bool alive = true;
        Status s = static_cast<MsgType>(h.type) == MsgType::PutBlob ? streamBlob(fd, h.payloadLen, alive)
                                                                    : streamTensor(fd, h.payloadLen, alive);
        if (!alive) return true;  // client gone mid-payload
        Header r{kMagic, kVersion, h.type, h.requestId, 0, 0};
        if (!s) {
          r.flags = 1;
          out.b.assign(s.message().begin(), s.message().end());
        }
        r.payloadLen = out.b.size();
        if (!writeAll(fd, &r, sizeof r) || !writeAll(fd, out.b.data(), out.b.size())) return true;
        continue;
      }
      // Grow the buffer as bytes actually arrive (geometric, from 16 MiB): a header claiming 2 GiB followed by a
      // closed connection must not make the phone allocate 2 GiB up front.
      std::vector<uint8_t> payload;
      for (uint64_t got = 0; got < h.payloadLen;) {
        const uint64_t want = std::min<uint64_t>(h.payloadLen - got, uint64_t(16) << 20);
        if (payload.capacity() < got + want)
          payload.reserve(static_cast<size_t>(std::min<uint64_t>(h.payloadLen, std::max<uint64_t>(2 * payload.capacity(), got + want))));
        payload.resize(static_cast<size_t>(got + want));
        if (!readAll(fd, payload.data() + got, static_cast<size_t>(want))) return true;
        got += want;
      }
      Out out;
      Status s = handle(static_cast<MsgType>(h.type), payload, out);
      Header r{kMagic, kVersion, h.type, h.requestId, 0, 0};
      if (!s) {
        r.flags = 1;
        out.b.assign(s.message().begin(), s.message().end());
      }
      r.payloadLen = out.b.size();
      if (!writeAll(fd, &r, sizeof r) || !writeAll(fd, out.b.data(), out.b.size())) return true;
      if (static_cast<MsgType>(h.type) == MsgType::Shutdown) return false;
    }
  }

 private:
  std::string blobPath(const std::string& sha) const { return opts_.blobDir + "/" + sha; }

  // LOAD_PIPELINE: materialize the text model folder from the blob store (symlinks named as in the folder), then
  // TextModel::load (feature "text_pipeline").
  Status loadPipeline(const std::vector<uint8_t>& payload, Out& out) {
    auto req = json::parse(std::string_view(reinterpret_cast<const char*>(payload.data()), payload.size()));
    if (!req) return Status::error("LOAD_PIPELINE: " + req.status().message());
    const json::Value& files = (*req)["files"];
    if (!files.isObject() || !files.object.count("manifest.json")) return Status::error("LOAD_PIPELINE: no manifest.json");
    std::string key;
    for (const auto& [path, sha] : files.object) key += path + "=" + sha.asString() + ";";
    const std::string dir = opts_.blobDir + "/../pipelines/" + sha256Hex(reinterpret_cast<const uint8_t*>(key.data()), key.size()).substr(0, 16);
    std::error_code ec;
    std::filesystem::create_directories(dir + "/blobs", ec);
    for (const auto& [path, sha] : files.object) {
      if (!validSha(sha.asString())) return Status::error("LOAD_PIPELINE: bad sha for " + path);
      if (path.empty() || path.find("..") != std::string::npos || path[0] == '/') return Status::error("LOAD_PIPELINE: bad path " + path);
      if (!std::filesystem::exists(blobPath(sha.asString()), ec)) return Status::error("LOAD_PIPELINE: blob missing for " + path);
      const std::string link = dir + "/" + path;
      std::filesystem::create_directories(std::filesystem::path(link).parent_path(), ec);
      std::filesystem::remove(link, ec);
      std::filesystem::create_symlink(std::filesystem::absolute(blobPath(sha.asString())), link, ec);
      if (ec) return Status::error("LOAD_PIPELINE: cannot link " + path + ": " + ec.message());
    }
    text::LoadOptions lo;
    lo.ctxSize = static_cast<int>((*req)["ctx_size"].asInt(0));
    lo.pipelineDepth = static_cast<int>((*req)["pipeline_depth"].asInt(1));
    lo.warmup = (*req)["warmup"].kind != json::Value::Kind::Bool || (*req)["warmup"].boolean;
    for (const auto& [k, v] : (*req)["settings"].object) lo.settings[k] = v.isString() ? v.asString() : json::dump(v, -1);
    auto m = text::TextModel::load(dir, lo);
    if (!m) return m.status();
    const uint32_t id = nextId_++;
    pipelines_[id].model = *m;
    pipelines_[id].dir = dir;
    out.put<uint32_t>(id);
    out.put<double>((*m)->loadMs());
    return Status::ok();
  }

  // GENERATE: one request through the whole pipeline on the device; the reply carries the device's stamps.
  Status generate(In& in, Out& out) {
    const uint32_t id = in.get<uint32_t>();
    if (!in.ok) return Status::error("bad GENERATE");
    auto it = pipelines_.find(id);
    if (it == pipelines_.end()) return Status::error("unknown pipeline");
    auto req = json::parse(std::string_view(reinterpret_cast<const char*>(in.p), static_cast<size_t>(in.end - in.p)));
    if (!req) return Status::error("GENERATE: " + req.status().message());
    const json::Value& q = *req;
    const auto sid = static_cast<uint32_t>(q["session"].asInt(0));
    auto& sess = it->second.sessions[sid];
    if (!sess) sess = std::make_unique<text::Session>(it->second.model);
    if (q["reset"].kind == json::Value::Kind::Bool && q["reset"].boolean) sess->reset();
    text::GenerateRequest r;
    if (q["prompt_ids"].isArray()) {
      for (const auto& v : q["prompt_ids"].array) r.promptIds.push_back(static_cast<int32_t>(v.asInt()));
    } else if (q["raw_text"].isString()) {
      r.raw = true;
      r.text = q["raw_text"].asString();
    } else {
      r.messages = q["messages"];
    }
    if (q["kwargs"].isObject()) r.templateKwargs = q["kwargs"];
    if (q["add_generation_prompt"].kind == json::Value::Kind::Bool) r.addGenerationPrompt = q["add_generation_prompt"].boolean;
    const json::Value& sm = q["sampling"];
    if (sm.isObject()) {
      r.sampling.temperature = sm["temperature"].asDouble(0.0);
      r.sampling.topK = static_cast<int>(sm["top_k"].asInt(0));
      r.sampling.topP = sm["top_p"].asDouble(1.0);
      r.sampling.minP = sm["min_p"].asDouble(0.0);
      r.sampling.repetitionPenalty = sm["repetition_penalty"].asDouble(1.0);
      r.sampling.presencePenalty = sm["presence_penalty"].asDouble(0.0);
      r.sampling.frequencyPenalty = sm["frequency_penalty"].asDouble(0.0);
      r.sampling.seed = static_cast<uint64_t>(sm["seed"].asInt(0));
      for (const auto& b : sm["logit_bias"].array)
        r.sampling.logitBias.emplace_back(static_cast<int32_t>(b[0].asInt()), static_cast<float>(b[1].asDouble()));
    }
    for (const auto& st : q["stop"].array) r.stopStrings.push_back(st.asString());
    r.topLogprobs = static_cast<int>(q["top_logprobs"].asInt(0));
    r.maxOutputTokens = static_cast<int>(q["max_output_tokens"].asInt(-1));
    r.ignoreEos = q["ignore_eos"].kind == json::Value::Kind::Bool && q["ignore_eos"].boolean;
    r.keepCache = q["keep_cache"].kind != json::Value::Kind::Bool || q["keep_cache"].boolean;
    // feature "text_media" (S4): audio items as blobs of float32 PCM (put with PUT_BLOB), the assistant prefix, the
    // encoder cache switch; the whole audio pipeline (front end, encoder, prefill, decode) runs here
    if (q["assistant_prefix"].isString()) r.assistantPrefix = q["assistant_prefix"].asString();
    if (q["media_cache"].kind == json::Value::Kind::Bool) r.mediaCache = q["media_cache"].boolean;
    std::vector<std::vector<float>> pcm;
    for (const auto& a : q["audio"].array) {
      const std::string sha = a["blob"].asString();
      if (!validSha(sha)) return Status::error("GENERATE: bad audio blob sha");
      std::ifstream f(blobPath(sha), std::ios::binary | std::ios::ate);
      if (!f) return Status::error("GENERATE: audio blob missing (PUT_BLOB it first)");
      const auto bytes = static_cast<size_t>(f.tellg());
      f.seekg(0);
      pcm.emplace_back(bytes / sizeof(float));
      f.read(reinterpret_cast<char*>(pcm.back().data()), static_cast<std::streamsize>(pcm.back().size() * sizeof(float)));
      text::Media md;
      md.sampleRate = static_cast<int>(a["rate"].asInt(16000));
      md.channels = static_cast<int>(a["channels"].asInt(1));
      md.pcm = pcm.back().data();
      md.frames = pcm.back().size() / static_cast<size_t>(std::max(md.channels, 1));
      r.media.push_back(md);
    }
    std::vector<std::pair<uint64_t, std::string>> deltas;
    r.onDelta = [&](std::string_view d) { deltas.emplace_back(text::nowNs(), std::string(d)); };
    // CANCEL while generating: a watcher reads the connection (only CANCEL frames are allowed until the reply); a
    // dropped connection cancels too, so an abandoned request never keeps the GPU busy
    std::atomic<bool> cancel{false}, done{false};
    r.cancel = &cancel;
    const int wfd = fd_;
    std::thread watcher([&] {
      while (!done.load() && wfd >= 0) {
        pollfd pf{wfd, POLLIN, 0};
        if (::poll(&pf, 1, 20) <= 0) continue;
        Header h{};
        if (!readAll(wfd, &h, sizeof h) || h.magic != kMagic) {
          cancel.store(true);
          return;
        }
        std::vector<uint8_t> skip(static_cast<size_t>(std::min<uint64_t>(h.payloadLen, kMaxPayload)));
        if (!skip.empty() && !readAll(wfd, skip.data(), skip.size())) {
          cancel.store(true);
          return;
        }
        if (static_cast<MsgType>(h.type) == MsgType::Cancel) cancel.store(true);
        else std::fprintf(stderr, "GENERATE: dropped a frame of type %u sent while generating\n", unsigned(h.type));
      }
    });
    auto res = sess->generate(r);
    done.store(true);
    watcher.join();
    if (!res) return res.status();
    auto num = [](double x) { json::Value v; v.kind = json::Value::Kind::Number; v.number = x; return v; };
    auto str = [](std::string x) { json::Value v; v.kind = json::Value::Kind::String; v.string = std::move(x); return v; };
    auto ids = [&](const std::vector<int32_t>& a) {
      json::Value v; v.kind = json::Value::Kind::Array;
      for (int32_t x : a) v.array.push_back(num(x));
      return v;
    };
    json::Value o; o.kind = json::Value::Kind::Object;
    const auto& st = res->stats;
    o.object["text"] = str(res->text);
    o.object["output"] = str(res->output);
    o.object["language"] = str(res->language);
    o.object["prompt_ids"] = ids(res->promptIds);
    o.object["output_ids"] = ids(res->outputIds);
    o.object["finish"] = str(text::finishName(res->finish));
    o.object["stop_id"] = num(res->stopId);
    o.object["stop_string"] = num(res->stopString);
    json::Value tl; tl.kind = json::Value::Kind::Array;
    for (const auto& [id, lp] : res->topLogprobs) {
      json::Value e; e.kind = json::Value::Kind::Array;
      e.array.push_back(num(id));
      e.array.push_back(num(lp));
      tl.array.push_back(std::move(e));
    }
    o.object["top_logprobs"] = tl;
    o.object["logsumexp"] = num(res->logsumexp);
    json::Value s; s.kind = json::Value::Kind::Object;
    s.object["prompt_tokens"] = num(st.promptTokens);
    s.object["cached_tokens"] = num(st.cachedTokens);
    s.object["prefilled_tokens"] = num(st.prefilledTokens);
    s.object["output_tokens"] = num(st.outputTokens);
    s.object["prefill_chunks"] = num(st.prefillChunks);
    s.object["pipelined_steps"] = num(st.pipelinedSteps);
    s.object["sync_steps"] = num(st.syncSteps);
    s.object["sampled_steps"] = num(st.sampledSteps);
    s.object["state_restores"] = num(st.stateRestores);
    s.object["state_snapshots"] = num(st.stateSnapshots);
    s.object["ttft_ms"] = num(st.ttftMs());
    s.object["tpot_ms"] = num(st.tpotMs());
    s.object["prefill_tok_s"] = num(st.prefillTokPerS());
    s.object["media_tokens"] = num(st.mediaTokens);
    s.object["encoded_media"] = num(st.encodedMedia);
    o.object["stats"] = s;
    json::Value t; t.kind = json::Value::Kind::Object;
    const std::pair<const char*, uint64_t> stamps[] = {
        {"submit", st.t.submit}, {"rendered", st.t.rendered}, {"features", st.t.features}, {"encoded", st.t.encoded},
        {"tokenized", st.t.tokenized},
        {"prefill_done", st.t.prefillDone}, {"first_token", st.t.firstToken}, {"first_emit", st.t.firstEmit},
        {"last_emit", st.t.lastEmit}, {"done", st.t.done}};
    for (const auto& [k, v] : stamps) t.object[k] = num(static_cast<double>(v));
    o.object["stamps_ns"] = t;
    json::Value d; d.kind = json::Value::Kind::Array;
    for (auto& [tt, txt] : deltas) {
      json::Value e; e.kind = json::Value::Kind::Array;
      e.array.push_back(num(static_cast<double>(tt)));
      e.array.push_back(str(std::move(txt)));
      d.array.push_back(std::move(e));
    }
    o.object["deltas"] = d;
    const std::string js = json::dump(o, -1);
    out.bytes(js.data(), js.size());
    return Status::ok();
  }

  // STT_STREAM (S8): one whole real-time stream on the device through speech::StreamingTranscriber: the audio blob is
  // pushed in block_ms blocks paced at `speed` x real time (0 = unpaced), as a live source would deliver it; the reply
  // carries every update with the device's timings (arrival of its audio, end, lag).
  Status sttStream(In& in, Out& out) {
    const uint32_t id = in.get<uint32_t>();
    if (!in.ok) return Status::error("bad STT_STREAM");
    auto it = pipelines_.find(id);
    if (it == pipelines_.end()) return Status::error("unknown pipeline");
    auto req = json::parse(std::string_view(reinterpret_cast<const char*>(in.p), static_cast<size_t>(in.end - in.p)));
    if (!req) return Status::error("STT_STREAM: " + req.status().message());
    const json::Value& q = *req;
    Pipeline& pl = it->second;
    if (!pl.stt) {
      speech::LoadOptions lo;
      lo.device = speech::Device::Gpu;
      lo.warmup = false;
      lo.textModel = pl.model;
      auto st = speech::SpeechToText::load(pl.dir, lo);
      if (!st) return Status::error("STT_STREAM: " + st.status().message());
      pl.stt = st.take();
    }
    const std::string sha = q["blob"].asString();
    if (!validSha(sha)) return Status::error("STT_STREAM: bad audio blob sha");
    std::ifstream f(blobPath(sha), std::ios::binary | std::ios::ate);
    if (!f) return Status::error("STT_STREAM: audio blob missing (PUT_BLOB it first)");
    std::vector<float> pcm(static_cast<size_t>(f.tellg()) / sizeof(float));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(pcm.data()), static_cast<std::streamsize>(pcm.size() * sizeof(float)));
    const int rate = static_cast<int>(q["rate"].asInt(16000)), channels = static_cast<int>(q["channels"].asInt(1));
    if (rate <= 0 || channels <= 0) return Status::error("STT_STREAM: bad rate / channels");
    const double speed = q["speed"].asDouble(1.0), blockMs = q["block_ms"].asDouble(100.0);
    if (speed < 0 || blockMs <= 0) return Status::error("STT_STREAM: bad speed / block_ms");
    speech::StreamOptions so;
    so.chunkSeconds = q["chunk_s"].asDouble(2.0);
    so.unfixedChunks = static_cast<int>(q["unfixed_chunks"].asInt(2));
    so.unfixedTokens = static_cast<int>(q["unfixed_tokens"].asInt(5));
    if (q["language"].isString()) so.language = q["language"].asString();
    if (q["context"].isString()) so.context = q["context"].asString();
    so.maxNewTokens = static_cast<int>(q["max_new_tokens"].asInt(4096));
    const auto flag = [&](const char* k, bool d) { return q[k].kind == json::Value::Kind::Bool ? q[k].boolean : d; };
    so.keepTokenIds = flag("keep_token_ids", false);
    so.incrementalMel = flag("incremental_mel", true);
    so.windowReuse = flag("window_reuse", true);
    if (so.chunkSeconds <= 0) return Status::error("STT_STREAM: chunk_s must be > 0");
    auto num = [](double x) { json::Value v; v.kind = json::Value::Kind::Number; v.number = x; return v; };
    auto str = [](std::string x) { json::Value v; v.kind = json::Value::Kind::String; v.string = std::move(x); return v; };
    auto ids = [&](const std::vector<int32_t>& a) {
      json::Value v; v.kind = json::Value::Kind::Array;
      for (int32_t x : a) v.array.push_back(num(x));
      return v;
    };
    json::Value ups; ups.kind = json::Value::Kind::Array;
    speech::StreamingTranscriber tr(*pl.stt, so);
    const uint64_t t0 = text::nowNs();
    const auto msNow = [&] { return static_cast<double>(text::nowNs() - t0) / 1e6; };
    const auto record = [&](std::vector<speech::StreamUpdate>& us, double fallbackArrived) {
      for (auto& u : us) {
        const double done = msNow();
        const double arrived = speed > 0 ? static_cast<double>(u.samples) / 16.0 / speed : fallbackArrived;
        json::Value e; e.kind = json::Value::Kind::Object;
        e.object["chunk"] = num(u.chunk);
        e.object["samples"] = num(static_cast<double>(u.samples));
        json::Value b; b.kind = json::Value::Kind::Bool; b.boolean = u.final;
        e.object["final"] = b;
        e.object["prefix"] = str(u.prefix);
        e.object["raw"] = str(u.raw);
        e.object["text"] = str(u.text);
        e.object["stable"] = str(u.stableText);
        e.object["volatile"] = str(u.volatileText);
        e.object["language"] = str(u.language);
        e.object["prompt_tokens"] = num(u.promptTokens);
        e.object["generated"] = num(u.generated);
        e.object["stop"] = str(u.stop);
        if (so.keepTokenIds) e.object["prompt_ids"] = ids(u.promptIds), e.object["tokens"] = ids(u.tokens);
        e.object["ms"] = num(u.ms);
        e.object["mel_ms"] = num(u.melMs);
        e.object["windows"] = num(u.windows);
        e.object["encoded_windows"] = num(u.encodedWindows);
        e.object["cached_tokens"] = num(u.cachedTokens);
        e.object["arrived_ms"] = num(arrived);
        e.object["done_ms"] = num(done);
        e.object["lag_ms"] = num(std::max(0.0, done - arrived));
        ups.array.push_back(std::move(e));
      }
    };
    const size_t block = std::max<size_t>(1, static_cast<size_t>(rate * blockMs / 1000.0)) * static_cast<size_t>(channels);
    for (size_t at = 0; at < pcm.size(); at += block) {
      const size_t n = std::min(block, pcm.size() - at);
      if (speed > 0) {  // this block's audio "arrives" at its end time
        const double due = static_cast<double>((at + n) / static_cast<size_t>(channels)) * 1000.0 / rate / speed;
        const double now = msNow();
        if (due > now) std::this_thread::sleep_for(std::chrono::microseconds(static_cast<int64_t>((due - now) * 1000)));
      }
      const double arrived = msNow();
      auto us = tr.push(pcm.data() + at, n / static_cast<size_t>(channels), rate, channels);
      if (!us) return us.status();
      record(*us, arrived);
    }
    const double endArrived = msNow();
    auto fin = tr.finish();
    if (!fin) return fin.status();
    record(*fin, endArrived);
    json::Value o; o.kind = json::Value::Kind::Object;
    o.object["updates"] = ups;
    o.object["text"] = str(tr.text());
    o.object["language"] = str(tr.language());
    o.object["wall_ms"] = num(msNow());
    o.object["audio_ms"] = num(static_cast<double>(pcm.size() / static_cast<size_t>(channels)) * 1000.0 / rate);
    const std::string js = json::dump(o, -1);
    out.bytes(js.data(), js.size());
    return Status::ok();
  }

  Status handle(MsgType t, const std::vector<uint8_t>& payload, Out& out) {
    In in{payload.data(), payload.data() + payload.size()};
    switch (t) {
      case MsgType::Hello: {
        std::string info = opts_.deviceInfo ? opts_.deviceInfo() : opts_.deviceInfoJson;
        // Advertise the optional messages (clients of older servers see no "features").
        if (size_t close = info.rfind('}'); close != std::string::npos) {
          bool empty = info.find_first_not_of(" \t\n{", info.find('{') + 1) == close;
          // GPU identity (2026-11-30): every supported MTLGPUFamilyAppleN, counted upward past the known values (a probe
          // that stops at the newest enum it knows misreports newer GPUs), plus Metal4 / Mac2 / Common3 and the name.
          if (auto g = rt::GpuContext::shared(); g) {
            MTL::Device* dev = (*g)->device();
            std::string fams;
            for (int n = 1; n <= 20; ++n)
              if (dev->supportsFamily(static_cast<MTL::GPUFamily>(1000 + n))) fams += (fams.empty() ? "" : ",") + std::to_string(n);
            const char* nm = dev->name() ? dev->name()->utf8String() : "";
            info.insert(close, std::string(empty ? "" : ",") + "\"gpu_name\":\"" + nm + "\",\"gpu_apple_families\":[" + fams +
                               "],\"gpu_metal4\":" + (dev->supportsFamily(MTL::GPUFamilyMetal4) ? "true" : "false"));
            empty = false;
            close = info.rfind('}');
          }
          info.insert(close, std::string(empty ? "" : ",") + "\"features\":[\"profile\",\"gpu_inspect\",\"memory\",\"run2\",\"device_tensors\",\"split_models\",\"blobs\",\"blobs_query\",\"free_model\",\"memory_pressure\",\"pin_model\",\"runtime_options\",\"entries\",\"cb_times\",\"greedy\",\"greedy_tok\",\"text_pipeline\",\"text_media\",\"stt_stream\"]");
        }
        out.bytes(info.data(), info.size());
        return Status::ok();
      }
      case MsgType::HasBlob: {
        std::string sha(payload.begin(), payload.end());
        if (!validSha(sha)) return Status::error("bad sha");
        std::error_code ec;  // non-throwing overload (-fno-exceptions)
        out.put<uint8_t>(std::filesystem::exists(blobPath(sha), ec) ? 1 : 0);
        return Status::ok();
      }
      case MsgType::PutBlob: {
        if (payload.size() < 64) return Status::error("bad PUT_BLOB");
        std::string sha(payload.begin(), payload.begin() + 64);
        if (!validSha(sha)) return Status::error("bad sha");
        const uint8_t* data = payload.data() + 64;
        size_t n = payload.size() - 64;
        if (sha256Hex(data, n) != sha) return Status::error("blob hash mismatch");
        std::string tmp = blobPath(sha) + ".tmp";
        std::FILE* f = std::fopen(tmp.c_str(), "wb");
        if (!f) return Status::error("cannot write blob");
        bool ok = std::fwrite(data, 1, n, f) == n;
        ok = (std::fclose(f) == 0) && ok;
        if (!ok || std::rename(tmp.c_str(), blobPath(sha).c_str()) != 0) return Status::error("cannot store blob");
        return Status::ok();
      }
      case MsgType::LoadModel:
      case MsgType::LoadModelSplit: {
        // LoadModel: sha256hex of a whole .lkm blob. LoadModelSplit: sha256hex of the skeleton blob, u32 n, then n
        // sha256hex of the constants' blobs (readModelSplit: weights cached on the device independently of the
        // graph). Then, for both, optionally i32 gpu_replay (RuntimeOptions::gpuReplay: -1 env, 0 off, 1 on) and
        // u32 gpu_segments (0 = unchanged; else GpuContext::setMaxSegments, process-wide).
        const bool split = t == MsgType::LoadModelSplit;
        size_t head = 64;
        std::vector<std::string> constPaths;
        if (split) {
          if (payload.size() < 68) return Status::error("bad LOAD_MODEL_SPLIT");
          In cnt{payload.data() + 64, payload.data() + 68};
          const uint32_t n = cnt.get<uint32_t>();
          if (n > (payload.size() - 68) / 64) return Status::error("bad LOAD_MODEL_SPLIT");
          for (uint32_t i = 0; i < n; ++i) {
            std::string c(payload.begin() + 68 + 64 * i, payload.begin() + 68 + 64 * (i + 1));
            if (!validSha(c)) return Status::error("bad constant sha");
            constPaths.push_back(blobPath(c));
          }
          head = 68 + 64 * size_t(n);
        }
        // Optional tail: [i32 gpu_replay [u32 gpu_segments [u32 n, n x (u16 len, key, u16 len, value)]]] (the
        // settings: feature "runtime_options"; docs/runtime.md "Runtime options").
        if (payload.size() != head && payload.size() != head + 4 && payload.size() < head + 8)
          return Status::error("bad sha");
        std::string sha(payload.begin(), payload.begin() + 64);
        if (!validSha(sha)) return Status::error("bad sha");
        rt::RuntimeOptions ro;
        In opt{payload.data() + head, payload.data() + payload.size()};
        if (payload.size() >= head + 4) {
          const int32_t replay = opt.get<int32_t>();
          if (replay < -1 || replay > 1) return Status::error("bad LOAD_MODEL gpu_replay");
          ro.gpuReplay = replay;
        }
        if (payload.size() >= head + 8) {
          const uint32_t segs = opt.get<uint32_t>();
          if (segs > 4) return Status::error("bad LOAD_MODEL gpu_segments");
          if (segs) {
            auto g = rt::GpuContext::shared();
            if (!g) return g.status();
            (*g)->setMaxSegments(segs);
          }
        }
        if (payload.size() > head + 8) {
          const uint32_t n = opt.get<uint32_t>();
          if (n > 256) return Status::error("bad LOAD_MODEL settings");
          auto str = [&]() {
            const uint16_t len = opt.get<uint16_t>();
            const uint8_t* b = opt.take(len);
            return b ? std::string(reinterpret_cast<const char*>(b), len) : std::string();
          };
          for (uint32_t i = 0; i < n && opt.ok; ++i) {
            std::string k = str();
            std::string v = str();
            ro.settings[k] = v;
          }
          if (!opt.ok || opt.p != opt.end) return Status::error("bad LOAD_MODEL settings");
        }
        auto m = split ? readModelSplit(blobPath(sha), constPaths) : readModelFile(blobPath(sha));
        if (!m) return m.status();
        LK_RETURN_IF_ERROR(verifyModel(**m, VerifyOptions{true}));  // never execute unverified IR
        std::shared_ptr<Model> model(m.take());
        auto e = rt::Executable::create(model, {}, ro);
        if (!e) return e.status();
        uint32_t id = nextId_++;
        weights_[id] = Weights{constantPages(*model), 0};
        models_[id] = e.take();
        out.put<uint32_t>(id);
        return Status::ok();
      }
      case MsgType::Run: return run(in, out);
      case MsgType::Shutdown: return Status::ok();
      case MsgType::Profile: {
        uint32_t id = in.get<uint32_t>(), level = in.get<uint32_t>(), flags = in.get<uint32_t>();
        if (!in.ok) return Status::error("bad PROFILE");
        auto it = models_.find(id);
        if (it == models_.end()) return Status::error("unknown model id");
        it->second->setProfile(rt::ProfileOptions{static_cast<int>(level), (flags & 1) != 0});
        return Status::ok();
      }
      case MsgType::TakeProfile: {
        uint32_t id = in.get<uint32_t>();
        if (!in.ok) return Status::error("bad TAKE_PROFILE");
        auto it = models_.find(id);
        if (it == models_.end()) return Status::error("unknown model id");
        const std::string j = it->second->takeProfileJson();
        out.bytes(j.data(), j.size());
        return Status::ok();
      }
      case MsgType::GpuInspect: return gpuInspect(payload, out);
      case MsgType::Memory: return memory(payload, out);
      case MsgType::Blobs: return blobs(payload, out);
      case MsgType::FreeModel: return freeModel(payload);
      case MsgType::PinModel: return pinModel(in, out);
      case MsgType::CbTimes: {
        const uint8_t mode = in.get<uint8_t>();
        if (!in.ok || in.p != in.end || mode > 1) return Status::error("bad CB_TIMES");
        auto g = rt::GpuContext::shared();
        if (!g) return g.status();
        if (mode == 1) {
          (*g)->takeCommandBufferTimes();
          (*g)->setRecordCommandBufferTimes(true);
          cbWindows_.clear();
          cbRecording_ = true;
          cbCounts0_ = {(*g)->commits(), (*g)->residencyCommits(), (*g)->dispatchCount(), (*g)->barrierCount()};
          return Status::ok();
        }
        (*g)->commitAndWait();
        const auto cbs = (*g)->takeCommandBufferTimes();
        (*g)->setRecordCommandBufferTimes(false);
        cbRecording_ = false;
        const uint64_t c1[4] = {(*g)->commits(), (*g)->residencyCommits(), (*g)->dispatchCount(), (*g)->barrierCount()};
        auto pairs = [](const std::vector<std::pair<double, double>>& v) {
          std::string j = "[";
          char b[64];
          for (size_t i = 0; i < v.size(); ++i) {
            std::snprintf(b, sizeof b, "%s[%.9f,%.9f]", i ? "," : "", v[i].first, v[i].second);
            j += b;
          }
          return j + "]";
        };
        std::string j = "{\"windows\":" + pairs(cbWindows_) + ",\"cbs\":" + pairs(cbs) + ",\"counts\":[";
        for (int i = 0; i < 4; ++i) j += (i ? "," : "") + std::to_string(c1[i] - cbCounts0_[i]);
        j += "]}";
        out.bytes(j.data(), j.size());
        return Status::ok();
      }
      case MsgType::Entry: {
        const uint32_t id = in.get<uint32_t>();
        const uint16_t len = in.get<uint16_t>();
        const uint8_t* nb = in.take(len);
        if (!in.ok || !nb || in.p != in.end) return Status::error("bad ENTRY");
        auto it = models_.find(id);
        if (it == models_.end()) return Status::error("unknown model id");
        const std::string name(reinterpret_cast<const char*>(nb), len);
        rt::Executable* x = it->second->entry(name);
        if (!x) return Status::error("model " + std::to_string(id) + " has no entry point '" + name + "'");
        const uint32_t eid = nextId_++;
        models_[eid] = std::shared_ptr<rt::Executable>(it->second, x);  // aliasing: keeps the model alive
        out.put<uint32_t>(eid);
        return Status::ok();
      }
      case MsgType::Run2: return run2(in, out);
      case MsgType::Greedy: return greedy(in, out);
      case MsgType::GreedyTok: return greedyTok(in, out);
      case MsgType::LoadPipeline: return loadPipeline(payload, out);
      case MsgType::Generate: return generate(in, out);
      case MsgType::SttStream: return sttStream(in, out);
      case MsgType::FreePipeline: {
        const uint32_t id = in.get<uint32_t>();
        if (!in.ok || !pipelines_.erase(id)) return Status::error("unknown pipeline");
        return Status::ok();
      }
      case MsgType::AllocTensor: return allocTensor(in, out);
      case MsgType::WriteTensor: return writeTensor(in);
      case MsgType::ReadTensor: return readTensor(in, out);
      case MsgType::FreeTensor: return freeTensor(in);
    }
    return Status::error("unknown message type");
  }

  Status gpuInspect(const std::vector<uint8_t>& payload, Out& out) {
    if (payload.empty()) return Status::error("bad GPU_INSPECT");
    const bool wantArchive = payload[0] != 0;
    std::vector<std::string> names;
    std::string cur;
    for (size_t i = 1; i < payload.size(); ++i) {
      if (payload[i] == '\n') {
        if (!cur.empty()) names.push_back(cur);
        cur.clear();
      } else {
        cur += static_cast<char>(payload[i]);
      }
    }
    if (!cur.empty()) names.push_back(cur);
    // Metal function names: identifiers only (found by the protocol fuzz test: invalid UTF-8 made NSString nil and
    // Metal abort on newFunction(nil)).
    if (names.size() > 4096) return Status::error("too many function names");
    for (const std::string& nm : names) {
      if (nm.size() > 256) return Status::error("bad function name");
      for (char ch : nm)
        if (!((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '_'))
          return Status::error("bad function name");
    }
    const std::string archive = wantArchive ? opts_.blobDir + "/gpu_inspect.metallib-archive" : std::string();
    std::error_code ec;
    if (wantArchive) std::filesystem::remove(archive, ec);
    const std::string j = rt::gpuInspectJson(names, archive);
    out.put<uint64_t>(j.size());
    out.bytes(j.data(), j.size());
    if (wantArchive) {
      if (std::FILE* f = std::fopen(archive.c_str(), "rb")) {
        char buf[1 << 16];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) out.bytes(buf, n);
        std::fclose(f);
      }
    }
    return Status::ok();
  }

  // tensor := u32 dtype, u32 ndim, i64 shape[ndim], u64 nbytes, bytes. `data` points into `in` (no copy); scalars
  // (ndim 0) are copied into `scalar`.
  static Status parseTensor(In& in, rt::TensorView& v, int64_t& scalar) {
    const uint32_t rawDt = in.get<uint32_t>();  // checked before the cast: DType is 8 bits (256 would wrap to F32)
    uint32_t ndim = in.get<uint32_t>();
    if (!in.ok || ndim > 16 || rawDt > static_cast<uint32_t>(DType::Bool)) return Status::error("bad tensor header");
    v.dtype = static_cast<DType>(rawDt);
    v.shape.clear();
    for (uint32_t d = 0; d < ndim; ++d) v.shape.push_back(in.get<int64_t>());
    uint64_t nbytes = in.get<uint64_t>();
    if (!in.ok) return Status::error("truncated tensor header");
    uint64_t expect = 0;
    LK_RETURN_IF_ERROR(byteCount(v.dtype, v.shape, expect));
    // (a scalar's byte count is its dtype size; checked like any other shape)
    if (nbytes != expect) return Status::error("tensor byte count doesn't match its shape");
    const uint8_t* data = in.take(nbytes);
    if (!in.ok) return Status::error("truncated tensor");
    if (ndim == 0) {
      scalar = 0;
      std::memcpy(&scalar, data, std::min<uint64_t>(nbytes, 8));
      v.data = &scalar;
    } else {
      v.data = const_cast<uint8_t*>(data);
    }
    return Status::ok();
  }

  static Status byteCount(DType dt, const std::vector<int64_t>& shape, uint64_t& bytes) {
    bytes = dtypeSize(dt);
    for (int64_t d : shape) {
      if (d < 0 || (d && bytes > kMaxPayload / static_cast<uint64_t>(d))) return Status::error("bad tensor shape");
      bytes *= static_cast<uint64_t>(d);
    }
    return Status::ok();
  }

  // The inputs get an owned, page-aligned copy (made once, before the timed calls): with an owner, GPU models wrap
  // them with no copy (cached across the calls), as a Mac caller's numpy / torch inputs and the MLX Swift / ExecuTorch
  // harnesses' pre-built inputs are; without one every timed call copied them (MNIST B=1024: 3.2 MB per call).
  Status runCalls(rt::Executable& e, std::span<const rt::TensorView> in, uint32_t warmup, uint32_t iters,
                  std::vector<rt::OwnedTensor>& outs, std::vector<double>& times) {
    std::vector<rt::TensorView> views(in.begin(), in.end());
    for (rt::TensorView& v : views) {
      if (v.owner || v.mtlBuffer || v.shape.empty()) continue;
      size_t bytes = dtypeSize(v.dtype);
      for (int64_t d : v.shape) bytes *= static_cast<size_t>(d);
      if (bytes == 0) continue;
      void* mem = nullptr;
      if (posix_memalign(&mem, 16384, (bytes + 16383) / 16384 * 16384) != 0) return Status::error("out of memory");
      std::memcpy(mem, v.data, bytes);
      v.owner = std::shared_ptr<void>(mem, std::free);
      v.data = mem;
    }
    // Repeated calls write into the first call's output tensors (caller-provided outputs, bound in place) instead of
    // allocating and GPU-wrapping fresh ones every call (2026-12-01, L8.22: iPhone qkv 2048 [2048, 3072] f16 = 12 MB
    // per call; 0.195 ms from the call's start to the GPU's, MLX Swift's buffer cache reuses its output buffers and the
    // E2E session binds preallocated outputs). The returned tensors hold the last call's results.
    std::vector<rt::OwnedTensor> kept;
    std::vector<rt::TensorView> reuse;
    for (uint32_t r = 0; r < warmup + std::max<uint32_t>(iters, 1); ++r) {
      const double h0 = cbRecording_ && r >= warmup ? rt::GpuContext::hostTime() : 0.0;
      auto t0 = std::chrono::steady_clock::now();
      LK_RETURN_IF_ERROR(reuse.empty() ? e.run(views, outs) : e.run(views, outs, reuse));
      auto t1 = std::chrono::steady_clock::now();
      if (r >= warmup) times.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count());
      if (cbRecording_ && r >= warmup) cbWindows_.emplace_back(h0, rt::GpuContext::hostTime());
      if (reuse.empty() && !outs.empty()) {
        bool ok = true;
        for (const rt::OwnedTensor& o : outs) ok = ok && o.storage && o.storage->data;
        if (ok) {
          kept = outs;
          for (const rt::OwnedTensor& o : kept) {
            rt::TensorView v;
            v.data = o.data();
            v.dtype = o.dtype;
            v.shape = o.shape;
            v.mtlBuffer = o.storage->mtlBuffer;
            v.mtlOffset = o.byteOffset;
            v.owner = o.storage;
            reuse.push_back(std::move(v));
          }
        }
      }
    }
    if (!reuse.empty()) outs = kept;
    return Status::ok();
  }

  static void putTensor(Out& out, const rt::OwnedTensor& t) {
    out.put<uint32_t>(static_cast<uint32_t>(t.dtype));
    out.put<uint32_t>(static_cast<uint32_t>(t.shape.size()));
    size_t nbytes = dtypeSize(t.dtype);
    for (int64_t d : t.shape) {
      out.put<int64_t>(d);
      nbytes *= static_cast<size_t>(d);
    }
    out.put<uint64_t>(nbytes);
    out.bytes(t.data(), nbytes);
  }

  Status run(In& in, Out& out) {
    uint32_t id = in.get<uint32_t>(), warmup = in.get<uint32_t>(), iters = in.get<uint32_t>(),
             n = in.get<uint32_t>();
    if (!in.ok || n > 1024 || warmup > 100000 || iters > 100000) return Status::error("bad RUN");
    auto it = models_.find(id);
    if (it == models_.end()) return Status::error("unknown model id");
    std::vector<rt::TensorView> views(n);
    std::vector<int64_t> scalars(n);
    for (uint32_t i = 0; i < n; ++i) {
      LK_RETURN_IF_ERROR(mutableNeedsDeviceTensor(*it->second, i));
      LK_RETURN_IF_ERROR(parseTensor(in, views[i], scalars[i]));
    }
    std::vector<rt::OwnedTensor> outs;
    std::vector<double> times;
    LK_RETURN_IF_ERROR(runCalls(*it->second, views, warmup, iters, outs, times));
    out.put<uint32_t>(static_cast<uint32_t>(outs.size()));
    for (const rt::OwnedTensor& t : outs) putTensor(out, t);
    out.put<uint32_t>(static_cast<uint32_t>(times.size()));
    for (double t : times) out.put<double>(t);
    return Status::ok();
  }

  // ---- GREEDY: the e2e decode loop on the device (server.h)
  Status greedy(In& in, Out& out) {
    const uint32_t id = in.get<uint32_t>(), kvh = in.get<uint32_t>();
    int64_t tok = in.get<int64_t>(), pos = in.get<int64_t>();
    const uint32_t maxNew = in.get<uint32_t>(), d = in.get<uint32_t>(), ne = in.get<uint32_t>();
    if (!in.ok || ne > 64 || maxNew > 100000 || d == 0 || d > 65536) return Status::error("bad GREEDY");
    std::vector<int64_t> eos(ne);
    for (auto& e : eos) e = in.get<int64_t>();
    if (!in.ok) return Status::error("truncated GREEDY");
    auto it = models_.find(id);
    if (it == models_.end()) return Status::error("unknown model id");
    auto dt = tensors_.find(kvh);
    if (dt == tensors_.end()) return Status::error("unknown device tensor " + std::to_string(kvh));
    std::vector<uint16_t> dummy(d, 0);  // the audio rows input (no audio in a decode step): f16 zeros [1, D]
    std::vector<int64_t> toks{tok};
    std::vector<rt::OwnedTensor> outs;
    std::vector<double> times;
    const auto t0 = std::chrono::steady_clock::now();
    while (std::find(eos.begin(), eos.end(), tok) == eos.end() && toks.size() < maxNew) {
      int64_t ids[1] = {tok}, ps[1] = {pos};
      std::vector<rt::TensorView> views{
          rt::TensorView{ids, DType::I64, {1}}, rt::TensorView{dummy.data(), DType::F16, {1, int64_t(d)}},
          rt::TensorView{ps, DType::I64, {1}},
          rt::TensorView{dt->second.mem.get(), dt->second.dtype, dt->second.shape, nullptr, 0, dt->second.mem}};
      outs.clear();
      times.clear();
      LK_RETURN_IF_ERROR(runCalls(*it->second, views, 0, 1, outs, times));
      if (outs.empty() || outs[0].dtype != DType::F32) return Status::error("GREEDY: the model's first output must be f32 logits");
      const float* lg = static_cast<const float*>(outs[0].data());
      int64_t v = 1;
      for (int64_t s : outs[0].shape) v *= s;
      tok = std::max_element(lg, lg + v) - lg;
      toks.push_back(tok);
      ++pos;
    }
    const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
    out.put<uint32_t>(static_cast<uint32_t>(toks.size()));
    for (int64_t t : toks) out.put<int64_t>(t);
    out.put<double>(ns);
    return Status::ok();
  }

  // ---- GREEDY_TOK: the decode loop of a token-in / token-out graph on the device (server.h)
  Status greedyTok(In& in, Out& out) {
    const uint32_t id = in.get<uint32_t>(), kvh = in.get<uint32_t>();
    const int64_t first = in.get<int64_t>(), pos0 = in.get<int64_t>();
    const uint32_t maxNew = in.get<uint32_t>(), depth = in.get<uint32_t>(), ne = in.get<uint32_t>();
    if (!in.ok || ne > 64 || maxNew > 100000 || depth > 1) return Status::error("bad GREEDY_TOK");
    std::vector<int64_t> eos(ne);
    for (auto& e : eos) e = in.get<int64_t>();
    if (!in.ok) return Status::error("truncated GREEDY_TOK");
    auto it = models_.find(id);
    if (it == models_.end()) return Status::error("unknown model id");
    auto dt = tensors_.find(kvh);
    if (dt == tensors_.end()) return Status::error("unknown device tensor " + std::to_string(kvh));
    rt::GpuContext* g = nullptr;
    if (auto sh = rt::GpuContext::shared()) g = *sh;
    if (!g) return Status::error("GREEDY_TOK: no GPU");
    constexpr int K = 4;  // ring: K token slots, then K position slots
    auto ring = rt::allocateStorage(2 * K * 8, g);
    uint64_t kvOff = 0;
    auto kvs = rt::wrapStorage(dt->second.mem.get(), dt->second.bytes, dt->second.mem, g, kvOff);
    if (!ring || !ring->mtlBuffer || !kvs) return Status::error("GREEDY_TOK: GPU memory");
    auto slot = [&](int k) {
      rt::TensorView v{static_cast<char*>(ring->data) + 8 * k, DType::I64, {1}};
      v.mtlBuffer = ring->mtlBuffer, v.mtlOffset = 8 * static_cast<uint64_t>(k), v.owner = ring;
      return v;
    };
    rt::TensorView kv{static_cast<char*>(kvs->data) + kvOff, dt->second.dtype, dt->second.shape};
    kv.mtlBuffer = kvs->mtlBuffer, kv.mtlOffset = kvOff, kv.owner = kvs;
    auto* toks = static_cast<int64_t*>(ring->data);
    auto* poss = toks + K;
    rt::Executable& e = *it->second;
    std::vector<int64_t> res{first};
    std::array<uint64_t, K> tick{};
    auto enqueue = [&](int i) -> Status {  // step i reads token i - 1, writes token i
      poss[i % K] = pos0 + i - 1;
      const std::array<rt::TensorView, 3> ins{slot((i - 1) % K), slot(K + i % K), kv};
      const std::array<rt::TensorView, 1> outs{slot(i % K)};
      auto tk = e.runAsync(ins, outs);
      if (!tk) return tk.status();
      tick[i % K] = *tk;
      return Status::ok();
    };
    const auto stop = [&](int64_t t) { return std::find(eos.begin(), eos.end(), t) != eos.end() || res.size() >= maxNew; };
    toks[0] = first;
    const auto t0 = std::chrono::steady_clock::now();
    int next = 1;
    uint64_t last = 0;
    if (!stop(first)) {
      LK_RETURN_IF_ERROR(enqueue(next++));
      for (int i = 1;; ++i) {
        if (depth && next == i + 1 && res.size() + 1 < maxNew) LK_RETURN_IF_ERROR(enqueue(next++));
        LK_RETURN_IF_ERROR(e.wait(tick[i % K]));
        const int64_t t = toks[i % K];
        res.push_back(t);
        if (stop(t)) break;
        if (next == i + 1) LK_RETURN_IF_ERROR(enqueue(next++));
      }
      last = tick[(next - 1) % K];
    }
    const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
    if (last) LK_RETURN_IF_ERROR(e.wait(last));  // a queued step after the last token: finish it (not timed)
    out.put<uint32_t>(static_cast<uint32_t>(res.size()));
    for (int64_t t : res) out.put<int64_t>(t);
    out.put<double>(ns);
    return Status::ok();
  }

  // ---- RUN2: content-addressed and generated inputs, on-device comparisons (docs: server.h)

  // A blob holding one encoded tensor, read once and kept in a small in-memory cache (test inputs / references
  // are re-used across many runs).
  Expected<std::shared_ptr<const std::vector<uint8_t>>> tensorBlob(const std::string& sha) {
    if (!validSha(sha)) return Status::error("bad sha");
    if (auto it = tensorCache_.find(sha); it != tensorCache_.end()) return it->second;
    std::error_code ec;
    const auto size = std::filesystem::file_size(blobPath(sha), ec);
    if (ec) return Status::error("unknown blob " + sha.substr(0, 12));
    if (size > kMaxPayload) return Status::error("blob too large");
    auto bytes = std::make_shared<std::vector<uint8_t>>(static_cast<size_t>(size));
    std::FILE* f = std::fopen(blobPath(sha).c_str(), "rb");
    if (!f) return Status::error("cannot read blob");
    const bool ok = std::fread(bytes->data(), 1, bytes->size(), f) == bytes->size();
    std::fclose(f);
    if (!ok) return Status::error("cannot read blob");
    if (tensorCacheBytes_ + bytes->size() > (size_t(256) << 20)) {
      tensorCache_.clear();
      tensorCacheBytes_ = 0;
    }
    tensorCacheBytes_ += bytes->size();
    tensorCache_[sha] = bytes;
    return std::shared_ptr<const std::vector<uint8_t>>(bytes);
  }

  Status tensorFromBlob(const std::string& sha, std::vector<std::shared_ptr<const std::vector<uint8_t>>>& keep,
                        rt::TensorView& v, int64_t& scalar) {
    auto b = tensorBlob(sha);
    if (!b) return b.status();
    keep.push_back(*b);
    In bin{(*b)->data(), (*b)->data() + (*b)->size()};
    LK_RETURN_IF_ERROR(parseTensor(bin, v, scalar));
    if (bin.p != bin.end) return Status::error("tensor blob has trailing bytes");
    return Status::ok();
  }

  Status run2(In& in, Out& out) {
    const uint32_t id = in.get<uint32_t>(), warmup = in.get<uint32_t>(), iters = in.get<uint32_t>(),
                   flags = in.get<uint32_t>(), n = in.get<uint32_t>();
    if (!in.ok || n > 1024 || warmup > 100000 || iters > 100000) return Status::error("bad RUN2");
    auto it = models_.find(id);
    if (it == models_.end()) return Status::error("unknown model id");
    std::vector<rt::TensorView> views(n);
    std::vector<int64_t> scalars(n);
    std::vector<std::shared_ptr<const std::vector<uint8_t>>> keep;  // blob bytes the views point into
    std::vector<std::vector<uint8_t>> generated;
    for (uint32_t i = 0; i < n; ++i) {
      const uint8_t kind = in.get<uint8_t>();
      if (!in.ok) return Status::error("truncated RUN2 input");
      if (kind != 3) LK_RETURN_IF_ERROR(mutableNeedsDeviceTensor(*it->second, i));
      if (kind == 0) {
        LK_RETURN_IF_ERROR(parseTensor(in, views[i], scalars[i]));
      } else if (kind == 1) {
        const uint8_t* sha = in.take(64);
        if (!in.ok) return Status::error("truncated RUN2 input");
        LK_RETURN_IF_ERROR(tensorFromBlob(std::string(sha, sha + 64), keep, views[i], scalars[i]));
      } else if (kind == 2) {
        LK_RETURN_IF_ERROR(generateTensor(in, views[i], scalars[i], generated));
      } else if (kind == 3) {
        // A device tensor, bound in place: the view points at its memory, with its owner (runCalls never copies an
        // owned view; GPU models wrap it with no copy, cached across calls since the owner stays the same).
        const uint32_t h = in.get<uint32_t>();
        if (!in.ok) return Status::error("truncated RUN2 input");
        auto dt = tensors_.find(h);
        if (dt == tensors_.end()) return Status::error("unknown device tensor " + std::to_string(h));
        views[i] = rt::TensorView{dt->second.mem.get(), dt->second.dtype, dt->second.shape, nullptr, 0, dt->second.mem};
      } else {
        return Status::error("bad RUN2 input kind");
      }
    }
    struct Cmp {
      uint32_t out;
      uint8_t kind;
      uint32_t other;
      std::string sha;
      double rtol, atol;
    };
    const uint32_t nc = in.get<uint32_t>();
    if (!in.ok || nc > 1024) return Status::error("bad RUN2 comparisons");
    std::vector<Cmp> cmps(nc);
    for (Cmp& c : cmps) {
      c.out = in.get<uint32_t>();
      c.kind = in.get<uint8_t>();
      if (c.kind == 1) {
        const uint8_t* sha = in.take(64);
        if (sha) c.sha.assign(sha, sha + 64);
      } else if (c.kind == 3) {
        c.other = in.get<uint32_t>();
      } else {
        return Status::error("bad RUN2 comparison kind");
      }
      c.rtol = in.get<double>();
      c.atol = in.get<double>();
      if (!in.ok) return Status::error("truncated RUN2 comparison");
      if (!(c.rtol >= 0) || !(c.atol >= 0)) return Status::error("bad RUN2 tolerance");
    }
    std::vector<rt::OwnedTensor> outs;
    std::vector<double> times;
    LK_RETURN_IF_ERROR(runCalls(*it->second, views, warmup, iters, outs, times));
    if (flags & 1) {
      out.put<uint32_t>(static_cast<uint32_t>(outs.size()));
      for (const rt::OwnedTensor& t : outs) putTensor(out, t);
    } else {
      out.put<uint32_t>(0);
    }
    out.put<uint32_t>(nc);
    for (const Cmp& c : cmps) {
      if (c.out >= outs.size()) return Status::error("RUN2 comparison: no output " + std::to_string(c.out));
      const rt::OwnedTensor& got = outs[c.out];
      rt::TensorView ref;
      int64_t refScalar = 0;
      if (c.kind == 3) {
        if (c.other >= outs.size()) return Status::error("RUN2 comparison: no output " + std::to_string(c.other));
        ref = rt::TensorView{outs[c.other].data(), outs[c.other].dtype, outs[c.other].shape};
      } else {
        LK_RETURN_IF_ERROR(tensorFromBlob(c.sha, keep, ref, refScalar));
      }
      LK_RETURN_IF_ERROR(compare(c.out, got, ref, c.rtol, c.atol, out));
    }
    out.put<uint32_t>(static_cast<uint32_t>(times.size()));
    for (double t : times) out.put<double>(t);
    return Status::ok();
  }

  static Status compare(uint32_t index, const rt::OwnedTensor& got, const rt::TensorView& ref, double rtol, double atol,
                        Out& out) {
    uint64_t count = 1;
    for (int64_t d : got.shape) count *= static_cast<uint64_t>(d);
    uint64_t refCount = 1;
    for (int64_t d : ref.shape) refCount *= static_cast<uint64_t>(d);
    if (count != refCount || got.dtype != ref.dtype)
      return Status::error("RUN2 comparison of output " + std::to_string(index) + ": shape or dtype differs");
    auto at = [](DType dt, const void* p, uint64_t i) -> double {
      switch (dt) {
        case DType::F32: return static_cast<const float*>(p)[i];
        case DType::I32: return static_cast<const int32_t*>(p)[i];
        case DType::I64: return static_cast<double>(static_cast<const int64_t*>(p)[i]);
        case DType::U8: return static_cast<const uint8_t*>(p)[i];
        case DType::Bool: return static_cast<const uint8_t*>(p)[i];
        default: return 0;
      }
    };
    if (got.dtype != DType::F32 && got.dtype != DType::I32 && got.dtype != DType::I64 && got.dtype != DType::U8 &&
        got.dtype != DType::Bool)
      return Status::error(std::string("RUN2 comparison: unsupported dtype ") + dtypeName(got.dtype));
    uint64_t nonfinite = 0, mismatches = 0;
    int64_t worst = -1;
    double maxErr = 0, maxRef = 0, sse = 0, ssr = 0, worstExcess = -HUGE_VAL;
    for (uint64_t i = 0; i < count; ++i) {
      const double g = at(got.dtype, got.data(), i), r = at(ref.dtype, ref.data, i);
      if (!std::isfinite(g)) {
        ++nonfinite;
        if (!(std::isnan(g) && std::isnan(r)) && g != r) ++mismatches;
        continue;
      }
      const double e = std::fabs(g - r);
      maxErr = std::max(maxErr, e);
      maxRef = std::max(maxRef, std::fabs(r));
      sse += e * e;
      ssr += r * r;
      const double excess = e - (atol + rtol * std::fabs(r));
      if (excess > 0) ++mismatches;
      if (excess > worstExcess) worstExcess = excess, worst = static_cast<int64_t>(i);
    }
    out.put<uint32_t>(index);
    out.put<uint64_t>(count);
    out.put<uint64_t>(nonfinite);
    out.put<uint64_t>(mismatches);
    out.put<int64_t>(worst);
    out.put<double>(maxErr);
    out.put<double>(maxRef);
    out.put<double>(sse);
    out.put<double>(ssr);
    return Status::ok();
  }

  // Generated input: u32 dtype, u32 ndim, i64 shape[ndim], u64 seed, u32 dist, f64 a, f64 b.
  // dist 0 normal(mean a, std b), 1 uniform [a, b), 2 integers in [a, b). Element i uses the splitmix64 values of
  // seed + (2i + 1) * golden and seed + (2i + 2) * golden; python/lokinfer/remote.py `generate` is the same function.
  Status generateTensor(In& in, rt::TensorView& v, int64_t& scalar, std::vector<std::vector<uint8_t>>& store) {
    const uint32_t rawDt = in.get<uint32_t>(), ndim = in.get<uint32_t>();
    if (!in.ok || ndim > 16) return Status::error("bad generated tensor");
    std::vector<int64_t> shape(ndim);
    for (auto& d : shape) d = in.get<int64_t>();
    const uint64_t seed = in.get<uint64_t>();
    const uint32_t dist = in.get<uint32_t>();
    const double a = in.get<double>(), b = in.get<double>();
    if (!in.ok) return Status::error("truncated generated tensor");
    if (rawDt != static_cast<uint32_t>(DType::F32) && rawDt != static_cast<uint32_t>(DType::F16) &&
        rawDt != static_cast<uint32_t>(DType::I32) && rawDt != static_cast<uint32_t>(DType::I64))
      return Status::error("generated tensors are f32, f16, i32 or i64");
    if (dist > 2 || !std::isfinite(a) || !std::isfinite(b)) return Status::error("bad generated distribution");
    const auto dt = static_cast<DType>(rawDt);
    uint64_t bytes = 0;
    LK_RETURN_IF_ERROR(byteCount(dt, shape, bytes));
    if (bytes > (uint64_t(1) << 30)) return Status::error("generated tensor too large");
    if (dist == 2 && !(b > a && b - a < 9.0e15)) return Status::error("bad generated integer range");
    store.emplace_back(static_cast<size_t>(std::max<uint64_t>(bytes, 8)));
    uint8_t* p = store.back().data();
    const uint64_t count = bytes / dtypeSize(dt);
    constexpr uint64_t kGolden = 0x9E3779B97F4A7C15ull;
    auto mix = [](uint64_t z) {
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
      return z ^ (z >> 31);
    };
    for (uint64_t i = 0; i < count; ++i) {
      const double u1 = static_cast<double>(mix(seed + (2 * i + 1) * kGolden) >> 11) * 0x1.0p-53;
      double x;
      if (dist == 0) {
        const double u2 = static_cast<double>(mix(seed + (2 * i + 2) * kGolden) >> 11) * 0x1.0p-53;
        x = a + b * std::sqrt(-2.0 * std::log(1.0 - u1)) * std::cos(6.283185307179586 * u2);
      } else if (dist == 1) {
        x = a + (b - a) * u1;
      } else {
        x = std::floor(a) + std::floor(u1 * (std::floor(b) - std::floor(a)));
      }
      if (dt == DType::F32) reinterpret_cast<float*>(p)[i] = static_cast<float>(x);
      else if (dt == DType::F16) reinterpret_cast<__fp16*>(p)[i] = static_cast<__fp16>(static_cast<float>(x));  // kernel benches: random f16 weights made on the device (2026-12-10)
      else if (dt == DType::I32) reinterpret_cast<int32_t*>(p)[i] = static_cast<int32_t>(x);
      else reinterpret_cast<int64_t*>(p)[i] = static_cast<int64_t>(x);
    }
    v.dtype = dt;
    v.shape = shape;
    if (ndim == 0) {
      scalar = 0;
      std::memcpy(&scalar, p, dtypeSize(dt));
      v.data = &scalar;
    } else {
      v.data = p;
    }
    return Status::ok();
  }

  // A mutable exec arg (`buffer<...> mutable`) is written in place: on a copy of an inline / blob / generated input
  // the writes would be lost, so it must be a device tensor (RUN2 input kind 3).
  static Status mutableNeedsDeviceTensor(const rt::Executable& e, uint32_t i) {
    if (e.model().exec.isMutableArg(i))
      return Status::error("input " + std::to_string(i) + " is mutable: pass a device tensor");
    return Status::ok();
  }

  // ---- Device tensors (ALLOC_TENSOR / WRITE_TENSOR / READ_TENSOR / FREE_TENSOR): server-owned, zeroed,
  // page-aligned memory that RUN2 binds in place (mutable inputs such as a KV cache live here across calls).
  static constexpr uint64_t kMaxDeviceTensorBytes = uint64_t(4) << 30;  // all live device tensors together
  static constexpr size_t kMaxDeviceTensors = 4096;

  struct DeviceTensor {
    DType dtype;
    std::vector<int64_t> shape;
    uint64_t bytes;
    std::shared_ptr<void> mem;  // also the views' owner
  };

  // u32 dtype, u32 ndim, i64 shape[ndim] -> u32 handle
  Status allocTensor(In& in, Out& out) {
    const uint32_t rawDt = in.get<uint32_t>(), ndim = in.get<uint32_t>();
    if (!in.ok || ndim > 16 || rawDt > static_cast<uint32_t>(DType::Bool)) return Status::error("bad ALLOC_TENSOR");
    std::vector<int64_t> shape(ndim);
    for (auto& d : shape) d = in.get<int64_t>();
    if (!in.ok || in.p != in.end) return Status::error("bad ALLOC_TENSOR");
    const auto dt = static_cast<DType>(rawDt);
    uint64_t bytes = 0;
    LK_RETURN_IF_ERROR(byteCount(dt, shape, bytes));
    if (tensors_.size() >= kMaxDeviceTensors) return Status::error("too many device tensors");
    if (bytes > kMaxDeviceTensorBytes - deviceTensorBytes_) return Status::error("device tensors too large");
    // Anonymous pages: zeroed, page-aligned, committed only when touched; the length is a whole number of 16 KiB
    // pages so GPU models can wrap it with no copy.
    const size_t len = static_cast<size_t>((std::max<uint64_t>(bytes, 1) + 16383) / 16384 * 16384);
    void* p = ::mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (p == MAP_FAILED) return Status::error("out of memory");
    const uint32_t h = nextTensor_++;
    tensors_[h] = DeviceTensor{dt, std::move(shape), bytes, std::shared_ptr<void>(p, [len](void* q) { ::munmap(q, len); })};
    deviceTensorBytes_ += bytes;
    out.put<uint32_t>(h);
    return Status::ok();
  }

  Expected<DeviceTensor*> deviceTensor(In& in, const char* what) {
    const uint32_t h = in.get<uint32_t>();
    if (!in.ok) return Status::error(std::string("bad ") + what);
    auto it = tensors_.find(h);
    if (it == tensors_.end()) return Status::error("unknown device tensor " + std::to_string(h));
    return &it->second;
  }

  // Streaming helpers (payloads > kStreamMin): `left` bytes of the frame remain on fd. On an error after the header
  // the rest is drained so the stream stays in sync; alive = false when the client went away.
  bool drain(int fd, uint64_t left, bool& alive) {
    std::vector<uint8_t> buf(std::min<uint64_t>(left, kStreamChunk));
    while (left) {
      const size_t n = static_cast<size_t>(std::min<uint64_t>(left, buf.size()));
      if (!readAll(fd, buf.data(), n)) return alive = false;
      left -= n;
    }
    return true;
  }

  // PUT_BLOB: sha256hex(64), then the bytes -> written to blobDir/<sha>.tmp while hashed, renamed when they match.
  Status streamBlob(int fd, uint64_t len, bool& alive) {
    char shaBuf[64];
    if (len < 64 || !readAll(fd, shaBuf, 64)) return alive = false, Status::error("bad PUT_BLOB");
    uint64_t left = len - 64;
    const std::string sha(shaBuf, 64);
    if (!validSha(sha)) return drain(fd, left, alive), Status::error("bad sha");
    const std::string tmp = blobPath(sha) + ".tmp";
    std::FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return drain(fd, left, alive), Status::error("cannot write blob");
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    std::vector<uint8_t> buf(std::min<uint64_t>(left, kStreamChunk));
    bool ok = true;
    while (left) {
      const size_t n = static_cast<size_t>(std::min<uint64_t>(left, buf.size()));
      if (!readAll(fd, buf.data(), n)) {
        std::fclose(f);
        std::remove(tmp.c_str());
        alive = false;
        return Status::error("client gone");
      }
      CC_SHA256_Update(&ctx, buf.data(), static_cast<CC_LONG>(n));
      ok = ok && std::fwrite(buf.data(), 1, n, f) == n;
      left -= n;
    }
    ok = (std::fclose(f) == 0) && ok;
    unsigned char d[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(d, &ctx);
    static const char* hex = "0123456789abcdef";
    std::string got;
    for (unsigned char c : d) got += hex[c >> 4], got += hex[c & 15];
    if (got != sha) return std::remove(tmp.c_str()), Status::error("blob hash mismatch");
    if (!ok || std::rename(tmp.c_str(), blobPath(sha).c_str()) != 0) return std::remove(tmp.c_str()), Status::error("cannot store blob");
    return Status::ok();
  }

  // WRITE_TENSOR: u32 handle, u32 dtype, u32 ndim, i64 shape[ndim], u64 nbytes, bytes -> straight into the tensor.
  Status streamTensor(int fd, uint64_t len, bool& alive) {
    uint32_t hdr[3];
    if (len < sizeof hdr || !readAll(fd, hdr, sizeof hdr)) return alive = false, Status::error("bad WRITE_TENSOR");
    uint64_t left = len - sizeof hdr;
    const uint32_t ndim = hdr[2];
    if (ndim > 16 || left < 8ull * (ndim + 1)) return drain(fd, left, alive), Status::error("bad tensor header");
    std::vector<int64_t> shape(ndim);
    uint64_t nbytes = 0;
    if ((ndim && !readAll(fd, shape.data(), 8 * ndim)) || !readAll(fd, &nbytes, 8)) return alive = false, Status::error("client gone");
    left -= 8ull * (ndim + 1);
    auto it = tensors_.find(hdr[0]);
    if (it == tensors_.end()) return drain(fd, left, alive), Status::error("unknown device tensor " + std::to_string(hdr[0]));
    DeviceTensor& t = it->second;
    if (hdr[1] != static_cast<uint32_t>(t.dtype) || shape != t.shape)
      return drain(fd, left, alive), Status::error("WRITE_TENSOR: dtype or shape differs from the device tensor's");
    if (nbytes != t.bytes || left != nbytes)
      return drain(fd, left, alive), Status::error("tensor byte count doesn't match its shape");
    auto* dst = static_cast<uint8_t*>(t.mem.get());
    for (uint64_t got = 0; got < nbytes;) {
      const size_t n = static_cast<size_t>(std::min<uint64_t>(nbytes - got, kStreamChunk));
      if (!readAll(fd, dst + got, n)) return alive = false, Status::error("client gone");
      got += n;
    }
    return Status::ok();
  }

  // u32 handle, tensor (same dtype and shape) -> copied in
  Status writeTensor(In& in) {
    auto t = deviceTensor(in, "WRITE_TENSOR");
    if (!t) return t.status();
    rt::TensorView v;
    int64_t scalar = 0;
    LK_RETURN_IF_ERROR(parseTensor(in, v, scalar));
    if (in.p != in.end) return Status::error("WRITE_TENSOR has trailing bytes");
    if (v.dtype != (*t)->dtype || v.shape != (*t)->shape)
      return Status::error("WRITE_TENSOR: dtype or shape differs from the device tensor's");
    if ((*t)->bytes) std::memcpy((*t)->mem.get(), v.data, static_cast<size_t>((*t)->bytes));
    return Status::ok();
  }

  // u32 handle -> tensor
  Status readTensor(In& in, Out& out) {
    auto t = deviceTensor(in, "READ_TENSOR");
    if (!t) return t.status();
    if (in.p != in.end) return Status::error("bad READ_TENSOR");
    const DeviceTensor& d = **t;
    out.put<uint32_t>(static_cast<uint32_t>(d.dtype));
    out.put<uint32_t>(static_cast<uint32_t>(d.shape.size()));
    for (int64_t x : d.shape) out.put<int64_t>(x);
    out.put<uint64_t>(d.bytes);
    out.bytes(d.mem.get(), static_cast<size_t>(d.bytes));
    return Status::ok();
  }

  // u32 handle. The memory goes once nothing uses it (a GPU model keeps its no-copy wrap until it binds other memory).
  Status freeTensor(In& in) {
    const uint32_t h = in.get<uint32_t>();
    if (!in.ok || in.p != in.end) return Status::error("bad FREE_TENSOR");
    auto it = tensors_.find(h);
    if (it == tensors_.end()) return Status::error("unknown device tensor " + std::to_string(h));
    deviceTensorBytes_ -= it->second.bytes;
    tensors_.erase(it);
    if (auto g = rt::GpuContext::existing()) g->trim();
    return Status::ok();
  }

  // FREE_MODEL: u32 id. Frees one model of this connection now (the test harness frees each test's models: a long
  // --device=iphone session used to keep them all until disconnect and iOS killed LokiHost, 2026-11-06).
  Status freeModel(const std::vector<uint8_t>& payload) {
    In in{payload.data(), payload.data() + payload.size()};
    const uint32_t id = in.get<uint32_t>();
    if (!in.ok || in.p != in.end) return Status::error("bad FREE_MODEL");
    auto it = models_.find(id);
    if (it == models_.end()) return Status::error("unknown model " + std::to_string(id));
    if (auto g = rt::GpuContext::existing()) g->commitAndWait();
    weights_.erase(id);  // first: mode-3 buffers over the mapping go before it (munmap also drops mlocks)
    models_.erase(it);
    if (auto g = rt::GpuContext::existing()) g->trim();
    return Status::ok();
  }

  // PIN_MODEL: u32 id, u32 mode. Keeps a model's memory-mapped weights in RAM so a step never re-reads them from
  // flash under memory pressure (docs/todo.md "fc-thrashing"): 0 = munlock (back to plain file-backed pages),
  // 1 = madvise(MADV_WILLNEED) (read ahead now; no protection afterwards), 2 = mlock (wired: iOS can't evict them;
  // measured on the iPhone 2026-11-07: wired pages count in phys_footprint, i.e. against the app's jetsam limit).
  // 3 = GPU residency (gpuPin: a residency set of its own, requestResidency: Metal wires resident memory without
  // charging phys_footprint; the GPU graphs' weights, held resident by the queue's set while they run, never
  // thrashed under a 3.5 GB balloon). 0 also drops mode 3's set; mode 3 replaces an earlier mode-3 set.
  // -> JSON {"bytes", "resident", "locked", "error"} (error = the first failure's strerror, "" if none; locked = the
  // bytes this model has wired after the call, by mode 2 or 3).
  Status pinModel(In& in, Out& out) {
    const uint32_t id = in.get<uint32_t>(), mode = in.get<uint32_t>();
    if (!in.ok || in.p != in.end || mode > 3) return Status::error("bad PIN_MODEL");
    auto it = weights_.find(id);
    if (it == weights_.end()) return Status::error("unknown model " + std::to_string(id));
    Weights& w = it->second;
    std::string err;
    uint64_t total = 0, locked = 0;
    if (mode == 0 || mode == 3) {
      w.gpuPin.reset();
      if (mode == 0) w.locked = 0;
    }
    if (mode == 3) {
      for (const auto& r : w.ranges) total += r.second;
      w.gpuPin = gpuPin(w.ranges, err);
      w.locked = w.gpuPin ? total : 0;
    }
    for (const auto& [a, n] : mode == 3 ? decltype(w.ranges){} : w.ranges) {
      void* p = reinterpret_cast<void*>(a);
      total += n;
      int rc = 0;
      if (mode == 0) rc = ::munlock(p, n);
      else if (mode == 1) rc = ::madvise(p, n, MADV_WILLNEED);
      else if ((rc = ::mlock(p, n)) == 0) locked += n;
      if (rc != 0 && err.empty()) err = std::strerror(errno);
    }
    if (mode == 0) w.locked = 0;
    if (mode == 2) {
      if (!err.empty()) {  // all or nothing: a partial lock would only hide the failure
        for (const auto& [a, n] : w.ranges) ::munlock(reinterpret_cast<void*>(a), n);
        locked = 0;
      }
      w.locked = locked;
    }
    const std::string j = "{\"bytes\":" + std::to_string(total) + ",\"resident\":" + std::to_string(residentBytes(w.ranges)) +
                          ",\"locked\":" + std::to_string(w.locked) + ",\"error\":\"" + err + "\"}";
    out.bytes(j.data(), j.size());
    return Status::ok();
  }

  // BLOBS: u8 mode, u32 n, n x sha256hex. Reports the store ({"count","bytes"}, content blobs only: files named by a
  // valid sha256, plus leftover ".tmp" uploads) after mode 1 removed every such file not in the list (keep list) or
  // mode 2 removed the listed blobs ({"removed","removed_bytes"}); mode 0 only reports. Mode 3 answers "which of these
  // are stored" in one round trip: n bytes, 1 / 0 (a cached model load was 226 HAS_BLOB round trips); feature
  // "blobs_query" (added after "blobs": a server with "blobs" alone rejects mode 3). Loaded models keep working: their mmaps outlive the unlinked files. The
  // phone accumulates superseded weights and whole-model blobs across sessions (2026-11-06: ~8 GB).
  Status blobs(const std::vector<uint8_t>& payload, Out& out) {
    if (payload.size() < 5) return Status::error("bad BLOBS");
    In in{payload.data(), payload.data() + payload.size()};
    const uint8_t mode = in.get<uint8_t>();
    if (mode > 3) return Status::error("bad BLOBS mode");
    const bool clear = mode != 0;
    const uint32_t n = in.get<uint32_t>();
    if (!in.ok || n > (payload.size() - 5) / 64 || payload.size() != 5 + size_t(n) * 64)
      return Status::error("bad BLOBS");
    if (mode == 3) {
      std::vector<uint8_t> have(n);
      for (uint32_t i = 0; i < n; ++i) {
        std::string sha(reinterpret_cast<const char*>(payload.data()) + 5 + i * 64, 64);
        std::error_code e;
        have[i] = validSha(sha) && std::filesystem::exists(blobPath(sha), e) ? 1 : 0;
      }
      out.bytes(have.data(), have.size());
      return Status::ok();
    }
    std::unordered_set<std::string> listed;
    for (uint32_t i = 0; i < n; ++i) listed.emplace(reinterpret_cast<const char*>(payload.data()) + 5 + i * 64, 64);
    uint64_t count = 0, bytes = 0, removed = 0, removedBytes = 0;
    std::error_code ec;
    std::vector<std::filesystem::path> doomed;
    for (auto it = std::filesystem::directory_iterator(opts_.blobDir, ec);
         !ec && it != std::filesystem::directory_iterator(); it.increment(ec)) {
      const std::string name = it->path().filename().string();
      const bool tmp = name.size() == 68 && name.compare(64, 4, ".tmp") == 0 && validSha(name.substr(0, 64));
      if (!tmp && !validSha(name)) continue;
      std::error_code e2;
      const uint64_t sz = it->file_size(e2);
      if (e2) continue;
      if ((mode == 1 && (tmp || !listed.count(name))) || (mode == 2 && listed.count(name))) {
        doomed.push_back(it->path());
        removedBytes += sz;
        ++removed;
      } else {
        bytes += sz;
        ++count;
      }
    }
    for (const auto& p : doomed) std::filesystem::remove(p, ec);
    if (clear) {
      tensorCache_.clear();
      tensorCacheBytes_ = 0;
    }
    std::string json = "{\"count\":" + std::to_string(count) + ",\"bytes\":" + std::to_string(bytes) +
                       ",\"removed\":" + std::to_string(removed) + ",\"removed_bytes\":" + std::to_string(removedBytes) + "}";
    out.bytes(json.data(), json.size());
    return Status::ok();
  }

  // MEMORY: process memory (task_vm_info) and the Metal device's allocated size, as JSON.
  Status memory(const std::vector<uint8_t>& payload, Out& out) {
    if (!payload.empty()) return Status::error("bad MEMORY");
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS)
      return Status::error("task_info failed");
    const std::string j = "{\"phys_footprint\":" + std::to_string(info.phys_footprint) +
                          ",\"phys_footprint_peak\":" + std::to_string(info.ledger_phys_footprint_peak) +
                          ",\"resident\":" + std::to_string(info.resident_size) +
                          ",\"resident_peak\":" + std::to_string(info.resident_size_peak) +
                          ",\"gpu_allocated\":" + std::to_string(rt::gpuAllocatedBytes()) +
                          ",\"models\":" + std::to_string(models_.size()) +
                          ",\"device_tensors\":" + std::to_string(tensors_.size()) +
                          ",\"device_tensor_bytes\":" + std::to_string(deviceTensorBytes_) + pressureJson() + "}";
    out.bytes(j.data(), j.size());
    return Status::ok();
  }

  // MEMORY's pressure fields (feature "memory_pressure"): what the client needs to tell "the phone is short of RAM"
  // from a slow kernel. available = os_proc_available_memory() (iOS: bytes left before this app's jetsam limit; -1
  // on macOS); pressure = the system level from the dispatch memory-pressure source ("normal" / "warn" /
  // "critical") and pressure_events (warn / critical notifications so far); pageins = this process's page-ins so
  // far (task_events_info: a mapped weight re-read from flash is one; diff around a timed region: 0 when warm);
  // weights / weights_resident = the loaded models' mapped constants and how much of them is in RAM (mincore; a
  // CPU and a GPU graph over the same blobs count twice), weights_locked = bytes wired by PIN_MODEL; system_* =
  // host_statistics64 pages in bytes (free, the file-backed cache, the compressor's).
  std::string pressureJson() {
    auto& pm = PressureMonitor::get();
    int64_t avail = -1;
#if TARGET_OS_IPHONE
    avail = static_cast<int64_t>(os_proc_available_memory());
#endif
    task_events_info_data_t ev{};
    mach_msg_type_number_t evCount = TASK_EVENTS_INFO_COUNT;
    uint64_t pageins = 0;
    if (task_info(mach_task_self(), TASK_EVENTS_INFO, reinterpret_cast<task_info_t>(&ev), &evCount) == KERN_SUCCESS)
      pageins = static_cast<uint64_t>(ev.pageins);
    uint64_t wBytes = 0, wRes = 0, wLocked = 0;
    for (const auto& [id, w] : weights_) {
      for (const auto& r : w.ranges) wBytes += r.second;
      wRes += residentBytes(w.ranges);
      wLocked += w.locked;
    }
    std::string sys;
    vm_statistics64_data_t vs{};
    mach_msg_type_number_t vsCount = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vs), &vsCount) ==
        KERN_SUCCESS) {
      const uint64_t pg = static_cast<uint64_t>(vm_kernel_page_size);
      sys = ",\"system_free\":" + std::to_string(uint64_t(vs.free_count) * pg) +
            ",\"system_file_backed\":" + std::to_string(uint64_t(vs.external_page_count) * pg) +
            ",\"system_compressor\":" + std::to_string(uint64_t(vs.compressor_page_count) * pg) +
            ",\"system_wired\":" + std::to_string(uint64_t(vs.wire_count) * pg);
    }
    return ",\"available\":" + std::to_string(avail) + ",\"pressure\":\"" + PressureMonitor::name(pm.level.load()) +
           "\",\"pressure_events\":" + std::to_string(pm.events.load()) + ",\"pageins\":" + std::to_string(pageins) +
           ",\"page_size\":" + std::to_string(getpagesize()) + ",\"weights\":" + std::to_string(wBytes) +
           ",\"weights_resident\":" + std::to_string(wRes) + ",\"weights_locked\":" + std::to_string(wLocked) + sys;
  }

  std::unordered_map<std::string, std::shared_ptr<const std::vector<uint8_t>>> tensorCache_;
  size_t tensorCacheBytes_ = 0;

 public:
  // A client's models and device tensors end with its connection (2026-11-06: they used to accumulate across
  // clients; with Qwen3-ASR's activation arenas, a test run + a bench on the phone ran into GPU timeouts). Model and
  // tensor ids are never reused, so a stale id from an earlier client fails cleanly. The blob store stays.
  size_t endClient() {
    const size_t n = models_.size() + tensors_.size();
    if (auto g = rt::GpuContext::existing()) g->commitAndWait();
    weights_.clear();
    models_.clear();
    tensors_.clear();
    deviceTensorBytes_ = 0;
    if (auto g = rt::GpuContext::existing()) g->trim();  // the freed buffers leave the residency set now
    return n;
  }

 private:
  const ServerOptions& opts_;
  // shared: an entry point's id (ENTRY) aliases its model's executable and keeps it alive
  std::unordered_map<uint32_t, std::shared_ptr<rt::Executable>> models_;
  struct Pipeline {
    std::shared_ptr<text::TextModel> model;
    std::unordered_map<uint32_t, std::unique_ptr<text::Session>> sessions;
    std::string dir;                             // the model folder (links to the blobs)
    std::unique_ptr<speech::SpeechToText> stt;   // STT_STREAM: on the same TextModel, made on first use
  };
  std::unordered_map<uint32_t, Pipeline> pipelines_;
  int fd_ = -1;  // the connection being served (GENERATE watches it for CANCEL / disconnect)
  bool cbRecording_ = false;  // CB_TIMES: host windows of the timed iterations + command-buffer times
  std::vector<std::pair<double, double>> cbWindows_;
  std::array<uint64_t, 4> cbCounts0_{};
  struct Weights {
    std::vector<std::pair<uintptr_t, size_t>> ranges;  // the model's mapped constants, page-aligned
    uint64_t locked = 0;                               // bytes wired by PIN_MODEL mode 2 / 3
    std::unique_ptr<GpuPinSet> gpuPin;                 // mode 3's residency set
  };
  std::unordered_map<uint32_t, Weights> weights_;
  uint32_t nextId_ = 1;
  std::unordered_map<uint32_t, DeviceTensor> tensors_;
  uint64_t deviceTensorBytes_ = 0;
  uint32_t nextTensor_ = 1;
};

}  // namespace

Status serveConnection(int fd, const ServerOptions& opts) {
  Session session(opts);
  session.serve(fd);
  return Status::ok();
}

Status runServer(const ServerOptions& opts) {
  // A server outlives its pipes: on the iPhone stdout goes to `devicectl --console`, whose connection can drop while
  // the app keeps running; the next "client connected" printf then raised SIGPIPE and killed LokiHost (2026-11-14:
  // "App terminated due to signal 13" in the console, then a phone bench saw "connection reset by peer"). Ignore it
  // process-wide: a write to a dead pipe / socket returns EPIPE instead (sockets also keep SO_NOSIGPIPE below).
  std::signal(SIGPIPE, SIG_IGN);
  std::error_code ec;
  std::filesystem::create_directories(opts.blobDir, ec);
  int one = 1, zero = 0;
  auto listenOn = [&]() -> int {
    int s = ::socket(AF_INET6, SOCK_STREAM, 0);
    if (s < 0) return -1;
    ::setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    ::setsockopt(s, IPPROTO_IPV6, IPV6_V6ONLY, &zero, sizeof zero);  // dual-stack
    sockaddr_in6 addr{};
    addr.sin6_family = AF_INET6;
    addr.sin6_port = htons(opts.port);
    addr.sin6_addr = in6addr_any;
    if (::bind(s, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0 || ::listen(s, 4) != 0) {
      ::close(s);
      return -1;
    }
    return s;
  };
  int fd = listenOn();
  if (fd < 0) return Status::error("cannot listen on port " + std::to_string(opts.port));
  if (opts.verbose) std::printf("lokinfer remote executor listening on [::]:%u\n", opts.port), std::fflush(stdout);
  // One session at a time, the NEWEST client wins: an acceptor thread keeps accepting while a session runs; a new
  // client shuts the running session's socket down (its blocked recv returns, the session ends and frees its models)
  // and is served next. 2026-11-29 full test: a USB cable re-plug reset the CoreDevice tunnel mid-run; the client
  // reconnected over the new tunnel, but the server sat in the old session (its peer silently gone) and the new
  // connection waited in the listen backlog: the phone pytest hung for minutes per test.
  std::mutex m;
  std::condition_variable cv;
  std::deque<int> pending;
  int active = -1;
  std::atomic<bool> stopping{false};
  std::thread acceptor([&] {
    while (!stopping) {
      int c = ::accept(fd, nullptr, nullptr);
      if (stopping) {
        if (c >= 0) ::close(c);
        break;
      }
      if (c < 0) {
        if (errno == EINTR || errno == ECONNABORTED) continue;
        // The listening socket itself is dead: iOS defuncts a backgrounded app's sockets (2026-11-29, full test:
        // LokiHost alive, port 47800 refused, `continue` spun on the failing accept forever and a phone pytest hung in
        // its reconnect loop). Re-create the listener (back off while the port is not yet bindable).
        const int err = errno;
        std::printf("accept failed (errno %d: %s): re-listening\n", err, std::strerror(err)), std::fflush(stdout);
        ::close(fd);
        for (int ms = 100; !stopping; ms = std::min(ms * 2, 2000)) {
          fd = listenOn();
          if (fd >= 0) break;
          std::this_thread::sleep_for(std::chrono::milliseconds(ms));
        }
        if (opts.verbose) std::printf("lokinfer remote executor listening on [::]:%u\n", opts.port), std::fflush(stdout);
        continue;
      }
      ::setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
      // A client that vanishes without closing (Mac asleep, tunnel reset) must not wedge the session either:
      // keepalive probes find a dead peer in ~25 s; writing to a closed peer returns an error instead of SIGPIPE.
      int idle = 10, intvl = 5, cnt = 3;
      ::setsockopt(c, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
      ::setsockopt(c, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof one);
      ::setsockopt(c, IPPROTO_TCP, TCP_KEEPALIVE, &idle, sizeof idle);
      ::setsockopt(c, IPPROTO_TCP, TCP_KEEPINTVL, &intvl, sizeof intvl);
      ::setsockopt(c, IPPROTO_TCP, TCP_KEEPCNT, &cnt, sizeof cnt);
      std::lock_guard<std::mutex> lk(m);
      for (int old : pending) ::close(old);  // never-served older clients are stale too
      pending.clear();
      if (active >= 0) {
        if (opts.verbose) std::printf("%s new client: ending the current session\n", logStamp().c_str()), std::fflush(stdout);
        ::shutdown(active, SHUT_RDWR);
      }
      pending.push_back(c);
      cv.notify_one();
    }
  });
  bool keepGoing = true;
  {
    Session session(opts);
    while (keepGoing) {
      int c;
      {
        std::unique_lock<std::mutex> lk(m);
        cv.wait(lk, [&] { return !pending.empty(); });
        c = pending.front();
        pending.pop_front();
        active = c;
      }
      if (opts.verbose) std::printf("%s client connected\n", logStamp().c_str()), std::fflush(stdout);
      keepGoing = session.serve(c);
      {
        std::lock_guard<std::mutex> lk(m);
        active = -1;
      }
      ::close(c);
      const size_t freed = session.endClient();
      if (opts.verbose) std::printf("%s client disconnected (%zu models / tensors freed)\n", logStamp().c_str(), freed), std::fflush(stdout);
    }
  }
  // SHUTDOWN: stop the acceptor (closing the listening socket makes its accept return)
  stopping = true;
  ::shutdown(fd, SHUT_RDWR);
  ::close(fd);
  acceptor.join();
  {
    std::lock_guard<std::mutex> lk(m);
    for (int c : pending) ::close(c);
  }
  return Status::ok();
}

}  // namespace lk::remote
