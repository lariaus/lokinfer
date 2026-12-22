// lokinfer-server: an OpenAI-compatible chat-completions server (docs/impl-notes/lokinfer-server-s2.md; design:
// docs/impl-notes/lokinfer-serve-research.md). Phase S2 serves the mock model only (no GPU): --mock [SCRIPT.json].
// Not to be confused with lokinfer-serve (tools/lokinfer_serve.cpp, the remote executor).
//
//   lokinfer-server --mock tests/data/server/pi_loop.json --port 8080
//
// Routes: POST /v1/chat/completions (stream and non-stream), GET /v1/models, GET /health, GET /lk/stats (queue, slots,
// recent cancellations with their stamps, allocation count), POST /lk/ids (a chat body -> its prompt ids). Request
// extensions (benchmarks): lk_stamps (": lk_t" event stamps), lk_return_ids (": lk_output_ids" before [DONE]). Binds 127.0.0.1 by default. stdout: one ready line
// "lokinfer-server listening on http://HOST:PORT" (port 0 picks a free port); logs go to stderr. Exit 2: bad arguments.
#include <signal.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <string>

#include <new>

#include "httplib.h"
#include "lokinfer/server/engine.h"
#include "lokinfer/server/mock.h"
#include "lokinfer/server/openai.h"
#include "lokinfer/server/text_engine.h"

using namespace lk;
using namespace lk::server;

// Allocation counter (S3 "allocations per token"): every global operator new, reported in /lk/stats as "allocs".
// One relaxed atomic add per allocation; malloc calls made directly (C code, the OS) are not counted.
static std::atomic<uint64_t> gAllocs{0};
static void* countedAlloc(std::size_t n) {
  gAllocs.fetch_add(1, std::memory_order_relaxed);
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
static void* countedAlignedAlloc(std::size_t n, std::align_val_t al) {
  gAllocs.fetch_add(1, std::memory_order_relaxed);
  void* p = nullptr;
  if (posix_memalign(&p, std::max(sizeof(void*), static_cast<std::size_t>(al)), n ? n : 1) != 0) throw std::bad_alloc();
  return p;
}
void* operator new(std::size_t n) { return countedAlloc(n); }
void* operator new[](std::size_t n) { return countedAlloc(n); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept {
  gAllocs.fetch_add(1, std::memory_order_relaxed);
  return std::malloc(n ? n : 1);
}
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept {
  gAllocs.fetch_add(1, std::memory_order_relaxed);
  return std::malloc(n ? n : 1);
}
void* operator new(std::size_t n, std::align_val_t al) { return countedAlignedAlloc(n, al); }
void* operator new[](std::size_t n, std::align_val_t al) { return countedAlignedAlloc(n, al); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }

namespace {

const char* kUsage = R"(usage: lokinfer-server (--model DIR|ID | --mock [SCRIPT.json]) [options]

  --mock [FILE]          serve the mock model (a script: include/lokinfer/server/mock.h; no file: echo replies)
  --model DIR|ID         a lokinfer text model folder, or an id under ~/.cache/lokinfer/models/
  --ctx-size N           --model: KV capacity per slot in tokens (default: the folder's e2e_options.json)
  --tool-format F        --model: override the manifest's tool_format (gemma4, hermes_json, llama3_json, mistral, none)
  --host HOST            bind address (default 127.0.0.1)
  --port N               port (default 8080; 0 = any free port)
  --model-id ID          the model id reported and expected (default: the model's)
  --slots N              cached conversation slots (default 2)
  --threads N            HTTP worker threads (default 16)
  --max-queue N          queued + running requests before 503 (default 64)
  --reasoning-key KEY    delta / message field of the reasoning text: reasoning_content (default) or reasoning
  --poll-ms MS           disconnect check interval for open requests (default 2)
  --mock-token-ms MS     override the script's per-token delay
  --mock-prefill-us US   override the script's per-prompt-token prefill delay
  --verbose              (default) one timing line per request on stderr
)";

[[noreturn]] void usageError(const std::string& msg) {
  std::fprintf(stderr, "lokinfer-server: %s\n\n%s", msg.c_str(), kUsage);
  std::exit(2);
}

struct Args {
  bool mock = false;
  std::string script, modelDir, host = "127.0.0.1", modelId, reasoningKey = "reasoning_content";
  std::string toolFormat;
  int port = 8080, slots = 2, threads = 16, maxQueue = 64, ctxSize = 0;
  double pollMs = 2, tokenMs = -1, prefillUs = -1;
  bool verbose = false;
};

Args parseArgs(int argc, char** argv) {
  Args a;
  auto value = [&](int& i) -> std::string {
    if (i + 1 >= argc) usageError(std::string("missing value for ") + argv[i]);
    return argv[++i];
  };
  auto number = [&](int& i) -> double {
    const std::string f = argv[i], v = value(i);
    char* end = nullptr;
    const double d = std::strtod(v.c_str(), &end);
    if (v.empty() || *end) usageError("not a number for " + f + ": " + v);
    return d;
  };
  for (int i = 1; i < argc; ++i) {
    const std::string f = argv[i];
    if (f == "-h" || f == "--help") {
      std::fputs(kUsage, stdout);
      std::exit(0);
    } else if (f == "--mock") {
      a.mock = true;
      if (i + 1 < argc && argv[i + 1][0] != '-') a.script = argv[++i];
    } else if (f == "--model") a.modelDir = value(i);
    else if (f == "--ctx-size") a.ctxSize = static_cast<int>(number(i));
    else if (f == "--tool-format") a.toolFormat = value(i);
    else if (f == "--host") a.host = value(i);
    else if (f == "--port") a.port = static_cast<int>(number(i));
    else if (f == "--model-id") a.modelId = value(i);
    else if (f == "--slots") a.slots = static_cast<int>(number(i));
    else if (f == "--threads") a.threads = static_cast<int>(number(i));
    else if (f == "--max-queue") a.maxQueue = static_cast<int>(number(i));
    else if (f == "--reasoning-key") a.reasoningKey = value(i);
    else if (f == "--poll-ms") a.pollMs = number(i);
    else if (f == "--mock-token-ms") a.tokenMs = number(i);
    else if (f == "--mock-prefill-us") a.prefillUs = number(i);
    else if (f == "--verbose") a.verbose = true;
    else usageError("unknown option " + f);
  }
  if (a.mock == !a.modelDir.empty()) usageError("one of --model or --mock is required");
  if (a.reasoningKey != "reasoning_content" && a.reasoningKey != "reasoning")
    usageError("--reasoning-key: reasoning_content or reasoning");
  if (a.slots < 1 || a.threads < 2 || a.maxQueue < 1 || a.pollMs <= 0) usageError("invalid --slots / --threads / ...");
  return a;
}

void sendError(httplib::Response& res, const ApiError& e) {
  res.status = e.status;
  res.set_content(errorBody(e), "application/json");
}

thread_local std::mt19937_64 tRng{std::random_device{}() ^
                                  static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count())};

void cancelJob(Job& job) {
  if (job.cancel.load()) return;
  job.cancelNs = text::nowNs();
  job.cancel = true;
  { std::lock_guard<std::mutex> lk(job.mu); }  // a waiter between its predicate check and its wait sees the flag
  job.cv.notify_all();
}

// Disconnect detection for every open request in one thread: each poll interval (only while requests are open) it
// asks each request's socket whether the client is gone, and cancels that job (waking its HTTP thread and, at the next
// token or prefill chunk, the engine). HTTP threads wait on their job without a timeout: a timed wait per stream cost
// the token path +70 us p50 at a 10 ms token pace (148 vs 77 us; docs/impl-notes/lokinfer-server-s2.md).
class Watcher {
 public:
  explicit Watcher(std::chrono::microseconds poll) : poll_(poll), thread_([this] { loop(); }) {}
  ~Watcher() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    thread_.join();
  }
  uint64_t add(std::shared_ptr<Job> job, std::function<bool()> closed) {
    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t id = ++next_;
    entries_.push_back({id, std::move(job), std::move(closed)});
    cv_.notify_all();
    return id;
  }
  void remove(uint64_t id) {
    std::lock_guard<std::mutex> lk(mu_);  // also waits out a check in progress (loop holds mu_ while checking)
    entries_.erase(std::remove_if(entries_.begin(), entries_.end(), [&](const Entry& e) { return e.id == id; }),
                   entries_.end());
  }

 private:
  struct Entry {
    uint64_t id;
    std::shared_ptr<Job> job;
    std::function<bool()> closed;
  };
  void loop() {
    std::unique_lock<std::mutex> lk(mu_);
    while (!stop_) {
      cv_.wait(lk, [&] { return stop_ || !entries_.empty(); });
      if (stop_) break;
      for (auto& e : entries_)  // under mu_: remove() cannot return while a request's closed() runs
        if (!e.job->cancel.load() && !e.job->done && e.closed()) cancelJob(*e.job);
      cv_.wait_for(lk, poll_, [&] { return stop_; });
    }
  }
  std::chrono::microseconds poll_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::vector<Entry> entries_;
  uint64_t next_ = 0;
  bool stop_ = false;
  std::thread thread_;
};

struct WatchScope {  // unregisters on every exit path
  Watcher& w;
  uint64_t id;
  ~WatchScope() { w.remove(id); }
};

struct Server {
  Args args;
  std::unique_ptr<Watcher> watcher;
  std::shared_ptr<Model> model;
  std::unique_ptr<ServeEngine> engine;
  std::string modelId;
  int64_t startTime = 0;
  std::atomic<uint64_t> requests{0};

  // Takes the job's pending events, waiting (untimed) until there are some, the job is done or it was cancelled.
  static void take(Job& job, std::vector<Job::Out>& out, bool& done) {
    std::unique_lock<std::mutex> lk(job.mu);
    job.cv.wait(lk, [&] { return !job.events.empty() || job.done || job.cancel.load(); });
    out.swap(job.events);
    done = job.done;
  }

  // One line per request on stderr, like llama-server's timing lines: prefill rate over the uncached prompt tokens,
  // decode ms per token and tok/s. Always on (--verbose is accepted for older command lines).
  void log(const Job& job, const char* kind) {
    const Usage& u = job.usage;
    const int pn = u.promptTokens - u.cachedTokens, dn = u.completionTokens;
    std::fprintf(stderr,
                 "[lokinfer-server] %s slot=%d prompt=%d cached=%d completion=%d finish=%s%s queue=%.0fms | "
                 "prefill %.0f ms, %.1f tok/s | decode %.0f ms, %.1f ms/tok, %.1f tok/s\n",
                 kind, job.slot, u.promptTokens, u.cachedTokens, dn, finishReasonName(job.finish),
                 job.cancelled ? " (cancelled)" : job.error ? " (error)" : "", u.queueMs, u.promptMs,
                 u.promptMs > 0 ? 1000.0 * pn / u.promptMs : 0.0, u.predictedMs, dn > 0 ? u.predictedMs / dn : 0.0,
                 u.predictedMs > 0 ? 1000.0 * dn / u.predictedMs : 0.0);
  }

  void chat(const httplib::Request& req, httplib::Response& res) {
    ++requests;
    auto body = json::parse(req.body);
    if (!body.isOk()) return sendError(res, badRequest("invalid JSON body: " + body.status().message()));
    ChatRequest cr;
    if (auto e = parseChatRequest(*body, cr)) return sendError(res, *e);
    if (cr.user.empty()) cr.user = req.get_header_value("X-Session-Id");
    auto ids = model->renderIds(cr.messages, cr.tools, cr.templateKwargs);
    if (!ids.isOk()) return sendError(res, badRequest("chat template: " + ids.status().message(), "messages"));
    const int ctx = model->info().ctxSize;
    if (static_cast<int>(ids->size()) + 1 > ctx) return sendError(res, contextOverflow(static_cast<int>(ids->size()), ctx));

    auto job = std::make_shared<Job>();
    job->promptIds = ids.take();
    job->messages = std::move(cr.messages);
    job->maxTokens = cr.maxTokens;
    job->ignoreEos = cr.ignoreEos;
    job->cachePrompt = cr.cachePrompt;
    // llama3_json has no call marker (a call is a reply that is a JSON object): parse it only when the request has tools
    job->parseTools = cr.toolChoice != ToolChoice::None &&
                      (model->info().output.tools != text::ToolFormat::Llama3Json || cr.tools.isArray());
    job->stop = cr.stop;
    job->temperature = cr.temperature;
    job->topP = cr.topP;
    job->minP = cr.minP;
    job->topK = cr.topK;
    job->seed = cr.seed;
    job->user = cr.user;
    job->returnIds = (*body)["lk_return_ids"].kind == json::Value::Kind::Bool && (*body)["lk_return_ids"].boolean;
    if (!engine->submit(job)) {
      ApiError e;
      e.status = 503;
      e.type = "server_error";
      e.message = "the server is busy (request queue full), retry later";
      return sendError(res, e);
    }

    ResponseCtx rc;
    rc.id = newCompletionId(tRng);
    rc.created = static_cast<int64_t>(std::time(nullptr));
    rc.model = cr.model.empty() ? modelId : cr.model;
    rc.reasoningKey = args.reasoningKey;
    rc.usageNull = cr.includeUsage;
    const bool stamps = (*body)["lk_stamps"].kind == json::Value::Kind::Bool && (*body)["lk_stamps"].boolean;

    if (!cr.stream) {
      WatchScope ws{*watcher, watcher->add(job, [&req] { return req.is_connection_closed(); })};
      std::vector<Job::Out> evs;
      MessageAccumulator acc;
      bool done = false;
      while (!done) {
        take(*job, evs, done);
        if (!done && job->cancel.load()) {  // the client left: wait for the engine to let go of the job
          std::unique_lock<std::mutex> lk(job->mu);
          job->cv.wait(lk, [&] { return job->done; });
          log(*job, "chat(non-stream, client gone)");
          return;
        }
        for (auto& o : evs) acc.add(o.event, o.event.kind == text::OutputEvent::Kind::ToolBegin ? newToolCallId(tRng) : "");
        evs.clear();
      }
      log(*job, "chat");
      if (job->cancelled) return;
      if (job->error) return sendError(res, *job->error);
      res.set_content(completionBody(rc, acc, job->finish, job->usage), "application/json");
      return;
    }

    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");
    const bool includeUsage = cr.includeUsage;
    res.set_chunked_content_provider(
        "text/event-stream",
        [this, job, rc, stamps, includeUsage, &req](size_t, httplib::DataSink& sink) -> bool {
          WatchScope ws{*watcher, watcher->add(job, [&req] { return req.is_connection_closed(); })};
          std::string buf;
          appendRoleChunk(rc, buf);
          if (!sink.write(buf.data(), buf.size())) {
            cancelJob(*job);
            return false;
          }
          std::vector<Job::Out> evs;
          bool done = false;
          while (true) {
            take(*job, evs, done);
            if (!done && job->cancel.load()) return false;  // the client is gone (watcher) or the server stops
            const uint64_t woke = stamps ? text::nowNs() : 0;
            buf.clear();
            for (auto& o : evs) {
              if (stamps) {  // no temporary string: the per-token path stays allocation-free on our side
                char st[64];
                const int n = std::snprintf(st, sizeof st, ": lk_t %llu %llu\n", static_cast<unsigned long long>(o.ns),
                                            static_cast<unsigned long long>(woke));
                buf.append(st, static_cast<size_t>(n));
              }
              appendEventChunk(rc, o.event,
                               o.event.kind == text::OutputEvent::Kind::ToolBegin ? newToolCallId(tRng) : "", buf);
            }
            evs.clear();
            if (done) {
              if (job->error) {
                appendErrorEvent(*job->error, buf);
              } else if (!job->cancelled) {
                appendFinishChunk(rc, job->finish, buf);
                if (includeUsage) appendUsageChunk(rc, job->usage, buf);
                if (job->returnIds) {  // an SSE comment: invisible to clients that did not ask
                  buf += ": lk_output_ids ";
                  for (size_t i = 0; i < job->outputIds.size(); ++i) {
                    if (i) buf += ',';
                    buf += std::to_string(job->outputIds[i]);
                  }
                  buf += "\n";
                }
                buf += kDone;
              }
            }
            if (!buf.empty() && !sink.write(buf.data(), buf.size())) {
              cancelJob(*job);
              return false;
            }
            if (done) {
              log(*job, "chat(stream)");
              sink.done();
              return true;
            }
          }
        },
        [job](bool success) {  // the stream ended (or never started): a running job must not outlive it
          if (!success) cancelJob(*job);
        });
  }

  // POST /lk/ids: a chat request body -> {"ids": [...]}, the prompt ids the server would prefill (E2E gate 1).
  void ids(const httplib::Request& req, httplib::Response& res) {
    auto body = json::parse(req.body);
    if (!body.isOk()) return sendError(res, badRequest("invalid JSON body: " + body.status().message()));
    ChatRequest cr;
    if (auto e = parseChatRequest(*body, cr)) return sendError(res, *e);
    auto ids = model->renderIds(cr.messages, cr.tools, cr.templateKwargs);
    if (!ids.isOk()) return sendError(res, badRequest("chat template: " + ids.status().message(), "messages"));
    std::string o = "{\"ids\":[";
    for (size_t i = 0; i < ids->size(); ++i) {
      if (i) o += ',';
      o += std::to_string((*ids)[i]);
    }
    o += "]}";
    res.set_content(o, "application/json");
  }

  std::string statsJson() const {
    EngineStats s = engine->stats();
    std::string o = "{\"model\":\"" + modelId + "\",\"requests\":" + std::to_string(requests.load()) +
                    ",\"queued\":" + std::to_string(s.queued) + ",\"running\":" + std::to_string(s.running) +
                    ",\"completed\":" + std::to_string(s.completed) + ",\"cancelled\":" + std::to_string(s.cancelled) +
                    ",\"failed\":" + std::to_string(s.failed) + ",\"slots\":[";
    for (size_t i = 0; i < s.slots.size(); ++i) {
      if (i) o += ',';
      o += "{\"cached_tokens\":" + std::to_string(s.slots[i].cachedTokens) +
           ",\"last_used_ns\":" + std::to_string(s.slots[i].lastUsedNs) + "}";
    }
    o += "],\"cancels\":[";
    for (size_t i = 0; i < s.cancels.size(); ++i) {
      if (i) o += ',';
      o += "{\"cancel_ns\":" + std::to_string(s.cancels[i].cancelNs) + ",\"stop_ns\":" +
           std::to_string(s.cancels[i].stopNs) + ",\"tokens_after_cancel\":" +
           std::to_string(s.cancels[i].tokensAfterCancel) + "}";
    }
    o += "],\"allocs\":" + std::to_string(gAllocs.load(std::memory_order_relaxed)) +
         ",\"now_ns\":" + std::to_string(text::nowNs()) + "}";
    return o;
  }
};

std::atomic<httplib::Server*> gServer{nullptr};
void onSignal(int) {
  if (auto* s = gServer.load()) s->stop();
}

Expected<std::shared_ptr<Model>> makeMockScript(const Args& a) {
  json::Value script;
  if (!a.script.empty()) {
    auto s = json::parseFile(a.script);
    if (!s.isOk()) usageError("mock script " + a.script + ": " + s.status().message());
    script = s.take();
  } else {
    script.kind = json::Value::Kind::Object;
  }
  auto setNum = [&](const char* k, double v) {
    json::Value n;
    n.kind = json::Value::Kind::Number;
    n.number = v;
    if (!script.object.count(k)) script.order.push_back(k);
    script.object[k] = n;
  };
  if (a.tokenMs >= 0) setNum("token_delay_ms", a.tokenMs);
  if (a.prefillUs >= 0) setNum("prefill_us_per_token", a.prefillUs);
  return makeMockModel(script);
}

}  // namespace

int main(int argc, char** argv) {
  Args a = parseArgs(argc, argv);
  signal(SIGPIPE, SIG_IGN);

  Expected<std::shared_ptr<Model>> model = Status::error("no model");
  if (!a.modelDir.empty()) {
    TextModelOptions to;
    to.ctxSize = a.ctxSize;
    to.toolFormat = a.toolFormat;
    to.modelId = a.modelId;
    const auto t0 = std::chrono::steady_clock::now();
    model = loadTextModel(a.modelDir, to);
    if (!model.isOk()) {
      std::fprintf(stderr, "lokinfer-server: --model %s: %s\n", a.modelDir.c_str(), model.status().message().c_str());
      return 1;
    }
    std::fprintf(stderr, "lokinfer-server: loaded %s (ctx %d, tool_format %s, decode batch %d) in %.1f s\n",
                 (*model)->info().id.c_str(), (*model)->info().ctxSize,
                 text::toolFormatName((*model)->info().output.tools), (*model)->info().decodeBatch,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  } else {
    model = makeMockScript(a);
    if (!model.isOk()) usageError(model.status().message());
  }

  Server srv;
  srv.args = a;
  srv.model = *model;
  srv.modelId = a.modelId.empty() ? srv.model->info().id : a.modelId;
  srv.startTime = static_cast<int64_t>(std::time(nullptr));
  EngineOptions eo;
  eo.slots = a.slots;
  eo.maxQueue = a.maxQueue;
  srv.engine = std::make_unique<ServeEngine>(srv.model, eo);
  srv.watcher = std::make_unique<Watcher>(std::chrono::microseconds(static_cast<int64_t>(a.pollMs * 1000)));

  httplib::Server http;
  http.set_tcp_nodelay(true);
  const int threads = a.threads;
  http.new_task_queue = [threads] { return new httplib::ThreadPool(static_cast<size_t>(threads)); };
  http.set_payload_max_length(64u << 20);
  http.set_keep_alive_timeout(30);
  http.set_keep_alive_max_count(1000000);  // default 100: a long agent session would reconnect every 100 turns
  http.set_read_timeout(600);
  http.set_write_timeout(600);

  http.Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) { srv.chat(req, res); });
  http.Post("/chat/completions", [&](const httplib::Request& req, httplib::Response& res) { srv.chat(req, res); });
  http.Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
    res.set_content(modelsBody({srv.modelId}, srv.startTime), "application/json");
  });
  http.Get("/health", [&](const httplib::Request&, httplib::Response& res) {
    res.set_content("{\"status\":\"ok\"}", "application/json");
  });
  http.Post("/lk/ids", [&](const httplib::Request& req, httplib::Response& res) { srv.ids(req, res); });
  http.Get("/lk/stats", [&](const httplib::Request&, httplib::Response& res) {
    res.set_content(srv.statsJson(), "application/json");
  });
  http.set_error_handler([](const httplib::Request&, httplib::Response& res) {
    if (!res.body.empty()) return;
    ApiError e;
    e.status = res.status;
    e.type = res.status == 404 ? "not_found_error" : "invalid_request_error";
    e.message = res.status == 404 ? "no such route" : "request error";
    res.set_content(errorBody(e), "application/json");
  });

  int port = a.port;
  if (port == 0) {
    port = http.bind_to_any_port(a.host);
    if (port <= 0) {
      std::fprintf(stderr, "lokinfer-server: cannot bind %s\n", a.host.c_str());
      return 1;
    }
  } else if (!http.bind_to_port(a.host, port)) {
    std::fprintf(stderr, "lokinfer-server: cannot bind %s:%d\n", a.host.c_str(), port);
    return 1;
  }
  gServer = &http;
  signal(SIGINT, onSignal);
  signal(SIGTERM, onSignal);
  std::printf("lokinfer-server listening on http://%s:%d (model %s, %d slots)\n", a.host.c_str(), port,
              srv.modelId.c_str(), a.slots);
  std::fflush(stdout);
  http.listen_after_bind();
  gServer = nullptr;
  srv.engine->shutdown();
  return 0;
}
