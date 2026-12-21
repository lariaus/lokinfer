// lokinfer-server engine (docs/impl-notes/lokinfer-server-s2.md; design: docs/impl-notes/lokinfer-serve-research.md
// sections 4.5, 9.2): a Model (the real text pipeline from S4 on, or the mock) with N slots (one conversation's KV
// each), a FIFO of jobs and exactly one engine thread that runs them. Per generated id the engine thread runs the
// OutputParser and the stop strings and appends events to the job's channel; HTTP threads only serialize and write.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "lokinfer/server/openai.h"
#include "lokinfer/text/output_parser.h"
#include "lokinfer/text/pipeline.h"

namespace lk::server {

struct ModelInfo {
  std::string id;
  int ctxSize = 0;
  std::vector<int32_t> stopIds;  // end of generation (EOS, end of turn, Gemma 4's <|tool_response>)
  text::OutputFormat output;     // tool-call + reasoning markers
  int decodeBatch = 1;           // decoding slots one forward can run (a decode_b<n> graph; 1: none)
};

// One generation on a slot.
struct SlotRequest {
  std::vector<int32_t> promptIds;
  const json::Value* messages = nullptr;  // the normalized request messages (informational: the mock's script matches
                                          // on them; the real pipeline generates from promptIds only)
  int maxTokens = -1;                     // -1: until a stop id or the context end
  bool ignoreEos = false;
  bool keepCache = true;                  // reuse the slot's KV by longest common prefix
  double temperature = -1, topP = -1, minP = -1;
  int topK = -1;
  std::optional<uint64_t> seed;
  const std::atomic<bool>* cancel = nullptr;  // checked once per token and between prefill chunks
  std::function<bool(int32_t id)> onToken;    // every generated id (stop ids too); false = stop now
};

struct SlotResult {
  text::Finish finish = text::Finish::None;  // Eos (a stop id), Length, Context, Interrupt (onToken false / cancel)
  int32_t stopId = -1;
  int cachedTokens = 0, prefilledTokens = 0, outputTokens = 0;
  uint64_t prefillDoneNs = 0;  // nowNs() when the prefill finished
  std::string error;           // finish Error: the message (a mock fault, a GPU error)
};

// One conversation's cache. A generation runs step by step (S5): begin(), then step() until done() (each step is a
// prefill chunk or one decode step; the request's onToken runs inside), then result(). The engine thread interleaves
// the steps of several slots.
class Slot {
 public:
  virtual ~Slot() = default;
  // How many leading ids of `ids` the slot's KV could keep (after the model's ring / state rules); no work.
  virtual size_t reusablePrefix(const std::vector<int32_t>& ids) const = 0;
  virtual size_t cachedTokens() const = 0;
  // Starts a generation (prefix reuse decided here). The request must stay alive until done(). An error ends it at
  // once (done(), result().finish Error).
  virtual void begin(const SlotRequest& req) = 0;
  virtual bool prefilling() const = 0;
  virtual bool done() const = 0;
  // One prefill chunk of at most maxPrefill ids (0: the model's own chunk), or one decode step.
  virtual void step(int maxPrefill) = 0;
  virtual SlotResult result() = 0;  // after done()
  // begin + step until done (tests, one-request callers).
  SlotResult generate(const SlotRequest& req) {
    begin(req);
    while (!done()) step(0);
    return result();
  }
  virtual void reset() = 0;
  // Makes this slot's cache the first n cached ids of `src` (lk::text::Session::copyPrefixFrom); returns the count
  // copied (0: not supported by the model's cache layout).
  virtual size_t copyPrefixFrom(const Slot& src, size_t n) {
    (void)src, (void)n;
    return 0;
  }
};

// Where a job runs (ServeEngine::chooseSlot): its slot, and optionally a prefix to copy into it first from another slot.
struct SlotChoice {
  int slot = 0;
  int copyFrom = -1;  // >= 0: copy the first copyTokens cached ids of that slot into `slot` before the prefill
  size_t copyTokens = 0;
};

class Model {
 public:
  virtual ~Model() = default;
  virtual const ModelInfo& info() const = 0;
  virtual const text::Vocab& vocab() const = 0;
  // Chat template + tokenizer: the prompt ids of a request. Thread-safe (HTTP threads call it concurrently).
  virtual Expected<std::vector<int32_t>> renderIds(const json::Value& messages, const json::Value& tools,
                                                   const json::Value& templateKwargs) const = 0;
  virtual std::unique_ptr<Slot> newSlot() = 0;
  // One decode step for each of these slots (all decoding, distinct). Default: their own steps one after the other; a
  // model with a batched decode graph runs them as one forward (S5.4).
  virtual void decodeStep(const std::vector<Slot*>& slots) {
    for (Slot* s : slots) s->step(0);
  }
};

// One request in flight: inputs (set before submit), the cancel flag (HTTP side) and the output channel (engine side).
struct Job {
  // inputs
  std::vector<int32_t> promptIds;
  json::Value messages;
  int maxTokens = -1;
  bool ignoreEos = false, cachePrompt = true, parseTools = true;
  std::vector<std::string> stop;
  double temperature = -1, topP = -1, minP = -1;
  int topK = -1;
  std::optional<uint64_t> seed;
  std::string user;  // slot-affinity key
  bool returnIds = false;  // record the generated ids in outputIds (request extension lk_return_ids, E2E gates)

  std::atomic<bool> cancel{false};
  std::atomic<uint64_t> cancelNs{0};  // when the HTTP side set `cancel` (nowNs)

  // channel (guarded by mu)
  std::mutex mu;
  std::condition_variable cv;
  struct Out {
    text::OutputEvent event;
    uint64_t ns = 0;  // engine-side time the event was produced (nowNs)
  };
  std::vector<Out> events;  // not yet taken by the HTTP side
  std::vector<int32_t> outputIds;  // returnIds: every generated id (stop ids excluded); read once `done`
  bool started = false;     // the engine picked the job (prefill begins)
  bool done = false;
  bool cancelled = false;   // ended by `cancel`
  std::optional<ApiError> error;
  FinishReason finish = FinishReason::Stop;
  Usage usage;

  uint64_t submitNs = 0, startNs = 0, prefillDoneNs = 0, endNs = 0;
  int slot = -1;
  size_t copiedTokens = 0;  // prefix ids copied into the slot from another one before the prefill (chooseSlot)
  int tokensAfterCancel = 0;  // ids generated after cancelNs (engine side)
};

struct EngineOptions {
  int slots = 2;
  int maxQueue = 64;  // queued + running jobs; more: submit() fails (HTTP 503)
  // Tool calls are released only when closed: a call cut off by max_tokens / the context is never sent (a coding
  // agent must not run a partial edit). Decided by the main session for S3; the user may revisit.
  bool holdToolCalls = true;
  double minReuseFraction = 0.10;  // a slot is picked by reuse only if it keeps >= this share of the prompt
  // Prefill chunk cap while other slots are decoding (S5: vLLM's decode-first steps with a prefill token budget,
  // llama.cpp's n_ubatch): each chunk stalls the decoding streams for its forward; alone, a prompt uses the model's
  // full chunk.
  int prefillChunkWhileDecoding = 512;
  // Warm = the new prompt keeps the slot's last prompt up to its last warmTailIds ids: a template may render the
  // generation prompt differently from the same turn in history (Gemma 4's empty thought channel: 4 ids). Larger
  // values take another conversation's slot when its user turn is short (S5: 16 did, with an 11-id question).
  int warmTailIds = 4;
};

struct CancelRecord {
  uint64_t cancelNs = 0, stopNs = 0;
  int tokensAfterCancel = 0;
};

struct EngineStats {
  int queued = 0, running = 0;
  uint64_t completed = 0, cancelled = 0, failed = 0;
  struct SlotInfo {
    size_t cachedTokens = 0;
    uint64_t lastUsedNs = 0;
    std::string user;
  };
  std::vector<SlotInfo> slots;
  std::vector<CancelRecord> cancels;  // the last 64
};

class ServeEngine {
 public:
  ServeEngine(std::shared_ptr<Model> model, EngineOptions opts);
  ~ServeEngine();
  const Model& model() const { return *model_; }
  // Queues a job (false: the queue is full).
  bool submit(const std::shared_ptr<Job>& job);
  EngineStats stats() const;
  void shutdown();

  // Which slot a prompt goes to (exposed for tests; S5, docs/impl-notes/lokinfer-server-s5.md), among the idle slots
  // (a busy one can still be a copy source):
  // - the `user` key's slot;
  // - warm: the slot with the longest reusable prefix when it covers >= minReuseFraction of the prompt (llama.cpp's
  //   --slot-prompt-similarity) and the prompt of the slot's last request up to its last warmTailIds ids (the same
  //   conversation: the new prompt diverges only in that request's generation-prompt tail or later; another
  //   conversation that shares a system prompt diverges before);
  // - cold: an empty slot: a live conversation is never cut while a slot is free; no empty slot: the similar slot
  //   (reused in place, llama.cpp's rule), else the least recently used one. When the job's prefill starts, a prefix
  //   it shares with another slot (>= minReuseFraction of the prompt, longer than its own slot's) is copied in instead
  //   of prefilled (copyFrom here: the source as the slots are now).
  SlotChoice chooseSlot(const Job& job) const;
  int pickSlot(const Job& job) const { return chooseSlot(job).slot; }

 private:
  struct Active;
  void loop();
  bool start(const std::shared_ptr<Job>& job);  // false: no idle slot (the job stays queued)
  void beginPrefill(Active& a);
  void finish(Active& a);


  std::shared_ptr<Model> model_;
  EngineOptions opts_;
  std::vector<std::unique_ptr<Slot>> slots_;
  std::vector<uint64_t> lastUsed_;
  std::vector<std::string> slotUser_;
  std::vector<size_t> slotPrompt_;  // the prompt length of each slot's last request (0: none / copied prefix)
  std::vector<size_t> slotCached_;  // the slots' cached token counts, for stats() (engine thread writes, under mu_)
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::shared_ptr<Job>> queue_;
  std::vector<std::unique_ptr<Active>> active_;  // engine thread only
  std::vector<char> busy_;                       // per slot (engine thread writes, under mu_)
  int running_ = 0;
  bool stop_ = false;
  std::FILE* trace_ = nullptr;  // LOKINFER_SERVER_TRACE=<file>: per-round JSON lines (engine thread)
  uint64_t completed_ = 0, cancelled_ = 0, failed_ = 0;
  std::deque<CancelRecord> cancels_;
  std::thread thread_;
};

}  // namespace lk::server
