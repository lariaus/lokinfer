// The E2E text pipeline (docs/impl-notes/llama3-e2e-plan.md; design: docs/how-to-port-transformer-model-details.md,
// "The Generation Loop"): a text model folder (manifest "lokinfer-text/1": tokenizer, chat template, stop ids, the
// prefill + token-in/token-out decode graphs) -> messages or raw text in, streamed text out, with the measurement
// stamps the E2E dashboard uses. Generic: nothing in here is model-specific.
#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "lokinfer/audio/audio.h"
#include "lokinfer/ir/status.h"
#include "lokinfer/text/json.h"
#include "lokinfer/text/sampler.h"
#include "lokinfer/text/tokenizer.h"

namespace lk::text {

class ChatTemplate;

// Monotonic clock of every stamp (CLOCK_UPTIME_RAW, the mach_absolute_time timebase Metal's GPU timestamps use), ns.
uint64_t nowNs();

// Prefix reuse with ring KV groups (manifest "kv_groups": a group with `rows` > 0 keeps only the last `rows` positions,
// position p at row p % rows, and its layers attend over the last `window` positions): a cache holding `live` positions
// can continue at `lcp` only if every ring still holds positions lcp - window + 1 .. lcp - 1, i.e.
// max(0, lcp - window + 1) >= live - rows; otherwise the reusable prefix is 0 (start over). rows 0 = linear: no limit.
struct KvRing {
  int64_t rows = 0, window = 0;
};
size_t ringReusablePrefix(size_t lcp, size_t live, const std::vector<KvRing>& rings);

// Recurrent state groups (manifest kv_groups entries with "kind": "state": a fixed-shape tensor per sequence, e.g. a
// linear-attention / SSM state, that holds the whole prefix and cannot be rewound): a cache holding `live` positions
// can continue at `lcp` only if lcp == live (an exact continuation); otherwise at a snapshot of the state taken at
// position `snap` (0 = none) if snap <= lcp; otherwise 0 (start over).
size_t stateReusablePrefix(size_t lcp, size_t live, size_t snap);
// Where the pipeline snapshots the state groups during a prefill of ids[lo:hi]: the end of the LAST occurrence of
// `marker` in ids (manifest "state_snapshot.after", the chat template's assistant header: the point a later turn's
// prompt diverges from the cached history) if lo < end <= hi; else 0 (no snapshot).
size_t stateSnapshotPoint(const std::vector<int32_t>& ids, const std::vector<int32_t>& marker, size_t lo, size_t hi);

enum class Finish { None, Eos, Stop, Length, Context, Interrupt, Error };
const char* finishName(Finish f);

struct LoadOptions {
  int ctxSize = 0;            // KV capacity in tokens; 0 = the model folder's default (8192), capped by max_positions
  int pipelineDepth = 1;      // decode steps launched before the previous token is read: 0 (synchronous) or 1
  bool warmup = true;         // one short untimed generation at load (shaders, residency, clocks)
  std::map<std::string, std::string> settings;  // runtime settings for both graphs (docs/runtime.md "Runtime options"),
                                                // over the folder's tuned ones: A/Bs without a rebuild
};

// Stamps of one request (ns, nowNs()); 0 = not reached. TTFT = firstEmit - submit, TPOT = (lastEmit - firstEmit) /
// (outputTokens - 1) (details doc "CLI Tool: Decode", "Stats: the measurement points").
struct Stamps {
  uint64_t submit = 0, rendered = 0, tokenized = 0, features = 0, encoded = 0, prefillDone = 0, firstToken = 0,
           firstEmit = 0, lastEmit = 0, done = 0;  // features / encoded: media requests only (front end, encoder done)
};

struct GenerateStats {
  int promptTokens = 0, cachedTokens = 0, prefilledTokens = 0, outputTokens = 0;
  int cachedMedia = 0;                    // media items whose encoder rows came from the session's cache (S8)
  int mediaTokens = 0, encodedMedia = 0;  // placeholder rows in the prompt; media items run through the encoder (not
                                          // served from the session's encoder cache)
  int prefillChunks = 0, pipelinedSteps = 0, syncSteps = 0, sampledSteps = 0;
  int batchedSteps = 0;  // decode steps run in a batched forward with other sessions (Generation::stepBatch)
  int stateRestores = 0, stateSnapshots = 0;  // recurrent state groups: snapshot restored / taken (stateReusablePrefix)
  Stamps t;
  double ttftMs() const;   // -1 when no text was emitted
  double tpotMs() const;   // -1 when outputTokens <= 1 or no emission
  double prefillTokPerS() const;
};

// One media item of a request (audio models: the manifest's inputs.audio). The chat template renders one placeholder
// per item (content part {"type": "audio"}); the pipeline expands it to the item's token count (the model's formula on
// the feature frames), runs the front end + encoder and splices the rows. Data is borrowed for the call.
struct Media {
  const float* pcm = nullptr;  // interleaved float32 PCM, any rate / channel count (downmixed + resampled)
  size_t frames = 0;
  int sampleRate = audio::kModelRate, channels = 1;
  const audio::Features* features = nullptr;  // precomputed features instead of PCM (golden tests)
  uint64_t key = 0;  // content key (prefix + encoder cache); 0 = a hash of the data
};

struct GenerateRequest {
  // Chat mode: `messages` (a JSON array of {role, content}) rendered with the model's chat template; user content is
  // encoded with special tokens as plain text unless allowSpecialInUser. Raw mode (raw = true): `text` encoded as is
  // (special tokens allowed), no template.
  json::Value messages;
  bool raw = false;
  std::string text;
  std::vector<int32_t> promptIds;  // when not empty: the prompt as token ids (no template, no tokenizer; teacher
                                   // forcing, benchmarks with stored scenario ids)
  json::Value templateKwargs;      // object: date_string, enable_thinking, ...
  bool addGenerationPrompt = true;
  bool allowSpecialInUser = false;
  std::string assistantPrefix;     // text after the generation prompt (special tokens allowed), e.g. Qwen3-ASR's
                                   // "language English<asr_text>"; part of the prompt, not of the output
  std::vector<Media> media;        // one per placeholder, in prompt order
  bool mediaCache = true;          // reuse / keep encoder outputs by media key (off: every item runs the encoder;
                                   // benchmarks that repeat one clip)
  int maxOutputTokens = -1;        // -1: unlimited (the context still bounds it)
  bool ignoreEos = false;          // don't stop on stop ids (they are generated and kept; "don't stop" semantics)
  bool keepCache = true;           // reuse the session's KV by longest common token prefix
  SamplingParams sampling;         // default: greedy (the decode graph's GPU argmax, pipelined)
  std::vector<std::string> stopStrings;  // matched on the streamed text; the match is not emitted (finish "stop")
  int topLogprobs = 0;             // > 0: return the first generated position's top-k log-probabilities (tests: O5)
  std::function<void(std::string_view delta)> onDelta;  // non-empty UTF-8 text deltas, on the calling thread
  std::function<void(std::string_view delta)> onReasoningDelta;  // reasoning text deltas (models whose manifest has
                                                                 // "reasoning"; lokinfer/text/reasoning.h)
  std::function<bool(int32_t id)> onToken;  // every generated id (stop ids included), on the calling thread; false =
                                            // stop the request (finish Interrupt, unless the id was a stop id)
  const std::atomic<bool>* cancel = nullptr;           // checked once per token and between prefill chunks
};

struct GenerateResult {
  std::string text;                // the streamed content (stop id text excluded; the answer only when reasoning is split)
  std::string reasoning;           // the reasoning text (manifest "reasoning"; markers and label removed)
  std::string output;              // `text` after the model folder's post_process (= text when it has none)
  std::string language;            // post_process "qwen3_asr": the detected / forced language
  std::string prompt;              // the rendered prompt (chat mode) or the raw text
  std::vector<int32_t> promptIds, outputIds;
  Finish finish = Finish::None;
  int32_t stopId = -1;
  int stopString = -1;             // index of the stop string that ended the request
  std::vector<std::pair<int32_t, float>> topLogprobs;  // first position: (id, log p) of the k most likely, descending
  double logsumexp = 0;            // of that position's full logits row
  GenerateStats stats;
};

struct TemplateSegment;
// A rendered template's segments -> ids, as TextModel::renderIds does it (template text with special tokens parsed;
// user text holding a special-token string encoded as plain text unless allowSpecialInUser). Needs the chat template
// build (LK_TEXT_HAVE_CHAT_TEMPLATE).
std::vector<int32_t> encodeTemplateSegments(const Tokenizer& tok, const std::vector<TemplateSegment>& segs,
                                            bool allowSpecialInUser = false);

class TextModel {
 public:
  static Expected<std::shared_ptr<TextModel>> load(const std::string& dir, const LoadOptions& opts = {});
  ~TextModel();

  const std::shared_ptr<const Tokenizer>& tokenizer() const;
  const json::Value& manifest() const;
  // Audio models: the manifest's inputs.audio (null otherwise) and the token count of a 16 kHz mono input of n samples.
  const audio::AudioSpec* audioSpec() const;
  Expected<int> audioTokens(size_t samples16k) const;
  const std::vector<int32_t>& stopIds() const;
  int ctxSize() const;
  int pipelineDepth() const;
  int maxDecodeBatch() const;  // the largest n with a decode_b<n> graph (1: none)
  double loadMs() const;
  // Runner models (manifest "runner"): the expert cache / driver counters as JSON ("{}" otherwise); reset clears them.
  std::string runnerStatsJson(bool reset = false) const;
  // The rendered prompt text and its segments' ids (chat mode), without running the model.
  Expected<std::string> render(const json::Value& messages, const json::Value& kwargs, bool addGenerationPrompt) const;
  Expected<std::vector<int32_t>> renderIds(const json::Value& messages, const json::Value& kwargs,
                                           bool addGenerationPrompt, bool allowSpecialInUser) const;

  struct Impl;
  Impl& impl() const { return *impl_; }

 private:
  explicit TextModel(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// One request in progress on a Session, advanced step by step (S5, lokinfer-server: one engine thread interleaves
// several sessions' prefill chunks and decode steps). Session::generate = Session::begin + step() until done() +
// finish(): the same code in the same order. The session must outlive it; one Generation per session at a time.
class Generation {
 public:
  ~Generation();
  bool prefilling() const;  // prompt positions are left to prefill
  int prefillLeft() const;
  bool done() const;        // finished: finish() has the result (or the error)
  const GenerateStats& stats() const;
  // One unit of work: while prefilling, one prefill chunk of at most maxPrefill ids (0: the model's chunk; the last
  // chunk also picks token 0, the token callbacks run); then one decode step (one committed token, the callbacks run
  // inside). An error ends the generation (also returned by finish()).
  Status step(int maxPrefill = 0);
  Expected<GenerateResult> finish();
  // Greedy (token-in / token-out) decode with the model's batched decode graph available (TextModel::maxDecodeBatch).
  bool batchable() const;
  // One decode step for each of these generations (distinct sessions of one model, all batchable(), at most
  // maxDecodeBatch()) as one forward: the same tokens as their own step() up to the batched GEMMs' summation order.
  static Status stepBatch(const std::vector<Generation*>& gens);

  struct Impl;

 private:
  friend class Session;
  explicit Generation(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// One conversation's state: its KV cache and the token ids whose K/V the cache holds. Not thread-safe: one request at
// a time.
class Session {
 public:
  explicit Session(std::shared_ptr<TextModel> model);
  ~Session();
  Expected<GenerateResult> generate(const GenerateRequest& req);
  // The same request, step by step (Generation); render, media, prefix reuse run here.
  Expected<std::unique_ptr<Generation>> begin(const GenerateRequest& req);
  // Drops the cache (the next request prefills from position 0: the cold-cache benchmark scenarios).
  void reset();
  // How many leading ids of a text prompt generate() would keep from the cache (keepCache true): the longest common
  // prefix capped at size - 1, after the ring and state-group rules. No work, no side effects (a server picks the slot
  // that keeps the most).
  size_t reusablePrefix(const std::vector<int32_t>& prompt) const;
  const std::vector<int32_t>& cachedIds() const;
  // Makes this session's cache the first n cached positions of `src` (a session of the same model): a server's new
  // conversation that shares a prefix with another slot (a coding agent's system prompt + tools) starts from it
  // instead of prefilling it (host copies of the K / V rows: shared memory). Linear and ring KV groups (a ring: the
  // rows continuing at n reads, when the source still holds them: the in-place reuse rule), text positions only;
  // returns the positions copied (0: state groups, another model, or nothing to copy). The source's rows
  // [0, n) are complete (cachedIds only lists finished positions), so a source that is generating can be copied.
  size_t copyPrefixFrom(const Session& src, size_t n);

  struct Impl;

 private:
  std::unique_ptr<Impl> impl_;
};

}  // namespace lk::text
