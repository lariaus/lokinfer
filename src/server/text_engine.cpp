// lokinfer-server's real model: TextModel + one Session per slot (include/lokinfer/server/text_engine.h).
#include "lokinfer/server/text_engine.h"

#include <cstdlib>
#include <fstream>
#include <random>

#include "lokinfer/text/options.h"
#include "lokinfer/text/reasoning.h"
#include "lokinfer/text/tokenizer.h"

namespace lk::server {

namespace {

using json::Value;

class PipelineModel;

class PipelineSlot final : public Slot {
 public:
  PipelineSlot(const PipelineModel& m, std::shared_ptr<text::TextModel> tm) : m_(m), session_(std::move(tm)) {}
  size_t reusablePrefix(const std::vector<int32_t>& ids) const override { return session_.reusablePrefix(ids); }
  size_t cachedTokens() const override { return session_.cachedIds().size(); }
  void reset() override { session_.reset(); }
  void begin(const SlotRequest& req) override;
  bool prefilling() const override { return gen_ && gen_->prefilling(); }
  bool done() const override { return !gen_ || gen_->done(); }
  void step(int maxPrefill) override {
    if (gen_ && !gen_->done()) (void)gen_->step(maxPrefill);  // an error ends the generation (result())
  }
  SlotResult result() override;
  text::Generation* generation() const { return gen_ && !gen_->done() ? gen_.get() : nullptr; }
  size_t copyPrefixFrom(const Slot& src, size_t n) override {
    const auto* o = dynamic_cast<const PipelineSlot*>(&src);
    return o ? session_.copyPrefixFrom(o->session_, n) : 0;
  }

 private:
  const PipelineModel& m_;
  text::Session session_;
  std::unique_ptr<text::Generation> gen_;
  std::string beginError_;
};

class PipelineModel final : public Model {
 public:
  PipelineModel(std::shared_ptr<text::TextModel> tm, ModelInfo info, text::GenerateRequest defaults)
      : tm_(std::move(tm)), vocab_(tm_->tokenizer()), info_(std::move(info)), defaults_(std::move(defaults)),
        effortMap_(tm_->manifest()["reasoning_effort_map"]) {}
  const ModelInfo& info() const override { return info_; }
  const text::Vocab& vocab() const override { return vocab_; }
  Expected<std::vector<int32_t>> renderIds(const Value& messages, const Value& tools,
                                           const Value& templateKwargs) const override {
    Value kw = templateKwargs.isObject() ? templateKwargs : Value{};
    kw.kind = Value::Kind::Object;
    // manifest "reasoning_effort_map": the OpenAI reasoning_effort values -> the template's own levels (Mistral 5 Nano
    // knows low / high / max and raises on anything else); an unmapped value falls back to the template's default
    if (effortMap_.isObject() && kw.object.count("reasoning_effort") && kw.object["reasoning_effort"].isString()) {
      const Value& to = effortMap_[kw.object["reasoning_effort"].string];
      if (to.isString()) kw.object["reasoning_effort"] = to;
      else {
        kw.object.erase("reasoning_effort");
        std::erase(kw.order, std::string("reasoning_effort"));
      }
    }
    if (tools.isArray() && !tools.array.empty()) {
      if (!kw.object.count("tools")) kw.order.push_back("tools");
      kw.object["tools"] = tools;
    }
    return tm_->renderIds(messages, kw, /*addGenerationPrompt=*/true, /*allowSpecialInUser=*/false);
  }
  std::unique_ptr<Slot> newSlot() override { return std::make_unique<PipelineSlot>(*this, tm_); }
  // S5.4: the greedy decoding slots in one batched forward (decode_b<n>, up to maxDecodeBatch); the others (sampled
  // requests: the CPU sampler path) one by one
  void decodeStep(const std::vector<Slot*>& slots) override {
    std::vector<text::Generation*> batch;
    std::vector<Slot*> rest;
    const size_t maxB = static_cast<size_t>(tm_->maxDecodeBatch());
    for (Slot* s : slots) {
      auto* ps = static_cast<PipelineSlot*>(s);
      text::Generation* g = ps->generation();
      if (g && g->batchable() && batch.size() < maxB) batch.push_back(g);
      else rest.push_back(s);
    }
    if (batch.size() >= 2) (void)text::Generation::stepBatch(batch);  // errors end those generations (result())
    if (batch.size() == 1) (void)batch[0]->step();
    for (Slot* s : rest) s->step(0);
  }
  int maxDecodeBatch() const { return tm_->maxDecodeBatch(); }
  const text::GenerateRequest& defaults() const { return defaults_; }

 private:
  std::shared_ptr<text::TextModel> tm_;
  text::TokenizerVocab vocab_;
  ModelInfo info_;
  text::GenerateRequest defaults_;  // the folder's chat-mode sampling defaults (e2e_options.json)
  Value effortMap_;                 // manifest "reasoning_effort_map" (null: reasoning_effort goes to the template as is)
};

void PipelineSlot::begin(const SlotRequest& req) {
  gen_.reset();
  beginError_.clear();
  text::GenerateRequest g;
  g.promptIds = req.promptIds;
  g.maxOutputTokens = req.maxTokens;
  g.ignoreEos = req.ignoreEos;
  g.keepCache = req.keepCache;
  g.sampling = m_.defaults().sampling;  // request fields override the folder's defaults
  if (req.temperature >= 0) g.sampling.temperature = req.temperature;
  if (req.topP >= 0) g.sampling.topP = req.topP;
  if (req.minP >= 0) g.sampling.minP = req.minP;
  if (req.topK >= 0) g.sampling.topK = req.topK;
  // no seed: a fresh one per request (OpenAI semantics, llama-server's default seed -1): an agent's retry of the same
  // context must not get the same sampled reply (the folder's fixed seed made every identical request identical)
  if (req.seed) g.sampling.seed = *req.seed;
  else g.sampling.seed = std::random_device{}() ^ (static_cast<uint64_t>(std::random_device{}()) << 32);
  g.cancel = req.cancel;
  g.onToken = req.onToken;
  auto gen = session_.begin(g);
  if (!gen) {
    beginError_ = gen.status().message();
    if (beginError_.empty()) beginError_ = "generation failed";
    return;
  }
  gen_ = gen.take();
}

SlotResult PipelineSlot::result() {
  SlotResult r;
  if (!gen_) {
    r.finish = text::Finish::Error;
    r.error = beginError_;
    return r;
  }
  const text::GenerateStats st = gen_->stats();
  auto res = gen_->finish();
  gen_.reset();
  if (!res) {
    r.finish = text::Finish::Error;
    r.error = res.status().message();
    r.prefillDoneNs = st.t.prefillDone;
    return r;
  }
  r.finish = res->finish;
  r.stopId = res->stopId;
  r.cachedTokens = res->stats.cachedTokens;
  r.prefilledTokens = res->stats.prefilledTokens;
  r.outputTokens = res->stats.outputTokens;
  r.prefillDoneNs = res->stats.t.prefillDone;
  return r;
}

std::string resolveDir(const std::string& m) {
  if (m.find('/') != std::string::npos) return m;
  const char* home = std::getenv("HOME");
  return std::string(home ? home : "") + "/.cache/lokinfer/models/" + m;
}

}  // namespace

Expected<std::shared_ptr<Model>> loadTextModel(const std::string& dirOrId, const TextModelOptions& opts) {
  const std::string dir = resolveDir(dirOrId);
  // the folder's tuned load options and chat sampling defaults, as lokinfer-decode / lokinfer-chat resolve them
  text::E2EConfig cfg("mac-gpu", "chat");
  if (std::ifstream(dir + "/e2e_options.json")) {
    auto o = json::parseFile(dir + "/e2e_options.json");
    if (!o) return o.status();
    LK_RETURN_IF_ERROR(cfg.applyModelDefaults(*o));
  }
  std::vector<std::string> warnings;
  LK_RETURN_IF_ERROR(cfg.resolve(warnings));
  text::LoadOptions lo;
  cfg.applyTo(lo);
  if (opts.ctxSize > 0) lo.ctxSize = opts.ctxSize;
  lo.warmup = opts.warmup;
  auto tm = text::TextModel::load(dir, lo);
  if (!tm) return tm.status();
  std::shared_ptr<text::TextModel> model = tm.take();
  text::GenerateRequest defaults;
  cfg.applyTo(defaults);

  const Value& man = model->manifest();
  ModelInfo info;
  info.id = opts.modelId;
  if (info.id.empty()) {
    const size_t s = dir.find_last_of('/');
    info.id = s == std::string::npos ? dir : dir.substr(s + 1);
  }
  info.ctxSize = model->ctxSize();
  info.decodeBatch = model->maxDecodeBatch();
  info.stopIds = model->stopIds();
  text::TokenizerVocab vocab(model->tokenizer());
  const std::string tf = !opts.toolFormat.empty() ? opts.toolFormat : man["tool_format"].asString();
  auto tools = text::toolFormatFromName(tf.empty() ? "none" : tf);
  if (!tools) return tools.status();
  auto rf = text::ReasoningFormat::fromJson(man["reasoning"], *model->tokenizer());
  if (!rf) return rf.status();
  auto of = text::OutputFormat::make(*tools, *rf, vocab);
  if (!of) return of.status();
  info.output = of.take();
  return std::shared_ptr<Model>(std::make_shared<PipelineModel>(std::move(model), std::move(info), std::move(defaults)));
}

}  // namespace lk::server
