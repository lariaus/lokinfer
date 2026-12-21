// lokinfer-server's real model: TextModel + one Session per slot (include/lokinfer/server/text_engine.h).
#include "lokinfer/server/text_engine.h"

#include <cstdlib>
#include <fstream>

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
  SlotResult generate(const SlotRequest& req) override;

 private:
  const PipelineModel& m_;
  text::Session session_;
};

class PipelineModel final : public Model {
 public:
  PipelineModel(std::shared_ptr<text::TextModel> tm, ModelInfo info, text::GenerateRequest defaults)
      : tm_(std::move(tm)), vocab_(tm_->tokenizer()), info_(std::move(info)), defaults_(std::move(defaults)) {}
  const ModelInfo& info() const override { return info_; }
  const text::Vocab& vocab() const override { return vocab_; }
  Expected<std::vector<int32_t>> renderIds(const Value& messages, const Value& tools,
                                           const Value& templateKwargs) const override {
    Value kw = templateKwargs.isObject() ? templateKwargs : Value{};
    kw.kind = Value::Kind::Object;
    if (tools.isArray() && !tools.array.empty()) {
      if (!kw.object.count("tools")) kw.order.push_back("tools");
      kw.object["tools"] = tools;
    }
    return tm_->renderIds(messages, kw, /*addGenerationPrompt=*/true, /*allowSpecialInUser=*/false);
  }
  std::unique_ptr<Slot> newSlot() override { return std::make_unique<PipelineSlot>(*this, tm_); }
  const text::GenerateRequest& defaults() const { return defaults_; }

 private:
  std::shared_ptr<text::TextModel> tm_;
  text::TokenizerVocab vocab_;
  ModelInfo info_;
  text::GenerateRequest defaults_;  // the folder's chat-mode sampling defaults (e2e_options.json)
};

SlotResult PipelineSlot::generate(const SlotRequest& req) {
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
  if (req.seed) g.sampling.seed = *req.seed;
  g.cancel = req.cancel;
  g.onToken = req.onToken;
  SlotResult r;
  auto res = session_.generate(g);
  if (!res) {
    r.finish = text::Finish::Error;
    r.error = res.status().message();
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
