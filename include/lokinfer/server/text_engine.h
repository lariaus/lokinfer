// The real model behind lokinfer-server (S4, docs/impl-notes/lokinfer-server-s4.md): a lokinfer-text/1 model folder
// (lk::text::TextModel: tokenizer, chat template, stop ids, prefill + decode graphs) as the engine's Model, one
// lk::text::Session (its own KV) per slot. Prompt ids come from the pipeline's own render + tokenize
// (TextModel::renderIds), prefix reuse from Session::reusablePrefix, the tool-call format from the manifest's
// "tool_format" key and the reasoning markers from its "reasoning" key.
#pragma once
#include <memory>
#include <string>

#include "lokinfer/server/engine.h"

namespace lk::server {

struct TextModelOptions {
  int ctxSize = 0;          // KV capacity per slot in tokens; 0 = the folder's default
  std::string toolFormat;   // override of the manifest's "tool_format" ("" = the manifest's, absent = none)
  std::string modelId;      // the OpenAI model id ("" = the folder name)
  bool warmup = true;       // one short untimed generation at load
};

// `dirOrId`: a model folder path, or an id under ~/.cache/lokinfer/models/.
Expected<std::shared_ptr<Model>> loadTextModel(const std::string& dirOrId, const TextModelOptions& opts = {});

}  // namespace lk::server
