// Model cache (phase 3 F7; docs/impl-notes/phase3-plan.md "F7 plan"): builds a speech model folder (what
// SpeechToText::load reads) from the model's pinned Hugging Face checkpoint, using the package embedded in lokinfer
// (graph skeletons + per-constant fold rules and hashes). Separate from SpeechToText::load, which never touches the
// network.
#pragma once
#include <cstdint>
#include <functional>
#include <string>

#include "lokinfer/ir/status.h"

namespace lk::speech {

struct StoreProgress {
  std::string stage;          // "download <file>", "convert", ...
  uint64_t done = 0, total = 0;  // bytes (download) or constants (convert)
};

struct StoreOptions {
  std::string cacheDir;      // default ~/.cache/lokinfer (models/<name>, downloads/)
  std::string hfCacheDir;    // default $HF_HUB_CACHE, else $HF_HOME/hub, else ~/.cache/huggingface/hub (reused if present)
  bool offline = false;      // never download: fail if the source files are not in the HF cache
  std::function<void(const StoreProgress&)> onProgress;
};

class ModelStore {
 public:
  // The folder of model `name` ("qwen3-asr-1.7b"), building it first if needed: reuse a complete folder; else take the
  // pinned source files from the Hugging Face cache, or download them (resumable, sha256-checked); convert; every
  // written constant is checked against its pinned sha256. Returns the folder path.
  static Expected<std::string> ensure(const std::string& name, const StoreOptions& opts = {});
  // Models this build can provide.
  static std::vector<std::string> available();
  // Convert from explicit source files (tests): `safetensors` + `tokenizerJson` -> `outDir`.
  static Status convert(const std::string& name, const std::string& safetensors, const std::string& tokenizerJson,
                        const std::string& outDir, const StoreOptions& opts = {});
};

// Download `url` to `dest` (resuming `dest.part`), checking size and sha256 (lowercase hex). Implemented with
// NSURLSession (src/speech/download.mm).
Status downloadFile(const std::string& url, const std::string& dest, uint64_t size, const std::string& sha256,
                    const std::function<void(uint64_t done, uint64_t total)>& progress);

}  // namespace lk::speech
