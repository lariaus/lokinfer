// lokinfer-server's mock model (docs/impl-notes/lokinfer-server-s2.md "Mock model"): the Model / Slot interface of
// engine.h with no GPU. A small vocabulary (256 byte ids + the Gemma 4 and Qwen / Hermes special tokens), a chat
// renderer in the format's style (gemma4: <|turn>... with thoughts stripped from turns before the last user message, as
// the real Gemma 4 template does, so prefix reuse diverges where it really would; hermes_json: <|im_start|>...),
// scripted replies, simulated KV (longest common prefix + the ring rule of lk::text::ringReusablePrefix), simulated
// prefill / decode time, faults and cancellation.
//
// Script (JSON, all keys optional):
// {
//   "model": "mock", "format": "gemma4" | "hermes_json", "ctx_size": 32768,
//   "token_delay_ms": 9.7, "prefill_us_per_token": 1000, "prefill_chunk": 1024,
//   "kv_rings": [{"rows": 2048, "window": 1024}],
//   "rules": [                       // first match wins; matched on the request's last message
//     {"match": {"role": "user" | "tool" | ..., "contains": "text"},
//      "reply": {"reasoning": "...", "content": "...", "tool_calls": [{"name": "read", "arguments": {...}}],
//                "raw": "<native output text, special tokens allowed>",   // instead of the fields above
//                "end": "eos" | "none"},     // none: no stop id, the reply repeats until max_tokens / the context
//      "token_delay_ms": 1.0,              // per-rule override
//      "fault": {"error_after_tokens": 3, "stall_ms": 500, "stall_after_tokens": 2}}
//   ],
//   "default": "echo" | {"reply": {...}}   // no rule matched (echo: a digest of the prompt ids)
// }
// Past a reply that ended with a stop id (ignore_eos): filler text until max_tokens or the context end.
#pragma once
#include <memory>
#include <string>

#include "lokinfer/server/engine.h"

namespace lk::server {

Expected<std::shared_ptr<Model>> makeMockModel(const json::Value& script);

}  // namespace lk::server
