// llama.cpp E2E worker (bench/e2e/README.md protocol: JSON lines on stdin / stdout, logs on stderr).
//
// The timed path is llama.cpp's own chat path, as llama-server runs it:
//   common_chat_templates_apply (Jinja, the model's HF template, chat_template_kwargs) -> prompt text
//   -> common_tokenize(add_special = true, parse_special = true): the template's leading BOS is stripped by
//      common_chat_templates_apply when the vocab adds BOS, so exactly one BOS reaches the model
//   -> prefix reuse (warm: longest common prefix with the tokens held in the KV, llama_memory_seq_rm, at least one
//      token re-evaluated, as server-context.cpp does; cold: llama_memory_clear before t_submit)
//   -> llama_process(DECODE) on llama_batch_ext chunks of n_batch tokens (logits on the last prompt token only)
//   -> greedy sampler chain -> common_token_to_piece(special = false) with UTF-8 hold-back (server validate_utf8)
//   -> stamp at every non-empty text hand-over.
// EOS has "don't stop" semantics: an end-of-generation token is fed back like any other token (never banned), so
// the greedy sequence stays the model's own (lokinfer's ignore_eos does the same).
// Stamps: clock_gettime_nsec_np(CLOCK_UPTIME_RAW), inside this process.
//
// Model files: {"cmd": "load", "model": ID, "files": {"gguf": ..., "chat_template": ...}} or, without files, the
// entry for ID in the local config file given by --config (machine-local, under the baselines checkout).

#include "chat.h"
#include "common.h"
#include "llama.h"

#include <nlohmann/json.hpp>

#include <time.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef LCPP_E2E_VERSION
#define LCPP_E2E_VERSION "unknown"
#endif

using json = nlohmann::ordered_json;

static uint64_t now_ns() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

static std::string expand_path(const std::string & p, const std::string & base_dir) {
    if (p.rfind("~/", 0) == 0) {
        const char * h = getenv("HOME");
        return std::string(h ? h : "") + p.substr(1);
    }
    if (!p.empty() && p[0] != '/' && !base_dir.empty()) {
        return base_dir + "/" + p;
    }
    return p;
}

static std::string read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("cannot read " + path);
    }
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// Bytes of `s` that form complete UTF-8 characters (server-common.cpp validate_utf8).
static size_t utf8_complete_len(const std::string & s) {
    const size_t len = s.size();
    for (size_t i = 1; i <= 4 && i <= len; ++i) {
        const unsigned char c = s[len - i];
        if ((c & 0xE0) == 0xC0) {
            if (i < 2) return len - i;
        } else if ((c & 0xF0) == 0xE0) {
            if (i < 3) return len - i;
        } else if ((c & 0xF8) == 0xF0) {
            if (i < 4) return len - i;
        }
    }
    return len;
}

struct Engine {
    llama_model *             model = nullptr;
    llama_context *           ctx   = nullptr;
    const llama_vocab *       vocab = nullptr;
    llama_sampler *           smpl  = nullptr;
    llama_batch_ext *         batch = nullptr;
    common_chat_templates_ptr tmpls;
    std::vector<llama_token>  cached;  // tokens whose K/V are in the memory (seq 0), in order
    int32_t                   n_batch = 0;

    ~Engine() {
        tmpls.reset();
        if (batch) llama_batch_ext_free(batch);
        if (ctx) llama_free(ctx);  // before the chain: a backend sampler config points at it
        if (smpl) llama_sampler_free(smpl);
        if (model) llama_model_free(model);
    }

    void clear_memory() {
        llama_memory_clear(llama_get_memory(ctx), true);
        cached.clear();
    }

    // Decodes toks at positions cached.size()...; logits for the last token only (when want_logits).
    void decode(const llama_token * toks, size_t n, bool want_logits) {
        size_t i = 0;
        while (i < n) {
            const size_t m = std::min<size_t>(n - i, (size_t) n_batch);
            llama_batch_ext_clear(batch);
            for (size_t j = 0; j < m; ++j) {
                const int32_t   idx = llama_batch_ext_add_token(batch, 0, toks[i + j]);
                const llama_pos pos = (llama_pos) (cached.size() + j);
                if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos)) {
                    throw std::runtime_error("llama_batch_ext_add_token failed");
                }
            }
            if (want_logits && i + m == n) {
                llama_batch_ext_set_output_logits(batch, (int32_t) m - 1, true);
            }
            const int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
            if (rc != 0) {
                throw std::runtime_error("llama_process failed: " + std::to_string(rc));
            }
            cached.insert(cached.end(), toks + i, toks + i + m);
            i += m;
        }
    }

    std::vector<llama_token> render_ids(const json & messages, const json & kwargs, bool add_generation_prompt) {
        common_chat_templates_inputs in;
        for (const auto & m : messages) {
            common_chat_msg msg;
            msg.role    = m.at("role").get<std::string>();
            msg.content = m.at("content").get<std::string>();
            in.messages.push_back(std::move(msg));
        }
        in.add_generation_prompt = add_generation_prompt;
        in.use_jinja             = true;
        for (const auto & kv : kwargs.items()) {
            in.chat_template_kwargs[kv.key()] = kv.value().dump();  // JSON-encoded, as llama-server does
        }
        const common_chat_params p = common_chat_templates_apply(tmpls.get(), in);
        return common_tokenize(vocab, p.prompt.str(), /*add_special=*/true, /*parse_special=*/true);
    }

    // Prefix reuse (llama-server cache_prompt): keep the longest common prefix, re-evaluate at least one token.
    size_t reuse_prefix(const std::vector<llama_token> & ids) {
        size_t n = 0;
        while (n < cached.size() && n < ids.size() && cached[n] == ids[n]) ++n;
        if (n == ids.size() && n > 0) --n;
        if (n < cached.size()) {
            if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, (llama_pos) n, -1)) {
                clear_memory();
                return 0;
            }
            cached.resize(n);
        }
        return n;
    }
};

static json do_load(Engine & e, const json & q, const json & config, const std::string & config_dir) {
    const std::string model_id = q.at("model").get<std::string>();
    json files = q.value("files", json::object());
    if (!files.contains("gguf")) {
        if (!config.contains(model_id)) {
            throw std::runtime_error("no model files for " + model_id + " (load files / --config)");
        }
        files = config.at(model_id);
    }
    const json knobs = q.value("knobs", json::object());
    const uint64_t t0 = now_ns();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers       = knobs.value("n_gpu_layers", 999);
    if (knobs.contains("load_mode")) {  // llama.cpp --load-mode names: auto (default), none, mmap, mlock, dio
        mp.load_mode = llama_load_mode_from_str(knobs.at("load_mode").get<std::string>().c_str());
    }
    const std::string gguf = expand_path(files.at("gguf").get<std::string>(), config_dir);
    e.model = llama_model_load_from_file(gguf.c_str(), mp);
    if (!e.model) {
        throw std::runtime_error("cannot load " + gguf);
    }
    e.vocab = llama_model_get_vocab(e.model);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx      = knobs.value("n_ctx", 8448);
    cp.n_batch    = knobs.value("n_batch", 2048);
    cp.n_ubatch   = knobs.value("n_ubatch", 512);
    cp.n_seq_max  = 1;
    if (knobs.contains("n_threads")) {
        cp.n_threads       = knobs.at("n_threads").get<int>();
        cp.n_threads_batch = knobs.value("n_threads_batch", cp.n_threads);
    }
    const std::string fa = knobs.value("flash_attn", std::string("on"));
    cp.flash_attn_type   = fa == "on" ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                         : fa == "off" ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_AUTO;
    if (knobs.value("kv_type", std::string("f16")) != "f16") {
        throw std::runtime_error("only an f16 KV cache is lossless");
    }
    cp.type_k  = GGML_TYPE_F16;
    cp.type_v  = GGML_TYPE_F16;
    cp.no_perf = true;

    // Greedy chain; with backend_sampling the same chain runs in the graph (argmax on the GPU, no logits read-back).
    llama_sampler_chain_params sp = llama_sampler_chain_default_params();
    sp.no_perf = true;
    e.smpl     = llama_sampler_chain_init(sp);
    llama_sampler_chain_add(e.smpl, llama_sampler_init_greedy());
    llama_sampler_seq_config seq_cfg = {0, e.smpl};
    if (knobs.value("backend_sampling", false)) {
        cp.samplers   = &seq_cfg;
        cp.n_samplers = 1;
    }
    e.ctx = llama_init_from_model(e.model, cp);
    if (!e.ctx) {
        throw std::runtime_error("llama_init_from_model failed");
    }
    e.n_batch = (int32_t) llama_n_batch(e.ctx);
    e.batch   = llama_batch_ext_init(e.ctx);

    // The model's HF chat template, passed explicitly (a .jinja file or an HF tokenizer_config.json).
    std::string tmpl;
    if (files.contains("chat_template")) {
        const std::string tp  = expand_path(files.at("chat_template").get<std::string>(), config_dir);
        const std::string src = read_file(tp);
        if (tp.size() >= 5 && tp.substr(tp.size() - 5) == ".json") {
            tmpl = json::parse(src).at("chat_template").get<std::string>();
        } else {
            tmpl = src;
        }
    }
    e.tmpls = common_chat_templates_init(e.model, tmpl);

    // Untimed warm-up decode (common_init_from_params does the same: BOS + EOS, then clear).
    {
        std::vector<llama_token> w = {llama_vocab_bos(e.vocab), llama_vocab_eos(e.vocab)};
        e.decode(w.data(), w.size(), true);
        e.clear_memory();
    }
    json k2 = knobs;
    k2["n_ctx"]      = llama_n_ctx(e.ctx);
    k2["n_batch"]    = llama_n_batch(e.ctx);
    k2["n_ubatch"]   = llama_n_ubatch(e.ctx);
    k2["n_threads"]  = llama_n_threads(e.ctx);
    k2["flash_attn"] = fa;
    return {{"ok", true},
            {"engine", "llamacpp"},
            {"version", LCPP_E2E_VERSION},
            {"load_ms", (now_ns() - t0) / 1e6},
            {"knobs", k2},
            {"gguf", gguf}};
}

static json do_run(Engine & e, const json & q, bool prime) {
    const json & messages = q.at("messages");
    const json   kwargs   = q.value("kwargs", json::object());
    const int    osl      = prime ? 1 : q.at("osl").get<int>();
    if (prime || q.value("cold", true)) {
        e.clear_memory();  // untimed
    }
    const uint64_t t_submit = now_ns();
    const std::vector<llama_token> ids = e.render_ids(messages, kwargs, !prime);
    const size_t n_reuse = e.reuse_prefix(ids);
    e.decode(ids.data() + n_reuse, ids.size() - n_reuse, true);

    uint64_t t_first = 0, t_last = 0;
    std::vector<llama_token> out;
    std::string text, pending;
    for (int i = 0; i < osl; ++i) {
        const llama_token tok = llama_sampler_sample(e.smpl, e.ctx, -1);
        out.push_back(tok);
        pending += common_token_to_piece(e.vocab, tok, /*special=*/false);
        const size_t n = utf8_complete_len(pending);
        if (n > 0) {
            const uint64_t t = now_ns();
            if (!t_first) t_first = t;
            t_last = t;
            text.append(pending, 0, n);
            pending.erase(0, n);
        }
        if (i + 1 == osl) {
            break;
        }
        e.decode(&tok, 1, true);  // EOS included: "don't stop"
    }
    if (!pending.empty()) {  // a trailing partial character is handed over with the final response
        const uint64_t t = now_ns();
        if (!t_first) t_first = t;
        t_last = t;
        text += pending;
    }
    if (prime) {
        return {{"ok", true}, {"cached_tokens", e.cached.size()}};
    }
    return {{"t_submit", t_submit},
            {"t_first_emit", t_first},
            {"t_last_emit", t_last},
            {"n_out", out.size()},
            {"output_ids", out},
            {"cached_tokens", n_reuse},
            {"prefilled_tokens", ids.size() - n_reuse},
            {"text", text},
            {"finish", "length"}};
}

int main(int argc, char ** argv) {
    // The protocol owns the original stdout; anything else written to fd 1 goes to stderr.
    const int proto_fd = dup(1);
    dup2(2, 1);
    FILE * proto = fdopen(proto_fd, "w");

    std::string config_path;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--config") config_path = argv[i + 1];
    }
    json        config = json::object();
    std::string config_dir;
    if (!config_path.empty()) {
        config     = json::parse(read_file(config_path));
        config_dir = config_path.substr(0, config_path.find_last_of('/'));
    }

    llama_backend_init();
    Engine      e;
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        json out;
        try {
            const json        q   = json::parse(line);
            const std::string cmd = q.at("cmd").get<std::string>();
            if (cmd == "quit") {
                break;
            } else if (cmd == "load") {
                out = do_load(e, q, config, config_dir);
            } else if (cmd == "ids") {
                out = {{"ids", e.render_ids(q.at("messages"), q.value("kwargs", json::object()),
                                            q.value("add_generation_prompt", true))}};
            } else if (cmd == "prime") {
                out = do_run(e, q, true);
            } else if (cmd == "run") {
                out = do_run(e, q, false);
            } else {
                out = {{"error", "unknown cmd " + cmd}};
            }
        } catch (const std::exception & ex) {
            out = {{"error", ex.what()}};
        }
        const std::string s = out.dump(-1, ' ', false, json::error_handler_t::replace) + "\n";
        fwrite(s.data(), 1, s.size(), proto);
        fflush(proto);
    }
    llama_backend_free();
    return 0;
}
