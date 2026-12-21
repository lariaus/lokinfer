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
//
// Audio models (Qwen3-ASR E2E plan S7; files.mmproj set): libmtmd, as llama-server / llama-mtmd-cli run it.
//   "audio" = a raw 16 kHz mono f32 file, read before the request (untimed, as for every engine). Timed span:
//   prompt text (ChatML with mtmd's media marker where the audio part is: the model's template renders
//   "<|im_start|>system\n{context}<|im_end|>\n<|im_start|>user\n{audio}<|im_end|>\n<|im_start|>assistant\n" +
//   assistant_prefix; mtmd adds <|audio_start|> / <|audio_end|> around the audio embeddings)
//   -> mtmd_bitmap_init_from_audio -> mtmd_tokenize (mel in the qwen3a preprocessor) -> per chunk: text = decode,
//   audio = mtmd_encode_chunk + mtmd_helper_decode_image_chunk (mtmd_helper_eval_chunk_single's steps)
//   -> greedy decode until EOS (stops at EOS: a transcription request) or max_new.
//   Stages (summed over chunks): features = after mtmd_tokenize, encoded = + encode time, prefill_done = + decode time.
//   "ids" = the prompt ids with each audio embedding row as <|audio_pad|> (the reference's placeholder id).

#include "chat.h"
#include "common.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <nlohmann/json.hpp>

#include <time.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    mtmd_context *            mctx = nullptr;  // audio models only
    std::vector<llama_token>  cached;  // tokens whose K/V are in the memory (seq 0), in order
    int32_t                   n_batch = 0;

    ~Engine() {
        tmpls.reset();
        if (mctx) mtmd_free(mctx);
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
    // cpu_moe (MN5 L3, 2026-12-21): the experts stay in host memory (llama.cpp -cmoe), served to the GPU through the
    // MoE cache (moe_cache_mib below); needed when the experts do not fit in memory (llama.cpp docs/moe-cache.md)
    static const llama_model_tensor_buft_override cpu_moe[] = {
        {"\\.ffn_(up|down|gate|gate_up)_(ch|)exps", ggml_backend_cpu_buffer_type()}, {nullptr, nullptr}};
    if (knobs.value("cpu_moe", false)) {
        mp.tensor_buft_overrides = cpu_moe;
    }
    if (knobs.contains("repack")) {  // false = --no-repack: plain CPU buffers (repacked experts cannot be cached)
        mp.use_extra_bufts = knobs.at("repack").get<bool>();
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
    if (knobs.contains("moe_cache_mib")) {  // --moe-cache-mib
        cp.moe_cache_size = (size_t) knobs.at("moe_cache_mib").get<int64_t>() * 1024 * 1024;
    }
    if (knobs.contains("moe_cache_cpu_share")) {  // --moe-cache-cpu-share: share of the misses computed on the CPU
        cp.moe_cache_cpu_share = knobs.at("moe_cache_cpu_share").get<float>();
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

    if (files.contains("mmproj")) {
        const std::string mp_path = expand_path(files.at("mmproj").get<std::string>(), config_dir);
        mtmd_context_params mcp = mtmd_context_params_default();
        mcp.use_gpu             = knobs.value("mmproj_gpu", true);
        mcp.print_timings       = false;
        mcp.warmup              = true;
        mcp.flash_attn_type     = cp.flash_attn_type;
        if (knobs.contains("n_threads")) mcp.n_threads = knobs.at("n_threads").get<int>();
        e.mctx = mtmd_init_from_file(mp_path.c_str(), e.model, mcp);
        if (!e.mctx || !mtmd_support_audio(e.mctx)) {
            throw std::runtime_error("cannot load audio projector " + mp_path);
        }
        // Qwen3-ASR's LM declares M-RoPE: text tokens take one position each (llama.h llama_batch_ext_set_pos), the
        // audio embedding rows get theirs from mtmd_helper_decode_image_chunk; new_n_past keeps them contiguous.
    }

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

static std::vector<float> read_pcm(const std::string & path) {
    const std::string b = read_file(path);
    std::vector<float> x(b.size() / sizeof(float));
    memcpy(x.data(), b.data(), x.size() * sizeof(float));
    return x;
}

static std::string audio_prompt(const json & q) {
    std::string sys, user;
    for (const auto & m : q.at("messages")) {
        const std::string role = m.at("role").get<std::string>();
        const json & c = m.at("content");
        std::string text;
        if (c.is_string()) {
            text = c.get<std::string>();
        } else {
            for (const auto & part : c) {
                if (part.value("type", "") == "audio") text += mtmd_default_marker();
                else if (part.value("type", "") == "text") text += part.value("text", "");
            }
        }
        if (role == "system") sys += text;
        else if (role == "user") user += text;
        else throw std::runtime_error("audio requests take system + user messages only");
    }
    return "<|im_start|>system\n" + sys + "<|im_end|>\n<|im_start|>user\n" + user +
           "<|im_end|>\n<|im_start|>assistant\n" + q.value("assistant_prefix", std::string());
}

struct ChunksPtr {
    mtmd_input_chunks * p = mtmd_input_chunks_init();
    ~ChunksPtr() { mtmd_input_chunks_free(p); }
};

static void audio_tokenize(Engine & e, const json & q, const std::vector<float> & pcm, ChunksPtr & chunks) {
    const std::string prompt = audio_prompt(q);
    mtmd_bitmap * bmp = mtmd_bitmap_init_from_audio(pcm.size(), pcm.data());
    mtmd_input_text txt{prompt.c_str(), prompt.size(), /*add_special=*/true, /*parse_special=*/true};
    const mtmd_bitmap * bmps[1] = {bmp};
    const int32_t rc = mtmd_tokenize(e.mctx, chunks.p, &txt, bmps, 1);
    mtmd_bitmap_free(bmp);
    if (rc != 0) throw std::runtime_error("mtmd_tokenize failed: " + std::to_string(rc));
}

static json do_audio_ids(Engine & e, const json & q) {
    if (!e.mctx) throw std::runtime_error("not an audio model (no mmproj)");
    const std::vector<float> pcm = read_pcm(q.at("audio").get<std::string>());
    ChunksPtr chunks;
    audio_tokenize(e, q, pcm, chunks);
    const llama_token pad = 151676;  // <|audio_pad|>
    std::vector<llama_token> ids;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks.p); ++i) {
        const mtmd_input_chunk * c = mtmd_input_chunks_get(chunks.p, i);
        if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n = 0;
            const llama_token * t = mtmd_input_chunk_get_tokens_text(c, &n);
            ids.insert(ids.end(), t, t + n);
        } else {
            ids.insert(ids.end(), mtmd_input_chunk_get_n_tokens(c), pad);
        }
    }
    return {{"ids", ids}, {"n_chunks", mtmd_input_chunks_size(chunks.p)}};
}

static json do_audio_run(Engine & e, const json & q) {
    if (!e.mctx) throw std::runtime_error("not an audio model (no mmproj)");
    const std::vector<float> pcm = read_pcm(q.at("audio").get<std::string>());  // untimed (every engine)
    const int max_new = q.at("max_new").get<int>();
    e.clear_memory();  // untimed: cold
    const uint64_t t_submit = now_ns();
    ChunksPtr chunks;
    audio_tokenize(e, q, pcm, chunks);
    const uint64_t t_features = now_ns();
    uint64_t enc_ns = 0, dec_ns = 0;
    const size_t nc = mtmd_input_chunks_size(chunks.p);
    const llama_token pad = 151676;
    for (size_t i = 0; i < nc; ++i) {
        const mtmd_input_chunk * c = mtmd_input_chunks_get(chunks.p, i);
        const bool last = i + 1 == nc;
        if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n = 0;
            const llama_token * t = mtmd_input_chunk_get_tokens_text(c, &n);
            const uint64_t t0 = now_ns();
            e.decode(t, n, last);
            dec_ns += now_ns() - t0;
        } else {
            if (last) throw std::runtime_error("the prompt must end with text after the audio");
            const uint64_t t0 = now_ns();
            if (mtmd_encode_chunk(e.mctx, c) != 0) throw std::runtime_error("mtmd_encode_chunk failed");
            float * embd = mtmd_get_output_embd(e.mctx);
            const uint64_t t1 = now_ns();
            llama_pos np = 0;
            const llama_pos n_past = (llama_pos) e.cached.size();
            if (mtmd_helper_decode_image_chunk(e.mctx, e.ctx, c, embd, n_past, 0, e.n_batch, &np, nullptr, nullptr) != 0)
                throw std::runtime_error("mtmd_helper_decode_image_chunk failed");
            e.cached.insert(e.cached.end(), (size_t) (np - n_past), pad);
            enc_ns += t1 - t0;
            dec_ns += now_ns() - t1;
        }
    }
    const uint64_t t_prefill_done = now_ns();
    const size_t   n_prompt       = e.cached.size();

    uint64_t t_first = 0, t_last = 0, t_first_token = 0;
    std::vector<llama_token> out;
    std::string text, pending;
    for (int i = 0; i < max_new; ++i) {
        const llama_token tok = llama_sampler_sample(e.smpl, e.ctx, -1);
        if (!t_first_token) t_first_token = now_ns();
        out.push_back(tok);  // EOS included in output_ids (the reference's ids end with it), never in the text
        if (llama_vocab_is_eog(e.vocab, tok)) break;
        pending += common_token_to_piece(e.vocab, tok, /*special=*/false);
        const size_t n = utf8_complete_len(pending);
        if (n > 0) {
            const uint64_t t = now_ns();
            if (!t_first) t_first = t;
            t_last = t;
            text.append(pending, 0, n);
            pending.erase(0, n);
        }
        if (i + 1 == max_new) break;
        e.decode(&tok, 1, true);
    }
    if (!pending.empty()) {
        const uint64_t t = now_ns();
        if (!t_first) t_first = t;
        t_last = t;
        text += pending;
    }
    const uint64_t t_done = now_ns();
    return {{"t_submit", t_submit},
            {"t_first_emit", t_first},
            {"t_last_emit", t_last},
            {"t_done", t_done},
            {"stages", {{"features", t_features}, {"encoded", t_features + enc_ns},
                        {"prefill_done", t_features + enc_ns + dec_ns}, {"first_token", t_first_token}}},
            {"prefill_wall_ns", t_prefill_done - t_features},
            {"n_out", out.size()},
            {"output_ids", out},
            {"cached_tokens", 0},
            {"prefilled_tokens", n_prompt},
            {"n_chunks", nc},
            {"text", text},
            {"finish", !out.empty() && llama_vocab_is_eog(e.vocab, out.back()) ? "stop" : "length"}};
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
    const uint64_t t_rendered = now_ns();
    const size_t n_reuse = e.reuse_prefix(ids);
    const uint64_t t_reused = now_ns();
    e.decode(ids.data() + n_reuse, ids.size() - n_reuse, true);
    const uint64_t t_prefilled = now_ns();
    // per-component host time (MN5 L3.10 component table): sampling, detokenize, decode calls
    uint64_t sample_ns = 0, piece_ns = 0, decode_ns = 0, sync_ns = 0;

    uint64_t t_first = 0, t_last = 0;
    std::vector<llama_token> out;
    std::string text, pending;
    for (int i = 0; i < osl; ++i) {
        const uint64_t tw0 = now_ns();
        llama_synchronize(e.ctx);  // the decode is asynchronous: its GPU wait is not sampling time
        const uint64_t ts0 = now_ns();
        sync_ns += ts0 - tw0;
        const llama_token tok = llama_sampler_sample(e.smpl, e.ctx, -1);
        const uint64_t ts1 = now_ns();
        out.push_back(tok);
        pending += common_token_to_piece(e.vocab, tok, /*special=*/false);
        const size_t n = utf8_complete_len(pending);
        sample_ns += ts1 - ts0;
        piece_ns += now_ns() - ts1;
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
        const uint64_t td = now_ns();
        e.decode(&tok, 1, true);  // EOS included: "don't stop"
        decode_ns += now_ns() - td;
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
            {"components", {{"render_ms", (t_rendered - t_submit) / 1e6}, {"reuse_ms", (t_reused - t_rendered) / 1e6},
                            {"prefill_ms", (t_prefilled - t_reused) / 1e6}, {"sample_ms", sample_ns / 1e6},
                            {"detok_ms", piece_ns / 1e6}, {"decode_calls_ms", decode_ns / 1e6}, {"sync_ms", sync_ns / 1e6}}},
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
            } else if (cmd == "ids" && q.contains("audio")) {
                out = do_audio_ids(e, q);
            } else if (cmd == "run" && q.contains("audio")) {
                out = do_audio_run(e, q);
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
