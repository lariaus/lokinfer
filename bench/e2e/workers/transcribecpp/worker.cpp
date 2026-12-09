// transcribe.cpp E2E worker (bench/e2e/README.md protocol, audio requests; Qwen3-ASR E2E plan S7).
//
// Engine: handy-computer/transcribe.cpp (pinned checkout <baselines>/transcribe.cpp, LOKINFER_PIN.txt), F16 GGUF,
// Metal. The timed request is its public C API: transcribe_run(session, pcm, n, {language, prompt}) = its CPU mel,
// encoder (full attention over the whole clip: its design, not the reference's 8 s windows), prefill, greedy decode
// to EOS. transcribe.cpp exposes neither token ids nor per-token times for qwen3_asr, so the pinned checkout carries
// a small trace patch (<baselines>/patches/transcribe.cpp-lk-trace.patch, include/lk_trace.h): the prompt ids and
// every sampled id with a CLOCK_UPTIME_RAW stamp. The text hand-over stamps are those token stamps (the engine
// returns the text only at the end; this is the earliest each token is known on the host).
// Stages: transcribe_get_timings (mel_ms, encode_ms; decode_ms includes the prefill) -> features / encoded stamps;
// prefill_done = the first token's stamp.

#include "lk_trace.h"
#include "transcribe.h"

#include <nlohmann/json.hpp>

#include <time.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

static uint64_t now_ns() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

static std::string read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static std::vector<float> read_pcm(const std::string & path) {
    const std::string b = read_file(path);
    std::vector<float> x(b.size() / sizeof(float));
    memcpy(x.data(), b.data(), x.size() * sizeof(float));
    return x;
}

static std::string expand_path(const std::string & p) {
    if (p.rfind("~/", 0) == 0) {
        const char * h = getenv("HOME");
        return std::string(h ? h : "") + p.substr(1);
    }
    return p;
}

struct Engine {
    transcribe_model *   model = nullptr;
    transcribe_session * sess  = nullptr;
    ~Engine() {
        if (sess) transcribe_session_free(sess);
        if (model) transcribe_model_free(model);
    }
};

static void check(transcribe_status st, const char * what) {
    if (st != TRANSCRIBE_OK) throw std::runtime_error(std::string(what) + ": " + transcribe_status_string(st));
}

// The request's language + context: "language English<asr_text>" -> "en" (transcribe.cpp takes ISO codes and builds
// the same prefix tokens); "" -> NULL (detect). Context = the system turn's text.
static void request_params(const json & q, std::string & lang, std::string & ctx) {
    const std::string prefix = q.value("assistant_prefix", std::string());
    if (prefix.empty()) {
        lang.clear();
    } else if (prefix == "language English<asr_text>") {
        lang = "en";
    } else {
        throw std::runtime_error("unsupported assistant_prefix " + prefix);
    }
    ctx.clear();
    for (const auto & m : q.at("messages")) {
        if (m.at("role") == "system" && m.at("content").is_string()) ctx += m.at("content").get<std::string>();
    }
}

static json run(Engine & e, const json & q, bool ids_only) {
    const std::vector<float> pcm = read_pcm(q.at("audio").get<std::string>());  // untimed (every engine)
    std::string lang, ctx;
    request_params(q, lang, ctx);
    transcribe_run_params rp;
    transcribe_run_params_init(&rp);
    rp.language = lang.empty() ? nullptr : lang.c_str();
    rp.prompt   = ctx.empty() ? nullptr : ctx.c_str();
    const uint64_t t0 = now_ns();
    check(transcribe_run(e.sess, pcm.data(), (int) pcm.size(), &rp), "transcribe_run");
    const uint64_t t_done = now_ns();
    const lk_trace tr = lk_trace_get();
    if (ids_only) {
        return {{"ids", std::vector<int32_t>(tr.prompt, tr.prompt + tr.n_prompt)}};
    }
    transcribe_timings tm;
    transcribe_timings_init(&tm);
    check(transcribe_get_timings(e.sess, &tm), "transcribe_get_timings");
    std::vector<int32_t> ids(tr.ids, tr.ids + tr.n);
    const char * raw = transcribe_raw_text(e.sess);
    const uint64_t t_first = tr.n ? tr.ns[0] : 0, t_last = tr.n ? tr.ns[tr.n - 1] : 0;
    const uint64_t t_feat = t0 + (uint64_t) (tm.mel_ms * 1e6), t_enc = t_feat + (uint64_t) (tm.encode_ms * 1e6);
    return {{"t_submit", t0},
            {"t_first_emit", t_first},
            {"t_last_emit", t_last},
            {"t_done", t_done},
            {"stages", {{"features", t_feat}, {"encoded", t_enc}, {"prefill_done", t_first}, {"first_token", t_first}}},
            {"engine_ms", {{"mel", tm.mel_ms}, {"encode", tm.encode_ms}, {"decode", tm.decode_ms}}},
            {"n_out", ids.size()},
            {"output_ids", ids},
            {"cached_tokens", 0},
            {"prefilled_tokens", tr.n_prompt},
            {"text", raw ? raw : ""},
            {"finish", !ids.empty() && (ids.back() == 151645 || ids.back() == 151643) ? "stop" : "length"}};
}

int main(int argc, char ** argv) {
    const int proto_fd = dup(1);
    dup2(2, 1);
    FILE * proto = fdopen(proto_fd, "w");

    std::string config_path;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--config") config_path = argv[i + 1];
    }
    json config = config_path.empty() ? json::object() : json::parse(read_file(config_path));

    Engine      e;
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        json out;
        try {
            const json        q   = json::parse(line);
            const std::string cmd = q.at("cmd").get<std::string>();
            if (cmd == "quit") break;
            if (cmd == "load") {
                const std::string id = q.at("model").get<std::string>();
                if (!config.contains(id)) throw std::runtime_error("no model files for " + id + " (--config)");
                const json knobs = q.value("knobs", json::object());
                const std::string gguf = expand_path(config.at(id).at("gguf").get<std::string>());
                const uint64_t t0 = now_ns();
                transcribe_model_load_params lp;
                transcribe_model_load_params_init(&lp);
                check(transcribe_model_load_file(gguf.c_str(), &lp, &e.model), "transcribe_model_load_file");
                transcribe_session_params sp;
                transcribe_session_params_init(&sp);
                if (knobs.contains("n_threads")) sp.n_threads = knobs.at("n_threads").get<int>();
                if (knobs.contains("n_ctx")) sp.n_ctx = knobs.at("n_ctx").get<int>();
                check(transcribe_session_init(e.model, &sp, &e.sess), "transcribe_session_init");
                out = {{"ok", true},
                       {"engine", "transcribecpp"},
                       {"version", std::string("transcribe.cpp ") + transcribe_version() + " (" +
                                       transcribe_version_commit() + ", lk-trace patch)"},
                       {"load_ms", (now_ns() - t0) / 1e6},
                       {"knobs", knobs},
                       {"gguf", gguf}};
            } else if (cmd == "ids") {
                out = run(e, q, true);
            } else if (cmd == "run") {
                out = run(e, q, false);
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
    return 0;
}
