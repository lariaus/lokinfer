// CrispASR E2E worker (bench/e2e/README.md protocol, audio requests; Qwen3-ASR E2E plan S7).
//
// Engine: CrispStrobe/CrispASR (pinned checkout <baselines>/crispasr, LOKINFER_PIN.txt), F16 GGUF
// (cstr/qwen3-asr-1.7b-GGUF), ggml Metal. CrispASR has no one-call Qwen3-ASR transcription (qwen3_asr_transcribe is
// a stub); its CLI (examples/cli/crispasr_backend_qwen3.cpp, transcribe_once, greedy path) drives the public C API
// building blocks. This worker runs exactly that sequence in-process, unpatched, with stamps between the calls:
//   qwen3_asr_compute_mel (host) -> qwen3_asr_run_encoder -> core_qwen3_prompt::build + qwen3_asr_tokenize ->
//   qwen3_asr_embed_tokens + audio splice -> qwen3_asr_kv_init / kv_reset -> qwen3_asr_run_llm_kv (prefill) ->
//   per step: argmax + softmax_of (the CLI's confidence), embed_tokens(1), run_llm_kv(1) until <|im_end|>.
// Every step returns full-vocab F32 logits on the host, so each stamp is after the GPU finished.
// The encoder uses full attention over the clip by default (its design); the knob windowed_attn=true sets
// CRISP_AUDIO_WINDOWED_ATTN=1 before load (the reference's 8 s windows).

#include "core/greedy_decode.h"
#include "core/qwen3_prompt.h"
#include "qwen3_asr.h"

#include <nlohmann/json.hpp>

#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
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

static int one_token(qwen3_asr_context * c, const char * s) {
    int      n = 0;
    int32_t * a = qwen3_asr_tokenize(c, s, &n);
    const int id = (a && n >= 1) ? a[0] : -1;
    free(a);
    if (id < 0) throw std::runtime_error(std::string("cannot resolve ") + s);
    return id;
}

struct Engine {
    qwen3_asr_context * ctx = nullptr;
    int                 pad_id = -1, eos_id = -1, max_new = 512;
    ~Engine() {
        if (ctx) qwen3_asr_free(ctx);
    }
};

// The request's system text (context) and assistant prefill, as the CLI builds them (--language en ->
// "language English<asr_text>"; no language -> none; context -> appended to the system turn).
static std::string prompt_text(Engine & e, const json & q, int n_audio) {
    const std::string prefill = q.value("assistant_prefix", std::string());
    std::string       ctx;
    for (const auto & m : q.at("messages")) {
        if (m.at("role") == "system" && m.at("content").is_string()) ctx += m.at("content").get<std::string>();
    }
    return core_qwen3_prompt::build(n_audio, core_qwen3_prompt::with_system_prefix(qwen3_asr_system_prefix(e.ctx), ""),
                                    "", prefill, "", ctx);
}

static json run(Engine & e, const json & q, bool ids_only) {
    const std::vector<float> pcm = read_pcm(q.at("audio").get<std::string>());  // untimed (every engine)
    const int                max_new = q.value("max_new", e.max_new);
    const uint64_t           t0  = now_ns();
    int                      n_mels = 0, T_mel = 0;
    float * mel = qwen3_asr_compute_mel(e.ctx, pcm.data(), (int) pcm.size(), &n_mels, &T_mel);
    if (!mel) throw std::runtime_error("compute_mel failed");
    const uint64_t t_feat = now_ns();
    int            N_enc = 0, pdim = 0;
    float *        audio = qwen3_asr_run_encoder(e.ctx, mel, n_mels, T_mel, &N_enc, &pdim);
    free(mel);
    if (!audio) throw std::runtime_error("run_encoder failed");
    const uint64_t t_enc = now_ns();

    const std::string text = prompt_text(e, q, N_enc);
    int               n_prompt = 0;
    int32_t *         raw = qwen3_asr_tokenize(e.ctx, text.c_str(), &n_prompt);
    if (!raw) throw std::runtime_error("tokenize failed");
    std::vector<int32_t> ids(raw, raw + n_prompt);
    free(raw);
    if (ids_only) {
        free(audio);
        return {{"ids", ids}};
    }
    float * emb = qwen3_asr_embed_tokens(e.ctx, ids.data(), (int) ids.size());
    if (!emb) throw std::runtime_error("embed failed");
    int spliced = 0;
    for (size_t i = 0; i < ids.size() && spliced < N_enc; i++) {
        if (ids[i] == e.pad_id) {
            memcpy(emb + i * pdim, audio + (size_t) spliced * pdim, pdim * sizeof(float));
            spliced++;
        }
    }
    free(audio);
    const int prompt_len = (int) ids.size();
    if (!qwen3_asr_kv_init(e.ctx, std::max(4096, prompt_len + max_new + 16))) throw std::runtime_error("kv_init");
    qwen3_asr_kv_reset(e.ctx);
    int     n_t = 0, vocab = 0;
    float * lg = qwen3_asr_run_llm_kv(e.ctx, emb, prompt_len, 0, &n_t, &vocab);
    free(emb);
    if (!lg) throw std::runtime_error("prefill failed");
    const float *        last = lg + (size_t) (n_t - 1) * vocab;
    int32_t              next = core_greedy_decode::argmax(last, vocab);
    volatile float       p    = core_greedy_decode::softmax_of(last, vocab, next, last[next]);
    (void) p;
    free(lg);
    std::vector<int32_t>  out{ next };
    std::vector<uint64_t> stamps{ now_ns() };
    const uint64_t        t_prefill = stamps[0];
    int                   n_past    = prompt_len;
    while ((int) out.size() < max_new && out.back() != e.eos_id) {
        int32_t tok = out.back();
        float * te  = qwen3_asr_embed_tokens(e.ctx, &tok, 1);
        if (!te) throw std::runtime_error("embed step failed");
        float * l = qwen3_asr_run_llm_kv(e.ctx, te, 1, n_past, nullptr, nullptr);
        free(te);
        if (!l) throw std::runtime_error("decode step failed");
        n_past++;
        const int nx = core_greedy_decode::argmax(l, vocab);
        p            = core_greedy_decode::softmax_of(l, vocab, nx, l[nx]);
        free(l);
        out.push_back(nx);
        stamps.push_back(now_ns());
    }
    const uint64_t t_done = now_ns();
    std::string    txt;
    for (int32_t id : out) {
        const char * s = qwen3_asr_token_text(e.ctx, id);
        if (s) txt += s;  // GPT-2 byte form; the gates compare ids, the text only has to be non-empty
    }
    return {{"t_submit", t0},
            {"t_first_emit", stamps.front()},
            {"t_last_emit", stamps.back()},
            {"t_done", t_done},
            {"stages", {{"features", t_feat}, {"encoded", t_enc}, {"prefill_done", t_prefill}, {"first_token", t_prefill}}},
            {"n_out", out.size()},
            {"output_ids", out},
            {"cached_tokens", 0},
            {"prefilled_tokens", prompt_len},
            {"text", txt},
            {"finish", out.back() == e.eos_id ? "stop" : "length"}};
}

int main(int argc, char ** argv) {
    const int proto_fd = dup(1);
    dup2(2, 1);
    FILE * proto = fdopen(proto_fd, "w");

    std::string config_path, version = "CrispASR";
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--config") config_path = argv[i + 1];
        if (std::string(argv[i]) == "--version") version = argv[i + 1];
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
                const json        knobs = q.value("knobs", json::object());
                const std::string gguf  = expand_path(config.at(id).at("gguf").get<std::string>());
                if (knobs.value("windowed_attn", false)) setenv("CRISP_AUDIO_WINDOWED_ATTN", "1", 1);
                const uint64_t                  t0 = now_ns();
                qwen3_asr_context_params        cp = qwen3_asr_context_default_params();
                cp.use_gpu                         = true;
                cp.verbosity                       = 0;
                if (knobs.contains("flash_attn")) cp.flash_attn = knobs.at("flash_attn").get<bool>();
                if (knobs.contains("n_threads")) cp.n_threads = knobs.at("n_threads").get<int>();
                e.ctx = qwen3_asr_init_from_file(gguf.c_str(), cp);
                if (!e.ctx) throw std::runtime_error("qwen3_asr_init_from_file failed: " + gguf);
                e.pad_id  = one_token(e.ctx, "<|audio_pad|>");
                e.eos_id  = one_token(e.ctx, "<|im_end|>");
                e.max_new = knobs.value("max_new_tokens", 512);
                out       = {{"ok", true},
                             {"engine", "crispasr"},
                             {"version", version},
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
