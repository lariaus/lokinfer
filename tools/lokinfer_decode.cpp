// lokinfer-decode: one prefill + decode round on a text LLM (docs/how-to-port-transformer-model.txt "CLI Tool: Decode";
// flags and stats: docs/how-to-port-transformer-model-details.md "CLI Tool: Decode"). stdout carries only the model's
// text, flushed per delta; everything else goes to stderr. Exit: 0 done, 1 runtime error, 2 invalid arguments,
// 130 interrupted (first Ctrl+C stops at the next token boundary and prints the stats; a second one exits at once).
//
//   lokinfer-decode -m llama-3.2-1b-instruct -p "Explain how a bicycle works." -n 128 --dump-stats
#include <mach/mach.h>
#include <signal.h>
#include <unistd.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "lokinfer/text/json.h"
#include "lokinfer/text/pipeline.h"

using namespace lk;

namespace {

std::atomic<bool> gCancel{false};
std::atomic<int> gSigints{0};

void onSigint(int) {  // async-signal-safe: atomics and _exit only
  if (gSigints.fetch_add(1) >= 1) _exit(130);
  gCancel.store(true);
}

const char* kUsage = R"(usage: lokinfer-decode -m MODEL (-p TEXT | -f FILE|-) [options]

  -m, --model ID|DIR        model id (a folder in ~/.cache/lokinfer/models/) or a model folder path
  -p, --prompt TEXT         user message (chat template applied unless --raw)
  -f, --prompt-file PATH|-  read the prompt from a file or stdin (generation starts after EOF)
  -n, --max-output-tokens N cap on generated tokens (default: unlimited; the context still bounds it)
      --dtype VARIANT       weights variant (default: the folder's; only that one is accepted)
  -d, --device DEV          mac-gpu (default)
  -c, --ctx-size N          KV capacity in tokens (default 8192)
  -sys, --system TEXT       system message
      --date "26 Jul 2024"  the template's date (date_string); default: today
      --template-kwargs JSON extra template variables
      --raw                 no chat template: the text is tokenized as is (special tokens allowed)
      --ignore-eos          don't stop on end-of-generation ids
      --pipeline-depth 0|1  decode steps launched before the previous token is read (default 1)
      --no-stream           print the text once at the end
      --show-prompt         rendered prompt + ids to stderr
      --dry-run             render + tokenize only: print the token count and ids, exit
      --warmup N            untimed warm-up requests before the timed one (default 0; load already warms up once)
      --runs N              repeat the timed request N times (cold cache each), print the median
      --dump-stats          stats block on stderr at exit
      --stats-json PATH|-   machine-readable stats (- = stderr)
  -v, --verbose             resolved settings and per-phase timings
      --quiet               no banner
)";

struct Args {
  std::string model, prompt, promptFile, dtype, device = "mac-gpu", system, date, kwargs = "{}", statsJson;
  bool havePrompt = false, raw = false, ignoreEos = false, stream = true, showPrompt = false, dryRun = false,
       dumpStats = false, verbose = false, quiet = false;
  int maxOut = -1, ctx = 0, depth = 1, warmup = 0, runs = 1;
};

[[noreturn]] void usageError(const std::string& msg) {
  std::fprintf(stderr, "lokinfer-decode: %s\n\n%s", msg.c_str(), kUsage);
  std::exit(2);
}

Args parseArgs(int argc, char** argv) {
  Args a;
  auto need = [&](int& i) -> std::string {
    if (i + 1 >= argc) usageError(std::string("missing value for ") + argv[i]);
    return argv[++i];
  };
  auto toInt = [&](const std::string& v, const char* flag) {
    char* end = nullptr;
    const long x = std::strtol(v.c_str(), &end, 10);
    if (!end || *end) usageError(std::string("not an integer for ") + flag + ": " + v);
    return static_cast<int>(x);
  };
  for (int i = 1; i < argc; ++i) {
    const std::string f = argv[i];
    if (f == "-h" || f == "--help") { std::fputs(kUsage, stdout); std::exit(0); }
    else if (f == "-m" || f == "--model") a.model = need(i);
    else if (f == "-p" || f == "--prompt") a.prompt = need(i), a.havePrompt = true;
    else if (f == "-f" || f == "--prompt-file") a.promptFile = need(i);
    else if (f == "-n" || f == "--max-output-tokens") a.maxOut = toInt(need(i), "-n");
    else if (f == "--dtype") a.dtype = need(i);
    else if (f == "-d" || f == "--device") a.device = need(i);
    else if (f == "-c" || f == "--ctx-size") a.ctx = toInt(need(i), "-c");
    else if (f == "-sys" || f == "--system") a.system = need(i);
    else if (f == "--date") a.date = need(i);
    else if (f == "--template-kwargs") a.kwargs = need(i);
    else if (f == "--raw") a.raw = true;
    else if (f == "--ignore-eos") a.ignoreEos = true;
    else if (f == "--pipeline-depth") a.depth = toInt(need(i), "--pipeline-depth");
    else if (f == "--no-stream") a.stream = false;
    else if (f == "--show-prompt") a.showPrompt = true;
    else if (f == "--dry-run") a.dryRun = true;
    else if (f == "--warmup") a.warmup = toInt(need(i), "--warmup");
    else if (f == "--runs") a.runs = toInt(need(i), "--runs");
    else if (f == "--dump-stats") a.dumpStats = true;
    else if (f == "--stats-json") a.statsJson = need(i);
    else if (f == "-v" || f == "--verbose") a.verbose = true;
    else if (f == "--quiet") a.quiet = true;
    else usageError("unknown option " + f);
  }
  if (a.model.empty()) usageError("-m/--model is required");
  if (a.havePrompt && !a.promptFile.empty()) usageError("--prompt and --prompt-file are exclusive");
  if (!a.havePrompt && a.promptFile.empty()) usageError("one of --prompt / --prompt-file is required");
  if (a.raw && (!a.system.empty() || a.kwargs != "{}" || !a.date.empty()))
    usageError("--raw has no template: --system / --template-kwargs / --date don't apply");
  if (a.depth < 0 || a.depth > 1) usageError("--pipeline-depth must be 0 or 1");
  if (a.runs < 1 || a.warmup < 0) usageError("--runs must be >= 1 and --warmup >= 0");
  if (a.device != "mac-gpu") usageError("device " + a.device + ": only mac-gpu is supported by this build");
  return a;
}

std::string jsonString(const std::string& s) {
  std::string o = "\"";
  for (unsigned char c : s) {
    switch (c) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      default:
        if (c < 0x20) {
          char b[8];
          std::snprintf(b, sizeof b, "\\u%04x", c);
          o += b;
        } else {
          o += static_cast<char>(c);
        }
    }
  }
  return o + "\"";
}

std::string resolveModel(const std::string& m) {
  if (m.find('/') != std::string::npos) return m;
  const char* home = std::getenv("HOME");
  return std::string(home ? home : "") + "/.cache/lokinfer/models/" + m;
}

double physFootprintGiB(double* peak) {
  task_vm_info_data_t info{};
  mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &n) != KERN_SUCCESS) return -1;
  if (peak) *peak = info.ledger_phys_footprint_peak / double(1 << 30);
  return info.phys_footprint / double(1 << 30);
}

std::string fmtMs(double v, int prec = 1) {
  if (v < 0) return "n/a";
  char b[32];
  std::snprintf(b, sizeof b, "%.*f", prec, v);
  return b;
}

}  // namespace

int main(int argc, char** argv) {
  Args a = parseArgs(argc, argv);
  if (!a.promptFile.empty()) {
    std::stringstream ss;
    if (a.promptFile == "-") {
      ss << std::cin.rdbuf();
    } else {
      std::ifstream f(a.promptFile, std::ios::binary);
      if (!f) usageError("cannot open " + a.promptFile);
      ss << f.rdbuf();
    }
    a.prompt = ss.str();
  }
  const std::string dir = resolveModel(a.model);
  text::LoadOptions lo;
  lo.ctxSize = a.ctx;
  lo.pipelineDepth = a.depth;
  auto model = text::TextModel::load(dir, lo);
  if (!model) {
    std::fprintf(stderr, "lokinfer-decode: %s\n", model.status().message().c_str());
    return model.status().message().find("cannot open") != std::string::npos ? 2 : 1;
  }
  const json::Value& man = (*model)->manifest();
  const std::string variant = man["variant"].asString();
  if (!a.dtype.empty() && a.dtype != variant) usageError("dtype " + a.dtype + " is not in this model folder (it has " + variant + ")");
  if (!a.quiet)
    std::fprintf(stderr, "lokinfer-decode: %s %s @ %s | ctx %d | load %.0f ms\n", man["model"].asString().c_str(),
                 variant.c_str(), a.device.c_str(), (*model)->ctxSize(), (*model)->loadMs());

  text::GenerateRequest req;
  req.raw = a.raw;
  if (a.raw) {
    req.text = a.prompt;
  } else {
    std::string msgs = "[";
    if (!a.system.empty()) msgs += "{\"role\":\"system\",\"content\":" + jsonString(a.system) + "},";
    msgs += "{\"role\":\"user\",\"content\":" + jsonString(a.prompt) + "}]";
    auto mv = json::parse(msgs);
    auto kv = json::parse(a.kwargs);
    if (!kv || !kv->isObject()) usageError("--template-kwargs must be a JSON object");
    req.messages = *mv;
    req.templateKwargs = *kv;
    if (!a.date.empty()) req.templateKwargs.object["date_string"] = *json::parse(jsonString(a.date));
  }
  req.maxOutputTokens = a.maxOut;
  req.ignoreEos = a.ignoreEos;
  req.keepCache = false;
  req.cancel = &gCancel;

  if (a.showPrompt || a.dryRun) {
    std::vector<int32_t> ids;
    std::string text = a.prompt;
    if (a.raw) {
      ids = (*model)->tokenizer()->encode(a.prompt, true);
    } else {
      auto r = (*model)->render(req.messages, req.templateKwargs, true);
      if (!r) { std::fprintf(stderr, "lokinfer-decode: %s\n", r.status().message().c_str()); return 2; }
      text = *r;
      auto ri = (*model)->renderIds(req.messages, req.templateKwargs, true, false);
      if (!ri) { std::fprintf(stderr, "lokinfer-decode: %s\n", ri.status().message().c_str()); return 2; }
      ids = *ri;
    }
    std::fprintf(stderr, "[prompt] %zu tokens\n%s\n[ids]", ids.size(), text.c_str());
    for (int32_t id : ids) std::fprintf(stderr, " %d", id);
    std::fprintf(stderr, "\n");
    if (a.dryRun) return 0;
  }

  signal(SIGINT, onSigint);
  text::Session session(*model);
  for (int w = 0; w < a.warmup; ++w) {
    text::GenerateRequest wr = req;
    wr.onDelta = nullptr;
    wr.cancel = nullptr;
    auto r = session.generate(wr);
    if (!r) { std::fprintf(stderr, "lokinfer-decode: warm-up: %s\n", r.status().message().c_str()); return 1; }
  }
  std::vector<text::GenerateResult> results;
  for (int run = 0; run < a.runs; ++run) {
    text::GenerateRequest r = req;
    if (run == 0 && a.stream)
      r.onDelta = [](std::string_view d) {
        std::fwrite(d.data(), 1, d.size(), stdout);
        std::fflush(stdout);
      };
    session.reset();
    auto res = session.generate(r);
    if (!res) {
      std::fprintf(stderr, "\nlokinfer-decode: %s\n", res.status().message().c_str());
      return 1;
    }
    if (run == 0) {
      if (!a.stream) std::fwrite(res->text.data(), 1, res->text.size(), stdout);
      std::fputc('\n', stdout);
      std::fflush(stdout);
    }
    results.push_back(std::move(*res));
    if (gCancel.load()) break;
  }
  const text::GenerateResult& res = results.front();
  auto median = [&](auto get) {
    std::vector<double> v;
    for (const auto& r : results) v.push_back(get(r));
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
  };
  const double ttft = median([](const text::GenerateResult& r) { return r.stats.ttftMs(); });
  const double tpot = median([](const text::GenerateResult& r) { return r.stats.tpotMs(); });
  const auto& st = res.stats;
  const double e2e = (st.t.done - st.t.submit) / 1e6;
  if (a.dumpStats || a.verbose) {
    double peak = 0;
    const double fp = physFootprintGiB(&peak);
    const double kvTok = 2.0 * man["kv"]["layers"].asInt() * man["kv"]["kv_heads"].asInt() * man["kv"]["head_dim"].asInt() * 2;
    std::fprintf(stderr, "[stats] model %s %s @ %s%s\n", man["model"].asString().c_str(), variant.c_str(), a.device.c_str(),
                 a.runs > 1 ? (" | median of " + std::to_string(results.size()) + " runs").c_str() : "");
    std::fprintf(stderr,
                 "[stats] prompt %d tok (cached %d, prefilled %d) | TTFT %s ms (render+tokenize %.2f, prefill %.1f, "
                 "first token %.2f) | prefill %s tok/s\n",
                 st.promptTokens, st.cachedTokens, st.prefilledTokens, fmtMs(ttft).c_str(),
                 (st.t.tokenized - st.t.submit) / 1e6, (st.t.prefillDone - st.t.tokenized) / 1e6,
                 (st.t.firstToken - st.t.prefillDone) / 1e6, fmtMs(st.prefillTokPerS(), 0).c_str());
    std::fprintf(stderr, "[stats] output %d tok | TPOT %s ms | decode %s tok/s | E2E %.2f s | finish %s\n", st.outputTokens,
                 fmtMs(tpot, 2).c_str(), tpot > 0 ? fmtMs(1000.0 / tpot, 1).c_str() : "n/a", e2e / 1000,
                 text::finishName(res.finish));
    std::fprintf(stderr, "[stats] KV %.1f MiB used / %.1f MiB allocated (%.0f KiB/tok) | phys_footprint %.2f GiB (peak %.2f)\n",
                 (st.promptTokens + st.outputTokens) * kvTok / (1 << 20), (*model)->ctxSize() * kvTok / (1 << 20),
                 kvTok / 1024, fp, peak);
    if (a.verbose)
      std::fprintf(stderr, "[stats] decode steps: %d pipelined, %d synchronous | prefill chunks %d\n", st.pipelinedSteps,
                   st.syncSteps, st.prefillChunks);
  }
  if (!a.statsJson.empty()) {
    std::ostringstream j;
    j << "{\"schema\": \"lokinfer.e2e.stats/1\", \"engine\": \"lokinfer\", \"model\": " << jsonString(man["model"].asString())
      << ", \"variant\": " << jsonString(variant) << ", \"device\": " << jsonString(a.device)
      << ", \"load_ms\": " << (*model)->loadMs() << ", \"runs\": " << results.size()
      << ", \"request\": {\"prompt_tokens\": " << st.promptTokens << ", \"cached_tokens\": " << st.cachedTokens
      << ", \"prefilled_tokens\": " << st.prefilledTokens << ", \"raw\": " << (a.raw ? "true" : "false") << "}"
      << ", \"metrics\": {\"ttft_ms\": " << ttft << ", \"tpot_ms\": " << tpot << ", \"e2e_ms\": " << e2e
      << ", \"prefill_tok_s\": " << st.prefillTokPerS() << "}"
      << ", \"output\": {\"tokens\": " << st.outputTokens << ", \"finish_reason\": " << jsonString(text::finishName(res.finish))
      << "}, \"timestamps_ns\": {\"submit\": 0, \"rendered\": " << (st.t.rendered - st.t.submit)
      << ", \"tokenized\": " << (st.t.tokenized - st.t.submit) << ", \"prefill_done\": " << (st.t.prefillDone - st.t.submit)
      << ", \"first_token\": " << (st.t.firstToken - st.t.submit)
      << ", \"first_emit\": " << (st.t.firstEmit ? st.t.firstEmit - st.t.submit : 0)
      << ", \"last_emit\": " << (st.t.lastEmit ? st.t.lastEmit - st.t.submit : 0) << "}}\n";
    if (a.statsJson == "-") {
      std::fputs(j.str().c_str(), stderr);
    } else {
      std::ofstream(a.statsJson) << j.str();
    }
  }
  return gCancel.load() ? 130 : 0;
}
