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
#include <cerrno>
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
#include "lokinfer/text/options.h"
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
      --think on|off|auto   the template's thinking switch (enable_thinking; auto = the template's default)
      --reasoning-effort E  the template's reasoning_effort (e.g. low / high / max; default: the template's)
      --template-kwargs JSON extra template variables
      --raw                 no chat template: the text is tokenized as is (special tokens allowed)
      --ignore-eos          don't stop on end-of-generation ids
      --pipeline-depth 0|1  decode steps launched before the previous token is read (default 1)
      --no-stream           print the text once at the end
      --show-prompt         rendered prompt + ids to stderr
      --dry-run             render + tokenize only: print the token count and ids, exit
      --warmup N            untimed warm-up requests before the timed one (default 0; load already warms up once)
      --runs N              repeat the timed request N times (cold cache each), print the median
      --temp F, --top-k N, --top-p F, --min-p F, --repeat-penalty F, -s/--seed N, --greedy (= --temp 0)
                            sampling (default: the model's e2e_options.json defaults for the mode)
      --stop STR            stop string (repeatable); the match is not printed
      --mode decode|chat|bench  defaults section + constraints (bench: greedy, ignore-EOS forced; overriding them is an error)
      --config FILE         JSON config layer {knob: value}; --opt KNOB=VALUE sets any knob; --print-config prints the
                            resolved config (value + source per knob) and its hash, then exits
      --dump-stats          stats block on stderr at exit
      --stats-json PATH|-   machine-readable stats (- = stderr)
  -v, --verbose             resolved settings and per-phase timings
      --quiet               no banner
)";

struct Args {
  std::vector<std::pair<std::string, std::pair<std::string, std::string>>> knobs;  // key -> (value, flag)
  std::vector<std::string> stops;
  std::string configFile, mode = "decode";
  bool printConfig = false;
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
    else if (f == "-n" || f == "--max-output-tokens") a.knobs.push_back({"gen.max_output_tokens", {need(i), f}});
    else if (f == "--temp") a.knobs.push_back({"sampler.temperature", {need(i), f}});
    else if (f == "--greedy") a.knobs.push_back({"sampler.temperature", {"0", f}});
    else if (f == "--top-k") a.knobs.push_back({"sampler.top_k", {need(i), f}});
    else if (f == "--top-p") a.knobs.push_back({"sampler.top_p", {need(i), f}});
    else if (f == "--min-p") a.knobs.push_back({"sampler.min_p", {need(i), f}});
    else if (f == "--repeat-penalty") a.knobs.push_back({"sampler.repeat_penalty", {need(i), f}});
    else if (f == "-s" || f == "--seed") a.knobs.push_back({"sampler.seed", {need(i), f}});
    else if (f == "--stop") a.stops.push_back(need(i));
    else if (f == "--mode") a.mode = need(i);
    else if (f == "--config") a.configFile = need(i);
    else if (f == "--print-config") a.printConfig = true;
    else if (f == "--opt") {
      const std::string kv = need(i);
      const size_t eq = kv.find('=');
      if (eq == std::string::npos) usageError("--opt KNOB=VALUE");
      a.knobs.push_back({kv.substr(0, eq), {kv.substr(eq + 1), "--opt " + kv.substr(0, eq)}});
    }
    else if (f == "--dtype") a.dtype = need(i);
    else if (f == "-d" || f == "--device") a.device = need(i);
    else if (f == "-c" || f == "--ctx-size") a.knobs.push_back({"ctx.size", {need(i), f}});
    else if (f == "-sys" || f == "--system") a.system = need(i);
    else if (f == "--date") a.date = need(i), a.knobs.push_back({"template.date", {a.date, f}});
    else if (f == "--think") a.knobs.push_back({"template.thinking", {need(i), f}});
    else if (f == "--reasoning-effort") a.knobs.push_back({"template.reasoning_effort", {need(i), f}});
    else if (f == "--template-kwargs") a.kwargs = need(i);
    else if (f == "--raw") a.raw = true;
    else if (f == "--ignore-eos") a.knobs.push_back({"stop.ignore_eos", {"true", f}});
    else if (f == "--pipeline-depth") a.knobs.push_back({"decode.pipeline_depth", {need(i), f}});
    else if (f == "--no-stream") a.stream = false, a.knobs.push_back({"out.stream", {"false", f}});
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
  if (!a.havePrompt && a.promptFile.empty() && !a.printConfig) usageError("one of --prompt / --prompt-file is required");
  if (a.mode != "decode" && a.mode != "chat" && a.mode != "bench") usageError("--mode: decode, chat or bench");
  if (a.raw && (!a.system.empty() || a.kwargs != "{}" || !a.date.empty()))
    usageError("--raw has no template: --system / --template-kwargs / --date don't apply");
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


// A model folder whose manifest says "format": "lokinfer-python/1" runs its own generation loop in Python (an
// out-of-core model: Mistral 5 Nano, models/mn5/cli.py). Hand the unchanged arguments to that runner, which mirrors
// this tool's flags, output and stats. Runs before argument parsing: the runner may accept model-specific flags.
void execPythonRunner(int argc, char** argv, const char* tool) {
  std::string model;
  for (int i = 1; i + 1 < argc; ++i)
    if (!std::strcmp(argv[i], "-m") || !std::strcmp(argv[i], "--model")) model = argv[i + 1];
  if (model.empty()) return;
  const std::string dir = model.find('/') != std::string::npos
                              ? model
                              : std::string(std::getenv("HOME") ? std::getenv("HOME") : "") + "/.cache/lokinfer/models/" + model;
  auto man = json::parseFile(dir + "/manifest.json");
  if (!man || (*man)["format"].asString() != "lokinfer-python/1") return;
  const std::string py = (*man)["python"].asString(), root = (*man)["root"].asString(),
                    mod = (*man)["module"].asString();
  const char* old = std::getenv("PYTHONPATH");
  setenv("PYTHONPATH", (root + (old && *old ? std::string(":") + old : "")).c_str(), 1);
  std::vector<std::string> args = {py, "-m", mod, tool};
  for (int i = 1; i < argc; ++i) args.push_back(argv[i]);
  std::vector<char*> cargs;
  for (auto& x : args) cargs.push_back(x.data());
  cargs.push_back(nullptr);
  execv(py.c_str(), cargs.data());
  std::fprintf(stderr, "lokinfer-decode: cannot run %s (%s): %s\n", py.c_str(), (dir + "/manifest.json").c_str(),
               std::strerror(errno));
  std::exit(1);
}

}  // namespace

int main(int argc, char** argv) {
  execPythonRunner(argc, argv, "decode");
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
  text::E2EConfig cfg(a.device, a.mode);
  {
    std::ifstream f(dir + "/e2e_options.json");
    if (f) {
      auto o = json::parseFile(dir + "/e2e_options.json");
      if (!o) usageError(o.status().message());
      if (Status st = cfg.applyModelDefaults(*o); !st) usageError(st.message());
    }
  }
  if (!a.configFile.empty())
    if (Status st = cfg.applyFile(a.configFile); !st) usageError(st.message());
  cfg.applyEnv();
  for (const auto& [k, vf] : a.knobs)
    if (Status st = cfg.setCli(k, vf.first, vf.second); !st) usageError(st.message());
  std::vector<std::string> warnings;
  if (Status st = cfg.resolve(warnings); !st) {
    std::fprintf(stderr, "lokinfer-decode: %s", st.message().c_str());
    return 2;
  }
  for (const auto& w : warnings) std::fprintf(stderr, "%s\n", w.c_str());
  std::string modelSha;
  {
    auto man = json::parseFile(dir + "/manifest.json");
    if (man) for (const auto& [n, h] : (*man)["sha256"].object) modelSha += n + ":" + h.asString() + ";";
  }
  const std::string cfgHash = cfg.hash(modelSha);
  if (a.printConfig) {
    std::printf("{\"config\": %s, \"hash\": \"%s\"}\n", cfg.toJson(true).c_str(), cfgHash.c_str());
    return 0;
  }
  a.stream = cfg.flag("out.stream");
  text::LoadOptions lo;
  cfg.applyTo(lo);
  auto model = text::TextModel::load(dir, lo);
  if (!model) {
    std::fprintf(stderr, "lokinfer-decode: %s\n", model.status().message().c_str());
    return model.status().message().find("cannot open") != std::string::npos ? 2 : 1;
  }
  const json::Value& man = (*model)->manifest();
  const std::string variant = man["variant"].asString();
  if (!a.dtype.empty() && a.dtype != variant) usageError("dtype " + a.dtype + " is not in this model folder (it has " + variant + ")");
  if (!a.quiet)
    std::fprintf(stderr, "lokinfer-decode: %s %s @ %s | ctx %d | load %.0f ms | config %s\n", man["model"].asString().c_str(),
                 variant.c_str(), a.device.c_str(), (*model)->ctxSize(), (*model)->loadMs(), cfgHash.substr(0, 12).c_str());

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
  }
  cfg.applyTo(req);  // sampling, max tokens, ignore-EOS, date
  req.stopStrings = a.stops;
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
    // KV bytes: per group (manifest kv_groups; the older "kv" = one linear group). A ring group holds at most its rows;
    // KiB/tok = the growth of the linear groups
    const int nTok = st.promptTokens + st.outputTokens, ctxN = (*model)->ctxSize();
    double kvUsed = 0, kvAlloc = 0, kvTok = 0;
    const auto addGroup = [&](double layers, double width, double rows) {
      const double perTok = 2.0 * layers * width * 2;
      kvUsed += perTok * (rows > 0 ? std::min<double>(nTok, rows) : nTok);
      kvAlloc += perTok * (rows > 0 ? rows : ctxN);
      if (rows <= 0) kvTok += perTok;
    };
    if (man["kv_groups"].isArray())
      for (const auto& g : man["kv_groups"].array)
        if (g["kind"].asString() == "state") {  // a recurrent state: fixed size
          double b = g["dtype"].asString() == "f32" ? 4 : 2;
          for (const auto& d : g["shape"].array) b *= d.asInt();
          kvUsed += b;
          kvAlloc += b;
        } else
          addGroup(g["layers"].asInt(), g["width"].asInt(), g["rows"].isNumber() ? g["rows"].asInt() : 0);
    else
      addGroup(man["kv"]["layers"].asInt(), man["kv"]["kv_heads"].asInt() * man["kv"]["head_dim"].asInt(), 0);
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
                 kvUsed / (1 << 20), kvAlloc / (1 << 20), kvTok / 1024, fp, peak);
    if (a.verbose)
      std::fprintf(stderr, "[stats] decode steps: %d pipelined, %d synchronous | prefill chunks %d\n", st.pipelinedSteps,
                   st.syncSteps, st.prefillChunks);
  }
  if (!a.statsJson.empty()) {
    std::ostringstream j;
    j << "{\"schema\": \"lokinfer.e2e.stats/1\", \"engine\": \"lokinfer\", \"config_hash\": \"" << cfgHash
      << "\", \"config\": " << cfg.toJson(true) << ", \"model\": " << jsonString(man["model"].asString())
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
