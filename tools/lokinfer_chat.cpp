// lokinfer-chat: interactive chat with a text LLM (docs/how-to-port-transformer-model.txt "CLI Tool: Chat"; flags,
// commands and Ctrl+C rules: docs/how-to-port-transformer-model-details.md "CLI Tool: Chat"). The model loads once;
// every turn re-renders the whole conversation, and the session's KV cache is reused up to the longest common token
// prefix, so a turn prefills only what is new. One Ctrl+C stops the current answer (kept in the history), a second
// one exits; at the prompt, Ctrl+D (or /exit) exits.
//
//   lokinfer-chat -m llama-3.2-1b-instruct [--system TEXT] [--temp 0.6] [--greedy]
#include <editline/readline.h>
#include <signal.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "lokinfer/text/json.h"
#include "lokinfer/text/options.h"
#include "lokinfer/text/pipeline.h"
#include "python_runner.h"

using namespace lk;

namespace {

std::atomic<bool> gCancel{false};
std::atomic<bool> gGenerating{false};
std::atomic<int> gSigints{0};
std::atomic<int64_t> gLastSigintMs{0};

int64_t nowMs() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void onSigint(int) {  // async-signal-safe: atomics and _exit only
  const int64_t t = nowMs();
  const int64_t last = gLastSigintMs.exchange(t);
  if (gGenerating.load()) {
    if (gCancel.load()) _exit(130);  // second Ctrl+C while the first is still being honoured
    gCancel.store(true);
    return;
  }
  if (t - last < 2000) _exit(130);  // twice at the prompt within 2 s
  gSigints.fetch_add(1);
}

const char* kUsage = R"(usage: lokinfer-chat -m MODEL [options]

  -m, --model ID|DIR          model id (a folder in ~/.cache/lokinfer/models/) or a model folder path
  -p, --prompt TEXT           first user message, then interactive
  -st, --single-turn          answer the first message and exit
  -sys, --system TEXT         system message
      --date "26 Jul 2024"    the template's date (default: today, fixed for the session)
      --think on|off|auto     thinking (enable_thinking; default: the model's e2e_options / the template's default)
      --reasoning-effort E    the template's reasoning_effort (e.g. low / high / max)
      --temp F --top-k N --top-p F --min-p F --repeat-penalty F --seed N
                              sampling (default: the model's generation_config values); --greedy = --temp 0
      --max-turn-tokens N     per-answer cap (default 4096)
  -c, --ctx-size N            KV capacity in tokens (default 8192)
      --on-overflow truncate-oldest|stop   when the next turn does not fit (default truncate-oldest)
      --interrupt keep|drop   what happens to an answer cut by Ctrl+C (default keep)
      --no-stats              no per-turn stats line
      --config FILE, --opt KNOB=VALUE, --print-config   the E2E config layers (as lokinfer-decode, mode chat)
  In the chat: /help, /exit, /clear, /regen, /undo, /system TEXT, /set temp|top_p|top_k|min_p|seed|max_tokens V,
  /show stats|tokens|template|config; a line ending with \ continues; """ opens / closes a multi-line message.
)";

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

struct Msg {
  std::string role, content;
};

json::Value toJson(const std::vector<Msg>& msgs) {
  std::string s = "[";
  for (size_t i = 0; i < msgs.size(); ++i)
    s += (i ? "," : "") + std::string("{\"role\":") + jsonString(msgs[i].role) + ",\"content\":" + jsonString(msgs[i].content) + "}";
  return *json::parse(s + "]");
}

[[noreturn]] void usageError(const std::string& msg) {
  std::fprintf(stderr, "lokinfer-chat: %s\n\n%s", msg.c_str(), kUsage);
  std::exit(2);
}

bool readMessage(bool tty, std::string& out) {
  out.clear();
  bool block = false;
  while (true) {
    std::string line;
    if (tty) {
      char* l = readline(out.empty() && !block ? "> " : ". ");
      if (!l) return !out.empty();
      line = l;
      free(l);
    } else if (!std::getline(std::cin, line)) {
      return !out.empty();
    }
    if (line == "\"\"\"") {
      if (block) return true;
      block = true;
      continue;
    }
    if (block) {
      out += (out.empty() ? "" : "\n") + line;
      continue;
    }
    if (!line.empty() && line.back() == '\\') {
      out += line.substr(0, line.size() - 1) + "\n";
      continue;
    }
    out += line;
    if (tty && !out.empty()) add_history(out.c_str());
    return true;
  }
}

}  // namespace

int main(int argc, char** argv) {
  lk::tools::execPythonRunner(argc, argv, "chat");
  std::string model, first, system, date, onOverflow = "truncate-oldest", interrupt = "keep";
  bool single = false, stats = true, greedy = false;
  int maxTurn = 4096, ctx = 0;
  text::SamplingParams sp;
  std::vector<std::pair<std::string, std::pair<std::string, std::string>>> knobs;
  std::string configFile;
  bool printConfig = false;
  auto need = [&](int& i) -> std::string {
    if (i + 1 >= argc) usageError(std::string("missing value for ") + argv[i]);
    return argv[++i];
  };
  for (int i = 1; i < argc; ++i) {
    const std::string f = argv[i];
    if (f == "-h" || f == "--help") { std::fputs(kUsage, stdout); return 0; }
    else if (f == "-m" || f == "--model") model = need(i);
    else if (f == "-p" || f == "--prompt") first = need(i);
    else if (f == "-st" || f == "--single-turn") single = true;
    else if (f == "-sys" || f == "--system") system = need(i);
    else if (f == "--date") date = need(i);
    else if (f == "--think") knobs.push_back({"template.thinking", {need(i), f}});
    else if (f == "--reasoning-effort") knobs.push_back({"template.reasoning_effort", {need(i), f}});
    else if (f == "--temp") knobs.push_back({"sampler.temperature", {need(i), f}});
    else if (f == "--top-k") knobs.push_back({"sampler.top_k", {need(i), f}});
    else if (f == "--top-p") knobs.push_back({"sampler.top_p", {need(i), f}});
    else if (f == "--min-p") knobs.push_back({"sampler.min_p", {need(i), f}});
    else if (f == "--repeat-penalty") knobs.push_back({"sampler.repeat_penalty", {need(i), f}});
    else if (f == "--seed") knobs.push_back({"sampler.seed", {need(i), f}});
    else if (f == "--greedy") greedy = true, knobs.push_back({"sampler.temperature", {"0", f}});
    else if (f == "--max-turn-tokens") knobs.push_back({"gen.max_output_tokens", {need(i), f}});
    else if (f == "-c" || f == "--ctx-size") knobs.push_back({"ctx.size", {need(i), f}});
    else if (f == "--config") configFile = need(i);
    else if (f == "--print-config") printConfig = true;
    else if (f == "--opt") {
      const std::string kv = need(i);
      const size_t eq = kv.find('=');
      if (eq == std::string::npos) usageError("--opt KNOB=VALUE");
      knobs.push_back({kv.substr(0, eq), {kv.substr(eq + 1), "--opt " + kv.substr(0, eq)}});
    }
    else if (f == "--on-overflow") onOverflow = need(i);
    else if (f == "--interrupt") interrupt = need(i);
    else if (f == "--no-stats") stats = false;
    else usageError("unknown option " + f);
  }
  if (model.empty()) usageError("-m/--model is required");
  if (onOverflow != "truncate-oldest" && onOverflow != "stop") usageError("--on-overflow: truncate-oldest or stop");
  if (interrupt != "keep" && interrupt != "drop") usageError("--interrupt: keep or drop");
  if (single && first.empty()) usageError("--single-turn needs --prompt");
  const std::string dir = model.find('/') != std::string::npos
                              ? model
                              : std::string(std::getenv("HOME") ? std::getenv("HOME") : "") + "/.cache/lokinfer/models/" + model;
  text::E2EConfig cfg("mac-gpu", "chat");
  if (auto o = json::parseFile(dir + "/e2e_options.json"))
    if (Status st = cfg.applyModelDefaults(*o); !st) usageError(st.message());
  if (!configFile.empty())
    if (Status st = cfg.applyFile(configFile); !st) usageError(st.message());
  cfg.applyEnv();
  for (const auto& [k, vf] : knobs)
    if (Status st = cfg.setCli(k, vf.first, vf.second); !st) usageError(st.message());
  std::vector<std::string> warnings;
  if (Status st = cfg.resolve(warnings); !st) {
    std::fprintf(stderr, "lokinfer-chat: %s", st.message().c_str());
    return 2;
  }
  for (const auto& w : warnings) std::fprintf(stderr, "%s\n", w.c_str());
  if (printConfig) {
    std::printf("{\"config\": %s}\n", cfg.toJson(true).c_str());
    return 0;
  }
  {
    text::GenerateRequest proto;
    cfg.applyTo(proto);
    sp = proto.sampling;
    maxTurn = proto.maxOutputTokens > 0 ? proto.maxOutputTokens : maxTurn;
  }
  text::LoadOptions lo;
  cfg.applyTo(lo);
  (void)ctx;
  auto m = text::TextModel::load(dir, lo);
  if (!m) {
    std::fprintf(stderr, "lokinfer-chat: %s\n", m.status().message().c_str());
    return 1;
  }
  const json::Value& man = (*m)->manifest();
  (void)greedy;
  if (sp.seed == 0) sp.seed = static_cast<uint64_t>(std::time(nullptr));
  if (date.empty()) {  // the session start date, fixed for the whole session (midnight must not invalidate the cache)
    char b[32];
    const std::time_t t = std::time(nullptr);
    std::strftime(b, sizeof b, "%d %b %Y", std::localtime(&t));
    date = b;
  }
  json::Value kwargs = *json::parse("{\"date_string\":" + jsonString(date) + "}");
  {  // template.thinking (on / off) -> enable_thinking, the same rule as lokinfer-decode (E2EConfig::applyTo)
    text::GenerateRequest proto;
    proto.templateKwargs = kwargs;
    cfg.applyTo(proto);
    if (proto.templateKwargs.object.count("enable_thinking"))
      kwargs.object["enable_thinking"] = proto.templateKwargs.object["enable_thinking"];
  }
  std::fprintf(stderr, "lokinfer-chat: %s %s | ctx %d | load %.0f ms | temp %.2f top-p %.2f top-k %d seed %llu\n",
               man["model"].asString().c_str(), man["variant"].asString().c_str(), (*m)->ctxSize(), (*m)->loadMs(),
               sp.temperature, sp.topP, sp.topK, static_cast<unsigned long long>(sp.seed));
  const bool tty = isatty(STDIN_FILENO);
  if (tty) std::fprintf(stderr, "Type /help for commands. Ctrl+C stops an answer; Ctrl+C twice or Ctrl+D exits.\n");

  struct sigaction sa{};
  sa.sa_handler = onSigint;
  sigemptyset(&sa.sa_mask);
  sigaction(SIGINT, &sa, nullptr);

  text::Session session(*m);
  std::vector<Msg> history;
  if (!system.empty()) history.push_back({"system", system});
  text::GenerateResult last;
  bool haveLast = false;
  int turn = 0;

  auto answer = [&](bool regen) -> int {
    // overflow: drop the oldest user + assistant pairs (never the system message) until prompt + answer fit
    while (true) {
      auto ids = (*m)->renderIds(toJson(history), kwargs, true, false);
      if (!ids) {
        std::fprintf(stderr, "lokinfer-chat: %s\n", ids.status().message().c_str());
        return 1;
      }
      if (static_cast<int>(ids->size()) + std::min(maxTurn, 256) <= (*m)->ctxSize()) break;
      size_t firstUser = history.size() && history[0].role == "system" ? 1 : 0;
      if (onOverflow == "stop" || history.size() - firstUser <= 1) {
        std::fprintf(stderr, "[context full: %zu tokens; /clear to start over]\n", ids->size());
        history.pop_back();
        return 0;
      }
      history.erase(history.begin() + static_cast<std::ptrdiff_t>(firstUser),
                    history.begin() + static_cast<std::ptrdiff_t>(std::min(firstUser + 2, history.size() - 1)));
      std::fprintf(stderr, "[context: dropped the oldest turn]\n");
    }
    text::GenerateRequest r;
    r.messages = toJson(history);
    r.templateKwargs = kwargs;
    r.maxOutputTokens = maxTurn;
    r.sampling = sp;
    if (regen) r.sampling.seed = sp.seed + static_cast<uint64_t>(turn) * 7919 + 1;
    else r.sampling.seed = sp.seed + static_cast<uint64_t>(turn);
    r.cancel = &gCancel;
    // reasoning (models with thinking on) shown dimmed on a terminal, then the answer; history keeps the answer only
    // (the templates drop earlier turns' thoughts anyway)
    const bool color = isatty(STDOUT_FILENO);
    auto inThought = std::make_shared<bool>(false);
    r.onReasoningDelta = [color, inThought](std::string_view d) {
      if (!*inThought) std::fputs(color ? "\x1b[2m[thinking] " : "[thinking] ", stdout), *inThought = true;
      std::fwrite(d.data(), 1, d.size(), stdout);
      std::fflush(stdout);
    };
    r.onDelta = [color, inThought](std::string_view d) {
      if (*inThought) std::fputs(color ? "\x1b[0m\n" : "\n", stdout), *inThought = false;
      std::fwrite(d.data(), 1, d.size(), stdout);
      std::fflush(stdout);
    };
    gCancel.store(false);
    gGenerating.store(true);
    auto res = session.generate(r);
    gGenerating.store(false);
    if (*inThought && color) std::fputs("\x1b[0m", stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
    if (!res) {
      std::fprintf(stderr, "lokinfer-chat: %s\n", res.status().message().c_str());
      history.pop_back();
      return 1;
    }
    ++turn;
    const bool cut = res->finish == text::Finish::Interrupt;
    if (cut) std::fprintf(stderr, "[interrupted]\n");
    if (!cut || interrupt == "keep") history.push_back({"assistant", res->text});
    last = *res;
    haveLast = true;
    if (stats) {
      const auto& st = res->stats;
      char tp[64] = "n/a";
      if (st.tpotMs() > 0) std::snprintf(tp, sizeof tp, "%.2f ms | %.1f tok/s", st.tpotMs(), 1000.0 / st.tpotMs());
      std::fprintf(stderr, "[turn %d | prompt %d tok: cached %d, prefilled %d | TTFT %.1f ms | %d tok | TPOT %s | ctx %d/%d | "
                           "finish %s]\n",
                   turn, st.promptTokens, st.cachedTokens, st.prefilledTokens, st.ttftMs(), st.outputTokens, tp,
                   st.promptTokens + st.outputTokens, (*m)->ctxSize(), text::finishName(res->finish));
    }
    return 0;
  };

  std::string line = first;
  bool pending = !first.empty();
  while (true) {
    if (!pending) {
      gSigints.store(0);
      if (!readMessage(tty, line)) break;  // Ctrl+D / EOF
      if (gSigints.load() && line.empty()) {
        std::fprintf(stderr, "(Ctrl+C again or Ctrl+D to exit)\n");
        continue;
      }
    }
    pending = false;
    if (line.empty()) continue;
    if (line[0] == '/' && !(line.size() > 1 && line[1] == '/')) {
      std::istringstream ss(line);
      std::string cmd, a, b;
      ss >> cmd >> a;
      std::getline(ss, b);
      if (!b.empty() && b[0] == ' ') b.erase(0, 1);
      if (cmd == "/exit" || cmd == "/quit" || cmd == "/bye") break;
      if (cmd == "/help" || cmd == "/?") { std::fputs(kUsage, stderr); continue; }
      if (cmd == "/clear" || cmd == "/reset") {
        history.erase(history.begin() + (history.size() && history[0].role == "system" ? 1 : 0), history.end());
        session.reset();
        std::fprintf(stderr, "[cleared]\n");
        continue;
      }
      if (cmd == "/undo") {
        while (!history.empty() && history.back().role == "assistant") history.pop_back();
        if (!history.empty() && history.back().role == "user") history.pop_back();
        continue;
      }
      if (cmd == "/regen") {
        if (history.empty() || history.back().role != "assistant") { std::fprintf(stderr, "[nothing to regenerate]\n"); continue; }
        history.pop_back();
        answer(true);
        continue;
      }
      if (cmd == "/system") {
        const std::string text = a + (b.empty() ? "" : " " + b);
        if (!history.empty() && history[0].role == "system") history[0].content = text;
        else history.insert(history.begin(), {"system", text});
        continue;
      }
      if (cmd == "/set") {
        const double v = std::atof(b.c_str());
        if (a == "temp") sp.temperature = v;
        else if (a == "top_p") sp.topP = v;
        else if (a == "top_k") sp.topK = static_cast<int>(v);
        else if (a == "min_p") sp.minP = v;
        else if (a == "seed") sp.seed = static_cast<uint64_t>(v);
        else if (a == "max_tokens") maxTurn = static_cast<int>(v);
        else { std::fprintf(stderr, "[/set: temp, top_p, top_k, min_p, seed, max_tokens]\n"); continue; }
        std::fprintf(stderr, "[%s = %s]\n", a.c_str(), b.c_str());
        continue;
      }
      if (cmd == "/show") {
        if (a == "template") {
          auto t = (*m)->render(toJson(history), kwargs, true);
          std::fprintf(stderr, "%s\n", t ? t->c_str() : t.status().message().c_str());
        } else if (a == "tokens") {
          std::fprintf(stderr, "[ctx %zu cached / %d capacity]\n", session.cachedIds().size(), (*m)->ctxSize());
        } else if (a == "config") {
          std::fprintf(stderr, "[temp %.2f top-p %.2f top-k %d min-p %.2f seed %llu max_tokens %d date %s]\n", sp.temperature,
                       sp.topP, sp.topK, sp.minP, static_cast<unsigned long long>(sp.seed), maxTurn, date.c_str());
        } else if (haveLast) {
          const auto& st = last.stats;
          std::fprintf(stderr, "[prompt %d (cached %d) | TTFT %.1f ms | out %d | TPOT %.2f ms | finish %s]\n", st.promptTokens,
                       st.cachedTokens, st.ttftMs(), st.outputTokens, st.tpotMs(), text::finishName(last.finish));
        }
        continue;
      }
      std::fprintf(stderr, "[unknown command %s: /help]\n", cmd.c_str());
      continue;
    }
    if (line.rfind("//", 0) == 0) line.erase(0, 1);
    history.push_back({"user", line});
    answer(false);
    if (single) break;
  }
  return 0;
}
