// lokinfer-server-bench: the S2 server perf measurements (docs/impl-notes/lokinfer-server-s2.md "Measurements"), with a
// raw-socket client so the client adds no parsing / event-loop latency. The server stamps each event with the
// engine-side time it was produced (request extension "lk_stamps": an SSE comment ": lk_t <ns>" before the event);
// both sides use CLOCK_UPTIME_RAW (lk::text::nowNs), so the difference is the server path + loopback + client read.
//
//   lokinfer-server-bench stream  --port P [--tokens 2000] [--runs 5] [--prompt long]
//       per-event latency (engine event -> client read) p50 / p90 / p99 / max, connect -> role chunk, and the
//       throughput cost per token (wall time / tokens) at whatever mock token delay the server runs;
//       --keepalive 1 sends every run on one connection (connect_to_role is then request -> role chunk)
//       Also: the handoff split (event -> HTTP thread awake, awake -> client read: the stamp line carries both) and
//       with --allocs 1, operator-new allocations per token (/lk/stats "allocs" before / after each run).
//   lokinfer-server-bench floor [--tokens 2000] [--pace-us 1000]
//       the OS floor of the same path without HTTP: a producer thread stamps an event and wakes a writer thread
//       (mutex + condition variable), which send()s a ~200 B SSE line on a loopback TCP socket; a blocking reader
//       stamps recv(). Same split as above. --direct 1: the producer send()s itself (no thread handoff).
//   lokinfer-server-bench parse [--kb 400] [--runs 50]
//       in-process request cost on a synthetic coding-agent conversation of ~KB kilobytes (system prompt, 7 tools,
//       turns of read / edit / bash tool calls with code-file results: escapes, quotes, some UTF-8): json::parse,
//       parseChatRequest (incl. message normalization), and the mock model's render + byte tokenize. Median ms.
//   lokinfer-server-bench render --tokenizer tokenizer.json|.lktok --template chat_template.jinja [--bos <bos>]
//                                [--tokens 10000,50000,100000] [--runs 10] [--corpus LIST]
//       (--corpus: a file listing paths, one per line; tool results cycle through those files, < 20 KB each)
//       a real chat template + tokenizer on the same synthetic agent conversation grown to ~N prompt tokens: body parse
//       + request mapping, template render, segment encode (encodeTemplateSegments, as TextModel::renderIds). Median ms.
//   lokinfer-server-bench tokcheck --tokenizer T --goldens tests/data/text/gemma4/tokenizer.json [--dump OUT ...]
//       encode check: every golden case (text, parse_special) against Hugging Face's ids; with --dump, also writes the
//       ids of the render bench's conversations (same flags as render) for a before / after differential;
//       --template-goldens tests/data/text/<model>/template_*.json (with --template, --bos): render + encode vs HF.
//   lokinfer-server-bench foreign --port P [--tokens 200] [--runs 10] [--model m] [--prompt "Once upon a time"]
//       any OpenAI-compatible server (lokinfer-server, llama-server, mlx_lm.server) on one kept-alive connection, the
//       same request each run (temperature 0, ignore_eos, include_usage): client-side request -> first content,
//       content inter-arrival gaps, request -> last content; and, when the server reports llama.cpp-style
//       `timings` (prompt_ms + predicted_ms), overhead = (request -> last content) - (prompt_ms + predicted_ms).
//   lokinfer-server-bench cancel  --port P [--runs 20] [--after 5]
//       closes the connection after N content events; reads /lk/stats: close -> cancel flag set (HTTP thread) and
//       close -> engine stopped
// Output: one JSON object on stdout.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <mutex>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "lokinfer/server/mock.h"
#include "lokinfer/server/openai.h"
#include "lokinfer/text/jinja.h"
#include "lokinfer/text/json.h"
#include "lokinfer/text/tokenizer.h"
#include "lokinfer/text/pipeline.h"

using lk::text::nowNs;

namespace {

int connectTo(int port) {
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return -1;
  int one = 1;
  setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
  setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(static_cast<uint16_t>(port));
  a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0) {
    close(fd);
    return -1;
  }
  return fd;
}

bool sendAll(int fd, const std::string& s) {
  size_t off = 0;
  while (off < s.size()) {
    ssize_t n = send(fd, s.data() + off, s.size() - off, 0);
    if (n <= 0) return false;
    off += static_cast<size_t>(n);
  }
  return true;
}

std::string post(const std::string& path, const std::string& body) {
  return "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nAuthorization: Bearer x\r\n"
         "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
}

std::string get(int port, const std::string& path) {
  int fd = connectTo(port);
  if (fd < 0) return {};
  sendAll(fd, "GET " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
  std::string r;
  char buf[65536];
  ssize_t n;
  while ((n = recv(fd, buf, sizeof buf, 0)) > 0) r.append(buf, static_cast<size_t>(n));
  close(fd);
  const size_t h = r.find("\r\n\r\n");
  return h == std::string::npos ? std::string() : r.substr(h + 4);
}

// Incremental HTTP/1.1 chunked body decoder feeding SSE lines.
struct SseReader {
  std::string raw, body;
  bool headersDone = false;
  bool chunked = true;  // false: a close-delimited body (HTTP/1.0-style servers)
  size_t chunkLeft = 0;
  bool inSize = true, ended = false;
  // feeds bytes; appends decoded body bytes to `body`
  void feed(const char* d, size_t n) {
    raw.append(d, n);
    if (!headersDone) {
      const size_t h = raw.find("\r\n\r\n");
      if (h == std::string::npos) return;
      headersDone = true;
      std::string head = raw.substr(0, h);
      for (char& c : head) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
      chunked = head.find("transfer-encoding: chunked") != std::string::npos;
      raw.erase(0, h + 4);
    }
    if (!chunked) {
      body += raw;
      raw.clear();
      return;
    }
    for (;;) {
      if (inSize) {
        const size_t e = raw.find("\r\n");
        if (e == std::string::npos) return;
        chunkLeft = std::strtoul(raw.substr(0, e).c_str(), nullptr, 16);
        raw.erase(0, e + 2);
        if (chunkLeft == 0) {
          ended = true;
          return;
        }
        inSize = false;
      }
      if (raw.size() < chunkLeft + 2) {
        const size_t take = std::min(raw.size(), chunkLeft);
        body.append(raw, 0, take);
        raw.erase(0, take);
        chunkLeft -= take;
        if (chunkLeft > 0 || raw.size() < 2) return;
      } else {
        body.append(raw, 0, chunkLeft);
        raw.erase(0, chunkLeft);
        chunkLeft = 0;
      }
      raw.erase(0, 2);  // CRLF after the chunk
      inSize = true;
    }
  }
};

double pct(std::vector<double> v, double p) {
  if (v.empty()) return -1;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, static_cast<size_t>(p * static_cast<double>(v.size() - 1) + 0.5))];
}

std::string stats(const std::vector<double>& v) {
  char b[256];
  std::snprintf(b, sizeof b, "{\"n\":%zu,\"p50\":%.1f,\"p90\":%.1f,\"p99\":%.1f,\"max\":%.1f}", v.size(), pct(v, .5),
                pct(v, .9), pct(v, .99), pct(v, 1.0));
  return b;
}

std::string stats3(const std::vector<double>& v) {
  char b[256];
  std::snprintf(b, sizeof b, "{\"n\":%zu,\"min\":%.3f,\"p50\":%.3f,\"max\":%.3f}", v.size(), pct(v, 0), pct(v, .5),
                pct(v, 1.0));
  return b;
}

// The OS floor of the per-token path (see the header): producer -> condvar -> writer send() -> loopback -> reader.
int floorMode(int tokens, int paceUs, bool direct) {
  int ls = socket(AF_INET, SOCK_STREAM, 0);
  int one = 1;
  setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  socklen_t al = sizeof a;
  if (bind(ls, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0 || listen(ls, 1) != 0) return 1;
  getsockname(ls, reinterpret_cast<sockaddr*>(&a), &al);
  int cfd = connectTo(ntohs(a.sin_port));
  int sfd = accept(ls, nullptr, nullptr);
  setsockopt(sfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
  std::mutex mu;
  std::condition_variable cv;
  std::deque<uint64_t> q;
  bool end = false;
  std::thread writer([&] {
    std::string line;
    for (;;) {
      std::unique_lock<std::mutex> lk(mu);
      cv.wait(lk, [&] { return !q.empty() || end; });
      if (q.empty()) break;
      const uint64_t ev = q.front();
      q.pop_front();
      lk.unlock();
      const uint64_t woke = nowNs();
      line = ": lk_t " + std::to_string(ev) + " " + std::to_string(woke) + "\n";
      line += "data: {\"id\":\"chatcmpl-0123456789abcdef01234567\",\"object\":\"chat.completion.chunk\",\"created\":1,"
              "\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"x\"},\"finish_reason\":null}]}\n\n";
      sendAll(sfd, line);
    }
  });
  std::vector<double> lat, wake, rest;
  std::thread reader([&] {
    std::string body;
    size_t parsed = 0;
    char buf[65536];
    int got = 0;
    while (got < tokens) {
      ssize_t n = recv(cfd, buf, sizeof buf, 0);
      if (n <= 0) break;
      const uint64_t t = nowNs();
      body.append(buf, static_cast<size_t>(n));
      for (;;) {
        const size_t e = body.find('\n', parsed);
        if (e == std::string::npos) break;
        if (body.compare(parsed, 7, ": lk_t ") == 0) {
          char* endp = nullptr;
          const uint64_t ev = std::strtoull(body.c_str() + parsed + 7, &endp, 10);
          const uint64_t woke = std::strtoull(endp, nullptr, 10);
          lat.push_back(static_cast<double>(t - ev) / 1e3);
          wake.push_back(static_cast<double>(woke - ev) / 1e3);
          rest.push_back(static_cast<double>(t - woke) / 1e3);
          ++got;
        }
        parsed = e + 1;
      }
    }
  });
  for (int i = 0; i < tokens; ++i) {
    std::this_thread::sleep_for(std::chrono::microseconds(paceUs));
    if (direct) {  // no handoff: the producer writes the line itself
      const uint64_t ev = nowNs();
      std::string line = ": lk_t " + std::to_string(ev) + " " + std::to_string(ev) + "\n";
      line += "data: {\"id\":\"chatcmpl-0123456789abcdef01234567\",\"object\":\"chat.completion.chunk\",\"created\":1,"
              "\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"x\"},\"finish_reason\":null}]}\n\n";
      sendAll(sfd, line);
      continue;
    }
    {
      std::lock_guard<std::mutex> lk(mu);
      q.push_back(nowNs());
    }
    cv.notify_one();
  }
  {
    std::lock_guard<std::mutex> lk(mu);
    end = true;
  }
  cv.notify_one();
  writer.join();
  reader.join();
  close(cfd);
  close(sfd);
  close(ls);
  std::printf("{\"mode\":\"floor\",\"tokens\":%d,\"pace_us\":%d,\"event_to_read_us\":%s,\"event_to_awake_us\":%s,"
              "\"awake_to_read_us\":%s}\n",
              tokens, paceUs, stats(lat).c_str(), stats(wake).c_str(), stats(rest).c_str());
  return 0;
}

// Tool results cycle through these file contents when set (render --corpus LIST: a file of paths, one per line).
std::vector<std::string> gCorpus;

// A synthetic coding-agent request body of about `bytes` bytes (see the header).
std::string agentBody(size_t bytes) {
  auto esc = [](const std::string& t) {
    std::string o;
    lk::text::jsonEscapeAppend(t, o);
    return o;
  };
  std::string code;
  for (int i = 0; i < 120; ++i)
    code += "    if (x[" + std::to_string(i) + "] != \"caf\xC3\xA9\\t\") {\n\treturn compute(a, b) + 0x" +
            std::to_string(i * 7) + "; // \xE2\x9C\x93 check\n    }\n";
  std::string sys = "You are a coding agent. ";
  for (int i = 0; i < 60; ++i) sys += "Rule " + std::to_string(i) + ": keep edits small, run the tests, explain briefly. ";
  std::string tools = "[";
  const char* names[] = {"read", "write", "edit", "bash", "grep", "find", "ls"};
  for (int i = 0; i < 7; ++i) {
    if (i) tools += ",";
    tools += std::string("{\"type\":\"function\",\"function\":{\"name\":\"") + names[i] +
             "\",\"description\":\"Tool " + names[i] + " for files and commands in the workspace.\",\"parameters\":"
             "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"File path\"},"
             "\"edits\":{\"type\":\"array\",\"items\":{\"type\":\"object\",\"properties\":{\"oldText\":"
             "{\"type\":\"string\"},\"newText\":{\"type\":\"string\"}},\"required\":[\"oldText\",\"newText\"]}},"
             "\"limit\":{\"type\":\"integer\"}},\"required\":[\"path\"]}}}";
  }
  tools += "]";
  std::string msgs = "[{\"role\":\"system\",\"content\":\"" + esc(sys) + "\"},{\"role\":\"user\",\"content\":\"" +
                     esc("Fix the failing test in src/app.cpp and run the suite.") + "\"}";
  for (int t = 0; msgs.size() < bytes; ++t) {
    const std::string id = "call_" + std::to_string(100000 + t);
    const std::string args = "{\"path\":\"src/file" + std::to_string(t) + ".cpp\"}";
    msgs += ",{\"role\":\"assistant\",\"content\":\"Reading file " + std::to_string(t) +
            ".\",\"tool_calls\":[{\"id\":\"" + id + "\",\"type\":\"function\",\"function\":{\"name\":\"read\","
            "\"arguments\":\"" + esc(args) + "\"}}]}";
    const std::string& result = gCorpus.empty() ? code : gCorpus[static_cast<size_t>(t) % gCorpus.size()];
    msgs += ",{\"role\":\"tool\",\"tool_call_id\":\"" + id + "\",\"content\":\"" + esc(result) + "\"}";
  }
  msgs += "]";
  return "{\"model\":\"m\",\"stream\":true,\"stream_options\":{\"include_usage\":true},\"max_tokens\":4096,"
         "\"tools\":" + tools + ",\"messages\":" + msgs + "}";
}

double medianMs(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? -1 : v[v.size() / 2];
}

int parseMode(int kb, int runs) {
  const std::string body = agentBody(static_cast<size_t>(kb) * 1024);
  auto script = lk::json::parse(R"({"ctx_size":1000000,"rules":[{"match":{"contains":""},"reply":{"content":"ok"}}]})");
  auto model = lk::server::makeMockModel(*script);
  if (!model.isOk()) return std::fprintf(stderr, "mock: %s\n", model.status().message().c_str()), 1;
  std::vector<double> tParse, tReq, tRender;
  size_t ids = 0;
  for (int r = 0; r < runs; ++r) {
    const uint64_t t0 = nowNs();
    auto v = lk::json::parse(body);
    const uint64_t t1 = nowNs();
    lk::server::ChatRequest cr;
    if (!v.isOk() || lk::server::parseChatRequest(*v, cr)) return std::fprintf(stderr, "bad body\n"), 1;
    const uint64_t t2 = nowNs();
    auto rid = (*model)->renderIds(cr.messages, cr.tools, cr.templateKwargs);
    const uint64_t t3 = nowNs();
    if (!rid.isOk()) return std::fprintf(stderr, "render: %s\n", rid.status().message().c_str()), 1;
    ids = rid->size();
    tParse.push_back(static_cast<double>(t1 - t0) / 1e6);
    tReq.push_back(static_cast<double>(t2 - t1) / 1e6);
    tRender.push_back(static_cast<double>(t3 - t2) / 1e6);
  }
  std::printf("{\"mode\":\"parse\",\"body_bytes\":%zu,\"runs\":%d,\"json_parse_ms\":%.3f,\"chat_request_ms\":%.3f,"
              "\"mock_render_tokenize_ms\":%.3f,\"mock_ids\":%zu}\n",
              body.size(), runs, medianMs(tParse), medianMs(tReq), medianMs(tRender), ids);
  return 0;
}

std::shared_ptr<const lk::text::Tokenizer> loadTokenizer(const std::string& tokPath) {
  using namespace lk::text;
  if (tokPath.size() > 5 && tokPath.substr(tokPath.size() - 5) == ".json") {
    auto bytes = convertTokenizerJson(tokPath);
    if (!bytes.isOk()) return std::fprintf(stderr, "tokenizer: %s\n", bytes.status().message().c_str()), nullptr;
    auto t = Tokenizer::fromBytes(bytes.take());
    if (!t.isOk()) return std::fprintf(stderr, "tokenizer: %s\n", t.status().message().c_str()), nullptr;
    return t.take();
  }
  auto t = Tokenizer::load(tokPath);
  if (!t.isOk()) return std::fprintf(stderr, "tokenizer: %s\n", t.status().message().c_str()), nullptr;
  return t.take();
}

// Writes the rendered conversation ids of each size (render mode's construction) to `dump`, one line per size.
int renderMode(const std::string& tokPath, const std::string& tmplPath, const std::string& bos, const std::string& sizes,
               int runs, FILE* dump = nullptr) {
  using namespace lk::text;
  std::shared_ptr<const Tokenizer> tok = loadTokenizer(tokPath);
  if (!tok) return 1;
  std::string src;
  {
    FILE* f = std::fopen(tmplPath.c_str(), "rb");
    if (!f) return std::fprintf(stderr, "cannot read %s\n", tmplPath.c_str()), 1;
    char b[65536];
    size_t n;
    while ((n = std::fread(b, 1, sizeof b, f)) > 0) src.append(b, n);
    std::fclose(f);
  }
  auto tmpl = ChatTemplate::parse(src);
  if (!tmpl.isOk()) return std::fprintf(stderr, "template: %s\n", tmpl.status().message().c_str()), 1;
  std::printf("[");
  bool first = true;
  for (size_t pos = 0; pos < sizes.size();) {
    size_t comma = sizes.find(',', pos);
    if (comma == std::string::npos) comma = sizes.size();
    const long target = std::atol(sizes.substr(pos, comma - pos).c_str());
    pos = comma + 1;
    // grow the conversation until it renders to ~target ids
    double bytes = static_cast<double>(target) * 2.5;
    std::string body;
    size_t nIds = 0;
    for (int iter = 0; iter < 6; ++iter) {
      body = agentBody(static_cast<size_t>(bytes));
      auto v = lk::json::parse(body);
      lk::server::ChatRequest cr;
      if (!v.isOk() || lk::server::parseChatRequest(*v, cr)) return std::fprintf(stderr, "bad body\n"), 1;
      TemplateOptions o;
      o.bosToken = bos;
      o.kwargs.kind = lk::json::Value::Kind::Object;
      if (!cr.tools.isNull()) o.kwargs.object["tools"] = cr.tools, o.kwargs.order.push_back("tools");
      auto segs = (*tmpl)->render(cr.messages, o);
      if (!segs.isOk()) return std::fprintf(stderr, "render: %s\n", segs.status().message().c_str()), 1;
      nIds = encodeTemplateSegments(*tok, *segs).size();
      if (nIds == 0) return 1;
      const double ratio = static_cast<double>(target) / static_cast<double>(nIds);
      if (ratio > 0.97 && ratio < 1.03) break;
      bytes *= ratio;
    }
    std::vector<double> tParse, tRender, tEncode;
    size_t textBytes = 0;
    std::vector<int32_t> lastIds;
    for (int r = 0; r < runs; ++r) {
      const uint64_t t0 = nowNs();
      auto v = lk::json::parse(body);
      lk::server::ChatRequest cr;
      if (!v.isOk() || lk::server::parseChatRequest(*v, cr)) return 1;
      const uint64_t t1 = nowNs();
      TemplateOptions o;
      o.bosToken = bos;
      o.kwargs.kind = lk::json::Value::Kind::Object;
      if (!cr.tools.isNull()) o.kwargs.object["tools"] = cr.tools, o.kwargs.order.push_back("tools");
      auto segs = (*tmpl)->render(cr.messages, o);
      const uint64_t t2 = nowNs();
      auto ids = encodeTemplateSegments(*tok, *segs);
      const uint64_t t3 = nowNs();
      textBytes = 0;
      for (const auto& sg : *segs) textBytes += sg.text.size();
      nIds = ids.size();
      if (dump && r == 0) lastIds = ids;
      tParse.push_back(static_cast<double>(t1 - t0) / 1e6);
      tRender.push_back(static_cast<double>(t2 - t1) / 1e6);
      tEncode.push_back(static_cast<double>(t3 - t2) / 1e6);
    }
    std::printf("%s{\"target_tokens\":%ld,\"ids\":%zu,\"body_bytes\":%zu,\"rendered_bytes\":%zu,\"parse_ms\":%.3f,"
                "\"render_ms\":%.3f,\"encode_ms\":%.3f,\"total_ms\":%.3f}",
                first ? "" : ",\n", target, nIds, body.size(), textBytes, medianMs(tParse), medianMs(tRender),
                medianMs(tEncode), medianMs(tParse) + medianMs(tRender) + medianMs(tEncode));
    first = false;
    std::fflush(stdout);
    if (dump) {
      for (int32_t id : lastIds) std::fprintf(dump, "%d ", id);
      std::fprintf(dump, "\n");
    }
  }
  std::printf("]\n");
  return 0;
}

int tokcheckMode(const std::string& tokPath, const std::string& goldens) {
  auto tok = loadTokenizer(tokPath);
  if (!tok) return 1;
  auto g = lk::json::parseFile(goldens);
  if (!g.isOk()) return std::fprintf(stderr, "goldens: %s\n", g.status().message().c_str()), 1;
  int bad = 0, n = 0;
  for (const auto& c : (*g)["cases"].array) {
    ++n;
    const bool special = c["parse_special"].kind == lk::json::Value::Kind::Bool && c["parse_special"].boolean;
    auto ids = tok->encode(c["text"].asString(), special);
    bool ok = ids.size() == c["ids"].array.size();
    for (size_t i = 0; ok && i < ids.size(); ++i) ok = ids[i] == static_cast<int32_t>(c["ids"].array[i].asInt());
    if (!ok && ++bad <= 5) std::fprintf(stderr, "mismatch: %.80s\n", c["text"].asString().c_str());
  }
  std::printf("{\"mode\":\"tokcheck\",\"cases\":%d,\"mismatches\":%d}\n", n, bad);
  return bad == 0 ? 0 : 1;
}

// Chat-template goldens (tests/data/text/<model>/template_*.json): render + encodeTemplateSegments vs HF's ids.
int templateCheck(const std::string& tokPath, const std::string& tmplPath, const std::string& bos, const std::string& goldens) {
  using namespace lk::text;
  auto tok = loadTokenizer(tokPath);
  auto src = lk::json::parseFile(goldens);
  FILE* f = std::fopen(tmplPath.c_str(), "rb");
  if (!tok || !src.isOk() || !f) return std::fprintf(stderr, "template check: bad inputs\n"), 1;
  std::string text;
  char b[65536];
  size_t k;
  while ((k = std::fread(b, 1, sizeof b, f)) > 0) text.append(b, k);
  std::fclose(f);
  auto tmpl = ChatTemplate::parse(text);
  if (!tmpl.isOk()) return std::fprintf(stderr, "template: %s\n", tmpl.status().message().c_str()), 1;
  int n = 0, bad = 0;
  for (const auto& c : (*src)["cases"].array) {
    ++n;
    TemplateOptions o;
    o.bosToken = bos;
    o.addGenerationPrompt = c["add_generation_prompt"].kind != lk::json::Value::Kind::Bool || c["add_generation_prompt"].boolean;
    o.kwargs.kind = lk::json::Value::Kind::Object;
    if (c["enable_thinking"].kind == lk::json::Value::Kind::Bool)
      o.kwargs.object["enable_thinking"] = c["enable_thinking"], o.kwargs.order.push_back("enable_thinking");
    if (!c["tools"].isNull()) o.kwargs.object["tools"] = c["tools"], o.kwargs.order.push_back("tools");
    auto segs = (*tmpl)->render(c["messages"], o);
    bool ok = segs.isOk();
    if (ok) {
      // HF parity: special-token strings typed in user text are parsed as specials there (lokinfer's chat policy,
      // allowSpecialInUser false, encodes them as text: the quotes_specials cases differ by design)
      auto ids = encodeTemplateSegments(*tok, *segs, /*allowSpecialInUser=*/true);
      ok = ids.size() == c["ids"].array.size();
      for (size_t i = 0; ok && i < ids.size(); ++i) ok = ids[i] == static_cast<int32_t>(c["ids"].array[i].asInt());
    }
    if (!ok && ++bad <= 5) std::fprintf(stderr, "template mismatch: %s\n", c["name"].asString().c_str());
  }
  std::printf("{\"mode\":\"template_check\",\"cases\":%d,\"mismatches\":%d}\n", n, bad);
  return bad == 0 ? 0 : 1;
}

int foreignMode(int port, int tokens, int runs, const std::string& model, const std::string& prompt) {
  int fd = connectTo(port);
  if (fd < 0) return std::fprintf(stderr, "connect failed\n"), 1;
  std::vector<double> ttft, gaps, total, overhead, overheadPerTok, nTok;
  for (int r = 0; r < runs; ++r) {
    std::string esc;
    lk::text::jsonEscapeAppend(prompt, esc);
    const std::string body = "{\"model\":\"" + model + "\",\"stream\":true,\"stream_options\":{\"include_usage\":true},"
                             "\"temperature\":0,\"ignore_eos\":true,\"max_tokens\":" + std::to_string(tokens) +
                             ",\"messages\":[{\"role\":\"user\",\"content\":\"" + esc + "\"}]}";
    const uint64_t t0 = nowNs();
    sendAll(fd, post("/v1/chat/completions", body));
    SseReader rd;
    size_t parsed = 0;
    uint64_t first = 0, last = 0, prev = 0;
    int content = 0;
    double serverMs = -1;
    bool done = false, closed = false;
    char buf[65536];
    while (!done || (rd.chunked && !rd.ended)) {  // read through the chunked terminator (keep-alive)
      ssize_t n = recv(fd, buf, sizeof buf, 0);
      if (n <= 0) {  // a close-delimited response ends here; reconnect for the next run
        closed = true;
        break;
      }
      const uint64_t t = nowNs();
      rd.feed(buf, static_cast<size_t>(n));
      for (;;) {
        const size_t e = rd.body.find('\n', parsed);
        if (e == std::string::npos) break;
        const std::string line = rd.body.substr(parsed, e - parsed);
        parsed = e + 1;
        if (line.rfind("data: ", 0) != 0) continue;
        if (line == "data: [DONE]") {
          done = true;
          continue;
        }
        auto v = lk::json::parse(std::string_view(line).substr(6));
        if (!v.isOk()) continue;
        const auto& tm = (*v)["timings"];
        if (tm.isObject()) serverMs = tm["prompt_ms"].asDouble() + tm["predicted_ms"].asDouble();
        const auto& d = (*v)["choices"][0]["delta"];
        if (!d["content"].asString().empty()) {
          if (!first) first = t;
          else gaps.push_back(static_cast<double>(t - prev) / 1e3);
          prev = last = t;
          ++content;
        }
      }
      if (rd.ended) done = true;
    }
    if (closed || !rd.chunked) {
      close(fd);
      fd = connectTo(port);
      if (fd < 0) return std::fprintf(stderr, "reconnect failed\n"), 1;
    }
    if (!first) continue;
    ttft.push_back(static_cast<double>(first - t0) / 1e3);
    total.push_back(static_cast<double>(last - t0) / 1e3);
    nTok.push_back(content);
    if (serverMs >= 0) {
      overhead.push_back(static_cast<double>(last - t0) / 1e3 - serverMs * 1e3);
      overheadPerTok.push_back((static_cast<double>(last - t0) / 1e3 - serverMs * 1e3) / content);
    }
  }
  close(fd);
  std::printf("{\"mode\":\"foreign\",\"runs\":%d,\"content_events\":%s,\"request_to_first_content_us\":%s,"
              "\"content_gap_us\":%s,\"request_to_last_content_us\":%s,\"overhead_vs_timings_us\":%s,"
              "\"overhead_per_token_us\":%s}\n",
              runs, stats(nTok).c_str(), stats(ttft).c_str(), stats(gaps).c_str(), stats(total).c_str(),
              stats(overhead).c_str(), stats(overheadPerTok).c_str());
  return 0;
}

int argInt(int argc, char** argv, const char* name, int def) {
  for (int i = 2; i + 1 < argc; ++i)
    if (std::strcmp(argv[i], name) == 0) return std::atoi(argv[i + 1]);
  return def;
}
std::string argStr(int argc, char** argv, const char* name, const char* def) {
  for (int i = 2; i + 1 < argc; ++i)
    if (std::strcmp(argv[i], name) == 0) return argv[i + 1];
  return def;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: lokinfer-server-bench stream|floor|cancel --port P [...]\n");
    return 2;
  }
  const std::string mode = argv[1];
  const int port = argInt(argc, argv, "--port", 8080);
  const int runs = argInt(argc, argv, "--runs", mode == "cancel" ? 20 : 5);
  const std::string prompt = argStr(argc, argv, "--prompt", "long");

  if ((mode == "render" || mode == "tokcheck") && !argStr(argc, argv, "--corpus", "").empty()) {
    FILE* lf = std::fopen(argStr(argc, argv, "--corpus", "").c_str(), "rb");
    char line[4096];
    while (lf && std::fgets(line, sizeof line, lf)) {
      std::string path(line);
      while (!path.empty() && (path.back() == '\n' || path.back() == '\r')) path.pop_back();
      FILE* f = std::fopen(path.c_str(), "rb");
      if (!f) continue;
      std::string c;
      char b[65536];
      size_t n;
      while ((n = std::fread(b, 1, sizeof b, f)) > 0) c.append(b, n);
      std::fclose(f);
      if (!c.empty() && c.size() < 20000) gCorpus.push_back(lk::text::utf8Lossy(c));
    }
    if (lf) std::fclose(lf);
    std::fprintf(stderr, "corpus: %zu files\n", gCorpus.size());
  }
  if (mode == "tokcheck") {
    int rc = tokcheckMode(argStr(argc, argv, "--tokenizer", ""), argStr(argc, argv, "--goldens", ""));
    if (rc == 0 && !argStr(argc, argv, "--template-goldens", "").empty())
      rc = templateCheck(argStr(argc, argv, "--tokenizer", ""), argStr(argc, argv, "--template", ""),
                         argStr(argc, argv, "--bos", ""), argStr(argc, argv, "--template-goldens", ""));
    const std::string out = argStr(argc, argv, "--dump", "");
    if (out.empty() || rc != 0) return rc;
    FILE* f = std::fopen(out.c_str(), "wb");
    if (!f) return 1;
    const int r2 = renderMode(argStr(argc, argv, "--tokenizer", ""), argStr(argc, argv, "--template", ""),
                              argStr(argc, argv, "--bos", ""), argStr(argc, argv, "--tokens", "10000,50000,100000"), 1, f);
    std::fclose(f);
    return r2;
  }
  if (mode == "render")
    return renderMode(argStr(argc, argv, "--tokenizer", ""), argStr(argc, argv, "--template", ""),
                      argStr(argc, argv, "--bos", ""), argStr(argc, argv, "--tokens", "10000,50000,100000"),
                      argInt(argc, argv, "--runs", 10));
  if (mode == "foreign")
    return foreignMode(port, argInt(argc, argv, "--tokens", 200), argInt(argc, argv, "--runs", 10),
                       argStr(argc, argv, "--model", "m"), argStr(argc, argv, "--prompt", "Once upon a time"));
  if (mode == "parse") return parseMode(argInt(argc, argv, "--kb", 400), argInt(argc, argv, "--runs", 50));
  if (mode == "floor")
    return floorMode(argInt(argc, argv, "--tokens", 2000), argInt(argc, argv, "--pace-us", 1000),
                     argInt(argc, argv, "--direct", 0) != 0);

  if (mode == "stream") {
    const int tokens = argInt(argc, argv, "--tokens", 2000);
    // --keepalive 1: every run on one connection (as pi / undici does): connect_to_role is then request -> role
    const bool keepalive = argInt(argc, argv, "--keepalive", 0) != 0;
    // --allocs 1: read /lk/stats around each run (operator-new allocations per token; two extra connections per run)
    const bool countAllocs = argInt(argc, argv, "--allocs", 0) != 0;
    int kaFd = -1;
    std::vector<double> lat, connectRole, perToken, gaps, connectUs, firstByte, totalPerToken, wake, rest, allocsTok;
    for (int r = 0; r < runs; ++r) {
      auto statsBefore = countAllocs ? lk::json::parse(get(port, "/lk/stats")) : lk::Expected<lk::json::Value>(lk::json::Value{});
      const std::string body = "{\"model\":\"m\",\"stream\":true,\"stream_options\":{\"include_usage\":true},"
                               "\"lk_stamps\":true,\"max_tokens\":" + std::to_string(tokens) +
                               ",\"messages\":[{\"role\":\"user\",\"content\":\"" + prompt + " " + std::to_string(r) +
                               "\"}]}";
      const uint64_t t0 = nowNs();
      int fd = keepalive && kaFd >= 0 ? kaFd : connectTo(port);
      if (keepalive) kaFd = fd;
      if (fd < 0) {
        std::fprintf(stderr, "connect failed\n");
        return 1;
      }
      connectUs.push_back(static_cast<double>(nowNs() - t0) / 1e3);
      sendAll(fd, post("/v1/chat/completions", body));
      const uint64_t tSent = nowNs();
      SseReader rd;
      size_t parsed = 0;
      uint64_t pendingStamp = 0, pendingWoke = 0, firstContent = 0, lastContent = 0, prevRecv = 0;
      int contentEvents = 0;
      bool sawRole = false, done = false;
      char buf[65536];
      while (!done || (keepalive && !rd.ended)) {
        ssize_t n = recv(fd, buf, sizeof buf, 0);
        if (n <= 0) break;
        const uint64_t t = nowNs();
        if (rd.raw.empty() && !rd.headersDone) firstByte.push_back(static_cast<double>(t - t0) / 1e3);
        rd.feed(buf, static_cast<size_t>(n));
        for (;;) {
          const size_t e = rd.body.find('\n', parsed);
          if (e == std::string::npos) break;
          const std::string line = rd.body.substr(parsed, e - parsed);
          parsed = e + 1;
          if (line.rfind(": lk_t ", 0) == 0) {
            char* endp = nullptr;
            pendingStamp = std::strtoull(line.c_str() + 7, &endp, 10);
            pendingWoke = endp ? std::strtoull(endp, nullptr, 10) : 0;
          } else if (line.rfind("data: ", 0) == 0) {
            if (line == "data: [DONE]") {
              done = true;
              continue;
            }
            if (!sawRole && line.find("\"role\":\"assistant\"") != std::string::npos) {
              sawRole = true;
              connectRole.push_back(static_cast<double>(t - t0) / 1e3);
            }
            if (pendingStamp) {
              lat.push_back(static_cast<double>(t - pendingStamp) / 1e3);
              if (pendingWoke) {
                wake.push_back(static_cast<double>(pendingWoke - pendingStamp) / 1e3);
                rest.push_back(static_cast<double>(t - pendingWoke) / 1e3);
              }
              if (!firstContent) firstContent = t;
              else if (prevRecv) gaps.push_back(static_cast<double>(t - prevRecv) / 1e3);
              prevRecv = t;
              lastContent = t;
              ++contentEvents;
              pendingStamp = 0;
            }
          }
        }
      }
      if (!keepalive) close(fd);
      if (contentEvents > 0) totalPerToken.push_back(static_cast<double>(lastContent - tSent) / 1e3 / contentEvents);
      if (contentEvents > 1) perToken.push_back(static_cast<double>(lastContent - firstContent) / 1e3 / (contentEvents - 1));
      if (contentEvents != tokens) std::fprintf(stderr, "run %d: %d events (expected %d)\n", r, contentEvents, tokens);
      auto statsAfter = countAllocs ? lk::json::parse(get(port, "/lk/stats")) : lk::Expected<lk::json::Value>(lk::json::Value{});
      if (countAllocs && statsBefore.isOk() && statsAfter.isOk() && contentEvents > 0)
        allocsTok.push_back(((*statsAfter)["allocs"].asDouble() - (*statsBefore)["allocs"].asDouble()) / contentEvents);
    }
    std::printf("{\"mode\":\"stream\",\"runs\":%d,\"tokens\":%d,\"event_to_read_us\":%s,\"connect_us\":%s,"
                "\"connect_to_first_byte_us\":%s,\"connect_to_role_us\":%s,\"first_to_last_per_token_us\":%s,"
                "\"send_to_last_per_token_us\":%s,\"event_gap_us\":%s,\"event_to_awake_us\":%s,"
                "\"awake_to_read_us\":%s,\"allocs_per_token\":%s}\n",
                runs, tokens, stats(lat).c_str(), stats(connectUs).c_str(), stats(firstByte).c_str(),
                stats(connectRole).c_str(), stats(perToken).c_str(), stats(totalPerToken).c_str(), stats(gaps).c_str(),
                stats(wake).c_str(), stats(rest).c_str(), stats3(allocsTok).c_str());
    return 0;
  }

  if (mode == "cancel") {
    const int after = argInt(argc, argv, "--after", 5);
    std::vector<double> detect, stop;
    std::vector<double> tokensAfter;
    for (int r = 0; r < runs; ++r) {
      auto before = lk::json::parse(get(port, "/lk/stats"));
      if (!before.isOk()) {
        std::fprintf(stderr, "no /lk/stats\n");
        return 1;
      }
      const size_t nCancels = (*before)["cancels"].array.size();
      const double cancelledBefore = (*before)["cancelled"].asDouble();
      const std::string body = "{\"model\":\"m\",\"stream\":true,\"max_tokens\":100000,\"messages\":[{\"role\":\"user\","
                               "\"content\":\"" + prompt + " c" + std::to_string(r) + "\"}]}";
      int fd = connectTo(port);
      sendAll(fd, post("/v1/chat/completions", body));
      SseReader rd;
      int contentEvents = 0;
      size_t parsed = 0;
      char buf[65536];
      while (contentEvents < after) {
        ssize_t n = recv(fd, buf, sizeof buf, 0);
        if (n <= 0) break;
        rd.feed(buf, static_cast<size_t>(n));
        for (;;) {
          const size_t e = rd.body.find('\n', parsed);
          if (e == std::string::npos) break;
          if (rd.body.compare(parsed, 6, "data: ") == 0 && rd.body.find("\"content\":\"", parsed) < e &&
              rd.body.find("\"role\"", parsed) > e)
            ++contentEvents;
          parsed = e + 1;
        }
      }
      const uint64_t tClose = nowNs();
      close(fd);
      // wait for the engine to record the cancellation
      lk::json::Value after2;
      for (int k = 0; k < 2000; ++k) {
        auto s = lk::json::parse(get(port, "/lk/stats"));
        if (s.isOk() && (*s)["cancelled"].asDouble() > cancelledBefore) {
          after2 = *s;
          break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
      }
      const auto& cs = after2["cancels"].array;
      if (cs.empty() || (cs.size() <= nCancels && nCancels < 64)) {
        std::fprintf(stderr, "run %d: no cancellation recorded\n", r);
        continue;
      }
      const auto& c = cs.back();
      detect.push_back((c["cancel_ns"].asDouble() - static_cast<double>(tClose)) / 1e6);
      stop.push_back((c["stop_ns"].asDouble() - static_cast<double>(tClose)) / 1e6);
      tokensAfter.push_back(c["tokens_after_cancel"].asDouble());
    }
    auto ms = [](const std::vector<double>& v) {
      char b[256];
      std::snprintf(b, sizeof b, "{\"n\":%zu,\"p50\":%.3f,\"p90\":%.3f,\"max\":%.3f}", v.size(), pct(v, .5), pct(v, .9),
                    pct(v, 1.0));
      return std::string(b);
    };
    std::printf("{\"mode\":\"cancel\",\"runs\":%d,\"close_to_cancel_flag_ms\":%s,\"close_to_engine_stop_ms\":%s,"
                "\"tokens_after_cancel\":%s}\n",
                runs, ms(detect).c_str(), ms(stop).c_str(), ms(tokensAfter).c_str());
    return 0;
  }
  std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
  return 2;
}
