// Python-loop model folders for the text CLIs (lokinfer-decode, lokinfer-chat): docs/text-pipeline.md "CLIs".
#pragma once
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "lokinfer/text/json.h"

namespace lk::tools {

// A model folder whose manifest says "format": "lokinfer-python/1" runs its own generation loop in Python (an
// out-of-core model: Mistral 5 Nano, models/mn5/cli.py). Hand the unchanged arguments to that runner, which mirrors
// this tool's flags, output and stats. Runs before argument parsing: the runner may accept model-specific flags.
inline void execPythonRunner(int argc, char** argv, const char* tool) {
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
  std::fprintf(stderr, "lokinfer-%s: cannot run %s (%s): %s\n", tool, py.c_str(), (dir + "/manifest.json").c_str(),
               std::strerror(errno));
  std::exit(1);
}

}  // namespace lk::tools
