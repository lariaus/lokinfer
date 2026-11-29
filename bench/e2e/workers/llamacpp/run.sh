#!/bin/sh
# Starts the llama.cpp E2E worker (engines.json "llamacpp"): builds it on first use, then execs it with the
# machine-local model config <baselines>/llama.cpp-e2e/e2e-models.json (model id -> F16 GGUF + HF chat template).
set -eu
ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
BASE="${LOKINFER_BASELINES:-$("$ROOT/scripts/lk-config" baselines_dir)}"
case "$BASE" in "~/"*) BASE="$HOME/${BASE#\~/}" ;; esac
W="$ROOT/build/e2e-llamacpp/worker"
if [ ! -x "$W" ] || [ "$ROOT/bench/e2e/workers/llamacpp/worker.cpp" -nt "$W" ]; then
    "$ROOT/bench/e2e/workers/llamacpp/build.sh" >&2
fi
exec "$W" --config "$BASE/llama.cpp-e2e/e2e-models.json"
