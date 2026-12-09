#!/bin/sh
# Starts the transcribe.cpp E2E worker (engines.json "transcribecpp"): builds it on first use, then execs it with the
# machine-local model config <baselines>/transcribe.cpp/e2e-models.json (model id -> F16 GGUF).
set -eu
ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
BASE="${LOKINFER_BASELINES:-$("$ROOT/scripts/lk-config" baselines_dir)}"
case "$BASE" in "~/"*) BASE="$HOME/${BASE#\~/}" ;; esac
W="$ROOT/build/e2e-transcribecpp/worker"
if [ ! -x "$W" ] || [ "$ROOT/bench/e2e/workers/transcribecpp/worker.cpp" -nt "$W" ]; then
    "$ROOT/bench/e2e/workers/transcribecpp/build.sh" >&2
fi
exec "$W" --config "$BASE/transcribe.cpp/e2e-models.json"
