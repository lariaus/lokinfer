#!/bin/sh
# Starts the CrispASR E2E worker (engines.json "crispasr"): builds it on first use, then execs it with the
# machine-local model config <baselines>/crispasr/e2e-models.json (model id -> F16 GGUF).
set -eu
ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
BASE="${LOKINFER_BASELINES:-$("$ROOT/scripts/lk-config" baselines_dir)}"
case "$BASE" in "~/"*) BASE="$HOME/${BASE#\~/}" ;; esac
W="$ROOT/build/e2e-crispasr/worker"
if [ ! -x "$W" ] || [ "$ROOT/bench/e2e/workers/crispasr/worker.cpp" -nt "$W" ]; then
    "$ROOT/bench/e2e/workers/crispasr/build.sh" >&2
fi
exec "$W" --config "$BASE/crispasr/e2e-models.json" --version "CrispASR $(cut -c 18-24 "$BASE/crispasr/LOKINFER_PIN.txt")"
