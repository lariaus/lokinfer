#!/bin/sh
# Builds the transcribe.cpp E2E worker (worker.cpp) against the pinned, trace-patched checkout <baselines>/transcribe.cpp
# (LOKINFER_PIN.txt; shared libtranscribe + ggml, Metal, Release). Output: build/e2e-transcribecpp/worker.
#
#   bench/e2e/workers/transcribecpp/build.sh             # build the worker (transcribe.cpp must already be built)
#   bench/e2e/workers/transcribecpp/build.sh --engine    # (re)build transcribe.cpp first
set -eu
ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
BASE="${LOKINFER_BASELINES:-$("$ROOT/scripts/lk-config" baselines_dir)}"
case "$BASE" in "~/"*) BASE="$HOME/${BASE#\~/}" ;; esac
T="$BASE/transcribe.cpp"
B="$T/build"
OUT="$ROOT/build/e2e-transcribecpp"
if [ "${1:-}" = "--engine" ]; then
    cmake -S "$T" -B "$B" -DCMAKE_BUILD_TYPE=Release -DTRANSCRIBE_METAL=ON -DTRANSCRIBE_BUILD_TESTS=OFF \
        -DTRANSCRIBE_BUILD_EXAMPLES=ON -DTRANSCRIBE_BUILD_SHARED=ON -DGGML_METAL_EMBED_LIBRARY=ON
    cmake --build "$B" -j 4
fi
LIB="$(dirname "$(find "$B" -name 'libtranscribe*.dylib' | head -1)")"
mkdir -p "$OUT"
xcrun clang++ -std=c++17 -O2 -DNDEBUG -I"$T/include" -I"$BASE/llama.cpp-e2e/vendor" \
    "$ROOT/bench/e2e/workers/transcribecpp/worker.cpp" -L"$LIB" -ltranscribe -Wl,-rpath,"$LIB" \
    $(find "$B" -name 'libggml*.dylib' -exec dirname {} \; | sort -u | sed 's/^/-Wl,-rpath,/') \
    -o "$OUT/worker"
echo "built $OUT/worker against $(head -c 60 "$T/LOKINFER_PIN.txt")"
