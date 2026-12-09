#!/bin/sh
# Builds the CrispASR E2E worker (worker.cpp) against the pinned checkout <baselines>/crispasr (LOKINFER_PIN.txt;
# static qwen3_asr + ggml, Metal, Release). Output: build/e2e-crispasr/worker.
#
#   bench/e2e/workers/crispasr/build.sh             # build the worker (the qwen3_asr target must already be built)
#   bench/e2e/workers/crispasr/build.sh --engine    # (re)build CrispASR's qwen3_asr target first
set -eu
ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
BASE="${LOKINFER_BASELINES:-$("$ROOT/scripts/lk-config" baselines_dir)}"
case "$BASE" in "~/"*) BASE="$HOME/${BASE#\~/}" ;; esac
C="$BASE/crispasr"
B="$C/build"
OUT="$ROOT/build/e2e-crispasr"
if [ "${1:-}" = "--engine" ]; then
    cmake -S "$C" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON \
        -DBUILD_SHARED_LIBS=OFF -DCRISPASR_BUILD_TESTS=OFF -DCRISPASR_BUILD_EXAMPLES=OFF -DCRISPASR_BUILD_SERVER=OFF
    cmake --build "$B" --target qwen3_asr -j 6
fi
mkdir -p "$OUT"
# Every static archive the qwen3_asr target pulled in (qwen3_asr, crispasr-core, crisp_audio, ggml*).
LIBS="$(find "$B" -name '*.a' | sort)"
xcrun clang++ -std=c++17 -O2 -DNDEBUG -I"$C/src" -I"$C/include" -I"$C/ggml/include" -I"$BASE/llama.cpp-e2e/vendor" \
    "$ROOT/bench/e2e/workers/crispasr/worker.cpp" -Wl,-all_load $LIBS \
    -framework Metal -framework MetalKit -framework Foundation -framework Accelerate -o "$OUT/worker"
echo "built $OUT/worker against $(head -c 60 "$C/LOKINFER_PIN.txt")"
