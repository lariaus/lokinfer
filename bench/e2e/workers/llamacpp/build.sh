#!/bin/sh
# Builds the llama.cpp E2E worker (bench/e2e/workers/llamacpp/worker.cpp) against the E2E llama.cpp checkout
# <baselines>/llama.cpp-e2e (static libllama + libllama-common + ggml/Metal from its Release CMake build; pinned commit
# in its LOKINFER_PIN.txt). Output: build/e2e-llamacpp/worker.
#
#   bench/e2e/workers/llamacpp/build.sh            # build the worker (llama.cpp must already be built)
#   bench/e2e/workers/llamacpp/build.sh --llama    # (re)build llama.cpp first: Release, Metal, static
set -eu
ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
BASE="${LOKINFER_BASELINES:-$("$ROOT/scripts/lk-config" baselines_dir)}"
case "$BASE" in "~/"*) BASE="$HOME/${BASE#\~/}" ;; esac
# LOKINFER_LLAMACPP_CHECKOUT (default llama.cpp-e2e): another checkout for models the pinned one cannot run (MN5:
# llama.cpp-mn5, NemoChonk support + MoE cache); its static build goes to <checkout>/build-e2e-static, the worker to
# build/e2e-llamacpp-<checkout>
CO="${LOKINFER_LLAMACPP_CHECKOUT:-llama.cpp-e2e}"
L="$BASE/$CO"
if [ "$CO" = "llama.cpp-e2e" ]; then B="$L/build"; OUT="$ROOT/build/e2e-llamacpp"; else B="$L/build-e2e-static"; OUT="$ROOT/build/e2e-llamacpp-$CO"; fi

if [ "${1:-}" = "--llama" ]; then
    cmake -S "$L" -B "$B" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DBUILD_SHARED_LIBS=OFF \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF
    cmake --build "$B" -j "$(sysctl -n hw.perflevel0.physicalcpu)" --target llama common llama-bench mtmd
fi

if [ -f "$L/LOKINFER_PIN.txt" ]; then
    PIN="$(cat "$L/LOKINFER_PIN.txt")"
    TAG="$(echo "$PIN" | sed -n 's/.*release \([^ ]*\) commit \([0-9a-f]\{7\}\).*/\1 (\2)/p')"
else
    TAG="master ($(git -C "$L" rev-parse --short=7 HEAD))"
fi
mkdir -p "$OUT"
LIBS=""
for a in tools/mtmd/libmtmd.a vendor/hash/libvendor-hash.a common/libllama-common.a common/libllama-common-base.a src/libllama.a ggml/src/libggml.a \
         ggml/src/ggml-metal/libggml-metal.a ggml/src/ggml-blas/libggml-blas.a ggml/src/libggml-cpu.a \
         ggml/src/libggml-base.a; do
    LIBS="$LIBS $B/$a"
done
[ -f "$B/vendor/wuffs/libvendor-wuffs.a" ] && LIBS="$LIBS $B/vendor/wuffs/libvendor-wuffs.a"  # newer checkouts (mtmd images)
xcrun clang++ -std=c++17 -O2 -DNDEBUG -DLCPP_E2E_VERSION="\"llama.cpp $TAG\"" \
    -I"$L/include" -I"$L/ggml/include" -I"$L/common" -I"$L/vendor" -I"$L/tools/mtmd" \
    "$ROOT/bench/e2e/workers/llamacpp/worker.cpp" $LIBS \
    -framework Foundation -framework Metal -framework MetalKit -framework Accelerate \
    -o "$OUT/worker"
echo "built $OUT/worker against llama.cpp $TAG"
