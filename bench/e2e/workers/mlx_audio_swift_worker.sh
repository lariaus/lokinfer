#!/bin/sh
# Starts the mlx-audio-swift E2E worker (audio models): the Mac CLI of the harness <baselines>/qwen3asr-mlx-swift in
# --worker mode (App/E2EWorker.swift there), on the f16 model dir <baselines>/models/qwen3-asr-mlx-f16.
# Build: cd <baselines>/qwen3asr-mlx-swift && LOKINFER=<lokinfer> ./gen_project.sh && xcodebuild -project
#   MlxQwen3Asr.xcodeproj -scheme MlxQwen3AsrMac -configuration Release -derivedDataPath build/dd
#   -clonedSourcePackagesDirPath build/spm build
set -eu
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
BASE="${LOKINFER_BASELINES:-$("$ROOT/scripts/lk-config" baselines_dir)}"
case "$BASE" in "~/"*) BASE="$HOME/${BASE#\~/}" ;; esac
exec "$BASE/qwen3asr-mlx-swift/build/dd/Build/Products/Release/MlxQwen3AsrMac" --worker "$BASE/models/qwen3-asr-mlx-f16"
