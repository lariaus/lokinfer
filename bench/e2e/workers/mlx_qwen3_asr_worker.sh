#!/bin/sh
# Starts the mlx-qwen3-asr E2E worker (audio models) under the MLX venv's interpreter (lokinfer.local.json key
# mlx_python, or LOKINFER_MLX_PYTHON; docs/baselines.md). Offline: the HF snapshot is local.
cd "$(dirname "$0")/../../.." || exit 1
PY="$(scripts/lk-config mlx_python)"
[ -n "$PY" ] || { echo "mlx_python is not configured" >&2; exit 1; }
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 exec "$PY" -m bench.e2e.workers.mlx_qwen3_asr_worker "$@"
