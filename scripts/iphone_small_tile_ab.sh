#!/bin/sh
# iPhone few-row GEMM fix A/B (2026-12-06): lokinfer's own one-simdgroup tensor tiles (f16.tensor_small_max_rows /
# f16.tensor_small_tile) + the SwiGLU split rule, device-timed with bench/external/iphone_kernel_race.py, balanced order.
# Run only when the phone is back (refuses while /tmp/lokinfer-phone-disabled exists).
#   scripts/lk-lock /tmp/lokinfer-phone.lock scripts/iphone_small_tile_ab.sh
set -e
[ -e /tmp/lokinfer-phone-disabled ] && { echo "phone disabled (/tmp/lokinfer-phone-disabled): not running"; exit 3; }
cd "$(dirname "$0")/.."
CASES="gemm:48:qkv gemm:48:o gemm:48:gateup gemm:48:down gemm:128:qkv gemm:128:o gemm:128:gateup gemm:128:down gemm:256:qkv gemm:256:o gemm:256:gateup gemm:256:down"
for arm in '{}' \
           '{"f16.tensor_small_max_rows": "256", "f16.tensor_small_tile": "32x32", "f16.swiglu_split": "*:fused"}' \
           '{"f16.tensor_small_max_rows": "256", "f16.tensor_small_tile": "32x64", "f16.swiglu_split": "*:fused"}' \
           '{"f16.tensor_small_max_rows": "256", "f16.tensor_small_tile": "16x64", "f16.swiglu_split": "*:fused"}' \
           '{}'; do
  echo "== arm $arm"
  LK_OPTS="$arm" .venv/bin/python bench/external/iphone_kernel_race.py $CASES
done
