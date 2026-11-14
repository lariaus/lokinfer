#!/bin/zsh
# Interleaved A/B: llama.cpp Metal (its CLI harness, via bench_qwen3asr_baselines.py) vs lokinfer (bench_qwen3asr.py),
# ROUNDS rounds, each engine in its own process per round; prints median-of-rounds and best call per case.
# usage: bench/llama_compare/ab_llama.sh OUT ROUNDS "decode 2s" "prefill 10s" ...
# Set LOKINFER_BENCH_COOL_S=8 for an idle cool-down before every case in both engines (the M2 Max GPU slows 15-40 %
# within seconds of sustained load; docs/impl-notes/beating-llama-cpp.md).
OUT=$1; R=$2; shift 2; CASES=("$@")
cd "$(dirname "$0")/../.."; : > "$OUT"
for r in $(seq 1 $R); do
  scripts/lk-lock /tmp/lokinfer-bigmodel.lock scripts/lk-lock /tmp/lokinfer-macbench.lock .venv/bin/python bench/models/bench_qwen3asr_baselines.py --impl "llama.cpp Metal" --case "${CASES[@]}" 2>&1 | grep -oE '"case": "[^"]*"[^}]*"median_ms": [0-9.]+, "min_ms": [0-9.]+' | sed -E 's/"case": "([^"]*)".*"median_ms": ([0-9.]+), "min_ms": ([0-9.]+)/llama \1 \2 \3/' | sort -u >> "$OUT"
  scripts/lk-lock /tmp/lokinfer-bigmodel.lock scripts/lk-lock /tmp/lokinfer-macbench.lock .venv/bin/python bench/models/bench_qwen3asr.py --device gpu --variant opt --case "${CASES[@]}" 2>&1 | grep -oE '"case": "[^"]*", "median_ms": [0-9.]+, "min_ms": [0-9.]+' | sed -E 's/"case": "([^ ]*) ([0-9]+)(s|min)", "median_ms": ([0-9.]+), "min_ms": ([0-9.]+)/ours \1:s\2\3 \4 \5/' | sed -E 's/:s([0-9]+)s /:s\1 /' >> "$OUT"
  echo "round $r $(date +%H:%M:%S)"
done
.venv/bin/python - "$OUT" <<'PY'
import collections, statistics, sys
med = collections.defaultdict(list); mn = collections.defaultdict(list)
for l in open(sys.argv[1]):
    e, c, v, m = l.split(); med[(c, e)].append(float(v)); mn[(c, e)].append(float(m))
def key(c):
    k, n = c.split(':s'); return (k, int(''.join(ch for ch in n if ch.isdigit())))
for c in sorted({k[0] for k in med}, key=key):
    if (c, 'llama') not in med or (c, 'ours') not in med: continue
    Lm, Om = statistics.median(med[(c, 'llama')]), statistics.median(med[(c, 'ours')])
    Ln, On = min(mn[(c, 'llama')]), min(mn[(c, 'ours')])
    print(f"{c:12s} median llama {Lm:9.2f} ours {Om:9.2f} ({Om/Lm-1:+.1%}) | best call llama {Ln:9.2f} ours {On:9.2f} ({On/Ln-1:+.1%})")
PY
