#!/bin/zsh
# A/B of lokinfer runtime settings, one process per variant, interleaved rounds (variant "base" = no env).
# usage: bench/llama_compare/setting_ab.sh OUT ROUNDS decode|prefill|enc "480 1882" name=ENV1=v1[,ENV2=v2] ...
OUT=$1; R=$2; MODE=$3; SIZES=$4; shift 4; cd "$(dirname "$0")/../.."; : > "$OUT"
for r in $(seq 1 $R); do for spec in "base=LK_AB_BASE=1" "$@"; do
  name=${spec%%=*}; envs=${spec#*=}
  env ${(s:,:)envs} scripts/lk-lock /tmp/lokinfer-bigmodel.lock scripts/lk-lock /tmp/lokinfer-macbench.lock .venv/bin/python bench/llama_compare/qwen_step.py $MODE ${=SIZES} 2>&1 | grep RES | sed "s/^RES/$name/" >> "$OUT"
done; done
.venv/bin/python - "$OUT" <<'PY'
import sys, collections, statistics
d = collections.defaultdict(list); m = collections.defaultdict(list)
for l in open(sys.argv[1]):
    n, c, med, mn = l.split(); d[(c, n)].append(float(med)); m[(c, n)].append(float(mn))
for c in sorted({k[0] for k in d}, key=lambda s: int(s.split("=")[1])):
    b = statistics.median(d[(c, "base")]); bm = min(m[(c, "base")])
    print(c, f"base {b:.3f}/{bm:.3f} |", " | ".join(f"{n} {statistics.median(d[(c, n)]):.3f} ({statistics.median(d[(c, n)])/b-1:+.1%}) / {min(m[(c, n)]):.3f} ({min(m[(c, n)])/bm-1:+.1%})" for (cc, n) in sorted(d) if cc == c and n != "base"))
PY
