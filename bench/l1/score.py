"""wins / total over every L1 cell (unmeasured = not won): latest clean default-options result per cell.
Usage: score.py RESULTS.jsonl [--losers]"""
import json, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from qwen_cells import cells

# several RESULTS files allowed (comma-separated); a cell's ratio = the median of its clean default-option rows
# (2026-12-09: marginal cells moved +-5 % between runs, e.g. encoder fc2 1455 1.028 then 0.932)
import statistics
allr = {}
for fn in sys.argv[1].split(","):
    for line in Path(fn).read_text().splitlines() if Path(fn).exists() else []:
        r = json.loads(line)
        if not r["clean"] and r.get("self_check", 0) > 1.02 and "cb_ratio" in r:  # rows written before 2026-12-09 21:00
            r["clean"], r["ratio"] = True, r["cb_ratio"]  # overlapping intervals: ours by cb span (see ab_gpu_time.py)
        if r["clean"] and r["opts"] in ("", "{}"):
            allr.setdefault((r["case"], r["row"], r["model"]), []).append(r)
res = {k: dict(v[-1], ratio=statistics.median(x["ratio"] for x in v), n=len(v)) for k, v in allr.items()}
cs = cells()
lab = lambda c: c["row"].replace(":", "@") if c["case"] in ("lmattn", "scatter") else c["row"]
win = lose = 0; losers = []; per = Counter(); per_n = Counter()
for c in cs:
    k = (c["case"], lab(c), c["model"]); g = f'{c["case"]}{"(enc)" if c["model"].endswith("enc") else ""}'
    per_n[g] += 1
    r = res.get(k)
    if r is None:
        continue
    if r["ratio"] < 1.0:
        win += 1; per[g] += 1
    else:
        lose += 1; losers.append((r["ratio"], g, k[1]))
print(f"S10 Mac: {win} / {len(cs)} cells won ({win + lose} measured, {lose} losers, {len(cs) - win - lose} unmeasured)")
print("  " + ", ".join(f"{g} {per[g]}/{per_n[g]}" for g in sorted(per_n)))
if "--losers" in sys.argv:
    for ratio, g, row in sorted(losers, reverse=True):
        print(f"  {g} {row} {ratio:.3f}")

if "--md" in sys.argv:  # scorecard section, generated (never transcribed by hand)
    from collections import defaultdict
    rows = defaultdict(list)
    for c in cs:
        k = (c["case"], lab(c), c["model"]); g = f'{c["case"]}{" (encoder)" if c["model"].endswith("enc") else ""}'
        r = res.get(k)
        rows[g].append((k[1], r["ratio"] if r else None))
    print(f"\n### Full sweep (bench/l1, every traced shape): {win} / {len(cs)} won\n")
    print("| op | won / cells | ratio range (ours / MLX) | losers (shape ratio) |")
    print("|---|---|---|---|")
    for g in sorted(rows):
        rs = [x for _, x in rows[g] if x is not None]
        ls = ", ".join(f"{s} {x:.3f}" for s, x in sorted(rows[g], key=lambda t: -(t[1] or 0)) if x is not None and x >= 1.0)
        print(f"| {g} | {sum(1 for x in rs if x < 1)} / {len(rows[g])} | {min(rs):.3f} .. {max(rs):.3f} | {ls or '-'} |")
