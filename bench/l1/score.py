"""wins / total over every L1 cell (unmeasured = not won): latest clean default-options result per cell.
Usage: score.py RESULTS.jsonl [--losers]"""
import json, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from qwen_cells import cells

res = {}
for line in Path(sys.argv[1]).read_text().splitlines() if Path(sys.argv[1]).exists() else []:
    r = json.loads(line)
    if r["clean"] and not r["opts"]:
        res[(r["case"], r["row"], r["model"])] = r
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
