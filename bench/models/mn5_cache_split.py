"""MN5 L3.10: is a per-block expert-cache split (Fate / AdapMoE style: more slots for shallow, hard-to-predict blocks)
better than one global LRU? Replays the session trace (bench/models/mn5_trace.py), per-block LRU stack distances ->
exact DP over static per-block capacities (step 4 slots), optionally weighting blocks 0-2 (their misses are exposed).
2026-12-21: best static split 100.6 / 50.8 decode misses per token at 1481 / 3276 slots vs global LRU 101.0 / 50.3; an
even split 102.3 / 56.1; weighting block 0 x3 costs 2-4 misses / token overall. Global LRU already spreads the capacity.
Usage: python bench/models/mn5_cache_split.py"""
import sys, numpy as np, collections
sys.path.insert(0, '.')
from bench.models.mn5_cache_sim import LRU, run
from pathlib import Path
t = np.load(Path.home()/".cache/lokinfer/mn5/traces/session.npz"); calls, ids = t["calls"], t["ids"].astype(np.int32)
offs = np.concatenate([[0], np.cumsum(calls[:, 2]*10)])
NB = int(calls[:,1].max())+1
hist = np.zeros((NB, 513), np.int64)  # decode hits by stack distance (512 = cold)
stk = [[] for _ in range(NB)]; ndec = np.zeros(NB, np.int64)
for (req, mi, nr), a, b in zip(calls, offs[:-1], offs[1:]):
    s = stk[mi]; dec = nr == 1
    for e in dict.fromkeys(int(x) for x in ids[a:b]):
        try: d = s.index(e); s.pop(d)
        except ValueError: d = 512
        if dec: hist[mi, d] += 1; ndec[mi] += 1
        s.insert(0, e)
cum = np.cumsum(hist[:, :512], 1)  # hits at capacity c+1
tokens = ndec[0] / 10
def miss(mi, c): return ndec[mi] - (cum[mi, c-1] if c > 0 else 0)
for total in (1481, 3276):
    # global LRU reference (plain lru, prefill promotes)
    hr, dm, pm = run('lru', total, LRU(total, 'lru'), calls, ids, offs)
    # greedy marginal allocation (miss curves of LRU are near-convex), weights: w[0..] exposure cost
    for name, w in (("equal-cost", np.ones(NB)), ("block0x3,1-2x1.5", np.array([3, 1.5, 1.5] + [1]*(NB-3)))):
        c = np.zeros(NB, int); step = 4
        while c.sum() + step <= total:
            gain = [(miss(i, c[i]) - miss(i, min(512, c[i]+step))) * w[i] if c[i] < 512 else -1 for i in range(NB)]
            c[int(np.argmax(gain))] += step
        m = sum(miss(i, c[i]) for i in range(NB))
        print(f"slots {total}: global LRU decode misses/token {dm/tokens:.1f} | per-block split ({name}) {m/tokens:.1f}; "
              f"alloc blocks 0-3 {c[:4].tolist()}, median {int(np.median(c))}, min {c.min()} max {c.max()}", flush=True)
    even = total // NB
    print(f"   even split {even}/block: {sum(miss(i, even) for i in range(NB))/tokens:.1f}; per-block misses/token at even: "
          + " ".join(f"{miss(i, even)/tokens:.1f}" for i in range(NB)))
print("DP (exact best static split, step 4):")
G = 4; caps = np.arange(0, 513, G)
M = np.array([[miss(i, c) for c in caps] for i in range(NB)], float)
for total in (1481, 3276):
    for name, w in (("equal-cost", np.ones(NB)), ("block0x3,1-2x1.5", np.array([3, 1.5, 1.5] + [1]*(NB-3)))):
        U = total // G; INF = 1e18
        best = np.full(U+1, INF); best[0] = 0; choice = []
        best = np.zeros(U+1)  # best[u] = min weighted misses of blocks so far with <= u units
        for i in range(NB):
            nb = np.full(U+1, INF); ch = np.zeros(U+1, int)
            for k, c in enumerate(caps):
                if k > U: break
                cand = np.full(U+1, INF); cand[k:] = best[:U+1-k] + w[i]*M[i, k]
                better = cand < nb; nb[better] = cand[better]; ch[better] = k
            choice.append(ch); best = nb
        u = U; alloc = [0]*NB
        for i in reversed(range(NB)): k = choice[i][u]; alloc[i] = caps[k]; u -= k
        m = sum(M[i, alloc[i]//G] for i in range(NB))
        print(f"  slots {total} {name}: per-block misses/token {m/tokens:.1f}; blocks 0-3 {alloc[:4]}, min {min(alloc)} max {max(alloc)}")
