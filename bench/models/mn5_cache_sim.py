"""MN5.7: expert-cache hit rate vs cache size and policy, replayed from the goldens' routing traces
(~/.cache/lokinfer/mn5/ref/*.npz `routes` int16 [28 MoE blocks, rows, 10]).

The prompt rows warm the cache (as a chunked prefill would); the hit rate is measured on the decode rows only, where every
miss is a synchronous SSD read on the critical path. Policies:
- lru: least recently used.
- lfu-decay: score = score * DECAY + 1 at each use (per token step), evict the lowest score.
- lru-pinned: lru, plus the PIN most-used experts of the prompt are never evicted.
Usage: python bench/models/mn5_cache_sim.py [--gb 4 6 8 10 12 16]"""
import argparse
import collections
import heapq
from pathlib import Path

import numpy as np

SLOT = 3_342_336
REF = Path.home() / ".cache" / "lokinfer" / "mn5" / "ref"


def simulate(routes: np.ndarray, n_prompt: int, n_slots: int, policy: str, decay: float = 0.98) -> tuple[int, int]:
    L, T, _ = routes.shape
    lru: collections.OrderedDict = collections.OrderedDict()
    score: dict = {}
    hits = misses = 0
    for t in range(T):
        for li in range(L):
            for e in routes[li, t]:
                k = (li, int(e))
                hit = k in lru
                if t >= n_prompt:
                    hits += hit
                    misses += not hit
                if policy == "lru":
                    if hit:
                        lru.move_to_end(k)
                    else:
                        if len(lru) >= n_slots:
                            lru.popitem(last=False)
                        lru[k] = 1
                else:  # lfu-decay: scores decay once per token; lazily via a global scale
                    s = score.get(k, 0.0)
                    score[k] = s + (1.0 / decay) ** t
                    if not hit:
                        if len(lru) >= n_slots:
                            victim = min(lru, key=score.__getitem__)
                            del lru[victim]
                        lru[k] = 1
    return hits, misses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gb", type=float, nargs="+", default=[4, 6, 8, 10, 12, 16])
    ap.add_argument("--cases", nargs="+", default=["short", "medium", "long"])
    a = ap.parse_args()
    for case in a.cases:
        g = np.load(REF / f"{case}.npz")
        r, n = g["routes"].astype(np.int32), len(g["prompt"])
        uniq = len({(li, int(e)) for li in range(r.shape[0]) for e in np.unique(r[li, n:])})
        print(f"{case}: prompt {n}, decode {r.shape[1] - n}, distinct experts used in decode {uniq} "
              f"({uniq * SLOT / 1e9:.1f} GB)")
        for gb in a.gb:
            ns = int(gb * 1e9 // SLOT)
            out = []
            for pol in ("lru", "lfu-decay"):
                h, m = simulate(r, n, ns, pol)
                out.append(f"{pol} {h / (h + m):.3f} ({m / (r.shape[1] - n):.0f} miss/token)")
            print(f"  {gb:>4} GB {ns:>5} slots: " + ", ".join(out), flush=True)


if __name__ == "__main__":
    main()
