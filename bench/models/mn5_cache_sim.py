"""MN5.7: expert-cache hit rate vs cache size and policy, replayed from the goldens' routing traces
(~/.cache/lokinfer/mn5/ref/*.npz `routes` int16 [28 MoE blocks, rows, 10]).

The prompt rows warm the cache (as a chunked prefill would); the hit rate is measured on the decode rows only, where every
miss is a synchronous SSD read on the critical path. Policies:
- lru: least recently used.
- lfu-decay: score = score * DECAY + 1 at each use (per token step), evict the lowest score.
- lru-pinned: lru, plus the PIN most-used experts of the prompt are never evicted.
Usage: python bench/models/mn5_cache_sim.py [--gb 4 6 8 10 12 16]

--trace (L3.6): replays a real session trace (bench/models/mn5_trace.py: prefill sweeps + ~2.9k decode tokens, the
cache state carried across requests) at --slots budgets through lru / noprom (prefill loads cold: the model's
cold_prefill) / bypass (prefill skips the cache) / class (ClassLRU: per-frequency-class LRU, CRF half-life 128 tokens) /
class-bypass; reports the decode hit rate and the prefill SSD reads. 2026-12-21: policy within 0.2 pt of LRU on decode
hits, capacity decides (1481 slots 64 %, 3276 82 %, 5000 91 %); noprom -20 % prefill reads.
Usage: python bench/models/mn5_cache_sim.py --trace [--slots 1481 3276 5000] [--policies lru,noprom]"""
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


# --trace policies
class LRU:
    def __init__(s, n, mode): s.n, s.mode, s.d = n, mode, collections.OrderedDict()
    def access(s, keys, prefill):
        miss = 0
        for k in keys:
            if k in s.d:
                if not (prefill and s.mode in ('noprom', 'bypass')): s.d.move_to_end(k)
            else:
                miss += 1
                if prefill and s.mode == 'bypass': continue
                if len(s.d) >= s.n: s.d.popitem(last=False)
                s.d[k] = 1
                if prefill and s.mode == 'noprom': s.d.move_to_end(k, last=False)
        return miss

class ClassLRU:  # llama.cpp-style: CRF decayed with half-life H tokens; class = floor(log2 CRF) (<= 7); victim = max age / 2^class
    def __init__(s, n, H=128.0, bypass=False):
        s.n, s.a, s.bypass = n, 2 ** (-1 / H), bypass
        s.crf, s.last, s.clock = {}, {}, 0
        s.key = [None] * n; s.where = {}; s.scrf = np.zeros(n); s.slast = np.zeros(n); s.fill = 0
    def access(s, keys, prefill, ntok):
        uniq = set(keys); miss = 0
        for k in uniq:
            c, l = s.crf.get(k, 0.0), s.last.get(k, s.clock)
            s.crf[k] = c * s.a ** (s.clock - l) + 1; s.last[k] = s.clock
            if k in s.where: i = s.where[k]; s.scrf[i] = s.crf[k]; s.slast[i] = s.clock
        prot = np.zeros(s.n, bool)
        for k in uniq:
            if k in s.where: prot[s.where[k]] = True
        s.clock += ntok
        for k in uniq:
            if k in s.where: continue
            miss += 1
            if prefill and s.bypass: continue
            if s.fill < s.n: i = s.fill; s.fill += 1
            else:
                age = s.clock - s.slast
                cls = np.clip(np.floor(np.log2(np.maximum(s.scrf * s.a ** age, 1e-9))), 0, 7)
                sc = age / 2 ** cls; sc[prot] = -1
                i = int(sc.argmax()); del s.where[s.key[i]]
            s.key[i] = k; s.where[k] = i; s.scrf[i] = s.crf[k]; s.slast[i] = s.clock - ntok; prot[i] = True
        return miss

def run(pol, n, c, calls, ids, offs):
    dh = dm = pm = 0
    for (req, mi, nr), a, b in zip(calls, offs[:-1], offs[1:]):
        keys = list(dict.fromkeys((int(mi), int(e)) for e in ids[a:b]))
        pre = nr > 1
        if pol.startswith('class'):
            m = c.access(keys, pre, int(nr))
            nk = len(set(keys))
        else:
            m = c.access(keys, pre); nk = len(keys)
        if pre: pm += m
        else: dh += nk - m; dm += m
    return dh / (dh + dm), dm, pm


def trace_main(slots, policies):
    t = np.load(Path.home() / ".cache" / "lokinfer" / "mn5" / "traces" / "session.npz")
    calls, ids = t["calls"], t["ids"].astype(np.int32)
    offs = np.concatenate([[0], np.cumsum(calls[:, 2] * 10)])
    for n in slots:
        for pol in policies:
            c = ClassLRU(n, bypass=pol.endswith("bypass")) if pol.startswith("class") else LRU(n, pol)
            hr, dm, pm = run(pol, n, c, calls, ids, offs)
            print(f"slots {n:5d} {pol:13s} decode hit {hr * 100:5.1f}%  decode misses {dm:7d}  prefill reads {pm:7d}",
                  flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gb", type=float, nargs="+", default=[4, 6, 8, 10, 12, 16])
    ap.add_argument("--cases", nargs="+", default=["short", "medium", "long"])
    ap.add_argument("--trace", action="store_true", help="replay bench/models/mn5_trace.py's session trace")
    ap.add_argument("--slots", type=int, nargs="+", default=[1481, 3276, 5000])
    ap.add_argument("--policies", default="lru,noprom,bypass,class,class-bypass")
    a = ap.parse_args()
    if a.trace:
        return trace_main(a.slots, a.policies.split(","))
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
