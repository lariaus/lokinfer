"""MN5 L3.6: records every ExpertCache.begin(mi, ids) of an E2E-like session (MN5 scenarios in order, one process, the
cache state carrying across requests) -> ~/.cache/lokinfer/mn5/traces/session.npz: calls i32[N, 3] (request, MoE
block, rows) + ids i16[sum(rows) * 10]. Replay it with bench/models/mn5_cache_sim.py --trace.
Usage: python bench/models/mn5_trace.py (big-model lock; ~5 min)"""
import json, sys, time, numpy as np
from pathlib import Path
sys.path.insert(0, '.')
from models.mn5 import pipeline as P
out = Path.home()/'.cache/lokinfer/mn5/traces'; out.mkdir(parents=True, exist_ok=True)
p = P.Pipeline(mode="chat", overrides={"ctx.size": "8448"})
m = p.model
calls, ids_all, req = [], [], [0]
begin = m.cache.begin
def rec(mi, e):
    e = np.asarray(e); calls.append((req[0], mi, len(e))); ids_all.append(e.reshape(-1).astype(np.int16).copy())
    return begin(mi, e)
m.cache.begin = rec
for r, name in enumerate(["chat-short", "answer-long", "balanced", "prompt-long", "answer-long"]):
    sc = json.load(open(f'bench/e2e/scenarios/mn5/{name}.json'))
    req[0] = r; t = time.time()
    res = p.generate(prompt_ids=sc['prompt_ids'], max_new=sc['osl'], temperature=0, ignore_eos=True, reuse=False)
    print(name, sc['isl'], sc['osl'], f'{time.time()-t:.1f}s', flush=True)
    np.savez(out/'session.npz', calls=np.array(calls, np.int32), ids=np.concatenate(ids_all))
m.close()
