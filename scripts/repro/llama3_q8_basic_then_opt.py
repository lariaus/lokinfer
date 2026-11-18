"""Repro (open bug, docs/todo.md "Open: an opt graph built while the 8-bit basic graph is alive"): run from the repo root
under the big-model lock: python scripts/repro/llama3_q8_basic_then_opt.py basic_then_opt norun -> opt logits all 0;
opt_only -> correct (argmax 32); basic_then_opt freebasic -> correct."""
import sys, numpy as np
sys.path.insert(0, ".")
from models.llama3 import model as M
mode = sys.argv[1]
g = dict(np.load("" + __import__("os").path.expanduser("~/.cache") + "/lokinfer/llama3/ref/q8_8b_short.npz"))
ids = g["prompt"]
import json, lokinfer._lokinfer as C
def mem(tag):
    d = json.loads(C.gpu_inspect()) if isinstance(C.gpu_inspect(), str) else C.gpu_inspect()
    print(tag, {k: v for k, v in d.items() if "alloc" in k or "working" in k}, flush=True)
def run(gen):
    kv = M.kv_cache("8b-q8", len(ids) + 1, "gpu")
    return gen(ids, np.array([0], np.int64), kv).numpy()[0]
o = M.runtime_options("mac-gpu")
if mode in ("basic_then_opt", "basic_only"):
    sdb = M.load_weights_q8("8b-q8")
    gb = M.build_generate(sdb, "8b-q8", "gpu", "basic", options=o)
    if "norun" not in sys.argv:
        lb = run(gb); print("basic argmax", lb.argmax(), "absmax", np.abs(lb).max(), flush=True)
    if "freebasic" in sys.argv:
        del gb, sdb
        import gc; gc.collect()
if mode in ("basic_then_opt", "opt_only"):
    mem("after basic")
    sdo = M.load_weights_q8_opt("8b-q8")
    go = M.build_generate(sdo, "8b-q8", "gpu", "opt", options=o)
    mem("after opt build")
    lo = run(go); mem("after opt run"); print("opt argmax", lo.argmax(), "absmax", np.abs(lo).max(), flush=True)
    lo = run(go); print("opt again argmax", lo.argmax(), "absmax", np.abs(lo).max(), flush=True)
