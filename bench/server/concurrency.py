"""Concurrent multi-turn bench for OpenAI-compatible servers (lokinfer-server S5, docs/impl-notes/lokinfer-server-s5.md).

    .venv/bin/python -m bench.server.concurrency --engines lokinfer,llama,mlx --scenarios pi2,long8k,long16k

N clients run their own conversation at the same time (closed loop: a client sends its next turn as soon as the
previous reply is complete), each over its own kept-alive connection (bench/e2e/workers/openai_http_worker.py, the
same client as the E2E runner's http-* engines: stamps, greedy, ignore_eos / eos logit bias). Turn 1 of every
client starts together (concurrent cold prefills); later turns append the assistant reply and a new user message
(the prefix stays cached: warm turns). Scenarios (the shape of the sglang `generated-shared-prefix` dataset: a long
shared system prompt + short questions, run as conversations):
- pi2: 2 clients, a pi-like long system prompt with 4 tool schemas (~1.6k tokens, shared by both), 6 turns of ~40-token user
  messages, 128 output tokens per turn;
- long8k / long16k: 2 clients, each its own ~8k / ~16k-token document in turn 1, then 2 short follow-up turns, 128
  output tokens.
Reports per engine and scenario: TTFT of turn 1 (cold, both clients at once) and of the warm turns, TPOT (per stream,
while the other client is also generating or prefilling), aggregate output tokens/s, cached tokens of the warm turns.
Each engine runs alone (one server at a time), `--rounds` times in rotation with the other engines. Every GPU run
must be wrapped in scripts/lk-lock by the caller. Servers are reaped at exit.
"""
import argparse
import json
import random
import statistics
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench" / "e2e" / "workers"))
import openai_http_worker as W  # noqa: E402

CTX = 16896  # per slot: the 16k scenario (16000-token document + turns + outputs) + margin
ENGINES = {
    "lokinfer": {"kind": "lokinfer", "served_model": "llama-3.2-1b-instruct",
                 "launch": ["{root}/build-server/lokinfer-server", "--model", "llama-3.2-1b-instruct", "--port", "{port}",
                            "--slots", "2", "--ctx-size", str(CTX)]},
    # -np 2 splits -c across the slots (each slot CTX); f16 KV, flash attention, batch / ubatch 2048 as the E2E knobs
    "llama": {"kind": "llama", "served_model": "llama-3.2-1b-instruct",
              "launch": ["{baselines}/llama.cpp-e2e/build-server/bin/llama-server", "-m",
                         "{baselines}/models/llama3/Llama-3.2-1B-Instruct-f16.gguf", "--port", "{port}", "-ngl", "999",
                         "-fa", "on", "-ctk", "f16", "-ctv", "f16", "-c", str(2 * CTX), "-b", "2048", "-ub", "2048",
                         "-t", "4", "-np", "2", "--jinja", "--no-webui"]},
    # default prompt cache (10 entries) and default batching (mlx_lm.server batches concurrent requests itself)
    "mlx": {"kind": "mlx", "served_model": "default_model", "eos_bias": [128001, 128008, 128009],
            "launch": ["{baselines}/mlx-lm-venv/bin/python", "-m", "mlx_lm", "server", "--model",
                       "{baselines}/models-e2e/llama-3.2-1b-instruct", "--port", "{port}", "--max-tokens", "4096",
                       "--log-level", "WARNING"]},
}

WORDS = ("the of and to in is that for it as with was on be by at this from or which an are not have had but were "
         "file read write edit command output error line function class module test build server client request "
         "response token model cache memory thread queue slot prefix stream decode prefill kernel buffer graph "
         "history question answer project change review update check value result state system user tool call").split()


def filler(n_words: int, seed: int) -> str:
    rng = random.Random(seed)
    out = []
    for i in range(n_words):
        out.append(rng.choice(WORDS))
        if i % 14 == 13:
            out[-1] += "."
    return " ".join(out)


TOOLS = [{"type": "function", "function": {
    "name": n, "description": d + " " + filler(30, sum(map(ord, n))),
    "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "file path"},
                                                    "content": {"type": "string", "description": "text"}},
                   "required": ["path"]}}}
    for n, d in (("read", "Read a file."), ("write", "Write a file."), ("edit", "Edit a file."),
                 ("bash", "Run a shell command."))]
# the tools are rendered as text in the system prompt, not sent as `tools`: with `tools` the 1B answers with tool
# calls (lokinfer-server holds a call until it closes, S3 Option B: no per-token stream to time) and llama-server
# refuses `tools` + ignore_eos (a lazy tool-call grammar cannot ban the EOG ids); the prompt keeps pi's shape (a
# long shared system prompt with tool schemas) and the output stays plain text
SYSTEM = ("You are a coding agent. Tools:\n" + json.dumps(TOOLS) + "\n" + filler(1000, 7))  # ~1.6k tokens

SCENARIOS = {
    "pi2": {"clients": 2, "turns": 6, "osl": 128, "tools": False, "doc_words": 0, "user_words": 30},
    "long8k": {"clients": 2, "turns": 3, "osl": 128, "tools": False, "doc_words": 6100, "user_words": 30},
    "long16k": {"clients": 2, "turns": 3, "osl": 128, "tools": False, "doc_words": 12200, "user_words": 30},
}


def run_client(eng: W.Engine, sc: dict, cid: int, rnd: int, start: threading.Barrier, out: list):
    if sc["doc_words"]:
        msgs = [{"role": "system", "content": "You are a helpful assistant."}]
        first = "Read this document.\n" + filler(sc["doc_words"], 1000 * rnd + cid) + "\nSummarize it."
    else:
        msgs = [{"role": "system", "content": SYSTEM}]
        first = filler(sc["user_words"], 1000 * rnd + cid)
    kwargs = {"tools": TOOLS} if sc["tools"] else {}
    start.wait()
    for t in range(sc["turns"]):
        msgs.append({"role": "user", "content": first if t == 0 else filler(sc["user_words"], 1000 * rnd + 10 * cid + t)})
        try:
            r = eng.generate(msgs, kwargs, sc["osl"], cold=False)
        except Exception as ex:  # noqa: BLE001  (reported, the scenario row is marked failed)
            out.append({"client": cid, "turn": t, "error": str(ex)[:200]})
            return
        msgs.append({"role": "assistant", "content": r["text"] or "ok"})
        ttft = (r["t_first_emit"] - r["t_submit"]) / 1e6 if r["t_first_emit"] else None
        tpot = ((r["t_last_emit"] - r["t_first_emit"]) / 1e6 / (r["n_out"] - 1)
                if r["n_out"] and r["n_out"] > 1 and r["t_first_emit"] else None)
        out.append({"client": cid, "turn": t, "ttft_ms": ttft, "tpot_ms": tpot, "n_out": r["n_out"],
                    "cached": r["cached_tokens"], "prefilled": r["prefilled_tokens"], "resent": r["resent"],
                    "t_submit": r["t_submit"], "t_last": r["t_last_emit"]})


def run_scenario(base: W.Engine, sc: dict, rnd: int) -> list:
    rows: list = []
    clients = []
    for _ in range(sc["clients"]):
        e = W.Engine()
        e.kind, e.host, e.port, e.served_model, e.eos_bias = base.kind, base.host, base.port, base.served_model, base.eos_bias
        clients.append(e)
    bar = threading.Barrier(sc["clients"])
    th = [threading.Thread(target=run_client, args=(clients[i], sc, i, rnd, bar, rows)) for i in range(sc["clients"])]
    for x in th:
        x.start()
    for x in th:
        x.join()
    for e in clients:
        if e.conn is not None:
            e.conn.close()
    return rows


def summarize(rows: list) -> dict:
    errs = [r["error"] for r in rows if "error" in r]
    if errs:
        return {"error": errs[0]}
    def med(v):
        v = [x for x in v if x is not None]
        return statistics.median(v) if v else None
    cold = [r for r in rows if r["turn"] == 0]
    warm = [r for r in rows if r["turn"] > 0]
    span = (max(r["t_last"] or r["t_submit"] for r in rows) - min(r["t_submit"] for r in rows)) / 1e9
    return {"ttft_cold_ms": med(r["ttft_ms"] for r in cold), "ttft_warm_ms": med(r["ttft_ms"] for r in warm),
            "tpot_ms": med(r["tpot_ms"] for r in rows), "tok_s": sum(r["n_out"] or 0 for r in rows) / span,
            "cached_warm": med(r["cached"] for r in warm), "resent": sum(bool(r["resent"]) for r in rows), "n": len(rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", default="lokinfer,llama,mlx")
    ap.add_argument("--scenarios", default="pi2,long8k,long16k")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--out", help="JSONL of every turn (default: none)")
    a = ap.parse_args()
    engines, scen = a.engines.split(","), a.scenarios.split(",")
    res: dict = {}
    sink = open(a.out, "a") if a.out else None
    for rnd in range(a.rounds):
        for name in engines:
            base = W.Engine()
            base.load("llama-3.2-1b-instruct", ENGINES[name])
            try:
                # warm-up: one short request (graph / pipeline caches), not timed
                base.generate([{"role": "user", "content": "hi"}], {}, 8, cold=False)
                for s in scen:
                    rows = run_scenario(base, SCENARIOS[s], rnd)
                    sm = summarize(rows)
                    if "error" not in sm:
                        res.setdefault((name, s), []).append(sm)
                    print(f"round {rnd} {name:9s} {s:8s} " + " ".join(
                        f"{k}={v:.1f}" if isinstance(v, float) else f"{k}={v}" for k, v in sm.items()), flush=True)
                    if sink:
                        for r in rows:
                            sink.write(json.dumps({"round": rnd, "engine": name, "scenario": s, **r}) + "\n")
            finally:
                base.quit()
    print("\nsummary (median over rounds)")
    for s in scen:
        for name in engines:
            v = res.get((name, s), [])
            if not v:
                continue
            agg = {k: statistics.median([x[k] for x in v if x[k] is not None]) if any(x[k] is not None for x in v)
                   else None for k in v[0]}
            print(f"{name:9s} {s:8s} " + " ".join(f"{k}={x:.1f}" if isinstance(x, float) else f"{k}={x}"
                                                for k, x in agg.items()), flush=True)


if __name__ == "__main__":
    main()
