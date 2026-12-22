"""Concurrent multi-turn bench for OpenAI-compatible servers (lokinfer-server S5, docs/impl-notes/lokinfer-server-s5.md).

    .venv/bin/python -m bench.server.concurrency --engines lokinfer,llama,mlx --scenarios pi2,long8k,long16k
    .venv/bin/python -m bench.server.concurrency --model gemma-4-26b-a4b-it-qat-q4_0 --scenarios pi1,pi2,long8k1,long8k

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
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench" / "e2e" / "workers"))
import openai_http_worker as W  # noqa: E402

# per model: the served id, each engine's weights, the per-slot context (the 16k scenario: a 16k-token document +
# turns + outputs, + margin for the model's tokenizer) and the stop ids mlx_lm.server needs biased for ignore_eos
MODELS = {
    "llama-3.2-1b-instruct": {"ctx": 16896, "gguf": "{baselines}/models/llama3/Llama-3.2-1B-Instruct-f16.gguf",
                              "mlx": "{baselines}/models-e2e/llama-3.2-1b-instruct", "eos": [128001, 128008, 128009]},
    # the same Q4_0 weights in every engine: the GGUF lokinfer folds (every matrix Q4_0) and its MLX Q4_0 conversion
    # (routers in mlx-lm's convention: bench/server/mlx_server_launch.py)
    "gemma-4-26b-a4b-it-qat-q4_0": {"ctx": 20480,
                                    "gguf": "~/.cache/huggingface/hub/models--unsloth--gemma-4-26B-A4B-it-qat-GGUF/snapshots/"
                                            "7b92b5b28818151e8669af2e45e88d6086f490dd/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf",
                                    "mlx": "{baselines}/models-e2e/gemma-4-26b-a4b-it-qat-q4_0", "eos": [1, 106, 50]},
    # Mistral 5 Nano MXFP4, experts streamed from SSD (no MLX engine). lokinfer: the 32k-capacity export (the runner's
    # context is the export's capacity); llama-server: the MN5 checkout (NemoChonk + MoE cache) with the same expert
    # settings as the in-process E2E engine (llamacpp.knobs.json mac-gpu/mn5: -cmoe --no-repack, 10 GB MoE cache)
    "mn5-mxfp4-32k": {"ctx": 20480,
                      "gguf": "~/.cache/huggingface/hub/models--ggml-org--NemoChonk-Nano-95B-A7B-Preview-GGUF/snapshots/"
                              "f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf",
                      "llama_bin": "{baselines}/llama.cpp-mn5/build/bin/llama-server",
                      # sampling = the model's recommended settings, as lokinfer's folder chat default (requests
                      # that send temperature override both; the depth bench sends 0)
                      "llama_extra": ["-cmoe", "--no-repack", "--moe-cache-mib", "10000", "--temp", "1.0", "--top-k",
                                      "0", "--top-p", "1.0", "--min-p", "0.005"], "eos": [2]},
}
# the same model at larger contexts (bench/server/depth.py): lokinfer's export capacity = the context
for _c in (65536, 131072, 262144):
    MODELS[f"mn5-mxfp4-{_c // 1024}k"] = {**MODELS["mn5-mxfp4-32k"], "ctx": _c}


def engine_knobs(model: str, slots: int) -> dict:
    m = MODELS[model]
    ctx = m["ctx"]
    return {
        "lokinfer": {"kind": "lokinfer", "served_model": model, "ready_s": 600,
                     "launch": ["{root}/build-server/lokinfer-server", "--model", model, "--port", "{port}",
                                "--slots", str(slots), "--ctx-size", str(ctx)]},
        # -np splits -c across the slots (each slot ctx); f16 KV, flash attention, batch / ubatch 2048 as the E2E
        # knobs
        "llama": {"kind": "llama", "served_model": model, "ready_s": 600,
                  "launch": [m.get("llama_bin", "{baselines}/llama.cpp-e2e/build-server/bin/llama-server"), "-m",
                             m["gguf"], "--port", "{port}", "-ngl", "999", "-fa", "on", "-ctk", "f16", "-ctv", "f16",
                             "-c", str(slots * ctx), "-b", "2048", "-ub", "2048", "-t", "4", "-np", str(slots),
                             "--jinja", "--no-webui", *m.get("llama_extra", [])]},
        # default prompt cache (10 entries) and default batching (mlx_lm.server batches concurrent requests itself)
        "mlx": {"kind": "mlx", "served_model": "default_model", "eos_bias": m["eos"], "ready_s": 600,
                "launch": ["{baselines}/mlx-lm-venv/bin/python", "{root}/bench/server/mlx_server_launch.py", "--model",
                           m.get("mlx", ""), "--port", "{port}", "--max-tokens", "4096", "--log-level", "WARNING"]},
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
for _k in list(SCENARIOS):  # single-client variants: pi1, long8k1, long16k1
    SCENARIOS[_k.rstrip("2") + "1" if _k.endswith("2") else _k + "1"] = {**SCENARIOS[_k], "clients": 1}
for _k, _v in SCENARIOS.items():
    # each scenario its own texts (a seed salt + a session line before the system prompt): a scenario's cold turn never
    # hits what an earlier scenario left in the server's cache (the server stays up across scenarios)
    _v["salt"] = zlib.crc32(_k.encode()) % 100000 * 10000
    _v["session"] = f"Session {_k}.\n"


def run_client(eng: W.Engine, sc: dict, cid: int, rnd: int, start: threading.Barrier, out: list):
    if sc["doc_words"]:
        msgs = [{"role": "system", "content": sc["session"] + "You are a helpful assistant."}]
        first = "Read this document.\n" + filler(sc["doc_words"], sc["salt"] + 1000 * rnd + cid) + "\nSummarize it."
    else:
        msgs = [{"role": "system", "content": sc["session"] + SYSTEM}]
        first = filler(sc["user_words"], sc["salt"] + 1000 * rnd + cid)
    # thinking off in every engine (llama-server renders Gemma 4 with thinking on by default; lokinfer-server's default
    # is off): the same prompt and work everywhere (other templates ignore the kwarg)
    kwargs = {"enable_thinking": False, **({"tools": TOOLS} if sc["tools"] else {})}
    start.wait()
    for t in range(sc["turns"]):
        msgs.append({"role": "user", "content": first if t == 0 else filler(sc["user_words"], sc["salt"] + 1000 * rnd + 10 * cid + t)})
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
    ap.add_argument("--model", default="llama-3.2-1b-instruct", choices=sorted(MODELS))
    ap.add_argument("--slots", type=int, default=2, help="server slots (lokinfer --slots, llama-server -np)")
    ap.add_argument("--out", help="JSONL of every turn (default: none)")
    a = ap.parse_args()
    engines, scen = a.engines.split(","), a.scenarios.split(",")
    res: dict = {}
    sink = open(a.out, "a") if a.out else None
    for rnd in range(a.rounds):
        for name in engines:
            base = W.Engine()
            base.load(a.model, engine_knobs(a.model, a.slots)[name])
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
