"""lokinfer-server on a real model (S4 correctness gates, docs/impl-notes/lokinfer-server-s4.md): the server's prompt ids
and greedy output ids equal the in-process C++ pipeline's (bench/e2e/workers/lokinfer_worker.py, the E2E reference),
streamed text equals non-streamed text, a warm (cached-prefix) turn equals the cold one, a tool call round-trips, and a
cancelled stream frees its slot.

Opt-in: GPU work, run it under the GPU lock, e.g.
  LK_SERVER_REAL_MODEL=llama-3.2-1b-instruct scripts/lk-lock /tmp/lokinfer-bigmodel.lock \\
      .venv/bin/python -m pytest -p no:cacheprovider tests/python/test_server_real_model.py
The reference worker runs with LK_REF_PYTHON (default: the repo's .venv python, which must import lokinfer)."""
import http.client
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from _server_util import ROOT, Server, iter_sse, server_binary

MODEL = os.environ.get("LK_SERVER_REAL_MODEL", "")
MODEL_DIR = Path.home() / ".cache" / "lokinfer" / "models" / MODEL
REF_PY = os.environ.get("LK_REF_PYTHON", str(ROOT / ".venv" / "bin" / "python"))
SCEN = ROOT / "bench" / "e2e" / "scenarios" / MODEL

pytestmark = [pytest.mark.local_only,
              pytest.mark.skipif(not MODEL or not (MODEL_DIR / "manifest.json").exists(),
                                 reason="set LK_SERVER_REAL_MODEL to an exported model id"),
              pytest.mark.skipif(server_binary() is None, reason="lokinfer-server is not built")]

OSL = 48
# a template with reasoning-effort levels and no thinking-off (Mistral 5 Nano: low / high / max, manifest
# reasoning_effort_map): it always thinks first, so tool turns run at effort low with room for the thoughts
_MAN = json.loads((MODEL_DIR / "manifest.json").read_text()) if (MODEL_DIR / "manifest.json").exists() else {}
EFFORT_LEVELS = bool(_MAN.get("reasoning_effort_map"))
TOOL_TOKENS = 1024 if EFFORT_LEVELS else 128
# a continuation re-renders the previous generation prompt's tail differently: Llama 3 1 id, Gemma 4 with thinking off
# 4 (the prefilled empty thought block <|channel>thought\n<channel|> is not part of the assistant turn in history); the
# engine's warm rule allows the same (EngineOptions::warmTailIds)
WARM_TAIL = 4


class Ref:
    """The in-process pipeline (the E2E worker protocol: load / ids / run)."""

    def __init__(self):
        self.p = subprocess.Popen([REF_PY, str(ROOT / "bench" / "e2e" / "workers" / "lokinfer_worker.py")],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=str(ROOT))
        r = self.ask({"cmd": "load", "model": MODEL, "knobs": {}})
        assert r.get("ok"), r

    def ask(self, q: dict) -> dict:
        self.p.stdin.write(json.dumps(q) + "\n")
        self.p.stdin.flush()
        r = json.loads(self.p.stdout.readline())
        assert "error" not in r, r
        return r

    def close(self):
        self.p.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
        self.p.stdin.flush()
        self.p.wait(timeout=60)


class Exclusive:
    """The server and the reference worker never hold the model at the same time: a 26B (14.6 GB of GPU-resident
    weights) twice exceeds the GPU working set on a 32 GB Mac (the second one's warm-up then fails with a GPU timeout).
    srv / ref are proxies: using one stops the other (a test therefore runs its server requests, then its reference
    requests; a server restart loses its slots' caches)."""

    def __init__(self):
        self.s = self.r = None

    def server(self, *args):
        self.stop()
        self.s = Server("--model", MODEL, "--slots", "2", *args)
        return self.s

    def stop(self):
        if self.s is not None:
            self.s.close()
            self.s = None
        if self.r is not None:
            self.r.close()
            self.r = None


class _SrvProxy:
    def __init__(self, ex):
        self.ex = ex

    def __getattr__(self, name):
        if self.ex.s is None:
            self.ex.server()
        return getattr(self.ex.s, name)


class _RefProxy:
    def __init__(self, ex):
        self.ex = ex

    def ask(self, q):
        if self.ex.r is None:
            self.ex.stop()
            self.ex.r = Ref()
        return self.ex.r.ask(q)


@pytest.fixture(scope="module")
def ex():
    e = Exclusive()
    yield e
    e.stop()


@pytest.fixture(scope="module")
def ref(ex):
    return _RefProxy(ex)


@pytest.fixture(scope="module")
def srv(ex):
    return _SrvProxy(ex)


def scenarios():
    out = []
    for name in ("chat-short", "balanced", "multiturn-warm"):
        p = SCEN / f"{name}.json"
        if p.exists():
            s = json.loads(p.read_text())
            out.append((name, s["messages"], s.get("kwargs", {}), s["prompt_ids"]))
    return out


def body(messages, kwargs, **extra):
    b = {"model": MODEL, "messages": messages, **extra}
    if kwargs:
        b["chat_template_kwargs"] = kwargs
    return b


def stream_ids(srv, b):
    """A greedy stream with lk_return_ids: (text, output ids, usage, finish)."""
    c = srv.conn(timeout=600)
    c.request("POST", "/v1/chat/completions",
              body=json.dumps({**b, "stream": True, "stream_options": {"include_usage": True}, "lk_return_ids": True}),
              headers={"Content-Type": "application/json"})
    r = c.getresponse()
    assert r.status == 200, r.read()
    text, ids, usage, finish = "", None, None, None
    while True:
        line = r.readline().decode()
        if not line:
            break
        line = line.rstrip("\r\n")
        if line.startswith(": lk_output_ids "):
            ids = [int(x) for x in line[len(": lk_output_ids "):].split(",") if x]
        if not line.startswith("data: "):
            continue
        if line == "data: [DONE]":
            break
        ch = json.loads(line[6:])
        usage = ch.get("usage") or usage
        for choice in ch.get("choices") or []:
            text += (choice.get("delta") or {}).get("content") or ""
            finish = choice.get("finish_reason") or finish
    c.close()
    return text, ids, usage, finish


@pytest.mark.parametrize("name,messages,kwargs,golden", scenarios(), ids=[s[0] for s in scenarios()])
def test_prompt_ids_equal_pipeline_and_golden(srv, ref, name, messages, kwargs, golden):
    st, got, _ = srv.request("POST", "/lk/ids", body(messages, kwargs))
    assert st == 200
    assert got["ids"] == ref.ask({"cmd": "ids", "messages": messages, "kwargs": kwargs})["ids"]
    assert got["ids"] == golden


@pytest.mark.parametrize("name,messages,kwargs,golden", scenarios(), ids=[s[0] for s in scenarios()])
def test_greedy_output_ids_equal_pipeline(srv, ref, name, messages, kwargs, golden):
    want = ref.ask({"cmd": "run", "messages": messages, "kwargs": kwargs, "osl": OSL, "cold": True})
    text, ids, usage, finish = stream_ids(srv, body(messages, kwargs, temperature=0, max_tokens=OSL, ignore_eos=True,
                                                    cache_prompt=False))
    assert ids == want["output_ids"]
    assert usage["completion_tokens"] == OSL and finish == "length"
    assert usage["prompt_tokens"] == len(golden)
    assert text == want["text"]


def test_stream_equals_non_stream(srv):
    msgs = [{"role": "user", "content": "Name three colors of the rainbow, one per line."}]
    b = body(msgs, {"date_string": "26 Jul 2024"}, temperature=0, max_tokens=64)
    text, _, usage, finish = stream_ids(srv, b)
    st, r, _ = srv.chat(b)
    assert st == 200
    m = r["choices"][0]
    assert m["message"]["content"] == text and m["finish_reason"] == finish
    assert r["usage"]["completion_tokens"] == usage["completion_tokens"]


def test_warm_turn_equals_cold_and_reuses_prefix(srv, ref):
    kw = {"date_string": "26 Jul 2024"}
    t1 = [{"role": "user", "content": "Write one sentence about the sea."}]
    a1, _, u1, _ = stream_ids(srv, body(t1, kw, temperature=0, max_tokens=32, user="warm-test"))
    t2 = t1 + [{"role": "assistant", "content": a1}, {"role": "user", "content": "Now one about the mountains."}]
    _, ids_warm, u2, _ = stream_ids(srv, body(t2, kw, temperature=0, max_tokens=OSL, ignore_eos=True, user="warm-test"))
    cached = u2["prompt_tokens_details"]["cached_tokens"]
    assert cached >= u1["prompt_tokens"] - WARM_TAIL, (cached, u1)
    want = ref.ask({"cmd": "run", "messages": t2, "kwargs": kw, "osl": OSL, "cold": True})
    assert ids_warm == want["output_ids"]


def test_shared_system_prompt_copied_into_a_free_slot(ex, ref):
    """S5 slot rule on the real KV: a second conversation that shares only the system prompt goes to the free slot with
    the prompt's K / V rows copied from the first one (no prefill of it) and generates exactly what the pipeline does
    when it reuses that prefix in place (the same rows, the same tail chunk; a cold prefill of the whole prompt is
    another chunking, whose rows can differ in the last bits: ids may then split at a near-tie, here at token 17);
    the first conversation's slot keeps its whole turn."""
    if any(g.get("kind") == "state" for g in _MAN.get("kv_groups") or []):
        pytest.skip("recurrent state (MN5's GDP layers): a prefix can't be copied between slots (copyPrefixFrom = 0)")
    kw = {"date_string": "26 Jul 2024"}
    sysmsg = {"role": "system", "content": "You are a careful assistant for a software team. " * 40}
    s = ex.server()  # a fresh server: both slots empty
    ta = [sysmsg, {"role": "user", "content": "Describe a red apple in one sentence."}]
    a1, _, ua, _ = stream_ids(s, body(ta, kw, temperature=0, max_tokens=24))
    tb = [sysmsg, {"role": "user", "content": "Describe a green pear in one sentence."}]
    _, ids_b, ub, _ = stream_ids(s, body(tb, kw, temperature=0, max_tokens=OSL, ignore_eos=True))
    cached_b = ub["prompt_tokens_details"]["cached_tokens"]
    assert cached_b >= 400, ub  # the shared system prompt (~450 ids) came from A's slot
    ta2 = ta + [{"role": "assistant", "content": a1}, {"role": "user", "content": "And its taste?"}]
    _, _, ua2, _ = stream_ids(s, body(ta2, kw, temperature=0, max_tokens=8))
    assert ua2["prompt_tokens_details"]["cached_tokens"] >= ua["prompt_tokens"] - WARM_TAIL, (ua2, ua)
    ref.ask({"cmd": "run", "messages": ta, "kwargs": kw, "osl": 24, "cold": True})
    want = ref.ask({"cmd": "run", "messages": tb, "kwargs": kw, "osl": OSL, "cold": False})
    assert want["cached_tokens"] == cached_b
    assert ids_b == want["output_ids"]


def test_concurrent_greedy_streams_equal_single_streams(srv):
    """S5.4: two greedy requests at once decode in one batched forward (decode_b2); each stream's ids equal the same
    request run alone (measured identical over 256 tokens on these prompts: the few-row GEMMs keep each row's sums)."""
    import threading
    kw = {"date_string": "26 Jul 2024"}
    prompts = ["Write a short story about a lighthouse keeper.", "Explain how a bicycle gear works, step by step."]
    bodies = [body([{"role": "user", "content": p}], kw, temperature=0, max_tokens=96, ignore_eos=True,
                   cache_prompt=False) for p in prompts]
    alone = [stream_ids(srv, b)[1] for b in bodies]
    got = [None, None]

    def go(k):
        got[k] = stream_ids(srv, bodies[k])[1]
    th = [threading.Thread(target=go, args=(k,)) for k in range(2)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    if MODEL.startswith("llama-3"):  # the f16 few-row GEMMs keep each row's sums: batch-invariant
        assert got[0] == alone[0]
        assert got[1] == alone[1]
        return
    # Gemma 4 26B decode_b2 is not batch-invariant (the Q4_0 few-row GEMM and the T = 2 MoE grids sum in another
    # order, as llama.cpp / vLLM batches): a stream may split from the request alone at a near-tie; both complete
    div = [next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None) for a, b in zip(got, alone)]
    print(f"concurrent vs alone: first divergence {div}")
    assert all(len(g) == 96 for g in got)
    assert all(d is None or d >= 16 for d in div), div


TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "The city name"}},
                   "required": ["city"]}}}]


def test_tool_call_round_trip(srv):
    kw = {"date_string": "26 Jul 2024"} | ({"reasoning_effort": "low"} if EFFORT_LEVELS else {})
    msgs = [{"role": "user", "content": "What is the weather in Paris right now?"}]
    st, r, _ = srv.chat(body(msgs, kw, tools=TOOLS, temperature=0, max_tokens=TOOL_TOKENS))
    assert st == 200, r
    ch = r["choices"][0]
    assert ch["finish_reason"] == "tool_calls", ch
    calls = ch["message"]["tool_calls"]
    assert len(calls) >= 1 and calls[0]["function"]["name"] == "get_weather"
    args = json.loads(calls[0]["function"]["arguments"])
    assert isinstance(args, dict)
    # the same reply streamed: the call arrives whole (Option B), same name / arguments
    c = srv.conn(timeout=600)
    c.request("POST", "/v1/chat/completions",
              body=json.dumps(body(msgs, kw, tools=TOOLS, temperature=0, max_tokens=TOOL_TOKENS, stream=True)),
              headers={"Content-Type": "application/json"})
    resp = c.getresponse()
    name, sargs, finish, deltas = "", "", None, []
    for ev in iter_sse(resp):
        if ev == "[DONE]":
            break
        for choice in json.loads(ev).get("choices") or []:
            for tc in (choice.get("delta") or {}).get("tool_calls") or []:
                deltas.append(tc)
                name += (tc.get("function") or {}).get("name") or ""
                sargs += (tc.get("function") or {}).get("arguments") or ""
            finish = choice.get("finish_reason") or finish
    c.close()
    assert name == "get_weather" and json.loads(sargs) == args and finish == "tool_calls"
    # whole: the call is held until it closes (S3 Option B), then sent as its OpenAI deltas back to back: the first one
    # with the id and the name, then the complete arguments (asserted above: their concatenation parses)
    first = deltas[0]
    assert first.get("id") and first["function"]["name"] == "get_weather", deltas
    assert all(not d.get("id") and not (d.get("function") or {}).get("name") for d in deltas[1:]), deltas
    # the tool result goes back; the model answers in text
    msgs2 = msgs + [ch["message"], {"role": "tool", "tool_call_id": calls[0]["id"],
                                    "content": json.dumps({"city": args.get("city", "Paris"), "temp_c": 21})}]
    st, r2, _ = srv.chat(body(msgs2, kw, tools=TOOLS, temperature=0, max_tokens=TOOL_TOKENS))
    assert st == 200, r2
    # the template took the result (role tool -> ipython); a 1B model may answer or call again: the protocol is judged
    c2 = r2["choices"][0]
    print(f"tool turn 1: {calls[0]['function']} usage {r['usage']}; turn 2 finish {c2['finish_reason']}: "
          f"{c2['message'].get('content')!r} {c2['message'].get('tool_calls')}")
    assert c2["finish_reason"] in ("stop", "tool_calls", "length"), c2
    assert c2["message"]["content"] or c2["message"].get("tool_calls"), c2
    # without tools a JSON-looking reply stays content (llama3_json is parsed only when the request has tools)
    st, r3, _ = srv.chat(body([{"role": "user", "content": 'Reply with exactly this JSON: {"name": "x", "parameters": {}}'}],
                              kw, temperature=0, max_tokens=32))
    assert st == 200 and r3["choices"][0]["finish_reason"] != "tool_calls"


def test_thinking_honored_via_chat_template_kwargs(srv):
    """A reasoning model (manifest "reasoning"): thinking stays off by default (the template's default) and
    chat_template_kwargs {"enable_thinking": true} turns it on: the thoughts come back as reasoning_content."""
    man = json.loads((MODEL_DIR / "manifest.json").read_text())
    if not man.get("reasoning"):
        pytest.skip("not a reasoning model")
    if EFFORT_LEVELS:  # always thinks: reasoning by default, and every OpenAI effort value maps to a template level
        msgs = [{"role": "user", "content": "Is 391 a prime number? Answer yes or no."}]
        for effort in ("none", "medium", "xhigh", None):
            extra = {"reasoning_effort": effort} if effort else {}
            st, r, _ = srv.chat(body(msgs, {}, temperature=0, max_tokens=256, **extra))
            assert st == 200, (effort, r)
            assert r["choices"][0]["message"].get("reasoning_content"), (effort, r)
        return
    msgs = [{"role": "user", "content": "Is 391 a prime number? Answer yes or no."}]
    st, off, _ = srv.chat(body(msgs, {}, temperature=0, max_tokens=64))
    assert st == 200 and not off["choices"][0]["message"].get("reasoning_content"), off
    st, on, _ = srv.chat(body(msgs, {"enable_thinking": True}, temperature=0, max_tokens=512))
    assert st == 200, on
    m = on["choices"][0]["message"]
    print(f"thinking on: {len(m.get('reasoning_content') or '')} chars of reasoning, content {m.get('content')!r}")
    assert m.get("reasoning_content"), m


def test_cancel_frees_slot(srv):
    msgs = [{"role": "user", "content": "Count from 1 to 10000, one number per line."}]
    c = srv.conn(timeout=600)
    c.request("POST", "/v1/chat/completions",
              body=json.dumps(body(msgs, {}, temperature=0, max_tokens=4000, ignore_eos=True, stream=True)),
              headers={"Content-Type": "application/json"})
    r = c.getresponse()
    n = 0
    while n < 8:  # a few chunks, then hang up
        if r.readline().startswith(b"data: "):
            n += 1
    c.sock.close()
    c.close()
    deadline = time.time() + 10
    while True:
        st, stats, _ = srv.request("GET", "/lk/stats")
        if stats.get("running", 1) == 0 or time.time() > deadline:
            break
        time.sleep(0.05)
    assert stats.get("running") == 0 and stats.get("cancelled", 0) >= 1, stats
    t0 = time.time()
    st, r2, _ = srv.chat(body([{"role": "user", "content": "Hi"}], {}, temperature=0, max_tokens=4))
    assert st == 200 and time.time() - t0 < 5


PI = os.environ.get("LOKINFER_PI_BIN") or __import__("shutil").which("pi")


@pytest.mark.skipif(PI is None, reason="pi is not installed (set LOKINFER_PI_BIN)")
def test_pi_end_to_end_on_the_real_model(srv, tmp_path):
    """pi (full-OpenAI defaults, its own tools and system prompt) on a short task. A 1B model is weak: the protocol is
    judged (pi exits cleanly, every turn parsed, tool calls executed, later turns reuse the slot's KV), not the answer."""
    agent = tmp_path / "agent"
    agent.mkdir()
    (agent / "models.json").write_text(json.dumps({"providers": {"lokinfer": {
        "baseUrl": f"{srv.base}/v1", "api": "openai-completions", "apiKey": "local",
        "models": [{"id": MODEL, "reasoning": EFFORT_LEVELS, "input": ["text"], "contextWindow": 8448,
                    "maxTokens": 4096 if EFFORT_LEVELS else 512}]}}}))
    work = tmp_path / "work"
    work.mkdir()
    (work / "notes.txt").write_text("The secret word is lighthouse.\n")
    env = {**os.environ, "PI_CODING_AGENT_DIR": str(agent)}
    cmd = [PI, "--provider", "lokinfer", "--model", MODEL, "--mode", "json", "--no-session", "--no-extensions",
           "--no-skills", "--no-context-files", "--no-prompt-templates", "--no-themes", "--offline",
           *(["--thinking", "low"] if EFFORT_LEVELS else []),  # pi sends reasoning_effort low -> the template's low
           "-p", "Use the read tool to read notes.txt, then tell me the secret word."]
    st0 = srv.request("GET", "/lk/stats")[1]
    try:  # a hang guard only: a weak model may loop on tools; the turns seen so far are still judged
        p = subprocess.run(cmd, cwd=work, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                           timeout=900 if EFFORT_LEVELS else 240)
        out, rc = p.stdout, p.returncode
    except subprocess.TimeoutExpired as ex:
        out, rc = (ex.stdout or b"").decode() if isinstance(ex.stdout, bytes) else (ex.stdout or ""), None
    ev = [json.loads(line) for line in out.splitlines() if line.strip()]
    assistant = [e["message"] for e in ev if e["type"] == "message_end" and e["message"]["role"] == "assistant"]
    tools = [e for e in ev if e["type"] == "tool_execution_end"]
    calls = [c for m in assistant for c in m["content"] if c["type"] == "toolCall"]
    usage = [m["usage"] for m in assistant]
    (Path(os.environ.get("LK_PI_TRANSCRIPT", str(tmp_path / "pi.jsonl")))).write_text(out)
    print(f"pi rc={rc} turns={len(assistant)} stop={[m['stopReason'] for m in assistant]} "
          f"calls={[(c['name'], c['arguments']) for c in calls]} tools_ok={[not t.get('isError') for t in tools]} "
          f"usage={[(u['input'], u['cacheRead'], u['output']) for u in usage]} "
          f"final={assistant[-1]['content'] if assistant else None}")
    assert assistant, out[-2000:]
    assert all(not m.get("errorMessage") for m in assistant), [m.get("errorMessage") for m in assistant]
    assert all(m["stopReason"] in ("toolUse", "stop", "length") for m in assistant)
    assert len(tools) == len(calls)  # every parsed call was executed by pi
    if len(assistant) > 1:
        assert all(u["cacheRead"] > 0 for u in usage[1:])  # later turns reuse the slot's KV
    if rc is not None:
        assert rc == 0
    st1 = srv.request("GET", "/lk/stats")[1]
    assert st1["failed"] == st0["failed"]
