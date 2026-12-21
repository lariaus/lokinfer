"""lokinfer-server OpenAI conformance on the mock model (docs/impl-notes/lokinfer-server-s2.md; the API pi 0.73.1
needs: docs/impl-notes/lokinfer-serve-research.md section 2). The real binary over HTTP, standard library client only.
Mock behaviour: tests/data/server/conformance.json (each test's prompt picks its rule by a keyword)."""
from __future__ import annotations

import json
import re
import socket
import threading
import time

import pytest

from _server_util import DATA, Server, assemble, chunks, server_binary, wait_for

pytestmark = [pytest.mark.local_only,
              pytest.mark.skipif(server_binary() is None, reason="lokinfer-server is not built")]

TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather in a city",
                                           "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                                          "required": ["city"]}, "strict": False}},
         {"type": "function", "function": {"name": "read", "description": "Read a file",
                                           "parameters": {"type": "object",
                                                          "properties": {"path": {"type": "string"}}}}}]


@pytest.fixture(scope="module")
def srv():
    s = Server("--mock", str(DATA / "conformance.json"))
    yield s
    s.close()


def user(text: str, **kw) -> dict:
    return {"model": "mock-gemma4", "messages": [{"role": "system", "content": "You are a test."},
                                                 {"role": "user", "content": text}], **kw}


def pi_body(messages, **kw) -> dict:
    """Fields pi sends to an unknown OpenAI-compatible host (full OpenAI defaults)."""
    return {"model": "mock-gemma4", "messages": messages, "stream": True, "stream_options": {"include_usage": True},
            "store": False, "max_completion_tokens": 16384, "tools": TOOLS, "reasoning_effort": "medium",
            "prompt_cache_key": "session-1", **kw}


# --- basics ---------------------------------------------------------------------------------------------------------

def test_health_and_models(srv):
    assert srv.request("GET", "/health")[:2] == (200, {"status": "ok"})
    st, body, _ = srv.request("GET", "/v1/models")
    assert st == 200 and body["object"] == "list"
    assert body["data"][0]["id"] == "mock-gemma4" and body["data"][0]["object"] == "model"
    st, body, _ = srv.request("GET", "/v1/nope")
    assert st == 404 and "message" in body["error"]


def test_stream_framing(srv):
    st, events, headers = srv.stream(user("hello there", stream_options={"include_usage": True}))
    assert st == 200
    assert headers["Content-Type"].startswith("text/event-stream")
    assert events[-1] == "[DONE]"
    cs = chunks(events)
    first, last = cs[0], cs[-1]
    assert first["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    assert all(c["id"] == first["id"] and c["created"] == first["created"] and c["model"] == "mock-gemma4" for c in cs)
    assert all(c["object"] == "chat.completion.chunk" for c in cs)
    assert all("role" not in c["choices"][0]["delta"] for c in cs[1:-1])
    # exactly one finish chunk, then the usage chunk with choices: []
    finishes = [c for c in cs if c["choices"] and c["choices"][0]["finish_reason"]]
    assert len(finishes) == 1 and finishes[0]["choices"][0]["finish_reason"] == "stop"
    assert finishes[0] is cs[-2] and finishes[0]["choices"][0]["delta"] == {}
    assert last["choices"] == [] and last["usage"]["prompt_tokens"] > 0
    assert all(c["usage"] is None for c in cs[:-1])
    a = assemble(events)
    assert a["content"].startswith("echo ")
    assert last["usage"]["completion_tokens"] == len(a["content"]) + 1  # byte tokens + the stop id
    assert last["usage"]["total_tokens"] == last["usage"]["prompt_tokens"] + last["usage"]["completion_tokens"]


def test_no_usage_chunk_without_include_usage(srv):
    _, events, _ = srv.stream(user("hello again"))
    cs = chunks(events)
    assert all(c["choices"] for c in cs)
    assert all("usage" not in c for c in cs)


def test_non_stream_matches_stream(srv):
    body = user("same prompt please")
    st, r, _ = srv.chat(body)
    assert st == 200 and r["object"] == "chat.completion"
    msg = r["choices"][0]["message"]
    assert msg["role"] == "assistant" and r["choices"][0]["finish_reason"] == "stop"
    _, events, _ = srv.stream(body)
    assert assemble(events)["content"] == msg["content"]
    assert r["usage"]["prompt_tokens"] > 0 and r["usage"]["prompt_tokens_details"]["cached_tokens"] >= 0


# --- tool calls -----------------------------------------------------------------------------------------------------

def test_tool_call_stream(srv):
    st, events, _ = srv.stream(pi_body([{"role": "user", "content": [{"type": "text", "text": "weather in Paris?"}]}]))
    assert st == 200
    a = assemble(events)
    assert a["finish"] == "tool_calls"
    assert a["reasoning"] == "The user wants the weather; call the tool."
    assert a["content"] == ""
    assert len(a["tool_calls"]) == 1
    call = a["tool_calls"][0]
    assert call["name"] == "get_weather" and re.fullmatch(r"call_[A-Za-z0-9]{24}", call["id"])
    assert json.loads(call["arguments"]) == {"city": "Paris", "unit": "c", "days": 2,
                                             "detail": {"wind": True, "hours": [6, 12]}}
    # every tool delta carries the index; the first one id + type + name with empty arguments
    tool_deltas = [tc for c in chunks(events) for ch in c["choices"] for tc in ch["delta"].get("tool_calls", [])]
    assert all("index" in d for d in tool_deltas)
    assert tool_deltas[0]["type"] == "function" and tool_deltas[0]["function"]["arguments"] == ""
    assert len(tool_deltas) > 3  # arguments arrive in fragments, live
    # usage: reasoning tokens counted
    assert a["usage"]["completion_tokens_details"]["reasoning_tokens"] > 0


def test_tool_call_non_stream(srv):
    st, r, _ = srv.chat({**pi_body([{"role": "user", "content": "weather?"}]), "stream": False})
    assert st == 200
    msg = r["choices"][0]["message"]
    assert r["choices"][0]["finish_reason"] == "tool_calls"
    assert msg["content"] is None
    assert msg["reasoning_content"].startswith("The user wants")
    assert msg["tool_calls"][0]["type"] == "function"
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"])["city"] == "Paris"


def test_parallel_tool_calls(srv):
    _, events, _ = srv.stream(pi_body([{"role": "user", "content": "parallel reads"}]))
    a = assemble(events)
    assert a["content"] == "Reading both."
    assert [c["name"] for c in a["tool_calls"]] == ["read", "read"]
    assert [json.loads(c["arguments"])["path"] for c in a["tool_calls"]] == ["a.txt", 'b "quoted".txt']
    assert len({c["id"] for c in a["tool_calls"]}) == 2
    assert a["finish"] == "tool_calls"


def test_tool_loop_round_trip_reuses_the_prefix(srv):
    """pi's turn 2: the assistant call replayed (arguments as a JSON string, reasoning under the key it came in), the
    tool result, developer role, content parts. The prompt extends turn 1's, so cached_tokens covers turn 1."""
    turn1 = [{"role": "developer", "content": "You are pi."},
             {"role": "user", "content": [{"type": "text", "text": "weather in Rome?"}]}]
    _, ev1, _ = srv.stream(pi_body(turn1))
    a1 = assemble(ev1)
    call = a1["tool_calls"][0]
    turn2 = turn1 + [
        {"role": "assistant", "content": None, "reasoning_content": a1["reasoning"],
         "tool_calls": [{"id": call["id"], "type": "function",
                         "function": {"name": call["name"], "arguments": json.dumps(json.loads(call["arguments"]))}}]},
        {"role": "tool", "tool_call_id": call["id"], "content": "21 C"}]
    _, ev2, _ = srv.stream(pi_body(turn2))
    a2 = assemble(ev2)
    assert a2["content"] == "It is 21 C and clear." and a2["finish"] == "stop"
    u1, u2 = a1["usage"], a2["usage"]
    assert u2["prompt_tokens_details"]["cached_tokens"] >= u1["prompt_tokens"]
    assert u2["prompt_tokens"] - u2["prompt_tokens_details"]["cached_tokens"] < 80  # only the tool result is new


def test_tool_choice_none(srv):
    st, r, _ = srv.chat({**user("weather?"), "tools": TOOLS, "tool_choice": "none"})
    msg = r["choices"][0]["message"]
    assert "tool_calls" not in msg and r["choices"][0]["finish_reason"] == "stop"
    assert "call:get_weather" in msg["content"]
    assert "<|" not in msg["content"] and "|>" not in msg["content"]


def test_truncated_tool_call_finishes_length(srv):
    _, events, _ = srv.stream({**user("truncate it"), "tools": TOOLS, "max_tokens": 30})
    # Option B (decided by the main session, user may revisit): a cut-off call is never sent, only the text before.
    a = assemble(events)
    assert a["finish"] == "length"
    assert not a["tool_calls"]
    assert a["content"] == "Writing."
    assert not any("tool_calls" in (c["choices"][0]["delta"] if c.get("choices") else {}) for c in chunks(events))


# --- text features --------------------------------------------------------------------------------------------------

def test_reasoning_and_thinking_switch(srv):
    _, events, _ = srv.stream(user("think hard", reasoning_effort="high"))
    a = assemble(events)
    assert a["reasoning"] == "Six times seven." and a["content"] == "42."
    on = srv.chat(user("think", reasoning_effort="high"))[1]["usage"]["prompt_tokens"]
    off = srv.chat(user("think", reasoning_effort="none"))[1]["usage"]["prompt_tokens"]
    kw = srv.chat(user("think", chat_template_kwargs={"enable_thinking": True}))[1]["usage"]["prompt_tokens"]
    assert on == kw != off  # the template's thinking switch changed the prompt


@pytest.mark.parametrize("stream", [True, False])
def test_stop_strings(srv, stream):
    body = user("stopword test", stop=["STOP", "never"])
    if stream:
        a = assemble(srv.stream(body)[1])
        content, finish = a["content"], a["finish"]
    else:
        r = srv.chat(body)[1]
        content, finish = r["choices"][0]["message"]["content"], r["choices"][0]["finish_reason"]
    assert content == "alpha beta " and finish == "stop"
    # a stop string that never matches holds nothing back at the end
    a = assemble(srv.stream(user("stopword test", stop="STOPX"))[1])
    assert a["content"] == "alpha beta STOP gamma"


def test_max_tokens(srv):
    for field in ("max_tokens", "max_completion_tokens"):
        for n in (0, 1, 7):
            r = srv.chat(user("long output", **{field: n}))[1]
            assert r["usage"]["completion_tokens"] == n
            assert r["choices"][0]["finish_reason"] == "length"
            assert r["choices"][0]["message"]["content"] == "x" * n
    r = srv.chat(user("long output", max_tokens=100, max_completion_tokens=3))[1]
    assert r["usage"]["completion_tokens"] == 3


def test_ignore_eos(srv):
    r = srv.chat(user("stopword", max_tokens=50, ignore_eos=True))[1]
    assert r["usage"]["completion_tokens"] == 50 and r["choices"][0]["finish_reason"] == "length"


def test_unicode_split_across_tokens(srv):
    _, events, _ = srv.stream(user("unicode please"))
    a = assemble(events)
    assert a["content"] == "caf\u00e9 \u4e16\u754c \U0001F600 \u00fcber"
    assert all("\ufffd" not in (c["choices"][0]["delta"].get("content") or "") for c in chunks(events) if c["choices"])


def test_special_tokens_never_in_content(srv):
    r = srv.chat(user("special tokens"))[1]
    assert r["choices"][0]["message"]["content"] == "abcd"


def test_cached_tokens_on_repeat(srv):
    body = user("repeat me " * 20, stream_options={"include_usage": True})
    srv.stream(body)
    a = assemble(srv.stream(body)[1])
    u = a["usage"]
    assert u["prompt_tokens_details"]["cached_tokens"] == u["prompt_tokens"] - 1  # one token is always evaluated


def test_unknown_fields_and_shapes_accepted(srv):
    body = {"model": "anything", "messages": [
        {"role": "developer", "content": "sys"},
        {"role": "user", "content": [{"type": "text", "text": "a"}]},
        {"role": "user", "content": "b"},
        {"role": "assistant", "content": "ok", "reasoning": "r", "reasoning_details": [{"type": "x"}]},
        {"role": "user", "content": "c"}],
        "store": False, "prompt_cache_key": "k", "prompt_cache_retention": "24h", "metadata": {"a": 1},
        "parallel_tool_calls": True, "tools": [], "stream_options": None, "user": "u1",
        "X-unknown": {"deep": [1, 2]}}
    st, r, _ = srv.chat(body)
    assert st == 200, r
    assert r["model"] == "anything"


# --- errors ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("body,param", [
    ('{"messages": [', None),
    ({"messages": []}, "messages"),
    ({"messages": [{"role": "user", "content": "x"}], "n": 2}, "n"),
    ({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,"}}]}]},
     "messages[0].content"),
    ({"messages": [{"role": "user", "content": "x"}], "temperature": 9}, "temperature"),
    ({"messages": [{"role": "wizard", "content": "x"}]}, "messages[0].role"),
])
def test_bad_requests(srv, body, param):
    for stream in (False, True):
        b = body if isinstance(body, str) else {**body, "stream": stream}
        st, r, _ = srv.request("POST", "/v1/chat/completions", b)
        assert st == 400
        assert set(r["error"]) == {"message", "type", "param", "code"}
        assert r["error"]["param"] == param


@pytest.mark.parametrize("stream", [False, True])
def test_context_overflow_is_a_400_pi_recognises(srv, stream):
    st, r, _ = srv.request("POST", "/v1/chat/completions", {**user("y" * 5000), "stream": stream})
    assert st == 400
    assert re.search(r"exceeds the available context size", r["error"]["message"], re.I)  # pi's overflow.js pattern
    assert r["error"]["type"] == "exceed_context_size_error"


def test_mid_stream_error_event(srv):
    st, events, _ = srv.stream(user("boom now"))
    assert st == 200
    assert "[DONE]" not in events
    last = json.loads(events[-1])
    assert "error" in last and "mock fault" in last["error"]["message"]
    assert assemble(events[:-1])["content"] == "abc"
    st, r, _ = srv.chat(user("boom now"))
    assert st == 500 and r["error"]["type"] == "server_error"
    # pi retries: the next request is served normally
    assert srv.chat(user("think"))[0] == 200


# --- disconnects and concurrency ------------------------------------------------------------------------------------

def _raw_stream(srv, text, read_events=3):
    """Starts a streaming request on a raw socket and reads until `read_events` content chunks arrived."""
    s = socket.create_connection(("127.0.0.1", srv.port))
    body = json.dumps({**user(text), "stream": True}).encode()
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
              b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
    buf = b""
    while buf.count(b'"content":"s"') < read_events:
        buf += s.recv(65536)
    return s


def test_disconnect_cancels_within_one_token(srv):
    before = srv.stats()
    s = _raw_stream(srv, "slow stream", 3)
    s.close()
    st = wait_for(lambda: (x := srv.stats())["cancelled"] > before["cancelled"] and x)
    assert st, "no cancellation recorded"
    c = st["cancels"][-1]
    assert c["tokens_after_cancel"] <= 1
    assert (c["stop_ns"] - c["cancel_ns"]) / 1e6 < 10  # one 5 ms mock token at most
    assert st["running"] == 0
    # the slot is reusable and the next request is correct
    r = srv.chat(user("stopword"))[1]
    assert r["choices"][0]["message"]["content"] == "alpha beta STOP gamma"


def test_disconnect_during_prefill_or_stall(srv):
    before = srv.stats()["cancelled"]
    s = socket.create_connection(("127.0.0.1", srv.port))
    body = json.dumps({**user("stall here"), "stream": True}).encode()
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: " + str(len(body)).encode() +
              b"\r\n\r\n" + body)
    s.recv(4096)  # headers + role chunk
    time.sleep(0.05)
    t = time.monotonic()
    s.close()
    assert wait_for(lambda: srv.stats()["cancelled"] > before, timeout=2.0)
    assert time.monotonic() - t < 1.0  # well before the 3 s stall ends


def test_disconnect_non_stream(srv):
    before = srv.stats()["cancelled"]
    s = socket.create_connection(("127.0.0.1", srv.port))
    body = json.dumps({**user("slow non-stream"), "max_tokens": 100000}).encode()
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: " + str(len(body)).encode() +
              b"\r\n\r\n" + body)
    time.sleep(0.05)
    s.close()
    assert wait_for(lambda: srv.stats()["cancelled"] > before, timeout=2.0)


def test_concurrent_requests_queue_and_stay_separate(srv):
    results = {}

    def run(i):
        results[i] = srv.stream(user(f"slow {i}", max_tokens=10, stream_options={"include_usage": True}))

    t0 = time.monotonic()
    ts = [threading.Thread(target=run, args=(i,)) for i in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    wall = time.monotonic() - t0
    ids = set()
    for i in range(4):
        st, events, _ = results[i]
        a = assemble(events)
        assert st == 200 and a["content"] == "s" * 10 and a["finish"] == "length"
        ids.add(chunks(events)[0]["id"])
    assert len(ids) == 4
    # two slots: two generations at a time (S5 interleaved engine), the other two queued (FIFO); 10 tokens x 5 ms
    assert wall >= 2 * 10 * 0.005 * 0.9


def test_slow_client_does_not_stall_the_engine(srv):
    """The client reads nothing for a while: the socket buffer fills, the HTTP thread blocks in write, the engine thread
    still finishes (events queue in memory)."""
    before = srv.stats()["completed"]
    s = socket.create_connection(("127.0.0.1", srv.port))
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    body = json.dumps({**user("long output"), "stream": True, "max_tokens": 3000}).encode()
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: " + str(len(body)).encode() +
              b"\r\n\r\n" + body)
    assert wait_for(lambda: srv.stats()["completed"] > before, timeout=10.0), "engine stalled behind a slow client"
    got = b""
    while b"[DONE]" not in got[-64:]:
        part = s.recv(1 << 20)
        assert part
        got += part
    s.close()
    assert got.count(b'"content":"x"') == 3000  # ~900 KB of SSE behind a 4 KB receive buffer


def test_queue_full_is_503():
    s = Server("--mock", str(DATA / "conformance.json"), "--max-queue", "1")
    try:
        s1 = socket.create_connection(("127.0.0.1", s.port))
        body = json.dumps({**user("slow forever"), "stream": True, "max_tokens": 100000}).encode()
        s1.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: " + str(len(body)).encode() +
                   b"\r\n\r\n" + body)
        s1.recv(4096)
        st, r, _ = s.chat(user("hello"))
        assert st == 503 and r["error"]["type"] == "server_error"
        s1.close()
    finally:
        s.close()


def test_reasoning_key_option():
    s = Server("--mock", str(DATA / "conformance.json"), "--reasoning-key", "reasoning")
    try:
        _, events, _ = s.stream(user("think"))
        a = assemble(events, reasoning_key="reasoning")
        assert a["reasoning"] == "Six times seven."
        assert all("reasoning_content" not in c["choices"][0]["delta"] for c in chunks(events) if c["choices"])
        assert s.chat(user("think"))[1]["choices"][0]["message"]["reasoning"] == "Six times seven."
    finally:
        s.close()


# --- benchmark extensions (bench/e2e/workers/openai_http_worker.py) ------------------------------------------------

def test_lk_ids_matches_usage_prompt_tokens(srv):
    req = user("hello ids")
    status, body, _ = srv.request("POST", "/lk/ids", req)
    assert status == 200 and isinstance(body["ids"], list) and body["ids"]
    _, r, _ = srv.chat(req)
    assert r["usage"]["prompt_tokens"] == len(body["ids"])


def test_lk_return_ids_comment_before_done(srv):
    raw = srv.stream_raw({**user("weather in Paris?"), "lk_return_ids": True, "max_tokens": 12,
                          "stream_options": {"include_usage": True}})
    lines = [line for line in raw.split("\n") if line.startswith(": lk_output_ids ")]
    assert len(lines) == 1
    assert raw.index(": lk_output_ids ") < raw.index("data: [DONE]")
    ids = [int(x) for x in lines[0][len(": lk_output_ids "):].split(",") if x]
    usage = [json.loads(line[6:]) for line in raw.split("\n")
             if line.startswith("data: {") and '"usage":{' in line][-1]["usage"]
    assert len(ids) == usage["completion_tokens"] > 0
    assert ": lk_output_ids" not in srv.stream_raw(user("weather in Paris?"))  # only when asked
