"""pi (the coding agent, 0.73.x) end to end against lokinfer-server's mock (docs/impl-notes/lokinfer-server-s2.md "pi
end to end"). pi runs non-interactively (-p, --mode json) in a temp project with its own agent dir (PI_CODING_AGENT_DIR:
the user's ~/.pi is never touched) and no compat block, i.e. pi's full-OpenAI defaults (developer role, store,
max_completion_tokens, strict tools, reasoning_effort). The mock (tests/data/server/pi_loop.json) scripts a tool loop:
read -> edit (nested arguments, UTF-8, quotes) -> bash -> answer. A second run aborts pi with SIGINT mid-stream: the
server must cancel the job. pi is found as LOKINFER_PI_BIN or `pi` on PATH; skipped if absent."""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import time

import pytest

from _server_util import DATA, Server, server_binary, wait_for

PI = os.environ.get("LOKINFER_PI_BIN") or shutil.which("pi")

pytestmark = [pytest.mark.local_only, pytest.mark.slow,
              pytest.mark.skipif(server_binary() is None, reason="lokinfer-server is not built"),
              pytest.mark.skipif(PI is None, reason="pi is not installed (set LOKINFER_PI_BIN)")]


@pytest.fixture(scope="module")
def srv():
    s = Server("--mock", str(DATA / "pi_loop.json"))
    yield s
    s.close()


def pi_cmd(prompt: str) -> list[str]:
    return [PI, "--provider", "lokinfer", "--model", "mock-gemma4", "--mode", "json", "--no-session",
            "--no-extensions", "--no-skills", "--no-context-files", "--no-prompt-templates", "--no-themes", "--offline",
            "-p", prompt]


@pytest.fixture()
def project(tmp_path, srv):
    agent = tmp_path / "agent"
    agent.mkdir()
    (agent / "models.json").write_text(json.dumps({"providers": {"lokinfer": {
        "baseUrl": f"{srv.base}/v1", "api": "openai-completions", "apiKey": "local",
        "models": [{"id": "mock-gemma4", "reasoning": True, "input": ["text"], "contextWindow": 32768,
                    "maxTokens": 4096}]}}}))
    work = tmp_path / "work"
    work.mkdir()
    (work / "notes.txt").write_text("hello world\n")
    env = {**os.environ, "PI_CODING_AGENT_DIR": str(agent)}
    return work, env


def events(out: str) -> list[dict]:
    return [json.loads(line) for line in out.splitlines() if line.strip()]


def test_pi_runs_a_scripted_tool_loop(srv, project):
    work, env = project
    before = srv.stats()
    p = subprocess.run(pi_cmd("Fix the greeting in notes.txt"), cwd=work, env=env, stdin=subprocess.DEVNULL,
                       capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    ev = events(p.stdout)
    assistant = [e["message"] for e in ev if e["type"] == "message_end" and e["message"]["role"] == "assistant"]
    tools = [e for e in ev if e["type"] == "tool_execution_end"]
    # the files changed as scripted: pi parsed the streamed tool calls and ran them
    assert (work / "notes.txt").read_text() == 'hello lokinfer \u00e9t\u00e9 "quoted"\n'
    assert len(tools) == 3 and all(not t.get("isError") for t in tools)
    assert [m["stopReason"] for m in assistant] == ["toolUse", "toolUse", "toolUse", "stop"]
    assert all(not m.get("errorMessage") for m in assistant)
    calls = [c for m in assistant for c in m["content"] if c["type"] == "toolCall"]
    assert [c["name"] for c in calls] == ["read", "edit", "bash"]
    assert len({c["id"] for c in calls}) == 3
    assert calls[1]["arguments"] == {"path": "notes.txt",
                                     "edits": [{"oldText": "hello world", "newText": 'hello lokinfer \u00e9t\u00e9 "quoted"'}]}
    thinking = [c for c in assistant[0]["content"] if c["type"] == "thinking"]
    assert thinking and thinking[0]["thinking"] == "I should read notes.txt first."
    assert assistant[-1]["content"][-1]["text"] == "Done: notes.txt now greets lokinfer."
    # pi read usage from the final chunk: turns 2-4 are served from the slot's KV
    usage = [m["usage"] for m in assistant]
    assert usage[0]["cacheRead"] == 0 and all(u["cacheRead"] > 0 for u in usage[1:])
    assert all(u["input"] < 400 for u in usage[1:])  # only the new tool result + its turn markers are prefilled
    after = srv.stats()
    assert after["completed"] - before["completed"] == 4 and after["failed"] == before["failed"]


def test_pi_abort_cancels_the_generation(srv, project):
    work, env = project
    before = srv.stats()["cancelled"]
    p = subprocess.Popen(pi_cmd("Count slowly"), cwd=work, env=env, stdin=subprocess.DEVNULL,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert wait_for(lambda: srv.stats()["running"] == 1, timeout=30.0, step=0.01), "pi's request never arrived"
        time.sleep(0.3)  # mid-stream (20 ms mock tokens)
        p.send_signal(signal.SIGINT)
        p.wait(timeout=30)
    finally:
        if p.poll() is None:
            p.kill()
    st = wait_for(lambda: (x := srv.stats())["cancelled"] > before and x, timeout=5.0)
    assert st, "the server did not cancel after pi aborted"
    c = st["cancels"][-1]
    assert c["tokens_after_cancel"] <= 1
    assert (c["stop_ns"] - c["cancel_ns"]) / 1e6 < 25  # within one 20 ms mock token
    assert st["running"] == 0
