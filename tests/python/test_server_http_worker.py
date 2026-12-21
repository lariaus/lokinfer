"""The generic OpenAI HTTP E2E worker (bench/e2e/workers/openai_http_worker.py) against lokinfer-server on the mock
model: the JSON-lines protocol (load / ids / prime / run / quit), stamps, cold vs warm cached tokens, exact output ids
(docs/impl-notes/lokinfer-server-s3.md)."""
import json
import subprocess
import sys

import pytest

from _server_util import DATA, ROOT, Server, server_binary

pytestmark = [pytest.mark.local_only,
              pytest.mark.skipif(server_binary() is None, reason="lokinfer-server is not built")]

WORKER = ROOT / "bench" / "e2e" / "workers" / "openai_http_worker.py"


class Worker:
    def __init__(self):
        self.p = subprocess.Popen([sys.executable, "-I", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True)

    def ask(self, q: dict) -> dict:
        self.p.stdin.write(json.dumps(q) + "\n")
        self.p.stdin.flush()
        return json.loads(self.p.stdout.readline())

    def quit(self):
        self.p.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
        self.p.stdin.flush()
        assert self.p.wait(timeout=30) == 0


@pytest.fixture(scope="module")
def srv():
    s = Server("--mock", str(DATA / "bench.json"))
    yield s
    s.close()


CONV = [{"role": "system", "content": "You are a test."}, {"role": "user", "content": "long story please"}]


def test_worker_protocol_against_lokinfer_server(srv):
    w = Worker()
    try:
        r = w.ask({"cmd": "load", "model": "mock", "knobs": {"kind": "lokinfer", "url": srv.base,
                                                              "served_model": "mock-gemma4"}})
        assert r["ok"] and r["engine"] == "http-lokinfer" and "mock-gemma4" in r["version"]
        ids = w.ask({"cmd": "ids", "messages": CONV, "kwargs": {}})["ids"]
        assert ids and all(isinstance(i, int) for i in ids)

        cold = w.ask({"cmd": "run", "messages": CONV, "kwargs": {}, "osl": 32, "cold": True})
        assert "error" not in cold, cold
        assert cold["n_out"] == 32 and len(cold["output_ids"]) == 32 and cold["output_ids_exact"]
        assert cold["t_submit"] < cold["t_first_emit"] <= cold["t_last_emit"]
        assert cold["cached_tokens"] == 0 and cold["prefilled_tokens"] == len(ids)
        assert cold["finish"] == "length" and cold["text"]

        warm = w.ask({"cmd": "run", "messages": CONV, "kwargs": {}, "osl": 32, "cold": False})
        assert warm["cached_tokens"] > 0 and warm["output_ids"] == cold["output_ids"]

        turn2 = CONV + [{"role": "assistant", "content": warm["text"]}, {"role": "user", "content": "long more"}]
        p = w.ask({"cmd": "prime", "messages": turn2[:-1], "kwargs": {}})
        assert p["ok"]
        r2 = w.ask({"cmd": "run", "messages": turn2, "kwargs": {}, "osl": 8, "cold": False})
        assert r2["cached_tokens"] > len(ids) // 2
        assert w.ask({"cmd": "nope"})["error"].startswith("unknown cmd")
    finally:
        w.quit()


def test_worker_launches_and_stops_the_server():
    port_srv = Server("--mock", str(DATA / "bench.json"))  # find a free port the simple way, then reuse it
    port = port_srv.port
    port_srv.close()
    w = Worker()
    try:
        r = w.ask({"cmd": "load", "model": "mock", "knobs": {
            "kind": "lokinfer", "url": f"http://127.0.0.1:{port}", "served_model": "mock-gemma4",
            "launch": [str(server_binary()), "--mock", str(DATA / "bench.json"), "--port", str(port)]}})
        assert r["ok"], r
        out = w.ask({"cmd": "run", "messages": CONV, "kwargs": {}, "osl": 4, "cold": True})
        assert out["n_out"] == 4
    finally:
        w.quit()


def test_worker_launch_placeholders_free_port():
    """S4: "{port}" = a free port picked by the worker (its url follows), "{root}" = the repo."""
    rel = server_binary().resolve().relative_to(ROOT)
    w = Worker()
    try:
        r = w.ask({"cmd": "load", "model": "mock", "knobs": {
            "kind": "lokinfer", "served_model": "mock-gemma4",
            "launch": ["{root}/" + str(rel), "--mock", str(DATA / "bench.json"), "--port", "{port}"]}})
        assert r["ok"], r
        out = w.ask({"cmd": "run", "messages": CONV, "kwargs": {}, "osl": 4, "cold": True})
        assert out["n_out"] == 4 and out["output_ids_exact"]
    finally:
        w.quit()


def test_worker_never_sends_a_request_twice(srv):
    """S4: the worker read each stream only up to [DONE]; http.client then sent the next request on the unclosed
    response, raised ResponseNotReady, and the worker's resend made the server run 39 requests for 20."""
    w = Worker()
    try:
        assert w.ask({"cmd": "load", "model": "mock", "knobs": {"kind": "lokinfer", "url": srv.base,
                                                                 "served_model": "mock-gemma4"}})["ok"]
        before = srv.request("GET", "/lk/stats")[1]["completed"]
        runs = [w.ask({"cmd": "run", "messages": CONV, "kwargs": {}, "osl": 4, "cold": True}) for _ in range(10)]
        assert not any(r["resent"] for r in runs)
        assert srv.request("GET", "/lk/stats")[1]["completed"] - before == 10
    finally:
        w.quit()
