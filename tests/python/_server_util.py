"""Helpers for the lokinfer-server tests (docs/impl-notes/lokinfer-server-s2.md): start the binary on a free port,
make plain HTTP requests and read SSE streams with the standard library only (no SDK: the tests are client-neutral)."""
from __future__ import annotations

import atexit
import http.client
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tests" / "data" / "server"


def server_binary() -> Path | None:
    env = os.environ.get("LOKINFER_SERVER_BIN")
    if env:
        return Path(env)
    for d in (os.environ.get("LOKINFER_BUILD_DIR"), ROOT / "build-server", ROOT / "build"):
        if d and (Path(d) / "lokinfer-server").exists():
            return Path(d) / "lokinfer-server"
    return None


class Server:
    """A lokinfer-server process on a free port (stopped by close())."""

    def __init__(self, *args: str):
        binary = server_binary()
        if binary is None:
            raise FileNotFoundError("lokinfer-server is not built (set LOKINFER_SERVER_BIN or LOKINFER_BUILD_DIR)")
        self.proc = subprocess.Popen([str(binary), "--port", "0", *args], stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True)
        atexit.register(self.close)  # a script or test that dies before close() never leaves a server behind
        line = self.proc.stdout.readline()
        if "listening on http://" not in line:
            self.proc.kill()
            raise RuntimeError(f"lokinfer-server did not start: {line!r} {self.proc.stderr.read()}")
        self.port = int(line.split("http://", 1)[1].split()[0].rsplit(":", 1)[1])
        self.base = f"http://127.0.0.1:{self.port}"

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()

    def conn(self, timeout: float = 60) -> http.client.HTTPConnection:
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)

    def request(self, method: str, path: str, body=None, headers=None):
        c = self.conn()
        data = body if isinstance(body, (bytes, str)) or body is None else json.dumps(body)
        c.request(method, path, body=data, headers={"Content-Type": "application/json", **(headers or {})})
        r = c.getresponse()
        raw = r.read()
        c.close()
        return r.status, (json.loads(raw) if raw else None), dict(r.getheaders())

    def chat(self, body: dict):
        return self.request("POST", "/v1/chat/completions", body)

    def stream(self, body: dict, headers=None):
        """A streaming request: (status, list of SSE data payloads as str, headers)."""
        c = self.conn()
        c.request("POST", "/v1/chat/completions", body=json.dumps({**body, "stream": True}),
                  headers={"Content-Type": "application/json", **(headers or {})})
        r = c.getresponse()
        if r.status != 200:
            raw = r.read()
            c.close()
            return r.status, [raw.decode()], dict(r.getheaders())
        events = list(iter_sse(r))
        c.close()
        return r.status, events, dict(r.getheaders())

    def stream_raw(self, body: dict) -> str:
        """A streaming request's whole decoded body (SSE comments included)."""
        c = self.conn()
        c.request("POST", "/v1/chat/completions", body=json.dumps({**body, "stream": True}),
                  headers={"Content-Type": "application/json"})
        raw = c.getresponse().read().decode("utf-8")
        c.close()
        return raw

    def stats(self) -> dict:
        return self.request("GET", "/lk/stats")[1]


def iter_sse(resp):
    """Yields each event's data payload (str); checks the framing (data: lines, blank line between events)."""
    data = []
    while True:
        line = resp.readline()
        if not line:
            break
        line = line.decode("utf-8")
        if line in ("\n", "\r\n"):
            if data:
                yield "\n".join(data)
                data = []
            continue
        if line.startswith(":"):
            continue
        assert line.startswith("data: "), line
        data.append(line[6:].rstrip("\n"))
    if data:
        yield "\n".join(data)


def chunks(events: list[str]) -> list[dict]:
    """The JSON chunks of a stream (everything but [DONE])."""
    return [json.loads(e) for e in events if e != "[DONE]"]


def assemble(events: list[str], reasoning_key: str = "reasoning_content") -> dict:
    """Reassembles a stream the way pi does: content, reasoning, tool calls by index, finish, usage."""
    out = {"content": "", "reasoning": "", "tool_calls": {}, "finish": None, "usage": None, "role": None}
    for ch in chunks(events):
        if ch.get("usage"):
            out["usage"] = ch["usage"]
        for choice in ch.get("choices", []):
            d = choice["delta"]
            if "role" in d:
                out["role"] = d["role"]
            if d.get("content"):
                out["content"] += d["content"]
            if d.get(reasoning_key):
                out["reasoning"] += d[reasoning_key]
            for tc in d.get("tool_calls") or []:
                slot = out["tool_calls"].setdefault(tc["index"], {"id": None, "name": None, "arguments": ""})
                if tc.get("id"):
                    assert slot["id"] is None, "a call id is sent once"
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    assert slot["name"] is None, "a call name is sent once"
                    slot["name"] = fn["name"]
                slot["arguments"] += fn.get("arguments") or ""
            if choice.get("finish_reason"):
                out["finish"] = choice["finish_reason"]
    out["tool_calls"] = [out["tool_calls"][i] for i in sorted(out["tool_calls"])]
    return out


def wait_for(pred, timeout: float = 5.0, step: float = 0.002):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        v = pred()
        if v:
            return v
        time.sleep(step)
    return pred()
