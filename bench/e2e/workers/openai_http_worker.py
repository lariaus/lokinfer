"""Generic OpenAI-compatible HTTP E2E worker (bench/e2e/README.md protocol; docs/impl-notes/lokinfer-serve-research.md
7.4, docs/impl-notes/lokinfer-server-s3.md). One worker drives any chat-completions server, so lokinfer-server,
llama-server and mlx_lm.server are three configurations of the same client and the same scenarios compare servers
*through HTTP* (a separate "server" results section, never mixed with the in-process engine rows).

Knobs (`load`): {"kind": "lokinfer" | "llama" | "mlx", "url": "http://127.0.0.1:PORT", "served_model": NAME,
"launch": [argv...] (optional: the worker starts the server, waits for it, and stops it at quit; "{port}" = a free
port the worker picks (and the url then points at), "{root}" = the repo, "{baselines}" = lk-config baselines_dir,
"~/" = home), "ready_s": 120, "eos_bias": [ids] (mlx: ignore_eos as a logit_bias of -1e9 on these ids)}.
Python stdlib only (it runs under any interpreter: it never imports lokinfer or an engine).

Per request:
- one kept-alive connection (as pi / undici); `t_submit` right before the request bytes are written (render + tokenize
  happen inside the server, inside TTFT); `t_first_emit` / `t_last_emit` when a chunk with non-empty content or
  reasoning text has been read; greedy (temperature 0), `max_tokens` = osl, `ignore_eos` true (llama-server and
  lokinfer-server honor it; mlx_lm.server does not: knob `eos_bias` makes the stop ids unreachable instead);
- cold: `cache_prompt: false` (lokinfer-server, llama-server: no prefix reuse for this request); mlx_lm.server has no
  per-request switch (its prompt cache stays; `cold_supported` false in the reply);
- `cached_tokens`: the server's own report (`usage.prompt_tokens_details.cached_tokens`, else llama.cpp `timings.cache_n`);
- `output_ids`: lokinfer-server's `lk_return_ids` extension (exact); llama-server: `/tokenize` of the text
  (`output_ids_exact` false); mlx: null;
- `ids`: lokinfer-server `POST /lk/ids`; llama-server `/apply-template` + `/tokenize`; mlx: null (not exposed; run.py
  skips the identical-ids gate for it: mlx_lm.server renders with the same HF template as the in-process mlx engine).
"""
import http.client
import json
import os
import subprocess
import sys
import time
from urllib.parse import urlparse

# The protocol owns the original stdout; anything else written to fd 1 goes to stderr.
PROTO = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)


def now_ns() -> int:
    return time.clock_gettime_ns(time.CLOCK_UPTIME_RAW)


def log(*a):
    print("[openai_http_worker]", *a, file=sys.stderr, flush=True)


def expand_launch(argv: list) -> list:
    """Launch argv placeholders: {root}, {baselines}, ~/, {port} (a free port, returned as a trailing __port=N)."""
    from pathlib import Path
    import socket
    root = Path(__file__).resolve().parents[3]
    out, port = [], None
    for x in argv:
        x = str(x)
        if "{baselines}" in x:  # as bench/e2e/workers/llamacpp/build.sh: $LOKINFER_BASELINES, else lk-config
            b = os.environ.get("LOKINFER_BASELINES") or subprocess.run(
                [str(root / "scripts" / "lk-config"), "baselines_dir"], capture_output=True, text=True).stdout.strip()
            if not b:
                raise RuntimeError("{baselines}: set LOKINFER_BASELINES (lk-config has no baselines_dir here)")
            x = x.replace("{baselines}", b)
        if "{port}" in x:
            if port is None:
                with socket.socket() as sk:
                    sk.bind(("127.0.0.1", 0))
                    port = sk.getsockname()[1]
            x = x.replace("{port}", str(port))
        x = x.replace("{root}", str(root))
        out.append(os.path.expanduser(x))
    return out + ([f"__port={port}"] if port is not None else [])


class Engine:
    def __init__(self):
        self.kind = "lokinfer"
        self.host, self.port = "127.0.0.1", 8080
        self.served_model = "model"
        self.proc = None
        self.conn = None
        self.eos_bias = []

    # ---- HTTP helpers
    def _connect(self) -> http.client.HTTPConnection:
        # A kept-alive connection the server closed while idle (cpp-httplib's keep-alive timeout; the paired runner
        # leaves it idle while other engines run) reads as EOF: reconnect before the request is stamped.
        if self.conn is not None and self.conn.sock is not None:
            import select
            if select.select([self.conn.sock], [], [], 0)[0]:
                self.conn.close()
                self.conn = None
        if self.conn is None:
            self.conn = http.client.HTTPConnection(self.host, self.port, timeout=600)
            self.conn.connect()
            import socket
            self.conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return self.conn

    def _json(self, method: str, path: str, body=None) -> dict:
        c = http.client.HTTPConnection(self.host, self.port, timeout=600)
        c.request(method, path, body=None if body is None else json.dumps(body),
                  headers={"Content-Type": "application/json"})
        r = c.getresponse()
        raw = r.read()
        c.close()
        if r.status != 200:
            raise RuntimeError(f"{method} {path}: HTTP {r.status}: {raw[:300]!r}")
        return json.loads(raw) if raw else {}

    def _body(self, messages, kwargs, **extra) -> dict:
        kwargs = dict(kwargs or {})
        body = {"model": self.served_model, "messages": messages, **extra}
        tools = kwargs.pop("tools", None)
        if tools:
            body["tools"] = tools
        if kwargs:
            body["chat_template_kwargs"] = kwargs
        return body

    # ---- protocol
    def load(self, model_id: str, knobs: dict) -> dict:
        self.kind = knobs.get("kind", "lokinfer")
        u = urlparse(knobs.get("url") or os.environ.get("LOKINFER_HTTP_URL", "http://127.0.0.1:8080"))
        self.host, self.port = u.hostname, u.port or 80
        self.served_model = knobs.get("served_model", model_id)
        self.eos_bias = [int(x) for x in knobs.get("eos_bias", [])]
        t0 = time.perf_counter()
        if knobs.get("launch"):
            argv = expand_launch(knobs["launch"])
            if any("{port}" in x for x in knobs["launch"]):
                self.port = int(next(x for x in argv if x.startswith("__port=")).split("=", 1)[1])
                argv = [x for x in argv if not x.startswith("__port=")]
            log("launch:", " ".join(argv))
            self.proc = subprocess.Popen(argv, stdout=sys.stderr, stderr=sys.stderr)
            import atexit
            atexit.register(self.quit)  # the launched server never outlives the worker
            deadline = time.time() + float(knobs.get("ready_s", 120))
            while True:
                try:
                    self._json("GET", "/v1/models")
                    break
                except Exception:  # noqa: BLE001
                    if time.time() > deadline or self.proc.poll() is not None:
                        raise RuntimeError("the server did not become ready")
                    time.sleep(0.2)
        version = ""
        try:
            if self.kind == "llama":
                version = self._json("GET", "/props").get("build_info", "")
            else:
                version = ",".join(m.get("id", "") for m in self._json("GET", "/v1/models").get("data", []))
        except Exception as ex:  # noqa: BLE001
            log("version:", ex)
        return {"ok": True, "engine": f"http-{self.kind}", "version": version,
                "load_ms": (time.perf_counter() - t0) * 1e3, "knobs": knobs}

    def ids(self, messages, kwargs, add_generation_prompt=True) -> list:
        if self.kind == "lokinfer":
            return self._json("POST", "/lk/ids", self._body(messages, kwargs))["ids"]
        if self.kind == "llama":
            body = self._body(messages, kwargs)
            body["add_generation_prompt"] = add_generation_prompt
            prompt = self._json("POST", "/apply-template", body)["prompt"]
            # llama-server tokenizes a rendered chat prompt with add_special (the model's BOS) and parse_special
            return self._json("POST", "/tokenize", {"content": prompt, "add_special": True,
                                                     "parse_special": True})["tokens"]
        return None  # mlx_lm.server: no tokenize route

    def generate(self, messages, kwargs, osl: int, cold: bool) -> dict:
        body = self._body(messages, kwargs, stream=True, stream_options={"include_usage": True}, temperature=0,
                          max_tokens=osl, ignore_eos=True)
        if cold and self.kind in ("lokinfer", "llama"):
            body["cache_prompt"] = False
        if self.kind == "lokinfer":
            body["lk_return_ids"] = True
        if self.eos_bias:
            body["logit_bias"] = {str(i): -1e9 for i in self.eos_bias}
        data = json.dumps(body).encode()
        c = self._connect()
        resent = False
        t_submit = now_ns()
        try:
            c.request("POST", "/v1/chat/completions", body=data, headers={"Content-Type": "application/json"})
            r = c.getresponse()
        except (http.client.HTTPException, OSError):  # the server closed the kept-alive connection: reconnect once
            log("request failed on a kept-alive connection: resent (the run is flagged 'resent')")
            resent = True
            self.conn = None
            c = self._connect()
            t_submit = now_ns()
            c.request("POST", "/v1/chat/completions", body=data, headers={"Content-Type": "application/json"})
            r = c.getresponse()
        if r.status != 200:
            raise RuntimeError(f"HTTP {r.status}: {r.read()[:300]!r}")
        t_first = t_last = None
        parts, usage, timings, out_ids, finish = [], None, None, None, None
        rparts: list = []  # reasoning deltas (a multi-turn replay sends them back as reasoning_content)
        while True:
            line = r.readline()
            if not line:
                break
            t = now_ns()
            line = line.decode("utf-8").rstrip("\r\n")
            if line.startswith(": lk_output_ids "):
                out_ids = [int(x) for x in line[len(": lk_output_ids "):].split(",") if x]
                continue
            if not line.startswith("data: "):
                continue
            if line == "data: [DONE]":
                break
            ch = json.loads(line[6:])
            if ch.get("usage"):
                usage = ch["usage"]
            if ch.get("timings"):
                timings = ch["timings"]
            for choice in ch.get("choices") or []:
                d = choice.get("delta") or {}
                text = (d.get("content") or "") + (d.get("reasoning_content") or d.get("reasoning") or "")
                if text:
                    t_first = t_first or t
                    t_last = t
                    parts.append(d.get("content") or "")
                    rparts.append(d.get("reasoning_content") or d.get("reasoning") or "")
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
        # drain the rest of the body (the chunked terminator after [DONE]) so the response is closed: http.client
        # sends the next request on an unclosed response but its getresponse() then raises ResponseNotReady, and the
        # resend below ran that request twice on the server (S4: llama-server and lokinfer-server TTFTs +0.2-5 s
        # behind the duplicate generation)
        r.read()
        if r.getheader("Connection", "").lower() == "close" or r.version == 10:
            c.close()
            self.conn = None
        text = "".join(parts)
        cached = None
        if usage and (usage.get("prompt_tokens_details") or {}).get("cached_tokens") is not None:
            cached = usage["prompt_tokens_details"]["cached_tokens"]
        elif timings and "cache_n" in timings:
            cached = timings["cache_n"]
        exact = out_ids is not None
        if out_ids is None and self.kind == "llama" and text:
            out_ids = self._json("POST", "/tokenize", {"content": text, "add_special": False})["tokens"]
        n_out = (usage or {}).get("completion_tokens")
        prompt_tokens = (usage or {}).get("prompt_tokens")
        return {"t_submit": t_submit, "t_first_emit": t_first, "t_last_emit": t_last,
                "n_out": n_out if n_out is not None else len(out_ids or []), "output_ids": out_ids,
                "output_ids_exact": exact, "cached_tokens": cached,
                "prefilled_tokens": None if prompt_tokens is None or cached is None else prompt_tokens - cached,
                "text": text, "reasoning": "".join(rparts), "prompt_tokens": prompt_tokens, "finish": finish,
                "cold_supported": self.kind != "mlx", "server_timings": timings, "resent": resent}

    def quit(self):
        if self.conn is not None:
            self.conn.close()
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def main():
    e = Engine()
    for line in sys.stdin:
        q = json.loads(line)
        try:
            cmd = q["cmd"]
            if cmd == "quit":
                break
            if cmd == "load":
                out = e.load(q["model"], q.get("knobs", {}))
            elif cmd == "ids":
                out = {"ids": e.ids(q["messages"], q.get("kwargs", {}), q.get("add_generation_prompt", True))}
            elif cmd == "prime":
                res = e.generate(q["messages"], q.get("kwargs", {}), 1, cold=False)
                out = {"ok": True, "cached_tokens": res["cached_tokens"]}
            elif cmd == "run":
                out = e.generate(q["messages"], q.get("kwargs", {}), int(q["osl"]), cold=q.get("cold", True))
            else:
                out = {"error": f"unknown cmd {cmd}"}
        except Exception as ex:  # noqa: BLE001
            out = {"error": f"{type(ex).__name__}: {ex}"}
        PROTO.write(json.dumps(out) + "\n")
        PROTO.flush()
    e.quit()


if __name__ == "__main__":
    main()
