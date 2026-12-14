"""Remote executor client: run compiled models on another device (the iPhone
test host, or a local `lokinfer-serve`). Protocol: include/lokinfer/remote/server.h.

    dev = RemoteDevice.connect("<udid>.coredevice.local")
    mid = dev.load(model)               # CompiledModel or .lkm path; cached by sha256
    outs, times_ns = dev.run(mid, [x, y], iters=10)

Test data crosses the cable once: `dev.put_tensor(x)` stores an input / reference by sha256 (the phone keeps it
across sessions), `dev.run2(mid, [Blob(sha), Generated(...), x], compare=[...])` runs on blobs, on inputs generated
on the device from a seed, and compares outputs on the device (against reference blobs or other outputs).

Device tensors (feature "device_tensors") stay on the device across calls: `kv = dev.alloc_tensor(np.float16, shape)`
(zeroed), `dev.run2(mid, [ids, pos, kv])` binds it in place (no copy, also on the GPU), `dev.read_tensor(kv)` /
`dev.write_tensor(kv, a)` transfer it only when asked, `dev.free_tensor(kv)`. A model's mutable inputs
(lk.MutableType, e.g. a KV cache) must be device tensors: they are written in place, on the device.
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import struct
import tempfile
import time
from pathlib import Path

import numpy as np


def _tunnel_address(host: str) -> str | None:
    """The CoreDevice tunnel address of `<udid>.coredevice.local` (devicectl, ~0.3 s), or None."""
    import json
    import subprocess
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".json") as f:
        try:
            subprocess.run(["xcrun", "devicectl", "device", "info", "details", "--device", host.split(".")[0],
                            "--json-output", f.name], capture_output=True, timeout=60, check=False)
            return json.load(open(f.name))["result"]["connectionProperties"].get("tunnelIPAddress") or None
        except (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired):
            return None


def _resolve(host: str, port: int, limit_s: float = 10.0) -> str:
    """The host's address. A `.coredevice.local` name is asked of CoreDevice first: 2026-12-14, two E2E record
    processes failed EVERY in-process mDNS lookup for 10+ min after a thermal wait (hang past the limit, then
    errors) while other processes resolved the name, and even a good lookup takes 5 s (the tunnel has no A record;
    cf. macOS state-dependent getaddrinfo hangs, Ruby bugs #21790 / #21876). Otherwise getaddrinfo with a time limit:
    it can block forever in mDNS (2026-12-11 03:19: a race process sat 7 min in _mdns_search_ex); a lookup past the
    limit raises socket.gaierror, which connect() retries like any unresolved name."""
    if host.endswith(".coredevice.local"):
        addr = _tunnel_address(host)
        if addr:
            return addr
    import threading
    box: list = []

    def run():
        try:
            box.append(socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)[0][4][0])
        except OSError as e:
            box.append(e)

    th = threading.Thread(target=run, daemon=True)
    th.start()
    th.join(limit_s)
    if not box:
        raise socket.gaierror(f"lookup of {host} took over {limit_s:.0f} s")
    if isinstance(box[0], OSError):
        raise box[0]
    return box[0]

from . import dtypes as _dt

MAGIC = 0x494B4F4C
VERSION = 1
HELLO, HAS_BLOB, PUT_BLOB, LOAD_MODEL, RUN, SHUTDOWN = 1, 2, 3, 4, 5, 6
LOAD_MODEL_SPLIT = 16  # optional: feature "split_models"
BLOBS = 17  # optional: feature "blobs"
FREE_MODEL = 18  # optional: feature "free_model"
PIN_MODEL = 19  # optional: feature "pin_model"
ENTRY = 20  # optional: feature "entries"
CB_TIMES = 21  # optional: feature "cb_times"
GREEDY = 22  # optional: feature "greedy"
GREEDY_TOK = 23  # optional: feature "greedy_tok"
LOAD_PIPELINE = 24  # optional: feature "text_pipeline" (the E2E text pipeline on the device)
GENERATE = 25
FREE_PIPELINE = 26
CANCEL = 27
STT_STREAM = 28
PROFILE, TAKE_PROFILE, GPU_INSPECT = 7, 8, 9  # optional: advertised in HELLO's "features"
MEMORY, RUN2 = 10, 11
ALLOC_TENSOR, WRITE_TENSOR, READ_TENSOR, FREE_TENSOR = 12, 13, 14, 15  # feature "device_tensors"
DEFAULT_PORT = 47800
_HDR = struct.Struct("<IHHIIQ")
# IR DType enum order (include/lokinfer/ir/types.h)
_DTYPES = [_dt.f32, _dt.f16, _dt.bf16, _dt.i8, _dt.u8, _dt.i16, _dt.i32, _dt.i64, _dt.bool_]


class RemoteError(RuntimeError):
    pass


class Blob(str):
    """A RUN2 input / reference given by the sha256 of a tensor blob already on the device (`put_tensor`)."""


class DeviceTensor:
    """A tensor living on the device (`RemoteDevice.alloc_tensor`): a RUN2 input bound in place, kept across calls."""

    def __init__(self, handle: int, dtype, shape):
        self.handle = int(handle)
        self.dtype = np.dtype(dtype)
        self.shape = tuple(int(d) for d in shape)

    @property
    def nbytes(self) -> int:
        return int(np.prod(self.shape, dtype=np.int64)) * self.dtype.itemsize

    def __repr__(self):
        return f"DeviceTensor(#{self.handle}, {self.dtype}{list(self.shape)})"


class Generated:
    """A RUN2 input generated on the device from a seed (nothing crosses the cable): dist "normal" (mean a, std b),
    "uniform" [a, b) or "int" [a, b). `generate()` reproduces it on the Mac."""

    DISTS = {"normal": 0, "uniform": 1, "int": 2}

    def __init__(self, shape, seed: int, dtype=np.float32, dist: str = "normal", a: float = 0.0, b: float = 1.0):
        self.shape = tuple(int(d) for d in shape)
        self.seed = int(seed) & (2**64 - 1)
        self.dtype = np.dtype(dtype)
        self.dist = dist
        self.a, self.b = float(a), float(b)
        if self.dist not in self.DISTS:
            raise ValueError(f"unknown dist {dist!r}")

    def encode(self) -> bytes:
        dt = _DTYPES.index(_dt.from_numpy_dtype(self.dtype))
        return (struct.pack("<II", dt, len(self.shape)) + struct.pack(f"<{len(self.shape)}q", *self.shape)
                + struct.pack("<QIdd", self.seed, self.DISTS[self.dist], self.a, self.b))

    def numpy(self) -> np.ndarray:
        return generate(self.shape, self.seed, self.dtype, self.dist, self.a, self.b)


def _splitmix(z: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def generate(shape, seed: int, dtype=np.float32, dist: str = "normal", a: float = 0.0, b: float = 1.0) -> np.ndarray:
    """The device's RUN2 input generator (src/remote/server.cpp `generateTensor`), in numpy. f32 normals can differ
    from the device's by an ulp where libm's log/cos round differently."""
    n = int(np.prod(shape, dtype=np.int64)) if len(shape) else 1
    i = np.arange(n, dtype=np.uint64)
    golden = np.uint64(0x9E3779B97F4A7C15)
    seed = np.uint64(int(seed) & (2**64 - 1))
    with np.errstate(over="ignore"):
        u1 = (_splitmix(seed + (np.uint64(2) * i + np.uint64(1)) * golden) >> np.uint64(11)).astype(np.float64) * 2.0**-53
        if dist == "normal":
            u2 = (_splitmix(seed + (np.uint64(2) * i + np.uint64(2)) * golden) >> np.uint64(11)).astype(np.float64) * 2.0**-53
            x = a + b * np.sqrt(-2.0 * np.log(1.0 - u1)) * np.cos(6.283185307179586 * u2)
        elif dist == "uniform":
            x = a + (b - a) * u1
        else:
            x = np.floor(a) + np.floor(u1 * (np.floor(b) - np.floor(a)))
    return x.astype(dtype).reshape(shape)


class Stats:
    """On-device comparison of one output (RUN2): mismatches = #|got - ref| > atol + rtol |ref|."""

    def __init__(self, output, count, nonfinite, mismatches, worst, max_abs_err, max_abs_ref, sse, ssr):
        self.output, self.count, self.nonfinite, self.mismatches, self.worst = output, count, nonfinite, mismatches, worst
        self.max_abs_err, self.max_abs_ref, self.sum_sq_err, self.sum_sq_ref = max_abs_err, max_abs_ref, sse, ssr

    @property
    def ok(self) -> bool:
        return self.mismatches == 0 and self.nonfinite == 0

    @property
    def rel_rms(self) -> float:
        return float(np.sqrt(self.sum_sq_err / self.sum_sq_ref)) if self.sum_sq_ref > 0 else float(np.sqrt(self.sum_sq_err))

    @property
    def snr_db(self) -> float:
        return float(10 * np.log10(self.sum_sq_ref / self.sum_sq_err)) if self.sum_sq_err > 0 else float("inf")

    def __repr__(self):
        return (f"Stats(out {self.output}: {self.mismatches}/{self.count} mismatches, nonfinite {self.nonfinite}, "
                f"max err {self.max_abs_err:.3g} (max ref {self.max_abs_ref:.3g}), rel rms {self.rel_rms:.3g}, worst @{self.worst})")


def _encode_tensor(x) -> bytes:
    if isinstance(x, (int, float)):
        raise TypeError("pass scalars as 0-d numpy arrays with the right dtype")
    a = np.asarray(x)
    a = a if a.flags.c_contiguous else a.copy(order="C")  # not ascontiguousarray: it turns 0-d into 1-d
    dt = _dt.from_numpy_dtype(a.dtype)
    head = struct.pack("<II", _DTYPES.index(dt), a.ndim) + struct.pack(f"<{a.ndim}q", *a.shape)
    raw = a.tobytes()
    return head + struct.pack("<Q", len(raw)) + raw


class RemoteDevice:
    def __init__(self, sock: socket.socket):
        # The user took the phone away (see scripts/ios_deploy.sh). Local executors (lokinfer-serve on loopback, the
        # Mac-side protocol tests) stay allowed.
        try:
            local = sock.getpeername()[0] in ("127.0.0.1", "::1", "::ffff:127.0.0.1")
        except OSError:
            local = False
        if os.path.exists("/tmp/lokinfer-phone-disabled") and not local:
            sock.close()
            raise RemoteError("iPhone disabled by the user: " + open("/tmp/lokinfer-phone-disabled").read().strip())
        self._sock = sock
        self._next_id = 1
        self.info = json.loads(self._call(HELLO, b"").decode() or "{}")

    @classmethod
    def connect(cls, host: str, port: int = DEFAULT_PORT, timeout: float = 30.0, retries: int = 20) -> "RemoteDevice":
        last = None
        t0 = time.monotonic()
        poked = 0.0
        attempt = 0
        while True:
            try:
                # The TCP handshake gets its own short timeout: the tunnel can come back under a new address, and
                # a SYN to the dead one otherwise waits the whole `timeout` per attempt (2026-12-08: a 180 s
                # socket wait made one dead LokiHost park a recorded iPhone session for 14 min).
                s = socket.create_connection((_resolve(host, port), port), timeout=min(timeout, 20.0))
                s.settimeout(timeout)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                # Keepalive: a connection whose peer silently vanished (USB link reset: the phone's tunnel comes back
                # under a new address, the old TCP stream is dead) fails in ~25 s instead of waiting out `timeout`
                # (900 s in the tests; 2026-11-29: five link resets in 5 min each parked a phone test for 15 min).
                s.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                for opt, val in (("TCP_KEEPALIVE", 10), ("TCP_KEEPINTVL", 5), ("TCP_KEEPCNT", 3)):
                    if hasattr(socket, opt):
                        s.setsockopt(socket.IPPROTO_TCP, getattr(socket, opt), val)
                dev = cls(s)
                dev._addr = (host, port, timeout)
                return dev
            except OSError as e:  # tunnel not up yet / app starting
                last = e
                attempt += 1
                # The CoreDevice tunnel can drop (thermal event, USB link reset) and take minutes to come back: a name
                # that does not resolve keeps retrying for up to 3 min, poking CoreDevice every 15 s (2026-11-29: a
                # recorded iPhone session died on "nodename nor servname provided" right after thermal "serious").
                # 2026-12-01: an idle tunnel ("connected", not "available (paired)" in devicectl) gave "[Errno 65] No route
                # to host" instead: the same poke brought it back (the host relaunch failed with "Invalid argument" meanwhile).
                import errno as _errno
                dns = isinstance(e, socket.gaierror) or e.errno in (_errno.EHOSTUNREACH, _errno.ENETUNREACH)
                if attempt >= retries and not (dns and time.monotonic() - t0 < 180):
                    break
                if dns and host.endswith(".coredevice.local") and time.monotonic() - poked > 15:
                    poked = time.monotonic()
                    import subprocess
                    subprocess.run(["xcrun", "devicectl", "device", "info", "details", "--device", host.split(".")[0]],
                                   capture_output=True, timeout=60, check=False)
                time.sleep(min(0.25 * attempt, 2.0))
        raise RemoteError(f"cannot connect to {host}:{port}: {last}")

    @property
    def broken(self) -> bool:
        """True after a failed call (the connection can't be reused: reconnect())."""
        return bool(self.__dict__.get("_broken"))

    def reconnect(self, retries: int = 120) -> None:
        """A new connection to the same server, in place (the same object stays valid; `session` is incremented). The
        server freed everything the old connection owned (models, device tensors): ids from before are gone. For a
        LokiHost that crashed, the deploy watchdog relaunches it within seconds; this waits for it (~1 min max)."""
        host, port, timeout = self._addr
        try:
            self._sock.close()
        except OSError:
            pass
        fresh = type(self).connect(host, port, timeout=timeout, retries=retries)
        self._sock, self._next_id, self.info = fresh._sock, fresh._next_id, fresh.info
        self.__dict__.pop("_broken", None)
        self.__dict__.pop("_known_blobs", None)
        self.session = self.__dict__.get("session", 0) + 1

    def state(self) -> dict:
        """Fresh device info (the iPhone host reports live thermal state and Low Power Mode)."""
        self.info = json.loads(self._call(HELLO, b"").decode() or "{}")
        return self.info

    def close(self) -> None:
        self._sock.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- framing
    def _recv(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self._sock.recv(min(n - len(buf), 1 << 20))
            if not chunk:
                raise RemoteError("connection closed")
            buf += chunk
        return bytes(buf)

    def _call(self, mtype: int, payload: bytes) -> bytes:
        if self.__dict__.get("_broken"):
            raise RemoteError(f"connection unusable after an earlier failure: {self._broken}")
        rid = self._next_id
        self._next_id += 1
        try:
            self._sock.sendall(_HDR.pack(MAGIC, VERSION, mtype, rid, 0, len(payload)))
            view = memoryview(payload)
            for o in range(0, len(view), 1 << 30):  # macOS rejects single socket sends of >= 2 GiB (EINVAL)
                self._sock.sendall(view[o:o + (1 << 30)])
            magic, ver, rtype, rrid, flags, n = _HDR.unpack(self._recv(_HDR.size))
            if magic != MAGIC or rrid != rid or rtype != mtype:
                raise RemoteError("protocol desync")
            body = self._recv(n)
            # transfer accounting (tests/conftest.py LOKINFER_TEST_TRAFFIC: bytes per test and message type)
            t = self.__dict__.setdefault("traffic", {})
            c = t.setdefault(mtype, [0, 0, 0])
            c[0] += len(payload) + _HDR.size
            c[1] += n + _HDR.size
            c[2] += 1
        except (OSError, RemoteError) as e:
            # A timeout or error mid-frame leaves the stream at an unknown position: never reuse it (the next
            # call would read this call's late reply).
            self._broken = repr(e)
            raise
        if flags & 1:
            raise RemoteError(body.decode(errors="replace"))
        return body

    # -- API
    def put_blob(self, data, sha: str | None = None) -> str:
        """Stores bytes (bytes or any buffer) on the device under their sha256 (computed unless given) unless already
        there."""
        sha = sha or hashlib.sha256(data).hexdigest()
        if not self._call(HAS_BLOB, sha.encode())[0]:
            self._call(PUT_BLOB, sha.encode() + bytes(data))
        return sha

    def upload_folder(self, folder, progress=None) -> dict:
        """Every file of a text model folder (models/*/export_text.py) on the device's blob store: {relative path: sha}.
        blobs/<sha> files are content-addressed by name (written so by the export); the others are hashed here. Only
        the blobs the device lacks are sent (one query for all)."""
        import mmap
        folder = Path(folder)
        files = {}
        for p in sorted(folder.rglob("*")):
            if p.is_file() and not p.name.startswith("."):
                rel = p.relative_to(folder).as_posix()
                files[rel] = p.name if rel.startswith("blobs/") else hashlib.sha256(p.read_bytes()).hexdigest()
        have = dict(zip(files.values(), self.stored_blobs(list(files.values()))))
        for rel, sha in files.items():
            if have.get(sha):
                continue
            with open(folder / rel, "rb") as f:
                size = os.fstat(f.fileno()).st_size
                data = mmap.mmap(f.fileno(), 0, prot=mmap.PROT_READ) if size else b""
                if progress:
                    progress(rel, size)
                self._call(PUT_BLOB, sha.encode() + bytes(data))
            have[sha] = True
        return files

    def load_pipeline(self, folder, ctx_size: int = 0, pipeline_depth: int = 1, warmup: bool = True,
                      progress=None, settings: dict | None = None) -> tuple[int, float]:
        """A text model folder as a pipeline on the device (feature "text_pipeline") -> (pipeline id, load ms)."""
        files = self.upload_folder(folder, progress)
        req = {"files": files, "ctx_size": ctx_size, "pipeline_depth": pipeline_depth, "warmup": warmup,
               "settings": {k: str(v) for k, v in (settings or {}).items()}}
        body = self._call(LOAD_PIPELINE, json.dumps(req).encode())
        pid, ms = struct.unpack("<Id", body[:12])
        return pid, ms

    def generate(self, pipeline_id: int, *, messages=None, raw_text: str | None = None, prompt_ids=None,
                 kwargs: dict | None = None, max_output_tokens: int = -1, ignore_eos: bool = False,
                 keep_cache: bool = True, reset: bool = False, session: int = 0,
                 add_generation_prompt: bool = True, sampling: dict | None = None, stop=(),
                 top_logprobs: int = 0, audio=(), assistant_prefix: str = "", media_cache: bool = True) -> dict:
        """One request through the whole pipeline on the device; every stamp in the reply is the device's clock.
        audio (feature "text_media"): items (pcm, rate[, channels]) of interleaved float32 PCM, stored as blobs first
        (once per content) so the device runs the whole audio pipeline; assistant_prefix / media_cache as
        lk::text::GenerateRequest."""
        req = {"session": session, "reset": reset, "max_output_tokens": max_output_tokens, "ignore_eos": ignore_eos,
               "keep_cache": keep_cache, "kwargs": kwargs or {}, "add_generation_prompt": add_generation_prompt,
               "sampling": sampling or {}, "stop": list(stop), "top_logprobs": top_logprobs}
        if audio or assistant_prefix or not media_cache:
            if not self.supports("text_media"):
                raise RuntimeError("the device's server predates audio requests (text_media): redeploy it")
            items = []
            for it in audio:
                pcm, rate, ch = (tuple(it) + (1,))[:3]
                buf = np.ascontiguousarray(pcm, dtype=np.float32).tobytes()
                items.append({"blob": self.put_blob(buf), "rate": int(rate), "channels": int(ch)})
            req.update({"audio": items, "assistant_prefix": assistant_prefix, "media_cache": media_cache})
        if prompt_ids is not None:
            req["prompt_ids"] = [int(x) for x in prompt_ids]
        elif raw_text is not None:
            req["raw_text"] = raw_text
        else:
            req["messages"] = messages
        body = self._call(GENERATE, struct.pack("<I", pipeline_id) + json.dumps(req).encode())
        return json.loads(body.decode())

    def stt_stream(self, pipeline_id: int, pcm, rate: int = 16000, channels: int = 1, *, speed: float = 1.0,
                   block_ms: float = 100.0, chunk_s: float = 2.0, unfixed_chunks: int = 2, unfixed_tokens: int = 5,
                   language: str = "English", context: str = "", max_new_tokens: int = 4096,
                   keep_token_ids: bool = False, incremental_mel: bool = True, window_reuse: bool = True) -> dict:
        """S8: one whole real-time stream on the device (feature "stt_stream"; a Qwen3-ASR folder loaded with
        load_pipeline): the PCM is pushed in block_ms blocks at `speed` x real time (0 = unpaced) through
        speech::StreamingTranscriber; the reply lists every update with the device's timings (ms, lag_ms...)."""
        if not self.supports("stt_stream"):
            raise RuntimeError("the device's server predates STT_STREAM: redeploy it")
        blob = self.put_blob(np.ascontiguousarray(pcm, dtype=np.float32).tobytes())
        req = {"blob": blob, "rate": int(rate), "channels": int(channels), "speed": float(speed),
               "block_ms": float(block_ms), "chunk_s": float(chunk_s), "unfixed_chunks": int(unfixed_chunks),
               "unfixed_tokens": int(unfixed_tokens), "language": language, "context": context,
               "max_new_tokens": int(max_new_tokens), "keep_token_ids": keep_token_ids,
               "incremental_mel": incremental_mel, "window_reuse": window_reuse}
        body = self._call(STT_STREAM, struct.pack("<I", pipeline_id) + json.dumps(req).encode())
        return json.loads(body.decode())

    def send_cancel(self) -> None:
        """Stops the GENERATE in progress (call from another thread while generate() waits): no reply of its own,
        the GENERATE reply reports finish "interrupt"."""
        self._sock.sendall(_HDR.pack(MAGIC, VERSION, CANCEL, 0, 0, 0))

    def free_pipeline(self, pipeline_id: int) -> None:
        self._call(FREE_PIPELINE, struct.pack("<I", pipeline_id))

    def load(self, model, gpu_replay: int | None = None, gpu_segments: int = 0, options: dict | None = None) -> int:
        """Uploads (if missing) and loads a CompiledModel or .lkm file. gpu_replay: None (device default), False/True
        (ICB record/replay off/on); gpu_segments: GPU command buffers in flight on the device (0 = unchanged);
        options: runtime settings (docs/runtime.md "Runtime options"; default: a CompiledModel's own options), needs
        the server feature "runtime_options".
        Servers with the "split_models" feature get the graph and each weight as separate blobs: a weight already
        on the device (same bytes, any model) is never sent again."""
        if options is None and not isinstance(model, (str, Path)):
            options = model.options
        self._pending_options = {str(k): str(v) for k, v in (options or {}).items()}
        if self._pending_options and not self.supports("runtime_options"):
            raise RuntimeError("the device's server predates runtime options: redeploy it")
        if isinstance(model, (str, Path)):
            return self._load_path(Path(model), gpu_replay, gpu_segments)
        if self.supports("split_models"):  # split straight from the model: no .lkm written, no copy of the weights
            from . import _lokinfer as _C

            model._drain()
            skeleton, views = _C.lkm_split(model._model, model._externals)
            return self._load_split(memoryview(skeleton), [memoryview(v) for v in views], gpu_replay, gpu_segments)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.lkm"
            model.save(p)
            return self._load_path(p, gpu_replay, gpu_segments)

    def _load_path(self, path: Path, gpu_replay, gpu_segments) -> int:
        if not self.supports("split_models"):
            return self.load_blob(self.put_blob(path.read_bytes()), gpu_replay, gpu_segments)
        import mmap

        from . import _lokinfer as _C

        ranges = _C.lkm_constant_ranges(str(path))
        with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            data_offset = struct.unpack_from("<Q", mm, 24)[0]  # header: magic, version, meta offset/size, data offset
            view = memoryview(mm)
            try:
                return self._load_split(view[:data_offset], [view[off:off + size] for off, size in ranges],
                                        gpu_replay, gpu_segments)
            finally:
                view.release()

    def _load_split(self, skeleton, constants, gpu_replay, gpu_segments) -> int:
        """LOAD_MODEL_SPLIT from a skeleton and the constants' bytes (buffers): uploads only the missing blobs."""
        from concurrent.futures import ThreadPoolExecutor

        # sha256 releases the GIL: 8 threads hash a 3.4 GB model in ~0.2 s (serial: 1.4 s, M2 Max)
        with ThreadPoolExecutor(8) as ex:
            digests = list(ex.map(lambda b: hashlib.sha256(b).hexdigest(), constants))
        have = self.stored_blobs(digests)  # one round trip instead of one HAS_BLOB per constant
        for b, sha, ok in zip(constants, digests, have):
            if not ok:
                self._call(PUT_BLOB, sha.encode() + bytes(b))
        shas = digests
        skeleton = self.put_blob(skeleton)
        payload = skeleton.encode() + struct.pack("<I", len(shas)) + "".join(shas).encode()
        payload += self._load_tail(gpu_replay, gpu_segments)
        return struct.unpack("<I", self._call(LOAD_MODEL_SPLIT, payload))[0]

    def _load_tail(self, gpu_replay, gpu_segments) -> bytes:
        """LOAD_MODEL(_SPLIT) options: [i32 gpu_replay [u32 gpu_segments [u32 n, n x (u16 len, key, u16 len, value)]]]."""
        opts = getattr(self, "_pending_options", None) or {}
        self._pending_options = {}
        if gpu_replay is None and not gpu_segments and not opts:
            return b""
        tail = struct.pack("<i", -1 if gpu_replay is None else int(bool(gpu_replay)))
        if gpu_segments or opts:
            tail += struct.pack("<I", gpu_segments)
        if opts:
            tail += struct.pack("<I", len(opts))
            for k, v in opts.items():
                kb, vb = k.encode(), v.encode()
                tail += struct.pack("<H", len(kb)) + kb + struct.pack("<H", len(vb)) + vb
        return tail

    def load_blob(self, sha: str, gpu_replay: int | None = None, gpu_segments: int = 0) -> int:
        """Loads a model blob already on the device (put_blob) without uploading anything."""
        payload = sha.encode() + self._load_tail(gpu_replay, gpu_segments)
        return struct.unpack("<I", self._call(LOAD_MODEL, payload))[0]

    def has_blob(self, sha: str) -> bool:
        return bool(self._call(HAS_BLOB, sha.encode())[0])

    def run(self, model_id: int, inputs, warmup: int = 0, iters: int = 1):
        payload = struct.pack("<IIII", model_id, warmup, iters, len(inputs)) + b"".join(_encode_tensor(x) for x in inputs)
        body = self._call(RUN, payload)
        outs, off = self._decode_outputs(body, 0)
        (nt,) = struct.unpack_from("<I", body, off)
        return outs, list(struct.unpack_from(f"<{nt}d", body, off + 4))

    def greedy(self, model_id: int, kv: "DeviceTensor", first_token: int, pos: int, max_new: int, width: int,
               eos=()) -> tuple[list[int], float]:
        """A greedy decode loop run on the device (feature "greedy"): from `first_token` (already chosen, at position
        `pos`), steps of the generate model (ids [1], f16 zeros [1, width], pos, kv) with the CPU argmax of its logits,
        until an `eos` token or `max_new` tokens. Returns (tokens incl. the first, loop ms)."""
        if not self.supports("greedy"):
            raise RemoteError("this executor has no 'greedy' feature (update the device's server)")
        payload = struct.pack("<IIqqIII", model_id, kv.handle, int(first_token), int(pos), int(max_new), int(width),
                              len(eos)) + b"".join(struct.pack("<q", int(e)) for e in eos)
        body = self._call(GREEDY, payload)
        (n,) = struct.unpack_from("<I", body, 0)
        toks = list(struct.unpack_from(f"<{n}q", body, 4))
        (ns,) = struct.unpack_from("<d", body, 4 + 8 * n)
        return toks, ns * 1e-6

    def greedy_tok(self, model_id: int, kv: "DeviceTensor", first_token: int, pos: int, max_new: int, depth: int = 0,
                   eos=()) -> tuple[list[int], float]:
        """The device-side decode loop of a token-in / token-out graph (ids i64[1], pos i64[1], kv -> i64[1]; feature
        "greedy_tok"): depth 0 waits for every step, depth 1 queues one step before reading the previous token.
        Returns (tokens incl. the first, loop ms to the last token read)."""
        if not self.supports("greedy_tok"):
            raise RemoteError("this executor has no 'greedy_tok' feature (update the device's server)")
        payload = struct.pack("<IIqqIII", model_id, kv.handle, int(first_token), int(pos), int(max_new), int(depth),
                              len(eos)) + b"".join(struct.pack("<q", int(e)) for e in eos)
        body = self._call(GREEDY_TOK, payload)
        (n,) = struct.unpack_from("<I", body, 0)
        toks = list(struct.unpack_from(f"<{n}q", body, 4))
        (ns,) = struct.unpack_from("<d", body, 4 + 8 * n)
        return toks, ns * 1e-6

    # -- content-addressed test data + RUN2 (feature "run2")
    def put_tensor(self, x) -> Blob:
        """Stores one tensor on the device by its content hash (uploaded only if the device doesn't have it; the
        phone keeps blobs across sessions and reinstalls). Returns the handle for run2 inputs / references."""
        data = _encode_tensor(x)
        sha = hashlib.sha256(data).hexdigest()
        known = self.__dict__.setdefault("_known_blobs", set())
        if sha not in known:
            if not self._call(HAS_BLOB, sha.encode())[0]:
                self._call(PUT_BLOB, sha.encode() + data)
            known.add(sha)
        return Blob(sha)

    def run2(self, model_id: int, inputs, compare=(), return_outputs: bool = True, warmup: int = 0, iters: int = 1):
        """inputs: arrays (sent inline), `Blob`s (put_tensor), `Generated` specs or `DeviceTensor`s (bound in place;
        mutable inputs must be these, and every warmup / timed iteration writes them). compare: (output, ref, rtol,
        atol) with ref a `Blob` or an int (another output of the same call). Returns (outputs or [], [Stats],
        times_ns)."""
        parts = [struct.pack("<IIIII", model_id, warmup, iters, 1 if return_outputs else 0, len(inputs))]
        for x in inputs:
            if isinstance(x, DeviceTensor):
                parts.append(struct.pack("<BI", 3, x.handle))
            elif isinstance(x, Blob):
                parts.append(b"\x01" + x.encode())
            elif isinstance(x, Generated):
                parts.append(b"\x02" + x.encode())
            else:
                parts.append(b"\x00" + _encode_tensor(x))
        parts.append(struct.pack("<I", len(compare)))
        for out, ref, rtol, atol in compare:
            if isinstance(ref, Blob):
                parts.append(struct.pack("<IB", out, 1) + ref.encode() + struct.pack("<dd", rtol, atol))
            else:
                parts.append(struct.pack("<IBIdd", out, 3, int(ref), rtol, atol))
        body = self._call(RUN2, b"".join(parts))
        outs, off = self._decode_outputs(body, 0)
        (nc,) = struct.unpack_from("<I", body, off)
        off += 4
        stats = []
        for _ in range(nc):
            v = struct.unpack_from("<IQQQqdddd", body, off)
            off += struct.calcsize("<IQQQqdddd")
            stats.append(Stats(*v))
        (nt,) = struct.unpack_from("<I", body, off)
        return outs, stats, list(struct.unpack_from(f"<{nt}d", body, off + 4))

    # -- device tensors (feature "device_tensors")
    def alloc_tensor(self, dtype, shape) -> DeviceTensor:
        """A zeroed tensor on the device (server-owned, kept until free_tensor; <= 4 GiB of them in all)."""
        dt = np.dtype(dtype)
        shape = tuple(int(d) for d in shape)
        payload = struct.pack("<II", _DTYPES.index(_dt.from_numpy_dtype(dt)), len(shape)) + struct.pack(f"<{len(shape)}q", *shape)
        (h,) = struct.unpack("<I", self._call(ALLOC_TENSOR, payload))
        return DeviceTensor(h, dt, shape)

    def write_tensor(self, t: DeviceTensor, x) -> None:
        """Copies `x` (same dtype and shape) into the device tensor."""
        a = np.asarray(x)
        if a.dtype != t.dtype or a.shape != t.shape:
            raise ValueError(f"write_tensor: {a.dtype}{list(a.shape)} into {t!r}")
        self._call(WRITE_TENSOR, struct.pack("<I", t.handle) + _encode_tensor(a))

    def read_tensor(self, t: DeviceTensor) -> np.ndarray:
        """The device tensor's current contents."""
        body = self._call(READ_TENSOR, struct.pack("<I", t.handle))
        outs, _ = self._decode_outputs(struct.pack("<I", 1) + body, 0)
        return outs[0]

    def free_tensor(self, t: DeviceTensor) -> None:
        self._call(FREE_TENSOR, struct.pack("<I", t.handle))

    def entry(self, model_id: int, name: str) -> int:
        """The id of a loaded multi-entry model's extra entry point (lk.compile_multi), usable like a model id with run
        / run2 / set_profile / free_model; it keeps the model alive (feature "entries")."""
        if not self.supports("entries"):
            raise RemoteError("this executor has no 'entries' feature (update the device's server)")
        nb = name.encode()
        (eid,) = struct.unpack("<I", self._call(ENTRY, struct.pack("<IH", model_id, len(nb)) + nb))
        return eid

    def cb_times(self, start: bool):
        """Command-buffer timing of the timed RUN / RUN2 iterations (feature "cb_times"): start=True begins recording;
        start=False stops and returns {"windows", "cbs", "counts"} (prof-lokinfer overhead on the device)."""
        if not self.supports("cb_times"):
            raise RemoteError("this executor has no 'cb_times' feature (update the device's server)")
        r = self._call(CB_TIMES, struct.pack("<B", 1 if start else 0))
        return None if start else json.loads(r.decode())

    def free_model(self, model_id: int) -> None:
        """Frees a loaded model (and its memory) now instead of at disconnect (feature "free_model")."""
        self._call(FREE_MODEL, struct.pack("<I", model_id))

    def blobs(self) -> dict:
        """The device's blob store: {"count", "bytes"} (feature "blobs")."""
        return json.loads(self._call(BLOBS, struct.pack("<BI", 0, 0)).decode())

    def clear_blobs(self, keep=()) -> dict:
        """Removes every stored blob (weights, models, test tensors) except the sha256 hex digests in `keep`; returns
        {"count", "bytes"} left and {"removed", "removed_bytes"}. Models loaded in this session keep running (their
        mmaps outlive the files); the next upload of a removed blob sends it again."""
        keep = [str(k) for k in keep]
        assert all(len(k) == 64 for k in keep), "keep: sha256 hex digests"
        return json.loads(self._call(BLOBS, struct.pack("<BI", 1, len(keep)) + "".join(keep).encode()).decode())

    def stored_blobs(self, shas) -> list[bool]:
        """Which of these blobs the device has, in one round trip (feature "blobs_query"; else one HAS_BLOB each)."""
        shas = [str(k) for k in shas]
        if not self.supports("blobs_query"):
            return [self.has_blob(s) for s in shas]
        body = self._call(BLOBS, struct.pack("<BI", 3, len(shas)) + "".join(shas).encode()) if shas else b""
        return [b == 1 for b in body]

    def remove_blobs(self, shas) -> dict:
        """Removes the listed blobs (sha256 hex digests; unknown ones are ignored); same result as clear_blobs."""
        shas = [str(k) for k in shas]
        assert all(len(k) == 64 for k in shas), "sha256 hex digests"
        return json.loads(self._call(BLOBS, struct.pack("<BI", 2, len(shas)) + "".join(shas).encode()).decode())

    def memory(self) -> dict:
        """Process memory of the device's executor (bytes): phys_footprint[_peak], resident[_peak], gpu_allocated; and the
        live device tensors (device_tensors, device_tensor_bytes). Feature "memory_pressure" adds: available (iOS: bytes
        left before the app's jetsam limit; -1 on macOS), pressure ("normal" / "warn" / "critical": the system level),
        pressure_events (warn / critical notifications so far), pageins (the process's page-ins so far: diff it around
        a timed region; mapped weights re-read from flash show up here), weights / weights_resident / weights_locked
        (the loaded models' mapped constants), system_free / _file_backed / _compressor / _wired."""
        return json.loads(self._call(MEMORY, b"").decode())

    def pin_model(self, model_id: int, mode: str = "lock") -> dict:
        """Keeps a loaded model's memory-mapped weights in RAM (feature "pin_model"): mode "lock" (mlock: wired, iOS
        cannot evict them, but they count in phys_footprint, against the app's limit), "gpu" (no-copy Metal buffers in
        the GPU residency set: wired by Metal, not in phys_footprint), "willneed" (madvise read-ahead only) or
        "unlock" (drops lock / gpu). Returns {bytes, resident, locked, error} (all or nothing: on failure locked = 0
        and error says why)."""
        m = {"unlock": 0, "willneed": 1, "lock": 2, "gpu": 3}[mode]
        return json.loads(self._call(PIN_MODEL, struct.pack("<II", model_id, m)).decode())

    def memory_check(self) -> tuple[bool, str]:
        """(ok, why): False when the device reports memory pressure (system level warn / critical) — timings taken
        then can include weights re-read from flash (docs/todo.md "fc-thrashing"). Servers without the
        "memory_pressure" feature: always ok."""
        if not self.supports("memory_pressure"):
            return True, "no memory_pressure feature"
        m = self.memory()
        gb = 1 << 30
        why = (f"pressure {m['pressure']}, available {m['available'] / gb:.2f} GB, system free "
               f"{m.get('system_free', 0) / gb:.2f} GB, weights resident {m['weights_resident'] / gb:.2f} / "
               f"{m['weights'] / gb:.2f} GB")
        return m["pressure"] == "normal", why

    @staticmethod
    def _decode_outputs(body: bytes, off: int):
        def take(fmt):
            nonlocal off
            v = struct.unpack_from(fmt, body, off)
            off += struct.calcsize(fmt)
            return v

        (n,) = take("<I")
        outs = []
        for _ in range(n):
            dt_idx, ndim = take("<II")
            shape = take(f"<{ndim}q")
            (nbytes,) = take("<Q")
            dt = _DTYPES[dt_idx]
            outs.append(np.frombuffer(body, dtype=dt.np, count=nbytes // dt.itemsize, offset=off).reshape(shape).copy())
            off += nbytes
        return outs, off

    # -- profiling (docs/profiling.md); needs a server advertising the "profile" / "gpu_inspect" features
    def supports(self, feature: str) -> bool:
        return feature in self.info.get("features", [])

    def set_profile(self, model_id: int, level: int = 1, gpu_serialize: bool = False) -> None:
        """Executable::setProfile on the device: level 1 records every following RUN iteration."""
        self._call(PROFILE, struct.pack("<III", model_id, level, 1 if gpu_serialize else 0))

    def take_profile(self, model_id: int) -> dict:
        """The calls recorded since the last take (Executable::takeProfileJson), parsed."""
        return json.loads(self._call(TAKE_PROFILE, struct.pack("<I", model_id)).decode())

    def gpu_inspect(self, functions=(), archive: bool = False) -> tuple[dict, bytes]:
        """Device info + pipeline statistics of the device's metallib functions; with archive=True also the
        serialized binary archive (native GPU code) of those functions."""
        body = self._call(GPU_INSPECT, bytes([1 if archive else 0]) + "\n".join(functions).encode())
        (n,) = struct.unpack_from("<Q", body, 0)
        return json.loads(body[8:8 + n].decode()), body[8 + n:]

    def shutdown(self) -> None:
        self._call(SHUTDOWN, b"")
