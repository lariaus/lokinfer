"""prof-lokinfer's Python engine (docs/prof-lokinfer.md "The split"): everything that executes lokinfer or
PyTorch, driven by the Rust tool over JSON lines. One request per stdin line {"id", "cmd", ...}; one reply per request
on the real stdout {"id", "ok": true, ...} or {"id", "ok": false, "error"}, preceded by any {"log": line} messages
for the user (printed by the Rust side on its stdout). Everything else the process prints (lokinfer, numpy) goes to
stderr, so stdout carries JSON messages only.

The engine is a thin executor: it reuses the Python tool's own functions (collect, overhead, tune runners, targets,
torch_prof) so both tools measure the same way; the Rust side owns policy, analysis and every output file it can.

    python -m lokinfer.prof.engine            (the Rust tool starts it; `hello` checks it)
"""
from __future__ import annotations

import base64
import json
import os
import sys
import time
import traceback
from pathlib import Path

_OUT = None  # the real stdout (replies only)


def _log(msg: str) -> None:
    """A line for the user: the Rust side prints it on its stdout (where the Python tool prints it)."""
    if _OUT is None:
        print(msg, file=sys.stderr, flush=True)
    else:
        _OUT.write(json.dumps({"log": str(msg)}) + "\n")
        _OUT.flush()


def _jsonable(x):
    import numpy as np

    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, bytes):
        return base64.b64encode(x).decode()
    return x


def _host(target_kind: str):
    from . import targets as _targets

    _targets.HOST = target_kind


def _scratch_table(raw: dict) -> dict:
    from .analysis import _scratch_results

    names = {o[1] for o in raw.get("ops", [])}
    return {n: k for n in sorted(names) if (k := _scratch_results(n))}


def _remote_inputs_held(dev, inputs, model=None):
    """Big inputs (>= 1 MiB: KV caches) and the model's mutable inputs (lk.MutableType, any size: the phone rejects
    them as arrays; 2026-12-11) as device tensors bound in place, as collect.profile_lokinfer does."""
    import numpy as np

    from ..types import BufferType

    tys = list(getattr(model, "input_types", None) or [])
    held = []
    if dev.supports("run2") and dev.supports("device_tensors"):
        for i, a in enumerate(inputs):
            mut = i < len(tys) and isinstance(tys[i], BufferType)
            if isinstance(a, np.ndarray) and (a.nbytes >= (1 << 20) or mut):
                t = dev.alloc_tensor(a.dtype, a.shape)
                held.append(t)
                if a.any():
                    dev.write_tensor(t, a)
                inputs[i] = t
    return held


class Engine:
    def __init__(self):
        self.runners = {}  # tune runner id -> (runner, {handle id -> handle})
        self.next_id = 1
        self.drives = {}  # trace drive id -> (stop event, thread, dev)
        self.inspect_dev = None  # the phone connection of gpu_inspect

    def close(self):
        for runner, _ in self.runners.values():
            try:
                runner.close()
            except Exception:  # noqa: BLE001 (best effort at exit)
                pass
        for stop, th, dev in self.drives.values():
            stop.set()
            th.join(timeout=60)
            dev.close()
        if self.inspect_dev is not None:
            self.inspect_dev.close()

    # ---------------------------------------------------------------------------------------------- basics
    def hello(self, r):
        import platform

        from .targets import ROOT

        try:
            from lokinfer import _lokinfer  # noqa: F401
            lk = "ok"
        except Exception as e:  # noqa: BLE001
            lk = f"unavailable: {e}"
        return {"python": platform.python_version(), "lokinfer": lk, "root": str(ROOT), "pid": os.getpid()}

    def mac_state(self, r):
        from .collect import host_info, mac_state

        return {"machine_state": mac_state(), "host": host_info()}

    def scratch(self, r):
        from .analysis import _scratch_results

        return {"scratch": {n: _scratch_results(n) for n in r.get("names", [])}}

    # ------------------------------------------------------------------------------------- profile (run)
    def profile(self, r):
        """collect.profile_lokinfer's measurement half. The Rust side made run_dir; this writes raw_profile.json and
        the IR files there and returns everything build_run needs."""
        import statistics

        from .. import localconfig
        from .collect import DEVICES, _iphone_host, host_info, ir_passes, mac_state, timed, write_ir
        from .targets import target_for

        device = r["device"]
        target_kind, backend, dev_label = DEVICES[device]
        iters, runs = int(r.get("iters", 5)), int(r.get("runs", 10))
        min_time, warm_time = float(r.get("min_time", 2.0)), float(r.get("warm_time", 1.0))
        serialize, dispatch_times = bool(r.get("serialize")), bool(r.get("dispatch_times"))
        tgt = target_for(r["model"], r.get("inputs"))
        case = r.get("case") or tgt.default_case
        _log(f"[prof-lokinfer] {tgt.title} case={case} on {dev_label}: building the {backend.upper()} graph ...")
        t0 = time.time()
        _host(target_kind)
        model = tgt.build(backend)
        build_s = time.time() - t0
        if backend == "gpu" and not model.uses_gpu and not tgt.notes.get("lkm"):
            _log("  note: this model has no GPU kernels for this build")
        settings = {"iters": iters, "runs": runs, "min_time_s": min_time, "warm_time_s": warm_time,
                    "gpu_serialize": serialize, "build_s": round(build_s, 2)}
        settings["runtime_options"] = getattr(model, "options", {})
        if target_kind == "mac":
            args = tgt.inputs(case)
            call = lambda: model(*args)  # noqa: E731
            _log("  timing (dashboard protocol: warm-up >= 1 s, >= 2 s measured) ...")
            t_w0 = time.time() + warm_time  # the measured part follows >= warm_time s of warm-up (power windows)
            e2e = timed(call, warm_time, 3, runs, min_time)
            windows = [["timed", t_w0, time.time()]]
            exe = model._exe
            exe.take_profile()
            exe.set_profile(2 if dispatch_times else 1, serialize)
            for _ in range(iters):
                call()
            exe.set_profile(0)
            raw = json.loads(exe.take_profile())
            state = mac_state()
            dev_info = {"device": dev_label, **host_info()}
        else:
            from lokinfer.remote import RemoteDevice

            udid = r.get("udid") or localconfig.require("iphone_udid")
            _log(f"  connecting to LokiHost on {_iphone_host(udid)} ...")
            dev = RemoteDevice.connect(_iphone_host(udid), retries=8)
            try:
                if not dev.supports("profile"):
                    raise SystemExit("the LokiHost on the phone predates profiling: redeploy it (scripts/ios_deploy.sh)")
                state0 = dev.state()
                mid = dev.load(model)
                inputs = tgt.remote_inputs(case)
                held = _remote_inputs_held(dev, inputs, model)
                if dev.supports("run2") and dev.supports("device_tensors"):
                    def rcall(warmup, n):
                        return [x * 1e-6 for x in dev.run2(mid, inputs, return_outputs=False, warmup=warmup,
                                                             iters=n)[2]]
                else:
                    def rcall(warmup, n):
                        return [x / 1e6 for x in dev.run(mid, inputs, warmup=warmup, iters=n)[1]]
                t = rcall(1, 3)
                est = max(statistics.median(t), 0.01)
                warm = int(min(5000, max(3, warm_time * 1e3 / est)))
                n = int(min(5000, max(runs, min_time * 1e3 / est)))
                _log(f"  timing on the phone: {warm} warm-up + {n} measured calls"
                     + (f" ({len(held)} inputs held on the device)" if held else "") + " ...")
                t_w0 = time.time()
                e2e = rcall(warm, n)
                windows = [["timed", t_w0, time.time()]]
                dev.set_profile(mid, 2 if dispatch_times else 1, serialize)
                rcall(0, iters)
                dev.set_profile(mid, 0)
                for t_ in held:
                    dev.free_tensor(t_)
                raw = dev.take_profile(mid)
                state1 = dev.state()
                state = {"start": {k: state0.get(k) for k in ("thermal", "low_power_mode")},
                         "end": {k: state1.get(k) for k in ("thermal", "low_power_mode")},
                         "low_power_mode": state1.get("low_power_mode"), "thermal": state1.get("thermal")}
                dev_info = {"device": dev_label, **{k: v for k, v in state1.items() if k != "features"}}
            finally:
                dev.close()
        from .collect import new_run_dir

        run_dir = new_run_dir("lokinfer", tgt.name, device, case, Path(r["out_base"]) if r.get("out_base") else None)
        (run_dir / "raw_profile.json").write_text(json.dumps(raw))
        passes = None
        if r.get("with_ir", True):
            passes = [{"name": p["name"], "file": p["file"]} for p in write_ir(run_dir, ir_passes(model))]
        return {"title": tgt.title, "model_key": tgt.name, "case": case, "device_label": dev_label,
                "target": target_kind, "backend": backend, "machine_state": state, "host": dev_info,
                "settings": settings, "e2e_ms": e2e, "run_dir": str(run_dir.resolve()), "ir_passes": passes,
                "windows": windows,
                "scratch": _scratch_table(raw)}

    def target_info(self, r):
        """Title / name / default case of a target without building it (run directory naming)."""
        from .targets import target_for

        tgt = target_for(r["model"], r.get("inputs"))
        return {"title": tgt.title, "name": tgt.name, "default_case": tgt.default_case,
                "has_torch": tgt.torch is not None}

    # ----------------------------------------------------------------------------------------- overhead
    def overhead(self, r):
        """overhead.run_overhead's measurement: per-variant call rows (rounds alternate variants). The Rust side
        summarizes and prints."""
        from .. import _lokinfer as _C
        from .collect import DEVICES
        from .overhead import call_breakdown, measure
        from .targets import target_for

        device, calls, rounds = r["device"], int(r["calls"]), int(r["rounds"])
        base, variants, warm_time = r.get("base", {}), r.get("variants", []), float(r.get("warm_time", 1.0))
        target_kind, backend, label = DEVICES[device]
        if backend != "gpu":
            raise SystemExit("overhead: GPU devices only (command-buffer times)")
        _host(target_kind)
        tgt = target_for(r["model"], r.get("inputs"))  # .lkm: --inputs .npz (2026-12-11: was dropped)
        case = r.get("case") or tgt.default_case
        model = tgt.build("gpu")
        tuned = model.options
        configs = [{**tuned, **base}] + [{**tuned, **base, **v} for v in variants]
        names = ["A"] + [chr(ord("B") + i) for i in range(len(variants))]
        for n, c in zip(names, configs):
            _log(f"  {n}: {c or '(defaults)'}")
        results = {n: [] for n in names}
        windows = []  # [variant, t0, t1] of each measured round (--power attribution)
        if target_kind == "mac":
            args = tgt.inputs(case)
            for _ in range(rounds):
                for n, c in zip(names, configs):
                    if model.options != {k: str(v) for k, v in c.items()}:
                        model.set_options(c)
                    t_end = time.time() + warm_time
                    while time.time() < t_end:
                        model(*args)
                    t_w0 = time.time()
                    results[n] += measure(lambda: model(*args), calls, _C.host_time, _C.gpu_record_cb_times,
                                          _C.gpu_take_cb_times)
                    windows.append([n, t_w0, time.time()])
        else:
            from .. import localconfig
            from ..remote import RemoteDevice
            from .collect import _iphone_host

            dev = RemoteDevice.connect(_iphone_host(r.get("udid") or localconfig.require("iphone_udid")), retries=8)
            held = []
            try:
                if not dev.supports("cb_times"):
                    raise SystemExit("the LokiHost on the phone predates CB_TIMES: redeploy it (scripts/ios_deploy.sh)")
                mids = []
                for c in configs:
                    model.set_options(c)
                    mids.append(dev.load(model, options=c))
                inputs = tgt.remote_inputs(case)
                held = _remote_inputs_held(dev, inputs, model)
                for _ in range(rounds):
                    for n, mid in zip(names, mids):
                        t = dev.run2(mid, inputs, return_outputs=False, warmup=0, iters=3)[2]
                        warm = int(max(3, min(2000, warm_time / max(sorted(t)[1] * 1e-9, 1e-4))))
                        dev.run2(mid, inputs, return_outputs=False, warmup=warm, iters=1)
                        dev.cb_times(True)
                        t_w0 = time.time()
                        dev.run2(mid, inputs, return_outputs=False, warmup=0, iters=calls)
                        windows.append([n, t_w0, time.time()])
                        rec = dev.cb_times(False)
                        rows = call_breakdown([tuple(w) for w in rec["windows"]], [tuple(c) for c in rec["cbs"]])
                        cnt = rec["counts"]
                        for row in rows:
                            row["residency_commits"] = cnt[1] / max(calls, 1)
                            row["dispatches"] = cnt[2] / max(calls, 1)
                            row["barriers"] = cnt[3] / max(calls, 1)
                        results[n] += rows
            finally:
                for t in held:
                    dev.free_tensor(t)
                dev.close()
        return {"model": tgt.title, "case": case, "device": label, "names": names, "configs": configs,
                "results": results, "windows": windows}

    # ------------------------------------------------------------------------------------------- tuner
    def tune_open(self, r):
        from ..tune import workloads
        from ..tune.runners import make_runner

        make_model, inputs = workloads.get(r["workload"], r["device"], r.get("shape", {}))
        runner = make_runner(r["device"], make_model, inputs, udid=r.get("udid"))
        rid = self.next_id
        self.next_id += 1
        self.runners[rid] = (runner, {})
        return {"runner": rid, "tuned": dict(runner.tuned), "label": runner.label}

    def _runner(self, r):
        return self.runners[int(r["runner"])]

    def tune_prepare(self, r):
        runner, handles = self._runner(r)
        h = runner.prepare(r.get("config", {}))
        hid = self.next_id
        self.next_id += 1
        handles[hid] = h
        return {"handle": hid}

    def tune_warm(self, r):
        runner, handles = self._runner(r)
        runner.warm(handles[int(r["handle"])], float(r["seconds"]))
        return {}

    def tune_time(self, r):
        runner, handles = self._runner(r)
        return {"seconds": runner.time(handles[int(r["handle"])], int(r["calls"]))}

    def tune_close(self, r):
        runner, _ = self.runners.pop(int(r["runner"]))
        runner.close()
        return {}

    # ---------------------------------------------------------------------------------------- metal / gpu
    def gpu_inspect(self, r):
        """metal.inspect_local / inspect_remote: pipeline stats (+ the binary archive written to `archive`)."""
        from . import metal

        arc = Path(r["archive"]) if r.get("archive") else None
        fns = r.get("functions", [])
        if not r.get("iphone"):
            return {"info": metal.inspect_local(fns, arc)}
        if self.inspect_dev is None:  # one connection for all of a command's inspects (as cmd_metal)
            from .. import localconfig
            from ..remote import RemoteDevice
            from .collect import _iphone_host

            dev = RemoteDevice.connect(_iphone_host(r.get("udid") or localconfig.require("iphone_udid")), retries=8)
            if not dev.supports("gpu_inspect"):
                dev.close()
                raise SystemExit("the LokiHost on the phone predates GPU_INSPECT: redeploy it (scripts/ios_deploy.sh)")
            self.inspect_dev = dev
        return {"info": metal.inspect_remote(self.inspect_dev, fns, arc)}

    def default_metallib(self, r):
        from . import metal

        return {"path": str(metal.default_metallib())}

    def devices(self, r):
        """cmd_devices' probes: the Mac GPU name and the phone's LokiHost info (the Rust side prints)."""
        from .collect import _iphone_host

        out = {}
        try:
            from lokinfer import _lokinfer as _C

            d = json.loads(_C.gpu_inspect(["add_f32"], ""))["device"]
            out["mac_gpu"] = {"name": d["name"], "architecture": d.get("architecture")}
        except Exception as e:  # noqa: BLE001
            out["mac_gpu_error"] = str(e)
        if r.get("skip_phone"):
            return out
        from .. import localconfig
        from ..remote import RemoteDevice, RemoteError

        try:
            host = _iphone_host(r.get("udid") or localconfig.require("iphone_udid"))
        except SystemExit as e:  # the Python tool prints the Mac lines, then exits with this message
            out["udid_error"] = str(e.code if e.code is not None else e)
            return out
        out["iphone_host"] = host
        try:
            with RemoteDevice.connect(host, retries=2, timeout=5) as dev:
                out["iphone_info"] = dev.info
                out["iphone_profile"] = bool(dev.supports("profile"))
        except (RemoteError, OSError) as e:
            out["iphone_error"] = str(e)
        return out

    # --------------------------------------------------------------------------- trace drive (iPhone xctrace)
    def trace_drive_start(self, r):
        """Loads the model on the phone and keeps it busy from a thread until trace_drive_stop (cmd_trace)."""
        import threading

        from .. import localconfig
        from ..remote import RemoteDevice
        from .collect import _iphone_host
        from .targets import target_for

        udid = r.get("udid") or localconfig.require("iphone_udid")
        tgt = target_for(r["model"], r.get("inputs"))
        _host("iphone")
        model = tgt.build("gpu" if r["device"] == "iphone-gpu" else "cpu")
        dev = RemoteDevice.connect(_iphone_host(udid), retries=8)
        mid = dev.load(model)
        inputs = tgt.remote_inputs(r.get("case") or tgt.default_case)
        # 2026-12-03: big inputs held as device tensors and calls looped on the phone (RUN2), as the tuner's iPhone
        # runner. Before, every drive call re-sent its inputs (25 MB for an attention case): the recording saw ONE GPU
        # interval in 15 s and the GPU counters were empty.
        import numpy as np

        held = []
        dev_inputs = []
        for x in inputs:
            a_ = x if isinstance(x, np.ndarray) else np.asarray(x)
            if a_.nbytes >= (1 << 20):
                t = dev.alloc_tensor(a_.dtype, a_.shape)
                dev.write_tensor(t, a_)
                held.append(t)
                a_ = t
            dev_inputs.append(a_)
        inputs = dev_inputs
        dev.run2(mid, inputs, return_outputs=False, warmup=3, iters=1)
        stop = threading.Event()

        def drive():
            while not stop.is_set():
                dev.run2(mid, inputs, return_outputs=False, warmup=0, iters=20)

        th = threading.Thread(target=drive, daemon=True)
        th.start()
        did = self.next_id
        self.next_id += 1
        self.drives[did] = (stop, th, dev)
        return {"drive": did}

    def trace_drive_stop(self, r):
        stop, th, dev = self.drives.pop(int(r["drive"]))
        stop.set()
        th.join(timeout=60)
        dev.close()
        return {}

    # ------------------------------------------------------------------------------------ device probes
    def probe(self, r):
        """Memory-system probes (prof-lokinfer `peaks` / `access-pattern`): one graph whose kernels read `nbuf`
        resident constant buffers (distinct contents: LokiHost dedups identical weights) once per config; per-kernel GPU
        times from the profiler (level 1), after `warm_time` s of calls. kind "read": configs [{"threads"}], buffers
        i32[mb MiB / 4]; kind "rows": configs [{"step", "tiled"}], buffers i32[rows, row_bytes / 4].
        -> {"configs": [{..., "gpu_ns": [...]}], "bytes_per_kernel", "device"}"""
        import numpy as np

        import lokinfer as lk
        from lokinfer.ops import f16_gpu as F

        device, kind, nbuf = r["device"], r["kind"], int(r["nbuf"])
        configs = r["configs"]
        if kind == "read":
            n = int(r["mb"]) * (1 << 20) // 4
            shape = [n]
        else:
            shape = [int(r["rows"]), int(r["row_bytes"]) // 4]
        bufs = [lk.from_numpy(np.full(shape, i + 1, np.int32)) for i in range(nbuf)]
        nbytes = int(np.prod(shape)) * 4

        def fn(x):
            outs = []
            for c in configs:
                for b in bufs:
                    g = lk.ops.to_gpu(b)
                    y = (F.probe_read_gpu(g, threads=int(c["threads"])) if kind == "read"
                         else F.probe_rows_gpu(g, step=int(c["step"]), tiled=int(c["tiled"])))
                    outs.append(lk.ops.to_cpu(y))
            return tuple(outs) + (x,)

        _host("iphone" if device.startswith("iphone") else "mac")
        m = lk.compile(fn, input_types=[lk.TensorType(lk.i32, [1])])
        x = np.zeros(1, np.int32)
        iters, warm_time = int(r.get("iters", 10)), float(r.get("warm_time", 1.0))
        if device == "mac-gpu":
            t_end = time.perf_counter() + warm_time
            while time.perf_counter() < t_end:
                m(x)
            exe = m._exe
            exe.take_profile()
            exe.set_profile(1, True)  # serialized: the probe kernels are independent and would overlap (and share
            for _ in range(iters):    # their timestamps) in stream mode; each one alone gives its exact GPU time
                m(x)
            exe.set_profile(0)
            raw = json.loads(exe.take_profile())
            info = {"device": "Mac GPU"}
        else:
            from .. import localconfig
            from ..remote import RemoteDevice
            from .collect import _iphone_host

            dev = RemoteDevice.connect(_iphone_host(r.get("udid") or localconfig.require("iphone_udid")), retries=8)
            try:
                if not dev.supports("profile"):
                    raise SystemExit("the LokiHost on the phone predates profiling: redeploy it (scripts/ios_deploy.sh)")
                _log(f"  uploading {nbuf} x {nbytes >> 20} MiB probe buffers to the phone ...")
                mid = dev.load(m)
                t = dev.run2(mid, [x], return_outputs=False, warmup=0, iters=2)[2]
                warm = int(max(3, min(2000, warm_time / max(min(t) * 1e-9, 1e-4))))
                dev.run2(mid, [x], return_outputs=False, warmup=warm, iters=1)
                dev.set_profile(mid, 1, True)  # serialized, as on the Mac
                dev.run2(mid, [x], return_outputs=False, warmup=0, iters=iters)
                dev.set_profile(mid, 0)
                raw = dev.take_profile(mid)
                st = dev.state()
                info = {"device": "iPhone GPU", **{k: v for k, v in st.items() if k != "features"}}
                try:
                    dev.free_model(mid)
                except Exception:  # noqa: BLE001
                    pass
            finally:
                dev.close()
        ops = {o[0]: o for o in raw["ops"]}
        name = "probe_read_gpu" if kind == "read" else "probe_rows_gpu"
        per_cfg = [[] for _ in configs]
        for call in raw["calls"]:
            ks = [k for k in call["kernels"] if ops[k[0]][1] == name]
            for i, k in enumerate(ks):  # graph order: config-major, nbuf kernels per config
                if k[3] >= 0 and k[4] >= k[3]:
                    per_cfg[i // nbuf].append(k[4] - k[3])
        return {"configs": [{**c, "gpu_ns": g} for c, g in zip(configs, per_cfg)], "bytes_per_kernel": nbytes,
                "host": info, "gpu_timestamps": bool(raw["calls"] and raw["calls"][0].get("gpu_timestamps"))}

    def idle_gap(self, r):
        """First-call latency after idle (prof-lokinfer `idle-gap`): a model target warmed up, then per round and
        idle length (shuffled): one call to return to steady state, the idle, one timed call. Mac: host wall time of
        the synchronous call; iPhone: the on-device time of one RUN2 call (host round trip excluded).
        Options: "profile": the timed calls run with the per-kernel profiler on -> GPU busy (union of kernel
        intervals) per call, to split a slower GPU (clock ramp) from GPU-idle time (host / driver); "prewarm": "tiny"
        (one 32-thread dispatch) or "busy" (a ~64 MiB read) issued `lead` s before the timed call (the end of the idle);
        "keepalive": a tiny dispatch every that many s during the idle. -> seconds."""
        import random

        import numpy as np

        import lokinfer as lk
        from lokinfer.ops import f16_gpu as F

        from .collect import DEVICES
        from .targets import target_for

        device = r["device"]
        target_kind, backend, label = DEVICES[device]
        idles, rounds = [float(x) for x in r["idles"]], int(r["rounds"])
        prof, prewarm = bool(r.get("profile")), r.get("prewarm") or "none"
        lead, keepalive = float(r.get("lead", 0.0)), float(r.get("keepalive", 0.0))
        _host(target_kind)
        tgt = target_for(r["model"], r.get("inputs"))
        case = r.get("case") or tgt.default_case
        _log(f"[idle-gap] {tgt.title} case={case} on {label}: building ...")
        model = tgt.build(backend)
        if r.get("options"):  # extra runtime settings (docs/runtime.md "Runtime options")
            model.set_options({**model.options, **r["options"]})
        # the warm-up graph: one GPU dispatch reading a small (tiny) or a 64 MiB (busy) resident buffer, or (cpu) a
        # CPU GEMM repeated for `burn` seconds (does CPU clock ramp-up explain the slower CPU kernels after idle?)
        burn = float(r.get("burn", 0.03))
        if prewarm in ("cpu", "both"):
            from lokinfer.ops.gemm import gemm_f32_cpu

            wb = lk.from_numpy(np.random.default_rng(0).standard_normal((256, 256)).astype(np.float32))
            gbuf = lk.from_numpy(np.arange((16 << 20) // 4, dtype=np.int32))

            def wfn(x):
                y = gemm_f32_cpu(x, wb)
                if prewarm == "cpu":
                    return y
                g = lk.ops.to_cpu(F.probe_read_gpu(lk.ops.to_gpu(gbuf), threads=262144))  # overlaps the CPU GEMM
                return y, g

            warm_m = lk.compile(wfn, input_types=[lk.TensorType(lk.f32, [256, 256])])
            wx = np.random.default_rng(1).standard_normal((256, 256)).astype(np.float32)
        else:
            wn = 64 if prewarm not in ("busy", "gpu") else (64 << 20) // 4
            wbuf = lk.from_numpy(np.arange(wn, dtype=np.int32))
            wthreads = 32 if prewarm not in ("busy", "gpu") else 262144
            warm_m = lk.compile(lambda x: (lk.ops.to_cpu(F.probe_read_gpu(lk.ops.to_gpu(wbuf), threads=wthreads)), x),
                                input_types=[lk.TensorType(lk.i32, [1])])
            wx = np.zeros(1, np.int32)
        dev = None
        held = []
        if target_kind == "mac":
            args = tgt.inputs(case)
            exe = model._exe

            def once():
                t0 = time.perf_counter()
                model(*args)
                return time.perf_counter() - t0

            def warm():
                if prewarm in ("cpu", "gpu", "both"):
                    end = time.perf_counter() + burn
                    while time.perf_counter() < end:
                        warm_m(wx)
                else:
                    warm_m(wx)

            def prof_on():
                exe.take_profile()
                exe.set_profile(1, False)

            def prof_take():
                exe.set_profile(0)
                return json.loads(exe.take_profile())
        else:
            from .. import localconfig
            from ..remote import RemoteDevice
            from .collect import _iphone_host

            dev = RemoteDevice.connect(_iphone_host(r.get("udid") or localconfig.require("iphone_udid")), retries=8)
            mid = dev.load(model)
            wmid = dev.load(warm_m)
            inputs = tgt.remote_inputs(case)
            held = _remote_inputs_held(dev, inputs, model)

            def once():
                return dev.run2(mid, inputs, return_outputs=False, warmup=0, iters=1)[2][0] * 1e-9

            wn_iters = [1]

            def warm():
                dev.run2(wmid, [wx], return_outputs=False, warmup=wn_iters[0] - 1, iters=1)

            def prof_on():
                dev.set_profile(mid, 1, False)

            def prof_take():
                dev.set_profile(mid, 0)
                return dev.take_profile(mid)

        def gpu_busy(raw):
            from .analysis import union_ns

            c = raw["calls"][-1]
            dev_of = {o[0]: o[2] for o in raw["ops"]}
            iv = [(k[3], k[4]) for k in c["kernels"] if k[3] >= 0 and k[4] > k[3]]
            cpu = sum(k[2] - k[1] for k in c["kernels"] if dev_of.get(k[0]) == "cpu")
            enc = sum(k[2] - k[1] - (k[6] if len(k) > 6 else 0) for k in c["kernels"] if dev_of.get(k[0]) == "gpu")
            sync = sum(max(0, e[3] - e[2]) for e in c.get("events", []) if e[1] != "commit")
            names = {o[0]: o[1] for o in raw["ops"]}
            by = {}
            for k in c["kernels"]:
                if dev_of.get(k[0]) == "cpu":
                    by[names[k[0]]] = by.get(names[k[0]], 0) + (k[2] - k[1]) * 1e-9
            return {"cpu_by_kernel": by, "e2e": c["total_ns"] * 1e-9, "busy": union_ns(iv) * 1e-9,
                    "kernel_sum": sum(b - a for a, b in iv) * 1e-9, "cpu_kernels": cpu * 1e-9, "encode": enc * 1e-9,
                    "sync_wait": sync * 1e-9}

        def timed():
            if not prof:
                return once()
            prof_on()
            t = once()
            return {"t": t, **gpu_busy(prof_take())}

        def idle(seconds):
            if keepalive > 0:
                end = time.perf_counter() + seconds
                while True:
                    left = end - time.perf_counter()
                    if left <= 0:
                        break
                    time.sleep(min(keepalive, left))
                    if end - time.perf_counter() > 0:
                        warm()
            else:
                time.sleep(seconds)

        try:
            if prewarm in ("cpu", "gpu", "both") and dev is not None:  # iterations of the CPU GEMM that fill `burn` on the phone
                t = dev.run2(wmid, [wx], return_outputs=False, warmup=2, iters=5)[2]
                wn_iters[0] = max(1, int(burn / max(min(t) * 1e-9, 1e-6)))
            t_end = time.perf_counter() + 1.0
            while time.perf_counter() < t_end:
                once()
            steady = [timed() for _ in range(max(10, rounds))]
            out = {str(i): [] for i in idles}
            order = list(idles)
            rng = random.Random(0)
            for k in range(rounds):
                rng.shuffle(order)  # idle lengths in a different order each round (no drift bias)
                _log(f"  round {k + 1}/{rounds}")
                for i in order:
                    once()  # back to the steady state, then idle
                    if prewarm == "model":
                        idle(i)
                        end = time.perf_counter() + burn
                        once()
                        while time.perf_counter() < end:
                            once()
                    elif prewarm != "none":
                        idle(max(0.0, i - lead))
                        warm()
                        time.sleep(min(lead, i))
                    else:
                        idle(i)
                    out[str(i)].append(timed())
        finally:
            if dev is not None:
                for t_ in held:
                    dev.free_tensor(t_)
                dev.close()
        return {"model": tgt.title, "case": case, "device": label, "steady": steady, "after_idle": out}

    # ------------------------------------------------------------------------------------------- torch
    def torch_profile(self, r):
        """torch_prof.profile_torch's measurement half into the Rust-made run_dir: per-op events + e2e + meta pieces;
        the Rust side builds and writes run.json / the report."""
        import torch

        from .collect import host_info, mac_state, timed
        from .targets import target_for
        from .torch_prof import TORCH_DEVICES, per_op_events, torch_profiler_artifacts

        device = r["device"]
        if device not in TORCH_DEVICES:
            raise SystemExit(f"prof-torch devices: {', '.join(TORCH_DEVICES)} (the iPhone has no PyTorch)")
        iters, runs = int(r.get("iters", 3)), int(r.get("runs", 10))
        min_time, warm_time = float(r.get("min_time", 2.0)), float(r.get("warm_time", 1.0))
        tgt = target_for(r["model"])
        if tgt.torch is None:
            raise SystemExit(f"no PyTorch reference for {r['model']}")
        case = r.get("case") or tgt.default_case
        _log(f"[prof-torch] {tgt.title} case={case} on torch {device} ...")
        fn = tgt.torch(device)(case)
        sync = (lambda: torch.mps.synchronize()) if device == "mps" else (lambda: None)

        def call():
            with torch.no_grad():
                out = fn()
            sync()
            return out

        e2e = timed(call, warm_time, 3, runs, min_time)
        events = per_op_events(fn, device, iters)
        from .collect import new_run_dir

        run_dir = new_run_dir("torch", tgt.name, "mac-" + ("gpu" if device == "mps" else "cpu"), case)
        try:
            torch_profiler_artifacts(fn, device, min(iters, 2), run_dir)
        except Exception as e:  # noqa: BLE001
            _log(f"  torch.profiler pass failed: {e}")
        files = {k: v for k, v in (("chrome_trace", "torch_trace.json"), ("key_averages", "torch_key_averages.txt"))
                 if (run_dir / v).exists()}
        return {"title": tgt.title, "model_key": tgt.name, "case": case, "device_label": TORCH_DEVICES[device],
                "machine_state": mac_state(),
                "host": {"device": TORCH_DEVICES[device], "torch": torch.__version__, **host_info()},
                "files": files, "events": events, "e2e_ms": e2e, "run_dir": str(run_dir.resolve())}

    # ------------------------------------------------------------------------------------ parity helpers
    def py_analysis(self, r):
        """The Python analysis on given inputs (tests/tools/test_prof_parity.py compares it with the Rust one)."""
        from . import analysis as A

        fn = r["fn"]
        if fn == "build_run":
            return {"run": A.build_run(r["raw"], meta=r["meta"], e2e_ms=r["e2e_ms"], ir_passes=r.get("ir_passes"))}
        if fn == "build_torch_run":
            return {"run": A.build_torch_run(r["events"], meta=r["meta"], e2e_ms=r["e2e_ms"], ncalls=r["ncalls"])}
        if fn == "compare_runs":
            return {"cmp": A.compare_runs(r["a"], r["b"])}
        raise RuntimeError(f"unknown analysis fn {fn}")


def _workload_main(argv: list[str]) -> None:
    """`python -m lokinfer.prof.engine workload MODEL --device D [--case C] [--inputs NPZ]`: cmd_workload's loop (the
    process xctrace / sample attach to; prints `ready` on stdout after 1 s of warm-up, then runs until killed)."""
    import argparse

    from .cli import cmd_workload

    p = argparse.ArgumentParser(prog="engine workload")
    p.add_argument("model")
    p.add_argument("--device", default="mac-gpu")
    p.add_argument("--case")
    p.add_argument("--inputs")
    cmd_workload(p.parse_args(argv))


def main(argv: list[str] | None = None) -> None:
    global _OUT
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["workload"]:
        _workload_main(argv[1:])
        return
    # Replies go to a private dup of fd 1; fd 1 itself (Python and native prints) is pointed at stderr.
    sys.stdout.flush()
    _OUT = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    eng = Engine()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        rid = None
        try:
            req = json.loads(line)
            rid = req.get("id")
            cmd = req.get("cmd", "")
            if cmd == "exit":
                _OUT.write(json.dumps({"id": rid, "ok": True}) + "\n")
                break
            fn = getattr(eng, cmd, None)
            if fn is None or cmd.startswith("_"):
                raise RuntimeError(f"unknown engine command {cmd!r}")
            out = fn(req)
            reply = {"id": rid, "ok": True, **_jsonable(out)}
        except SystemExit as e:  # the Python tool's helpers raise SystemExit for user errors
            reply = {"id": rid, "ok": False, "error": str(e.code if e.code is not None else e), "exit": True}
        except Exception as e:  # noqa: BLE001
            reply = {"id": rid, "ok": False, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}
        try:
            text = json.dumps(reply, allow_nan=False)
        except ValueError:  # NaN / inf: JSON has no literal for them (the Rust side reads them as null)
            text = json.dumps(_finite(reply))
        _OUT.write(text + "\n")
        _OUT.flush()
    eng.close()


def _finite(x):
    if isinstance(x, float) and (x != x or x in (float("inf"), float("-inf"))):
        return None
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_finite(v) for v in x]
    return x


if __name__ == "__main__":
    main()
