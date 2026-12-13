"""Runtime overhead at full speed (prof-lokinfer overhead; docs/profiling.md "Runtime overhead"): each call's host
window and its command buffers' GPU start / end (Metal 4 commit feedback; no per-kernel timestamps, so nothing slows
the call) give, per call: the GPU start latency, GPU busy, gaps between command buffers and the end latency. With
--ab, runtime-setting variants alternate within one process (A B A B ...) so heat and load drift hit them equally."""
from __future__ import annotations

import statistics
import time



INPUTS = None  # --inputs .npz of a .lkm target (set by cli.cmd_overhead; was dropped: 2026-12-11)

def call_breakdown(windows: list[tuple[float, float]], cbs: list[tuple[float, float]]) -> list[dict]:
    """Per call window (t0, t1) (host seconds): the command buffers that started inside it -> e2e, start (first GPU
    start - t0), busy (union of the buffers' intervals), gaps (GPU span - busy), tail (t1 - last GPU end), buffers."""
    out = []
    cbs = sorted(cbs)
    for t0, t1 in windows:
        mine = [(a, b) for a, b in cbs if t0 <= a <= t1 and b >= a]
        row = {"e2e": t1 - t0, "buffers": len(mine)}
        if mine:
            busy, end = 0.0, None
            for a, b in mine:
                if end is None or a > end:
                    busy += b - a
                    end = b
                elif b > end:
                    busy += b - end
                    end = b
            first, last = mine[0][0], max(b for _, b in mine)
            row.update(start=first - t0, busy=busy, gaps=(last - first) - busy, tail=t1 - last)
        out.append(row)
    return out


def summarize(rows: list[dict]) -> dict:
    keys = ("e2e", "start", "busy", "gaps", "tail", "buffers", "residency_commits", "dispatches", "barriers")
    s = {}
    for k in keys:
        xs = [r[k] for r in rows if k in r]
        if xs:
            s[k] = statistics.median(xs)
    if "busy" in s and s.get("e2e"):
        s["idle"] = s["e2e"] - s["busy"]
    return s


def measure(call, calls: int, host_time, record, take) -> list[dict]:
    """`calls` synchronous calls with command-buffer times recorded; one row per call."""
    from .. import _lokinfer as _C

    record(True)
    windows = []
    c0 = _C.gpu_counts()
    for _ in range(calls):
        t0 = host_time()
        call()
        windows.append((t0, host_time()))
    c1 = _C.gpu_counts()
    cbs = take()
    record(False)
    rows = call_breakdown(windows, cbs)
    for r in rows:
        r["residency_commits"] = (c1[1] - c0[1]) / max(calls, 1)
        r["dispatches"] = (c1[2] - c0[2]) / max(calls, 1)
        r["barriers"] = (c1[3] - c0[3]) / max(calls, 1)
    return rows


def run_overhead(model_name: str, device: str, case: str | None, *, calls: int, rounds: int, base: dict,
                 variants: list[dict], warm_time: float = 1.0, log=print) -> dict:
    from .. import _lokinfer as _C
    from . import targets as _targets
    from .collect import DEVICES
    from .targets import target_for

    target_kind, backend, label = DEVICES[device]
    if backend != "gpu":
        raise SystemExit("overhead: GPU devices only (command-buffer times)")
    if target_kind != "mac":
        return _run_overhead_remote(model_name, case, calls=calls, rounds=rounds, base=base, variants=variants,
                                    warm_time=warm_time, log=log, label=label)
    tgt = target_for(model_name, INPUTS)
    case = case or tgt.default_case
    _targets.HOST = target_kind
    model = tgt.build(backend)
    tuned = model.options
    args = tgt.inputs(case)
    configs = [{**tuned, **base}] + [{**tuned, **base, **v} for v in variants]
    names = ["A"] + [chr(ord("B") + i) for i in range(len(variants))]
    for n, c in zip(names, configs):
        log(f"  {n}: {c or '(defaults)'}")
    results = {n: [] for n in names}
    for r in range(rounds):
        for n, c in zip(names, configs):
            if model.options != {k: str(v) for k, v in c.items()}:
                model.set_options(c)
            t_end = time.time() + warm_time
            while time.time() < t_end:
                model(*args)
            results[n] += measure(lambda: model(*args), calls, _C.host_time, _C.gpu_record_cb_times,
                                  _C.gpu_take_cb_times)
    out = {"model": tgt.title, "case": case, "device": label, "calls": calls, "rounds": rounds, "variants": {}}
    for n, c in zip(names, configs):
        s = summarize(results[n])
        out["variants"][n] = {"options": c, **s}
        ms = lambda k: f"{s[k] * 1e3:8.3f}" if k in s else "       -"  # noqa: E731
        log(f"  {n}: e2e {ms('e2e')}  busy {ms('busy')}  idle {ms('idle')} = start {ms('start')} + gaps "
            f"{ms('gaps')} + tail {ms('tail')} ms; {s.get('buffers', 0):.0f} command buffers, "
            f"{s.get('residency_commits', 0):.2f} residency commits, {s.get('dispatches', 0):.0f} dispatches, "
            f"{s.get('barriers', 0):.0f} barriers / call")
    return out


def _log_variants(out: dict, names: list[str], configs: list[dict], results: dict, log) -> dict:
    for n, c in zip(names, configs):
        s = summarize(results[n])
        out["variants"][n] = {"options": c, **s}
        ms = lambda k: f"{s[k] * 1e3:8.3f}" if k in s else "       -"  # noqa: E731
        log(f"  {n}: e2e {ms('e2e')}  busy {ms('busy')}  idle {ms('idle')} = start {ms('start')} + gaps "
            f"{ms('gaps')} + tail {ms('tail')} ms; {s.get('buffers', 0):.0f} command buffers, "
            f"{s.get('residency_commits', 0):.2f} residency commits, {s.get('dispatches', 0):.0f} dispatches, "
            f"{s.get('barriers', 0):.0f} barriers / call")
    return out


def _run_overhead_remote(model_name, case, *, calls, rounds, base, variants, warm_time, log, label, udid=None) -> dict:
    """The iPhone: one model per variant on the device, alternating; each round's calls timed on the device with
    CB_TIMES (host windows + command-buffer times on the phone's clock; 2026-11-10)."""
    import numpy as np

    from .. import localconfig
    from ..remote import RemoteDevice
    from . import targets as _targets
    from .collect import _iphone_host
    from .targets import target_for

    _targets.HOST = "iphone"
    tgt = target_for(model_name, INPUTS)
    case = case or tgt.default_case
    model = tgt.build("gpu")
    tuned = model.options
    configs = [{**tuned, **base}] + [{**tuned, **base, **v} for v in variants]
    names = ["A"] + [chr(ord("B") + i) for i in range(len(variants))]
    for n, c in zip(names, configs):
        log(f"  {n}: {c or '(defaults)'}")
    dev = RemoteDevice.connect(_iphone_host(udid or localconfig.require("iphone_udid")), retries=8)
    held = []
    try:
        if not dev.supports("cb_times"):
            raise SystemExit("the LokiHost on the phone predates CB_TIMES: redeploy it (scripts/ios_deploy.sh)")
        mids = []
        for c in configs:
            model.set_options(c)
            mids.append(dev.load(model, options=c))
        inputs = tgt.remote_inputs(case)
        for i, a in enumerate(inputs):  # big inputs (KV caches) as device tensors, bound in place (RUN2)
            if isinstance(a, np.ndarray) and a.nbytes >= (1 << 20):
                t = dev.alloc_tensor(a.dtype, a.shape)
                held.append(t)
                if a.any():
                    dev.write_tensor(t, a)
                inputs[i] = t
        results = {n: [] for n in names}
        for _ in range(rounds):
            for n, mid in zip(names, mids):
                t = dev.run2(mid, inputs, return_outputs=False, warmup=0, iters=3)[2]
                warm = int(max(3, min(2000, warm_time / max(sorted(t)[1] * 1e-9, 1e-4))))
                dev.run2(mid, inputs, return_outputs=False, warmup=warm, iters=1)
                dev.cb_times(True)
                dev.run2(mid, inputs, return_outputs=False, warmup=0, iters=calls)
                rec = dev.cb_times(False)
                rows = call_breakdown([tuple(w) for w in rec["windows"]], [tuple(c) for c in rec["cbs"]])
                c = rec["counts"]
                for r in rows:
                    r["residency_commits"] = c[1] / max(calls, 1)
                    r["dispatches"] = c[2] / max(calls, 1)
                    r["barriers"] = c[3] / max(calls, 1)
                results[n] += rows
        out = {"model": tgt.title, "case": case, "device": label, "calls": calls, "rounds": rounds, "variants": {}}
        return _log_variants(out, names, configs, results, log)
    finally:
        for t in held:
            dev.free_tensor(t)
        dev.close()
