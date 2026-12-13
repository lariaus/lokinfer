"""Command-line entry points of the Python profiler, prof-lokinfer-legacy (tools/prof-lokinfer-legacy, prof-torch,
mlogs-viewer). tools/prof-lokinfer is the Rust tool that replaced it (docs/prof-lokinfer.md).

    .venv/bin/python -m lokinfer.prof.cli prof-lokinfer <command> ...
    .venv/bin/python -m lokinfer.prof.cli prof-torch MODEL ...
    .venv/bin/python -m lokinfer.prof.cli mlogs-viewer ...

See docs/profiling.md.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from .. import localconfig

DEVICE_CHOICES = ["mac-cpu", "mac-gpu", "iphone-cpu", "iphone-gpu"]


def _phone_busy() -> bool:
    """The bench sessions drive the phone with bench_remote_models.py: never share the phone with one that is running.
    Only a Python interpreter actually running the script counts (argv[1] is the script), not the shells / lk-lock
    wrappers whose command lines merely mention it while they wait for /tmp/lokinfer-phone.lock."""
    ps = subprocess.run(["ps", "-axo", "args="], capture_output=True, text=True).stdout
    for line in ps.splitlines():
        args = line.split()
        if len(args) >= 2 and "python" in Path(args[0]).name.lower() and args[1].endswith("bench_remote_models.py"):
            return True
    return False


def _check_phone(device: str, force: bool) -> None:
    if device.startswith("iphone") and _phone_busy() and not force:
        raise SystemExit("bench_remote_models.py is using the iPhone right now; retry later (or --force)")


def _open(url: str) -> None:
    subprocess.run(["open", url], check=False)


# ----------------------------------------------------------------------------------------------- prof-lokinfer

def cmd_run(a) -> None:
    from .collect import profile_lokinfer
    from .viewer import DEFAULT_PORT, ensure_server, url_for

    devices = DEVICE_CHOICES if a.device == "all" else a.device.split(",")
    dirs = []
    for dev in devices:
        _check_phone(dev, a.force)
        try:
            dirs.append(profile_lokinfer(a.model, dev, a.case, iters=a.iters, runs=a.runs, min_time=a.min_time,
                                         serialize=a.serialize, udid=a.udid, inputs_npz=a.inputs, with_ir=not a.no_ir,
                                         dispatch_times=getattr(a, "dispatch_times", False)))
        except SystemExit as e:
            if len(devices) == 1:
                raise
            print(f"  {dev}: skipped ({e})")
    if a.open and dirs:
        ensure_server(dirs[0].parent, DEFAULT_PORT)
        url = url_for(DEFAULT_PORT, dirs[-1].name)
        print(url)
        _open(url)


def cmd_ls(a) -> None:
    from .collect import runs_dir
    from .viewer import list_runs

    for r in list_runs(runs_dir()):
        e2e = f"{r['e2e_ms']:.3f}" if r["e2e_ms"] is not None else "-"
        print(f"{r['created'] or '':19}  {r['kind']:8} {r['model'] or '':12} {r['case'] or '':14} {r['device'] or '':11} "
              f"{e2e:>10} ms  {r['id']}")


def _load_run(ref: str) -> dict:
    from .collect import runs_dir

    p = Path(ref)
    if not p.exists():
        p = runs_dir() / ref
    if p.is_dir():
        p = p / "run.json"
    return json.loads(p.read_text())


def cmd_compare(a) -> None:
    from .analysis import compare_runs

    ra, rb = _load_run(a.a), _load_run(a.b)
    c = compare_runs(ra, rb)
    print(f"A: {c['a']}\nB: {c['b']}")
    e = c["e2e"]
    print(f"e2e: A {e['a_ms']:.3f} ms, B {e['b_ms']:.3f} ms, B/A {e['ratio']:.3f}x\n")
    print(f"{'category':16} {'A ms':>10} {'B ms':>10} {'B/A':>8}")
    for r in c["categories"]:
        ratio = f"{r['ratio']:.2f}x" if r["ratio"] else "-"
        print(f"{r['category']:16} {r['a_ms']:10.3f} {r['b_ms']:10.3f} {ratio:>8}")
    print(f"\nkernels in both: {c['kernels_matched']}")
    for r in c["kernels"][:a.top]:
        f = lambda x: f"{x:10.3f}" if x is not None else f"{'-':>10}"  # noqa: E731
        ratio = f"{r['ratio']:.2f}x" if r["ratio"] else "-"
        print(f"{f(r['a_ms'])} {f(r['b_ms'])} {ratio:>8}  {r['name']}")
    if a.open:
        from .viewer import DEFAULT_PORT, ensure_server, url_for
        from .collect import runs_dir

        ensure_server(runs_dir(), DEFAULT_PORT)
        url = url_for(DEFAULT_PORT, compare=(ra["id"], rb["id"]))
        print(url)
        _open(url)


def cmd_report(a) -> None:
    from .collect import runs_dir
    from .report import write_report

    d = Path(a.run) if Path(a.run).is_dir() else runs_dir() / a.run
    print(write_report(d))


def cmd_workload(a) -> None:
    """Internal: runs the model in an open-ended loop (until killed) for xctrace / sample to observe."""
    from .targets import target_for

    tgt = target_for(a.model, a.inputs)
    m = tgt.build("gpu" if a.device == "mac-gpu" else "cpu")
    args = tgt.inputs(a.case or tgt.default_case)
    t_end = time.time() + 1.0
    while time.time() < t_end:
        m(*args)
    print("ready", flush=True)
    while True:
        m(*args)


def _trace_dir(model: str, device: str, what: str) -> Path:
    from .collect import new_run_dir, runs_dir

    return new_run_dir(what, model, device, "", runs_dir() / "traces")


def _external_cmd(model: str) -> list:
    """ext:<engine>:<args> (2026-12-03): another engine's kernel in its own process, outside lokinfer, for the same
    traces / counters as our own (user: external kernels for testing / investigation only). ext:mlx_sdpa:T:POS:QH:KVH:HD
    runs bench/external/mlx_sdpa_loop.py with $LOKINFER_MLX_PYTHON (an interpreter with the mlx package)."""
    parts = model.split(":")
    if parts[1] == "mlx_sdpa":
        py = os.environ.get("LOKINFER_MLX_PYTHON")
        if not py:
            raise SystemExit("ext:mlx_sdpa needs LOKINFER_MLX_PYTHON (a Python with the mlx package)")
        script = Path(__file__).resolve().parents[3] / "bench" / "external" / "mlx_sdpa_loop.py"
        return [py, str(script), *parts[2:7]]
    raise SystemExit(f"unknown external target {model!r} (known: ext:mlx_sdpa:T:POS:QH:KVH:HD)")


def _start_workload(a) -> subprocess.Popen:
    cmd = [sys.executable, "-m", "lokinfer.prof.cli", "prof-lokinfer", "_workload", a.model, "--device", a.device]
    if a.model.startswith("ext:"):
        cmd = _external_cmd(a.model)
    if a.case:
        cmd += ["--case", a.case]
    if getattr(a, "inputs", None):
        cmd += ["--inputs", a.inputs]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
    for line in p.stdout:
        if line.strip() == "ready":
            return p
    raise SystemExit("workload exited before warming up")


def cmd_trace(a) -> None:
    from . import metal

    _check_phone(a.device, a.force)
    out = _trace_dir(a.model, a.device, "xctrace-" + a.template)
    trace = out / f"{a.template}.trace"
    if a.device.startswith("mac"):
        print(f"[trace] warming up {a.model} on {a.device} ...")
        p = _start_workload(a)
        try:
            print(f"[trace] xctrace {metal.template_label(a.template)} for {a.time_limit} (pid {p.pid}) ...")
            r = metal.xctrace_record(a.template, trace, attach=str(p.pid), time_limit=a.time_limit)
        finally:
            p.kill()
            p.wait()
        process = "python"
    else:
        from lokinfer.remote import RemoteDevice

        from .collect import _iphone_host
        from .targets import target_for

        udid = a.udid or localconfig.require("iphone_udid")
        tgt = target_for(a.model, a.inputs)
        from . import targets as _targets

        _targets.HOST = "iphone"
        model = tgt.build("gpu" if a.device == "iphone-gpu" else "cpu")
        dev = RemoteDevice.connect(_iphone_host(udid), retries=8)
        mid = dev.load(model)
        inputs = tgt.remote_inputs(a.case or tgt.default_case)
        dev.run(mid, inputs, warmup=3, iters=1)
        stop = threading.Event()

        def drive():  # keeps the phone busy while xctrace records (ends with the recording)
            while not stop.is_set():
                dev.run(mid, inputs, warmup=0, iters=1)

        th = threading.Thread(target=drive, daemon=True)
        th.start()
        try:
            print(f"[trace] xctrace {metal.template_label(a.template)} on the iPhone for {a.time_limit} ...")
            # xctrace can't find device processes by name: attach by the pid devicectl reports
            pid = metal.device_pid(udid, "LokiHost.app/LokiHost") or "LokiHost"
            r = metal.xctrace_record(a.template, trace, attach=str(pid), device=udid, time_limit=a.time_limit)
            if r.returncode != 0 and not trace.exists() and "Cannot find process" in (r.stdout + r.stderr):
                # Some templates (Time Profiler on iOS 27) reject the devicectl pid (xctrace exit 21): record every
                # process on the device instead; the summary keeps LokiHost's rows by name.
                print("[trace] xctrace can't attach to that pid on the device; recording all processes instead")
                r = metal.xctrace_record(a.template, trace, device=udid, time_limit=a.time_limit)
        finally:
            stop.set()
            th.join(timeout=60)
            dev.close()
        process = "LokiHost"
    (out / "xctrace.log").write_text(r.stdout + "\n" + r.stderr)
    if not trace.exists():
        raise SystemExit(f"xctrace produced no trace (exit {r.returncode}): {r.stderr.strip()[-800:]}")
    s = metal.summarize_trace(trace, out, process)
    print(metal.format_trace_summary(s))
    print(f"-> {out}\n   (open {trace.name} in Instruments yourself if you want the GUI; this tool never launches it)")


def cmd_counters(a) -> None:
    """GPU counters of one kernel: `trace -t gpu-counters` on the kernel case `kcase:<case>` (one op x 8 per call, in a
    loop), so the trace-wide counter averages are that kernel's own."""
    ns = argparse.Namespace(model="kcase:" + a.case, device="mac-gpu", case=None, inputs=None, udid=None, force=False,
                            template="gpu-counters", time_limit=a.time_limit)
    cmd_trace(ns)


def cmd_sample(a) -> None:
    from . import metal

    if not a.device.startswith("mac"):
        raise SystemExit("sample(1) is Mac-only; on the iPhone use `prof-lokinfer trace MODEL --device iphone-cpu "
                         "--template time`")
    out = _trace_dir(a.model, a.device, "sample")
    p = _start_workload(a)
    try:
        text = metal.sample_pid(p.pid, a.seconds, out / "sample.txt")
    finally:
        p.kill()
        p.wait()
    print("top of stack (samples):")
    for sym, n in metal.sample_top_of_stack(text):
        print(f"  {n:7d}  {sym}")
    print(f"-> {out / 'sample.txt'}")


def cmd_metal(a) -> None:
    from . import metal

    lib = Path(a.metallib) if a.metallib else None
    if a.what == "list":
        for fn in metal.list_functions(lib or metal.default_metallib()):
            print(fn)
    elif a.what in ("air", "air-stats"):
        mods = metal.air_modules(lib or metal.default_metallib())
        names = a.functions or sorted(mods)
        if a.what == "air":
            for fn in names:
                if fn not in mods:
                    raise SystemExit(f"{fn}: not in the metallib (prof-lokinfer metal list)")
                print(f"// ---- {fn}\n{mods[fn]}")
        else:
            rows = [{"function": fn, **metal.air_stats(mods[fn])} for fn in names if fn in mods]
            if a.json:
                print(json.dumps(rows, indent=1))
                return
            keys = ["instructions", "blocks", "loops", "load_device", "store_device", "load_threadgroup",
                    "store_threadgroup", "fma", "fmul", "fadd", "simdgroup_matrix", "simd_shuffle", "barrier", "math_call"]
            print(f"{'function':34} " + " ".join(f"{k[:10]:>10}" for k in keys))
            for r in rows:
                print(f"{r['function'][:34]:34} " + " ".join(f"{r.get(k, 0):>10}" for k in keys))
    elif a.what == "regs":
        if a.iphone:
            raise SystemExit("metal regs: Mac GPU only for now (Apple 9+ allocates registers dynamically; use --arch to "
                             "compile for another target offline)")
        work = Path(a.out) if a.out else metal.tempdir()
        work.mkdir(parents=True, exist_ok=True)
        fns = a.functions or metal.list_functions(lib or metal.default_metallib())
        rows = metal.native_regs(fns, lib or metal.default_metallib(), work, a.arch)
        if a.json:
            print(json.dumps(rows, indent=1))
            return
        print(f"{'function':44} {'GPRs':>4} {'halves':>6} {'spills':>6} {'instrs':>6} {'reg thr':>7} {'PSO thr':>7}")
        for r in rows:
            if "error" in r:
                print(f"{r['function'][:44]:44} error: {r['error']}")
                continue
            print(f"{r['function'][:44]:44} {r['gprs']:>4} {r['halves']:>6} {r['spill_ops']:>6} {r['instructions']:>6} "
                  f"{r['reg_max_threads']:>7} {r.get('pipeline_max_threads', '-'):>7}")
        print(f"arch {rows[0]['arch'] if rows else '-'}; reg thr = max threads / threadgroup allowed by the register count "
              f"(Apple 7 / 8 table); disassembly: {work}")
    elif a.what == "source":
        for fn in a.functions:
            loc = metal.find_source(fn)
            print(f"{fn}: {loc[0]}:{loc[1]}" if loc else f"{fn}: not found in kernels/gpu/*.metal")
            if loc and a.emit_air:
                out = Path(a.out or metal.tempdir()) / (loc[0].stem + ".ll")
                metal.compile_air_text(loc[0], out, "iphoneos" if a.iphone else "macosx")
                print(f"  textual AIR of {loc[0].name}: {out}")
    elif a.what in ("stats", "info", "native"):
        dev = None
        if a.iphone:
            from lokinfer.remote import RemoteDevice

            from .collect import _iphone_host

            if _phone_busy() and not a.force:
                raise SystemExit("bench_remote_models.py is using the iPhone right now; retry later (or --force)")
            dev = RemoteDevice.connect(_iphone_host(a.udid or localconfig.require("iphone_udid")), retries=8)
            if not dev.supports("gpu_inspect"):
                raise SystemExit("the LokiHost on the phone predates GPU_INSPECT: redeploy it (scripts/ios_deploy.sh)")
        inspect = (lambda fns, arc=None: metal.inspect_remote(dev, fns, arc)) if dev else \
            (lambda fns, arc=None: metal.inspect_local(fns, arc))
        try:
            if a.what == "info":
                print(json.dumps(inspect([])["device"], indent=1))
            elif a.what == "stats":
                info = inspect(a.functions or [])
                if a.json:
                    print(json.dumps(info, indent=1))
                    return
                d = info["device"]
                print(f"{d['name']} ({d.get('architecture', '?')}): max threadgroup memory {d['max_threadgroup_memory']} B, "
                      f"working set {d['recommended_max_working_set'] >> 20} MiB")
                print(f"{'function':40} {'maxThr/TG':>9} {'SIMD':>5} {'TG mem':>8} {'PSO ms':>8}")
                for f in info["functions"]:
                    if "error" in f:
                        print(f"{f['name'][:40]:40} error: {f['error']}")
                        continue
                    print(f"{f['name'][:40]:40} {f['max_total_threads_per_threadgroup']:>9} {f['thread_execution_width']:>5} "
                          f"{f['static_threadgroup_memory']:>8} {f['pipeline_create_ms']:>8.2f}")
            else:
                work = Path(a.out) if a.out else metal.tempdir()
                work.mkdir(parents=True, exist_ok=True)
                fns = a.functions or metal.list_functions(lib or metal.default_metallib())
                rows = metal.native_sizes(fns, inspect, work)
                if a.json:
                    print(json.dumps(rows, indent=1))
                    return
                print(f"{'function':40} {'arch':16} {'__compute B':>11} {'maxThr/TG':>9} {'TG mem':>8}")
                for r in rows:
                    print(f"{r['function'][:40]:40} {r.get('arch', '-'):16} {r.get('native_compute_bytes') or 0:>11} "
                          f"{r.get('max_total_threads_per_threadgroup', '-'):>9} {r.get('static_threadgroup_memory', '-'):>8}")
                print(f"native binaries (no public disassembler): {work}")
        finally:
            if dev:
                dev.close()


def cmd_devices(a) -> None:
    from .collect import _iphone_host

    try:
        from lokinfer import _lokinfer as _C

        d = json.loads(_C.gpu_inspect(["add_f32"], ""))["device"]
        print(f"mac-gpu: {d['name']} ({d.get('architecture')}) ok")
    except Exception as e:  # noqa: BLE001
        print(f"mac-gpu: unavailable ({e})")
    print("mac-cpu: ok")
    if _phone_busy():
        print("iphone: busy (bench_remote_models.py is running)")
        return
    from lokinfer.remote import RemoteDevice, RemoteError

    host = _iphone_host(a.udid or localconfig.require("iphone_udid"))
    try:
        with RemoteDevice.connect(host, retries=2, timeout=5) as dev:
            print(f"iphone: {host} {json.dumps(dev.info)}")
            print("  profiling:", "yes" if dev.supports("profile") else "NO (redeploy LokiHost: scripts/ios_deploy.sh)")
    except (RemoteError, OSError) as e:
        print(f"iphone: unreachable at {host} ({e}); start it with scripts/ios_deploy.sh")


def prof_lokinfer(argv: list[str], prog: str = "prof-lokinfer") -> None:
    if argv[:1] == ["torch"]:  # `prof-lokinfer torch ...` == `prof-torch ...`
        return prof_torch(argv[1:])
    ap = argparse.ArgumentParser(prog=prog, description="Profile lokinfer models on Mac CPU/GPU and iPhone CPU/GPU "
                                 "(docs/profiling.md).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def model_args(p, devices=DEVICE_CHOICES):
        p.add_argument("model", help="kokoro, mnist, resnet18, mobilenet_v2, dcgan_g, dcgan_d, gpt2, or a .lkm path")
        p.add_argument("--device", "-d", default="mac-cpu", help=f"{', '.join(devices)} (run: also 'all' or a,b)")
        p.add_argument("--case", "-c", help="input case (default: the model's dashboard case)")
        p.add_argument("--inputs", help=".npz with the arguments of a .lkm model")
        p.add_argument("--udid", help="iPhone UDID (default $LOKINFER_IPHONE or the test phone)")
        p.add_argument("--force", action="store_true", help="use the phone even if a bench is running")

    p = sub.add_parser("run", help="profile a model: per-kernel table, GPU timestamps, IR per pass, memory, report")
    model_args(p)
    p.add_argument("--iters", type=int, default=10, help="profiled calls (after the timed ones; the kernel tables use the quiet ones, within 5 %% of the fastest)")
    p.add_argument("--runs", type=int, default=10, help="min timed calls for the e2e number")
    p.add_argument("--min-time", type=float, default=2.0, help="min seconds of timed calls")
    p.add_argument("--serialize", action="store_true", help="commit + wait after each GPU kernel (no overlap)")
    p.add_argument("--dispatch-times", action="store_true",
                   help="also a GPU timestamp after every dispatch: per-dispatch times in the Metal dispatches table "
                        "(kernels with several dispatches, e.g. audio_cnn; Mac)")
    p.add_argument("--no-ir", action="store_true", help="skip the IR-per-pass dump")
    p.add_argument("--open", action="store_true", help="open the report in mlogs-viewer")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("overhead", help="runtime overhead at full speed (command-buffer GPU times; no per-kernel "
                       "timestamps): GPU start latency, busy, gaps, tail; --ab alternates runtime-setting variants")
    model_args(p)
    p.add_argument("--calls", type=int, default=50, help="calls per round and variant")
    p.add_argument("--rounds", type=int, default=4, help="rounds (variants alternate within each)")
    p.add_argument("--set", action="append", default=[], help="k=v runtime setting for every variant (repeatable)")
    p.add_argument("--ab", action="append", default=[], help="a variant: k=v[,k=v] (repeatable; A = no change)")
    p.set_defaults(fn=cmd_overhead)

    p = sub.add_parser("tune", help="autotune runtime / kernel settings: the cartesian product of --grid values as "
                       "alternating variants in one process (overhead protocol), ranked by e2e")
    model_args(p)
    p.add_argument("--grid", action="append", default=[], help="key=v1,v2,... (repeatable; values of one setting)")
    p.add_argument("--set", action="append", default=[], help="k=v for every variant (repeatable)")
    p.add_argument("--calls", type=int, default=20, help="calls per round and variant")
    p.add_argument("--rounds", type=int, default=4)
    p.set_defaults(fn=cmd_tune)
    p = sub.add_parser("autotune", help="autotune settings on a workload (docs/autotuning.md): strategies explicit / "
                                        "grid / local / random under a time budget, or a per-shape --sweep -> rule")
    p.add_argument("workload", help="model:<target> (whole model; --shape case=...) or an op workload "
                                    "(qwen3asr_w12_layer; --shape rows=N)")
    p.add_argument("--device", "-d", default="mac-gpu", help="mac-gpu, iphone-gpu, ...")
    p.add_argument("--shape", action="append", help="k=v shape parameters of the workload (repeatable)")
    p.add_argument("--strategy", default="explicit", choices=["explicit", "grid", "local", "random"])
    p.add_argument("--space", action="append", help="setting=v1,v2,... (repeatable; grid / local / random)")
    p.add_argument("--base", help="k=v,k2=v2: the starting / reference config (--sweep: settings fixed for every candidate)")
    p.add_argument("--config", action="append", help="k=v,k2=v2: one explicit candidate (repeatable)")
    p.add_argument("--random", type=int, default=24, help="random: configs to sample")
    p.add_argument("--sweep", help="var=v1,v2,...: the explicit --choices of --setting at each shape value -> a rule")
    p.add_argument("--setting", help="--sweep: the setting the rule is for")
    p.add_argument("--case-template", help="--sweep on a model:<target>: the case per value, e.g. 'decode C={C}'")
    p.add_argument("--choices", help="--sweep: comma-separated choices")
    p.add_argument("--budget-min", type=float, default=10.0, help="wall-time budget in minutes (the plan shrinks)")
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--calls", type=int, default=10)
    p.add_argument("--apply", metavar="MODEL", help="write the result into models/MODEL/runtime_options.json")
    p.set_defaults(fn=cmd_autotune)

    p = sub.add_parser("counters", help="per-kernel GPU counters (ncu-like): one op of the kernel bench's case list "
                       "repeated in a loop under the Metal GPU Counters instrument (Mac GPU)")
    p.add_argument("case", help="a case name of bench/kernels/bench_f16_fused_gpu.py, e.g. 'gemm qkv M=401 [2048x4096]'")
    p.add_argument("--time-limit", default="2s", help="recording length (xctrace syntax)")
    p.set_defaults(fn=cmd_counters)

    p = sub.add_parser("ls", help="list profile runs")
    p.set_defaults(fn=cmd_ls)
    p = sub.add_parser("compare", help="compare two runs (ids or paths): e2e, categories, kernels")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--top", type=int, default=30)
    p.add_argument("--open", action="store_true", help="open the side-by-side view in mlogs-viewer")
    p.set_defaults(fn=cmd_compare)
    p = sub.add_parser("report", help="(re)generate a run's report.html")
    p.add_argument("run")
    p.set_defaults(fn=cmd_report)

    p = sub.add_parser("trace", help="record an Instruments trace with xctrace (Mac process or LokiHost on the iPhone)")
    model_args(p)
    p.add_argument("--template", "-t", default="metal",
                   help="metal (Metal System Trace), gpu-counters, time (Time Profiler), cpu-counters, system, or a "
                        "template name")
    p.add_argument("--time-limit", default="10s", help="recording length (xctrace syntax: 10s, 1m)")
    p.set_defaults(fn=cmd_trace)

    p = sub.add_parser("sample", help="CPU call-stack sampling of a Mac run with sample(1)")
    model_args(p, ["mac-cpu", "mac-gpu"])
    p.add_argument("--seconds", type=int, default=5)
    p.set_defaults(fn=cmd_sample)

    p = sub.add_parser("metal", help="shader / pipeline tools: list, air, air-stats, source, stats, native, regs, info")
    p.add_argument("what", choices=["list", "air", "air-stats", "source", "stats", "native", "regs", "info"])
    p.add_argument("--arch", help="regs: native target (default: this Mac's GPU, e.g. applegpu_g14s)")
    p.add_argument("functions", nargs="*")
    p.add_argument("--metallib", help="metallib to read (default: the Python package's)")
    p.add_argument("--iphone", action="store_true", help="stats / native / info from the iPhone (remote executor)")
    p.add_argument("--udid")
    p.add_argument("--json", action="store_true")
    p.add_argument("--emit-air", action="store_true", help="source: also recompile the file to textual AIR (metal -S)")
    p.add_argument("--out", help="output directory (native binaries, AIR)")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_metal)

    sub.add_parser("torch", help="same as prof-torch (PyTorch reference profile): prof-lokinfer torch MODEL ...")
    p = sub.add_parser("devices", help="check which devices can be profiled")
    p.add_argument("--udid")
    p.set_defaults(fn=cmd_devices)

    p = sub.add_parser("_workload", help=argparse.SUPPRESS)
    p.add_argument("model")
    p.add_argument("--device", default="mac-cpu")
    p.add_argument("--case")
    p.add_argument("--inputs")
    p.set_defaults(fn=cmd_workload)

    a = ap.parse_args(argv)
    a.fn(a)


# -------------------------------------------------------------------------------------------------- prof-torch

def prof_torch(argv: list[str]) -> None:
    from .targets import REGISTRY

    ap = argparse.ArgumentParser(prog="prof-torch", description="Profile the PyTorch reference of a lokinfer model "
                                 "(same inputs) into the prof-lokinfer run format.")
    ap.add_argument("model", help=", ".join(REGISTRY))
    ap.add_argument("--device", "-d", default="cpu", choices=["cpu", "mps"])
    ap.add_argument("--case", "-c")
    ap.add_argument("--iters", type=int, default=3, help="per-op profiled calls")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--min-time", type=float, default=2.0)
    ap.add_argument("--open", action="store_true")
    ap.add_argument("--compare", help="after profiling, print a comparison with this lokinfer run id")
    a = ap.parse_args(argv)
    from .torch_prof import profile_torch

    d = profile_torch(a.model, a.device, a.case, iters=a.iters, runs=a.runs, min_time=a.min_time)
    if a.compare:
        cmd_compare(argparse.Namespace(a=a.compare, b=str(d), top=30, open=a.open))
    elif a.open:
        from .viewer import DEFAULT_PORT, ensure_server, url_for

        ensure_server(d.parent, DEFAULT_PORT)
        url = url_for(DEFAULT_PORT, d.name)
        print(url)
        _open(url)


def _kv(items: list[str]) -> dict:
    out = {}
    for it in items:
        for kv in it.split(","):
            if kv:
                k, _, v = kv.partition("=")
                out[k.strip()] = v.strip()
    return out


def cmd_overhead(a) -> None:
    from .overhead import run_overhead
    from . import overhead as _ov

    _ov.INPUTS = getattr(a, "inputs", None)

    print(f"[prof-lokinfer] overhead {a.model} case={a.case or '(default)'} on {a.device}: {a.rounds} rounds x "
          f"{a.calls} calls per variant")
    run_overhead(a.model, a.device, a.case, calls=a.calls, rounds=a.rounds, base=_kv(a.set),
                 variants=[_kv([v]) for v in a.ab])


def cmd_tune(a) -> None:
    import itertools
    import json

    from .overhead import run_overhead

    axes = []
    for g in a.grid:
        k, _, vs = g.partition("=")
        axes.append([(k.strip(), v.strip()) for v in vs.split(",") if v.strip()])
    combos = [dict(c) for c in itertools.product(*axes)] if axes else [{}]
    print(f"[prof-lokinfer] tune {a.model} case={a.case or '(default)'} on {a.device}: {len(combos)} variants x "
          f"{a.rounds} rounds x {a.calls} calls (A = the first combination)")
    out = run_overhead(a.model, a.device, a.case, calls=a.calls, rounds=a.rounds, base={**_kv(a.set), **combos[0]},
                       variants=combos[1:])
    rows = sorted(out["variants"].items(), key=lambda kv: kv[1].get("e2e", 1e9))
    best = rows[0][1]
    print("  ranking (e2e median):")
    for name, v in rows:
        diff = 100.0 * (v["e2e"] / best["e2e"] - 1.0)
        opts = {k: x for k, x in v["options"].items() if any(k == ax[0][0] for ax in axes)}
        print(f"    {name}: {v['e2e'] * 1e3:9.3f} ms  +{diff:5.1f} %  {opts}")
    print("  best as a runtime_options.json entry:", json.dumps({k: x for k, x in best["options"].items()}))


def cmd_autotune(a) -> None:
    """prof-lokinfer autotune (docs/autotuning.md)."""
    try:  # long runs go to log files: line-buffer so they can be watched (CLAUDE.md long-job rule)
        sys.stdout.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):
        pass
    from .. import tune as T
    from ..tune import store

    def kv(items):
        out = {}
        for it in items or []:
            for part in it.split(","):
                if part.strip():
                    k, _, v = part.partition("=")
                    out[k.strip()] = v.strip()
        return out
    shape = kv(a.shape)
    base = kv([a.base] if a.base else [])
    configs = [kv([c]) for c in (a.config or [])]
    space = T.Space.parse(a.space or [])
    budget = a.budget_min * 60.0
    print(f"[prof-lokinfer] autotune {a.workload} on {a.device}: strategy {a.strategy if not a.sweep else 'sweep'}, "
          f"budget {a.budget_min:g} min")
    if a.sweep:
        var, _, vs = a.sweep.partition("=")
        if not a.setting or not a.choices:
            raise SystemExit("--sweep needs --setting and --choices")
        rule = T.sweep(a.workload, a.device, var, [v for v in vs.split(",") if v], setting=a.setting,
                       choices=[c for c in a.choices.split(",") if c], budget_s=budget, rounds=a.rounds,
                       calls=a.calls, case_template=a.case_template, shape=shape, fixed=base)
        store.record(a.device, {"workload": a.workload, "sweep": a.sweep, "setting": a.setting, "rule": rule})
        if a.apply:
            p = store.apply_setting(a.apply, a.device, a.setting, rule, f"prof-lokinfer autotune --sweep {a.sweep}")
            print(f"  wrote {a.setting} = {rule!r} to {p}")
        return
    res = T.tune(a.workload, a.device, shape=shape, strategy=a.strategy, space=space, base=base, configs=configs,
                 budget_s=budget, rounds=a.rounds, calls=a.calls, n_random=a.random)
    print("  best as a runtime_options.json entry:", json.dumps(res[0].config))
    if a.apply:
        for k, v in res[0].config.items():
            store.apply_setting(a.apply, a.device, k, v, f"prof-lokinfer autotune ({a.strategy})")
        print(f"  wrote {res[0].config} to models/{a.apply}/runtime_options.json [{a.device}]")


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        raise SystemExit("usage: python -m lokinfer.prof.cli {prof-lokinfer-legacy|prof-lokinfer|prof-minfer|prof-torch|mlogs-viewer} ...")
    prog, rest = argv[0], argv[1:]
    if prog in ("prof-lokinfer", "prof-lokinfer-legacy", "prof-minfer"):
        prof_lokinfer(rest, prog)
    elif prog == "prof-torch":
        prof_torch(rest)
    elif prog == "mlogs-viewer":
        from .viewer import main as viewer_main

        viewer_main(rest)
    else:
        raise SystemExit(f"unknown tool {prog}")


if __name__ == "__main__":
    main()
