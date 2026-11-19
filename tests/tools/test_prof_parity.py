"""prof-lokinfer (Rust) vs prof-lokinfer-legacy (Python): the same inputs give the same bytes (docs/prof-lokinfer.md
"Parity contract"). Runs the Rust binary's hidden `_analysis` entry point on the analysis fixtures and, when the repo has
recorded runs in prof-runs/, on a sample of them; plus the commands that need no device (ls, compare, report, metal
list / air-stats / source, the viewer's JSON). Skipped when cargo is missing.

The full cargo suite (pyfmt, stats, MT19937, analysis, metal parsers, tuner) runs with
    cd tools/prof-lokinfer-rs && CARGO_TARGET_DIR=../../build/prof-lokinfer cargo test
"""
import copy
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from lokinfer.prof import analysis as A
from lokinfer.prof import collect, report, viewer

from test_prof_analysis import FINAL_IR, RAW, meta

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "tools" / "prof-lokinfer"  # the Rust tool; the Python one is prof-lokinfer-legacy
RUNS = ROOT / "prof-runs"

pytestmark = pytest.mark.skipif(shutil.which("cargo") is None, reason="cargo not installed")


def v2(*args, input=None):
    r = subprocess.run([str(V2), *args], input=input, capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    return r.stdout


def v2_analysis(req: dict):
    return v2("_analysis", input=json.dumps(req))


def py_json(x) -> str:
    return json.dumps(x, indent=1) + "\n"


def scratch_of(raw):
    return {n: k for n in {o[1] for o in raw.get("ops", [])} if (k := A._scratch_results(n))}


def _build_both(raw, m, e2e, passes=None):
    py = A.build_run(copy.deepcopy(raw), meta=m, e2e_ms=e2e, ir_passes=copy.deepcopy(passes) if passes else None)
    rs = v2_analysis({"fn": "build_run", "raw": raw, "meta": m, "e2e_ms": e2e, "ir_passes": passes,
                      "scratch": scratch_of(raw)})
    return py_json(py), rs


def test_build_run_fixture():
    passes = [{"name": "source", "text": "x\n", "file": "ir/00.mlir"},
              {"name": "hoist-init", "text": FINAL_IR, "file": "ir/01.mlir"}]
    for e2e, ps in (([1.0], None), ([1.2, 0.9, 1.05, 1.1], passes), ([], None)):
        py, rs = _build_both(RAW, meta(), e2e, ps)
        assert rs == py


def test_build_run_quiet_calls_and_peaks():
    raw = copy.deepcopy(RAW)
    base = raw["calls"][1]
    calls = []
    for i, scale in enumerate([1.0, 1.02, 1.5, 1.01, 1.3]):
        c = copy.deepcopy(base)
        c["call"], c["total_ns"] = i, int(base["total_ns"] * scale)
        c["kernels"] = [k[:3] + [int(k[3] * scale) if k[3] >= 0 else -1, int(k[4] * scale) if k[4] >= 0 else -1]
                        + k[5:] for k in c["kernels"]]
        calls.append(c)
    raw["calls"] = calls
    for dev in ("mac-gpu", "iPhone GPU", "Mac CPU", "nowhere"):
        py, rs = _build_both(raw, {"device": dev}, [0.9, 0.95, 0.91])
        assert rs == py, dev


def test_build_run_recorded_runs():
    dirs = sorted(RUNS.glob("*-lokinfer-*"))[::25] if RUNS.is_dir() else []
    if not dirs:
        pytest.skip("no recorded runs in prof-runs/")
    for d in dirs:
        raw = json.loads((d / "raw_profile.json").read_text())
        old = json.loads((d / "run.json").read_text())
        m = {k: old[k] for k in ("id", "model", "model_key", "case", "device", "target", "backend", "created",
                                 "machine_state", "host", "settings", "files") if k in old}
        passes = [{"name": p["name"], "file": p["file"], "text": (d / p["file"]).read_text()}
                  for p in (old.get("ir") or {}).get("passes", []) if p.get("file") and (d / p["file"]).exists()]
        py, rs = _build_both(raw, m, [1.7, 1.31, 1.29, 1.5, 1.33], passes or None)
        assert rs == py, d.name


def test_torch_run_notes_and_summary_lines(tmp_path):
    events = []
    for call in range(3):
        events += [{"call": call, "name": "aten::convolution", "device": "cpu", "t0": 0, "t1": 400_000 + call,
                    "shapes": "f32[1,2]", "module": "Conv1d", "category": "conv"},
                   {"call": call, "name": "aten::mul", "device": "mps", "t0": 400_000, "t1": 450_000, "module": "LSTM",
                    "category": "lstm", "lane": "gpu"},
                   {"call": call, "name": "aten::mul", "device": "cpu", "t0": 450_000, "t1": 470_000}]
    m = meta(device="Mac CPU", backend="cpu")
    tr = A.build_torch_run(events, meta=m, e2e_ms=[0.5, 0.52, 0.49], ncalls=3)
    assert v2_analysis({"fn": "build_torch_run", "events": events, "meta": m, "e2e_ms": [0.5, 0.52, 0.49],
                        "ncalls": 3}) == py_json(tr)
    run = A.build_run(copy.deepcopy(RAW), meta={**meta(), "machine_state": {"low_power_mode": True, "thermal": "fair",
                                                                            "power": "battery"}}, e2e_ms=[0.5])
    assert json.loads(v2_analysis({"fn": "notes_for", "run": run})) == collect.notes_for(run)
    collect_lines = json.loads(v2_analysis({"fn": "summary_lines", "run": run, "run_dir": str(tmp_path)}))
    s = run["summary"]
    lines = [f"  e2e median {s['e2e_ms']['median']:.3f} ms (p10 {s['e2e_ms']['p10']:.3f}, p90 "
                 f"{s['e2e_ms']['p90']:.3f}, n={s['e2e_ms']['n']}); profiled call {s['profiled_ms']['median']:.3f} ms"]
    assert collect_lines[0] == lines[0] and collect_lines[-1] == f"  -> {tmp_path}"


def _rows_by_key(c):
    """compare_runs with Python's set-order ties normalized (v2 orders ties deterministically)."""
    c = dict(c)
    c["categories"] = sorted(c["categories"], key=lambda r: (-max(r["a_ms"], r["b_ms"]), r["category"]))
    c["kernels"] = sorted(c["kernels"], key=lambda r: (-max(r["a_ms"] or 0, r["b_ms"] or 0), r["name"]))
    return c


def test_compare_runs():
    a = A.build_run(copy.deepcopy(RAW), meta=meta(), e2e_ms=[1.0])
    b = A.build_run(copy.deepcopy(RAW), meta=meta(id="u", device="iPhone GPU"), e2e_ms=[1.3])
    for x, y in ((a, b), (a, a), (b, a)):
        rs = json.loads(v2_analysis({"fn": "compare_runs", "a": x, "b": y}))
        assert _rows_by_key(rs) == _rows_by_key(A.compare_runs(x, y))


def test_report_and_viewer_json(tmp_path):
    d = tmp_path / "20990101-000000-lokinfer-m-mac-gpu-c"
    (d / "ir").mkdir(parents=True)
    (d / "ir" / "01.mlir").write_text(FINAL_IR + "</script>\n")
    run = A.build_run(copy.deepcopy(RAW), meta={**meta(id=d.name, model="M <b>"), "created": "2099-01-01T00:00:00"},
                      e2e_ms=[1.0], ir_passes=[{"name": "hoist-init", "text": FINAL_IR, "file": "ir/01.mlir"}])
    (d / "run.json").write_text(json.dumps(run, indent=1))
    py_html = report.render(report.bundle(d))
    v2("report", str(d))
    assert (d / "report.html").read_text() == py_html
    # the viewer's /api/runs, /api/compare and a run file, served by v2 on a free port
    import socket
    import time
    import urllib.request

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    p = subprocess.Popen([str(V2), "viewer", "--foreground", "--port", str(port), "--dir", str(tmp_path)],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        def get(path):
            for _ in range(100):
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=2) as r:
                        return r.read().decode()
                except OSError:
                    time.sleep(0.05)
            raise AssertionError(path)
        assert get("/api/runs") == json.dumps(viewer.list_runs(tmp_path))
        assert get(f"/api/run/{d.name}/file/ir/01.mlir") == (d / "ir" / "01.mlir").read_text()
        cmp = json.loads(get(f"/api/compare?a={d.name}&b={d.name}"))
        assert _rows_by_key(cmp) == _rows_by_key(A.compare_runs(run, run))
    finally:
        p.terminate()
        p.wait()


def test_cli_ls_and_compare():
    if not RUNS.is_dir() or len(list(RUNS.glob("*-lokinfer-*"))) < 2:
        pytest.skip("no recorded runs in prof-runs/")

    def py(*args):
        r = subprocess.run([str(ROOT / "tools" / "prof-lokinfer-legacy"), *args], capture_output=True, text=True, cwd=ROOT)
        return "".join(l for l in r.stdout.splitlines(True)
                       if not l.startswith(("ninja:", "-- ", "Running cmake")))
    assert v2("ls") == py("ls")
    a, b = [d.name for d in sorted(RUNS.glob("*-lokinfer-*"))[-2:]]
    assert v2("compare", a, b, "--top", "40") == py("compare", a, b, "--top", "40")


def test_cli_argument_errors():
    r = subprocess.run([str(V2), "run"], capture_output=True, text=True)
    assert r.returncode == 2 and "error: the following arguments are required: model" in r.stderr
    r = subprocess.run([str(V2), "autotune", "w", "--strategy", "bogus"], capture_output=True, text=True)
    assert r.returncode == 2 and "invalid choice: 'bogus'" in r.stderr
    r = subprocess.run([str(V2), "nope"], capture_output=True, text=True)
    assert r.returncode == 2
    assert "usage: prof-lokinfer" in subprocess.run([str(V2), "--help"], capture_output=True, text=True).stdout


def test_engine_hello_and_errors():
    p = subprocess.run([str(ROOT / ".venv" / "bin" / "python"), "-m", "lokinfer.prof.engine"], cwd=ROOT,
                       input='{"id": 1, "cmd": "hello"}\n{"id": 2, "cmd": "nope"}\n{"id": 3, "cmd": "exit"}\n',
                       capture_output=True, text=True)
    replies = [json.loads(l) for l in p.stdout.splitlines() if l.startswith('{"id"')]
    assert replies[0]["ok"] and replies[0]["lokinfer"] == "ok"
    assert not replies[1]["ok"] and "unknown engine command" in replies[1]["error"]
    assert replies[2] == {"id": 3, "ok": True}
