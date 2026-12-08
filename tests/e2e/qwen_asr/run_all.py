"""The whole Qwen3-ASR E2E test in one command (S5): prepare -> every backend -> compare -> PASS / FAIL (exit 0 / 1).

    .venv/bin/python tests/e2e/qwen_asr/run_all.py [--run NAME] [--recordings DIR] [--long] [--redo] [--no-ios]

Backends run in order under their locks (python, python_b, mac_gpu under /tmp/lokinfer-bigmodel.lock; ios_gpu under
/tmp/lokinfer-phone.lock, concurrently with the Mac backends: different machines, different locks). Done items are
skipped (a rerun resumes); --redo reruns every backend. --no-ios skips the phone (the verdict then FAILS: both devices
are required). Fully automatic: no page to read for the verdict (page.py stays for browsing a run).
"""
import datetime
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PY = str(ROOT / ".venv" / "bin" / "python")
LOCK = str(ROOT / "scripts" / "lk-lock")


def arg(argv, flag, default=None):
    return argv[argv.index(flag) + 1] if flag in argv else default


def step(cmd, lock=None, wait=True):
    full = ([LOCK, lock] if lock else []) + cmd
    print("$", " ".join(cmd), flush=True)
    env = {"PYTHONPATH": str(ROOT), "PYTHONUNBUFFERED": "1"}
    import os
    p = subprocess.Popen(full, cwd=HERE, env={**os.environ, **env})
    return p.wait() if wait else p


def main():
    argv = sys.argv[1:]
    run = arg(argv, "--run", datetime.date.today().isoformat())
    prep = [PY, "prepare.py", "--run", run] + (["--long"] if "--long" in argv else [])
    if arg(argv, "--recordings"):
        prep += ["--recordings", arg(argv, "--recordings")]
    if step(prep):
        sys.exit("prepare failed")
    redo = ["--redo"] if "--redo" in argv else []
    ios = None
    if "--no-ios" not in argv:
        ios = step([PY, "run_backend.py", "ios_gpu", "--run", run] + redo, "/tmp/lokinfer-phone.lock", wait=False)
    failed = [b for b in ("python", "python_b", "mac_gpu")
              if step([PY, "run_backend.py", b, "--run", run] + redo, "/tmp/lokinfer-bigmodel.lock")]
    if ios is not None and ios.wait():
        failed.append("ios_gpu")
    if failed:
        print(f"backend(s) failed: {failed}", flush=True)
    sys.exit(step([PY, "compare.py", "--run", run]))


if __name__ == "__main__":
    main()
