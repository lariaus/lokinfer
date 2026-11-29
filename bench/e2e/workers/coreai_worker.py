"""Core AI E2E worker (bench/e2e/README.md protocol): a launcher for the Swift CLI that speaks the protocol itself.

The CLI (`coreai-e2e`, Apple's coreai-models engine layer: EngineFactory + the coreai-pipelined engine) and the
exported Core AI bundles live in the baselines checkout (`scripts/lk-config baselines_dir`), not in lokinfer:
  <baselines>/llama3-coreai-e2e     SwiftPM package (`swift build -c release`), shared core with the iOS harness app
  <baselines>/coreai-models         Apple's coreai-models checkout (the commit goes into the reported version)
  <baselines>/models/llama3/coreai  bundles, one per model (`bundle` in coreai.knobs.json)
Details doc "E2E Text Models results Dashboard" (Harness adapters: Core AI) has the method.
"""
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "python"))


def main():
    from lokinfer import localconfig
    base = Path(localconfig.require("baselines_dir"))
    exe = base / "llama3-coreai-e2e" / ".build" / "release" / "coreai-e2e"
    if not exe.exists():
        sys.exit(f"coreai worker: {exe} not built (cd {exe.parents[2]} && swift build -c release)")
    sha = subprocess.run(["git", "-C", str(base / "coreai-models"), "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip() or "unknown"
    version = f"coreai-models {sha}, macOS {platform.mac_ver()[0]}"
    os.execv(str(exe), [str(exe), "--bundles", str(base / "models" / "llama3" / "coreai"), "--version", version])


if __name__ == "__main__":
    main()
