"""No build outputs, caches or machine-local files are tracked (docs/git-hygiene.md)."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

FORBIDDEN = re.compile(
    r"(^|/)(build|build-[^/]*|target|DerivedData|__pycache__|\.pytest_cache|\.venv|\.cache|prof-runs|e2e-runs"
    r"|CMakeFiles|xcuserdata)/"
    r"|\.(o|a|dylib|so|pyc|metallib|air|ipa|lkm|trace)$"
    r"|(^|/)(CMakeCache\.txt|compile_commands\.json|lokinfer\.local\.json)$"
)


def test_no_build_outputs_tracked():
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.split("\n")
    bad = [f for f in files if f and FORBIDDEN.search(f)]
    assert not bad, f"{len(bad)} build / cache files tracked (docs/git-hygiene.md), e.g. {bad[:5]}"
