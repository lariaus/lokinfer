"""docs/results/*.md are generated from the result pages' data by the pages' own code (scripts/results_md.js) and
never edited by hand: they must match what the script produces from the current perf/ data."""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.local_only
@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node (scripts/results_md.js)")
def test_results_markdown_up_to_date():
    r = subprocess.run(["node", str(ROOT / "scripts" / "results_md.js"), "--check"], capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
