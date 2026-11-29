import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import gc

import pytest


@pytest.fixture(scope="module", autouse=True)
def _collect_after_module():
    """Free a module's big models before the next module loads its own. Module-scoped fixtures (multi-GB GPU weights)
    are dropped at module teardown but sit in reference cycles until the garbage collector runs: 2026-11-29, after
    test_llama3.py the 8B 4-bit / Q4_K_M / Q8_0 modules found 26.75 GB still allocated and all 24 of their tests hit
    the GPU working-set limit. Autouse + module scope = set up first, torn down last (after the module's fixtures)."""
    yield
    gc.collect()
