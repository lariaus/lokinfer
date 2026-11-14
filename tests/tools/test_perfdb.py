"""bench/perfdb.py: which measurements may replace a recorded row (thermal, Low Power Mode, battery guards)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bench"))
import perfdb  # noqa: E402

NOMINAL_AC = {"low_power_mode": False, "power": "AC", "thermal": "nominal"}


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(perfdb, "DB", tmp_path / "results.json")
    return perfdb


def _value(db):
    return db.load()["entries"][0]["value"]


@pytest.mark.parametrize("state", [{**NOMINAL_AC, "power": "battery"}, {**NOMINAL_AC, "low_power_mode": True},
                                   {**NOMINAL_AC, "thermal": "serious"}],
                         ids=["battery", "lpm", "hot"])
def test_degraded_run_never_replaces_a_faster_row(db, state):
    assert db.record("M", "Mac GPU", "enc 30s", "lokinfer fused", 52.0, state=NOMINAL_AC)
    assert not db.record("M", "Mac GPU", "enc 30s", "lokinfer fused", 63.0, state=state)
    assert _value(db) == 52.0
    # faster despite the degraded state: a real improvement, recorded
    assert db.record("M", "Mac GPU", "enc 30s", "lokinfer fused", 50.0, state=state)
    assert _value(db) == 50.0


def test_battery_row_is_replaced_by_ac(db):
    assert db.record("M", "Mac GPU", "enc 30s", "lokinfer fused", 63.0, state={**NOMINAL_AC, "power": "battery"})
    assert db.record("M", "Mac GPU", "enc 30s", "lokinfer fused", 70.0, state=NOMINAL_AC)  # AC always wins
    assert _value(db) == 70.0



def test_summary_json_is_written_with_every_record(db):
    """perf/summary.json (the dashboard's derived data) is rewritten on every save: wins per device / model and each
    card's newest measured_at."""
    db.record("M", "Mac GPU", "c1", "lokinfer fused", 1.0, state=NOMINAL_AC, measured_at="2026-11-10T10:00:00")
    db.record("M", "Mac GPU", "c1", "MLX", 2.0, state=NOMINAL_AC, measured_at="2026-11-11T09:00:00")
    db.record("M", "Mac GPU", "c2", "lokinfer fused", 3.0, state=NOMINAL_AC, measured_at="2026-11-09T10:00:00")
    db.record("M", "Mac GPU", "c2", "MLX", 2.5, state=NOMINAL_AC, measured_at="2026-11-09T10:00:00")
    db.record("M", "Mac GPU", "c3", "lokinfer fused", 3.0, state=NOMINAL_AC, measured_at="2026-11-09T10:00:00")
    import json
    s = json.loads(db.DB.with_name("summary.json").read_text())
    assert s["total"] == {"won": 1, "total": 2} and s["measurements"] == 5
    assert {"device": "Mac GPU", "won": 1, "total": 2} in s["devices"]
    assert s["models"] == [{"section": "models", "model": "M", "won": 1, "total": 2}]
    assert s["card_updated"]["M|Mac GPU"] == "2026-11-11T09:00:00" and s["last_update"] == "2026-11-11T09:00:00"

    rows = {r["case"]: r for r in s["configs"]["M"]}
    assert rows["c1"]["status"] == "best" and rows["c1"]["speedup_pct"] == 100.0 and rows["c1"]["reference_impl"] == "MLX"
    assert rows["c2"]["status"] == "slow" and rows["c2"]["speedup_pct"] == -16.7
    assert rows["c3"]["status"] == "none" and rows["c3"]["reference"] is None
