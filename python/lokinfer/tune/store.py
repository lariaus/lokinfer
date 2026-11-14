"""Tuning results log: perf/tuning/<device>.jsonl, one JSON record per tuning run (what was searched, every measured
config's median, the winner, the plan, the machine state), and the per-model tuned settings
(models/<model>/runtime_options.json) that the runtime reads."""
from __future__ import annotations

import datetime
import json
import platform
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def record(device: str, entry: dict) -> Path:
    p = ROOT / "perf" / "tuning" / f"{device}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    entry = {"at": datetime.datetime.now().isoformat(timespec="seconds"), "host": platform.machine(), **entry}
    with p.open("a") as f:
        f.write(json.dumps(entry) + "\n")
    return p


def history(device: str) -> list[dict]:
    p = ROOT / "perf" / "tuning" / f"{device}.jsonl"
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def apply_setting(model: str, device: str, key: str, value: str, why: str) -> Path:
    """Writes one tuned setting into models/<model>/runtime_options.json for the device (with a '_why_<key>' note)."""
    p = ROOT / "models" / model / "runtime_options.json"
    data = json.loads(p.read_text()) if p.exists() else {}
    entry = data.setdefault(device, {})
    entry[key] = value
    entry[f"_why_{key}"] = why
    p.write_text(json.dumps(data, indent=1) + "\n")
    return p
