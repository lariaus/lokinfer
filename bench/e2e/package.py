"""Re-export a model's E2E package before a run.

The exported text model folder (~/.cache/lokinfer/models/<id>/*.skel) bakes the runtime_options.json of the export
time into its graphs; TextModel::load never reads the repo's options file. A package older than the latest tuning runs
the old options, silently: 2026-11-30 (Llama 3.1 8B, Mac: two recorded sessions on a stale package), 2026-12-10
(Llama 3.2 1B, iPhone: chat-short TTFT 69 ms instead of 31.5), 2026-12-20 (Gemma 4 26B, Mac: 6 of 23 options baked).
Every lokinfer E2E run re-exports first (a few seconds: the weight blobs are reused)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# model id -> exporter module + arguments
EXPORTERS = {
    "llama-3.2-1b-instruct": ("models.llama3.export_text", ["1b"]),
    "llama-3.1-8b-instruct": ("models.llama3.export_text", ["8b"]),
    "gemma-4-31b-it-qat-q4_0": ("models.gemma4.export_text", []),
    "gemma-4-26b-a4b-it-qat-q4_0": ("models.gemma4moe.export_text", []),
    "qwen3.8-27b-q5_k_m": ("models.qwen38.export_text", []),
    "qwen3-asr-1.7b": ("models.qwen3_asr.export", []),
}


def reexport(model: str) -> bool:
    """Re-export `model`'s package with the current runtime options; False when the model has no exporter."""
    if model not in EXPORTERS:
        return False
    mod, args = EXPORTERS[model]
    subprocess.run([sys.executable, "-m", mod, *args], check=True, stdout=subprocess.DEVNULL, cwd=ROOT,
                   env={**os.environ, "PYTHONPATH": f"{ROOT / 'python'}:{ROOT}"})
    print(f"re-exported {model} (current runtime options)", flush=True)
    return True
