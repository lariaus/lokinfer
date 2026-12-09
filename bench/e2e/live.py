"""(bench/e2e/live.py) Live streaming profiling for speech-to-text models: the live-* scenarios (audio pushed at 1x
through the engine's streaming API in 100 ms blocks, every update gated against the reference trace).

Not part of the ranked results page (perf/e2e.html, user decision 2026-12-09): that page compares engines on identical
requests with TTFT / TPOT only. Live runs depend on pacing, chunking and the streaming algorithm, so they are a
profiling tool: per-update latency p50 / p90 / max, real-time margin (< 1 keeps up), worst lag and finalization
latency (end of the audio -> final text), printed per run and, with --record, kept in perf/e2e-live.json.

    PYTHONPATH=python:. .venv/bin/python bench/e2e/live.py --model qwen3-asr-1.7b [--device mac-gpu|iphone-gpu]
        [--scenarios live-10s,live-30s,live-2min] [--rounds 1 --repeats 3] [--lk-settings stream.window_reuse=0]
        [--record]

Related tools: Apple SpeechAnalyzer on the same pacing, information only (bench/e2e/speechanalyzer_live.py, writes
perf/e2e-live-info.json); a real microphone or a file at 1x from the CLI (build/lokinfer-transcribe --live / --mic);
per-update stage timings in the JSON output of `lokinfer-transcribe --live --format json`.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
    from bench.e2e import run
    args = sys.argv[1:]
    if "--live" not in args:
        args.append("--live")
    if not any(a.startswith("--rounds") for a in args):
        args += ["--rounds", "1"]
    sys.argv = [str(ROOT / "bench" / "e2e" / "run.py"), *args]
    run.main()
