"""(bench/e2e/speechanalyzer_live.py) Apple SpeechAnalyzer live rows (S7, information only: a different model, so never
ranked against lokinfer): each live scenario's audio (bench/e2e/scenarios.py LIVE_SCENARIOS) pushed at 1x in 100 ms
blocks through <baselines>/speechanalyzer-live (SpeechAnalyzer + SpeechTranscriber, volatile results on).

Per run: first result (ms from the first push), results per second of audio, finalization (end of the audio -> last
final result), word error rate of the joined finals vs the scenario's reference transcript (lower-cased, punctuation
stripped; information only). Writes perf/e2e-live-info.json (one entry per scenario, medians over the runs).

usage: PYTHONPATH=. .venv/bin/python bench/e2e/speechanalyzer_live.py [--runs 3] [--only live-10s,...]
Build the tool first: cd <baselines>/speechanalyzer-live && swift build -c release. The first run may download the
locale's speech assets and macOS may ask for the Speech Recognition permission."""
import argparse
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bench.e2e import scenarios as S  # noqa: E402

MODEL = "qwen3-asr-1.7b"


def baselines() -> Path:
    b = subprocess.run([str(ROOT / "scripts" / "lk-config"), "baselines_dir"], capture_output=True, text=True,
                       check=True).stdout.strip()
    return Path(b).expanduser()


def words(t: str) -> list[str]:
    return re.sub(r"[^\w' ]+", " ", t.lower()).split()


def wer(ref: str, hyp: str) -> float:
    r, h = words(ref), words(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / max(1, len(r))


def run_once(exe: Path, audio: Path) -> dict:
    p = subprocess.run([str(exe), str(audio), "--speed", "1", "--block-ms", "100"], capture_output=True, text=True)
    lines = [json.loads(x) for x in p.stdout.splitlines() if x.startswith("{")]
    if p.returncode or not lines or "error" in lines[-1] or not lines[-1].get("done"):
        raise RuntimeError((lines[-1].get("error") if lines else None) or p.stderr[-300:] or f"exit {p.returncode}")
    done, results = lines[-1], lines[:-1]
    finals = [r for r in results if r["final"]]
    return {"first_result_ms": done["first_result_ms"],
            "finalize_ms": (finals[-1]["t_ms"] - done["audio_end_ms"]) if finals else None,
            "results": len(results), "finals": len(finals), "text": done["text"], "wall_ms": done["wall_ms"],
            "audio_end_ms": done["audio_end_ms"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    exe = baselines() / "speechanalyzer-live" / ".build" / "release" / "speechanalyzer-live"
    if not exe.exists():
        sys.exit(f"{exe} not built (swift build -c release in {exe.parents[2]})")
    only = set(filter(None, a.only.split(",")))
    out = {"engine": "apple-speechanalyzer", "note": "information only: a different model, never ranked",
           "date": time.strftime("%Y-%m-%dT%H-%M-%S"), "scenarios": {}}
    for s in S.load(MODEL):
        if s.get("kind") != "live" or (only and s["id"] not in only):
            continue
        audio = S.audio_file(MODEL, s)
        runs = []
        for k in range(a.runs):
            r = run_once(exe, audio)
            r["wer"] = wer(s["ref_text"], r["text"])
            runs.append(r)
            print(f"{s['id']} run {k + 1}: first {r['first_result_ms']:.0f} ms, finalize {r['finalize_ms']} ms, "
                  f"{r['results']} results, WER vs ref {r['wer']:.3f}", flush=True)
            time.sleep(5)  # same short idle between runs as the bench's cool-downs (the GPU / ANE settle)
        med = lambda k: statistics.median(x[k] for x in runs if x[k] is not None)  # noqa: E731
        out["scenarios"][s["id"]] = {"seconds": s["seconds"], "first_result_ms": med("first_result_ms"),
                                     "finalize_ms": med("finalize_ms"), "results": med("results"),
                                     "wer_vs_ref": med("wer"), "text": runs[-1]["text"], "runs": runs}
    path = ROOT / "perf" / "e2e-live-info.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
