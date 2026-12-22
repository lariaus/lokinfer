"""A coding agent's real traffic through each server: pi (its own system prompt, tools, multi-turn history, parallel
tool calls) runs the same small coding tasks against lokinfer-server and llama-server; rounds alternate the engines so
both see the same machine. Per task: wall time, turns, task success (the task's own check), prompt / cached / output
tokens summed over the turns (pi's usage), the server's failed-request count.

    scripts/lk-lock /tmp/lokinfer-bigmodel.lock .venv/bin/python -m bench.server.pi_task --model mn5-mxfp4-128k \
        --engines lokinfer,llama --rounds 3 --thinking low --out /tmp/pi_task.jsonl

pi: LOKINFER_PI_BIN or PATH. Each task starts from fresh files in a temporary directory; the server is started once
per engine and round (load time not counted) and warmed with one short request. The outputs differ between engines
(greedy decoding of two engines splits at near-ties), so the turns are not identical: compare wall time per solved
task, and the per-turn numbers next to it.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from bench.server.concurrency import MODELS, W, engine_knobs

TASKS = {
    "fix-median": {
        "files": {
            "stats.py": "def mean(xs):\n    return sum(xs) / len(xs)\n\n\ndef median(xs):\n    s = sorted(xs)\n"
                        "    n = len(s)\n    mid = n // 2\n    if n % 2:\n        return s[mid]\n"
                        "    return s[mid] + s[mid - 1] / 2\n\n\ndef variance(xs):\n    m = mean(xs)\n"
                        "    return sum((x - m) ** 2 for x in xs) / len(xs)\n",
            "test_stats.py": "from stats import mean, median, variance\n\nassert mean([1, 2, 3, 4]) == 2.5\n"
                             "assert median([3, 1, 2]) == 2\nassert median([4, 1, 3, 2]) == 2.5\n"
                             "assert variance([2, 4, 4, 4, 5, 5, 7, 9]) == 4\nprint(\"all tests passed\")\n"},
        "prompt": "The tests in test_stats.py fail. Run them with: python3 test_stats.py. Find the bug in stats.py, "
                  "fix it with the edit tool, then run the tests again to confirm they pass.",
        "check": ["python3", "test_stats.py"]},
    "add-function": {
        "files": {
            "textutil.py": "def words(s):\n    return s.split()\n\n\ndef count_words(s):\n    return len(words(s))\n",
            "test_textutil.py": "from textutil import count_words\n\nassert count_words(\"a b  c\") == 3\n"
                                "print(\"ok\")\n"},
        "prompt": "In textutil.py add a function longest_word(s) that returns the longest word of s (the first one "
                  "on a tie, \"\" for an empty string). Add asserts for it to test_textutil.py, including the tie "
                  "and empty cases, then run python3 test_textutil.py and make sure it passes.",
        "check": ["python3", "-c", "from textutil import longest_word as f; assert f('ab abc xyz') == 'abc'; "
                                   "assert f('') == ''; assert f('aa bb') == 'aa'; import runpy; "
                                   "runpy.run_path('test_textutil.py')"]},
}


def run_pi(pi: str, base: str, model: str, ctx: int, thinking: str, task: dict, timeout: int) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        agent, work = Path(tmp) / "agent", Path(tmp) / "work"
        agent.mkdir()
        work.mkdir()
        (agent / "models.json").write_text(json.dumps({"providers": {"bench": {
            "baseUrl": f"{base}/v1", "api": "openai-completions", "apiKey": "local",
            "models": [{"id": model, "reasoning": thinking != "off", "input": ["text"], "contextWindow": ctx,
                        "maxTokens": 8192}]}}}))
        for name, text in task["files"].items():
            (work / name).write_text(text)
        cmd = [pi, "--provider", "bench", "--model", model, "--mode", "json", "--no-session", "--no-extensions",
               "--no-skills", "--no-context-files", "--no-prompt-templates", "--no-themes", "--offline",
               *(["--thinking", thinking] if thinking != "off" else []), "-p", task["prompt"]]
        t0 = time.time()
        try:
            p = subprocess.run(cmd, cwd=work, env={**os.environ, "PI_CODING_AGENT_DIR": str(agent)},
                               stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
            out, rc = p.stdout, p.returncode
        except subprocess.TimeoutExpired as ex:
            out = ex.stdout.decode() if isinstance(ex.stdout, bytes) else (ex.stdout or "")
            rc = None
        wall = time.time() - t0
        ok = subprocess.run(task["check"], cwd=work, capture_output=True).returncode == 0
    ev = []
    for line in out.splitlines():
        try:
            ev.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    turns = [e["message"] for e in ev if e.get("type") == "message_end" and e["message"]["role"] == "assistant"]
    u = [m.get("usage") or {} for m in turns]
    return {"rc": rc, "wall_s": round(wall, 1), "solved": ok, "turns": len(turns),
            "tool_calls": sum(1 for m in turns for c in m["content"] if c["type"] == "toolCall"),
            "errors": sum(1 for m in turns if m.get("errorMessage")),
            "input": sum(x.get("input", 0) for x in u), "cached": sum(x.get("cacheRead", 0) for x in u),
            "output": sum(x.get("output", 0) for x in u)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--engines", default="lokinfer,llama")
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--thinking", default="low", help="pi --thinking (off = no reasoning effort sent)")
    ap.add_argument("--timeout", type=int, default=900, help="per task (a hang guard)")
    ap.add_argument("--out", help="JSONL of every row")
    a = ap.parse_args()
    pi = os.environ.get("LOKINFER_PI_BIN") or shutil.which("pi")
    if not pi:
        raise SystemExit("pi not found: set LOKINFER_PI_BIN")
    sink = open(a.out, "a") if a.out else None
    engines = a.engines.split(",")
    rows = []
    for r in range(a.rounds):
        for name in engines if r % 2 == 0 else engines[::-1]:  # alternate the order (ABBA ...)
            eng = W.Engine()
            eng.load(a.model, engine_knobs(a.model, 1)[name])
            try:
                eng.generate([{"role": "user", "content": "Say hi."}], {}, 8, cold=False)  # warm-up, untimed
                base = f"http://{eng.host}:{eng.port}"
                for t in a.tasks.split(","):
                    row = {"round": r, "engine": name, "task": t,
                           **run_pi(pi, base, a.model, MODELS[a.model]["ctx"], a.thinking, TASKS[t], a.timeout)}
                    rows.append(row)
                    print(json.dumps(row), flush=True)
                    if sink:
                        sink.write(json.dumps({"model": a.model, **row}) + "\n")
                        sink.flush()
            finally:
                eng.quit()
    print("\nengine | task | solved | median wall s | turns (median) | output tokens (median)")
    for name in engines:
        for t in a.tasks.split(","):
            xs = [x for x in rows if x["engine"] == name and x["task"] == t]
            if not xs:
                continue
            med = lambda k: sorted(x[k] for x in xs)[len(xs) // 2]
            print(f"{name} | {t} | {sum(x['solved'] for x in xs)}/{len(xs)} | {med('wall_s')} | {med('turns')} | "
                  f"{med('output')}")


if __name__ == "__main__":
    sys.exit(main())
