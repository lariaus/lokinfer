"""Interleaved A/B of runtime settings on the iPhone GPU (Qwen3-ASR), one bench_qwen3asr_iphone.py process per variant
and round (each case waits for the phone's thermal state to be nominal). Prints median-of-rounds per case.
usage: .venv/bin/python bench/llama_compare/iphone_setting_ab.py ROUNDS "decode 2s,decode 30s" base \
           ks8x1=f16.gemv_nk=ks8x1 rmsi=f16.gemv_nk=ks8x1,f16.rms_gemv_fused=2 ...
(variant = NAME=key=value[,key=value...]; "base" = the device's tuned settings)."""
import collections, re, statistics, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
rounds, cases, variants = int(sys.argv[1]), sys.argv[2].split(","), sys.argv[3:]
res = collections.defaultdict(list)
for r in range(rounds):
    for v in variants:
        name, _, spec = v.partition("=")
        cmd = ["scripts/lk-lock", "/tmp/lokinfer-phone.lock", "scripts/lk-lock", "/tmp/lokinfer-bigmodel.lock",
               ".venv/bin/python", "-u", "bench/models/bench_qwen3asr_iphone.py", "--device", "gpu", "--case", *cases]
        if spec:
            cmd += ["--set", *spec.split(",")]
        # stderr kept (2026-12-07: a variant's run came back with no result and no reason)
        p = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        out = p.stdout + (f"\n[exit {p.returncode}]" if p.returncode else "")
        got = re.findall(r"iPhone GPU (\w+ \d+s): ([0-9.]+) ms", out)
        if not got:
            print(f"{name}: no result\n{out[-800:]}", flush=True)
        for c, t in got:
            res[(c, name)].append(float(t))
        print(f"round {r + 1} {name}: " + ", ".join(f"{c} {t}" for c, t in got), flush=True)
names = [v.partition("=")[0] for v in variants]
for c in cases:
    b = statistics.median(res[(c, names[0])]) if res[(c, names[0])] else float("nan")
    print(f"{c:12s} " + " | ".join(f"{n} {statistics.median(res[(c, n)]):.2f} ({statistics.median(res[(c, n)]) / b - 1:+.1%})"
                                    for n in names if res[(c, n)]))
