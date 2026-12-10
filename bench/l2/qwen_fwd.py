"""S11 Level 2: Qwen3-ASR forward passes at every E2E shape, lokinfer vs MLX (Mac GPU).

Cells per E2E clip (bench/e2e/scenarios: clip-2s..20min = s2, s5, s10, s30, s111, s300, s1200): the encoder pass, the
prefill (the whole prompt, the E2E's token-out prefill graph), and decode steps at the first context (C = T + 1: the
prompt + the new token) and the last (C = T + n - 1, the clip's final greedy step). Ours = bench/models/bench_qwen3asr.py
with the 'kind:clip[@C]' cells (the E2E's token_io decode / prefill_tok graphs); MLX = bench_qwen3asr_baselines.py's
runner (mlx-audio's model, the same teacher-forced cache). Wall time per call with a sync (forward passes are >= ms:
docs/benchmarking.md), each harness's own timeit (>= 1 s warm-up, >= 30 runs / 2 s). Balanced rounds: ours, MLX, MLX,
ours (one model per process, 4 GB each); a cell's ratio = median ours / median MLX over the rounds.

    PYTHONPATH=python:. .venv/bin/python bench/l2/qwen_fwd.py OUT.jsonl [clips=s2,s5,...] [--score]
Research (S11): MLX forward = mlx-audio qwen3_asr modules (no mx.compile), runner bench/models/runners/qwen3asr_mlx.py.
"""
from __future__ import annotations

import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.qwen3_asr import reference as R  # noqa: E402

CLIPS = ["s2", "s5", "s10", "s30", "s111", "s300", "s1200"]
PY = str(ROOT / ".venv/bin/python")
PASS = int(time.time())  # one id per invocation: the canary groups rows by (round, pass)


# the ctx-* scenarios (perf/qwen3-asr-shapes.json): s10's audio + a longer system context; decode = [first, last] C
CTX = {"ctx-short": ("s10~225", 226, 246), "ctx-long": ("s10~1167", 1168, 1188)}


def live_cells():
    """The live-* / dictation-growing tail prefills (perf/qwen3-asr-shapes.json LM qkv rows > 1 of those scenarios):
    each tail of T rows at position 9 (the system prompt the updates reuse: recorded E2E cached_tokens 9; a few updates
    reuse 113, ~ the same cost at these sizes), on the largest clip whose prompt fits T + 9 ids (the tail is mostly
    audio, as in a live update): 'prefill:<clip>~<T + 9>@9'."""
    import re
    d = json.loads((ROOT / "perf/qwen3-asr-shapes.json").read_text())
    tails = set()
    for sid, sc in d["scenarios"].items():
        if sid.startswith("live-") or sid == "dictation-growing":
            for k in sc["ops"]:
                m = re.match(r"rmsnorm_gemm_nk_opt_f16_gpu \[(\d+),", k)
                if m and int(m.group(1)) > 1:
                    tails.add(int(m.group(1)))
    lens = {c: int(R.load_ref(c)["inputs/ids"].shape[0]) for c in ("s2", "s5", "s10", "s30")}
    # 8 representative tails over the traced range (2026-12-10, user: "running too much"): prefill cost is smooth in T,
    # so evenly spaced quantiles of the 77 traced tails cover them; min and max always included
    ts = sorted(tails)
    if len(ts) > 8:
        ts = sorted({ts[round(i * (len(ts) - 1) / 7)] for i in range(8)})
    out = []
    for t in ts:
        fit = [c for c, n in lens.items() if n <= t + 9]
        if fit:
            out.append(f"prefill:{max(fit, key=lens.get)}~{t + 9}@9")
    return out


def cells(clips):
    out = []
    if "live" in clips:
        out += live_cells()
        clips = [c for c in clips if c != "live"]
    for name in [c for c in clips if c in CTX]:
        cl, c0, c1 = CTX[name]
        out += [f"prefill:{cl}", f"decode:{cl}@{c0}", f"decode:{cl}@{c1}"]
    clips = [c for c in clips if c not in CTX]
    for c in clips:
        r = R.load_ref(c)
        T = int(r["inputs/ids"].shape[0])
        out += [f"enc:{c}", f"prefill:{c}", f"decode:{c}@{T + 1}", f"decode:{c}@{T + len(r['tokens']) - 1}"]
    return out


BENCH_PROCS = ("python", "Python", "xctrace", "lk-lock", "caffeinate", "ps", "sh", "zsh", "bash",
               "claude", "Terminal", "WindowServer")  # the driving session + display: always present (~50 %)
BUSY_CPU = 150  # the 2026-12-10 interference was Chrome + renderers + audio at ~200-400 %


def other_cpu() -> float:
    """%CPU of everything that is not a benchmark process (2026-12-10: Chrome at 112 % CPU + audio playback made both
    engines 5-15x slow while the thermal state read nominal): a block whose other_cpu > 50 at start or end is busy."""
    out = subprocess.run(["ps", "-axo", "%cpu=,comm="], capture_output=True, text=True).stdout
    tot = 0.0
    for ln in out.splitlines():
        parts = ln.strip().split(None, 1)
        if len(parts) == 2 and not any(b in parts[1].rsplit("/", 1)[-1] for b in BENCH_PROCS):
            try:
                tot += float(parts[0])
            except ValueError:
                pass
    return tot


def run_mlx_runner(cs, runner, pre_args=(), tag="mlx"):
    """An MLX runner (bench/models/runners/*.py, the job protocol of qwen3asr_mlx.py) on prepared inputs built here:
    the baselines harness's prep / ref per clip, 'clip~T' cells padded with system context to T ids
    (bench_qwen3asr.pad_ids, the ctx-* scenario shapes)."""
    import os
    import tempfile
    import numpy as np
    sys.path.insert(0, str(ROOT / "bench" / "models"))
    import bench_qwen3asr_baselines as B
    from bench_qwen3asr import pad_ids
    from lokinfer import localconfig
    parsed = [B.parse_case(c) for c in cs]
    arrays = {}
    for c in sorted({clip for _, clip, _ in parsed}):
        base, _, tlen = c.partition("~")
        pr, r = B.prep(base), B.ref(base)
        ids = pad_ids(pr.ids, int(tlen)) if tlen else pr.ids
        arrays.update({f"feats_{c}": pr.hf["input_features"].numpy(), f"mask_{c}": pr.hf["input_features_mask"].numpy().astype(np.int32),
                       f"ids_{c}": ids, f"ref_{c}": np.array(r["tokens"], np.int64), f"maxnew_{c}": np.array(pr.max_new, np.int64)})
    jobs = [[k, clip, (at if at is not None else B.decode_context(clip.partition("~")[0])) if k == "decode" else at]
            for k, clip, at in parsed]
    res = {}
    with tempfile.TemporaryDirectory() as d:
        np.savez(f"{d}/in.npz", **arrays)
        p = subprocess.run([localconfig.get("mlx_python"), "-I", str(ROOT / "bench/models/runners" / runner), *pre_args,
                            f"{d}/in.npz", json.dumps(jobs)], capture_output=True, text=True,
                           env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    for ln in p.stdout.splitlines():
        if ln.startswith("{"):
            j = json.loads(ln)
            if "median_ms" in j:
                key = f"{j['kind']}:{j['clip']}" + (f"@{j['context']}" if j.get("context") else "")
                res[key] = j["median_ms"]
            elif "error" in j:
                print(f"  {tag}:", j, flush=True)
    if len(res) < len(cs):
        print(f"  {tag}: {len(res)} / {len(cs)} cells; stderr tail: {p.stderr[-400:]}", flush=True)
    return res


def run_mlxq(cs):
    return run_mlx_runner(cs, "qwen3asr_mlxq.py", tag="mlxq")


def run_mlx(cs):
    """mlx-audio through its runner directly (2026-12-10: own inputs, so 'clip~T' cells work; the same runner and
    protocol as bench_qwen3asr_baselines.py --impl MLX)."""
    sys.path.insert(0, str(ROOT / "bench" / "models"))
    import bench_qwen3asr_baselines as B
    return run_mlx_runner(cs, "qwen3asr_mlx.py", (str(B.mlx_model_dir()),), tag="mlx")


def run(side, cs):
    if side == "mlxq":
        return run_mlxq(cs)
    if side == "mlx":
        return run_mlx(cs)
    if side == "ours":
        cmd = [PY, "bench/models/bench_qwen3asr.py", "--device", "gpu", "--variant", "opt", "--case", *cs]
    else:
        cmd = [PY, "bench/models/bench_qwen3asr_baselines.py", "--impl", "MLX", "--case", *cs]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env={**__import__("os").environ, "PYTHONPATH": "python:."})
    res = {}
    for ln in p.stdout.splitlines():
        ln = ln.strip()
        if ln.startswith("{") and '"median_ms"' in ln:
            d = json.loads(ln)
            case = d.get("case")
            if case and "@" not in case and case.startswith("decode:") and "context" in d:
                case = f"{case}@{d['context']}"  # the MLX harness names its default-context decode 'decode:<clip>'
            if case in cs:
                res[case] = d["median_ms"]
    if len(res) < len(cs):
        print(f"  {side}: {len(res)} / {len(cs)} cells; stderr tail: {p.stderr[-400:]}", flush=True)
    return res


def score(path):
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    # canary (2026-12-10: the whole Mac ran 4-7x slower for ~35 min, every process, cause unknown): a round whose
    # enc:s10 is > 1.15x that side's best enc:s10 is dropped (each side's speed on that cell is stable run to run)
    canary = {}
    for r in rows:
        if r["cell"] == "enc:s10" and not r.get("invalid"):
            canary.setdefault(r["side"], {})[r["round"], r.get("pass", 0)] = r["ms"]
    slow = {(sd, k) for sd, d in canary.items() for k, v in d.items() if v > 1.15 * min(d.values())}
    for r in rows:
        if (r["side"], (r["round"], r.get("pass", 0))) in slow and not r.get("invalid"):
            r["invalid"] = "canary enc:s10 > 1.15x the side's best"
    by = {}
    for r in rows:
        inv = r.get("invalid") or ""
        if inv.startswith("machine busy") and r.get("other_cpu", 0) <= BUSY_CPU + 60:
            inv = ""  # 2026-12-10: the first busy rule counted the driving session + display (~50-60 %) as load
        if inv:  # e.g. a round whose process swapped (2026-12-10 round 1: MLX 3x slower)
            continue
        by.setdefault(r["cell"], {"ours": [], "mlx": [], "mlxq": []})[r["side"]].append(r["ms"])
    win = 0
    lines = []
    for cell, d in by.items():  # reference = the faster of mlx-audio (mlx) and mlx-qwen3-asr (mlxq) per cell
        # min over valid blocks per side (2026-12-10: intermittent machine-wide slowdowns only ever ADD time, at
        # random to either engine; the per-side minimum of >= 2 cooled blocks is the robust, symmetric estimate)
        refs = {k: min(v) for k, v in d.items() if k != "ours" and v}
        if d["ours"] and refs:
            best = min(refs, key=refs.get)
            ratio = min(d["ours"]) / refs[best]
            win += ratio < 1
            lines.append(f"  {ratio:6.3f}  {cell:22s} ours {min(d['ours']):9.2f} ms  {best} {refs[best]:9.2f} ms  n={len(d['ours'])}/{len(d[best])}"
                         + "".join(f"  ({k} {v:.2f})" for k, v in refs.items() if k != best))
    print(f"S11 Mac L2: {win} / {len(lines)} cells won")
    print("\n".join(sorted(lines, reverse=True)))


def main():
    out = Path(sys.argv[1])
    if "--score" in sys.argv:
        return score(out)
    clips = sys.argv[2].split(",") if len(sys.argv) > 2 and not sys.argv[2].startswith("-") else CLIPS
    # --sides ours,mlxq,mlxq,ours: another balanced pass against mlx-qwen3-asr (appended to the same OUT)
    cs = cells(clips)
    if "--cells" in sys.argv:  # explicit cells (comma list): run exactly these (any 'kind:clip[~T][@C]' cell)
        cs = sys.argv[sys.argv.index("--cells") + 1].split(",")
    print(f"{len(cs)} cells: {cs}", flush=True)
    # default engines: mlx-qwen3-asr only when encoder cells are in the run (2026-12-10: over the first 20 cells it was
    # the faster MLX port only on encoder cells, by < 1 %; mlx-audio won every prefill / decode cell)
    default = ["ours", "mlx", "mlxq"] if any(c.startswith("enc:") for c in cs) else ["ours", "mlx"]
    sides = sys.argv[sys.argv.index("--sides") + 1].split(",") if "--sides" in sys.argv else default
    passes = int(sys.argv[sys.argv.index("--passes") + 1]) if "--passes" in sys.argv else 2
    # 2026-12-10: a 28-cell round heated the Mac into "heavy" thermal pressure (GPU 444 MHz, 2.4 W, both engines 4-10x
    # slower) while pmset reported nothing. Blocks = one clip x one engine (4 cells), scripts/mac_wait_cool.py before
    # each (docs: forward passes run balanced with mac_wait_cool), engine order rotated per clip and pass; a block that
    # ends above thermal state nominal is recorded invalid.
    sys.path.insert(0, str(ROOT / "scripts"))
    from mac_soc_temp import die_max, pressure_level, thermal_state
    # --per-cell (2026-12-10): one cell per block for the long clips (s300 / s1200 heat the Mac within a 4-cell block:
    # thermal 1-3 at block end); --accept-thermal N: blocks ending at state <= N count (default 0), recorded per row
    per_cell = "--per-cell" in sys.argv
    accept = int(sys.argv[sys.argv.index("--accept-thermal") + 1]) if "--accept-thermal" in sys.argv else 0
    rnd = 0
    for ps in range(passes):
        units = [cs] if "--one-block" in sys.argv else []  # --one-block: every cell in one process per engine (one
        # model load; for short cells that do not heat the Mac: 2026-12-10, per-clip blocks spent most time reloading)
        cell_clip = lambda c: c.split(":")[1].split("@")[0]
        for clip in ([] if units else dict.fromkeys(cell_clip(c) for c in cs)):  # each cell's own clip, in order
            ccs = [c for c in cs if cell_clip(c) == clip]
            units += [[c] for c in ccs] if per_cell else ([ccs] if ccs else [])
        for ci, ccs in enumerate(units):
            clip = ccs[0].split(":")[1].split("@")[0] + ("" if len(ccs) > 1 else " " + ccs[0].split(":")[0])
            k = (ci + ps) % len(sides)
            for side in sides[k:] + sides[:k]:
                # idle floor only before the long clips (s300 / s1200 heat the Mac within a block); short blocks
                # (10-20 s, die 44-50 C) only wait for thermal state nominal (2026-12-10, user: too slow)
                long_clip = any(x in clip for x in ("s300", "s1200"))
                if "--no-cool" not in sys.argv:  # --no-cool (2026-12-10, user: "people that run benchmarks on GPU never wait
                    # 10 minutes doing nothing"): engines alternate back to back instead; warm blocks are flagged, not waited on
                    subprocess.run([PY, str(ROOT / "scripts/mac_wait_cool.py"), "58", "20" if long_clip else "0"], capture_output=True)
                # 2026-12-10: kernel pressure above nominal = GPU throttled 6-10x on both engines (heavy AND moderate:
                # an s10 151-row tail prefill 665 ms vs 55-80 ms clean full prefill); nothing measured under it is
                # usable, so start each block at nominal (checked every 15 s, logged) instead of recording garbage
                pr0, w0 = pressure_level(), time.time()
                while pr0 >= 1 and "--gate" in sys.argv:  # opt-in (user 2026-12-10: run, record, finish)
                    time.sleep(15)
                    pr0 = pressure_level()
                if time.time() - w0 > 1:
                    print(f"{time.strftime('%H:%M:%S')} waited {time.time() - w0:.0f} s for pressure nominal", flush=True)
                t = time.time()
                busy0 = other_cpu()
                res = run(side, ccs)
                st, temp, pr = thermal_state(), die_max(), max(pr0, pressure_level())
                busy = max(busy0, other_cpu())
                with out.open("a") as f:
                    for c, ms in res.items():
                        row = {"cell": c, "side": side, "ms": ms, "round": rnd, "pass": PASS, "thermal_end": st, "pressure": pr,
                               "die_c": round(temp, 1), "t": time.strftime("%H:%M:%S")}
                        row["other_cpu"] = round(busy)
                        if busy > BUSY_CPU and "--gate" in sys.argv:
                            row["invalid"] = f"machine busy: other processes {busy:.0f} % CPU"
                        elif "--gate" in sys.argv and pr >= (2 if long_clip else 1):  # long clips may end moderate (flagged via warm)
                            row["invalid"] = f"thermal pressure level {pr} at block start / end"
                        elif st > accept:
                            row["invalid"] = f"thermal state {st} at block end"
                        elif st > 0:
                            row["warm"] = st  # accepted with --accept-thermal (long clips): flagged
                        f.write(json.dumps(row) + "\n")
                print(f"{time.strftime('%H:%M:%S')} pass {ps} {clip} {side}: {len(res)} cells in {time.time() - t:.0f} s,"
                      f" thermal {st}, pressure {pr}, die {temp:.0f} C, other CPU {busy:.0f} %", flush=True)
                rnd += 1
    score(out)


if __name__ == "__main__":
    main()
