"""Offline acceptance study for exact (greedy-verified) prompt-lookup drafting on the E2E scenarios.

K7 (megakernels, 2026-12-14): how many tokens would one weight pass yield if the decode step verified k drafted tokens
at once? Drafts come from the n-gram prompt-lookup method (match the last n tokens of prompt + output so far, newest
earlier occurrence first, n = nmax .. nmin, propose the k tokens that followed). A pass verifies the drafts against
the recorded greedy output (perf/e2e-raw/*_ref.json: lokinfer's own ids), keeps the matching prefix plus the one
token the pass computes anyway, so the output is bit-identical to plain greedy decode by construction.

TPOT gain = tokens / sum(pass cost), with pass cost c(m) for an m-token pass relative to today's 1-token step:
  meas: published Apple-GPU spec pass cost (2 tokens 1.08x, 4 tokens 1.11x; +0.03 per token beyond), and
  pess: 1 + 0.06 (m - 1). Replace both with the phone's measured m-token pass cost once K8's kernel probe has it.

Usage: python bench/e2e/spec_acceptance.py [--ref perf/e2e-raw/..._ref.json] [--sweep]
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCEN = ["chat-short", "answer-long", "balanced", "prompt-long", "prompt-xl", "multiturn-warm"]
DEFAULT_REF = "perf/e2e-raw/2026-12-07T00-57-29_llama-3.2-1b-instruct_iphone-gpu_ref.json"


def cost_meas(m):
    return {1: 1.0, 2: 1.08, 3: 1.095, 4: 1.11}.get(m, 1.11 + 0.03 * (m - 4))


def cost_pess(m):
    return 1.0 + 0.06 * (m - 1)


def draft(ctx, k, nmax, nmin):
    for n in range(nmax, nmin - 1, -1):
        if len(ctx) <= n:
            continue
        pat = ctx[-n:]
        for i in range(len(ctx) - n - 1, -1, -1):
            if ctx[i:i + n] == pat:
                d = ctx[i + n:i + n + k]
                if d:
                    return d
    return []


def simulate(prompt, out, k, nmax=3, nmin=1):
    ctx, pos, passes, drafted, accepted = list(prompt), 0, [], 0, 0
    while pos < len(out):
        d = draft(ctx, k, nmax, nmin) if k > 0 else []
        a = 0
        while a < len(d) and pos + a < len(out) and d[a] == out[pos + a]:
            a += 1
        passes.append(len(d) + 1)
        drafted += len(d)
        accepted += a
        step = min(a + 1, len(out) - pos)
        ctx += out[pos:pos + step]
        pos += step
    n = len(out)
    return {
        "tokens_per_pass": n / len(passes),
        "accept_rate": accepted / drafted if drafted else 0.0,
        "x_meas": n / sum(cost_meas(m) for m in passes),
        "x_pess": n / sum(cost_pess(m) for m in passes),
    }


def load(ref_path):
    ref = json.loads((ROOT / ref_path).read_text())
    rows = []
    for s in SCEN:
        sc = json.loads((ROOT / f"bench/e2e/scenarios/llama-3.2-1b-instruct/{s}.json").read_text())
        p = sc["prompt_ids"]
        rows.append((s, json.loads(p) if isinstance(p, str) else p, ref[s]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=DEFAULT_REF)
    ap.add_argument("--sweep", action="store_true", help="rank (k, nmax, nmin) policies by the worst scenario")
    a = ap.parse_args()
    rows = load(a.ref)
    if a.sweep:
        res = {}
        for k in (1, 2, 3, 4, 6):
            for nmax in (2, 3, 4, 6):
                for nmin in (1, 2, 3):
                    if nmin <= nmax:
                        res[(k, nmax, nmin)] = [simulate(p, o, k, nmax, nmin)["x_pess"] for _, p, o in rows]
        for key, r in sorted(res.items(), key=lambda kv: -sum(kv[1]))[:8]:
            print("k, nmax, nmin", key, "x_pess", " ".join(f"{x:.2f}" for x in r), f"min {min(r):.2f}")
        return
    print("| scenario | prompt | output | k | tokens / pass | accept | TPOT x (meas) | TPOT x (pess) |")
    print("|---|---|---|---|---|---|---|---|")
    for s, p, o in rows:
        for k in (1, 2, 4, 8):
            r = simulate(p, o, k)
            print(f"| {s} | {len(p)} | {len(o)} | {k} | {r['tokens_per_pass']:.2f} | {r['accept_rate']:.2f} | "
                  f"{r['x_meas']:.2f} | {r['x_pess']:.2f} |")


if __name__ == "__main__":
    main()
