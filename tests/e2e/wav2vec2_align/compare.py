"""Step 3: the automatic verdict (machine only, no listening / reading).

    .venv/bin/python tests/e2e/wav2vec2_align/compare.py [--run NAME]

Compares results/mac_gpu.json (lokinfer) with results/python.json (the reference), judged against the noise floor
results/python_b.json vs python.json (the same PyTorch model in fp16: PyTorch's own half-precision run, the envelope
lokinfer's numerics are held to; lokinfer runs attention with f16 inputs and f32 accumulation). PASS when, over all items:
  1. every item is present in all three backends, with finite emissions, and mac_gpu's frame count and number of
     wav2vec2 calls equal python's on every item;
  2. aligned sets: the words aligned by exactly one of (mac_gpu, python) are no more than the floor's count for
     (python_b, python), plus 0.2 % of the words;
  3. boundaries (start and end of every word aligned by both): >= 99 % within 1 frame (20 ms) of python, and the
     largest difference no larger than max(the floor's largest, 2 frames);
  4. scores (mean log-prob per word): the largest |difference| no larger than max(2 x the floor's, 0.01), and no word
     on the other side of the app's eligibility threshold (score -5) from the reference by more than the floor's largest
     score difference (a word sitting on the threshold flips under any numeric change, fp16 included: run 2026-12-20,
     "on" -5.007 reference / -4.999 lokinfer / -5.012 fp16; the count of raw flips would judge luck);
  5. accuracy vs the reference timings (LibriSpeech MFA, Kokoro durations): mac_gpu's median |boundary error| no more
     than python's + 5 ms.
Informational only: the emission differences (max |log-prob|, argmax agreement), the boundary error percentiles vs the
reference timings, timings. Writes <run>/summary.json.
"""
import json
import sys

import numpy as np

from common import arg, load_items, run_dir

FRAME_MS = 20
APP_SCORE_MIN = -5.0  # the app's word eligibility threshold on the alignment score


def load(run, b):
    p = run / "results" / f"{b}.json"
    if not p.exists():
        raise SystemExit(f"missing {p}: run run_backend.py {b} first")
    return json.loads(p.read_text())["items"]


def pair_stats(a: dict, ref: dict, items: list[dict], band: float = 0.0) -> dict:
    """`band`: a threshold flip counts only when `a`'s score is more than `band` past the threshold."""
    only, both, dist, dscore, flips = 0, 0, [], [], 0
    worst = []
    for it in items:
        wa, wr = a[it["id"]]["words"], ref[it["id"]]["words"]
        assert len(wa) == len(wr), it["id"]
        for x, y in zip(wa, wr):
            ax, ay = x["start_ms"] is not None, y["start_ms"] is not None
            if ax != ay:
                only += 1
            elif ax:
                both += 1
                for k in ("start_ms", "end_ms"):
                    d = abs(x[k] - y[k])
                    dist.append(d)
                    if d > FRAME_MS:
                        worst.append((d, it["id"], x["word"], k))
                dscore.append(abs(x["score"] - y["score"]))
                flips += ((x["score"] < APP_SCORE_MIN) != (y["score"] < APP_SCORE_MIN)
                          and abs(x["score"] - APP_SCORE_MIN) > band)
    dist = np.array(dist or [0])
    worst.sort(reverse=True)
    return {"words": sum(len(ref[it["id"]]["words"]) for it in items), "aligned_both": both, "aligned_one_only": only,
            "boundaries": int(dist.size), "within_1_frame": float((dist <= FRAME_MS).mean()),
            "exact": float((dist == 0).mean()), "max_ms": int(dist.max()),
            "max_score_diff": float(max(dscore or [0])), "threshold_flips": flips, "worst": [list(w) for w in worst[:8]]}


def truth_error(res: dict, items: list[dict]) -> dict:
    err = []
    for it in items:
        if not it.get("truth"):
            continue
        for w, t in zip(res[it["id"]]["words"], it["truth"]):
            if t is not None and w["start_ms"] is not None:
                err += [abs(w["start_ms"] - t[0]), abs(w["end_ms"] - t[1])]
    e = np.array(err or [0])
    return {"boundaries": len(err), "median_ms": float(np.median(e)), "p90_ms": float(np.percentile(e, 90)),
            "within_50ms": float((e <= 50).mean()), "within_100ms": float((e <= 100).mean())}


def emission_stats(run, items, b) -> dict:
    mx, agree, n = 0.0, 0, 0
    for it in items:
        x = np.load(run / "emissions" / b / f"{it['id']}.npy")
        y = np.load(run / "emissions" / "python" / f"{it['id']}.npy")
        if x.shape != y.shape or not x.size:
            continue
        mx = max(mx, float(np.abs(x - y).max()))
        agree += int((x.argmax(1) == y.argmax(1)).sum())
        n += x.shape[0]
    return {"max_abs_logprob_diff": mx, "argmax_agreement": agree / max(n, 1)}


def main():
    run = run_dir(arg(sys.argv, "--run"))
    items = load_items(run)
    py, pb, mg = load(run, "python"), load(run, "python_b"), load(run, "mac_gpu")
    checks, fails = {}, []
    missing = [it["id"] for it in items if not all(it["id"] in r for r in (py, pb, mg))]
    shape = [it["id"] for it in items if not missing and (mg[it["id"]]["frames"] != py[it["id"]]["frames"]
                                                          or mg[it["id"]]["calls"] != py[it["id"]]["calls"])]
    checks["1 present + frames + calls"] = not missing and not shape
    if missing or shape:
        fails.append(f"missing {missing[:5]} / frame or call count differs {shape[:5]}")
        print("FAIL:", fails[-1])
        return 1
    floor = pair_stats(pb, py, items)
    lok = pair_stats(mg, py, items, band=floor["max_score_diff"])
    checks["2 aligned sets"] = lok["aligned_one_only"] <= floor["aligned_one_only"] + 0.002 * lok["words"]
    checks["3 boundaries"] = lok["within_1_frame"] >= 0.99 and lok["max_ms"] <= max(floor["max_ms"], 2 * FRAME_MS)
    checks["4 scores"] = (lok["max_score_diff"] <= max(2 * floor["max_score_diff"], 0.01)
                          and lok["threshold_flips"] == 0)
    acc = {b: truth_error(r, items) for b, r in (("python", py), ("python_b", pb), ("mac_gpu", mg))}
    checks["5 accuracy vs reference timings"] = acc["mac_gpu"]["median_ms"] <= acc["python"]["median_ms"] + 5
    em = {b: emission_stats(run, items, b) for b in ("python_b", "mac_gpu")}
    by_kind = {}
    for kind in sorted({it["kind"] for it in items}):
        sub = [it for it in items if it["kind"] == kind]
        by_kind[kind] = {"items": len(sub), "mac_gpu": pair_stats(mg, py, sub), "floor": pair_stats(pb, py, sub),
                         "accuracy": {b: truth_error(r, sub) for b, r in (("python", py), ("mac_gpu", mg))}}
    verdict = "PASS" if all(checks.values()) else "FAIL"
    summary = {"verdict": verdict, "checks": checks, "mac_gpu_vs_python": lok, "floor_python_b_vs_python": floor,
               "accuracy_vs_reference_timings": acc, "emissions": em, "by_kind": by_kind, "items": len(items),
               "ms": {b: round(sum(r[it["id"]]["ms"] for it in items)) for b, r in
                      (("python", py), ("python_b", pb), ("mac_gpu", mg))}}
    (run / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"{run.name}: {len(items)} items, {lok['words']} words")
    print(f"  mac_gpu vs python : aligned both {lok['aligned_both']}, one only {lok['aligned_one_only']}, "
          f"within 1 frame {lok['within_1_frame']:.4f}, exact {lok['exact']:.4f}, max {lok['max_ms']} ms, "
          f"max score diff {lok['max_score_diff']:.4f}, -5 flips {lok['threshold_flips']}")
    print(f"  floor (python_b)  : aligned both {floor['aligned_both']}, one only {floor['aligned_one_only']}, "
          f"within 1 frame {floor['within_1_frame']:.4f}, exact {floor['exact']:.4f}, max {floor['max_ms']} ms, "
          f"max score diff {floor['max_score_diff']:.4f}, -5 flips {floor['threshold_flips']}")
    for b, a in acc.items():
        print(f"  vs reference timings, {b:8s}: median {a['median_ms']:.0f} ms, p90 {a['p90_ms']:.0f} ms, "
              f"<= 50 ms {a['within_50ms']:.3f}, <= 100 ms {a['within_100ms']:.3f} ({a['boundaries']} boundaries)")
    for b, e in em.items():
        print(f"  emissions {b:8s} vs python: max |dlogp| {e['max_abs_logprob_diff']:.4f}, "
              f"argmax agreement {e['argmax_agreement']:.5f}")
    for k, v in checks.items():
        print(f"  [{'ok' if v else 'FAIL'}] {k}")
    if lok["worst"]:
        print("  largest boundary differences (ms, item, word, edge):", lok["worst"][:5])
    print(verdict)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
