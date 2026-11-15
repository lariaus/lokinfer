"""Step 3: the automatic difference test: PASS / FAIL, <run>/rows.json + <run>/summary.json.

    .venv/bin/python tests/e2e/qwen_asr/compare.py [--run NAME]

Transcripts are compared after normalization (common.normalize: Whisper's EnglishTextNormalizer, the Open ASR
Leaderboard's) with the word error rate (common.wer; corpus WER = total errors / total reference words), plus raw exact
string equality. Three questions:

1. Agreement (all items): is lokinfer's text the Python reference's? Measured as WER(python -> backend) and the
   exact-match rate. Python itself gives the yardstick: python_b (the same code, bf16 instead of f16) differs from the
   reference by legitimate numeric noise only, so WER(python -> python_b) is how far an equally-correct
   implementation lands. A backend AGREES when
     corpus WER(python -> backend) <= corpus WER(python -> python_b) + 0.01   (one word in a hundred of slack) and
     exact-match rate(backend) >= exact-match rate(python_b) - 0.10.
2. Accuracy (TTS items, the original text is known): corpus WER(original -> backend) <= corpus WER(original -> python)
   + 0.01: lokinfer must not recognize worse than the reference does.
3. Sanity: every item has a text, no backend errors, and an item with a non-empty Python text has a non-empty backend
   text.
PASS = 1 and 2 and 3 for both lokinfer backends, mac_gpu AND ios_gpu (a run missing one of them FAILS). Items with WER(python -> backend) > 0.10
are listed as outliers for reading (on the page), not failed one by one: greedy decoding can legitimately flip at a
near-tie and continue differently (the golden tests' near-tie rule, tests/python/test_speech_stt.py).
"""
import json
import sys

from common import BACKENDS, arg, corpus_wer, load_items, load_results, normalize, run_dir, wer

LOKINFER = ("mac_gpu", "ios_gpu")
SLACK_WER, SLACK_EXACT, OUTLIER = 0.01, 0.10, 0.10


def main():
    run = run_dir(arg(sys.argv[1:], "--run"))
    items = load_items(run)
    res = {b: load_results(run, b)["items"] for b in BACKENDS}
    present = [b for b in BACKENDS if res[b]]
    if "python" not in present:
        raise SystemExit("no python results: run run_backend.py python first")
    txt = {b: {i: r.get("text") for i, r in res[b].items()} for b in present}
    rows = []
    for it in items:
        row = {**it, "out": {}}
        for b in present:
            r = res[b].get(it["id"])
            if r is None:
                continue
            o = {"text": r.get("text"), "ms": r.get("ms"), "error": r.get("error")}
            if o["text"] is not None:
                o["norm"] = normalize(o["text"])
                if b != "python" and txt["python"].get(it["id"]) is not None:
                    o["wer_py"] = round(wer(txt["python"][it["id"]], o["text"]), 4)
                    o["exact_py"] = o["text"] == txt["python"][it["id"]]
                if it["kind"] == "tts":
                    o["wer_orig"] = round(wer(it["text"], o["text"]), 4)
            row["out"][b] = o
        if it["kind"] == "tts":
            row["norm_text"] = normalize(it["text"])
        rows.append(row)

    def agreement(b):
        pairs = [(txt["python"][r["id"]], r["out"][b]["text"]) for r in rows
                 if b in r["out"] and r["out"][b]["text"] is not None and txt["python"].get(r["id"]) is not None]
        exact = sum(a == h for a, h in pairs)
        by_kind = {k: corpus_wer([(txt["python"][r["id"]], r["out"][b]["text"]) for r in rows if r["kind"] == k
                                  and b in r["out"] and r["out"][b]["text"] is not None and txt["python"].get(r["id"]) is not None])
                   for k in ("tts", "recording")}
        return {"n": len(pairs), "wer": round(corpus_wer(pairs), 4), "exact": exact,
                "exact_rate": round(exact / len(pairs), 4) if pairs else 0.0,
                "wer_tts": round(by_kind["tts"], 4), "wer_recording": round(by_kind["recording"], 4)}

    def accuracy(b):
        pairs = [(r["text"], r["out"][b]["text"]) for r in rows if r["kind"] == "tts" and b in r["out"]
                 and r["out"][b]["text"] is not None]
        return {"n": len(pairs), "wer": round(corpus_wer(pairs), 4)}

    summary = {"run": run.name, "items": len(items), "tts": sum(i["kind"] == "tts" for i in items),
               "recordings": sum(i["kind"] == "recording" for i in items), "backends": {}, "rule": __doc__.split("\n\n", 2)[2]}
    acc_py = accuracy("python")
    summary["backends"]["python"] = {"label": BACKENDS["python"], "accuracy": acc_py}
    base = agreement("python_b") if "python_b" in present else None
    if base:
        summary["backends"]["python_b"] = {"label": BACKENDS["python_b"], "agreement": base, "accuracy": accuracy("python_b")}
    verdict = True
    for b in LOKINFER:
        if b not in present:
            continue
        ag, ac = agreement(b), accuracy(b)
        errors = [r["id"] for r in rows if b in r["out"] and r["out"][b]["error"]]
        missing = [i["id"] for i in items if i["id"] not in res[b]]
        empty = [r["id"] for r in rows if b in r["out"] and (r["out"]["python"]["text"] or "").strip()
                 and not (r["out"][b]["text"] or "").strip()]
        checks = {
            "sanity": not errors and not missing and not empty,
            "accuracy": ac["wer"] <= acc_py["wer"] + SLACK_WER,
        }
        if base:
            checks["agreement"] = ag["wer"] <= base["wer"] + SLACK_WER and ag["exact_rate"] >= base["exact_rate"] - SLACK_EXACT
        else:
            checks["agreement"] = ag["wer"] <= SLACK_WER  # no baseline: near-identical required
        outliers = [{"id": r["id"], "wer_py": r["out"][b]["wer_py"]} for r in rows
                    if b in r["out"] and r["out"][b].get("wer_py", 0) > OUTLIER]
        ok = all(checks.values())
        verdict &= ok
        summary["backends"][b] = {"label": BACKENDS[b], "agreement": ag, "accuracy": ac, "checks": checks,
                                  "pass": ok, "errors": errors, "missing": missing, "empty": empty,
                                  "outliers": outliers}
    summary["missing_backends"] = [b for b in LOKINFER if b not in present]
    summary["pass"] = verdict and not summary["missing_backends"]  # both devices, Mac and iPhone, are required
    (run / "rows.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    (run / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))

    print(f"{run.name}: {summary['items']} items ({summary['tts']} TTS, {summary['recordings']} recordings)")
    print(f"  python   vs original (TTS): corpus WER {acc_py['wer']:.4f}")
    if base:
        print(f"  python_b vs python: WER {base['wer']:.4f} (TTS {base['wer_tts']:.4f}, rec {base['wer_recording']:.4f}), "
              f"exact {base['exact']}/{base['n']}; vs original {summary['backends']['python_b']['accuracy']['wer']:.4f}")
    for b in LOKINFER:
        s = summary["backends"].get(b)
        if not s:
            continue
        ag, ac = s["agreement"], s["accuracy"]
        print(f"  {b:8s} vs python: WER {ag['wer']:.4f} (TTS {ag['wer_tts']:.4f}, rec {ag['wer_recording']:.4f}), "
              f"exact {ag['exact']}/{ag['n']}; vs original {ac['wer']:.4f}  -> {'PASS' if s['pass'] else 'FAIL'} "
              f"{s['checks']}" + (f"  outliers: {[o['id'] for o in s['outliers']]}" if s["outliers"] else ""))
        for k in ("errors", "missing", "empty"):
            if s[k]:
                print(f"    {k}: {s[k]}")
    if summary["missing_backends"]:
        print(f"  missing backends (both devices are required): {summary['missing_backends']}")
    print("PASS" if summary["pass"] else "FAIL")
    sys.exit(0 if summary["pass"] else 1)


if __name__ == "__main__":
    main()
