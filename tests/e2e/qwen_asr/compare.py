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
4. Ids (S5; every item with ids on both sides): the generated ids equal the reference's, or the first difference is
   at a reference near-tie (top-1 - top-2 logit < NEAR_TIE = 0.05: the golden tests' rule, tests/python/
   test_text_audio.py); after a near-tie flip the continuation is free. One divergence elsewhere FAILS.
5. Language (items with "language": "auto"): the detected language is the reference's.
Break it on purpose: --inject FAULT corrupts the mac_gpu / ios_gpu results in memory before the checks (word: drop a
word in 25 % of the items; ids: change one generated id away from any near-tie; empty: blank one item's text;
missing: drop one item; language: rename the detected language; accuracy: replace the texts by python_b's shifted
one item). Each must FAIL (tests/python/test_qwen_asr_e2e_compare.py checks that on a synthetic run).
PASS = 1 to 5 for both lokinfer backends, mac_gpu AND ios_gpu (a run missing one of them FAILS). Items with WER(python -> backend) > 0.10
are listed as outliers for reading (on the page), not failed one by one: greedy decoding can legitimately flip at a
near-tie and continue differently (the golden tests' near-tie rule, tests/python/test_speech_stt.py).
"""
import json
import sys

from common import BACKENDS, arg, corpus_wer, load_items, load_results, normalize, run_dir, wer

LOKINFER = ("mac_gpu", "ios_gpu")
SLACK_WER, SLACK_EXACT, OUTLIER, NEAR_TIE = 0.01, 0.10, 0.10, 0.05
FAULTS = ("word", "ids", "empty", "missing", "language", "accuracy")


def inject(fault: str, res: dict, ref: dict) -> None:
    """Corrupts every lokinfer backend's results in place (break-it-on-purpose)."""
    for b in LOKINFER:
        items = res.get(b) or {}
        ids = sorted(items)
        if not ids:
            continue
        if fault == "word":
            for i in ids[::4]:
                w = (items[i].get("text") or "").split()
                if len(w) > 1:
                    items[i]["text"] = " ".join(w[:-1])
        elif fault == "ids":
            for i in ids:
                t, m = items[i].get("tokens"), (ref.get(i) or {}).get("margins")
                k = next((k for k in range(len(t or []) - 1) if m and k < len(m) and m[k] > 1.0), None)
                if k is not None:
                    items[i]["tokens"] = t[:k] + [t[k] + 1] + t[k + 1:]
                    break
        elif fault == "empty":
            i = next(i for i in ids if (items[i].get("text") or "").strip())
            items[i]["text"] = ""
        elif fault == "missing":
            del items[ids[0]]
        elif fault == "language":
            for i in ids:
                if items[i].get("language"):
                    items[i]["language"] = "Klingon"
        elif fault == "accuracy":
            texts = [items[i].get("text") for i in ids]
            for i, t in zip(ids, texts[1:] + texts[:1]):
                items[i]["text"] = t
        else:
            raise SystemExit(f"--inject: one of {FAULTS}")


def ids_check(tokens, ref) -> str:
    """'equal' | 'near_tie' | 'diverged@k' | 'n/a'."""
    gold, margins = (ref or {}).get("tokens"), (ref or {}).get("margins")
    if tokens is None or gold is None:
        return "n/a"
    if list(tokens) == list(gold):
        return "equal"
    k = next((k for k, (a, b) in enumerate(zip(tokens, gold)) if a != b), min(len(tokens), len(gold)))
    if margins and k < len(margins) and margins[k] < NEAR_TIE:
        return "near_tie"
    return f"diverged@{k}"


def main():
    run = run_dir(arg(sys.argv[1:], "--run"))
    items = load_items(run)
    res = {b: {i: r for i, r in load_results(run, b)["items"].items() if "skipped" not in r} for b in BACKENDS}
    fault = arg(sys.argv[1:], "--inject")
    if fault:
        inject(fault, res, res["python"])
        print(f"INJECTED FAULT: {fault} (this run must FAIL)")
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
                if it["kind"] in ("tts", "clip"):
                    o["wer_orig"] = round(wer(it["text"], o["text"]), 4)
            if b != "python":
                o["ids"] = ids_check(r.get("tokens"), res["python"].get(it["id"]))
                o["language"] = r.get("language")
            row["out"][b] = o
        if it["kind"] in ("tts", "clip"):
            row["norm_text"] = normalize(it["text"])
        rows.append(row)

    def agreement(b):
        pairs = [(txt["python"][r["id"]], r["out"][b]["text"]) for r in rows
                 if b in r["out"] and r["out"][b]["text"] is not None and txt["python"].get(r["id"]) is not None]
        exact = sum(a == h for a, h in pairs)
        by_kind = {k: corpus_wer([(txt["python"][r["id"]], r["out"][b]["text"]) for r in rows if r["kind"] == k
                                  and b in r["out"] and r["out"][b]["text"] is not None and txt["python"].get(r["id"]) is not None])
                   for k in ("tts", "clip", "edge", "recording")}
        return {"n": len(pairs), "wer": round(corpus_wer(pairs), 4), "exact": exact,
                "exact_rate": round(exact / len(pairs), 4) if pairs else 0.0,
                **{f"wer_{k}": round(v, 4) for k, v in by_kind.items()}}

    def accuracy(b):
        pairs = [(r["text"], r["out"][b]["text"]) for r in rows if r["kind"] in ("tts", "clip") and b in r["out"]
                 and r["out"][b]["text"] is not None]
        return {"n": len(pairs), "wer": round(corpus_wer(pairs), 4)}

    summary = {"run": run.name, "items": len(items), "tts": sum(i["kind"] == "tts" for i in items),
               "clips": sum(i["kind"] == "clip" for i in items), "edge": sum(i["kind"] == "edge" for i in items),
               "variants": sum("variant" in i for i in items), "injected": fault,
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
        missing = [i["id"] for i in items if i["id"] not in res[b]
                   and not (b == "ios_gpu" and i.get("mac_only"))]
        empty = [r["id"] for r in rows if b in r["out"] and (r["out"]["python"]["text"] or "").strip()
                 and not (r["out"][b]["text"] or "").strip()]
        idv = {r["id"]: r["out"][b].get("ids") for r in rows if b in r["out"]}
        diverged = sorted(i for i, v in idv.items() if v and v.startswith("diverged"))
        ids_n = {k: sum(v == k for v in idv.values()) for k in ("equal", "near_tie", "n/a")}
        lang_bad = [r["id"] for r in rows if r.get("language") == "auto" and b in r["out"]
                    and r["out"][b].get("language") != (res["python"].get(r["id"]) or {}).get("language")]
        checks = {
            "sanity": not errors and not missing and not empty,
            "accuracy": ac["wer"] <= acc_py["wer"] + SLACK_WER,
            "ids": not diverged and ids_n["n/a"] == 0,
            "language": not lang_bad,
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
                                  "outliers": outliers, "ids": {**ids_n, "diverged": diverged},
                                  "language_mismatch": lang_bad}
    summary["missing_backends"] = [b for b in LOKINFER if b not in present]
    summary["pass"] = verdict and not summary["missing_backends"]  # both devices, Mac and iPhone, are required
    if "python_app" in present:  # informational: english-practice's code == the reference on default requests
        app = [(i, t) for i, t in txt["python_app"].items() if t is not None]
        summary["python_app_equal"] = f"{sum(txt['python'].get(i) == t for i, t in app)}/{len(app)}"
        print(f"  python_app == python (default requests): {summary['python_app_equal']}")
    if not fault:  # a fault run never overwrites the real verdict files
        (run / "rows.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
        (run / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))

    print(f"{run.name}: {summary['items']} requests ({summary['tts']} TTS, {summary['clips']} LibriSpeech clips, "
          f"{summary['edge']} edge, {summary['recordings']} recordings; {summary['variants']} of them context / "
          f"language variants)")
    print(f"  python   vs original (TTS + clips): corpus WER {acc_py['wer']:.4f}")
    if base:
        print(f"  python_b vs python: WER {base['wer']:.4f} (TTS {base['wer_tts']:.4f}, rec {base['wer_recording']:.4f}), "
              f"exact {base['exact']}/{base['n']}; vs original {summary['backends']['python_b']['accuracy']['wer']:.4f}")
    for b in LOKINFER:
        s = summary["backends"].get(b)
        if not s:
            continue
        ag, ac = s["agreement"], s["accuracy"]
        print(f"  {b:8s} vs python: WER {ag['wer']:.4f} (TTS {ag['wer_tts']:.4f}, rec {ag['wer_recording']:.4f}), "
              f"clip {ag['wer_clip']:.4f}, exact {ag['exact']}/{ag['n']}; vs original {ac['wer']:.4f}  -> "
              f"{'PASS' if s['pass'] else 'FAIL'} "
              f"{s['checks']}" + (f"  outliers: {[o['id'] for o in s['outliers']]}" if s["outliers"] else ""))
        print(f"    ids: {s['ids']['equal']} equal, {s['ids']['near_tie']} near-tie flips, "
              f"{s['ids']['n/a']} without ids, diverged {s['ids']['diverged']}")
        for k in ("errors", "missing", "empty", "language_mismatch"):
            if s[k]:
                print(f"    {k}: {s[k]}")
    if summary["missing_backends"]:
        print(f"  missing backends (both devices are required): {summary['missing_backends']}")
    print("PASS" if summary["pass"] else "FAIL")
    sys.exit(0 if summary["pass"] else 1)


if __name__ == "__main__":
    main()
