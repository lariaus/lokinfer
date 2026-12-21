"""Mistral 5 Nano behind lokinfer-decode (docs/todo.md MN5.17): the C++ CLI execs this runner when the model folder's
manifest says "format": "lokinfer-python/1" (the model's generation loop is Python: models/mn5/pipeline.py), passing
its arguments through unchanged. Same flags, output, stats block and "lokinfer.e2e.stats/1" JSON as lokinfer-decode;
flags that do not apply to this pipeline are refused, never silently ignored.

    lokinfer-decode -m mn5 -p "Why is the sky blue?" --dump-stats
    .venv/bin/python -m models.mn5.cli decode -m mn5 -p "..."          (the same, without the C++ dispatch)
    .venv/bin/python -m models.mn5.cli install                         (writes ~/.cache/lokinfer/models/mn5/)
"""
from __future__ import annotations

import json
import os
import resource
import signal
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = Path.home() / ".cache" / "lokinfer" / "models" / "mn5"
VARIANT = "mxfp4"
PROG = "lokinfer-decode"

USAGE = f"""usage: {PROG} -m mn5 (-p TEXT | -f FILE|-) [options]       (Mistral 5 Nano: models/mn5/cli.py)

  -p, --prompt TEXT         user message (chat template applied unless --raw)
  -f, --prompt-file PATH|-  read the prompt from a file or stdin
  -n, --max-output-tokens N cap on generated tokens (default: unlimited; the context still bounds it)
      --dtype mxfp4         the only variant
  -d, --device mac-gpu      the only device
  -c, --ctx-size N          context capacity (default 4096)
  -sys, --system TEXT       system message
      --reasoning-effort E  low / high / max (default: the template's, high)
      --template-kwargs JSON extra template variables
      --raw                 no chat template: the text is tokenized as is (special tokens allowed)
      --ignore-eos          don't stop on </s>
      --no-stream           print the text once at the end
      --show-prompt         rendered prompt + ids to stderr
      --dry-run             render + tokenize only
      --warmup N, --runs N  untimed warm-up requests / timed repeats (median)
      --temp F, --top-k N, --top-p F, --min-p F, --repeat-penalty F, -s/--seed N, --greedy
      --stop STR            stop string (repeatable); the match is not printed
      --mode decode|chat|bench
      --config FILE, --opt KNOB=VALUE, --print-config
      --prefill-chunk N, --expert-cache-gb F, --expert-host-gb F, --no-expert-prefetch
      --dump-stats, --stats-json PATH|-, -v/--verbose, --quiet
"""

KNOB_FLAGS = {"-n": "gen.max_output_tokens", "--max-output-tokens": "gen.max_output_tokens",
              "--temp": "sampler.temperature", "--top-k": "sampler.top_k", "--top-p": "sampler.top_p",
              "--min-p": "sampler.min_p", "--repeat-penalty": "sampler.repeat_penalty", "-s": "sampler.seed",
              "--seed": "sampler.seed", "-c": "ctx.size", "--ctx-size": "ctx.size",
              "--reasoning-effort": "template.reasoning_effort", "--think": "template.thinking",
              "--date": "template.date", "--pipeline-depth": "decode.pipeline_depth",
              "--prefill-chunk": "prefill.chunk", "--expert-cache-gb": "moe.gpu_cache_gb",
              "--expert-host-gb": "moe.host_cache_gb"}
SWITCH_KNOBS = {"--greedy": ("sampler.temperature", "0"), "--ignore-eos": ("stop.ignore_eos", "true"),
                "--no-stream": ("out.stream", "false"), "--no-expert-prefetch": ("moe.prefetch", "false")}


def usage_error(msg: str):
    sys.stderr.write(f"{PROG}: {msg}\n\n{USAGE}")
    sys.exit(2)


def parse(argv: list[str]) -> dict:
    a = dict(model="", prompt=None, prompt_file="", dtype="", device="mac-gpu", system="", kwargs="{}", raw=False,
             show_prompt=False, dry_run=False, warmup=0, runs=1, dump_stats=False, stats_json="", verbose=False,
             quiet=False, mode="decode", config="", print_config=False, stops=[], knobs=[])
    i = 0

    def need():
        nonlocal i
        if i + 1 >= len(argv):
            usage_error(f"missing value for {argv[i]}")
        i += 1
        return argv[i]

    def to_int(v, f):
        try:
            return int(v)
        except ValueError:
            usage_error(f"not an integer for {f}: {v}")

    while i < len(argv):
        f = argv[i]
        if f in ("-h", "--help"):
            sys.stdout.write(USAGE)
            sys.exit(0)
        elif f in ("-m", "--model"):
            a["model"] = need()
        elif f in ("-p", "--prompt"):
            a["prompt"] = need()
        elif f in ("-f", "--prompt-file"):
            a["prompt_file"] = need()
        elif f in KNOB_FLAGS:
            a["knobs"].append((KNOB_FLAGS[f], need(), f))
        elif f in SWITCH_KNOBS:
            a["knobs"].append((*SWITCH_KNOBS[f], f))
        elif f == "--opt":
            kv = need()
            if "=" not in kv:
                usage_error("--opt KNOB=VALUE")
            k, v = kv.split("=", 1)
            a["knobs"].append((k, v, f"--opt {k}"))
        elif f == "--stop":
            a["stops"].append(need())
        elif f in ("-sys", "--system"):
            a["system"] = need()
        elif f == "--template-kwargs":
            a["kwargs"] = need()
        elif f in ("-d", "--device"):
            a["device"] = need()
        elif f in ("--dtype", "--mode", "--config", "--stats-json"):
            a[f[2:].replace("-", "_")] = need()
        elif f in ("--warmup", "--runs"):
            a[f[2:]] = to_int(need(), f)
        elif f in ("--raw", "--show-prompt", "--dry-run", "--dump-stats", "--print-config", "--quiet", "--verbose", "-v"):
            a[{"-v": "verbose"}.get(f, f[2:].replace("-", "_"))] = True
        else:
            usage_error(f"unknown option {f}")
        i += 1
    if a["prompt"] is not None and a["prompt_file"]:
        usage_error("--prompt and --prompt-file are exclusive")
    if a["prompt"] is None and not a["prompt_file"] and not a["print_config"]:
        usage_error("one of --prompt / --prompt-file is required")
    if a["mode"] not in ("decode", "chat", "bench"):
        usage_error("--mode: decode, chat or bench")
    if a["raw"] and (a["system"] or a["kwargs"] != "{}"):
        usage_error("--raw has no template: --system / --template-kwargs don't apply")
    if a["runs"] < 1 or a["warmup"] < 0:
        usage_error("--runs must be >= 1 and --warmup >= 0")
    if a["device"] != "mac-gpu":
        usage_error(f"device {a['device']}: Mistral 5 Nano runs on mac-gpu only (out of core, 32 GB Mac)")
    if a["dtype"] and a["dtype"] != VARIANT:
        usage_error(f"dtype {a['dtype']} is not in this model folder (it has {VARIANT})")
    return a


def kv_bytes(m, n_tok: int) -> tuple[float, float, float]:
    """(used, allocated, per token) bytes of the decode state: GDP layers' fixed recurrent + conv state, DSA layers'
    [P, 256 | 256 | 128] f16 rows (models/mn5/model.py reset)."""
    gdp = sum(1 for i in range(m.n_layer) if m.head_kv[i] == 0)
    dsa = m.n_layer - gdp
    fixed = gdp * (1536 * 128 * 4 + 3 * 16896 * 2)
    per_tok = dsa * (256 + 256 + 128) * 2
    return fixed + per_tok * min(n_tok, m.capacity), fixed + per_tok * m.capacity, per_tok


def decode(argv: list[str]) -> int:
    a = parse(argv)
    if a["prompt_file"]:
        if a["prompt_file"] == "-":
            a["prompt"] = sys.stdin.read()
        else:
            try:
                a["prompt"] = Path(a["prompt_file"]).read_text()
            except OSError as e:
                usage_error(f"cannot open {a['prompt_file']}: {e.strerror}")
    sys.path.insert(0, str(ROOT))
    from models.mn5.pipeline import Pipeline
    overrides = {}
    for k, v, _ in a["knobs"]:
        overrides[k] = v
    try:
        p = Pipeline(mode=a["mode"], config_file=a["config"] or None, overrides=overrides)
    except RuntimeError as e:
        sys.stderr.write(f"{PROG}: {e}")
        return 2
    for w in p.warnings:
        print(w, file=sys.stderr)
    g = p.knob
    if g("decode.pipeline_depth") != "0":
        usage_error("--pipeline-depth 1: this model's loop is synchronous (0 only)")
    if g("template.thinking") not in ("auto",):
        usage_error("--think: this model has no thinking switch; use --reasoning-effort low / high / max")
    cfg_hash = p.config.hash(f"gguf:{VARIANT}")
    if a["print_config"]:
        print(json.dumps({"config": json.loads(p.config.to_json(True)), "hash": cfg_hash}))
        return 0
    try:
        kwargs = json.loads(a["kwargs"])
        assert isinstance(kwargs, dict)
    except (ValueError, AssertionError):
        usage_error("--template-kwargs must be a JSON object")
    msgs = ([{"role": "system", "content": a["system"]}] if a["system"] else []) + \
        [{"role": "user", "content": a["prompt"]}]
    req = dict(raw_text=a["prompt"]) if a["raw"] else dict(messages=msgs, template_kwargs=kwargs)
    try:
        ids = p.tok.encode(a["prompt"], True) if a["raw"] else p.encode(msgs, template_kwargs=kwargs)
    except (RuntimeError, ValueError) as e:
        sys.stderr.write(f"{PROG}: {e}\n")
        return 2
    if a["show_prompt"] or a["dry_run"]:
        text = a["prompt"] if a["raw"] else "".join(t for t, _ in p.render(msgs, template_kwargs=kwargs))
        sys.stderr.write(f"[prompt] {len(ids)} tokens\n{text}\n[ids] {' '.join(map(str, ids))}\n")
        if a["dry_run"]:
            return 0
    import time
    t0 = time.perf_counter()
    m = p.model
    load_ms = (time.perf_counter() - t0) * 1e3
    if len(ids) >= m.capacity:
        sys.stderr.write(f"{PROG}: prompt {len(ids)} tokens >= context {m.capacity} (-c)\n")
        return 2
    if not a["quiet"]:
        sys.stderr.write(f"{PROG}: mn5 {VARIANT} @ {a['device']} | ctx {m.capacity} | load {load_ms:.0f} ms | "
                         f"config {cfg_hash[:12]}\n")
    stream = g("out.stream") == "true"
    cancelled = {"n": 0}

    def on_sigint(*_):
        cancelled["n"] += 1
        if cancelled["n"] >= 2:
            os._exit(130)

    signal.signal(signal.SIGINT, on_sigint)
    common = dict(stop=tuple(a["stops"]), cancel=lambda: cancelled["n"] > 0, **req)
    for _ in range(a["warmup"]):
        p.generate(**common)
    results = []
    for run in range(a["runs"]):
        on_text = (lambda s: (sys.stdout.write(s), sys.stdout.flush())) if run == 0 and stream else None
        r = p.generate(on_text=on_text, **common)
        if run == 0:
            if not stream:
                sys.stdout.write(r.text)
            sys.stdout.write("\n")
            sys.stdout.flush()
        results.append(r)
        if cancelled["n"]:
            break
    r = results[0]
    med = lambda k: sorted(x.stats[k] for x in results)[len(results) // 2]  # noqa: E731
    ttft, tpot = med("ttft_ms"), med("tpot_ms")
    t = r.stats["t"]
    e2e_ms = t["done"] / 1e6
    fmt = lambda v, d=1: "n/a" if v < 0 else f"{v:.{d}f}"  # noqa: E731
    if a["dump_stats"] or a["verbose"]:
        used, alloc, per_tok = kv_bytes(m, r.prompt_tokens + len(r.tokens))
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30  # bytes on macOS
        c = m.cache
        runs = f" | median of {len(results)} runs" if a["runs"] > 1 else ""
        sys.stderr.write(f"[stats] model mn5 {VARIANT} @ {a['device']}{runs}\n")
        sys.stderr.write(f"[stats] prompt {r.prompt_tokens} tok (cached 0, prefilled {r.prompt_tokens}) | TTFT "
                         f"{fmt(ttft)} ms (render+tokenize {t['tokenized'] / 1e6:.2f}, prefill "
                         f"{(t['prefill_done'] - t['tokenized']) / 1e6:.1f}, first token "
                         f"{(t['first_token'] - t['prefill_done']) / 1e6:.2f}) | prefill "
                         f"{r.stats['prefill_tok_s']:.0f} tok/s\n")
        sys.stderr.write(f"[stats] output {len(r.tokens)} tok | TPOT {fmt(tpot, 2)} ms | decode "
                         f"{fmt(1000 / tpot if tpot > 0 else -1)} tok/s | E2E {e2e_ms / 1000:.2f} s | finish {r.finish}\n")
        sys.stderr.write(f"[stats] KV {used / 2**20:.1f} MiB used / {alloc / 2**20:.1f} MiB allocated "
                         f"({per_tok / 1024:.0f} KiB/tok) | peak RSS {peak:.2f} GiB\n")
        sys.stderr.write(f"[stats] experts: {c.n} GPU slots + {len(c.l2)} host slots | hits {c.hits}, host hits "
                         f"{c.host_hits}, SSD reads {c.misses}\n")
        if a["verbose"]:
            sys.stderr.write(f"[stats] decode steps: 0 pipelined, {max(len(r.tokens) - 1, 0)} synchronous | prefill "
                             f"chunks {r.stats['prefill_chunks']}\n")
    if a["stats_json"]:
        j = {"schema": "lokinfer.e2e.stats/1", "engine": "lokinfer", "config_hash": cfg_hash,
             "config": json.loads(p.config.to_json(True)), "model": "mn5", "variant": VARIANT, "device": a["device"],
             "load_ms": load_ms, "runs": len(results),
             "request": {"prompt_tokens": r.prompt_tokens, "cached_tokens": 0, "prefilled_tokens": r.prompt_tokens,
                         "raw": a["raw"]},
             "metrics": {"ttft_ms": ttft, "tpot_ms": tpot, "e2e_ms": e2e_ms, "prefill_tok_s": r.stats["prefill_tok_s"]},
             "output": {"tokens": len(r.tokens), "finish_reason": r.finish},
             "timestamps_ns": {k: v for k, v in t.items() if k != "done"}}
        s = json.dumps(j) + "\n"
        if a["stats_json"] == "-":
            sys.stderr.write(s)
        else:
            Path(a["stats_json"]).write_text(s)
    return 130 if cancelled["n"] else 0


def install() -> int:
    """The model folder the C++ CLIs resolve (-m mn5): a manifest naming this runner (no weights: the pipeline reads
    the GGUF, the expert fold and its trunk from their caches)."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    man = {"format": "lokinfer-python/1", "model": "mn5", "variant": VARIANT,
           "python": sys.executable, "root": str(ROOT), "module": "models.mn5.cli"}
    (MODEL_DIR / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    (MODEL_DIR / "e2e_options.json").write_text((Path(__file__).with_name("e2e_options.json")).read_text())
    print(f"wrote {MODEL_DIR}")
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["install"]:
        return install()
    if argv[:1] == ["decode"]:
        return decode(argv[1:])
    usage_error("models.mn5.cli: decode ARGS... | install")


if __name__ == "__main__":
    sys.exit(main())
