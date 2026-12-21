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


def think_filter(st: dict, piece: str, color: bool) -> str:
    """Streamed output -> display text: "[THINK]" -> "[thinking] " (dimmed on a terminal), "[/THINK]" -> end of the
    dim + a newline. A trailing partial tag is held back until the next piece. st: {"thought": bool, "buf": str}."""
    b, shown = st["buf"] + piece, ""
    while True:
        tag = "[/THINK]" if st["thought"] else "[THINK]"
        k = b.find(tag)
        if k < 0:
            break
        shown += b[:k] + (("\x1b[0m\n" if color else "\n") if st["thought"] else
                          ("\x1b[2m[thinking] " if color else "[thinking] "))
        st["thought"], b = not st["thought"], b[k + len(tag):]
    tag = "[/THINK]" if st["thought"] else "[THINK]"
    hold = next((n for n in range(min(len(tag) - 1, len(b)), 0, -1) if tag.startswith(b[-n:])), 0)
    st["buf"] = b[len(b) - hold:] if hold else ""
    return shown + (b[:len(b) - hold] if hold else b)


CHAT_USAGE = """usage: lokinfer-chat -m mn5 [options]       (Mistral 5 Nano: models/mn5/cli.py)

  -p, --prompt TEXT           first user message, then interactive
  -st, --single-turn          answer the first message and exit
  -sys, --system TEXT         system message
      --reasoning-effort E    low / high / max (default: the template's, high)
      --temp F --top-k N --top-p F --min-p F --repeat-penalty F --seed N, --greedy
      --max-turn-tokens N     per-answer cap (default 4096)
  -c, --ctx-size N            context capacity (default 4096)
      --on-overflow truncate-oldest|stop   when the next turn does not fit (default truncate-oldest)
      --interrupt keep|drop   what happens to an answer cut by Ctrl+C (default keep)
      --no-stats              no per-turn stats line
      --config FILE, --opt KNOB=VALUE, --print-config
      --prefill-chunk N, --expert-cache-gb F, --expert-host-gb F, --no-expert-prefetch
  In the chat: /help, /exit, /clear, /regen, /undo, /system TEXT, /set temp|top_p|top_k|min_p|seed|max_tokens V,
  /show stats|tokens|template|config; a line ending with \\ continues; \"\"\" opens / closes a multi-line message.
  The history keeps each answer's reasoning ([THINK]): the template replays it, as Mistral recommends.
"""


def chat(argv: list[str]) -> int:
    global PROG, USAGE
    PROG, USAGE = "lokinfer-chat", CHAT_USAGE
    o = dict(first="", single=False, system="", overflow="truncate-oldest", interrupt="keep", stats=True, config="",
             print_config=False, knobs={})
    i = 0

    def need():
        nonlocal i
        if i + 1 >= len(argv):
            usage_error(f"missing value for {argv[i]}")
        i += 1
        return argv[i]

    chat_flags = dict(KNOB_FLAGS, **{"--max-turn-tokens": "gen.max_output_tokens"})
    while i < len(argv):
        f = argv[i]
        if f in ("-h", "--help"):
            sys.stdout.write(USAGE)
            return 0
        elif f in ("-m", "--model"):
            need()
        elif f in ("-p", "--prompt"):
            o["first"] = need()
        elif f in ("-st", "--single-turn"):
            o["single"] = True
        elif f in ("-sys", "--system"):
            o["system"] = need()
        elif f in chat_flags and f not in ("-n", "--max-output-tokens", "-s"):
            o["knobs"][chat_flags[f]] = need()
        elif f in SWITCH_KNOBS and f not in ("--ignore-eos", "--no-stream"):
            o["knobs"][SWITCH_KNOBS[f][0]] = SWITCH_KNOBS[f][1]
        elif f == "--opt":
            kv = need()
            if "=" not in kv:
                usage_error("--opt KNOB=VALUE")
            k, v = kv.split("=", 1)
            o["knobs"][k] = v
        elif f == "--on-overflow":
            o["overflow"] = need()
        elif f == "--interrupt":
            o["interrupt"] = need()
        elif f == "--no-stats":
            o["stats"] = False
        elif f == "--config":
            o["config"] = need()
        elif f == "--print-config":
            o["print_config"] = True
        else:
            usage_error(f"unknown option {f}")
        i += 1
    if o["overflow"] not in ("truncate-oldest", "stop"):
        usage_error("--on-overflow: truncate-oldest or stop")
    if o["interrupt"] not in ("keep", "drop"):
        usage_error("--interrupt: keep or drop")
    if o["single"] and not o["first"]:
        usage_error("--single-turn needs --prompt")
    o["knobs"].setdefault("gen.max_output_tokens", "4096")
    sys.path.insert(0, str(ROOT))
    from models.mn5.pipeline import Pipeline
    try:
        p = Pipeline(mode="chat", config_file=o["config"] or None, overrides=o["knobs"])
    except RuntimeError as e:
        sys.stderr.write(f"{PROG}: {e}")
        return 2
    for w in p.warnings:
        print(w, file=sys.stderr)
    if p.knob("template.thinking") != "auto":
        usage_error("--think: this model has no thinking switch; use --reasoning-effort low / high / max")
    if o["print_config"]:
        print(json.dumps({"config": json.loads(p.config.to_json(True)), "hash": p.config.hash(f"gguf:{VARIANT}")}))
        return 0
    import time
    t0 = time.perf_counter()
    m = p.model
    load_ms = (time.perf_counter() - t0) * 1e3
    g = p.knob
    sp = dict(temperature=float(g("sampler.temperature")), top_p=float(g("sampler.top_p")),
              top_k=int(g("sampler.top_k")), min_p=float(g("sampler.min_p")),
              repetition_penalty=float(g("sampler.repeat_penalty")), seed=int(g("sampler.seed")) or int(time.time()))
    max_turn = int(g("gen.max_output_tokens"))
    sys.stderr.write(f"{PROG}: mn5 {VARIANT} | ctx {m.capacity} | load {load_ms:.0f} ms | temp {sp['temperature']:.2f} "
                     f"top-p {sp['top_p']:.2f} top-k {sp['top_k']} seed {sp['seed']}\n")
    tty = sys.stdin.isatty()
    color = sys.stdout.isatty()
    if tty:
        import readline  # noqa: F401  (line editing + history for input())
        sys.stderr.write("Type /help for commands. Ctrl+C stops an answer; Ctrl+C twice or Ctrl+D exits.\n")
    state = dict(generating=False, cancel=False, last_sigint=0.0)

    def on_sigint(*_):
        now = time.monotonic()
        if state["generating"]:
            if state["cancel"]:
                os._exit(130)
            state["cancel"] = True
            return
        if now - state["last_sigint"] < 2:
            os._exit(130)
        state["last_sigint"] = now
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, on_sigint)
    history = [{"role": "system", "content": o["system"]}] if o["system"] else []
    last = None
    turn = 0

    def first_user():
        return 1 if history and history[0]["role"] == "system" else 0

    def answer(regen: bool) -> None:
        nonlocal last, turn
        while True:  # overflow: drop the oldest user + assistant pair (never the system message)
            ids = p.encode(history)
            if len(ids) + min(max_turn, 256) <= m.capacity:
                break
            fu = first_user()
            if o["overflow"] == "stop" or len(history) - fu <= 1:
                sys.stderr.write(f"[context full: {len(ids)} tokens; /clear to start over]\n")
                history.pop()
                return
            del history[fu:min(fu + 2, len(history) - 1)]
            sys.stderr.write("[context: dropped the oldest turn]\n")
        out = {"thought": False, "buf": ""}

        def on_text(piece: str):  # [THINK] ... [/THINK] dimmed as "[thinking] ...", then the answer
            sys.stdout.write(think_filter(out, piece, color))
            sys.stdout.flush()

        seed = sp["seed"] + turn * (7919 if regen else 1) + (1 if regen else 0)
        state["cancel"], state["generating"] = False, True
        try:
            r = p.generate(messages=list(history), max_new=min(max_turn, m.capacity - len(ids)), on_text=on_text,
                           cancel=lambda: state["cancel"], **dict(sp, seed=seed))
        finally:
            state["generating"] = False
        sys.stdout.write(out["buf"])  # a held-back partial tag at the very end
        if out["thought"] and color:
            sys.stdout.write("\x1b[0m")
        sys.stdout.write("\n")
        sys.stdout.flush()
        turn += 1
        cut = r.finish == "cancelled"
        if cut:
            sys.stderr.write("[interrupted]\n")
        if not cut or o["interrupt"] == "keep":
            msg = {"role": "assistant", "content": r.content}
            if r.reasoning:
                msg["reasoning_content"] = r.reasoning
            history.append(msg)
        last = r
        if o["stats"]:
            st = r.stats
            tp = f"{st['tpot_ms']:.2f} ms | {1000 / st['tpot_ms']:.1f} tok/s" if st["tpot_ms"] > 0 else "n/a"
            sys.stderr.write(f"[turn {turn} | prompt {r.prompt_tokens} tok: cached {st['cached_tokens']}, prefilled "
                             f"{r.prompt_tokens - st['cached_tokens']} | TTFT {st['ttft_ms']:.1f} ms | {len(r.tokens)} "
                             f"tok | TPOT {tp} | ctx {r.prompt_tokens + len(r.tokens)}/{m.capacity} | finish "
                             f"{r.finish}]\n")

    def read_message():
        lines, block = [], False
        while True:
            try:
                line = input("> " if not lines and not block else ". ") if tty else sys.stdin.readline()
            except EOFError:
                return "\n".join(lines) if lines else None
            if not tty:
                if not line:
                    return "\n".join(lines) if lines else None
                line = line.rstrip("\n")
            if line == '"""':
                if block:
                    return "\n".join(lines)
                block = True
                continue
            if block:
                lines.append(line)
                continue
            if line.endswith("\\"):
                lines.append(line[:-1])
                continue
            lines.append(line)
            return "\n".join(lines)

    line, pending = o["first"], bool(o["first"])
    while True:
        if not pending:
            try:
                line = read_message()
            except KeyboardInterrupt:
                sys.stderr.write("\n(Ctrl+C again or Ctrl+D to exit)\n")
                continue
            if line is None:
                break
        pending = False
        if not line:
            continue
        if line.startswith("/") and not line.startswith("//"):
            parts = line.split(None, 2)
            cmd, a1, rest = parts[0], (parts[1] if len(parts) > 1 else ""), (parts[2] if len(parts) > 2 else "")
            if cmd in ("/exit", "/quit", "/bye"):
                break
            if cmd in ("/help", "/?"):
                sys.stderr.write(USAGE)
            elif cmd in ("/clear", "/reset"):
                del history[first_user():]
                p.clear()
                sys.stderr.write("[cleared]\n")
            elif cmd == "/undo":
                while history and history[-1]["role"] == "assistant":
                    history.pop()
                if history and history[-1]["role"] == "user":
                    history.pop()
            elif cmd == "/regen":
                if not history or history[-1]["role"] != "assistant":
                    sys.stderr.write("[nothing to regenerate]\n")
                else:
                    history.pop()
                    answer(True)
            elif cmd == "/system":
                text = (a1 + (" " + rest if rest else "")).strip()
                if history and history[0]["role"] == "system":
                    history[0]["content"] = text
                else:
                    history.insert(0, {"role": "system", "content": text})
            elif cmd == "/set":
                keys = {"temp": "temperature", "top_p": "top_p", "top_k": "top_k", "min_p": "min_p", "seed": "seed"}
                try:
                    if a1 in keys:
                        sp[keys[a1]] = (int if a1 in ("top_k", "seed") else float)(rest)
                    elif a1 == "max_tokens":
                        max_turn = int(rest)
                    else:
                        raise KeyError
                    sys.stderr.write(f"[{a1} = {rest}]\n")
                except (KeyError, ValueError):
                    sys.stderr.write("[/set: temp, top_p, top_k, min_p, seed, max_tokens]\n")
            elif cmd == "/show":
                if a1 == "template":
                    sys.stderr.write("".join(t for t, _ in p.render(history)) + "\n")
                elif a1 == "tokens":
                    sys.stderr.write(f"[ctx {len(p._hist)} cached / {m.capacity} capacity]\n")
                elif a1 == "config":
                    sys.stderr.write(f"[temp {sp['temperature']:.2f} top-p {sp['top_p']:.2f} top-k {sp['top_k']} "
                                     f"min-p {sp['min_p']:.2f} seed {sp['seed']} max_tokens {max_turn}]\n")
                elif last is not None:
                    st = last.stats
                    sys.stderr.write(f"[prompt {last.prompt_tokens} (cached {st['cached_tokens']}) | TTFT "
                                     f"{st['ttft_ms']:.1f} ms | out {len(last.tokens)} | TPOT {st['tpot_ms']:.2f} ms | "
                                     f"finish {last.finish}]\n")
            else:
                sys.stderr.write(f"[unknown command {cmd}: /help]\n")
            continue
        if line.startswith("//"):
            line = line[1:]
        history.append({"role": "user", "content": line})
        answer(False)
        if o["single"]:
            break
    return 0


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
    if argv[:1] == ["chat"]:
        return chat(argv[1:])
    usage_error("models.mn5.cli: decode ARGS... | chat ARGS... | install")


if __name__ == "__main__":
    sys.exit(main())
