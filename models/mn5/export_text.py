"""Mistral 5 Nano MXFP4 -> a lokinfer text model folder for the C++ runner (docs/impl-notes/mn5-cpp-driver-plan.md,
MN5 L3.8 step 1). Read by src/text/pipeline.cpp; the "runner" section selects the out-of-core MoE runner
(src/text/runners/moe_stream.cpp) instead of the prefill / decode graph roles.

    .venv/bin/python -m models.mn5.export_text [OUT_DIR] [--capacity N]

Layout ("lokinfer-text/1" + "runner"):
  * graphs: ONE multi-entry skeleton "mn5.gpu" (the Python driver's segments, models/mn5/model.py _segments):
    "start" (ids, pos, states of the leading non-MoE blocks) -> (streams, expert ids, weights, router input, predicted
    ids, predicted weights); per MoE block i "mix_i" (streams, pos, block i's state) -> streams and "ffn_i" (streams,
    router input, slots, weights, pool, expert ids, pos, states of the following non-MoE blocks) -> the next block's
    router outputs, or the last row's logits after the last block. The pool is an input u8[S, SLOT]: the runner sizes S;
  * runner.expert_cache: the fold's experts.bin geometry (slot bytes, MoE block -> layer), the readers, the budgets;
  * runner.segments: the entry order and which blocks' states each entry takes (the state argument lists);
  * state: per layer, the GDP recurrent state + conv window (kind "state") or the DSA KV rows (positional, [P, w]);
  * zero-copy weights (models/text_export.py): constants reference byte ranges of the fold's memory-mapped files,
    including the packed projections (models/mn5/fold.py pack()).
Default OUT_DIR: ~/.cache/lokinfer/models/mn5-mxfp4.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

MODEL_ID = "mn5-mxfp4"
REASONING = {"open": "[THINK]", "close": "[/THINK]", "label": ""}


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def export(out: Path | None = None, capacity: int | None = None, mix_shared: bool = True) -> Path:
    import numpy as np

    from lokinfer.text import convert_tokenizer_gguf
    from models import text_export as X
    from models.llama3 import gguf
    from models.mn5 import fold as FOLD
    from models.mn5 import model as M
    from models.mn5 import pipeline as P
    from models.mn5 import reference_gguf as R

    out = Path(out or Path.home() / ".cache" / "lokinfer" / "models" / MODEL_ID)
    (out / "blobs").mkdir(parents=True, exist_ok=True)
    (out / ".complete").unlink(missing_ok=True)  # incomplete until the end
    FOLD.pack(lambda m: print(m, flush=True))
    meta = gguf.read(R.path()).meta
    convert_tokenizer_gguf(meta, out / "tokenizer.lktok")
    (out / "chat_template.jinja").write_text(meta["tokenizer.chat_template"])
    e2e = json.loads(P.E2E_OPTIONS.read_text())
    if capacity is None:  # the E2E scenarios' n_ctx (prompt-xl 8192 + 128 + margin), not the tests' ctx.size 4096:
        # a 4096 export refuses prompt-xl ("the context holds 4096"); 12-22 an A/B ran a 4096 export by mistake
        capacity = max(int(e2e.get("mac-gpu", {}).get("ctx.size", 4096)), 8448)

    m = M.Mn5(capacity=capacity, export=True, mix_shared=mix_shared)
    try:
        names = {m._entry_name(k): k for k in m._exe}
        ranges = X.FileRanges(m.sd)
        stats = {"mapped": 0, "blobs": 0}
        first = next(iter(m._exe.values()))  # the multi-entry model (the other entries are views of it)
        # the tuned settings the Python driver compiles with (MN5_OPTIONS + overrides): same kernels, same tokens
        graphs = {"mn5.gpu": X.write_graph(first, "mn5.gpu", out, ranges, stats, "mn5",
                                           runtime_options={"mac-gpu": {k: str(v) for k, v in m.options.items()}})}
        segments = []
        for n, k in names.items():
            seg = {"entry": n, "states": [int(j) for j in m._absorb.get(k, [])]}
            if isinstance(k, tuple):
                seg["kind"], seg["layer"] = k[0], int(k[1])
                if k[0] == "mix":
                    seg["states"] = [int(k[1])]
                else:
                    seg["moe_block"] = m.moe_index[k[1]]
            else:
                seg["kind"] = k
            segments.append(seg)
        state = []
        for i in range(m.n_layer):
            if m.head_kv[i] == 0:
                state.append({"layer": i, "kind": "state", "tensors": [
                    {"dtype": "f32", "shape": [1536, 128]}, {"dtype": "f16", "shape": [3, 16896]}]})
            else:
                state.append({"layer": i, "kind": "kv", "tensors": [
                    {"dtype": "f16", "shape": [capacity, w]} for w in (256, 256, 128)]})
        info = json.loads((FOLD.ROOT / "experts.json").read_text())
        manifest = {
            "format": "lokinfer-text/1",
            "model": MODEL_ID,
            "variant": "mxfp4",
            "gguf": Path(R.path()).name,
            "fold": {"dir": str(FOLD.ROOT), "version": FOLD.FOLD_VERSION, "pack": FOLD.PACK_VERSION},
            "tokenizer": "tokenizer.lktok",
            "chat_template": "chat_template.jinja",
            "special_tokens": {"bos_token": meta["tokenizer.ggml.tokens"][meta["tokenizer.ggml.bos_token_id"]],
                               "eos_token": meta["tokenizer.ggml.tokens"][meta["tokenizer.ggml.eos_token_id"]]},
            "add_bos": False,  # the template writes its own <s>
            "stop_ids": [int(meta["tokenizer.ggml.eos_token_id"])],
            "reasoning": REASONING,
            "tool_format": "mistral",
            # OpenAI reasoning_effort -> the template's levels (low / high / max; the template raises on others), like
            # vLLM's --reasoning-effort-map; the server applies it (src/server/text_engine.cpp)
            "reasoning_effort_map": {"none": "low", "minimal": "low", "low": "low", "medium": "high", "high": "high",
                                     "xhigh": "max", "max": "max"},  # the server's tool-call parser: [TOOL_CALLS]NAME[ARGS]{...} (lokinfer/text/output_parser.h)
            # 12-22: big allocations (trunk, expert pool, KV) in a residency set attached per command buffer, not to
            # the queue: past ~13 GB wired macOS 27 re-wires a queue set before every submit (TPOT 128k 88 -> 55 ms,
            # 256k 362 -> 58 ms; 8448 unchanged)
            "runtime_settings": {"gpu.detach_min_mb": 64},
            "graphs": graphs,
            "runner": {
                "kind": "moe_stream",
                "graph": "mn5.gpu",
                "segments": segments,
                "moe_layers": [int(b) for b in m.moe],
                "top_k": 10,
                "n_experts": FOLD.N_EXPERT,
                "predicts_next": bool(m.prefetch),
                "prefill_chunk": 1024,
                "trunk_bytes": int(sum(np.asarray(v).nbytes for v in m.sd.values())),  # budget: pool = GPU - trunk
                # step 8a (12-21 A/B 7, 2 rounds): decode commits each mixer without a CPU wait (its FFN queues behind
                # it): TPOT -4.8 %, TTFT equal. Past the submit cliff (a one-level pool) it is 3x worse: keep it with the
                # two-level budget only.
                "async_mix": True,
                # 12-22: after each prefill free the prefill-sized arenas (+ the storage recycling pool): otherwise
                # decode keeps 0.5-1 GB more in the queue-attached residency set and TPOT drifts up request after
                # request (graph / token 30 -> 39 ms after 1-2k-token prompts; L3 re-record TPOT 69-79 vs 42 alone)
                "release_arenas": True,
                # 12-22: a prompt longer than this runs as consecutive layer-major windows (the held activations are
                # ~80 KB / row): 48k-token prompt, 64k export: unbounded 104.0 s + 1.59M pages swapped out, 16k 95.4 s
                # and no swap, 32k 108.6 s (bit-exact tokens at any window, a multiple of prefill_chunk)
                "prefill_window": 16384,
                # 12-22: decode commits block i+1's mixer right behind block i's FFN (both async) and only then waits
                # for the FFN's expert ids: the mixer hides the readback round trip (cb gaps before the 28 mixers 0.15 ->
                # 0.001 ms). In-process A/B (same tokens): TPOT median -0.75 %, cross-process -1.7 %, cb view -4 %.
                "early_mix": True,
                # 12-22: decode submits the less confident SSD prefetches after the block's demand reads (fMoE-style
                # demand first; expert_cache.pf_defer_rank)
                "pf_defer": True,
                # 12-22: each MoE block's mixer also runs the shared expert + latent_down (model.py mix_shared):
                # mix_i (s, sc, pos, st) -> (s, shared f16[T, 3072], z f16[T, 768]); ffn_i takes (s, shared, z, slots,
                # ...). That GPU work runs while the host waits for the block's experts; same kernels, same bits
                "mix_shared": bool(mix_shared),
                "expert_cache": {
                    "file": str((FOLD.ROOT / "experts.bin").resolve()),
                    "slot_bytes": FOLD.SLOT,
                    "offset": "((moe_block * n_experts) + expert) * slot_bytes",
                    "moe_blocks": info["moe_blocks"],
                    "readers": M.READERS,
                    "gpu_budget_gb": M.GPU_BUDGET_GB,
                    "other_gb": M.OTHER_GB,
                    # host level: cap 11 GB, sized at load to what the machine has free (minus the GPU pool and 4 GB
                    # headroom): 12-22 A/B 12-14 (cooled, 2 rounds, same tokens), 6 -> 11 GB = TPOT 58-59 -> 42.2-42.8
                    # ms (-28 %), decode SSD reads ~35 / token (llama.cpp 46), TTFT unchanged, no swap-outs
                    "host_gb": 11.0,
                    "host_auto": True,
                    "host_headroom_gb": 4.0,
                    # Fix B (MN5 L3, 12-21 A/B 6, cooled, 2 rounds, same tokens): a prefill prefetch only reads experts
                    # >= 3 rows predict: TTFT -7.3 / -7.7 %, TPOT -1.3 / -0.6 %, prefill reads 27.9 -> 25.6 GB
                    "pf_votes": 3,
                    # Fix B v2 (12-21 A/B 7, 2 rounds): cancel the block's still-queued wrong SSD prefetches at begin()
                    # (the victim gets its slot back): TTFT -2..-5 %, TPOT equal, ~830 reads fewer
                    "pf_cancel": 1,
                    # Fix D (12-22 A/B 13, 2 rounds): 2 copier threads take the decode host copies + demotions off the
                    # 4 SSD readers (a demoted job stays cancellable until its read): TPOT -4.5 / -5.9 %, TTFT equal
                    "copiers": 2,
                    # 12-22 A/B 17: while the main thread waits for a block's experts it runs queued copier tasks
                    # itself (2 = also SSD reads: +5 % TPOT, a read on the main thread delays its wake-up): TPOT
                    # -0.7 / -3.8 %, TTFT equal. 3 (12-22 A/B 44, ABBA, same tokens): not while the awaited job already
                    # runs on another thread (a ~0.23 ms copy there delays the reaction to it): TPOT 42.4 vs 43.4, -2.2 %
                    "waiter_help": 3,
                    # 12-22 A/B 47-49 (gates, ABCCBA + 8-arm ABBA, same tokens): with the runner's pf_defer, the SSD
                    # prefetches of router ranks >= this wait until the block's demand reads landed (a read takes
                    # 0.89 ms alone, 1.83 ms with 3 others in flight); the 5 most confident stay immediate. Demand
                    # wait -0.5..-1.0 s / 1024 tokens, prefetch wait +0.1..+0.4 s: TPOT median -2.2 %, mean -0.7 %
                    # (defer all: +1.5 %, the prefetches land too late)
                    "pf_defer_rank": 5,
                    # memory pressure (dispatch source): WARN gives back half the host level, CRITICAL all, NORMAL
                    # takes it back (12-22 injection test: same tokens, level regrown)
                    "pressure": 1,
                },
            },
            "state": state,
            # the same tensors as the pipeline's KV groups, in the graphs' argument order (layer by layer): the Session
            # allocates them (never zero-filled: the graphs reset the state at position 0), snapshots / restores them
            # (prefix reuse); "kind": "state" = reused by an exact continuation only (the GDP recurrence cannot roll
            # back; the DSA rows are positional but ride along)
            # "positional": the DSA rows (row p = position p): a later prefill from position n overwrites rows >= n
            # before any causal read, so the snapshot skips them (the Python driver snapshots the GDP state only)
            "kv_groups": [{"name": f"l{st['layer']}.{n}", "kind": "state", "dtype": t["dtype"], "shape": t["shape"],
                           **({"positional": True} if st["kind"] == "kv" else {})}
                          for st in state for n, t in enumerate(st["tensors"])],
            # the snapshot point: the end of the prompt's last "[/INST]" (every MN5 chat prompt ends with it), so a
            # next turn restarts from the previous prompt's end (the Python driver's prompt-end snapshot)
            "state_snapshot": {"after": [int(meta["tokenizer.ggml.tokens"].index("[/INST]"))], "_text": "[/INST]"},
            "capacity": capacity,
            "vocab": int(len(meta["tokenizer.ggml.tokens"])),

            "sha256": {"chat_template.jinja": _sha256(out / "chat_template.jinja"),
                       "e2e_options.json": _sha256(P.E2E_OPTIONS)},
        }
    finally:
        m.close()
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (out / "e2e_options.json").write_text(P.E2E_OPTIONS.read_text())
    X.prune_blobs(out, graphs)
    (out / ".complete").write_text("ok\n")
    print(f"constants: {stats['mapped'] / 2**30:.2f} GiB referenced in the fold, {stats['blobs'] / 2**20:.1f} MiB in blobs")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?")
    ap.add_argument("--capacity", type=int)
    ap.add_argument("--no-mix-shared", action="store_true", help="the previous graph split (A/B)")
    a = ap.parse_args()
    print(export(Path(a.out) if a.out else None, a.capacity, not a.no_mix_shared))
