"""MLX (mlx-lm, Python) E2E worker (bench/e2e/README.md protocol). Runs under the MLX venv's interpreter (launcher:
mlx_worker.sh), never lokinfer's. Model: `<baselines_dir>/models-e2e/<model id>` (an mlx-lm fp16 dir whose tensors are
bit-identical to lokinfer's f16 arrays, or for a GGUF-quantized model an mlx-lm quantized dir with the GGUF's per-tensor
bit widths; override with LOKINFER_MLX_E2E_MODELS=<dir holding the model dirs>). Hybrid models (a recurrent state per
linear-attention layer, ArraysCache) cannot trim the cache: a warm request that is not an exact continuation runs cold.

Per request (details doc "Harness adapters", MLX bullet):
- t_submit right before `tokenizer.apply_chat_template` (template + tokenize inside TTFT; stream_generate's own clock
  starts after both);
- `mlx_lm.stream_generate` with the greedy sampler, `max_tokens=osl` and an empty EOS set (the `mlx_lm.benchmark`
  "don't stop" approach), stamping every non-empty `text`; the last token's text comes in the final response, after
  `detokenizer.finalize()`;
- the wired limit is set once at load (stream_generate's own `wired_limit()` then sets the same value: no residency
  change inside TTFT);
- cold = a fresh `make_prompt_cache`; warm = one cache kept across prime / run, trimmed to the longest common token
  prefix with the new prompt (what mlx_lm.server's prompt cache does), only the suffix is prefilled.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# The protocol owns the original stdout; anything else written to fd 1 (mlx-lm's warnings, library prints) goes to
# stderr so it can never corrupt the JSON stream.
PROTO = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)

ROOT = Path(__file__).resolve().parents[3]


def now_ns() -> int:
    return time.clock_gettime_ns(time.CLOCK_UPTIME_RAW)


def log(*a):
    print("[mlx_worker]", *a, file=sys.stderr, flush=True)


def models_dir() -> Path:
    env = os.environ.get("LOKINFER_MLX_E2E_MODELS")
    if env:
        return Path(env).expanduser()
    base = subprocess.run([str(ROOT / "scripts" / "lk-config"), "baselines_dir"], capture_output=True,
                          text=True).stdout.strip()
    if not base:
        raise RuntimeError("baselines_dir is not configured (lokinfer.local.json or LOKINFER_BASELINES)")
    return Path(base) / "models-e2e"


class Engine:
    def __init__(self):
        self.model = self.tok = None
        self.cache = None      # the prompt cache (list of per-layer KVCache)
        self.cache_ids = []    # the token ids the cache holds, in order
        self.prefill_step_size = 2048

    def load(self, model_id: str, knobs: dict) -> dict:
        import mlx.core as mx
        import mlx_lm
        from mlx.utils import tree_flatten
        from mlx_lm import load
        t0 = time.perf_counter()
        path = models_dir() / model_id
        self.model, self.tok = load(str(path))
        self.tok.eos_token_ids = set()  # forced OSL: never stop on EOS (mlx_lm.benchmark does the same)
        self.prefill_step_size = int(knobs.get("prefill_step_size", 2048))
        mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
        self.flush()
        dtypes = {str(v.dtype) for _, v in tree_flatten(self.model.parameters())}
        log(f"loaded {path} ({os.path.realpath(path)}), param dtypes {sorted(dtypes)}")
        # f16 models: every parameter f16 (the same arrays as lokinfer's); quantized models (config "quantization",
        # e.g. the Qwen3.8 27B conversion with the GGUF's per-tensor bit widths): packed uint32 weights, f16 the rest,
        # f32 where the model keeps it (Gemma 4 26B-A4B's router, as lokinfer's)
        quantized = "quantization" in json.loads((path / "config.json").read_text())
        allowed = {"mlx.core.float16", "mlx.core.float32", "mlx.core.uint32"} if quantized else {"mlx.core.float16"}
        if not dtypes <= allowed or "mlx.core.float16" not in dtypes:
            raise RuntimeError(f"expected {sorted(allowed)} parameters, got {sorted(dtypes)}")
        if knobs.get("router_convention") == "mlx-lm":
            self._mlx_lm_router()
        return {"ok": True, "engine": "mlx", "version": f"mlx {mx.__version__} / mlx-lm {mlx_lm.__version__}",
                "knobs": knobs, "load_ms": (time.perf_counter() - t0) * 1e3}

    def _mlx_lm_router(self):
        """MoE routers in mlx-lm's own convention (G26X.1, 2026-12-19): proj / scale / per_expert_scale f16, router.proj
        8-bit group 64 (mlx-lm's gemma4 quant_predicate, what its own conversions ship). The exact checkpoint keeps
        the router f32 like lokinfer does, which promotes MLX's whole residual stream to f32 (decode 41 vs 14.8 ms,
        bench/models/bench_gemma4_baselines.py): MLX at its best, as in the forward-pass baselines."""
        import mlx.core as mx
        import mlx.nn as nn
        lm = getattr(self.model, "language_model", self.model)
        routers = [l.router for l in lm.model.layers if getattr(l, "router", None) is not None]
        for r in routers:
            r.proj.weight = r.proj.weight.astype(mx.float16)
            r.scale, r.per_expert_scale = r.scale.astype(mx.float16), r.per_expert_scale.astype(mx.float16)
        if routers:
            nn.quantize(self.model, group_size=64, bits=8, class_predicate=lambda p, m: p.endswith("router.proj"))
        log(f"router convention mlx-lm: {len(routers)} routers f16 + 8-bit proj")

    def flush(self):
        from mlx_lm.models.cache import make_prompt_cache
        self.cache = make_prompt_cache(self.model)
        self.cache_ids = []

    def _offset(self) -> int:
        """Positions the cache holds: the first layer with a position count (hybrid models: layer 0 may be a
        linear-attention ArraysCache, which has none)."""
        return next((c.offset for c in self.cache if hasattr(c, "offset")), 0)

    def render(self, messages, kwargs, add_generation_prompt) -> list:
        return list(self.tok.apply_chat_template(messages, add_generation_prompt=add_generation_prompt,
                                                 **(kwargs or {})))

    def generate(self, messages, kwargs, osl, add_generation_prompt=True) -> dict:
        """The timed path: render + tokenize, LCP against the cache, stream_generate. Returns stamps and tokens."""
        from mlx_lm import stream_generate
        from mlx_lm.models.cache import can_trim_prompt_cache, trim_prompt_cache
        t_submit = now_ns()
        ids = self.render(messages, kwargs, add_generation_prompt)
        lcp = 0
        for a, b in zip(self.cache_ids, ids):
            if a != b:
                break
            lcp += 1
        lcp = min(lcp, len(ids) - 1)  # at least one token must be processed to produce logits
        offset = self._offset()
        if offset > lcp:
            if can_trim_prompt_cache(self.cache):
                trim_prompt_cache(self.cache, offset - lcp)
            else:  # a recurrent state (ArraysCache) cannot rewind; trim_prompt_cache would silently do nothing
                self.flush()
                lcp = 0
        t_first = t_last = 0
        out_ids, parts, n_out = [], [], 0
        for r in stream_generate(self.model, self.tok, ids[lcp:], max_tokens=osl, prompt_cache=self.cache,
                                 prefill_step_size=self.prefill_step_size):
            if r.text:
                t_last = now_ns()
                if not t_first:
                    t_first = t_last
                parts.append(r.text)
            out_ids.append(int(r.token))
            n_out = r.generation_tokens
        # The cache now holds the prompt and every output token (generate_step runs one step ahead, so the last
        # token's KV is in the cache too); keep the id record in sync with it.
        self.cache_ids = (ids + out_ids)[:self._offset()]
        if len(self.cache_ids) != self._offset():
            log(f"cache offset {self._offset()} != recorded ids {len(self.cache_ids)}: flushing")
            self.flush()
        return {"t_submit": t_submit, "t_first_emit": t_first, "t_last_emit": t_last, "n_out": n_out,
                "output_ids": out_ids, "cached_tokens": lcp, "prefilled_tokens": len(ids) - lcp,
                "text": "".join(parts)}


def main():
    e = Engine()
    for line in sys.stdin:
        q = json.loads(line)
        try:
            cmd = q["cmd"]
            if cmd == "quit":
                return
            if cmd == "load":
                out = e.load(q["model"], q.get("knobs", {}))
            elif cmd == "ids":
                out = {"ids": e.render(q["messages"], q.get("kwargs", {}), q.get("add_generation_prompt", True))}
            elif cmd == "prime":
                e.flush()
                e.generate(q["messages"], q.get("kwargs", {}), 1, add_generation_prompt=False)
                out = {"ok": True, "cached_tokens": e._offset()}
            elif cmd == "run":
                if q.get("cold", True):
                    e.flush()
                out = e.generate(q["messages"], q.get("kwargs", {}), int(q["osl"]))
                out["finish"] = "length"
            else:
                out = {"error": f"unknown cmd {cmd}"}
        except Exception as ex:  # noqa: BLE001
            out = {"error": f"{type(ex).__name__}: {ex}"}
        PROTO.write(json.dumps(out) + "\n")
        PROTO.flush()


if __name__ == "__main__":
    main()
