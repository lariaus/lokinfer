"""Llama-3.2-1B-Instruct f16 decode step with the megakernel (docs/megakernels/llama3-1b-iphone-plan.md, K4).

The graph's decode contract (models/llama3/model.py build_generate(token_io=True)): ids i64[1] (the previous step's
token), pos i64[1], kv f16[16, 2, P, 512] (inout) -> the next token i64[1]. v0: ONE megakernel dispatch runs the
embedding row, the 16 layers and the final RMSNorm; the graph's certified LM head (lm_head_argmax_cert_opt) follows.
K6 v12 (default): the certified head runs inside the same dispatch (llama3_1b_step_mk_gpu, megakernels/llama3_1b/head.h).

`c(key)` returns the device tensor of a folded checkpoint key (models/llama3/model.py `_consts`), so the megakernel
graph shares the weights with the per-op graph built over the same arrays."""
from __future__ import annotations

LAYERS, KV_W, EPS = 16, 512, 1e-5
LAYER_KEYS = ("ln1.g", "qkv.wt", "o.wt", "ln2.g", "gateup.wt", "down.wt")


def layer_weights(c):
    return [c(f"layer.{i}.{k}") for i in range(LAYERS) for k in LAYER_KEYS]


def build_decode(c, options: dict | None = None, out: str = "token"):
    """out: "token" (the decode step: -> i64[1]), "normed" (the final normalized row f16[1, 2048] on the CPU: tests)."""
    import lokinfer as lk
    from lokinfer import megakernels as MK

    assert out in ("token", "normed")
    options = {k: v for k, v in (options or {}).items() if not k.startswith("model.")}

    # K6 v12 (default 1): the certified head inside the megakernel's dispatch, -0.10 / -0.11 ms vs the graph's head after
    # it (A20, C = 128 / 1536 / 8320); 0 = the graph's head; 2 = inside with every row rescored (tests)
    head_in = out == "token" and str(options.get("mk.head", "1")) in ("1", "2")
    heads = (c("head.cert.codes"), c("head.cert.scales"), c("head.cert.norms"))

    def fn(ids, pos, kv):
        if head_in:  # K6 v12: the certified head inside the megakernel's dispatch
            return MK.llama3_1b_step_mk_gpu(ids, pos, kv, c("embed"), c("rope.inv_freq"), c("norm.g"),
                                            *layer_weights(c), *heads, eps=EPS)
        normed = MK.llama3_1b_layers_mk_gpu(ids, pos, kv, c("embed"), c("rope.inv_freq"), c("norm.g"),
                                            *layer_weights(c), eps=EPS)
        if out == "normed":
            return lk.ops.to_cpu(normed)
        return lk.ops.f16_gpu.lm_head_argmax_cert_opt_f16_gpu(
            normed, c("embed"), *heads)

    return lk.compile(fn, input_types=[lk.TensorType(lk.i64, [1]), lk.TensorType(lk.i64, [1]),
                                       lk.MutableType(lk.f16, [LAYERS, 2, lk.Sym("P"), KV_W])], options=options)
