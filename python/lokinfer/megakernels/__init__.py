"""Experimental persistent decode megakernels (docs/megakernels/). Their kernels exist only in builds configured with
-DLOKINFER_BUILD_MEGAKERNELS=ON (Python module + LokiHost); `available()` says whether this one has them."""
from ..dtypes import i64
from ..ops._def import check, kernel_op
from ..types import TensorType


def available() -> bool:
    """Whether the loaded runtime was built with the megakernels (their kernels are registered)."""
    from .. import _lokinfer as _C
    return "mk_smoke_gpu" in _C.registered_kernels()


@kernel_op("mk_smoke_gpu")
def mk_smoke_gpu(x):
    """K1 smoke megakernel: one persistent grid of G threadgroups through 64 x 2 grid barriers (megakernels/smoke/).
    x i64[N] (reads x[0]; N >= 1, so outputs chain) -> i64[4]: [x[0] + 64 * G (G + 1) / 2, G, slot-sum mismatches,
    barrier timeouts]."""
    check(isinstance(x.type, TensorType) and x.dtype is i64 and x.rank == 1, "x must be i64[N]")
    return TensorType(i64, [4])


# ---- Llama-3.2-1B f16 decode megakernel (megakernels/llama3_1b/, docs/megakernels/llama3-1b-iphone-plan.md) ----------

L1B_LAYERS, L1B_PER_LAYER = 16, 6  # per layer: ln1.g, qkv.wt, o.wt, ln2.g, gateup.wt, down.wt
L1B_SCRATCH = 15360  # debug dump: h (2048) | qkv (3072) | attention out (2048) | mlp (8192)
L1B_PHASES = {"qkv": 0, "attn": 1, "combine": 2, "o": 3, "gateup": 4, "down": 5, "embed": 6}


def _l1b_check(ids, pos, kv, embed, inv_freq, norm_g, layer_weights):
    from ..dtypes import f16, f32
    check(isinstance(ids.type, TensorType) and ids.dtype is i64 and ids.rank == 1, "ids must be i64[1]")
    check(isinstance(pos.type, TensorType) and pos.dtype is i64 and pos.rank == 1, "pos must be i64[1]")
    check(kv.dtype is f16 and kv.rank == 4, "kv must be f16[16, 2, P, 512]")
    check(embed.dtype is f16 and embed.rank == 2, "embed must be f16[V, 2048]")
    check(inv_freq.dtype is f32, "inv_freq must be f32[32]")
    check(norm_g.dtype is f16, "norm_g must be f16[2048]")
    check(len(layer_weights) == L1B_LAYERS * L1B_PER_LAYER,
          f"needs {L1B_LAYERS} x {L1B_PER_LAYER} layer weights (ln1.g, qkv.wt, o.wt, ln2.g, gateup.wt, down.wt)")
    for w in layer_weights:
        check(w.dtype is f16, "layer weights must be f16")


@kernel_op("llama3_1b_layers_mk_gpu", inout=[2])
def llama3_1b_layers_mk_gpu(ids, pos, kv, embed, inv_freq, norm_g, *layer_weights, eps):
    """One Llama-3.2-1B decode step as ONE persistent megakernel up to the final RMSNorm: -> f16[1, 2048] (the graph's
    certified head follows). Writes this step's K / V rows into kv. Same bits as the graph's decode layers."""
    _l1b_check(ids, pos, kv, embed, inv_freq, norm_g, layer_weights)
    from ..dtypes import f16
    return TensorType(f16, [1, 2048])


@kernel_op("llama3_1b_step_mk_gpu", inout=[2])
def llama3_1b_step_mk_gpu(ids, pos, kv, embed, inv_freq, norm_g, *weights, eps):
    """One Llama-3.2-1B decode step with the certified LM head inside the megakernel (K6 v12): weights = the 96 layer
    weights, then the head's screening tables codes i32[V, 384], scales f16[V, 32], norms f32[V, 2] (fold_cert of the
    tied embedding) -> the next token i64[1], the graph's lm_head_argmax_cert_opt token bit for bit."""
    from ..dtypes import f16, f32, i32
    check(len(weights) == L1B_LAYERS * L1B_PER_LAYER + 3, "needs the 96 layer weights + codes, scales, norms")
    _l1b_check(ids, pos, kv, embed, inv_freq, norm_g, weights[:-3])
    codes, scales, norms = weights[-3:]
    check(codes.dtype is i32 and codes.rank == 2, "codes must be i32[V, 384]")
    check(scales.dtype is f16 and scales.rank == 2, "scales must be f16[V, 32]")
    check(norms.dtype is f32 and norms.rank == 2, "norms must be f32[V, 2]")
    return TensorType(i64, [1])


@kernel_op("llama3_1b_layers_mk_debug_gpu", inout=[2])
def llama3_1b_layers_mk_debug_gpu(ids, pos, kv, embed, inv_freq, norm_g, *layer_weights, eps, layers, stop_layer,
                                  stop_phase):
    """Tests: runs `layers` layers and stops after phase `stop_phase` (L1B_PHASES) of layer `stop_layer`; returns the
    scratch f16[15360] (h | qkv | attention out | mlp)."""
    _l1b_check(ids, pos, kv, embed, inv_freq, norm_g, layer_weights)
    from ..dtypes import f16
    return TensorType(f16, [L1B_SCRATCH])
