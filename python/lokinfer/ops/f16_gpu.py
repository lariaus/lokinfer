"""f16 GPU ops (Qwen3-ASR phase 1; kernels/gpu/f16_basic.metal + f16_gpu.cpp). One function per kernel.

The op contract (signatures, semantics; the same on the CPU, `ops/f16.py`) is docs/impl-notes/qwen3-asr-f16-kernels.md.
Storage f16, float math inside the kernels, one rounding at the output."""
from ..dims import as_dim, ceildiv, dmin
from ..dtypes import f16, f32, i16, i32, i64, u8
from ..types import TensorType
from ._def import check, kernel_op


def _f16(*xs, rank=None):
    for x in xs:
        check(isinstance(x.type, TensorType) and x.dtype is f16, "expected f16 tensor operands")
        if rank is not None:
            check(x.rank == rank, f"expected rank-{rank} operands, got {x.type}")


class _Shaped:
    """A stand-in operand for shape checks (type, dtype, rank, shape of a TensorType)."""

    def __init__(self, t):
        self.type, self.dtype, self.shape, self.rank = t, t.dtype, t.shape, len(t.shape)


def _pos(pos):
    check(isinstance(pos.type, TensorType) and pos.dtype is i64 and pos.rank == 1 and pos.shape[0] == 1,
          "pos must be i64[1]")


def _same(a, b, what):
    check(len(a.shape) == len(b.shape) and all(x == y for x, y in zip(a.shape, b.shape)), f"{what} shape mismatch")


def _static(d, what):
    d = as_dim(d)
    check(d.is_const, f"{what} must be static")
    return d.value


def _int(v, name):
    check(isinstance(v, int) and not isinstance(v, bool), f"{name} must be an int")
    return int(v)


def _float(v, name):
    check(isinstance(v, (int, float)) and not isinstance(v, bool), f"{name} must be a number")
    return float(v)


def _conv_out(n):
    return (n - 1) // 2 + 1  # 3x3, stride 2, pad 1


# --- audio encoder front end --------------------------------------------------------------------------------------


@kernel_op("audio_cnn_f16_gpu")
def audio_cnn_f16_gpu(features, w1, b1, w2, b2, w3, b3, w_out):
    """The conv front end, one chunk at a time: features f32[n, F, Tm] (real: [n, 128, 100]); per chunk x =
    features[c]^T as NHWC [Tm, F, 1] (cast to f16), three conv2d 3x3 stride 2 pad 1 + bias + GELU(erf) (weights
    f16[Co, 3, 3, Ci], H = time, W = freq; f16 between layers) -> [H3, W3, Co], flattened per time step as
    (freq, channel) and @ w_out f16[W3 * Co, D] -> f16[n, H3, D] (real: [n, 13, 1024])."""
    check(isinstance(features.type, TensorType) and features.dtype is f32 and features.rank == 3,
          "features must be f32[n, F, T]")
    _f16(w1, w2, w3, rank=4)
    _f16(b1, b2, b3, rank=1)
    _f16(w_out, rank=2)
    f, tm = _static(features.shape[1], "features F"), _static(features.shape[2], "features T")
    co = _static(w1.shape[0], "Co")
    check([as_dim(d) for d in w1.shape] == [as_dim(x) for x in (co, 3, 3, 1)], "w1 must be f16[Co, 3, 3, 1]")
    for w, b in ((w2, b2), (w3, b3)):
        check([as_dim(d) for d in w.shape] == [as_dim(x) for x in (co, 3, 3, co)], "w2 / w3 must be f16[Co, 3, 3, Co]")
    for b in (b1, b2, b3):
        check(as_dim(b.shape[0]) == as_dim(co), "conv biases must be f16[Co]")
    h3, w3_ = _conv_out(_conv_out(_conv_out(tm))), _conv_out(_conv_out(_conv_out(f)))
    check(as_dim(w_out.shape[0]) == as_dim(w3_ * co), f"w_out must be f16[{w3_ * co}, D]")
    return TensorType(f16, [features.shape[0], h3, w_out.shape[1]])


@kernel_op("add_pos_prefix_f16_gpu")
def _add_pos_prefix(x, pos, *, rows):
    _f16(x, rank=3)
    _f16(pos, rank=2)
    check(as_dim(pos.shape[0]) == as_dim(x.shape[1]) and as_dim(pos.shape[1]) == as_dim(x.shape[2]),
          "pos must be f16[P, D] for x f16[n, P, D]")
    r, n = as_dim(rows), as_dim(x.shape[0])
    if r.is_const and n.is_const:
        check(0 <= r.value <= n.value * _static(x.shape[1], "P"), "rows must be <= n * P")
    return TensorType(f16, [rows, x.shape[2]])


def add_pos_prefix_f16_gpu(x, pos, rows):
    """y = (x + pos[None]).reshape(n * P, D)[:rows] for x f16[n, P, D], pos f16[P, D] (positions restart every chunk);
    rows: a Dim (e.g. N_a from dim_read) or int, rows <= n * P (checked at run time)."""
    return _add_pos_prefix(x, pos, rows=as_dim(rows))


# --- GEMM ---------------------------------------------------------------------------------------------------------


def _gemm_rule(x, w, *bias):
    _f16(x, w, rank=2)
    check(as_dim(x.shape[1]) == as_dim(w.shape[0]), f"x [M, K] and w [K, N]: inner dims differ: {x.shape}, {w.shape}")
    if bias:
        _f16(bias[0], rank=1)
        check(as_dim(bias[0].shape[0]) == as_dim(w.shape[1]), "bias must be f16[N]")
    return TensorType(f16, [x.shape[0], w.shape[1]])


@kernel_op("gemm_f16_gpu")
def gemm_f16_gpu(x, w):
    """x f16[M, K] @ w f16[K, N] -> f16[M, N] (float accumulation)."""
    return _gemm_rule(x, w)


@kernel_op("gemm_bias_f16_gpu")
def gemm_bias_f16_gpu(x, w, b):
    """x f16[M, K] @ w f16[K, N] + b f16[N] -> f16[M, N]."""
    return _gemm_rule(x, w, b)


@kernel_op("lm_head_last_f16_gpu")
def lm_head_last_f16_gpu(x, table):
    """x[T-1] @ table^T in f32 for x f16[T, D], table f16[V, D] (the tied embedding) -> f32[1, V]."""
    _f16(x, table, rank=2)
    check(as_dim(x.shape[1]) == as_dim(table.shape[1]), "x f16[T, D] and table f16[V, D] must share D")
    return TensorType(f32, [1, table.shape[0]])


# --- elementwise / norms ------------------------------------------------------------------------------------------


@kernel_op("gelu_erf_f16_gpu")
def gelu_erf_f16_gpu(x):
    """0.5 x (1 + erf(x / sqrt 2)) over f16[R, C]."""
    _f16(x, rank=2)
    return TensorType(f16, x.shape)


@kernel_op("layernorm_f16_gpu")
def _layernorm(x, g, b, *, eps):
    _f16(x, rank=2)
    _f16(g, b, rank=1)
    check(as_dim(g.shape[0]) == as_dim(x.shape[1]) and as_dim(b.shape[0]) == as_dim(x.shape[1]), "g, b must be f16[C]")
    return TensorType(f16, x.shape)


def layernorm_f16_gpu(x, g, b, eps=1e-5):
    """(x - mean) / sqrt(var + eps) * g + b over the rows of f16[R, C], f32 statistics, one rounding."""
    return _layernorm(x, g, b, eps=_float(eps, "eps"))


@kernel_op("rmsnorm_f16_gpu")
def _rmsnorm(x, g, *, eps):
    _f16(x, rank=2)
    _f16(g, rank=1)
    check(as_dim(g.shape[0]) == as_dim(x.shape[1]), "g must be f16[C]")
    return TensorType(f16, x.shape)


def rmsnorm_f16_gpu(x, g, eps=1e-6):
    """HF Qwen3RMSNorm over the rows of f16[R, C]: h = f16(x * rsqrt(mean(x^2) + eps)), y = f16(g * h)."""
    return _rmsnorm(x, g, eps=_float(eps, "eps"))


@kernel_op("rmsnorm_row_opt_f16_gpu")
def _rmsnorm_row_opt(x, g, *, eps):
    _f16(x, rank=2)
    _f16(g, rank=1)
    check(as_dim(x.shape[0]) == as_dim(1), "x must be f16[1, C] (one row)")
    check(as_dim(g.shape[0]) == as_dim(x.shape[1]), "g must be f16[C]")
    return TensorType(f16, x.shape)


def rmsnorm_row_opt_f16_gpu(x, g, eps=1e-6):
    """rmsnorm_f16_gpu on ONE row (the prefill head's pruned last row) on a 256-thread kernel (2026-12-10 S10): the same
    rounding y = f16(g * f16(x * r)) with its own sum order (within 1 f16 ulp of rmsnorm_f16_gpu, not bit-equal)."""
    return _rmsnorm_row_opt(x, g, eps=_float(eps, "eps"))


@kernel_op("rmsnorm_heads_f16_gpu")
def _rmsnorm_heads(x, g, *, eps):
    _f16(x, rank=2)
    _f16(g, rank=1)
    check(as_dim(g.shape[0]) == as_dim(128), "g must be f16[128]")
    check(_static(x.shape[1], "C") % 128 == 0, "x must be f16[R, H * 128]")
    return TensorType(f16, x.shape)


def rmsnorm_heads_f16_gpu(x, g, eps=1e-6):
    """rmsnorm_f16_gpu over each 128-wide head of f16[R, H * 128] (QK-norm)."""
    return _rmsnorm_heads(x, g, eps=_float(eps, "eps"))


@kernel_op("rope_f16_gpu")
def _rope(x, pos, *, theta):
    _f16(x, rank=2)
    _pos(pos)
    check(_static(x.shape[1], "C") % 128 == 0, "x must be f16[T, H * 128]")
    return TensorType(f16, x.shape)


def _rope_tab(x, pos, inv_freq):
    _f16(x, rank=2)
    _pos(pos)
    check(isinstance(inv_freq.type, TensorType) and inv_freq.dtype is f32 and inv_freq.rank == 1,
          "inv_freq must be f32[head_dim / 2]")
    c, h = as_dim(x.shape[1]), as_dim(inv_freq.shape[0])
    check(not (c.is_const and h.is_const) or c.value % (2 * h.value) == 0, "x must be f16[T, H * 2 * len(inv_freq)]")
    return TensorType(f16, x.shape)


@kernel_op("dequant_q4_f16_gpu")
def _dequant_q4_gpu(q, scales, biases, *, transpose):
    from .f16 import _dequant_q4

    return _dequant_q4(q, scales, biases, transpose=transpose)


def dequant_q4_f16_gpu(q, scales, biases, transpose=False):
    """dequant_q4 (ops.f16) on the GPU (the same arithmetic; transpose=True: f16[K, N])."""
    from .kokoro import _int

    return _dequant_q4_gpu(q, scales, biases, transpose=_int(int(bool(transpose)), "transpose"))


@kernel_op("dequant_q80_f16_gpu")
def _dequant_q80_gpu(q, scales, biases, *, transpose):
    from .f16 import _dequant_q80

    return _dequant_q80(q, scales, biases, transpose=transpose)


def dequant_q80_f16_gpu(q, scales, transpose=False, nohoist=False):
    """dequant_q80 (ops.f16) on the GPU (the same arithmetic; transpose=True: f16[K, N]). nohoist=True: dequantize per
    call even on constant weights (a basic graph whose f16 weights would not fit if hoisted into init)."""
    return _dequant_q80_gpu(q, scales, scales, transpose=_int(int(bool(transpose)), "transpose"), _nohoist=nohoist)


@kernel_op("dequant_q8_f16_gpu")
def _dequant_q8_gpu(q, scales, biases, *, transpose):
    from .f16 import _dequant_q8

    return _dequant_q8(q, scales, biases, transpose=transpose)


def dequant_q8_f16_gpu(q, scales, biases, transpose=False):
    """dequant_q8 (ops.f16) on the GPU (the same arithmetic: one f32 fma, rounded to f16; transpose=True: f16[K, N])."""
    from .kokoro import _int

    return _dequant_q8_gpu(q, scales, biases, transpose=_int(int(bool(transpose)), "transpose"))


@kernel_op("rope_tab_f16_gpu")
def rope_tab_f16_gpu(x, pos, inv_freq):
    """rope_tab (ops.f16) on the GPU: head_dim = 2 * len(inv_freq) (64 or 128), the table a buffer."""
    return _rope_tab(x, pos, inv_freq)


def rope_f16_gpu(x, pos, theta=1e6):
    """rotate_half RoPE per 128-wide head of x f16[T, H * 128] at positions pos[0] + i: inv_freq[j] = theta^(-2j/128),
    angle = (pos + i) * inv_freq[j] rounded to f32, cos / sin evaluated accurately."""
    return _rope(x, pos, theta=_float(theta, "theta"))


def _binary(x, y):
    _f16(x, y, rank=2)
    _same(x, y, "operand")
    return TensorType(f16, x.shape)


@kernel_op("add_f16_gpu")
def add_f16_gpu(x, y):
    """x + y over f16[R, C]."""
    return _binary(x, y)


@kernel_op("add_clamp_f16_gpu")
def _add_clamp(x, y, *, lim):
    return _binary(x, y)


def add_clamp_f16_gpu(x, y, lim=64504.0):
    """clamp(x + y, -lim, lim) over f16[R, C] (the encoder's f16 clamp)."""
    return _add_clamp(x, y, lim=_float(lim, "lim"))


@kernel_op("silu_mul_f16_gpu")
def silu_mul_f16_gpu(g, u):
    """g * sigmoid(g) * u over f16[R, C] (SwiGLU)."""
    return _binary(g, u)


# --- gathers ------------------------------------------------------------------------------------------------------


@kernel_op("embedding_dev_f16_gpu")
def embedding_dev_f16_gpu(ids, table):
    """table[ids] like embedding_f16_gpu, for ids the GPU writes (a decode step's argmax): never read on the CPU, an id
    outside [0, V) gives a zero row (phase 3 P5, pipelined decode)."""
    check(isinstance(ids.type, TensorType) and ids.dtype is i64 and ids.rank == 1, "ids must be i64[T]")
    _f16(table, rank=2)
    return TensorType(f16, [ids.shape[0], table.shape[1]])


@kernel_op("lm_head_argmax_cert_opt_f16_gpu")
def lm_head_argmax_cert_opt_f16_gpu(x, table, codes, scales, norms):
    """argmax of x[T-1] @ table^T (torch's rule: NaN max, ties -> first row) -> i64[1], equal to lm_head_last_opt +
    argmax_f32 bit for bit, through a certified 6-bit screen (phase 3 P11): codes i32[V, D*3/16] (bit patterns) (64 six-bit codes per
    12 words), scales f16[V, D/64], norms f32[V, 2] (row norm, quantization-error norm; models/qwen3_asr fold_cert)."""
    _f16(x, table, rank=2)
    V, D = table.shape
    check(as_dim(x.shape[1]) == as_dim(D), "x f16[T, D] and table f16[V, D] must share D")
    check(isinstance(codes.type, TensorType) and codes.dtype is i32 and codes.rank == 2, "codes must be i32[V, D*3/16]")
    check(isinstance(scales.type, TensorType) and scales.dtype is f16 and scales.rank == 2, "scales must be f16[V, D/64]")
    check(isinstance(norms.type, TensorType) and norms.dtype is f32 and norms.rank == 2, "norms must be f32[V, 2]")
    return TensorType(i64, [1])


@kernel_op("rmsnorm_lm_head_argmax_cert_opt_f16_gpu")
def _rmsnorm_lm_head_argmax_cert_opt(x, g, table, codes, scales, norms, *, eps):
    _f16(x, table, rank=2)
    _f16(g, rank=1)
    V, D = table.shape
    check(as_dim(x.shape[1]) == as_dim(D) and as_dim(g.shape[0]) == as_dim(D), "x f16[T, D], g f16[D], table f16[V, D]")
    check(isinstance(codes.type, TensorType) and codes.dtype is i32 and codes.rank == 2, "codes must be i32[V, D*3/16]")
    check(isinstance(scales.type, TensorType) and scales.dtype is f16 and scales.rank == 2, "scales must be f16[V, D/64]")
    check(isinstance(norms.type, TensorType) and norms.dtype is f32 and norms.rank == 2, "norms must be f32[V, 2]")
    return TensorType(i64, [1])


def rmsnorm_lm_head_argmax_cert_opt_f16_gpu(x, g, table, codes, scales, norms, eps=1e-6):
    """lm_head_argmax_cert_opt_f16_gpu(rmsnorm_f16_gpu(x[T-1:], g, eps), ...) as one op (2026-12-09, Qwen3-ASR S10: the
    decode's final norm as a dispatch of its own lost 12.7 vs 5.4 us to MLX): the screen normalizes the last row in
    every threadgroup (same rounding as rmsnorm_f16_gpu) and hands it to the rescore. D = 2048."""
    return _rmsnorm_lm_head_argmax_cert_opt(x, g, table, codes, scales, norms, eps=_float(eps, "eps"))


@kernel_op("argmax_f32_gpu")
def argmax_f32_gpu(x):
    """torch.argmax of x f32[1, N] -> i64[1] (NaN is the maximum; ties: the first index), on the GPU."""
    check(isinstance(x.type, TensorType) and x.dtype is f32 and x.rank == 2 and as_dim(x.shape[0]) == as_dim(1),
          "x must be f32[1, N]")
    return TensorType(i64, [1])


@kernel_op("embedding_f16_gpu")
def embedding_f16_gpu(ids, table):
    """table[ids] for ids i64[T], table f16[V, D] -> f16[T, D]; an id outside [0, V) is a run-time error."""
    check(isinstance(ids.type, TensorType) and ids.dtype is i64 and ids.rank == 1, "ids must be i64[T]")
    _f16(table, rank=2)
    return TensorType(f16, [ids.shape[0], table.shape[1]])


@kernel_op("scatter_audio_f16_gpu")
def _scatter_audio(x, ids, audio, *, pad_id):
    _f16(x, audio, rank=2)
    check(isinstance(ids.type, TensorType) and ids.dtype is i64 and ids.rank == 1, "ids must be i64[T]")
    check(as_dim(ids.shape[0]) == as_dim(x.shape[0]), "ids must be i64[T] for x f16[T, D]")
    check(as_dim(audio.shape[1]) == as_dim(x.shape[1]), "audio must be f16[A, D]")
    return TensorType(f16, x.shape)


def scatter_audio_f16_gpu(x, ids, audio, pad_id=151676):
    """Copy of x f16[T, D] where the j-th row whose id is pad_id (in order) becomes audio[j] (audio f16[A, D]); more
    pad ids than A is a run-time error."""
    return _scatter_audio(x, ids, audio, pad_id=_int(pad_id, "pad_id"))


# --- attention ----------------------------------------------------------------------------------------------------


def _head_dim(c, heads):
    c = _static(c, "C")
    check(heads >= 1 and c % heads == 0, "C must be divisible by heads")
    hd = c // heads
    check(hd % 32 == 0 and hd <= 128, "head_dim must be 32, 64, 96 or 128")
    return hd


@kernel_op("attention_window_f16_gpu")
def _attention_window(q, k, v, *, heads, window):
    _f16(q, k, v, rank=2)
    _same(q, k, "k")
    _same(q, v, "v")
    _head_dim(q.shape[1], heads)
    check(window >= 1, "window must be >= 1")
    return TensorType(f16, q.shape)


def attention_window_f16_gpu(q, k, v, heads=16, window=104):
    """Encoder self-attention over q, k, v f16[S, C] (heads x C / heads, scale 1/sqrt(head_dim)), non-causal within
    windows: row i attends to rows [floor(i / window) * window, min(S, (floor(i / window) + 1) * window))."""
    return _attention_window(q, k, v, heads=_int(heads, "heads"), window=_int(window, "window"))


@kernel_op("kv_write_f16_gpu", inout=[0, 1])
def kv_write_f16_gpu(kc, vc, k, v, pos):
    """kc[pos:pos+T] = k, vc[pos:pos+T] = v (caches f16[cap, D], written in place; k, v f16[T, D]); pos + T > cap
    is a run-time error."""
    _f16(kc, vc, k, v, rank=2)
    _same(kc, vc, "vc")
    _same(k, v, "v")
    check(as_dim(k.shape[1]) == as_dim(kc.shape[1]), "k must be f16[T, D] for caches f16[cap, D]")
    _pos(pos)
    return ()


@kernel_op("attention_gqa_f16_gpu", scratch=1)
def _attention_gqa(q, kc, vc, pos, *, kv_heads, q_heads):
    _f16(q, kc, vc, rank=2)
    _same(kc, vc, "vc")
    _pos(pos)
    check(kv_heads >= 1 and q_heads % kv_heads == 0, "q_heads must be a multiple of kv_heads")
    hd = _head_dim(q.shape[1], q_heads)
    check(as_dim(kc.shape[1]) == as_dim(kv_heads * hd), "caches must be f16[cap, kv_heads * head_dim]")
    # scratch: the online softmax state (m, l, acc[hd]) per (row, head) between key-chunk dispatches (2026-12-07)
    return TensorType(f16, q.shape), TensorType(f32, [q.shape[0], q_heads * (hd + 2)])


def attention_gqa_f16_gpu(q, kc, vc, pos, q_heads=16, kv_heads=8):
    """Causal GQA over the caches: query row i of q f16[T, q_heads * hd] (position pos + i) of head h attends to cache
    rows 0 .. pos + i of kv-head h // (q_heads / kv_heads) (kc, vc f16[cap, kv_heads * hd]), scale 1/sqrt(hd).
    Prefill and decode (T = 1) alike; pos + T > cap is a run-time error."""
    return _attention_gqa(q, kc, vc, pos, kv_heads=_int(kv_heads, "kv_heads"), q_heads=_int(q_heads, "q_heads"))


# --- Q5 optimized ops (kernels/gpu/f16_fused.metal; contract docs/impl-notes/qwen3-asr-f16-opt-kernels.md) ----------
# Same math as the basic composition they replace, one rounding at the output (float accumulators and epilogues).
# GEMM-like ops: M = 1 runs a bandwidth-bound GEMV, M > 1 MLX's steel GEMM (half in, float simdgroup-matrix
# accumulators) with the epilogue fused. Weights are the plain [K, N] layout (no packing).


def _res_rule(x, w, res, n):
    _f16(res, rank=2)
    check(as_dim(res.shape[0]) == as_dim(x.shape[0]) and as_dim(res.shape[1]) == as_dim(n), "res must be f16[M, N]")


@kernel_op("gemm_opt_f16_gpu")
def gemm_opt_f16_gpu(x, w):
    """x f16[M, K] @ w f16[K, N] -> f16[M, N]."""
    return _gemm_rule(x, w)


@kernel_op("gemm_bias_opt_f16_gpu")
def gemm_bias_opt_f16_gpu(x, w, b):
    """x @ w + b (b f16[N])."""
    return _gemm_rule(x, w, b)


@kernel_op("gemm_bias_gelu_opt_f16_gpu")
def gemm_bias_gelu_opt_f16_gpu(x, w, b):
    """gelu_erf(x @ w + b) (encoder fc1, projector 1)."""
    return _gemm_rule(x, w, b)


def _ln_gemm_rule(x, g, b, w, bias):
    _f16(g, b, rank=1)
    t = _gemm_rule(x, w, bias)
    check(as_dim(g.shape[0]) == as_dim(x.shape[1]) and as_dim(b.shape[0]) == as_dim(x.shape[1]), "g, b must be f16[K]")
    return t, TensorType(f16, list(x.shape))


@kernel_op("layernorm_gemm_bias_opt_f16_gpu", scratch=1)
def _layernorm_gemm_bias_opt(x, g, b, w, bias, *, eps):
    return _ln_gemm_rule(x, g, b, w, bias)


def layernorm_gemm_bias_opt_f16_gpu(x, g, b, w, bias, eps=1e-5):
    """layernorm(x, g, b) @ w + bias in one op: the LayerNorm is applied while the GEMM loads its A tiles (one dispatch;
    the normalized rows are rounded to f16 like layernorm_f16_gpu's output). Fallback (GEMV, tensor-op or split-K GEMMs,
    f16.ln_gemm_fused = 0): the LayerNorm into the scratch f16[M, K], then the GEMM."""
    return _layernorm_gemm_bias_opt(x, g, b, w, bias, eps=_float(eps, "eps"))


@kernel_op("layernorm_gemm_bias_gelu_opt_f16_gpu", scratch=1)
def _layernorm_gemm_bias_gelu_opt(x, g, b, w, bias, *, eps):
    return _ln_gemm_rule(x, g, b, w, bias)


def layernorm_gemm_bias_gelu_opt_f16_gpu(x, g, b, w, bias, eps=1e-5):
    """gelu_erf(layernorm(x, g, b) @ w + bias), as layernorm_gemm_bias_opt_f16_gpu (encoder ln2 -> fc1)."""
    return _layernorm_gemm_bias_gelu_opt(x, g, b, w, bias, eps=_float(eps, "eps"))


@kernel_op("gemm_add_opt_f16_gpu")
def gemm_add_opt_f16_gpu(x, w, res):
    """res + x @ w (res f16[M, N]; LM o_proj / down_proj + residual)."""
    t = _gemm_rule(x, w)
    _res_rule(x, w, res, w.shape[1])
    return t


@kernel_op("gemm_bias_add_opt_f16_gpu")
def gemm_bias_add_opt_f16_gpu(x, w, b, res):
    """res + (x @ w + b) (encoder out_proj + residual)."""
    t = _gemm_rule(x, w, b)
    _res_rule(x, w, res, w.shape[1])
    return t


@kernel_op("gemm_bias_add_clamp_opt_f16_gpu")
def _gemm_bias_add_clamp_opt(x, w, b, res, *, lim):
    t = _gemm_rule(x, w, b)
    _res_rule(x, w, res, w.shape[1])
    return t


def gemm_bias_add_clamp_opt_f16_gpu(x, w, b, res, lim=64504.0):
    """clamp(res + (x @ w + b), -lim, lim) (encoder fc2 + residual + the f16 clamp)."""
    return _gemm_bias_add_clamp_opt(x, w, b, res, lim=_float(lim, "lim"))


def _rms_gemm_rule(x, g, w, swiglu):
    _f16(g, rank=1)
    _gemm_rule(x, w)
    check(g.shape[0] == x.shape[1], "g must be f16[K]")
    n = w.shape[1]
    if swiglu:
        n2 = _static(n, "2N")
        check(n2 % 2 == 0, "w must be f16[K, 2N] ([gate | up])")
        n = n2 // 2
    return TensorType(f16, [x.shape[0], n]), TensorType(f16, list(x.shape))


@kernel_op("rmsnorm_gemm_opt_f16_gpu")
def _rmsnorm_gemm_opt(x, g, w, *, eps):
    return _rms_gemm_rule(x, g, w, False)


def rmsnorm_gemm_opt_f16_gpu(x, g, w, eps=1e-6):
    """rmsnorm_f16_gpu(x, g) @ w -> (y f16[M, N], ws f16[M, K]). M = 1 (decode): one fused dispatch, ws not written;
    else ws holds the normalized rows. ws is a workspace: use y only."""
    return _rmsnorm_gemm_opt(x, g, w, eps=_float(eps, "eps"))


@kernel_op("rmsnorm_gemm_swiglu_opt_f16_gpu")
def _rmsnorm_gemm_swiglu_opt(x, g, w, *, eps):
    return _rms_gemm_rule(x, g, w, True)


def rmsnorm_gemm_swiglu_opt_f16_gpu(x, g, w, eps=1e-6):
    """gemm_swiglu_opt_f16_gpu(rmsnorm_f16_gpu(x, g), w) -> (y f16[M, N], ws f16[M, K] workspace)."""
    return _rmsnorm_gemm_swiglu_opt(x, g, w, eps=_float(eps, "eps"))


@kernel_op("gemm_swiglu_opt_f16_gpu")
def gemm_swiglu_opt_f16_gpu(x, w):
    """y = x f16[M, K] @ w f16[K, 2N] (w = [gate | up]); silu(y[:, :N]) * y[:, N:] -> f16[M, N]."""
    _gemm_rule(x, w)
    n2 = _static(w.shape[1], "2N")
    check(n2 % 2 == 0, "w must be f16[K, 2N] ([gate | up])")
    return TensorType(f16, [x.shape[0], n2 // 2])


# --- [N, K] weights (HF Linear's own layout: each output column's K values contiguous) -----------------------------
# Same math as the [K, N] ops above; M = 1 streams contiguous weight rows (decode GEMVs ~5-15 % faster, M2 Max),
# M > 1 runs the same GEMMs with B transposed. docs/kernels/gemm.md "[N, K] weights".


def _nk_rule(x, w):
    _f16(x, w, rank=2)
    check(as_dim(w.shape[1]) == as_dim(x.shape[1]), "w must be f16[N, K] for x f16[M, K]")
    return w.shape[0]


@kernel_op("gemm_add_nk_opt_f16_gpu")
def gemm_add_nk_opt_f16_gpu(x, w, res):
    """res + x f16[M, K] @ w^T for w f16[N, K] -> f16[M, N] (LM o_proj / down_proj + residual)."""
    n = _nk_rule(x, w)
    _res_rule(x, w, res, n)
    return TensorType(f16, [x.shape[0], n])


def _bias_nk_rule(x, w, b):
    n = _nk_rule(x, w)
    _f16(b, rank=1)
    check(as_dim(b.shape[0]) == as_dim(n), "bias must be f16[N]")
    return n


@kernel_op("gemm_bias_nk_opt_f16_gpu")
def gemm_bias_nk_opt_f16_gpu(x, w, b):
    """x f16[M, K] @ w^T + b for w f16[N, K] (encoder projector 2; 2026-12-11: [N, K] = the transposed-B matmul, 5-15 %
    faster than [K, N] on the A20 at the encoder's big M)."""
    return TensorType(f16, [x.shape[0], _bias_nk_rule(x, w, b)])


@kernel_op("gemm_bias_add_nk_opt_f16_gpu")
def gemm_bias_add_nk_opt_f16_gpu(x, w, b, res):
    """res + (x @ w^T + b), w f16[N, K] (encoder out_proj + residual)."""
    n = _bias_nk_rule(x, w, b)
    _res_rule(x, w, res, n)
    return TensorType(f16, [x.shape[0], n])


@kernel_op("gemm_bias_add_clamp_nk_opt_f16_gpu")
def _gemm_bias_add_clamp_nk_opt(x, w, b, res, *, lim):
    n = _bias_nk_rule(x, w, b)
    _res_rule(x, w, res, n)
    return TensorType(f16, [x.shape[0], n])


def gemm_bias_add_clamp_nk_opt_f16_gpu(x, w, b, res, lim=64504.0):
    """clamp(res + (x @ w^T + b), -lim, lim), w f16[N, K] (encoder fc2 + residual + the f16 clamp)."""
    return _gemm_bias_add_clamp_nk_opt(x, w, b, res, lim=_float(lim, "lim"))


def _ln_gemm_nk_rule(x, g, b, w, bias):
    _f16(g, b, rank=1)
    n = _bias_nk_rule(x, w, bias)
    check(as_dim(g.shape[0]) == as_dim(x.shape[1]) and as_dim(b.shape[0]) == as_dim(x.shape[1]), "g, b must be f16[K]")
    return TensorType(f16, [x.shape[0], n]), TensorType(f16, list(x.shape))


@kernel_op("layernorm_gemm_bias_nk_opt_f16_gpu", scratch=1)
def _layernorm_gemm_bias_nk_opt(x, g, b, w, bias, *, eps):
    return _ln_gemm_nk_rule(x, g, b, w, bias)


def layernorm_gemm_bias_nk_opt_f16_gpu(x, g, b, w, bias, eps=1e-5):
    """layernorm(x, g, b) @ w^T + bias, w f16[N, K]: the LayerNorm into the scratch, then the transposed-B GEMM."""
    return _layernorm_gemm_bias_nk_opt(x, g, b, w, bias, eps=_float(eps, "eps"))


@kernel_op("layernorm_gemm_bias_gelu_nk_opt_f16_gpu", scratch=1)
def _layernorm_gemm_bias_gelu_nk_opt(x, g, b, w, bias, *, eps):
    return _ln_gemm_nk_rule(x, g, b, w, bias)


def layernorm_gemm_bias_gelu_nk_opt_f16_gpu(x, g, b, w, bias, eps=1e-5):
    """gelu_erf(layernorm(x, g, b) @ w^T + bias), w f16[N, K] (encoder ln2 -> fc1, ln_post -> projector 1)."""
    return _layernorm_gemm_bias_gelu_nk_opt(x, g, b, w, bias, eps=_float(eps, "eps"))


def _rms_gemm_nk_rule(x, g, w, swiglu):
    _f16(g, rank=1)
    n = _nk_rule(x, w)
    check(g.shape[0] == x.shape[1], "g must be f16[K]")
    if swiglu:
        n2 = _static(n, "2N")
        check(n2 % 2 == 0, "w must be f16[2N, K] ([gate ; up])")
        n = n2 // 2
    return TensorType(f16, [x.shape[0], n]), TensorType(f16, list(x.shape))


@kernel_op("rmsnorm_gemm_nk_opt_f16_gpu", scratch=1)
def _rmsnorm_gemm_nk_opt(x, g, w, *, eps):
    return _rms_gemm_nk_rule(x, g, w, False)


def rmsnorm_gemm_nk_opt_f16_gpu(x, g, w, eps=1e-6):
    """rmsnorm_gemm_opt_f16_gpu with w f16[N, K] -> y f16[M, N] (the normalized rows' workspace f16[M, K] is a scratch
    buffer: planned by the compiler, not returned)."""
    return _rmsnorm_gemm_nk_opt(x, g, w, eps=_float(eps, "eps"))


@kernel_op("rmsnorm_gemm_swiglu_nk_opt_f16_gpu", scratch=1)
def _rmsnorm_gemm_swiglu_nk_opt(x, g, w, *, eps):
    return _rms_gemm_nk_rule(x, g, w, True)


def rmsnorm_gemm_swiglu_nk_opt_f16_gpu(x, g, w, eps=1e-6):
    """rmsnorm_gemm_swiglu_opt_f16_gpu with w = [gate ; up] f16[2N, K] -> y f16[M, N] (workspace: scratch)."""
    return _rmsnorm_gemm_swiglu_nk_opt(x, g, w, eps=_float(eps, "eps"))


# --- 8-bit weights (MLX affine int8, group 64; docs/impl-notes/llama3-q8-port-plan.md) ------------------------------
# The [N, K] ops above with the weight as q u8[N, K] + scales / biases f16[N, K / 64] (w = s * q + b). M = 1: the
# K-split int8 GEMV (float s * sum(x q) + b * sum(x), no weight rounding); M > 1: the weight dequantized to f16 (one
# rounding) in the op's scratch f16[N, K] + the steel GEMM.


def _q8_rule(x, q, sc, bi):
    from ..dtypes import u8

    _f16(x, rank=2)
    check(isinstance(q.type, TensorType) and q.dtype is u8 and q.rank == 2, "q must be u8[N, K]")
    _f16(sc, bi, rank=2)
    k = _static(x.shape[1], "K")
    check(k % 64 == 0, "K must be a multiple of 64")
    check(as_dim(q.shape[1]) == as_dim(x.shape[1]), "q must be u8[N, K] for x f16[M, K]")
    for t in (sc, bi):
        check(_static(t.shape[1], "K / 64") * 64 == k and as_dim(t.shape[0]) == as_dim(q.shape[0]),
              "scales / biases must be f16[N, K / 64]")
    return q.shape[0], k


@kernel_op("gemm_add_q8_opt_f16_gpu", scratch=1)
def _gemm_add_q8_opt(x, q, sc, bi, res):
    n, k = _q8_rule(x, q, sc, bi)
    _res_rule(x, None, res, n)
    return TensorType(f16, [x.shape[0], n]), TensorType(f16, [n, k])


def gemm_add_q8_opt_f16_gpu(x, q, scales, biases, res):
    """res + x f16[M, K] @ w^T for the 8-bit w (q u8[N, K], scales / biases f16[N, K / 64]) -> f16[M, N]."""
    return _gemm_add_q8_opt(x, q, scales, biases, res)


def _rms_gemm_q8_rule(x, g, q, sc, bi, swiglu):
    _f16(g, rank=1)
    nw, k = _q8_rule(x, q, sc, bi)
    check(g.shape[0] == x.shape[1], "g must be f16[K]")
    n = nw
    if swiglu:
        n2 = _static(nw, "2N")
        check(n2 % 2 == 0, "q must be u8[2N, K] ([gate ; up])")
        n = n2 // 2
    return TensorType(f16, [x.shape[0], n]), TensorType(f16, list(x.shape)), TensorType(f16, [nw, k])


@kernel_op("rmsnorm_gemm_q8_opt_f16_gpu", scratch=2)
def _rmsnorm_gemm_q8_opt(x, g, q, sc, bi, *, eps):
    return _rms_gemm_q8_rule(x, g, q, sc, bi, False)


def rmsnorm_gemm_q8_opt_f16_gpu(x, g, q, scales, biases, eps=1e-6):
    """rmsnorm_gemm_nk_opt with the 8-bit weight -> f16[M, N] (scratch: the normalized rows, the dequantized weight)."""
    return _rmsnorm_gemm_q8_opt(x, g, q, scales, biases, eps=_float(eps, "eps"))


@kernel_op("rmsnorm_gemm_swiglu_q8_opt_f16_gpu", scratch=2)
def _rmsnorm_gemm_swiglu_q8_opt(x, g, q, sc, bi, *, eps):
    return _rms_gemm_q8_rule(x, g, q, sc, bi, True)


def rmsnorm_gemm_swiglu_q8_opt_f16_gpu(x, g, q, scales, biases, eps=1e-6):
    """rmsnorm_gemm_swiglu_nk_opt with the 8-bit w = [gate ; up] (q u8[2N, K]) -> f16[M, N]."""
    return _rmsnorm_gemm_swiglu_q8_opt(x, g, q, scales, biases, eps=_float(eps, "eps"))


@kernel_op("embedding_q8_opt_f16_gpu")
def embedding_q8_opt_f16_gpu(ids, q, scales, biases):
    """The 8-bit table's rows: s * q + b of rows ids (i64[T], read on the GPU) -> f16[T, D] (q u8[V, D], scales /
    biases f16[V, D / 64]). An id outside [0, V) reads row 0 (as embedding_dev)."""
    from ..dtypes import u8

    check(isinstance(ids.type, TensorType) and ids.dtype is i64 and ids.rank == 1, "ids must be i64[T]")
    check(isinstance(q.type, TensorType) and q.dtype is u8 and q.rank == 2, "q must be u8[V, D]")
    _f16(scales, biases, rank=2)
    return TensorType(f16, [ids.shape[0], q.shape[1]])


@kernel_op("lm_head_last_q8_opt_f16_gpu")
def lm_head_last_q8_opt_f16_gpu(x, q, scales, biases):
    """x[T-1] @ w^T in f32 for x f16[T, D] and the 8-bit head (q u8[V, D], scales / biases f16[V, D / 64]) ->
    f32[1, V] (the K-split int8 GEMV, f32 output)."""
    v, _ = _q8_rule(x, q, scales, biases)
    return TensorType(f32, [1, v])


@kernel_op("lm_head_argmax_cert_q8_opt_f16_gpu")
def lm_head_argmax_cert_q8_opt_f16_gpu(x, q, scales, biases, codes, cscales, norms):
    """argmax of x[T-1] @ w^T for the 8-bit head (q u8[V, D], scales / biases f16[V, D / 64]) -> i64[1], equal to
    lm_head_last_q8_opt + argmax_f32 bit for bit, through the certified 6-bit screen (B12; the f16 op's tables built
    from the exactly dequantized head: codes i32[V, D*3/16], cscales f16[V, D/64], norms f32[V, 2])."""
    v, _ = _q8_rule(x, q, scales, biases)
    check(isinstance(codes.type, TensorType) and codes.dtype is i32 and codes.rank == 2, "codes must be i32[V, D*3/16]")
    check(isinstance(cscales.type, TensorType) and cscales.dtype is f16 and cscales.rank == 2, "cscales must be f16[V, D/64]")
    check(isinstance(norms.type, TensorType) and norms.dtype is f32 and norms.rank == 2, "norms must be f32[V, 2]")
    return TensorType(i64, [1])


# --- Q8_0 weights (llama.cpp GGUF, blocks of 32: w = d * q, no bias; docs/impl-notes/llama3-gguf-port-plan.md) --------
# The 8-bit ops with q i8[N, K] (signed) and one f16 scale per 32 values (scales f16[N, K / 32]); the host code of the
# q8 ops with bits 80 (lk_q80_* kernels). The kernel ops take the scales in the biases slot too (no bias exists; the
# kernels never read it), so the public functions take (x, q, scales, ...). M = 1: float d * sum(x q) per block; M > 1:
# x @ f16(w)^T (w = f16(d q), one rounding).


def _q80_rule(x, q, sc, bi):
    from ..dtypes import i8

    _f16(x, rank=2)
    check(isinstance(q.type, TensorType) and q.dtype is i8 and q.rank == 2, "q must be i8[N, K]")
    _f16(sc, bi, rank=2)
    k = _static(x.shape[1], "K")
    check(k % 64 == 0, "K must be a multiple of 64")
    check(as_dim(q.shape[1]) == as_dim(x.shape[1]), "q must be i8[N, K] for x f16[M, K]")
    check(_static(sc.shape[1], "K / 32") * 32 == k and as_dim(sc.shape[0]) == as_dim(q.shape[0]),
          "scales must be f16[N, K / 32]")
    return q.shape[0], k


@kernel_op("gemm_add_q80_opt_f16_gpu", scratch=1)
def _gemm_add_q80_opt(x, q, sc, bi, res):
    n, k = _q80_rule(x, q, sc, bi)
    _res_rule(x, None, res, n)
    return TensorType(f16, [x.shape[0], n]), TensorType(f16, [n, k])


def gemm_add_q80_opt_f16_gpu(x, q, scales, res):
    """res + x f16[M, K] @ w^T for the Q8_0 w (q i8[N, K], scales f16[N, K / 32]) -> f16[M, N]."""
    return _gemm_add_q80_opt(x, q, scales, scales, res)


@kernel_op("gemm_q80_opt_f16_gpu", scratch=1)
def _gemm_q80_opt(x, q, sc, bi):
    n, k = _q80_rule(x, q, sc, bi)
    return TensorType(f16, [x.shape[0], n]), TensorType(f16, [n, k])


def gemm_q80_opt_f16_gpu(x, q, scales):
    """x f16[M, K] @ w^T for the Q8_0 w (q i8[N, K], scales f16[N, K / 32]) -> f16[M, N] (no residual)."""
    return _gemm_q80_opt(x, q, scales, scales)


@kernel_op("gemm_relu2c_q80_opt_f16_gpu", scratch=1)
def _gemm_relu2c_q80_opt(x, q, sc, bi):
    n, k = _q80_rule(x, q, sc, bi)
    return TensorType(f16, [x.shape[0], n]), TensorType(f16, [n, k])


def gemm_relu2c_q80_opt_f16_gpu(x, q, scales):
    """The clamped squared ReLU relu(16 tanh(y / 16))^2 of the f16 GEMM output y = gemm_q80_opt_f16_gpu(x, q, scales)
    in one op (tanh through one exp; fused into the split-K reduce / the aligned tile epilogue)."""
    return _gemm_relu2c_q80_opt(x, q, scales, scales)


def _rms_gemm_q80_rule(x, g, q, sc, bi, swiglu):
    _f16(g, rank=1)
    nw, k = _q80_rule(x, q, sc, bi)
    check(g.shape[0] == x.shape[1], "g must be f16[K]")
    n = nw
    if swiglu:
        n2 = _static(nw, "2N")
        check(n2 % 2 == 0, "q must be i8[2N, K] ([gate ; up])")
        n = n2 // 2
    return TensorType(f16, [x.shape[0], n]), TensorType(f16, list(x.shape)), TensorType(f16, [nw, k])


@kernel_op("rmsnorm_gemm_q80_opt_f16_gpu", scratch=2)
def _rmsnorm_gemm_q80_opt(x, g, q, sc, bi, *, eps):
    return _rms_gemm_q80_rule(x, g, q, sc, bi, False)


def rmsnorm_gemm_q80_opt_f16_gpu(x, g, q, scales, eps=1e-6):
    """rmsnorm_gemm_nk_opt with the Q8_0 weight -> f16[M, N]."""
    return _rmsnorm_gemm_q80_opt(x, g, q, scales, scales, eps=_float(eps, "eps"))


@kernel_op("rmsnorm_gemm_swiglu_q80_opt_f16_gpu", scratch=2)
def _rmsnorm_gemm_swiglu_q80_opt(x, g, q, sc, bi, *, eps):
    return _rms_gemm_q80_rule(x, g, q, sc, bi, True)


def rmsnorm_gemm_swiglu_q80_opt_f16_gpu(x, g, q, scales, eps=1e-6):
    """rmsnorm_gemm_swiglu_nk_opt with the Q8_0 w = [gate ; up] (q i8[2N, K]) -> f16[M, N]."""
    return _rmsnorm_gemm_swiglu_q80_opt(x, g, q, scales, scales, eps=_float(eps, "eps"))


@kernel_op("embedding_q80_opt_f16_gpu")
def _embedding_q80_opt(ids, q, scales, biases):
    from ..dtypes import i8

    check(isinstance(ids.type, TensorType) and ids.dtype is i64 and ids.rank == 1, "ids must be i64[T]")
    check(isinstance(q.type, TensorType) and q.dtype is i8 and q.rank == 2, "q must be i8[V, D]")
    _f16(scales, biases, rank=2)
    return TensorType(f16, [ids.shape[0], q.shape[1]])


def embedding_q80_opt_f16_gpu(ids, q, scales):
    """The Q8_0 table's rows: f16(d * q) of rows ids (i64[T], read on the GPU) -> f16[T, D] (q i8[V, D], scales
    f16[V, D / 32]). An id outside [0, V) reads row 0 (as embedding_dev)."""
    return _embedding_q80_opt(ids, q, scales, scales)


@kernel_op("lm_head_last_q80_opt_f16_gpu")
def _lm_head_last_q80_opt(x, q, scales, biases):
    v, _ = _q80_rule(x, q, scales, biases)
    return TensorType(f32, [1, v])


def lm_head_last_q80_opt_f16_gpu(x, q, scales):
    """x[T-1] @ w^T in f32 for x f16[T, D] and the Q8_0 head (q i8[V, D], scales f16[V, D / 32]) -> f32[1, V]."""
    return _lm_head_last_q80_opt(x, q, scales, scales)


# --- MX weights (MLX mxfp8 / mxfp4, the MX ports G / H; docs/impl-notes/llama3-mx-port-plan.md) ------------------
# The q8 ops with bits 88 / 84 (lk_mx8_* / lk_mx4_*): q u8[N, K] (E4M3) / u8[N, K / 2] (E2M1), scales u8[N, K / 32]
# (E8M0), no bias (the scales ride in the biases slot, never read). M = 1: float sum per group times the exact power
# of two; M > 1: x @ f16(w)^T (w exact in f32, rounded once).


def _mx_rule(bits, x, q, sc, bi):
    from ..dtypes import u8

    _f16(x, rank=2)
    for t, name in ((q, "q"), (sc, "scales"), (bi, "biases")):
        check(isinstance(t.type, TensorType) and t.dtype is u8 and t.rank == 2, f"{name} must be u8[N, ...]")
    k = _static(x.shape[1], "K")
    check(k % 64 == 0, "K must be a multiple of 64")
    per = 1 if bits == 8 else 2
    check(_static(q.shape[1], "K") * per == k, f"q must be u8[N, K{'' if bits == 8 else ' / 2'}] for x f16[M, K]")
    check(_static(sc.shape[1], "K / 32") * 32 == k and as_dim(sc.shape[0]) == as_dim(q.shape[0]),
          "scales must be u8[N, K / 32]")
    return q.shape[0], k


def _make_mx_ops(tag, bits):
    @kernel_op(f"gemm_add_{tag}_opt_f16_gpu", scratch=1)
    def _gemm_add(x, q, sc, bi, res):
        n, k = _mx_rule(bits, x, q, sc, bi)
        _res_rule(x, None, res, n)
        return TensorType(f16, [x.shape[0], n]), TensorType(f16, [n, k])

    def _rms(swiglu):
        @kernel_op(f"rmsnorm_gemm{'_swiglu' if swiglu else ''}_{tag}_opt_f16_gpu", scratch=2)
        def op(x, g, q, sc, bi, *, eps):
            _f16(g, rank=1)
            nw, k = _mx_rule(bits, x, q, sc, bi)
            check(g.shape[0] == x.shape[1], "g must be f16[K]")
            n = nw
            if swiglu:
                n2 = _static(nw, "2N")
                check(n2 % 2 == 0, "q must have 2N rows ([gate ; up])")
                n = n2 // 2
            return TensorType(f16, [x.shape[0], n]), TensorType(f16, list(x.shape)), TensorType(f16, [nw, k])
        return op

    @kernel_op(f"embedding_{tag}_opt_f16_gpu")
    def _emb(ids, q, sc, bi):
        check(isinstance(ids.type, TensorType) and ids.dtype is i64 and ids.rank == 1, "ids must be i64[T]")
        return TensorType(f16, [ids.shape[0], _static(sc.shape[1], "D / 32") * 32])

    @kernel_op(f"lm_head_last_{tag}_opt_f16_gpu")
    def _head(x, q, sc, bi):
        v, _ = _mx_rule(bits, x, q, sc, bi)
        return TensorType(f32, [1, v])

    @kernel_op(f"dequant_{tag}_f16_gpu")
    def _deq(q, sc, bi, *, transpose):
        from .f16 import _dequant_mx
        return _dequant_mx(bits, q, sc, bi, transpose=transpose)
    return _gemm_add, _rms(False), _rms(True), _emb, _head, _deq


_MX = {"mx8": _make_mx_ops("mx8", 8), "mx4": _make_mx_ops("mx4", 4)}


def gemm_add_mx8_opt_f16_gpu(x, q, scales, res):
    """res + x f16[M, K] @ w^T for the mxfp8 w (q u8[N, K], scales u8[N, K / 32]) -> f16[M, N]."""
    return _MX["mx8"][0](x, q, scales, scales, res)


def gemm_add_mx4_opt_f16_gpu(x, q, scales, res):
    """res + x @ w^T for the mxfp4 w (q u8[N, K / 2], scales u8[N, K / 32])."""
    return _MX["mx4"][0](x, q, scales, scales, res)


def rmsnorm_gemm_mx8_opt_f16_gpu(x, g, q, scales, eps=1e-6):
    return _MX["mx8"][1](x, g, q, scales, scales, eps=_float(eps, "eps"))


def rmsnorm_gemm_mx4_opt_f16_gpu(x, g, q, scales, eps=1e-6):
    return _MX["mx4"][1](x, g, q, scales, scales, eps=_float(eps, "eps"))


def rmsnorm_gemm_swiglu_mx8_opt_f16_gpu(x, g, q, scales, eps=1e-6):
    """w = [gate ; up] (2N rows)."""
    return _MX["mx8"][2](x, g, q, scales, scales, eps=_float(eps, "eps"))


def rmsnorm_gemm_swiglu_mx4_opt_f16_gpu(x, g, q, scales, eps=1e-6):
    return _MX["mx4"][2](x, g, q, scales, scales, eps=_float(eps, "eps"))


def embedding_mx8_opt_f16_gpu(ids, q, scales):
    """Rows ids (i64[T], read on the GPU) of the mxfp8 table as f16(w) -> f16[T, D]; an id outside [0, V) reads row 0."""
    return _MX["mx8"][3](ids, q, scales, scales)


def embedding_mx4_opt_f16_gpu(ids, q, scales):
    return _MX["mx4"][3](ids, q, scales, scales)


def lm_head_last_mx8_opt_f16_gpu(x, q, scales):
    """x[T-1] @ w^T in f32 for the mxfp8 head -> f32[1, V]."""
    return _MX["mx8"][4](x, q, scales, scales)


def lm_head_last_mx4_opt_f16_gpu(x, q, scales):
    return _MX["mx4"][4](x, q, scales, scales)


def dequant_mx8_f16_gpu(q, scales, transpose=False):
    """dequant_mx8 (ops.f16) on the GPU (the same values; transpose=True: f16[K, N])."""
    return _MX["mx8"][5](q, scales, scales, transpose=_int(int(bool(transpose)), "transpose"))


def dequant_mx4_f16_gpu(q, scales, transpose=False):
    return _MX["mx4"][5](q, scales, scales, transpose=_int(int(bool(transpose)), "transpose"))


@kernel_op("lm_head_argmax_cert_q80_opt_f16_gpu")
def _lm_head_argmax_cert_q80_opt(x, q, scales, biases, codes, cscales, norms):
    v, _ = _q80_rule(x, q, scales, biases)
    check(isinstance(codes.type, TensorType) and codes.dtype is i32 and codes.rank == 2, "codes must be i32[V, D*3/16]")
    check(isinstance(cscales.type, TensorType) and cscales.dtype is f16 and cscales.rank == 2, "cscales must be f16[V, D/64]")
    check(isinstance(norms.type, TensorType) and norms.dtype is f32 and norms.rank == 2, "norms must be f32[V, 2]")
    return TensorType(i64, [1])


def lm_head_argmax_cert_q80_opt_f16_gpu(x, q, scales, codes, cscales, norms):
    """argmax of x[T-1] @ w^T for the Q8_0 head -> i64[1], equal to lm_head_last_q80_opt + argmax_f32 bit for bit,
    through the certified 6-bit screen (tables from the exactly dequantized head: model.cert_tables_q8)."""
    return _lm_head_argmax_cert_q80_opt(x, q, scales, scales, codes, cscales, norms)


# --- Q4_K / Q6_K weights (llama.cpp K-quants, the GGUF Q4_K_M port; docs/impl-notes/llama3-gguf-port-plan.md F) ------
# The planar repacks of models/llama3/gguf.py: q u8[N, K / 2] pair-order nibbles for both; Q4_K: meta u8[N, K / 256 * 20]
# (20 bytes per 256 values: f16 d, f16 dmin, (u8 sc, u8 m) x 8 unpacked); Q6_K: h u8[N, K / 4] (high 2 bits) and
# meta u8[N, K / 256 * 20] (i8 sc[16], f16 d, pad). The q8 host code with bits 41 / 61 (lk_q4k_* / lk_q6k_*): M = 1 the
# K-split GEMV with exact f32 per-sub-block scales; M > 1 x @ f16(w)^T (w rounded once from its exact f32 value).


def _qk_rule(fmt, x, q, a, b):
    from ..dtypes import u8

    _f16(x, rank=2)
    k = _static(x.shape[1], "K")
    check(k % 256 == 0, "K must be a multiple of 256")
    for t, name in ((q, "q"), (a, "a"), (b, "b")):
        check(isinstance(t.type, TensorType) and t.dtype is u8 and t.rank == 2, f"{name} must be u8[N, ...]")
        check(as_dim(t.shape[0]) == as_dim(q.shape[0]), f"{name} must have N rows")
    if fmt == "q6h":  # the certified Q6_K head layout: t5 u8[N, K * 5 / 8], r bits u8[N, K / 8], meta
        check(_static(q.shape[1], "K * 5 / 8") * 8 == k * 5, "t5 must be u8[N, K * 5 / 8]")
        check(_static(a.shape[1], "K / 8") * 8 == k, "r bits must be u8[N, K / 8]")
        check(_static(b.shape[1], "K / 256 * 20") * 256 == k * 20, "meta must be u8[N, K / 256 * 20]")
        return q.shape[0], k
    check(_static(q.shape[1], "K / 2") * 2 == k, "q must be u8[N, K / 2]")
    if fmt == "q5k":  # Q5_K (the Qwen3.8 port): 5th bits u8[N, K / 8] (value 8j + t at bit t of byte j), Q4_K-style meta
        check(_static(a.shape[1], "K / 8") * 8 == k, "h must be u8[N, K / 8]")
        check(_static(b.shape[1], "K / 256 * 20") * 256 == k * 20, "meta must be u8[N, K / 256 * 20]")
    elif fmt == "q4k":
        check(_static(a.shape[1], "K / 256 * 20") * 256 == k * 20, "meta must be u8[N, K / 256 * 20]")
    else:
        check(_static(a.shape[1], "K / 4") * 4 == k, "h must be u8[N, K / 4]")
        check(_static(b.shape[1], "K / 256 * 20") * 256 == k * 20, "meta must be u8[N, K / 256 * 20]")
    return q.shape[0], k


def _qk_args(fmt, w):  # (q, meta) -> (q, meta, meta); (q, h, meta) as is
    return (w[0], w[1], w[1]) if fmt == "q4k" else tuple(w)


def _qk_k(fmt, q):  # K from the q plane's width
    return _static(q.shape[1], "K * 5 / 8") // 5 * 8 if fmt == "q6h" else _static(q.shape[1], "D / 2") * 2


def _make_qk_ops(fmt, emb_head=True):
    # q6h (the certified Q6_K head layout) is only ever a head / tied embedding: no GEMM / rmsnorm-GEMM kernels exist
    # for it, so those Python ops are not defined (test_registry: every Python op has a C++ kernel)
    full = fmt != "q6h"

    def _gemm_add_def():
        @kernel_op(f"gemm_add_{fmt}_opt_f16_gpu", scratch=1)
        def _gemm_add(x, q, a, b, res):
            n, k = _qk_rule(fmt, x, q, a, b)
            _res_rule(x, None, res, n)
            return TensorType(f16, [x.shape[0], n]), TensorType(f16, [n, k])
        return _gemm_add
    _gemm_add = _gemm_add_def() if full else None

    def _rms(swiglu):
        @kernel_op(f"rmsnorm_gemm{'_swiglu' if swiglu else ''}_{fmt}_opt_f16_gpu", scratch=2)
        def op(x, g, q, a, b, *, eps):
            _f16(g, rank=1)
            nw, k = _qk_rule(fmt, x, q, a, b)
            check(g.shape[0] == x.shape[1], "g must be f16[K]")
            n = nw
            if swiglu:
                n2 = _static(nw, "2N")
                check(n2 % 2 == 0, "q must have 2N rows ([gate ; up])")
                n = n2 // 2
            return TensorType(f16, [x.shape[0], n]), TensorType(f16, list(x.shape)), TensorType(f16, [nw, k])
        return op

    def _emb(ids, q, a, b):
        check(isinstance(ids.type, TensorType) and ids.dtype is i64 and ids.rank == 1, "ids must be i64[T]")
        return TensorType(f16, [ids.shape[0], _qk_k(fmt, q)])

    def _head(x, q, a, b):
        v, _ = _qk_rule(fmt, x, q, a, b)
        return TensorType(f32, [1, v])
    if emb_head:  # q5k: no embedding / head kernels (its model's are Q4_K / Q6_K)
        _emb = kernel_op(f"embedding_{fmt}_opt_f16_gpu")(_emb)
        _head = kernel_op(f"lm_head_last_{fmt}_opt_f16_gpu")(_head)
    else:
        _emb = _head = None

    if emb_head:
        @kernel_op(f"dequant_{fmt}_f16_gpu")
        def _deq(q, a, b, *, transpose):
            n, kk = q.shape[0], _qk_k(fmt, q)
            return TensorType(f16, [kk, n] if transpose else [n, kk])
    else:  # q5k: dequant_q5k_f16_gpu is the Qwen3.8 basic op (its own plane order, below)
        _deq = None
    return _gemm_add, (_rms(False) if full else None), (_rms(True) if full else None), _emb, _head, _deq


_QK = {f: _make_qk_ops(f) for f in ("q4k", "q6k", "q6h")}  # q6h: only embedding / lm_head_last / dequant exist
_QK["q5k"] = _make_qk_ops("q5k", emb_head=False)  # Q5_K (bits 51): gemm_add / rmsnorm_gemm / rmsnorm_gemm_swiglu


def _gemm_qk_nores(fmt):
    @kernel_op(f"gemm_{fmt}_opt_f16_gpu", scratch=1)
    def op(x, q, a, b):
        n, k = _qk_rule(fmt, x, q, a, b)
        return TensorType(f16, [x.shape[0], n]), TensorType(f16, [n, k])
    return op


_QK_NORES = {f: _gemm_qk_nores(f) for f in ("q4k", "q5k", "q6k")}


def gemm_qk_opt_f16_gpu(fmt, x, w):
    """x f16[M, K] @ w^T for a K-quant w (q4k: (q, meta); q5k / q6k: (q, h, meta)) -> f16[M, N] (no residual, no
    norm)."""
    return _QK_NORES[fmt](x, *_qk_args(fmt, w))


def gemm_q5k_opt_f16_gpu(x, w):
    """x f16[M, K] @ w^T for a Q5_K w = (q, h, meta) -> f16[M, N] (no residual, no norm)."""
    return gemm_qk_opt_f16_gpu("q5k", x, w)


@kernel_op("lm_head_argmax_cert_q6h_opt_f16_gpu")
def _cert_q6h(x, q, a, b, norms):
    """The decode token of a Q6_K head in the q6h layout (= lm_head_last_q6h + argmax_f32, exactly): the 5-bit screen
    (t5 + meta only), then the dense head's arithmetic on the survivors. norms f32[V, 2] (models/llama3 cert_norms_q6h)."""
    v, k = _qk_rule("q6h", x, q, a, b)
    check(k % 512 == 0, "D must be a multiple of 512")
    check(isinstance(norms.type, TensorType) and norms.dtype is f32 and norms.rank == 2
          and as_dim(norms.shape[0]) == as_dim(v) and _static(norms.shape[1], "2") == 2, "norms must be f32[V, 2]")
    return TensorType(i64, [1])


def lm_head_argmax_cert_qk_opt_f16_gpu(fmt, x, w, norms):
    """Certified decode head (fmt "q6h" only): token = argmax(lm_head_last_qk_opt_f16_gpu(fmt, x, w)) bit for bit."""
    check(fmt == "q6h", "the certified K-quant head needs the q6h layout")
    return _cert_q6h(x, *w, norms)


def _qkv_rule(x, g, w1, w2, fmt2):
    _f16(g, rank=1)
    n1, k = _qk_rule("q4k", x, *_qk_args("q4k", w1))
    check(_static(x.shape[0], "M") == 1, "rmsnorm_gemv_qkv: decode only (1 row)")
    check(k % 512 == 0, "K must be a multiple of 512")
    check(g.shape[0] == x.shape[1], "g must be f16[K]")
    n2 = 0
    if w2 is not None:
        n2, k2 = _qk_rule(fmt2, x, *_qk_args(fmt2, w2))
        n2 = _static(n2, "N2")
    return TensorType(f16, [1, _static(n1, "N1") + n2])


@kernel_op("rmsnorm_gemv_qkv_q4k_opt_f16_gpu")
def _qkv_q4k(x, g, q1, a1, *, eps):
    return _qkv_rule(x, g, (q1, a1), None, None)


@kernel_op("rmsnorm_gemv_qkv_q4k_q4k_opt_f16_gpu")
def _qkv_q4k_q4k(x, g, q1, a1, q2, a2, *, eps):
    return _qkv_rule(x, g, (q1, a1), (q2, a2), "q4k")


@kernel_op("rmsnorm_gemv_qkv_q4k_q6k_opt_f16_gpu")
def _qkv_q4k_q6k(x, g, q1, a1, q2, h2, m2, *, eps):
    return _qkv_rule(x, g, (q1, a1), (q2, h2, m2), "q6k")


def rmsnorm_gemv_qkv_qk_opt_f16_gpu(x, g, w1, w2=None, fmt2=None, eps=1e-6):
    """Decode (1 row) qkv = rmsnorm(x) g @ [w1 ; w2]^T in one dispatch (lk_qkv_rmsi_gemv): w1 Q4_K (q, meta) rows first,
    then w2 (fmt2 "q4k" (q, meta) / "q6k" (q, h, meta)) or none (w1 = the whole qkv). Replaces rmsnorm_gemm_qk_opt x 2 +
    concat_cols on the token-io decode graph."""
    e = _float(eps, "eps")
    if w2 is None:
        return _qkv_q4k(x, g, *w1, eps=e)
    if fmt2 == "q4k":
        return _qkv_q4k_q4k(x, g, *w1, *w2, eps=e)
    return _qkv_q4k_q6k(x, g, *w1, *w2, eps=e)


@kernel_op("concat_cols_f16_gpu")
def concat_cols_f16_gpu(a, b):
    """[a | b] f16[T, N1 + N2] for a f16[T, N1], b f16[T, N2]."""
    _f16(a, b, rank=2)
    check(as_dim(a.shape[0]) == as_dim(b.shape[0]), "a and b must have the same rows")
    return TensorType(f16, [a.shape[0], _static(a.shape[1], "N1") + _static(b.shape[1], "N2")])


def gemm_add_qk_opt_f16_gpu(fmt, x, w, res):
    """res + x f16[M, K] @ w^T for a Q4_K (fmt "q4k", w = (q, meta)) or Q6_K ("q6k", w = (q, h, meta)) weight."""
    return _QK[fmt][0](x, *_qk_args(fmt, w), res)


def rmsnorm_gemm_qk_opt_f16_gpu(fmt, x, g, w, eps=1e-6):
    return _QK[fmt][1](x, g, *_qk_args(fmt, w), eps=_float(eps, "eps"))


def rmsnorm_gemm_swiglu_qk_opt_f16_gpu(fmt, x, g, w, eps=1e-6):
    """w = [gate ; up] (2N rows) in one format."""
    return _QK[fmt][2](x, g, *_qk_args(fmt, w), eps=_float(eps, "eps"))


def embedding_qk_opt_f16_gpu(fmt, ids, w):
    return _QK[fmt][3](ids, *_qk_args(fmt, w))


def lm_head_last_qk_opt_f16_gpu(fmt, x, w):
    return _QK[fmt][4](x, *_qk_args(fmt, w))


def dequant_qk_f16_gpu(fmt, w, transpose=False, nohoist=False):
    return _QK[fmt][5](*_qk_args(fmt, w), transpose=_int(int(bool(transpose)), "transpose"), _nohoist=nohoist)


# --- 4-bit weights (MLX affine 4-bit, group 64; docs/impl-notes/llama3-q4-port-plan.md) ------------------------------
# The 8-bit ops with q packed u8[N, K / 2] (byte i = values 2i (low nibble), 2i + 1 (high nibble)); the same per-M
# kernel paths with a 4-bit unpack, the same arithmetic (M = 1: float s * sum(x q) + b * sum(x); M > 1: x @ f16(w)^T).


def _q4_rule(x, q, sc, bi):
    from ..dtypes import u8

    _f16(x, rank=2)
    check(isinstance(q.type, TensorType) and q.dtype is u8 and q.rank == 2, "q must be u8[N, K / 2]")
    _f16(sc, bi, rank=2)
    k = _static(x.shape[1], "K")
    check(k % 64 == 0, "K must be a multiple of 64")
    check(_static(q.shape[1], "K / 2") * 2 == k, "q must be u8[N, K / 2] (packed 4-bit) for x f16[M, K]")
    for t in (sc, bi):
        check(_static(t.shape[1], "K / 64") * 64 == k and as_dim(t.shape[0]) == as_dim(q.shape[0]),
              "scales / biases must be f16[N, K / 64]")
    return q.shape[0], k


@kernel_op("gemm_add_q4_opt_f16_gpu", scratch=1)
def _gemm_add_q4_opt(x, q, sc, bi, res):
    n, k = _q4_rule(x, q, sc, bi)
    _res_rule(x, None, res, n)
    return TensorType(f16, [x.shape[0], n]), TensorType(f16, [n, k])


def gemm_add_q4_opt_f16_gpu(x, q, scales, biases, res):
    """res + x f16[M, K] @ w^T for the 4-bit w (q u8[N, K / 2], scales / biases f16[N, K / 64]) -> f16[M, N]."""
    return _gemm_add_q4_opt(x, q, scales, biases, res)


def _rms_gemm_q4_rule(x, g, q, sc, bi, swiglu):
    _f16(g, rank=1)
    nw, k = _q4_rule(x, q, sc, bi)
    check(g.shape[0] == x.shape[1], "g must be f16[K]")
    n = nw
    if swiglu:
        n2 = _static(nw, "2N")
        check(n2 % 2 == 0, "q must be u8[2N, K / 2] ([gate ; up])")
        n = n2 // 2
    return TensorType(f16, [x.shape[0], n]), TensorType(f16, list(x.shape)), TensorType(f16, [nw, k])


@kernel_op("rmsnorm_gemm_q4_opt_f16_gpu", scratch=2)
def _rmsnorm_gemm_q4_opt(x, g, q, sc, bi, *, eps):
    return _rms_gemm_q4_rule(x, g, q, sc, bi, False)


def rmsnorm_gemm_q4_opt_f16_gpu(x, g, q, scales, biases, eps=1e-6):
    """rmsnorm_gemm_nk_opt with the 4-bit weight -> f16[M, N] (scratch: the normalized rows, the dequantized weight)."""
    return _rmsnorm_gemm_q4_opt(x, g, q, scales, biases, eps=_float(eps, "eps"))


@kernel_op("rmsnorm_gemm_swiglu_q4_opt_f16_gpu", scratch=2)
def _rmsnorm_gemm_swiglu_q4_opt(x, g, q, sc, bi, *, eps):
    return _rms_gemm_q4_rule(x, g, q, sc, bi, True)


def rmsnorm_gemm_swiglu_q4_opt_f16_gpu(x, g, q, scales, biases, eps=1e-6):
    """rmsnorm_gemm_swiglu_nk_opt with the 4-bit w = [gate ; up] (q u8[2N, K / 2]) -> f16[M, N]."""
    return _rmsnorm_gemm_swiglu_q4_opt(x, g, q, scales, biases, eps=_float(eps, "eps"))


@kernel_op("embedding_q4_opt_f16_gpu")
def embedding_q4_opt_f16_gpu(ids, q, scales, biases):
    """The 4-bit table's rows: s * q + b of rows ids (i64[T], read on the GPU) -> f16[T, D] (q u8[V, D / 2], scales /
    biases f16[V, D / 64]). An id outside [0, V) reads row 0 (as embedding_dev)."""
    from ..dtypes import u8

    check(isinstance(ids.type, TensorType) and ids.dtype is i64 and ids.rank == 1, "ids must be i64[T]")
    check(isinstance(q.type, TensorType) and q.dtype is u8 and q.rank == 2, "q must be u8[V, D / 2]")
    _f16(scales, biases, rank=2)
    return TensorType(f16, [ids.shape[0], _static(q.shape[1], "D / 2") * 2])


@kernel_op("lm_head_last_q4_opt_f16_gpu")
def lm_head_last_q4_opt_f16_gpu(x, q, scales, biases):
    """x[T-1] @ w^T in f32 for x f16[T, D] and the 4-bit head (q u8[V, D / 2], scales / biases f16[V, D / 64]) ->
    f32[1, V] (the K-split 4-bit GEMV, f32 output)."""
    v, _ = _q4_rule(x, q, scales, biases)
    return TensorType(f32, [1, v])


@kernel_op("lm_head_argmax_cert_q4_opt_f16_gpu")
def lm_head_argmax_cert_q4_opt_f16_gpu(x, q, scales, biases, codes, cscales, norms):
    """argmax of x[T-1] @ w^T for the 4-bit head (q u8[V, D / 2], scales / biases f16[V, D / 64]) -> i64[1], equal to
    lm_head_last_q4_opt + argmax_f32 bit for bit, through the certified 6-bit screen (B12; the f16 op's tables built
    from the exactly dequantized head: codes i32[V, D*3/16], cscales f16[V, D/64], norms f32[V, 2])."""
    v, _ = _q4_rule(x, q, scales, biases)
    check(isinstance(codes.type, TensorType) and codes.dtype is i32 and codes.rank == 2, "codes must be i32[V, D*3/16]")
    check(isinstance(cscales.type, TensorType) and cscales.dtype is f16 and cscales.rank == 2, "cscales must be f16[V, D/64]")
    check(isinstance(norms.type, TensorType) and norms.dtype is f32 and norms.rank == 2, "norms must be f32[V, 2]")
    return TensorType(i64, [1])


# --- 12-bit weights (w12; docs/kernels/gemm.md "12-bit weights") -------------------------------------------------
# The [N, K] ops above with the weights as lossless 12-bit planes (no f16 copy): hi u8[N, K] (sign, 4-bit exponent,
# top 3 mantissa bits), lo u8[N, K/2] (4 more mantissa bits, element 2j in the low nibble), and an exact correction
# list for the weights 12 bits can't hold: rowptr i32[N + 1], cols i16[E], delta f16[E] (w - approx; E >= 1, padded).
# lokinfer.w12_pack(w) builds them. M = 1: a GEMV on the planes; M > 1: steel GEMMs unpacking 12-bit tiles.


def _w12_rule(x, hi, lo, rowptr, cols, delta):
    """N (rows of hi) after the checks."""
    _f16(x, rank=2)
    check(len(hi.shape) == 2 and as_dim(hi.shape[1]) == as_dim(x.shape[1]), "hi must be u8[N, K] for x f16[M, K]")
    return _w12_planes(hi, lo, rowptr, cols, delta)


def _w12_planes(hi, lo, rowptr, cols, delta):
    """N (rows of hi) after checking the planes of a w12 [N, K] weight."""
    check(hi.dtype == u8 and lo.dtype == u8 and rowptr.dtype == i32 and cols.dtype == i16 and delta.dtype == f16,
          "w12 planes: hi u8, lo u8, rowptr i32, cols i16, delta f16")
    check(len(hi.shape) == 2, "hi must be u8[N, K]")
    k = _static(hi.shape[1], "K")
    check(k % 32 == 0, "w12 needs K % 32 == 0")
    check(len(lo.shape) == 2 and as_dim(lo.shape[0]) == as_dim(hi.shape[0]) and _static(lo.shape[1], "K/2") * 2 == k,
          "lo must be u8[N, K/2]")
    check(len(rowptr.shape) == 1 and _static(rowptr.shape[0], "N+1") == _static(hi.shape[0], "N") + 1,
          "rowptr must be i32[N + 1]")
    check(len(cols.shape) == 1 and len(delta.shape) == 1 and as_dim(cols.shape[0]) == as_dim(delta.shape[0]),
          "cols / delta must be [E]")
    return hi.shape[0]


def _w12_scratch(x, hi):
    """The unpacked f16 [N, K] workspace of the w12 ops, 0 rows when M = 1 (decode never unpacks: 2026-11-13, it was
    planned at its full 48 MB in every decode call)."""
    return TensorType(f16, [dmin(as_dim(x.shape[0]) - 1, 1) * hi.shape[0], hi.shape[1]])


@kernel_op("gemm_add_w12_opt_f16_gpu", scratch=1)
def gemm_add_w12_opt_f16_gpu(x, hi, lo, rowptr, cols, delta, res):
    """res + x f16[M, K] @ W^T for W [N, K] given as w12 planes -> f16[M, N] (scratch: the unpacked f16 [N, K] for
    M > 32)."""
    n = _w12_rule(x, hi, lo, rowptr, cols, delta)
    _res_rule(x, None, res, n)
    return TensorType(f16, [x.shape[0], n]), _w12_scratch(x, hi)


def _rms_w12_rule(x, g, hi, lo, rowptr, cols, delta, swiglu):
    n = _w12_rule(x, hi, lo, rowptr, cols, delta)
    _f16(g, rank=1)
    check(g.shape[0] == x.shape[1], "g must be f16[K]")
    if swiglu:
        n2 = _static(n, "2N")
        check(n2 % 2 == 0, "W must be [gate ; up] [2N, K]")
        n = n2 // 2
    # scratch: the normalized rows (M > 1) and the unpacked f16 weights (M > 32)
    return TensorType(f16, [x.shape[0], n]), TensorType(f16, list(x.shape)), _w12_scratch(x, hi)


@kernel_op("rmsnorm_gemm_w12_opt_f16_gpu", scratch=2)
def _rmsnorm_gemm_w12_opt(x, g, hi, lo, rowptr, cols, delta, *, eps):
    return _rms_w12_rule(x, g, hi, lo, rowptr, cols, delta, False)


def rmsnorm_gemm_w12_opt_f16_gpu(x, g, hi, lo, rowptr, cols, delta, eps=1e-6):
    """rmsnorm_gemm_nk_opt_f16_gpu with W as w12 planes -> y f16[M, N] (workspace: scratch)."""
    return _rmsnorm_gemm_w12_opt(x, g, hi, lo, rowptr, cols, delta, eps=_float(eps, "eps"))


@kernel_op("rmsnorm_gemm_swiglu_w12_opt_f16_gpu", scratch=2)
def _rmsnorm_gemm_swiglu_w12_opt(x, g, hi, lo, rowptr, cols, delta, *, eps):
    return _rms_w12_rule(x, g, hi, lo, rowptr, cols, delta, True)


def rmsnorm_gemm_swiglu_w12_opt_f16_gpu(x, g, hi, lo, rowptr, cols, delta, eps=1e-6):
    """rmsnorm_gemm_swiglu_nk_opt_f16_gpu with W = [gate ; up] as w12 planes -> y f16[M, N] (workspace: scratch)."""
    return _rmsnorm_gemm_swiglu_w12_opt(x, g, hi, lo, rowptr, cols, delta, eps=_float(eps, "eps"))


# rmsnorm without its own dispatch (decode, M = 1; docs/kernels/gemm.md "rmsnorm sums of squares"): the residual op
# that produces the next rmsnorm's input also returns ss f32[N + 1] (ss[0] = sum of the f16 outputs' squares when
# M = 1; the rest is its workspace), and the rmsnorm op takes it after x. M > 1: ss is not written and the consumer
# normalizes as usual. Runtime setting f16.rms_ss (default 0 = off: both ops then run the plain ops' kernels; 1 / 2 on).


@kernel_op("gemm_add_w12_ss_opt_f16_gpu", scratch=1)
def gemm_add_w12_ss_opt_f16_gpu(x, hi, lo, rowptr, cols, delta, res):
    """gemm_add_w12_opt_f16_gpu -> (y f16[M, N], ss f32[N + 1])."""
    n = _w12_rule(x, hi, lo, rowptr, cols, delta)
    _res_rule(x, None, res, n)
    return (TensorType(f16, [x.shape[0], n]), TensorType(f32, [_static(n, "N") + 1]), _w12_scratch(x, hi))


def _ss_rule(x, ss):
    check(ss.dtype is f32 and len(ss.shape) == 1 and _static(ss.shape[0], "K+1") == _static(x.shape[1], "K") + 1,
          "ss must be f32[K + 1] (from a *_w12_ss op)")


@kernel_op("rmsnorm_gemm_w12_ss_opt_f16_gpu", scratch=2)
def _rmsnorm_gemm_w12_ss_opt(x, ss, g, hi, lo, rowptr, cols, delta, *, eps):
    _ss_rule(x, ss)
    return _rms_w12_rule(x, g, hi, lo, rowptr, cols, delta, False)


def rmsnorm_gemm_w12_ss_opt_f16_gpu(x, ss, g, hi, lo, rowptr, cols, delta, eps=1e-6):
    """rmsnorm_gemm_w12_opt_f16_gpu with x's sum of squares from the op that produced x -> y f16[M, N]."""
    return _rmsnorm_gemm_w12_ss_opt(x, ss, g, hi, lo, rowptr, cols, delta, eps=_float(eps, "eps"))


@kernel_op("rmsnorm_gemm_swiglu_w12_ss_opt_f16_gpu", scratch=2)
def _rmsnorm_gemm_swiglu_w12_ss_opt(x, ss, g, hi, lo, rowptr, cols, delta, *, eps):
    _ss_rule(x, ss)
    return _rms_w12_rule(x, g, hi, lo, rowptr, cols, delta, True)


def rmsnorm_gemm_swiglu_w12_ss_opt_f16_gpu(x, ss, g, hi, lo, rowptr, cols, delta, eps=1e-6):
    """rmsnorm_gemm_swiglu_w12_opt_f16_gpu with x's sum of squares from the op that produced x -> y f16[M, N]."""
    return _rmsnorm_gemm_swiglu_w12_ss_opt(x, ss, g, hi, lo, rowptr, cols, delta, eps=_float(eps, "eps"))


# w12f: the same ops with the f16 [N, K] weights too (w after x): M = 1 (decode) on the 12-bit planes, M > 1
# (prefill) on w — the Mac's choice (speed for both stages, both copies in memory; 2026-11-09).


@kernel_op("w12_unpack_opt_f16_gpu")
def w12_unpack_opt_f16_gpu(x, hi, lo, rowptr, cols, delta):
    """The f16 [N, K] weights of w12 planes, unpacked for a w12f op's M > 1 GEMM (x f16[M, K]: only its row count is
    read: M = 1 writes nothing). Placed one layer ahead, the unpack overlaps the previous GEMMs: no f16 copy of the
    model is kept."""
    _f16(x, rank=2)
    k = _static(hi.shape[1], "K")
    check(hi.dtype == u8 and lo.dtype == u8 and rowptr.dtype == i32 and cols.dtype == i16 and delta.dtype == f16,
          "w12 planes: hi u8, lo u8, rowptr i32, cols i16, delta f16")
    check(k % 32 == 0 and len(lo.shape) == 2 and _static(lo.shape[1], "K/2") * 2 == k, "lo must be u8[N, K/2], K % 32 == 0")
    return TensorType(f16, list(hi.shape))


@kernel_op("gemm_add_w12f_opt_f16_gpu")
def gemm_add_w12f_opt_f16_gpu(x, w, hi, lo, rowptr, cols, delta, res):
    """gemm_add_w12_opt_f16_gpu with w f16[N, K] for M > 1."""
    n = _w12_rule(x, hi, lo, rowptr, cols, delta)
    check(as_dim(_nk_rule(x, w)) == as_dim(n), "w must be f16[N, K] like hi")
    _res_rule(x, None, res, n)
    return TensorType(f16, [x.shape[0], n])


def _rms_w12f_rule(x, g, w, hi, lo, rowptr, cols, delta, swiglu):
    check(as_dim(_nk_rule(x, w)) == as_dim(hi.shape[0]), "w must be f16[Nw, K] like hi")
    y, ws, _ = _rms_w12_rule(x, g, hi, lo, rowptr, cols, delta, swiglu)
    return y, ws


@kernel_op("rmsnorm_gemm_w12f_opt_f16_gpu", scratch=1)
def _rmsnorm_gemm_w12f_opt(x, g, w, hi, lo, rowptr, cols, delta, *, eps):
    return _rms_w12f_rule(x, g, w, hi, lo, rowptr, cols, delta, False)


def rmsnorm_gemm_w12f_opt_f16_gpu(x, g, w, hi, lo, rowptr, cols, delta, eps=1e-6):
    """rmsnorm_gemm_w12_opt_f16_gpu with w f16[N, K] for M > 1 -> y f16[M, N]."""
    return _rmsnorm_gemm_w12f_opt(x, g, w, hi, lo, rowptr, cols, delta, eps=_float(eps, "eps"))


@kernel_op("rmsnorm_gemm_swiglu_w12f_opt_f16_gpu", scratch=1)
def _rmsnorm_gemm_swiglu_w12f_opt(x, g, w, hi, lo, rowptr, cols, delta, *, eps):
    return _rms_w12f_rule(x, g, w, hi, lo, rowptr, cols, delta, True)


def rmsnorm_gemm_swiglu_w12f_opt_f16_gpu(x, g, w, hi, lo, rowptr, cols, delta, eps=1e-6):
    """rmsnorm_gemm_swiglu_w12_opt_f16_gpu with w = [gate ; up] f16[2N, K] for M > 1 -> y f16[M, N]."""
    return _rmsnorm_gemm_swiglu_w12f_opt(x, g, w, hi, lo, rowptr, cols, delta, eps=_float(eps, "eps"))


@kernel_op("lm_head_last_opt_f16_gpu")
def lm_head_last_opt_f16_gpu(x, table):
    """x[T-1] @ table^T in f32 for x f16[T, D], table f16[V, D] -> f32[1, V] (bandwidth-bound GEMV over the table)."""
    _f16(x, table, rank=2)
    check(as_dim(x.shape[1]) == as_dim(table.shape[1]), "x f16[T, D] and table f16[V, D] must share D")
    return TensorType(f32, [1, table.shape[0]])


@kernel_op("rmsnorm_lm_head_last_opt_f16_gpu")
def _rmsnorm_lm_head_last_opt(x, g, table, *, eps):
    _f16(x, table, rank=2)
    _f16(g, rank=1)
    check(as_dim(x.shape[1]) == as_dim(table.shape[1]) and as_dim(g.shape[0]) == as_dim(x.shape[1]),
          "x f16[T, D], g f16[D], table f16[V, D]")
    return TensorType(f32, [1, table.shape[0]])


def rmsnorm_lm_head_last_opt_f16_gpu(x, g, table, eps=1e-6):
    """lm_head_last_opt(rmsnorm(x[T-1])) as one dispatch (2026-12-10 S10): the norm folded into the K-split head
    (D = 2048). The norm's rounding y = f16(g * f16(x * r)) with its own sum order."""
    return _rmsnorm_lm_head_last_opt(x, g, table, eps=_float(eps, "eps"))


@kernel_op("lm_head_last_w12_opt_f16_gpu")
def lm_head_last_w12_opt_f16_gpu(x, hi, lo, rowptr, cols, delta):
    """lm_head_last_opt with the tied table [V, D] as w12 planes: x[T-1] @ table^T in f32 -> f32[1, V] (25 % fewer
    bytes on the bandwidth-bound GEMV; exact weights)."""
    _f16(x, rank=2)
    _w12_planes(hi, lo, rowptr, cols, delta)
    check(as_dim(x.shape[1]) == as_dim(hi.shape[1]), "x f16[T, D] and the table [V, D] must share D")
    return TensorType(f32, [1, hi.shape[0]])


@kernel_op("embedding_w12_opt_f16_gpu")
def embedding_w12_opt_f16_gpu(ids, hi, lo, rowptr, cols, delta):
    """table[ids] for ids i64[T] and the table [V, D] as w12 planes -> f16[T, D] (exact rows); an id outside [0, V) is
    a run-time error."""
    check(isinstance(ids.type, TensorType) and ids.dtype is i64 and ids.rank == 1, "ids must be i64[T]")
    _w12_planes(hi, lo, rowptr, cols, delta)
    return TensorType(f16, [ids.shape[0], hi.shape[1]])


@kernel_op("rope_kv_opt_f16_gpu", inout=[3, 4])
def rope_kv_opt_f16_gpu(qkv, inv_freq, pos, kc, vc):
    """Llama 3 (no QK-norm): qkv f16[T, Cq + 2 W] (q | k | v; head_dim = 2 * len(inv_freq), 64 or 128; caches kc, vc
    f16[P, W], written in place) -> q = rope_tab(q) f16[T, Cq]; kc[pos:pos+T] = rope_tab(k), vc[pos:pos+T] = v. One
    dispatch, bit-identical to rope_tab + kv_write. pos + T > P is a run-time error."""
    _f16(qkv, kc, vc, rank=2)
    _pos(pos)
    _same(kc, vc, "vc")
    check(isinstance(inv_freq.type, TensorType) and inv_freq.dtype is f32 and inv_freq.rank == 1,
          "inv_freq must be f32[head_dim / 2]")
    hd = 2 * _static(inv_freq.shape[0], "len(inv_freq)")
    check(hd in (64, 128), "head_dim must be 64 or 128")
    c, w = _static(qkv.shape[1], "qkv width"), _static(kc.shape[1], "cache width")
    check(w % hd == 0 and c > 2 * w and (c - 2 * w) % hd == 0,
          "qkv must be f16[T, Hq * hd + 2 W] for caches f16[P, W] (W = Hkv * hd)")
    return TensorType(f16, [qkv.shape[0], c - 2 * w])


@kernel_op("qknorm_rope_kv_opt_f16_gpu", inout=[4, 5])
def _qknorm_rope_kv_opt(qkv, qg, kg, pos, kc, vc, *, eps, theta):
    _f16(qkv, kc, vc, rank=2)
    _f16(qg, kg, rank=1)
    _pos(pos)
    _same(kc, vc, "vc")
    check(as_dim(qg.shape[0]) == as_dim(128) and as_dim(kg.shape[0]) == as_dim(128), "qg, kg must be f16[128]")
    c, w = _static(qkv.shape[1], "qkv width"), _static(kc.shape[1], "cache width")
    check(w % 128 == 0 and c > 2 * w and (c - 2 * w) % 128 == 0,
          "qkv must be f16[T, Hq * 128 + 2 W] for caches f16[P, W] (W = Hkv * 128)")
    return TensorType(f16, [qkv.shape[0], c - 2 * w])


def qknorm_rope_kv_opt_f16_gpu(qkv, qg, kg, pos, kc, vc, eps=1e-6, theta=1e6):
    """qkv f16[T, Cq + 2 W] (q | k | v; Cq = Hq * 128, caches kc, vc f16[P, W], W = Hkv * 128, written in place):
    returns q = rope(rmsnorm_heads(qkv[:, :Cq], qg)) f16[T, Cq]; writes kc[pos:pos+T] = rope(rmsnorm_heads(k, kg))
    and vc[pos:pos+T] = v. The basic composition's roundings (normalized value, RoPE input, k before the cache);
    pos + T > P is a run-time error."""
    return _qknorm_rope_kv_opt(qkv, qg, kg, pos, kc, vc, eps=_float(eps, "eps"), theta=_float(theta, "theta"))


# scratch: the q of the T > 1 path (qknorm_rope_kv's output) and the decode key-split partials
@kernel_op("attention_qkv_opt_f16_gpu", inout=[4, 5], scratch=2)
def _attention_qkv_opt(qkv, qg, kg, pos, kc, vc, *, eps, theta, kv_heads, q_heads):
    _f16(qkv, kc, vc, rank=2)
    _f16(qg, kg, rank=1)
    _pos(pos)
    _same(kc, vc, "vc")
    check(as_dim(qg.shape[0]) == as_dim(128) and as_dim(kg.shape[0]) == as_dim(128), "qg, kg must be f16[128]")
    c, w = _static(qkv.shape[1], "qkv width"), _static(kc.shape[1], "cache width")
    check(w % 128 == 0 and c > 2 * w and (c - 2 * w) % 128 == 0,
          "qkv must be f16[T, Hq * 128 + 2 W] for caches f16[P, W] (W = Hkv * 128)")
    cq = c - 2 * w
    check(kv_heads >= 1 and q_heads % kv_heads == 0 and cq == q_heads * 128 and w == kv_heads * 128,
          "qkv / caches must match q_heads / kv_heads x 128")
    return (TensorType(f16, [qkv.shape[0], cq]), TensorType(f16, [qkv.shape[0], cq]),
            TensorType(f32, [q_heads * 256 * (128 + 4)]))


def attention_qkv_opt_f16_gpu(qkv, qg, kg, pos, kc, vc, eps=1e-6, theta=1e6, q_heads=16, kv_heads=8):
    """qknorm_rope_kv_opt_f16_gpu + attention_gqa_opt_f16_gpu in one op (head dim 128): writes the caches at
    pos..pos+T and returns the attention output f16[T, Hq * 128]. At T = 1 the QK-norm, RoPE and KV write run in the
    decode attention kernel's prologue (f16.attn_fuse_qkr, default on; one dispatch fewer per layer); otherwise the two
    kernels run as before."""
    return _attention_qkv_opt(qkv, qg, kg, pos, kc, vc, eps=_float(eps, "eps"), theta=_float(theta, "theta"),
                              kv_heads=_int(kv_heads, "kv_heads"), q_heads=_int(q_heads, "q_heads"))


# rope_kv_opt + attention_gqa_opt as one op (Llama 3; the 4-bit port C12); scratch: the T > 1 path's q, the partials
@kernel_op("attention_rope_kv_opt_f16_gpu", inout=[3, 4], scratch=2)
def _attention_rope_kv_opt(qkv, inv_freq, pos, kc, vc, *, kv_heads, q_heads):
    _f16(qkv, kc, vc, rank=2)
    _pos(pos)
    _same(kc, vc, "vc")
    check(isinstance(inv_freq.type, TensorType) and inv_freq.dtype is f32 and inv_freq.rank == 1,
          "inv_freq must be f32[head_dim / 2]")
    hd = 2 * _static(inv_freq.shape[0], "len(inv_freq)")
    check(hd in (64, 128), "head_dim must be 64 or 128")
    c, w = _static(qkv.shape[1], "qkv width"), _static(kc.shape[1], "cache width")
    check(w % hd == 0 and c > 2 * w and (c - 2 * w) % hd == 0,
          "qkv must be f16[T, Hq * hd + 2 W] for caches f16[P, W] (W = Hkv * hd)")
    cq = c - 2 * w
    check(kv_heads >= 1 and q_heads % kv_heads == 0 and cq == q_heads * hd and w == kv_heads * hd,
          "qkv / caches must match q_heads / kv_heads x head_dim")
    return (TensorType(f16, [qkv.shape[0], cq]), TensorType(f16, [qkv.shape[0], cq]),
            TensorType(f32, [q_heads * 256 * (128 + 4)]))


def attention_rope_kv_opt_f16_gpu(qkv, inv_freq, pos, kc, vc, q_heads=32, kv_heads=8):
    """rope_kv_opt_f16_gpu + attention_gqa_opt_f16_gpu in one op (Llama 3): writes the caches at pos..pos+T and returns
    the attention output f16[T, Hq * hd]. At T = 1 with head dim 128 the RoPE and the KV write run in the decode
    attention kernel's prologue (f16.attn_fuse_qkr, default on: one dispatch fewer per layer; bit-identical);
    otherwise the two kernels."""
    return _attention_rope_kv_opt(qkv, inv_freq, pos, kc, vc, kv_heads=_int(kv_heads, "kv_heads"),
                                  q_heads=_int(q_heads, "q_heads"))


def _opt_head_dim(c, heads):
    hd = _head_dim(c, heads)
    check(hd in (64, 128), "head_dim must be 64 or 128")
    return hd


# scratch: the key-split partials (q_heads x 256 row-splits x (HD + 4) floats: decode <= 32 splits; small-T rows / the
# key-split flash T x splits <= 256 (2026-11-29); planned by the compiler since 2026-11-10, shared by all the layers'
# attention ops instead of one private buffer each)
@kernel_op("attention_gqa_opt_f16_gpu", scratch=1)
def _attention_gqa_opt(q, kc, vc, pos, *, kv_heads, q_heads):
    _f16(q, kc, vc, rank=2)
    _same(kc, vc, "vc")
    _pos(pos)
    check(kv_heads >= 1 and q_heads % kv_heads == 0, "q_heads must be a multiple of kv_heads")
    hd = _opt_head_dim(q.shape[1], q_heads)
    check(as_dim(kc.shape[1]) == as_dim(kv_heads * hd), "caches must be f16[P, kv_heads * head_dim]")
    return TensorType(f16, q.shape), TensorType(f32, [q_heads * 256 * (hd + 4)])


def attention_gqa_opt_f16_gpu(q, kc, vc, pos, q_heads=16, kv_heads=8):
    """attention_gqa_f16_gpu's semantics (causal GQA over the caches, head_dim 64 or 128): simdgroup-matrix flash
    attention for T > 1, key-split decode for T = 1; pos + T > P is a run-time error."""
    return _attention_gqa_opt(q, kc, vc, pos, kv_heads=_int(kv_heads, "kv_heads"), q_heads=_int(q_heads, "q_heads"))


@kernel_op("attention_window_qkv_opt_f16_gpu")
def _attention_window_qkv_opt(qkv, *, heads, window):
    _f16(qkv, rank=2)
    c3 = _static(qkv.shape[1], "qkv width")
    check(c3 % 3 == 0, "qkv must be f16[S, 3 C]")
    _opt_head_dim(c3 // 3, heads)
    check(window >= 1, "window must be >= 1")
    return TensorType(f16, [qkv.shape[0], c3 // 3])


def attention_window_qkv_opt_f16_gpu(qkv, heads=16, window=104):
    """attention_window_f16_gpu on q = qkv[:, :C], k = qkv[:, C:2C], v = qkv[:, 2C:] (qkv f16[S, 3C], head_dim 64 or
    128) -> f16[S, C]: simdgroup-matrix flash attention, one threadgroup per window."""
    return _attention_window_qkv_opt(qkv, heads=_int(heads, "heads"), window=_int(window, "window"))


@kernel_op("audio_cnn_opt_f16_gpu")
def audio_cnn_opt_f16_gpu(features, w1, b1, w2, b2, w3, b3, w_out):
    """audio_cnn_f16_gpu's signature and math (Co % 4 == 0): conv1 direct, conv2 / conv3 as im2col + the steel GEMM
    with the bias + GELU epilogue, conv_out as one GEMM, a few chunks per batch (bounded scratch)."""
    t = audio_cnn_f16_gpu.__wrapped__(features, w1, b1, w2, b2, w3, b3, w_out)
    check(_static(w1.shape[0], "Co") % 4 == 0, "Co must be a multiple of 4")
    return t


# ---- measurement probes (prof-lokinfer `peaks` / `access-pattern`; not model kernels) ----------------------------

@kernel_op("probe_read_gpu", nohoist=True)
def probe_read_gpu(x, *, threads):
    """Reads every byte of x i32[N] (N % 4 == 0) once with `threads` GPU threads (grid-stride 16-byte loads) -> an
    i32[1] sink that is never written in practice: the DRAM read-bandwidth probe."""
    check(isinstance(x.type, TensorType) and x.dtype is i32 and x.rank == 1, "x must be i32[N]")
    check(_static(x.shape[0], "N") % 4 == 0, "N must be a multiple of 4")
    check(threads >= 32 and threads % 32 == 0, "threads must be a positive multiple of 32")
    return TensorType(i32, [1])


@kernel_op("probe_rows_gpu", nohoist=True)
def probe_rows_gpu(x, *, step, tiled):
    """Reads x i32[R, C] (R % 32 == 0, row bytes 4C a multiple of 16 * step) once in the row-wise (tiled=0: each
    lane walks its own row) or tiled (tiled=1: 512 contiguous bytes per load instruction) order -> an i32[1] sink:
    the access-pattern probe (metal-perf's)."""
    check(isinstance(x.type, TensorType) and x.dtype is i32 and x.rank == 2, "x must be i32[R, C]")
    check(_static(x.shape[0], "R") % 32 == 0, "R must be a multiple of 32")
    check(step >= 1 and (_static(x.shape[1], "C") * 4) % (16 * step) == 0, "row bytes must be a multiple of 16 * step")
    check(tiled in (0, 1), "tiled must be 0 or 1")
    return TensorType(i32, [1])



# --- Gemma 4 basic ops (the 31B QAT Q4_0 GGUF port, docs/impl-notes/gemma4-31b-port-plan.md G4.7; kernels/gpu/
# gemma4_basic.metal + gemma4_gpu.cpp) -------------------------------------------------------------------------------


# nohoist: the basic graph dequantizes each matrix per call (31B weights in f16 = 62 GB: never hoisted into init)
@kernel_op("dequant_q40_f16_gpu", nohoist=True)
def _dequant_q40(q, scales, *, transpose):
    check(isinstance(q.type, TensorType) and q.dtype is u8 and q.rank == 2, "q must be u8[N, K / 2]")
    _f16(scales, rank=2)
    n, k2, g = as_dim(q.shape[0]), as_dim(q.shape[1]), as_dim(scales.shape[1])
    check(not (k2.is_const and g.is_const) or g.value * 16 == k2.value, "scales must be f16[N, K / 32]")
    check(as_dim(scales.shape[0]) == n, "scales must have N rows")
    k = _static(q.shape[1], "K / 2") * 2
    return TensorType(f16, [k, q.shape[0]] if transpose else [q.shape[0], k])


def dequant_q40_f16_gpu(q, scales, transpose=False):
    """Q4_0 (llama.cpp GGUF, blocks of 32): q u8[N, K / 2] (value 2i = low nibble of byte i, 2i + 1 = high), scales
    f16[N, K / 32] = d -> w[r, k] = f16(d * (q - 8)) (exact in f32: one rounding), f16[N, K] (transpose: f16[K, N])."""
    return _dequant_q40(q, scales, transpose=_int(int(bool(transpose)), "transpose"))


@kernel_op("gelu_tanh_mul_f16_gpu")
def gelu_tanh_mul_f16_gpu(g, u):
    """gelu_pytorch_tanh(g) * u over f16[R, C] (GeGLU; float math, one rounding)."""
    return _binary(g, u)


@kernel_op("scale_f16_gpu")
def _scale(x, *, s):
    _f16(x, rank=2)
    return TensorType(f16, x.shape)


def scale_f16_gpu(x, s):
    """f16(x * s) over f16[R, C] (s a float attribute: Gemma 4's embedding scale and layer scalars)."""
    return _scale(x, s=_float(s, "s"))


@kernel_op("softcap_f32_gpu")
def _softcap(x, *, cap):
    check(isinstance(x.type, TensorType) and x.dtype is f32 and x.rank == 2, "x must be f32[R, C]")
    return TensorType(f32, x.shape)


def softcap_f32_gpu(x, cap):
    """cap * tanh(x / cap) over f32[R, C] (Gemma's final logit soft-capping)."""
    return _softcap(x, cap=_float(cap, "cap"))


@kernel_op("rmsnorm_g4_f16_gpu")
def _rmsnorm_g4(x, g, *, eps):
    _f16(x, rank=2)
    _f16(g, rank=1)
    w, c = _static(g.shape[0], "W"), _static(x.shape[1], "C")
    check(w > 0 and c % w == 0, "x must be f16[R, n * W] for g f16[W]")
    return TensorType(f16, x.shape)


def rmsnorm_g4_f16_gpu(x, g, eps=1e-6):
    """Gemma 4 RMSNorm over each len(g)-wide group of the rows of f16[R, C] (W = C: a norm; W = head_dim: q_norm /
    k_norm; v_norm: g = ones): y = f16(x * rsqrt(mean(x^2) + eps) * g) in float, ONE rounding (rmsnorm_f16_gpu rounds
    x * r first)."""
    return _rmsnorm_g4(x, g, eps=_float(eps, "eps"))


@kernel_op("attention_g4_f16_gpu", scratch=1)
def _attention_g4(q, kc, vc, pos, *, kv_heads, q_heads, window, scale):
    _f16(q, kc, vc, rank=2)
    _same(kc, vc, "vc")
    _pos(pos)
    check(kv_heads >= 1 and q_heads % kv_heads == 0, "q_heads must be a multiple of kv_heads")
    d = _static(q.shape[1], "the query width")
    check(d % q_heads == 0, "width must be divisible by q_heads")
    hd = d // q_heads
    check(hd % 32 == 0 and hd <= 512, "head dim must be a multiple of 32, at most 512")
    check(as_dim(kc.shape[1]) == as_dim(kv_heads * hd), "caches must be f16[cap, kv_heads * head_dim]")
    check(window >= 0, "window must be >= 0")
    return TensorType(f16, q.shape), TensorType(f32, [q.shape[0], q_heads * (hd + 2)])


def attention_g4_f16_gpu(q, kc, vc, pos, q_heads=32, kv_heads=16, window=0, scale=1.0):
    """Causal GQA over linear caches (Gemma 4): query row i (position pos + i) of head h attends to cache rows
    max(0, pos + i - window + 1) .. pos + i (window 0: from 0) of kv-head h // (q_heads / kv_heads); logits scaled by
    `scale` (Gemma 4: 1.0, the QK-norm replaces 1/sqrt(d)); head dims up to 512. pos + T > cap: a run-time error."""
    return _attention_g4(q, kc, vc, pos, kv_heads=_int(kv_heads, "kv_heads"), q_heads=_int(q_heads, "q_heads"),
                         window=_int(window, "window"), scale=_float(scale, "scale"))


# --- Q4_0 weights (llama.cpp GGUF Q4_0; the Gemma 4 port, docs/impl-notes/gemma4-31b-port-plan.md) ----------------
# The 4-bit ops with one f16 d per 32 values and w = d (q - 8) (bits 40: lk_q40_*): q u8[N, K / 2] in pair order (byte
# i = values 2i low, 2i + 1 high), scales f16[N, K / 32]; no bias plane (the kernels never read the biases slot, the
# ops pass the scales there). The gated ops are GeGLU (gelu_tanh(gate) * up). M = 1: float d * (sum(x q) - 8 sum(x));
# M > 1: x @ f16(w)^T. rmsnorm_*: Gemma's half(x r g) (M > 1) / the norm folded into the GEMV (M = 1, no rounding).


def _q40_rule(x, q, sc):
    from ..dtypes import u8

    _f16(x, rank=2)
    check(isinstance(q.type, TensorType) and q.dtype is u8 and q.rank == 2, "q must be u8[N, K / 2]")
    _f16(sc, rank=2)
    k = _static(x.shape[1], "K")
    check(k % 64 == 0, "K must be a multiple of 64")
    check(_static(q.shape[1], "K / 2") * 2 == k, "q must be u8[N, K / 2] (packed 4-bit) for x f16[M, K]")
    check(_static(sc.shape[1], "K / 32") * 32 == k and as_dim(sc.shape[0]) == as_dim(q.shape[0]),
          "scales must be f16[N, K / 32]")
    return q.shape[0], k


@kernel_op("gemm_q40_opt_f16_gpu", scratch=1)
def _gemm_q40_opt(x, q, sc, bi):
    n, k = _q40_rule(x, q, sc)
    return TensorType(f16, [x.shape[0], n]), TensorType(f16, [n, k])


def gemm_q40_opt_f16_gpu(x, q, scales):
    """x f16[M, K] @ w^T for the Q4_0 w (q u8[N, K / 2], scales f16[N, K / 32]) -> f16[M, N]."""
    return _gemm_q40_opt(x, q, scales, scales)


@kernel_op("gemm_add_q40_opt_f16_gpu", scratch=1)
def _gemm_add_q40_opt(x, q, sc, bi, res):
    n, k = _q40_rule(x, q, sc)
    _res_rule(x, None, res, n)
    return TensorType(f16, [x.shape[0], n]), TensorType(f16, [n, k])


def gemm_add_q40_opt_f16_gpu(x, q, scales, res):
    """res + x f16[M, K] @ w^T for the Q4_0 w -> f16[M, N]."""
    return _gemm_add_q40_opt(x, q, scales, scales, res)


def _rms_gemm_q40_rule(x, g, q, sc, gated):
    _f16(g, rank=1)
    nw, k = _q40_rule(x, q, sc)
    check(g.shape[0] == x.shape[1], "g must be f16[K]")
    n = nw
    if gated:
        n2 = _static(nw, "2N")
        check(n2 % 2 == 0, "q must be u8[2N, K / 2] ([gate ; up])")
        n = n2 // 2
    return TensorType(f16, [x.shape[0], n]), TensorType(f16, list(x.shape)), TensorType(f16, [nw, k])


@kernel_op("rmsnorm_gemm_q40_opt_f16_gpu", scratch=2)
def _rmsnorm_gemm_q40_opt(x, g, q, sc, bi, *, eps):
    return _rms_gemm_q40_rule(x, g, q, sc, False)


def rmsnorm_gemm_q40_opt_f16_gpu(x, g, q, scales, eps=1e-6):
    """rmsnorm(x) g @ w^T with the Q4_0 w -> f16[M, N]."""
    return _rmsnorm_gemm_q40_opt(x, g, q, scales, scales, eps=_float(eps, "eps"))


@kernel_op("rmsnorm_gemm_geglu_q40_opt_f16_gpu", scratch=2)
def _rmsnorm_gemm_geglu_q40_opt(x, g, q, sc, bi, *, eps):
    return _rms_gemm_q40_rule(x, g, q, sc, True)


def rmsnorm_gemm_geglu_q40_opt_f16_gpu(x, g, q, scales, eps=1e-6):
    """gelu_tanh(xn @ gate^T) * (xn @ up^T), xn = rmsnorm(x) g, w = [gate ; up] (q u8[2N, K / 2]) -> f16[M, N]."""
    return _rmsnorm_gemm_geglu_q40_opt(x, g, q, scales, scales, eps=_float(eps, "eps"))


@kernel_op("gemm_geglu_q40_opt_f16_gpu", scratch=1)
def _gemm_geglu_q40_opt(x, q, sc, bi):
    nw, k = _q40_rule(x, q, sc)
    check(_static(nw, "2N") % 2 == 0, "q must be u8[2N, K / 2] (gate ; up)")
    return TensorType(f16, [x.shape[0], _static(nw, "2N") // 2]), TensorType(f16, [nw, k])


def gemm_geglu_q40_opt_f16_gpu(x, q, scales):
    """gelu_tanh(x @ gate^T) * (x @ up^T) for an already normalized x (postnorm_add_rms_g4's y), w = [gate ; up]
    (q u8[2N, K / 2]) -> f16[M, N]."""
    return _gemm_geglu_q40_opt(x, q, scales, scales)


@kernel_op("lm_head_last_q40_opt_f16_gpu")
def _lm_head_last_q40_opt(x, q, scales, biases):
    v, _ = _q40_rule(x, q, scales)
    return TensorType(f32, [1, v])


def lm_head_last_q40_opt_f16_gpu(x, q, scales):
    """x[T-1] @ w^T in f32 for x f16[T, D] and the Q4_0 head (q u8[V, D / 2], scales f16[V, D / 32]) -> f32[1, V]."""
    return _lm_head_last_q40_opt(x, q, scales, scales)


@kernel_op("embedding_q40_scaled_f16_gpu")
def _embedding_q40_scaled(ids, q, scales, *, s):
    from ..dtypes import u8

    check(isinstance(ids.type, TensorType) and ids.dtype is i64 and ids.rank == 1, "ids must be i64[T]")
    check(isinstance(q.type, TensorType) and q.dtype is u8 and q.rank == 2, "q must be u8[V, D / 2]")
    _f16(scales, rank=2)
    return TensorType(f16, [ids.shape[0], _static(q.shape[1], "D / 2") * 2])


def embedding_q40_scaled_f16_gpu(ids, q, scales, s=1.0):
    """Rows ids (i64[T], read on the GPU) of the Q4_0 table (q u8[V, D / 2], scales f16[V, D / 32]) times s:
    f16(d (q - 8) s) in float -> f16[T, D] (Gemma 4: s = sqrt(hidden)). An id outside [0, V) reads row 0."""
    return _embedding_q40_scaled(ids, q, scales, s=_float(s, "s"))


@kernel_op("qkv_norm_rope_kv_g4_f16_gpu", inout=[5, 6])
def _qkv_norm_rope_kv_g4(qkv, qg, kg, inv, pos, kc, vc, *, eps, kv_heads, q_heads, ring, skip_t1):
    _f16(qkv, kc, vc, rank=2)
    _f16(qg, kg, rank=1)
    _pos(pos)
    _same(kc, vc, "vc")
    check(isinstance(inv.type, TensorType) and inv.dtype is f32 and inv.rank == 1, "inv must be f32[hd / 2]")
    hd = _static(qg.shape[0], "head_dim")
    check(hd % 64 == 0 and hd <= 512 and as_dim(kg.shape[0]) == as_dim(hd) and _static(inv.shape[0], "hd / 2") * 2 == hd,
          "qg, kg f16[hd], inv f32[hd / 2], hd a multiple of 64 up to 512")
    c, w = _static(qkv.shape[1], "qkv width"), _static(kc.shape[1], "cache width")
    check(w == kv_heads * hd and c in (q_heads * hd + w, q_heads * hd + 2 * w),
          "qkv must be f16[T, Hq hd + W (+ W)] for caches f16[P, W = Hkv hd]")
    return TensorType(f16, [qkv.shape[0], q_heads * hd])


def qkv_norm_rope_kv_g4_f16_gpu(qkv, qg, kg, inv, pos, kc, vc, q_heads=32, kv_heads=16, eps=1e-6, ring=False,
                                skip_t1=False):
    """Gemma 4 attention input in one dispatch: qkv f16[T, Hq hd + W (+ W: v; absent = k_eq_v, v from the raw k)];
    returns q = rope_tab(rmsnorm_g4(q, qg)) f16[T, Hq hd]; writes kc[pos:pos+T] = rope_tab(rmsnorm_g4(k, kg)) and
    vc[pos:pos+T] = rmsnorm_g4(v, ones) (that composition's roundings; the sum of squares in another order).
    ring: sequence row j is written at cache row j % P (T <= P); else pos + T > P is a run-time error.
    skip_t1: at T = 1 nothing is dispatched (attention_qkv_g4_dec_f16_gpu, fed the same qkv, does this row's work;
    the q result is then unwritten)."""
    return _qkv_norm_rope_kv_g4(qkv, qg, kg, inv, pos, kc, vc, eps=_float(eps, "eps"),
                                kv_heads=_int(kv_heads, "kv_heads"), q_heads=_int(q_heads, "q_heads"),
                                ring=_int(int(bool(ring)), "ring"), skip_t1=_int(int(bool(skip_t1)), "skip_t1"))


@kernel_op("postnorm_add_g4_f16_gpu")
def _postnorm_add_g4(x, g, res, *, eps, s):
    _f16(x, res, rank=2)
    _f16(g, rank=1)
    check(as_dim(g.shape[0]) == as_dim(x.shape[1]), "g must be f16[C]")
    check(as_dim(res.shape[0]) == as_dim(x.shape[0]) and as_dim(res.shape[1]) == as_dim(x.shape[1]),
          "res must be f16[R, C] like x")
    return TensorType(f16, x.shape)


def postnorm_add_g4_f16_gpu(x, g, res, eps=1e-6, s=1.0):
    """Gemma's post-norm + residual (+ layer scalar s): half(res + rmsnorm_g4(x, g)), then half(* s) when s != 1;
    bit-identical to rmsnorm_g4 + add_f16 (+ scale_f16). x, res f16[R, C] -> f16[R, C]."""
    return _postnorm_add_g4(x, g, res, eps=_float(eps, "eps"), s=_float(s, "s"))


@kernel_op("postnorm_add_rms_g4_f16_gpu")
def _postnorm_add_rms_g4(x, g, res, g2, *, eps, s):
    _f16(x, res, rank=2)
    _f16(g, g2, rank=1)
    check(as_dim(g.shape[0]) == as_dim(x.shape[1]) and as_dim(g2.shape[0]) == as_dim(x.shape[1]), "g, g2 must be f16[C]")
    check(as_dim(res.shape[0]) == as_dim(x.shape[0]) and as_dim(res.shape[1]) == as_dim(x.shape[1]),
          "res must be f16[R, C] like x")
    return TensorType(f16, x.shape), TensorType(f16, x.shape)


def postnorm_add_rms_g4_f16_gpu(x, g, res, g2, eps=1e-6, s=1.0):
    """postnorm_add_g4 + the next block's RMSNorm in the same kernel: (h, y) with h = postnorm_add_g4(x, g, res, eps, s)
    and y = rmsnorm_g4(h, g2, eps), both bit-identical to the separate ops (the projections that follow are plain
    GEMVs: no x / gamma re-reads per threadgroup)."""
    return _postnorm_add_rms_g4(x, g, res, g2, eps=_float(eps, "eps"), s=_float(s, "s"))


@kernel_op("attention_g4_dec_f16_gpu", scratch=1)
def _attention_g4_dec(q, kc, vc, pos, *, kv_heads, q_heads, ring, scale, window):
    _f16(q, kc, vc, rank=2)
    _pos(pos)
    _same(kc, vc, "vc")
    w = _static(kc.shape[1], "cache width")
    check(w % kv_heads == 0 and w // kv_heads in (256, 512), "kc must be f16[P, kv_heads * (256 | 512)]")
    hd = w // kv_heads
    check(_static(q.shape[1], "q width") == q_heads * hd, "q must be f16[T, q_heads * hd]")
    check(not ring or window > 0, "a ring cache needs a window")
    return TensorType(f16, [q.shape[0], q_heads * hd]), TensorType(f32, [16 * q_heads * 32 * (hd + 4)])


def attention_g4_dec_f16_gpu(q, kc, vc, pos, q_heads=32, kv_heads=16, window=0, ring=False, scale=1.0):
    """Gemma 4 attention for decode / few rows (the opt graph): causal GQA of q f16[T, Hq hd] (row i at position
    pos + i) over the caches f16[P, Hkv hd] (hd 256 with Hq / Hkv = 2 or 6, or 512 with 8); window > 0: keys
    pos + i - window + 1 .. pos + i; ring: sequence row j lives at cache row j % P (P >= window + T - 1 unless
    pos + T <= P; the caller writes the T new rows first). Key-split
    partials + a combine, rows in blocks of 16 -> f16[T, Hq hd]."""
    return _attention_g4_dec(q, kc, vc, pos, kv_heads=_int(kv_heads, "kv_heads"), q_heads=_int(q_heads, "q_heads"),
                             ring=_int(int(bool(ring)), "ring"), scale=_float(scale, "scale"),
                             window=_int(window, "window"))


@kernel_op("attention_qkv_g4_dec_f16_gpu", inout=[1, 2], scratch=1)
def _attention_qkv_g4_dec(q, kc, vc, pos, qkv, qg, kg, inv, *, eps, kv_heads, q_heads, ring, scale, window):
    out = _attention_g4_dec.__wrapped__(q, kc, vc, pos, kv_heads=kv_heads, q_heads=q_heads, ring=ring, scale=scale,
                                        window=window)
    _f16(qkv, rank=2)
    _f16(qg, kg, rank=1)
    hd = _static(kc.shape[1], "cache width") // kv_heads
    check(_static(qg.shape[0], "qg") == hd and _static(kg.shape[0], "kg") == hd, "qg, kg must be f16[hd]")
    check(isinstance(inv.type, TensorType) and inv.dtype is f32 and _static(inv.shape[0], "inv") * 2 == hd,
          "inv must be f32[hd / 2]")
    c, w = _static(qkv.shape[1], "qkv width"), kv_heads * hd
    check(c in (q_heads * hd + w, q_heads * hd + 2 * w) and as_dim(qkv.shape[0]) == as_dim(q.shape[0]),
          "qkv must be f16[T, Hq hd + W (+ W)]")
    return out


def attention_qkv_g4_dec_f16_gpu(q, kc, vc, pos, qkv, qg, kg, inv, q_heads=32, kv_heads=16, window=0, ring=False,
                                 scale=1.0, eps=1e-6):
    """attention_g4_dec_f16_gpu with qkv_norm_rope_kv_g4_f16_gpu(..., skip_t1=True)'s inputs: at T = 1 one kernel does
    the q / k / v norms, RoPE, the new K / V cache row and the attention from the raw qkv (one dependent dispatch less
    per layer); at T > 1 the attention of q (which the norm op wrote)."""
    return _attention_qkv_g4_dec(q, kc, vc, pos, qkv, qg, kg, inv, eps=_float(eps, "eps"),
                                 kv_heads=_int(kv_heads, "kv_heads"), q_heads=_int(q_heads, "q_heads"),
                                 ring=_int(int(bool(ring)), "ring"), scale=_float(scale, "scale"),
                                 window=_int(window, "window"))


# --- Qwen3.8 27B UD-Q5_K_M GGUF (docs/impl-notes/qwen38-27b-port-plan.md Q38.7): basic kernels -----------------------
# kernels/gpu/qwen38_basic.metal + qwen38_gpu.cpp. Gains and GDN scalars are f32 (the GGUF's 1 + bf16 gains are not
# exact in f16); the GDN state is f32.


def _f32t(t, name, rank):
    check(isinstance(t.type, TensorType) and t.dtype is f32 and t.rank == rank, f"{name} must be f32 rank {rank}")


def _u8t(t, name):
    check(isinstance(t.type, TensorType) and t.dtype is u8 and t.rank == 2, f"{name} must be u8[N, ...]")


@kernel_op("rmsnorm_q38_f16_gpu")
def _rmsnorm_q38(x, g, *, eps):
    _f16(x, rank=2)
    _f32t(g, "g", 1)
    w, c = _static(g.shape[0], "W"), _static(x.shape[1], "C")
    check(w > 0 and c % w == 0, "x must be f16[R, n * W] for g f32[W]")
    return TensorType(f16, x.shape)


def rmsnorm_q38_f16_gpu(x, g, eps=1e-6):
    """RMSNorm with an f32 gain over each len(g)-wide group of the rows of f16[R, C]: y = f16(x * rsqrt(mean(x^2) +
    eps) * g) in float, one rounding (W = C: a layer norm; W = 256: q_norm / k_norm)."""
    return _rmsnorm_q38(x, g, eps=_float(eps, "eps"))


@kernel_op("rmsnorm_rope_q38_f16_gpu")
def _rmsnorm_rope_q38(x, g, pos, inv, *, eps):
    _f16(x, rank=2)
    _f32t(g, "g", 1)
    _f32t(inv, "inv", 1)
    check(_static(g.shape[0], "W") == 256 and _static(inv.shape[0], "len(inv)") == 128,
          "rmsnorm_rope_q38: g f32[256], inv f32[128] (head dim 256)")
    check(_static(x.shape[1], "C") % 256 == 0, "x must be f16[T, H * 256]")
    check(isinstance(pos.type, TensorType) and pos.dtype is i64 and pos.rank == 1, "pos must be i64[1]")
    return TensorType(f16, x.shape)


def rmsnorm_rope_q38_f16_gpu(x, g, pos, inv, eps=1e-6):
    """rope_tab_f16_gpu(rmsnorm_q38_f16_gpu(x, g, eps), pos, inv) in one kernel (the q / k head norm + RoPE of a
    Qwen3.8 attention layer; head dim 256, g f32[256], inv f32[128]): the same values (the norm rounded to f16 first)."""
    return _rmsnorm_rope_q38(x, g, pos, inv, eps=_float(eps, "eps"))


@kernel_op("dequant_q5k_f16_gpu", nohoist=True)
def _dequant_q5k(q, h, meta, *, transpose):
    for t, n in ((q, "q"), (h, "h"), (meta, "meta")):
        _u8t(t, n)
        check(as_dim(t.shape[0]) == as_dim(q.shape[0]), f"{n} must have N rows")
    k = _static(q.shape[1], "K / 2") * 2
    check(k % 256 == 0, "K must be a multiple of 256")
    check(_static(h.shape[1], "K / 8") * 8 == k, "h must be u8[N, K / 8]")
    check(_static(meta.shape[1], "K / 256 * 20") * 256 == k * 20, "meta must be u8[N, K / 256 * 20]")
    return TensorType(f16, [k, q.shape[0]] if transpose else [q.shape[0], k])


def dequant_q5k_f16_gpu(q, h, meta, transpose=False):
    """Planar Q5_K (q nibbles u8[N, K / 2], 5th bits h u8[N, K / 8], meta u8[N, K / 256 * 20] = planar Q4_K meta) ->
    f16[N, K] (transpose: [K, N]): w = f16(d sc q - dmin m), one rounding."""
    return _dequant_q5k(q, h, meta, transpose=_int(int(bool(transpose)), "transpose"))


@kernel_op("dequant_iq4_f16_gpu", nohoist=True)
def _dequant_iq4(q, s, *, transpose):
    _u8t(q, "q")
    _f32t(s, "s", 2)
    k = _static(q.shape[1], "K / 2") * 2
    check(k % 32 == 0 and _static(s.shape[1], "K / 32") * 32 == k and as_dim(s.shape[0]) == as_dim(q.shape[0]),
          "s must be f32[N, K / 32]")
    return TensorType(f16, [k, q.shape[0]] if transpose else [q.shape[0], k])


def dequant_iq4_f16_gpu(q, s, transpose=False):
    """IQ4_NL / IQ4_XS (q codebook indices u8[N, K / 2], s f32[N, K / 32] the per-32 scale) -> f16[N, K] (transpose:
    [K, N]): w = f16(s * kvalues_iq4nl[q])."""
    return _dequant_iq4(q, s, transpose=_int(int(bool(transpose)), "transpose"))


def _iq4_rule(x, q, s):
    _f16(x, rank=2)
    _u8t(q, "q")
    _f32t(s, "s", 2)
    k = _static(q.shape[1], "K / 2") * 2
    check(k % 32 == 0 and _static(x.shape[1], "K") == k, "x must be f16[M, K] with K = 2 q.shape[1], K % 32 == 0")
    check(_static(s.shape[1], "K / 32") * 32 == k and as_dim(s.shape[0]) == as_dim(q.shape[0]), "s must be f32[N, K / 32]")
    return q.shape[0], k


@kernel_op("gemm_iq4_opt_f16_gpu", scratch=1)
def _gemm_iq4(x, q, s):
    n, k = _iq4_rule(x, q, s)
    return TensorType(f16, [x.shape[0], n]), TensorType(f16, [n, k])


@kernel_op("gemm_add_iq4_opt_f16_gpu", scratch=1)
def _gemm_add_iq4(x, q, s, res):
    n, k = _iq4_rule(x, q, s)
    _res_rule(x, None, res, n)
    return TensorType(f16, [x.shape[0], n]), TensorType(f16, [n, k])


def gemm_iq4_opt_f16_gpu(x, q, s):
    """x f16[M, K] @ w^T for the IQ4 planar layout (q codebook indices u8[N, K / 2], s f32[N, K / 32]): M = 1 the decode
    GEMV (kernels/gpu/qwen38_opt.metal; f32 accumulation on the exact w = s kvalues_iq4nl[q]); M > 1 dequant to f16 +
    the f16 GEMM."""
    return _gemm_iq4(x, q, s)


def gemm_add_iq4_opt_f16_gpu(x, q, s, res):
    """gemm_iq4_opt + res f16[M, N] (added in f32 before the one rounding)."""
    return _gemm_add_iq4(x, q, s, res)


@kernel_op("gdn_conv_f16_gpu", inout=[2])
def gdn_conv_f16_gpu(x, w, st, pos):
    """Gated DeltaNet causal conv (kernel 4) + SiLU: y[t, c] = f16(silu(sum_k w[c, k] x[t - 3 + k, c])) over x f16[T, C]
    with the history st f16[3, C] (the last 3 pre-conv rows so far; pos == 0: zero history), written in place with the
    new last 3 rows. w f32[C, 4] (tap 3 = the current row). x may be wider than C (a packed projection [conv input |
    ...]): the conv reads its first C = w rows columns and y is f16[T, C]."""
    _f16(x, st, rank=2)
    _f32t(w, "w", 2)
    _pos(pos)
    c = as_dim(w.shape[0])
    check(_static(w.shape[1], "4") == 4, "w must be f32[C, 4]")
    check(as_dim(x.shape[1]) == c or _static(x.shape[1], "X") >= _static(w.shape[0], "C"), "x must be f16[T, >= C]")
    check(_static(st.shape[0], "3") == 3 and as_dim(st.shape[1]) == c, "st must be f16[3, C]")
    return TensorType(f16, [x.shape[0], w.shape[0]])


@kernel_op("gdn_rec_f16_gpu", inout=[5])
def _gdn_rec(y, b, a, ssm_a, dt, st, pos, *, hk):
    _f16(y, b, a, rank=2)
    _f32t(ssm_a, "ssm_a", 1)
    _f32t(dt, "dt", 1)
    _f32t(st, "st", 2)
    _pos(pos)
    hv = _static(b.shape[1], "HV")
    check(hk >= 1 and hv % hk == 0, "HV must be a multiple of HK")
    check(_static(y.shape[1], "width") == (2 * hk + hv) * 128, "y must be f16[T, (2 HK + HV) * 128]")
    check(as_dim(a.shape[1]) == as_dim(hv) and as_dim(a.shape[0]) == as_dim(y.shape[0])
          and as_dim(b.shape[0]) == as_dim(y.shape[0]), "a, b must be f16[T, HV]")
    check(_static(ssm_a.shape[0], "HV") == hv and _static(dt.shape[0], "HV") == hv, "ssm_a, dt must be f32[HV]")
    check(_static(st.shape[0], "HV * 128") == hv * 128 and _static(st.shape[1], "128") == 128,
          "st must be f32[HV * 128, 128]")
    return TensorType(f32, [y.shape[0], hv * 128])


def gdn_rec_f16_gpu(y, b, a, ssm_a, dt, st, pos, hk=16):
    """Gated DeltaNet recurrence over T tokens (head dims 128; value head h reads key head h % hk, the GGUF's tiled
    order): y = the conv output [q (hk) | k (hk) | v (HV)] f16; b, a f16[T, HV] (beta / alpha projections); ssm_a
    (= -exp(A_log)), dt f32[HV]; st f32[HV * 128, 128] the state (row (h, j) = column j of S_h), in place (pos == 0:
    starts at zero). Returns o f32[T, HV * 128] (before the gated norm)."""
    return _gdn_rec(y, b, a, ssm_a, dt, st, pos, hk=_int(hk, "hk"))


@kernel_op("gdn_rec_opt_f16_gpu", inout=[5], scratch=1)
def _gdn_rec_opt(y, b, a, ssm_a, dt, st, pos, *, hk):
    out = _gdn_rec.__wrapped__(y, b, a, ssm_a, dt, st, pos, hk=hk)
    hv = _static(b.shape[1], "HV")
    return out, TensorType(f32, [y.shape[0], 2 * hk + 2 * hv])  # scratch: per-token norm scales + gates


def gdn_rec_opt_f16_gpu(y, b, a, ssm_a, dt, st, pos, hk=16):
    """gdn_rec_f16_gpu on the opt kernels (q38.gdn_rec v3_NSG: per-token norm scales + gates in a prep kernel, then 4
    lanes per state row reading raw half q / k; the same math, other summation orders)."""
    return _gdn_rec_opt(y, b, a, ssm_a, dt, st, pos, hk=_int(hk, "hk"))


@kernel_op("gdn_core_opt_f16_gpu", inout=[2, 7], scratch=1)
def _gdn_core_opt(x, cw, cs, b, a, ssm_a, dt, ss, z, nw, pos, *, hk, eps):
    # cs f16[3, C] (the linear history) or f16[4, C] (q38.gdn_dec ring: input row q in slot q % 4; otherwise rows 0-2
    # are the linear history)
    _f16(x, cs, rank=2)
    _f32t(cw, "cw", 2)
    _pos(pos)
    check(as_dim(cw.shape[0]) == as_dim(x.shape[1]) and _static(cw.shape[1], "4") == 4, "cw must be f32[C, 4]")
    check(_static(cs.shape[0], "3 or 4") in (3, 4) and as_dim(cs.shape[1]) == as_dim(x.shape[1]),
          "cs must be f16[3 or 4, C]")
    hv = _static(ssm_a.shape[0], "HV")
    if _static(b.shape[1], "HV or 2 HV") == 2 * hv:  # packed [b | a] f16[T, 2 HV] passed as b and a: check as HV wide
        check(_static(a.shape[1], "2 HV") == 2 * hv, "packed: b and a must both be f16[T, 2 HV]")
        b = a = _Shaped(TensorType(f16, [b.shape[0], hv]))
    out = _gdn_rec.__wrapped__(x, b, a, ssm_a, dt, ss, pos, hk=hk)  # y = conv(x) has x's type
    _f16(z, rank=2)
    _f32t(nw, "nw", 1)
    check(_static(nw.shape[0], "128") == 128, "nw must be f32[128]")
    check(as_dim(z.shape[0]) == as_dim(x.shape[0]) and _static(z.shape[1], "HV * 128") == hv * 128,
          "z must be f16[T, HV * 128]")
    c = (2 * hk + hv) * 128
    # scratch (f32 words per row): y f16[C] (C / 2), o f32[HV * 128], norm scales [2 HK], gates [2 HV]
    return TensorType(f16, z.shape), TensorType(f32, [x.shape[0], c // 2 + hv * 128 + 2 * hk + 2 * hv])


def gdn_core_opt_f16_gpu(x, cw, cs, b, a, ssm_a, dt, ss, z, nw, pos, hk=16, eps=1e-6):
    """The Gated DeltaNet core of one layer (opt graph): gdn_conv(x, cw, cs) -> gdn_rec_opt(..., ss) ->
    gdn_gated_norm(., z, nw) in one op (cs, ss in place). T = 1 (q38.gdn_dec 1): two dispatches (conv + norm scales +
    gates per key head; the recurrence step + gated norm per value head); T > 1: conv, prep, the v3 scan, the norm.
    b, a: f16[T, HV] each, or the packed beta | alpha projection f16[T, 2 HV] passed as both (one GEMM)."""
    return _gdn_core_opt(x, cw, cs, b, a, ssm_a, dt, ss, z, nw, pos, hk=_int(hk, "hk"), eps=_float(eps, "eps"))


@kernel_op("gdn_gated_norm_f16_gpu")
def _gdn_gated_norm(o, z, w, *, eps):
    _f32t(o, "o", 2)
    _f16(z, rank=2)
    _f32t(w, "w", 1)
    check(_static(w.shape[0], "128") == 128 and _static(o.shape[1], "C") % 128 == 0, "w f32[128], o f32[R, H * 128]")
    _same(o, z, "z")
    return TensorType(f16, z.shape)


def gdn_gated_norm_f16_gpu(o, z, w, eps=1e-6):
    """Per 128-wide head of o f32[R, H * 128]: f16(o * rsqrt(mean(o^2) + eps) * w * silu(z)) (w f32[128] shared)."""
    return _gdn_gated_norm(o, z, w, eps=_float(eps, "eps"))


@kernel_op("sigmoid_mul_f16_gpu")
def sigmoid_mul_f16_gpu(x, g):
    """f16(x * sigmoid(g)) over f16[R, C] (the gated attention's output gate)."""
    return _binary(x, g)


# ---- Gemma 4 MoE (the 26B-A4B QAT Q4_0 GGUF port, docs/impl-notes/gemma4-26b-port-plan.md G26.7) -------------------


def _router_types(h, w, scale, pes, k):
    _f16(h, rank=2)
    for a, r in ((w, 2), (scale, 1), (pes, 1)):
        check(isinstance(a.type, TensorType) and a.dtype is f32 and a.rank == r, "w, scale, pes must be f32")
    d, e = _static(h.shape[1], "D"), _static(w.shape[0], "E")
    check(as_dim(w.shape[1]) == d and as_dim(scale.shape[0]) == d, "w must be f32[E, D], scale f32[D]")
    check(as_dim(pes.shape[0]) == e, "pes must be f32[E]")
    check(d <= 4096 and e <= 1024 and 1 <= k <= e, "needs D <= 4096, E <= 1024, 1 <= k <= E")
    return TensorType(i32, [h.shape[0], k]), TensorType(f32, [h.shape[0], k])


@kernel_op("moe_router_g4_f32_gpu")
def _moe_router_g4(h, w, scale, pes, *, k, eps):
    return _router_types(h, w, scale, pes, k)


def moe_router_g4_f32_gpu(h, w, scale, pes, k, eps=1e-6):
    """Gemma 4's MoE router on the residual h f16[T, D]: x = h rsqrt(mean(h^2) + eps) scale D^-1/2 (no gain), logits =
    w x in f32 (w f32[E, D], scale f32[D]), the k largest (descending; ties to the lowest index; NaN as -inf), weights =
    softmax over those k logits x pes[id] (pes f32[E], the per-expert scale) -> (ids i32[T, k], wts f32[T, k])."""
    return _moe_router_g4(h, w, scale, pes, k=_int(k, "k"), eps=_float(eps, "eps"))


@kernel_op("moe_router_opt_g4_f32_gpu", scratch=1)
def _moe_router_opt_g4(h, w, scale, pes, *, k, eps):
    ids, wts = _router_types(h, w, scale, pes, k)
    check(_static(h.shape[1], "D") % 128 == 0 and _static(w.shape[0], "E") % 32 == 0 and _static(w.shape[0], "E") <= 256
          and k <= 32, "needs D % 128 == 0, E % 32 == 0, E <= 256, k <= 32")
    return ids, wts, TensorType(f32, [h.shape[0], w.shape[0]])


def moe_router_opt_g4_f32_gpu(h, w, scale, pes, k, eps=1e-6):
    """moe_router_g4_f32_gpu's contract on many threadgroups: a logits pass (one simdgroup per (expert, block of up to 8
    rows); the rms, the scale and D^-1/2 applied in the dot loop: h read once per expert) into a scratch f32[T, E], then
    a top-k pass (one simdgroup per row: butterfly argmax rounds, ties to the lowest index, NaN as -inf). The logits
    round differently from the basic op (f32, other summation order): ids differ only at f32-level ties."""
    return _moe_router_opt_g4(h, w, scale, pes, k=_int(k, "k"), eps=_float(eps, "eps"))


@kernel_op("moe_gemm_q40_f16_gpu")
def _moe_gemm_q40(x, q, scales, ids, *, experts, row0, rows):
    _f16(x, rank=2)
    _f16(scales, rank=2)
    check(isinstance(q.type, TensorType) and q.dtype is u8 and q.rank == 2, "q must be u8[E nt, K / 2]")
    check(isinstance(ids.type, TensorType) and ids.dtype is i32 and ids.rank == 2, "ids must be i32[T, k]")
    kdim, ent = _static(x.shape[1], "K"), _static(q.shape[0], "E nt")
    check(kdim % 32 == 0 and as_dim(q.shape[1]) == kdim // 2 and as_dim(scales.shape[1]) == kdim // 32,
          "q / scales must be u8[E nt, K / 2] / f16[E nt, K / 32] for x f16[R, K]")
    check(as_dim(scales.shape[0]) == ent, "scales must have q's rows")
    check(experts >= 1 and ent % experts == 0 and 0 <= row0 and rows >= 1 and row0 + rows <= ent // experts,
          "q rows must be experts * nt and row0 + rows <= nt")
    t, kk = as_dim(ids.shape[0]), _static(ids.shape[1], "k")
    r = as_dim(x.shape[0])
    check(r == t or r == t * kk, "x must be f16[T, K] (shared by the k slots) or f16[T k, K]")
    return TensorType(f16, [t * kk, rows])


def moe_gemm_q40_f16_gpu(x, q, scales, ids, experts, row0, rows):
    """Expert-indexed Q4_0 GEMM: out[t k + j, n] = x[r] . W_{ids[t, j]}[row0 + n] for the planar Q4_0 experts stacked
    by rows (q u8[E nt, K / 2], scales f16[E nt, K / 32]; expert e = rows e nt .. (e + 1) nt - 1), r = t when x is
    f16[T, K] (one input for the k slots) or t k + j when x is f16[T k, K] -> f16[T k, rows] (f32 accumulation, one
    rounding). row0 / rows pick a row range of every expert (gate / up halves of a stacked gate_up)."""
    return _moe_gemm_q40(x, q, scales, ids, experts=_int(experts, "experts"), row0=_int(row0, "row0"),
                         rows=_int(rows, "rows"))


@kernel_op("moe_gateup_geglu_q40_f16_gpu")
def _moe_gateup_geglu_q40(x, q, scales, ids, *, experts):
    _f16(x, rank=2)
    _f16(scales, rank=2)
    check(isinstance(q.type, TensorType) and q.dtype is u8 and q.rank == 2, "q must be u8[E 2F, K / 2]")
    check(isinstance(ids.type, TensorType) and ids.dtype is i32 and ids.rank == 2, "ids must be i32[T, k]")
    kdim, ent = _static(x.shape[1], "K"), _static(q.shape[0], "E 2F")
    check(kdim % 32 == 0 and as_dim(q.shape[1]) == kdim // 2 and as_dim(scales.shape[1]) == kdim // 32,
          "q / scales must be u8[E 2F, K / 2] / f16[E 2F, K / 32] for x f16[R, K]")
    check(as_dim(scales.shape[0]) == ent, "scales must have q's rows")
    check(experts >= 1 and ent % (2 * experts) == 0, "q rows must be experts * 2F")
    t, kk = as_dim(ids.shape[0]), _static(ids.shape[1], "k")
    r = as_dim(x.shape[0])
    check(r == t or r == t * kk, "x must be f16[T, K] (shared by the k slots) or f16[T k, K]")
    return TensorType(f16, [t * kk, ent // (2 * experts)])


def moe_gateup_geglu_q40_f16_gpu(x, q, scales, ids, experts):
    """Expert gate_up + GeGLU: out[t k + j, n] = gelu_tanh(g) u with g = x[r] . W_e[n], u = x[r] . W_e[F + n],
    e = ids[t, j], for planar Q4_0 experts stacked by rows (q u8[E 2F, K / 2], scales f16[E 2F, K / 32]; gate rows
    0 .. F - 1, up rows F .. 2F - 1 of each expert); r = t (x f16[T, K]) or t k + j (x f16[T k, K]) -> f16[T k, F]
    (f32 accumulation, GeGLU in f32, one rounding). Options: moe.gu_nr."""
    return _moe_gateup_geglu_q40(x, q, scales, ids, experts=_int(experts, "experts"))


@kernel_op("moe_down_combine_q40_f16_gpu")
def _moe_down_combine_q40(e, q, scales, ids, wts, *, experts):
    _f16(e, rank=2)
    _f16(scales, rank=2)
    check(isinstance(q.type, TensorType) and q.dtype is u8 and q.rank == 2, "q must be u8[E N, F / 2]")
    check(isinstance(ids.type, TensorType) and ids.dtype is i32 and ids.rank == 2, "ids must be i32[T, k]")
    check(isinstance(wts.type, TensorType) and wts.dtype is f32 and wts.rank == 2, "wts must be f32[T, k]")
    fdim, ent = _static(e.shape[1], "F"), _static(q.shape[0], "E N")
    check(fdim % 32 == 0 and as_dim(q.shape[1]) == fdim // 2 and as_dim(scales.shape[1]) == fdim // 32,
          "q / scales must be u8[E N, F / 2] / f16[E N, F / 32] for e f16[T k, F]")
    check(as_dim(scales.shape[0]) == ent, "scales must have q's rows")
    check(experts >= 1 and ent % experts == 0, "q rows must be experts * N")
    t, kk = as_dim(ids.shape[0]), _static(ids.shape[1], "k")
    check(as_dim(e.shape[0]) == t * kk, "e must be f16[T k, F]")
    check(as_dim(wts.shape[0]) == t and _static(wts.shape[1], "k") == kk, "wts must be f32[T, k] like ids")
    return TensorType(f16, [t, ent // experts])


def moe_down_combine_q40_f16_gpu(e, q, scales, ids, wts, experts):
    """Expert down + weighted combine: out[t, n] = sum_j wts[t, j] (e[t k + j] . Wd_{ids[t, j]}[n]) for planar Q4_0
    experts stacked by rows (q u8[E N, F / 2], scales f16[E N, F / 32]) -> f16[T, N] (f32 accumulation over the k F
    products, one rounding; the per-expert outputs are never rounded). Options: moe.dn_nr."""
    return _moe_down_combine_q40(e, q, scales, ids, wts, experts=_int(experts, "experts"))


@kernel_op("moe_postnorm3_add_rms_g4_f16_gpu")
def _moe_postnorm3_add_rms_g4(a, g1, b, g2, g, res, gn, *, eps, s):
    _f16(a, b, res, rank=2)
    _f16(g1, g2, g, gn, rank=1)
    c = as_dim(a.shape[1])
    check(all(as_dim(v.shape[0]) == c for v in (g1, g2, g, gn)), "g1, g2, g, gn must be f16[C]")
    check(all(as_dim(v.shape[0]) == as_dim(a.shape[0]) and as_dim(v.shape[1]) == c for v in (b, res)),
          "b, res must be f16[R, C] like a")
    return TensorType(f16, a.shape), TensorType(f16, a.shape)


def moe_postnorm3_add_rms_g4_f16_gpu(a, g1, b, g2, g, res, gn, eps=1e-6, s=1.0):
    """The Gemma 4 MoE layer tail in one kernel: m = rmsnorm_g4(a, g1) + rmsnorm_g4(b, g2) (f16 add), then
    (h, y) = postnorm_add_rms_g4(m, g, res, gn, eps, s); bit-identical to the separate ops. a = the dense MLP's down
    output, b = the experts' combined output, res = the residual."""
    return _moe_postnorm3_add_rms_g4(a, g1, b, g2, g, res, gn, eps=_float(eps, "eps"), s=_float(s, "s"))


@kernel_op("moe_experts_q40_f16_gpu", scratch=3)
def _moe_experts_q40(x, gu_q, gu_s, dn_q, dn_s, ids, wts, *, experts):
    _f16(x, gu_s, dn_s, rank=2)
    check(all(isinstance(v.type, TensorType) and v.dtype is u8 and v.rank == 2 for v in (gu_q, dn_q)),
          "gu_q / dn_q must be u8 matrices")
    check(isinstance(ids.type, TensorType) and ids.dtype is i32 and ids.rank == 2, "ids must be i32[T, k]")
    check(isinstance(wts.type, TensorType) and wts.dtype is f32 and wts.rank == 2, "wts must be f32[T, k]")
    kdim, gent = _static(x.shape[1], "K"), _static(gu_q.shape[0], "E 2F")
    nent, fdim = _static(dn_q.shape[0], "E N"), 2 * _static(dn_q.shape[1], "F / 2")
    check(experts >= 1 and gent == experts * 2 * fdim and nent % experts == 0,
          "gate_up rows must be experts * 2F and down rows experts * N")
    check(kdim % 32 == 0 and fdim % 32 == 0 and as_dim(gu_q.shape[1]) == kdim // 2
          and as_dim(gu_s.shape[0]) == gent and as_dim(gu_s.shape[1]) == kdim // 32
          and as_dim(dn_s.shape[0]) == nent and as_dim(dn_s.shape[1]) == fdim // 32,
          "planar Q4_0 experts: gu u8[E 2F, K / 2] + f16[E 2F, K / 32], dn u8[E N, F / 2] + f16[E N, F / 32]")
    t, kk = as_dim(ids.shape[0]), _static(ids.shape[1], "k")
    check(as_dim(x.shape[0]) == t, "x must be f16[T, K] (the input shared by a token's k slots)")
    check(as_dim(wts.shape[0]) == t and _static(wts.shape[1], "k") == kk, "wts must be f32[T, k] like ids")
    n = nent // experts
    return (TensorType(f16, [t, n]), TensorType(f16, [t * kk, fdim]), TensorType(f16, [t * kk, n]),
            TensorType(i32, [t, 12 * kk]))


def moe_experts_q40_f16_gpu(x, gu_q, gu_s, dn_q, dn_s, ids, wts, experts):
    """The routed experts of a MoE block: out[t] = sum_j wts[t, j] down_e(gelu_tanh(gate_e x[t]) up_e x[t]),
    e = ids[t, j], for planar Q4_0 experts ([gate ; up] u8[E 2F, K / 2] + f16[E 2F, K / 32]; down u8[E N, F / 2] +
    f16[E N, F / 32]) -> f16[T, N]. Few tokens (< moe.grouped_min_t): the expert GEMVs (moe_gateup_geglu_q40 +
    moe_down_combine_q40). More: a routing map (slots sorted by expert, tiles of moe.grouped_bm rows) and grouped
    weight-stationary GEMMs (each expert's weights read once per tile), the per-expert outputs rounded to f16, then
    the weighted sum (moe_wsum)."""
    return _moe_experts_q40(x, gu_q, gu_s, dn_q, dn_s, ids, wts, experts=_int(experts, "experts"))


@kernel_op("moe_dense_gateup_geglu_q40_f16_gpu")
def _moe_dense_gateup_geglu_q40(xd, xe, q, scales, ids, dq, ds, *, experts):
    _f16(xd, xe, scales, ds, rank=2)
    check(all(isinstance(v.type, TensorType) and v.dtype is u8 and v.rank == 2 for v in (q, dq)), "q / dq must be u8")
    check(isinstance(ids.type, TensorType) and ids.dtype is i32 and ids.rank == 2, "ids must be i32[T, k]")
    kdim, ent, dn = _static(xd.shape[1], "K"), _static(q.shape[0], "E 2F"), _static(dq.shape[0], "2 Fd")
    check(as_dim(xe.shape[1]) == kdim and kdim % 32 == 0 and all(as_dim(v.shape[1]) == kdim // 2 for v in (q, dq))
          and all(as_dim(v.shape[1]) == kdim // 32 for v in (scales, ds)), "planar Q4_0 [rows, K / 2] + f16[rows, K / 32]")
    check(as_dim(scales.shape[0]) == ent and as_dim(ds.shape[0]) == dn and dn % 2 == 0, "scales must have q's rows")
    check(experts >= 1 and ent % (2 * experts) == 0, "expert rows must be experts * 2F")
    t, kk = as_dim(ids.shape[0]), _static(ids.shape[1], "k")
    check(as_dim(xd.shape[0]) == t and as_dim(xe.shape[0]) == t, "xd / xe must be f16[T, K]")
    return TensorType(f16, [t, dn // 2]), TensorType(f16, [t * kk, ent // (2 * experts)])


def moe_dense_gateup_geglu_q40_f16_gpu(xd, xe, q, scales, ids, dq, dscales, experts):
    """The dense MLP's gate_up + GeGLU and the routed experts' (moe_gateup_geglu_q40_f16_gpu) in ONE grid (the decode
    graph: the 6.7 MB dense GEMV rides in the 17.8 MB experts' dispatch): (m f16[T, Fd] = gelu_tanh(xd Wg^T) (xd Wu^T)
    for the dense [gate ; up] Q4_0 dq u8[2 Fd, K / 2] + f16[2 Fd, K / 32], e f16[T k, F] as moe_gateup_geglu_q40 on
    xe). Options: moe.gu_nr (4 runs as 2)."""
    return _moe_dense_gateup_geglu_q40(xd, xe, q, scales, ids, dq, dscales, experts=_int(experts, "experts"))


@kernel_op("moe_dense_down_combine_q40_f16_gpu")
def _moe_dense_down_combine_q40(e, q, scales, ids, wts, m, dq, ds, *, experts):
    _f16(e, scales, m, ds, rank=2)
    check(all(isinstance(v.type, TensorType) and v.dtype is u8 and v.rank == 2 for v in (q, dq)), "q / dq must be u8")
    check(isinstance(ids.type, TensorType) and ids.dtype is i32 and ids.rank == 2, "ids must be i32[T, k]")
    check(isinstance(wts.type, TensorType) and wts.dtype is f32 and wts.rank == 2, "wts must be f32[T, k]")
    fdim, ent, fd = _static(e.shape[1], "F"), _static(q.shape[0], "E N"), _static(m.shape[1], "Fd")
    check(fdim % 32 == 0 and fd % 32 == 0 and as_dim(q.shape[1]) == fdim // 2 and as_dim(scales.shape[1]) == fdim // 32
          and as_dim(dq.shape[1]) == fd // 2 and as_dim(ds.shape[1]) == fd // 32, "planar Q4_0 shapes")
    check(experts >= 1 and ent % experts == 0 and as_dim(scales.shape[0]) == ent, "expert rows must be experts * N")
    n = ent // experts
    check(as_dim(dq.shape[0]) == n and as_dim(ds.shape[0]) == n, "dense down must have N rows")
    t, kk = as_dim(ids.shape[0]), _static(ids.shape[1], "k")
    check(as_dim(e.shape[0]) == t * kk and as_dim(m.shape[0]) == t, "e f16[T k, F], m f16[T, Fd]")
    check(as_dim(wts.shape[0]) == t and _static(wts.shape[1], "k") == kk, "wts must be f32[T, k] like ids")
    return TensorType(f16, [t, n]), TensorType(f16, [t, n])


def moe_dense_down_combine_q40_f16_gpu(e, q, scales, ids, wts, m, dq, dscales, experts):
    """moe_down_combine_q40_f16_gpu and the dense MLP's down projection (m @ Wd^T, Wd Q4_0 dq u8[N, Fd / 2] + f16[N,
    Fd / 32]) in ONE grid (each simdgroup's lanes run the experts' blocks then the dense row's): (d_experts f16[T, N],
    d_dense f16[T, N]), each accumulated in f32 and rounded once. Options: moe.dn_nr (4 runs as 2)."""
    return _moe_dense_down_combine_q40(e, q, scales, ids, wts, m, dq, dscales, experts=_int(experts, "experts"))


@kernel_op("moe_postnorm_add_rms2_g4_f16_gpu")
def _moe_postnorm_add_rms2_g4(x, g, res, g1, g2, *, eps):
    _f16(x, res, rank=2)
    _f16(g, g1, g2, rank=1)
    c = as_dim(x.shape[1])
    check(all(as_dim(v.shape[0]) == c for v in (g, g1, g2)), "g, g1, g2 must be f16[C]")
    check(as_dim(res.shape[0]) == as_dim(x.shape[0]) and as_dim(res.shape[1]) == c, "res must be f16[R, C] like x")
    return TensorType(f16, x.shape), TensorType(f16, x.shape), TensorType(f16, x.shape)


def moe_postnorm_add_rms2_g4_f16_gpu(x, g, res, g1, g2, eps=1e-6):
    """postnorm_add_rms_g4 with two next norms: (h, y1, y2), h = half(res + rmsnorm_g4(x, g)), y1 = rmsnorm_g4(h, g1),
    y2 = rmsnorm_g4(h, g2); bit-identical to postnorm_add_rms_g4 + rmsnorm_g4 (the MoE layer's dense ln2 and experts'
    ln2b norms of the same residual)."""
    return _moe_postnorm_add_rms2_g4(x, g, res, g1, g2, eps=_float(eps, "eps"))


@kernel_op("moe_wsum_f16_gpu")
def moe_wsum_f16_gpu(y, wts):
    """out[t, n] = sum_j wts[t, j] y[t k + j, n] (f32 in j order, one rounding) for y f16[T k, N], wts f32[T, k] ->
    f16[T, N]: the MoE block's weighted sum over the selected experts."""
    _f16(y, rank=2)
    check(isinstance(wts.type, TensorType) and wts.dtype is f32 and wts.rank == 2, "wts must be f32[T, k]")
    kk = _static(wts.shape[1], "k")
    check(as_dim(y.shape[0]) == as_dim(wts.shape[0]) * kk, "y must be f16[T k, N]")
    return TensorType(f16, [wts.shape[0], y.shape[1]])


# --- wav2vec2 (wav2vec2-base-960h CTC port, docs/impl-notes/wav2vec2-port-plan.md; kernels/gpu/wav2vec2_*.metal) ------


@kernel_op("w2v_normalize_f32_gpu")
def _w2v_normalize(x, *, eps):
    check(isinstance(x.type, TensorType) and x.dtype is f32 and x.rank == 1, "x must be f32[N]")
    return TensorType(f32, x.shape)


@kernel_op("w2v_normalize_mt_f32_gpu", scratch=1)
def _w2v_normalize_mt(x, *, eps):
    check(isinstance(x.type, TensorType) and x.dtype is f32 and x.rank == 1, "x must be f32[N]")
    return TensorType(f32, x.shape), TensorType(f32, [512])


def w2v_normalize_mt_f32_gpu(x, eps=1e-7):
    """w2v_normalize_f32_gpu over many threadgroups (the same two-pass statistics; per-threadgroup partials in a
    512-float scratch)."""
    return _w2v_normalize_mt(x, eps=_float(eps, "eps"))


def w2v_normalize_f32_gpu(x, eps=1e-7):
    """The wav2vec2 processor's per-waveform normalization: (x - mean(x)) / sqrt(var(x) + eps) over f32[N] (population
    variance, f32 statistics, two passes) -> f32[N]."""
    return _w2v_normalize(x, eps=_float(eps, "eps"))


def _f32_2d(*ts, what):
    for t in ts:
        check(isinstance(t.type, TensorType) and t.dtype is f32 and t.rank == 2, f"{what} must be f32[rows, cols]")


# wav2vec2 keeps every activation f32 (weights f16): one frame of real speech is chaotic enough that f16 activations
# anywhere blow its logits up by > 1 (docs/impl-notes/wav2vec2-port-plan.md "Correctness").


@kernel_op("w2v_conv1d_f32_gpu")
def _w2v_conv1d(x, w, b, *, groups, pad, stride, trim):
    _f32_2d(x, what="x")
    _f16(w, rank=3)
    _f16(b, rank=1)
    ci, co, cg, k = (_static(d, n) for d, n in ((x.shape[1], "Ci"), (w.shape[0], "Co"), (w.shape[1], "Ci / groups"),
                                                (w.shape[2], "K")))
    check(groups >= 1 and ci == cg * groups and co % groups == 0, "w must be f16[Co, Ci / groups, K]")
    check(stride >= 1 and pad >= 0 and trim >= 0, "stride >= 1, pad >= 0, trim >= 0")
    check(_static(b.shape[0], "Co") == co, "b must be f16[Co]")
    lo = (as_dim(x.shape[0]) + 2 * pad - k) // stride + 1 - trim
    return TensorType(f32, [lo, co])


def w2v_conv1d_f32_gpu(x, w, b, stride=1, pad=0, groups=1, trim=0):
    """Time-major Conv1d: x f32[L, Ci], w f16[Co, Ci / groups, K] (PyTorch layout), b f16[Co] (zeros for a bias-free
    conv) -> f32[Lo, Co], Lo = (L + 2 pad - K) // stride + 1 - trim (trim drops the last frames: wav2vec2's SamePad);
    zero padding, f32 accumulation."""
    return _w2v_conv1d(x, w, b, groups=_int(groups, "groups"), pad=_int(pad, "pad"),
                       stride=_int(stride, "stride"), trim=_int(trim, "trim"))


def _w2v_norm_rule(x, g, b):
    _f32_2d(x, what="x")
    _f16(g, b, rank=1)
    c = _static(x.shape[1], "C")
    check(_static(g.shape[0], "C") == c and _static(b.shape[0], "C") == c, "g, b must be f16[C]")
    return TensorType(f32, x.shape)


@kernel_op("w2v_groupnorm_time_f32_gpu")
def _w2v_groupnorm_time(x, g, b, *, eps):
    return _w2v_norm_rule(x, g, b)


def w2v_groupnorm_time_f32_gpu(x, g, b, eps=1e-5):
    """GroupNorm with one group per channel over time-major f32[T, C]: per channel the mean / population variance over
    the T rows, (x - mean) / sqrt(var + eps) * g + b -> f32 (wav2vec2's first conv layer)."""
    return _w2v_groupnorm_time(x, g, b, eps=_float(eps, "eps"))


@kernel_op("w2v_layernorm_f32_gpu")
def _w2v_layernorm(x, g, b, *, eps):
    return _w2v_norm_rule(x, g, b)


def w2v_layernorm_f32_gpu(x, g, b, eps=1e-5):
    """LayerNorm over the last axis of x f32[T, C], g, b f16[C]: mean / population variance (two passes) -> f32."""
    return _w2v_layernorm(x, g, b, eps=_float(eps, "eps"))


@kernel_op("w2v_gelu_f32_gpu")
def w2v_gelu_f32_gpu(x):
    """Exact-erf GELU on f32 (any shape) -> f32."""
    check(isinstance(x.type, TensorType) and x.dtype is f32, "x must be f32")
    return TensorType(f32, x.shape)


@kernel_op("w2v_gemm_bias_f32_gpu")
def _w2v_gemm_bias(x, w, b):
    _f32_2d(x, what="x")
    _f16(w, rank=2)
    _f16(b, rank=1)
    k, n = _static(w.shape[0], "K"), _static(w.shape[1], "N")
    check(_static(x.shape[1], "K") == k and _static(b.shape[0], "N") == n, "x f32[M, K], w f16[K, N], b f16[N]")
    return TensorType(f32, [x.shape[0], n])


def w2v_gemm_bias_f32_gpu(x, w, b):
    """x f32[M, K] @ w f16[K, N] + b f16[N] -> f32[M, N] (f32 accumulation)."""
    return _w2v_gemm_bias(x, w, b)


@kernel_op("w2v_attention_f32_gpu")
def _w2v_attention(q, k, v, *, heads):
    _f32_2d(q, k, v, what="q, k, v")
    c = _static(q.shape[1], "C")
    check(all(_static(t.shape[1], "C") == c for t in (k, v)) and heads >= 1 and c % heads == 0 and c // heads <= 128,
          "q, k, v [T, C], C = heads x head_dim (<= 128)")
    check(as_dim(k.shape[0]) == as_dim(q.shape[0]) and as_dim(v.shape[0]) == as_dim(q.shape[0]), "q, k, v: T rows")
    return TensorType(f32, v.shape)


def w2v_attention_f32_gpu(q, k, v, heads=12):
    """Full bidirectional multi-head attention over all T rows (no mask, no window), all f32 [T, C], scale
    1 / sqrt(C / heads), online softmax -> f32[T, C]."""
    return _w2v_attention(q, k, v, heads=_int(heads, "heads"))


@kernel_op("w2v_ctc_head_f32_gpu")
def _w2v_ctc_head(h, w, b):
    _f32_2d(h, what="h")
    _f16(w, rank=2)
    _f16(b, rank=1)
    k, v = _static(w.shape[0], "K"), _static(w.shape[1], "V")
    check(_static(h.shape[1], "K") == k and _static(b.shape[0], "V") == v and v <= 32, "h f32[T, K], w f16[K, V <= 32]")
    return TensorType(f32, [h.shape[0], v]), TensorType(f32, [h.shape[0], v])


def w2v_ctc_head_f32_gpu(h, w, b):
    """CTC head: logits = h @ w + b (h f32[T, K], f32 accumulation), log_probs = log_softmax(logits) over the V <= 32
    classes (natural log) -> (logits f32[T, V], log_probs f32[T, V])."""
    return _w2v_ctc_head(h, w, b)


@kernel_op("w2v_ctc_head_mma_f32_gpu")
def _w2v_ctc_head_mma(h, w, b):
    k, v = _static(w.shape[0], "K"), _static(w.shape[1], "V")
    check(v == 32 and k % 32 == 0, "w2v_ctc_head_mma: 32 classes, K a multiple of 32")
    _f32_2d(h, what="h")
    _f16(w, rank=2)
    _f16(b, rank=1)
    check(_static(h.shape[1], "K") == k and _static(b.shape[0], "V") == v, "h f32[T, K], w f16[K, 32], b f16[32]")
    return TensorType(f32, [h.shape[0], v]), TensorType(f32, [h.shape[0], v])


@kernel_op("w2v_ln_rows_f32_gpu")
def _w2v_ln_rows(x, g, b, *, eps):
    _f32_2d(x, what="x")
    c = _static(x.shape[1], "C")
    check(c in (512, 768), "x must be f32[R, 768 | 512]")
    for v in (g, b):
        check(isinstance(v.type, TensorType) and v.dtype is f32 and v.rank == 1 and _static(v.shape[0], "C") == c,
              "g, b must be f32[C]")
    return TensorType(f32, x.shape)


def w2v_ln_rows_f32_gpu(x, g, b, eps=1e-5):
    """LayerNorm over the last dim of f32[R, C], C 768 or 512,, one simdgroup per row (runtime setting w2v.ln_simd)."""
    return _w2v_ln_rows(x, g, b, eps=float(eps))


def w2v_ctc_head_mma_f32_gpu(h, w, b):
    """The CTC head on simdgroup matrices (8 frames per threadgroup, K split over 4 simdgroups): same contract as
    w2v_ctc_head_f32_gpu, V = 32 (wav2vec2's vocabulary), K a multiple of 32."""
    return _w2v_ctc_head_mma(h, w, b)


# --- wav2vec2 optimized graph (kernels/gpu/wav2vec2_opt.metal + the steel GEMM tiles; plan "Fusion plan") ---------

W2V_C0_ROWS = 64  # conv0's statistics chunk (kW2vC0Rows in wav2vec2_opt.metal)


@kernel_op("w2v_conv0_stats_f32_gpu")
def _w2v_conv0_stats(x, w, *, stride):
    check(isinstance(x.type, TensorType) and x.dtype is f32 and x.rank == 1, "x must be f32[N]")
    _f32_2d(w, what="w")
    c, k = _static(w.shape[0], "C"), _static(w.shape[1], "K")
    check(c <= 1024 and k <= 16 and 1 <= stride <= 8, "C <= 1024, K <= 16, 1 <= stride <= 8")
    l0 = (as_dim(x.shape[0]) - k) // stride + 1
    return TensorType(f32, [l0, c]), TensorType(f32, [ceildiv(l0, W2V_C0_ROWS), c, 2])


def w2v_conv0_stats_f32_gpu(x, w, stride=5):
    """wav2vec2's first conv (Ci 1, no bias): x f32[N], w f32[C, K] -> (y f32[L0, C], L0 = (N - K) // stride + 1;
    per-64-row-chunk, per-channel (mean, M2) f32[chunks, C, 2] for the GroupNorm)."""
    return _w2v_conv0_stats(x, w, stride=_int(stride, "stride"))


@kernel_op("w2v_gn_affine_f32_gpu")
def _w2v_gn_affine(y, stats, g, b, *, eps):
    _f32_2d(y, what="y")
    check(isinstance(stats.type, TensorType) and stats.dtype is f32 and stats.rank == 3, "stats must be f32[n, C, 2]")
    c = _static(y.shape[1], "C")
    for t in (g, b):
        check(isinstance(t.type, TensorType) and t.dtype is f32 and t.rank == 1 and _static(t.shape[0], "C") == c,
              "g, b must be f32[C]")
    return TensorType(f32, [3, c])


def w2v_gn_affine_f32_gpu(y, stats, g, b, eps=1e-5):
    """Merges conv0's chunk statistics per channel (population variance over y's rows; y itself is not read) ->
    f32[3, C] = (mean, g / sqrt(var + eps), b)."""
    return _w2v_gn_affine(y, stats, g, b, eps=_float(eps, "eps"))


@kernel_op("w2v_gn_gelu_f32_gpu")
def w2v_gn_gelu_f32_gpu(y, affine):
    """gelu_erf((y - mean) * scale + b) per channel: y f32[L, C] (C % 4 == 0), affine f32[3, C] -> f32[L, C]."""
    _f32_2d(y, affine, what="y, affine")
    check(_static(y.shape[1], "C") % 4 == 0, "C % 4 == 0")
    return TensorType(f32, y.shape)


def _w2v_conv_gemm_type(x, w, k, stride):
    _f32_2d(x, what="x")
    check(isinstance(w.type, TensorType) and w.dtype is f16 and w.rank == 2, "w must be f16[k Ci, Co] (f16-exact weights)")
    ci, co = _static(x.shape[1], "Ci"), _static(w.shape[1], "Co")
    check(_static(w.shape[0], "k Ci") == k * ci and stride >= 1, "w must be f32[k Ci, Co] ((k, ci) rows)")
    return TensorType(f32, [(as_dim(x.shape[0]) - k) // stride + 1, co])


@kernel_op("w2v_conv_gemm_f32_gpu")
def _w2v_conv_gemm(x, w, *, k, stride):
    return _w2v_conv_gemm_type(x, w, k, stride)


def w2v_conv_gemm_f32_gpu(x, w, k, stride):
    """gelu_erf(conv1d(x)) for time-major x f32[L, Ci], no padding, no bias, as one GEMM over overlapping windows
    (row t = x[t stride : t stride + k] flattened, lda = stride Ci): w f16[k Ci, Co] (f16-exact) -> f32[(L - k) // stride + 1, Co]."""
    return _w2v_conv_gemm(x, w, k=_int(k, "k"), stride=_int(stride, "stride"))


def _w2v_gemm_type(x, w, b, res, act):
    _f32_2d(x, what="x")
    check(isinstance(w.type, TensorType) and w.dtype is f16 and w.rank == 2, "w must be f16[K, N] (f16-exact weights)")
    check(isinstance(b.type, TensorType) and b.dtype is f32 and b.rank == 1, "b must be f32[N]")
    check(_static(w.shape[0], "K") == _static(x.shape[1], "K") and act in (0, 1), "x f32[M, K], w [K, N], act 0 / 1")
    if res is not None:
        _f32_2d(res, what="res")
    return TensorType(f32, [x.shape[0], w.shape[1]])


@kernel_op("w2v_gemm_f32_gpu")
def _w2v_gemm(x, w, b, *, act):
    return _w2v_gemm_type(x, w, b, None, act)


@kernel_op("w2v_gemm_res_f32_gpu")
def _w2v_gemm_res(x, w, b, res, *, act):
    return _w2v_gemm_type(x, w, b, res, act)


@kernel_op("w2v_gemm_f16o_gpu")
def _w2v_gemm_f16o(x, w, b, *, act):
    t = _w2v_gemm_type(x, w, b, None, act)
    return TensorType(f16, t.shape)


def w2v_gemm_f32_gpu(x, w, b, residual=None, act=None, out_f16=False):
    """x f32[M, K] @ w[K, N] + b f32[N], then exact GELU (act="gelu_erf") or + residual f32[M, N]: the W2V GEMM family
    (tile per shape; runtime setting w2v.gemm). w f16 (the checkpoint's f16-exact weights: f16 B tiles, f32 math).
    out_f16: the result is rounded to f16 (the qkv projection feeding w2v_flash_attn_gpu; no residual)."""
    a = {None: 0, "gelu_erf": 1}[act]
    if out_f16:
        check(residual is None, "w2v_gemm_f32_gpu: out_f16 has no residual form")
        return _w2v_gemm_f16o(x, w, b, act=a)
    if residual is not None:
        check(a == 0, "w2v_gemm_f32_gpu: GELU and residual are exclusive")
        return _w2v_gemm_res(x, w, b, residual, act=0)
    return _w2v_gemm(x, w, b, act=a)


@kernel_op("w2v_group_pad_f32_gpu")
def _w2v_group_pad(x, *, groups, pad):
    _f32_2d(x, what="x")
    c = _static(x.shape[1], "C")
    check(groups >= 1 and c % groups == 0 and pad >= 0, "C % groups == 0, pad >= 0")
    return TensorType(f32, [groups, as_dim(x.shape[0]) + 2 * pad, c // groups])


def w2v_group_pad_f32_gpu(x, groups, pad):
    """x f32[T, C] -> group-major, zero-padded f32[groups, T + 2 pad, C / groups]."""
    return _w2v_group_pad(x, groups=_int(groups, "groups"), pad=_int(pad, "pad"))


W2V_POS_SPLITS = 4  # partials allocated for the largest split-K count (posSplits in wav2vec2_gpu.cpp)


def _f32r(*xs, rank):
    for x in xs:
        check(isinstance(x.type, TensorType) and x.dtype is f32 and x.rank == rank, f"expected f32 rank-{rank} operands")


@kernel_op("w2v_pos_partial_f32_gpu")
def _w2v_pos_partial(xg, v, scale, *, k):
    _f32r(xg, rank=3)
    _f16(v, rank=3)
    _f32r(scale, rank=1)
    groups, cg = _static(xg.shape[0], "G"), _static(xg.shape[2], "cg")
    check(cg == 48 and k % W2V_POS_SPLITS == 0, "cg 48, k a multiple of 4")
    check(_static(v.shape[0], "G") == groups and _static(v.shape[1], "k cg") == k * cg and _static(v.shape[2], "cg") == cg,
          "v must be f16[G, k cg, cg]")
    check(_static(scale.shape[0], "k") == k, "scale must be f32[k]")
    return TensorType(f32, [W2V_POS_SPLITS, as_dim(xg.shape[1]) - k, groups * cg])


@kernel_op("w2v_pos_reduce_ln_f32_gpu")
def _w2v_pos_reduce_ln(part, bias, h, g, b, *, eps):
    _f32r(part, rank=3)
    _f32r(h, rank=2)
    _f32r(bias, g, b, rank=1)
    check(_static(part.shape[2], "C") == 768 and _static(h.shape[1], "C") == 768, "C must be 768")
    return TensorType(f32, h.shape)


def w2v_pos_ln_f32_gpu(xg, v, scale, bias, h, g, b, k, eps=1e-5):
    """LayerNorm(h + gelu_erf(posconv(xg) + bias)): the grouped positional conv on w2v_group_pad's output as split-K
    partial GEMMs (weight-normed weight = scale[tap] v, v f16-exact, scale f32[k]) + one reduce / GELU / residual /
    LayerNorm pass (runtime setting w2v.pos_splits)."""
    part = _w2v_pos_partial(xg, v, scale, k=_int(k, "k"))
    return _w2v_pos_reduce_ln(part, bias, h, g, b, eps=float(eps))


@kernel_op("w2v_flash_attn_gpu")
def _w2v_flash_attn(qkv, *, heads):
    check(isinstance(qkv.type, TensorType) and qkv.dtype is f16 and qkv.rank == 2, "qkv must be f16[T, 3D]")
    d3 = _static(qkv.shape[1], "3D")
    check(d3 % 3 == 0 and d3 // 3 == 64 * heads, "head_dim must be 64")
    return TensorType(f32, [qkv.shape[0], d3 // 3])


def w2v_flash_attn_gpu(qkv, heads):
    """Full (non-causal) attention over the fused, biased projection qkv f16[T, 3D] (q | k | v; written as f16 by
    w2v_gemm_f32_gpu(..., out_f16=True), the bias in its epilogue), head_dim 64, scale 1 / 8 -> f32[T, D]:
    simdgroup-matrix flash attention with f16 Q / K / V / P fragments and f32 accumulation + softmax (as attention
    kernels do in general; variant per shape: runtime setting w2v.attn)."""
    return _w2v_flash_attn(qkv, heads=_int(heads, "heads"))


# --- Mistral 5 Nano (NemoChonk MXFP4 GGUF, the MN5 port; kernels/gpu/mn5_basic.metal + mn5_gpu.cpp) ---------------------
# Basic ops: one plain kernel per step of models/mn5/reference_gguf.py. The wide residual keeps 3 f32 streams
# [3, T, 3072]; the routed experts are read from a slot pool u8[S, 3342336] (models/mn5/fold.py layout).

MN5_SLOT = 3342336


def _i32t(t, name, rank):
    check(isinstance(t.type, TensorType) and t.dtype is i32 and t.rank == rank, f"{name} must be i32 rank {rank}")


def _mn5_streams(s):
    _f32t(s, "streams", 3)
    check(_static(s.shape[0], "3") == 3 and _static(s.shape[2], "D") == 3072, "streams must be f32[3, T, 3072]")


@kernel_op("mn5_hc_read_f32_gpu")
def _mn5_hc_read(s, r, w, *, eps):
    _mn5_streams(s)
    _f32t(r, "r", 1)
    _f32t(w, "w", 1)
    check(_static(r.shape[0], "3") == 3 and _static(w.shape[0], "D") == 3072, "r f32[3], w f32[3072]")
    return TensorType(f16, [s.shape[1], s.shape[2]])


def mn5_hc_read_f32_gpu(s, r, w, eps=1e-5):
    """Wide-residual read: f16(rms(sum_s r[s] x_s) * w) over the streams s f32[3, T, 3072] -> f16[T, 3072]."""
    return _mn5_hc_read(s, r, w, eps=_float(eps, "eps"))


@kernel_op("mn5_hc_write_f32_gpu", inplace=[0, 0])
def mn5_hc_write_f32_gpu(s, a, w, u):
    """Wide-residual write: x_s' = a[s] x_s + w[s] u (the diagonal mix; a, w f32[3], u f16[T, 3072]) -> f32[3, T,
    3072] (may reuse s's buffer)."""
    _mn5_streams(s)
    _f32t(a, "a", 1)
    _f32t(w, "w", 1)
    _f16(u, rank=2)
    check(as_dim(u.shape[0]) == as_dim(s.shape[1]) and _static(u.shape[1], "D") == 3072, "u must be f16[T, 3072]")
    return TensorType(f32, s.shape)


@kernel_op("mn5_hc_init_f32_gpu")
def mn5_hc_init_f32_gpu(x):
    """The 3 streams = the embedding rows: f16[T, 3072] -> f32[3, T, 3072]."""
    _f16(x, rank=2)
    check(_static(x.shape[1], "D") == 3072, "x must be f16[T, 3072]")
    return TensorType(f32, [3, x.shape[0], x.shape[1]])


@kernel_op("mn5_gdp_rec_f16_gpu", inout=[5], scratch=1)
def mn5_gdp_rec_f16_gpu(y, b, a, ssm_a, dt, st, pos):
    """Gated DeltaProduct recurrence (24 heads, key 128, value 64, 3 Householder steps): y f16[T, 16896] = the conv
    output [q | k (3 steps) | v (3 steps)], b f16[T, 72] (beta logits, step-major), a f16[T, 24] (decay logits) (or
    b = a = one packed f16[T, 96] [beta | alpha], or b = a = the whole packed projection f16[T, 18560]
    [qkv 16896 | beta 72 | alpha 24 | zero 32 | gate 1536]),
    ssm_a, dt f32[24], st f32[1536, 128] in place (pos == 0: from zero) -> o f32[T, 1536] (before the gated norm)."""
    _f16(y, b, a, rank=2)
    _f32t(ssm_a, "ssm_a", 1)
    _f32t(dt, "dt", 1)
    _f32t(st, "st", 2)
    _pos(pos)
    # packed (2026-12-21): b and a the SAME tensor f16[T, 96] = [beta 72 | alpha 24] (one projection, vLLM's in_proj_ba)
    bw, aw = _static(b.shape[1], "BW"), _static(a.shape[1], "AW")
    check(_static(y.shape[1], "W") == 16896 and ((bw == 72 and aw == 24) or (bw == aw and bw in (96, 18560))),
          "y f16[T, 16896], b f16[T, 72] + a f16[T, 24], or b = a = f16[T, 96] [beta | alpha] or f16[T, 18560] "
          "[qkv | beta | alpha | zero 32 | gate]")
    check(_static(st.shape[0], "1536") == 1536 and _static(st.shape[1], "128") == 128, "st must be f32[1536, 128]")
    # scratch: per (token, head) scalars of the batched recurrence (norms, Gram terms, beta, decay; 16 floats)
    return TensorType(f32, [y.shape[0], 1536]), TensorType(f32, [y.shape[0], 384])


@kernel_op("mn5_gated_norm64_f16_gpu")
def _mn5_gated_norm64(o, z, w, *, eps):
    _f32t(o, "o", 2)
    _f16(z, rank=2)
    _f32t(w, "w", 1)
    # z f16[R, C], or wider (a packed projection [... | gate]): its last C columns
    check(as_dim(z.shape[0]) == as_dim(o.shape[0]), "z must have the rows of o")
    check(as_dim(z.shape[1]) == as_dim(o.shape[1]) or (_static(z.shape[1], "Z") >= _static(o.shape[1], "C")
                                                      and _static(z.shape[1], "Z") % 4 == 0), "z must be f16[R, >= C]")
    check(_static(o.shape[1], "C") % 64 == 0 and as_dim(w.shape[0]) == as_dim(o.shape[1]), "C % 64, w f32[C]")
    return TensorType(f16, o.shape)


def mn5_gated_norm64_f16_gpu(o, z, w, eps=1e-5):
    """f16(rms64(o * silu(z)) * w): RMSNorm over each 64-wide group of o f32[R, C] * silu(z f16[R, C]) (z may be wider:
    its last C columns)."""
    return _mn5_gated_norm64(o, z, w, eps=_float(eps, "eps"))


@kernel_op("mn5_relu2c_f16_gpu")
def mn5_relu2c_f16_gpu(x):
    """Clamped squared ReLU: f16(relu(16 tanh(x / 16))^2), elementwise over f16[R, C]."""
    _f16(x, rank=2)
    return TensorType(f16, x.shape)


@kernel_op("mn5_rmsnorm_f32in_gpu")
def _mn5_rmsnorm_f32in(x, w, *, eps):
    _f32t(x, "x", 2)
    _f32t(w, "w", 1)
    check(as_dim(w.shape[0]) == as_dim(x.shape[1]), "w must be f32[C]")
    return TensorType(f16, x.shape)


def mn5_rmsnorm_f32in_gpu(x, w, eps=1e-5):
    """f16(x rsqrt(mean(x^2) + eps) w) over the rows of x f32[R, C]."""
    return _mn5_rmsnorm_f32in(x, w, eps=_float(eps, "eps"))


@kernel_op("mn5_layernorm_f16_gpu")
def _mn5_layernorm(x, w, b, *, eps):
    _f16(x, rank=2)
    _f32t(w, "w", 1)
    _f32t(b, "b", 1)
    check(as_dim(w.shape[0]) == as_dim(x.shape[1]) and as_dim(b.shape[0]) == as_dim(x.shape[1]), "w, b f32[C]")
    return TensorType(f16, x.shape)


def mn5_layernorm_f16_gpu(x, w, b, eps=1e-6):
    """LayerNorm with weight and bias over the rows of x f16[R, C] -> f16."""
    return _mn5_layernorm(x, w, b, eps=_float(eps, "eps"))


@kernel_op("mn5_router_f32_gpu")
def _mn5_router(x, w, bias, *, scale):
    _f16(x, rank=2)
    _f32t(w, "w", 2)
    _f32t(bias, "bias", 1)
    check(_static(x.shape[1], "D") == 3072 and _static(w.shape[0], "E") == 512 and _static(w.shape[1], "D") == 3072
          and _static(bias.shape[0], "E") == 512, "x f16[T, 3072], w f32[512, 3072], bias f32[512]")
    return TensorType(i32, [x.shape[0], 10]), TensorType(f32, [x.shape[0], 10])


def mn5_router_f32_gpu(x, w, bias, scale=3.16):
    """Sigmoid router: p = sigmoid(x w^T) (f32), the 10 best of p + bias (ties: lower id), weights = p / sum * scale
    -> (ids i32[T, 10], wts f32[T, 10])."""
    return _mn5_router(x, w, bias, scale=_float(scale, "scale"))


def _mn5_pool(pool):
    check(isinstance(pool.type, TensorType) and pool.dtype is u8 and pool.rank == 2
          and _static(pool.shape[1], "slot") == MN5_SLOT, f"pool must be u8[S, {MN5_SLOT}]")


def _mn5_up_rule(z, pool, slots):
    _f16(z, rank=2)
    _mn5_pool(pool)
    _i32t(slots, "slots", 2)
    check(_static(z.shape[1], "768") == 768 and _static(slots.shape[1], "10") == 10
          and as_dim(slots.shape[0]) == as_dim(z.shape[0]), "z f16[T, 768], slots i32[T, 10]")
    return TensorType(f16, [z.shape[0], 40960])


@kernel_op("mn5_moe_up_f16_gpu")
def mn5_moe_up_f16_gpu(z, pool, slots):
    """Routed experts, up + clamped relu^2: h[t, k] = relu2c(up_{slots[t, k]} z[t]) for z f16[T, 768], slots i32[T, 10]
    (pool slot ids) -> f16[T, 10 * 4096]."""
    return _mn5_up_rule(z, pool, slots)


def _mn5_down_rule(h, pool, slots, wts):
    _f16(h, rank=2)
    _mn5_pool(pool)
    _i32t(slots, "slots", 2)
    _f32t(wts, "wts", 2)
    check(_static(h.shape[1], "40960") == 40960, "h must be f16[T, 10 * 4096]")
    return TensorType(f32, [h.shape[0], 768])


@kernel_op("mn5_moe_down_f16_gpu")
def mn5_moe_down_f16_gpu(h, pool, slots, wts):
    """Routed experts, down + weighted sum: y[t] = sum_k wts[t, k] down_{slots[t, k]} h[t, k] -> f32[T, 768]."""
    return _mn5_down_rule(h, pool, slots, wts)


@kernel_op("mn5_kvi_write_f16_gpu", inout=[3, 4, 5])
def _mn5_kvi_write(kvi, w, b, kc, vc, ikc, pos, *, eps):
    _f16(kvi, kc, vc, ikc, rank=2)
    _f32t(w, "w", 1)
    _f32t(b, "b", 1)
    _pos(pos)
    check(_static(kvi.shape[1], "640") in (640, 4736) and as_dim(kc.shape[1]) == 256 and as_dim(vc.shape[1]) == 256
          and as_dim(ikc.shape[1]) == 128 and as_dim(w.shape[0]) == 128 and as_dim(b.shape[0]) == 128
          and as_dim(kc.shape[0]) == as_dim(vc.shape[0]) == as_dim(ikc.shape[0]),
          "kvi f16[T, 640] (or the packed [q | k | v | ik] f16[T, 4736]), kc / vc f16[P, 256], ikc f16[P, 128], "
          "w / b f32[128]")
    return ()


def mn5_kvi_write_f16_gpu(kvi, w, b, kc, vc, ikc, pos, eps=1e-6):
    """Fused DSA cache write (2026-12-21): kvi f16[T, 640] = [k 256 | v 256 | indexer k 128] (one packed projection):
    kc[pos:pos + T] = k, vc[...] = v, ikc[...] = LayerNorm(indexer k) * w + b (as mn5_layernorm_f16_gpu +
    kv_write_f16_gpu + mn5_rows_write_f16_gpu); pos + T > P is a run-time error. kvi may be the whole packed DSA
    projection f16[T, 4736] [q 4096 | k | v | indexer k] (its last 640 columns are read)."""
    return _mn5_kvi_write(kvi, w, b, kc, vc, ikc, pos, eps=_float(eps, "eps"))


@kernel_op("mn5_rows_write_f16_gpu", inout=[1])
def mn5_rows_write_f16_gpu(x, cache, pos):
    """cache[pos:pos + T] = x (x f16[T, W], cache f16[P, W] in place); pos + T > P is a run-time error."""
    _f16(x, cache, rank=2)
    _pos(pos)
    check(as_dim(x.shape[1]) == as_dim(cache.shape[1]), "x must be f16[T, W] for cache f16[P, W]")
    return ()


@kernel_op("mn5_indexer_topk_f16_gpu", scratch=1)
def _mn5_indexer_topk(qi, w, kc, pos, *, topk, wscale):
    _f16(qi, kc, rank=2)
    _f32t(w, "w", 2)
    _pos(pos)
    check(_static(qi.shape[1], "512") == 512 and _static(w.shape[1], "4") == 4 and _static(kc.shape[1], "128") == 128,
          "qi f16[T, 512], w f32[T, 4], kc f16[P, 128]")
    return TensorType(i32, [qi.shape[0], topk]), TensorType(f32, [qi.shape[0], kc.shape[0]])


def mn5_indexer_topk_f16_gpu(qi, w, kc, pos, topk=2048, wscale=1.0 / 512 ** 0.5):
    """DSA lightning indexer: query row t (position pos + t) scores keys 0 .. pos + t as sum_h wscale w[t, h]
    relu(qi[t, h] . kc[s]); -> i32[T, topk]: the topk best keys in ascending order (all keys when there are <= topk;
    unused entries -1)."""
    return _mn5_indexer_topk(qi, w, kc, pos, topk=_int(topk, "topk"), wscale=_float(wscale, "wscale"))


@kernel_op("mn5_indexer_topk_opt_f16_gpu", scratch=1)
def _mn5_indexer_topk_opt(qi, w, kc, pos, *, topk, wscale):
    _f16(qi, kc, rank=2)
    _f32t(w, "w", 2)
    _pos(pos)
    check(_static(qi.shape[1], "512") == 512 and _static(w.shape[1], "4") == 4 and _static(kc.shape[1], "128") == 128,
          "qi f16[T, 512], w f32[T, 4], kc f16[P, 128]")
    return TensorType(i32, [qi.shape[0], topk]), TensorType(f32, [qi.shape[0], kc.shape[0]])


def mn5_indexer_topk_opt_f16_gpu(qi, w, kc, pos, topk=2048, wscale=1.0 / 512 ** 0.5):
    """mn5_indexer_topk_f16_gpu with the scores on MMA (8 rows x 64 keys per threadgroup; T <= 4: simdgroup per key)
    and a select per row (a first pass binned by value over [min, max], then radix passes on the threshold bin's raw
    bits; keys in threadgroup memory up to 6144); the basic kernel when P is not a multiple of 8."""
    return _mn5_indexer_topk_opt(qi, w, kc, pos, topk=_int(topk, "topk"), wscale=_float(wscale, "wscale"))


@kernel_op("mn5_gemm_f32w_gpu")
def mn5_gemm_f32w_gpu(x, w):
    """x f16[T, K] @ w^T for f32 weights w[N, K] -> f32[T, N] (small exact projections, e.g. the BF16 indexer.proj)."""
    _f16(x, rank=2)
    _f32t(w, "w", 2)
    check(as_dim(w.shape[1]) == as_dim(x.shape[1]), "w must be f32[N, K]")
    return TensorType(f32, [x.shape[0], w.shape[0]])


@kernel_op("mn5_dsa_attn_f16_gpu")
def mn5_dsa_attn_f16_gpu(q, kc, vc, sel):
    """Sparse MQA attention: o[t, h] = softmax over s in sel[t] (-1 skipped) of q[t, h] . kc[s] / 16, times vc[s]
    (q f16[T, 16 * 256], kc / vc f16[P, 256], sel i32[T, K]) -> f16[T, 4096]."""
    _f16(q, kc, vc, rank=2)
    _i32t(sel, "sel", 2)
    check(_static(q.shape[1], "4096") == 4096 and _static(kc.shape[1], "256") == 256, "q f16[T, 4096], kc f16[P, 256]")
    return TensorType(f16, q.shape)


# ---- Mistral 5 Nano optimized ops (kernels/gpu/mn5_opt.metal) ---------------------------------------------------------
@kernel_op("mn5_hc_read2_f32_gpu")
def _mn5_hc_read2(s, r, w, *, eps):
    _f32t(s, "s", 3)
    check(_static(s.shape[0], "streams") == 3 and _static(s.shape[2], "D") == 3072, "s must be f32[3, T, 3072]")
    return TensorType(f16, [s.shape[1], 3072]), TensorType(f32, [s.shape[1], 3072])


def mn5_hc_read2_f32_gpu(s, r, w, eps=1e-5):
    """mn5_hc_read_f32_gpu with a second f32 copy of the row (the router input) -> (f16[T, 3072], f32[T, 3072])."""
    return _mn5_hc_read2(s, r, w, eps=_float(eps, "eps"))


@kernel_op("mn5_router_logits_f32_gpu")
def _mn5_router_logits(x, w, *, splits):
    _f32t(x, "x", 2)
    _f32t(w, "w", 2)
    check(_static(x.shape[1], "D") == 3072 and _static(w.shape[0], "E") == 512 and _static(w.shape[1], "D") == 3072,
          "x f32[T, 3072], w f32[512, 3072]")
    check(splits in (1, 2, 4), "splits 1, 2 or 4")
    return TensorType(f32, [x.shape[0], 512 * splits])


def mn5_router_logits_f32_gpu(x, w, splits=1):
    """Router logits x f32[T, 3072] @ w f32[512, 3072]^T -> f32[T, 512 splits] (GEMV for T <= 8, MMA tiles above).
    splits > 1: room for K slices (the kernel splits K by the row count, up to `splits`; slice z in columns
    512 z .. 512 z + 511, unused slices unwritten); mn5_router_topk_f32_gpu sums them. splits = 1: plain logits."""
    return _mn5_router_logits(x, w, splits=_int(splits, "splits"))


@kernel_op("mn5_router_topk_f32_gpu")
def _mn5_router_topk(l, bias, *, scale):
    _f32t(l, "logits", 2)
    _f32t(bias, "bias", 1)
    check(_static(l.shape[1], "E") in (512, 1024, 2048) and _static(bias.shape[0], "E") == 512,
          "logits f32[T, 512 S] (S K slices), bias f32[512]")
    return TensorType(i32, [l.shape[0], 10]), TensorType(f32, [l.shape[0], 10])


def mn5_router_topk_f32_gpu(logits, bias, scale=3.16):
    """p = sigmoid(logits), the 10 best of p + bias (ties: lower id), weights = p / sum * scale -> (ids i32[T, 10],
    wts f32[T, 10]); one simdgroup per token."""
    return _mn5_router_topk(logits, bias, scale=_float(scale, "scale"))


def mn5_router_opt_f32_gpu(x32, w, bias, scale=3.16):
    """mn5_router_f32_gpu on the f32 router input (mn5_hc_read2_f32_gpu): logits + top-k."""
    return mn5_router_topk_f32_gpu(mn5_router_logits_f32_gpu(x32, w, splits=4), bias, scale)


@kernel_op("mn5_moe_up_opt_f16_gpu")
def mn5_moe_up_opt_f16_gpu(z, pool, slots):
    """mn5_moe_up_f16_gpu; T <= 8: the decode kernel (LUT-free MXFP4, 2 rows per simdgroup)."""
    return _mn5_up_rule(z, pool, slots)


@kernel_op("mn5_moe_down_opt_f16_gpu")
def mn5_moe_down_opt_f16_gpu(h, pool, slots, wts):
    """mn5_moe_down_f16_gpu; T <= 8: the decode kernel (one row per simdgroup over the 10 experts)."""
    return _mn5_down_rule(h, pool, slots, wts)


@kernel_op("mn5_moe_experts_opt_f16_gpu", scratch=3)
def _mn5_experts_opt(z, pool, ids, slots, wts):
    _mn5_up_rule(z, pool, slots)
    _i32t(ids, "ids", 2)
    _f32t(wts, "wts", 2)
    t = as_dim(z.shape[0])
    check(as_dim(ids.shape[0]) == t and _static(ids.shape[1], "10") == 10 and as_dim(wts.shape[0]) == t
          and _static(wts.shape[1], "10") == 10, "ids i32[T, 10], wts f32[T, 10]")
    return (TensorType(f32, [t, 768]), TensorType(f16, [t * 10, 4096]), TensorType(f32, [t * 10, 768]),
            TensorType(i32, [t * 10 + 2048, 4]))


@kernel_op("mn5_dsa_attn_opt_f16_gpu", scratch=1)
def _mn5_dsa_attn_opt(q, kc, vc, sel):
    _f16(q, kc, vc, rank=2)
    _i32t(sel, "sel", 2)
    check(_static(q.shape[1], "4096") in (4096, 4736) and _static(kc.shape[1], "256") == 256,
          "q f16[T, 4096] (or the packed [q | k | v | ik] f16[T, 4736]: its first 4096 columns), kc f16[P, 256]")
    return TensorType(f16, [q.shape[0], 4096]), TensorType(f32, [8 * 64 * 16 * 258])


def mn5_dsa_attn_opt_f16_gpu(q, kc, vc, sel):
    """mn5_dsa_attn_f16_gpu; T <= 8: one threadgroup per (32-key block, row), simdgroup = head, lane = key, then a
    combine of the per-block partials; above: one threadgroup per row on MMA, each 32-key block of the selection
    gathered once into threadgroup memory for the 16 heads, online softmax."""
    return _mn5_dsa_attn_opt(q, kc, vc, sel)


def mn5_moe_experts_opt_f16_gpu(z, pool, ids, slots, wts):
    """Routed experts, up + clamped relu^2 + down + weighted sum in one op -> f32[T, 768] (mn5_moe_up / down's
    result). T <= 8: the decode kernels; else rows grouped by expert (ids i32[T, 10] in 0..511; slots: their pool slots)
    and 16-row MXFP4 MMA tiles."""
    return _mn5_experts_opt(z, pool, ids, slots, wts)
