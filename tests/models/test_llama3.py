"""Llama 3 f16 port: the model through the caller contract vs the golden data (models/llama3/goldens.py,
docs/impl-notes/llama3-f16-port-plan.md, the rules of docs/correctness-testing.md "Model-level f16 rules").

Tokens: lokinfer's greedy tokens equal the reference sequence (torch f16) or the first difference is at a position
where the float64 reference's top-2 gap is < 0.05 (a near-tie: any correct f16 implementation may take either).
Needs the golden files (~/.cache/lokinfer/llama3/ref) and the folded weights (models.llama3.model.load_weights)."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.llama3 import model as M  # noqa: E402

REF = Path.home() / ".cache" / "lokinfer" / "llama3" / "ref"
NEAR_TIE = 0.05
slow = pytest.mark.slow
GPU_TARGET = os.environ.get("LOKINFER_TEST_GPU_TARGET", "mac-gpu")  # conftest: the device under test


def _golden(size, case):
    # the quantized ports' goldens: q8_<8b|3b>_<case>.npz, q4_<8b|3b>_<case>.npz
    name = f"q{M.BITS.get(size, 8)}_{size.split('-')[0]}" if size in M.Q8 else size
    if size in M.GGUF:  # the GGUF ports: q8_0_<8b|3b>_<case>.npz
        name = f"{size.split('-', 1)[1]}_{size.split('-')[0]}"
    p = REF / f"{name}_{case}.npz"
    if not p.exists():
        pytest.skip(f"no golden data {p} (python -m models.llama3.goldens {size})")
    return dict(np.load(p))


# class-scoped (2026-12-03): a module-scoped 1B pair stayed resident under the 8B q8 basic graph (24.6 GB by design)
# and pushed it past the 26.8 GB GPU working-set limit ("GPU memory exhausted", then init GPU timeouts)
@pytest.fixture(scope="class", params=["basic", "opt"])
def gen_1b(request):
    if not Path(M.WEIGHTS_DIR.format(size="1b"), "DONE").exists():
        pytest.skip("no folded 1B weights (models.llama3.model.fold_checkpoint('1b'))")
    sd = M.load_weights("1b")
    gen = M.build_generate(sd, "1b", "gpu", variant=request.param, options=M.runtime_options(GPU_TARGET))
    del sd
    yield gen
    del gen
    import gc
    gc.collect()


def _check_tokens(toks, g, what):
    gold = g["tokens"].tolist()
    if toks == gold:
        return
    i = next((k for k, (a, b) in enumerate(zip(toks, gold)) if a != b), min(len(toks), len(gold)))
    margin = float(g["g_true_margin"][i]) if i < len(g["g_true_margin"]) else float("inf")
    assert margin < NEAR_TIE, f"{what}: first difference at token {i} where the f64 top-2 gap is {margin:.3f}"




@pytest.fixture(scope="class")
def gen_8b():
    # the 8B: the optimized variant only (big-model rule, docs/correctness-testing.md; its basic ops are op-tested).
    # Class scope, freed at the class end: module scope kept these 16 GB alive while test_certified_head_decode[8b]
    # loaded its own copy and the 8-bit tests theirs (2026-11-29 full test: pytest at 30 GB, 14.6 GB of swap)
    if not Path(M.WEIGHTS_DIR.format(size="8b"), "DONE").exists():
        pytest.skip("no folded 8B weights (models.llama3.model.fold_checkpoint('8b'))")
    gen = M.build_generate(M.load_weights("8b"), "8b", "gpu", variant="opt", options=M.runtime_options(GPU_TARGET))
    yield gen
    del gen
    import gc
    gc.collect()


@pytest.mark.local_only  # the 8B is the Mac target (the phone holds the 1B; 2026-12-07 phone release tier: TestF16_8B hit the GPU watchdog)
class TestF16_8B:
    @pytest.mark.parametrize("case", [pytest.param(c, marks=slow) for c in ("short", "medium", "long", "xlong")])
    def test_8b_gpu_greedy(self, gen_8b, case):
        g = _golden("8b", case)
        ids = g["prompt"]
        toks = M.greedy(gen_8b, ids, len(g["tokens"]), kv=M.kv_cache("8b", len(ids) + len(g["tokens"]), "gpu"))
        _check_tokens(toks, g, f"8b gpu {case}")

    @pytest.mark.parametrize("case", [pytest.param("short", marks=slow), pytest.param("medium", marks=slow)])
    def test_8b_logit_bounds(self, gen_8b, case):
        _check_logit_bounds(gen_8b, "8b", case)


@pytest.mark.parametrize("size,case", [("1b", "short"), ("1b", "medium"), pytest.param("1b", "xlong", marks=slow),
                                       pytest.param("8b", "short", marks=[slow, pytest.mark.local_only]),
                                       pytest.param("8b", "medium", marks=[slow, pytest.mark.local_only])])
def test_certified_head_decode(size, case):
    # decode steps on the token-in / token-out graph (the certified LM head, P11 of Qwen3-ASR): the same tokens
    if not Path(M.WEIGHTS_DIR.format(size=size), "DONE").exists():
        pytest.skip(f"no folded {size} weights")
    sd = M.load_weights(size)
    o = M.runtime_options(GPU_TARGET)
    try:
        gen = M.build_generate(sd, size, "gpu", "opt", options=o)
        dec = M.build_generate(sd, size, "gpu", "opt", options=o, token_io=True)
        g = _golden(size, case)
        ids = g["prompt"]
        toks = M.greedy_dec(gen, dec, ids, len(g["tokens"]), kv=M.kv_cache(size, len(ids) + len(g["tokens"]), "gpu"))
    finally:  # free the 8B's 16 GB before the next case loads its own (2026-11-29: the second 8B case hit the GPU
        # working-set limit, 26.79 GB, while the first one's arrays waited for the garbage collector)
        gen = dec = sd = None
        import gc
        gc.collect()
    _check_tokens(toks, g, f"{size} certified head {case}")


# Logit bounds (docs/correctness-testing.md "Model-level f16 rules", the Qwen3-ASR test's rule): at every golden row
# (prompt rows: a fresh prefill of the prefix; generated rows: teacher-forced decode steps on the reference tokens),
# lokinfer's logits vs the float64 truth: RMS relative error <= LOGIT_RMS_X x torch f16's own + FLOOR, and the same
# argmax unless the f64 top-2 gap is a near-tie.
LOGIT_RMS_X = 4.0
FLOOR = 2e-4


def _errs(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    assert np.isfinite(a).all(), "non-finite values in the lokinfer output"
    d = a - b
    return (float(np.abs(d).max() / (np.abs(b).max() + 1e-30)),
            float(np.sqrt(np.mean(d * d)) / (np.sqrt(np.mean(b * b)) + 1e-30)))


def _row_logits(gen, size, g):
    """lokinfer's logits at each golden row (g["rows"], positions in prompt + tokens)."""
    ids, seq = g["prompt"], np.concatenate([g["prompt"], g["tokens"]]).astype(np.int64)
    out = {}
    for r in (int(r) for r in g["rows"] if r < len(ids) - 1):
        kv = M.kv_cache(size, r + 1, "gpu")
        for s in range(0, r + 1, M.PREFILL_CHUNK):
            lg = gen(np.ascontiguousarray(seq[s:min(r + 1, s + M.PREFILL_CHUNK)]), np.array([s], np.int64), kv)
        out[r] = np.array(lg.numpy(), copy=True).reshape(-1)
    last = max(int(r) for r in g["rows"])
    kv = M.kv_cache(size, last + 1, "gpu")
    for s in range(0, len(ids), M.PREFILL_CHUNK):
        lg = gen(np.ascontiguousarray(seq[s:min(len(ids), s + M.PREFILL_CHUNK)]), np.array([s], np.int64), kv)
    out[len(ids) - 1] = np.array(lg.numpy(), copy=True).reshape(-1)
    for p in range(len(ids), last + 1):
        out[p] = np.array(gen(seq[p:p + 1], np.array([p], np.int64), kv).numpy(), copy=True).reshape(-1)
    return out


def _check_logit_bounds(gen, size, case):
    g = _golden(size, case)
    ours = _row_logits(gen, size, g)
    bad, worst = [], 0.0
    for j, r in enumerate(int(r) for r in g["rows"]):
        ref, t16 = g["g_true_logits"][j], g["torch16_logits"][j]
        o, t = _errs(ours[r], ref), _errs(t16, ref)
        worst = max(worst, o[1] / (t[1] + 1e-30))
        if o[1] > LOGIT_RMS_X * t[1] + FLOOR:
            bad.append(f"row {r}: logits rms {o[1]:.2e} > {LOGIT_RMS_X:g}x torch {t[1]:.2e}")
        top2 = np.sort(ref)[-2:]
        margin = float(top2[1] - top2[0])
        # the argmax: f64's, unless a near-tie or torch f16 itself takes another token there (2026-11-15: row 0, the
        # BOS token alone, f64 16309 vs torch f16 2 = lokinfer's; an f16 effect of the attention-sink row)
        a = int(np.argmax(ours[r]))
        if a != int(np.argmax(ref)) and margin >= NEAR_TIE and a != int(np.argmax(t16)):
            bad.append(f"row {r}: argmax {a} != {int(np.argmax(ref))} (gap {margin:.3f}, torch f16 {int(np.argmax(t16))})")
    print(f"{size} {case}: worst logits rms / torch f16's = {worst:.2f} over {len(g['rows'])} rows")
    assert not bad, "; ".join(bad[:10])


class TestF16_1B:
    @pytest.mark.parametrize("case", ["short", "medium", pytest.param("long", marks=slow), pytest.param("xlong", marks=slow)])
    def test_1b_gpu_greedy(self, gen_1b, case):
        g = _golden("1b", case)
        ids = g["prompt"]
        toks = M.greedy(gen_1b, ids, len(g["tokens"]), kv=M.kv_cache("1b", len(ids) + len(g["tokens"]), "gpu"))
        _check_tokens(toks, g, f"1b gpu {case}")

    @pytest.mark.parametrize("case", ["short", "medium", pytest.param("long", marks=slow)])
    def test_1b_logit_bounds(self, gen_1b, case):
        _check_logit_bounds(gen_1b, "1b", case)




# The 8-bit port (docs/impl-notes/llama3-q8-port-plan.md): MLX's 8-bit affine checkpoint, goldens from
# `python -m models.llama3.goldens 8b --format q8` (float64 on the exact dequantized weights; torch f16 on the
# f16-rounded dequant). Same token rule and logit bounds as f16. Basic variant: every weight through dequant_q8.
@pytest.fixture(scope="class")
def gen_8b_q8_basic():
    # class scope: freed before the opt fixtures exist. Required, not a workaround (bug X1, 2026-11-28,
    # docs/impl-notes/bug-x1-large-weights.md): this graph holds 8.5 GB of 8-bit weights + 16.1 GB of their f16
    # dequant (hoisted into init) = 24.6 GB; with the opt graph's 8.9 GB that is 33.5 GB, past the Mac's 26.8 GB GPU
    # working set (the runtime now refuses it; before, the GPU read zeros from the memory the OS could not wire)
    try:
        sd = M.load_weights_q8("8b-q8")
    except Exception as e:  # no checkpoint in the HF cache
        pytest.skip(f"no 8-bit checkpoint: {e}")
    gen = M.build_generate(sd, "8b-q8", "gpu", "basic", options=M.runtime_options(GPU_TARGET))
    yield gen
    del gen, sd
    import gc
    gc.collect()


@pytest.mark.own_process
@pytest.mark.local_only  # the 8B is the Mac target
class TestQ8Basic:
    @pytest.mark.parametrize("case", [pytest.param(c, marks=slow) for c in ("short", "medium")])
    def test_8b_q8_basic_greedy(self, gen_8b_q8_basic, case):
        g = _golden("8b-q8", case)
        ids = g["prompt"]
        toks = M.greedy(gen_8b_q8_basic, ids, len(g["tokens"]),
                        kv=M.kv_cache("8b-q8", len(ids) + len(g["tokens"]), "gpu"))
        _check_tokens(toks, g, f"8b-q8 basic {case}")

    @pytest.mark.parametrize("case", [pytest.param("short", marks=slow)])
    def test_8b_q8_basic_logit_bounds(self, gen_8b_q8_basic, case):
        _check_logit_bounds(gen_8b_q8_basic, "8b-q8", case)


# Opt variant (B9 plan): the fused 8-bit ops on the folded checkpoint (fold_checkpoint_q8).
@pytest.fixture(scope="module")
def sd_8b_q8_opt():
    # ONE load per module: graphs built from the same arrays share one GPU copy of the weights; a second
    # load_weights_q8_opt() call would copy the 8.5 GB again (2026-11-17: three copies -> GPU timeouts)
    try:
        return M.load_weights_q8_opt("8b-q8")
    except Exception as e:  # no checkpoint in the HF cache
        pytest.skip(f"no 8-bit checkpoint: {e}")


@pytest.fixture(scope="module")
def gen_8b_q8_opt(sd_8b_q8_opt):
    return M.build_generate(sd_8b_q8_opt, "8b-q8", "gpu", "opt", options=M.runtime_options(GPU_TARGET))


@pytest.fixture(scope="module")
def dec_8b_q8_opt(sd_8b_q8_opt):
    return M.build_generate(sd_8b_q8_opt, "8b-q8", "gpu", "opt", options=M.runtime_options(GPU_TARGET), token_io=True)


@pytest.mark.local_only  # the 8B is the Mac target
@pytest.mark.own_process
@pytest.mark.parametrize("case", [pytest.param(c, marks=slow) for c in ("short", "medium")])
def test_8b_q8_opt_greedy(gen_8b_q8_opt, case):
    g = _golden("8b-q8", case)
    ids = g["prompt"]
    toks = M.greedy(gen_8b_q8_opt, ids, len(g["tokens"]), kv=M.kv_cache("8b-q8", len(ids) + len(g["tokens"]), "gpu"))
    _check_tokens(toks, g, f"8b-q8 opt {case}")


@pytest.mark.local_only  # the 8B is the Mac target
@pytest.mark.own_process
@pytest.mark.parametrize("case", [pytest.param("short", marks=slow)])
def test_8b_q8_opt_logit_bounds(gen_8b_q8_opt, case):
    _check_logit_bounds(gen_8b_q8_opt, "8b-q8", case)


@pytest.mark.local_only  # the 8B is the Mac target
@pytest.mark.own_process
@pytest.mark.parametrize("case", [pytest.param(c, marks=slow) for c in ("short", "medium")])
def test_8b_q8_certified_head_decode(gen_8b_q8_opt, dec_8b_q8_opt, case):
    # the 8-bit token-in / token-out decode graph (lm_head_argmax_cert_q8_opt, B12): the golden tokens
    g = _golden("8b-q8", case)
    ids = g["prompt"]
    toks = M.greedy_dec(gen_8b_q8_opt, dec_8b_q8_opt, ids, len(g["tokens"]),
                        kv=M.kv_cache("8b-q8", len(ids) + len(g["tokens"]), "gpu"))
    _check_tokens(toks, g, f"8b-q8 certified head {case}")
