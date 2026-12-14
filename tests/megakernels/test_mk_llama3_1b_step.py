"""Llama-3.2-1B decode megakernel v0, pyramid levels 5-7 on the REAL weights (docs/megakernels/llama3-1b-iphone-plan.md
K4, section 5): the whole decode step (one megakernel dispatch + the certified head) against the per-op decode graph.

5. forward pass: the next token, the final normalized row and every KV row, bit for bit, at the plan's contexts, on a
   synthetic KV cache (random rows, no prefill); and the same outputs with the rows past the context poisoned (NaN).
6. repeatability: many steps on the same inputs give the same bits.
7. greedy E2E: the golden cases' decode steps on the megakernel (prefill on the per-op graph) == the per-op decode's
   tokens and the reference sequence (near-tie rule of bench_llama3_iphone.py).

Mac: in-process (the megakernel falls back to 1 threadgroup: correctness only). --device=iphone: through LokiHost,
the KV cache a device tensor. Run: pytest tests/megakernels --run-megakernels [--device=iphone] on a
LOKINFER_BUILD_MEGAKERNELS=ON build. Needs the folded 1B checkpoint (models/llama3/model.py fold_checkpoint)."""
import os

import numpy as np
import pytest

import lokinfer as lk
from lokinfer.megakernels import llama3_1b as MK1

pytestmark = pytest.mark.megakernels

CONTEXTS = [128, 1024, 1536, 4096, 8320]  # plan section 5 fast loop
D, W, L = 2048, 512, 16
POISON = 64  # rows past the context filled with NaN in the poisoned runs


def _bits(x):
    return np.ascontiguousarray(x).view(np.uint16)


def _same(got, want, what):
    a, b = _bits(got).ravel(), _bits(want).ravel()
    bad = np.flatnonzero(a != b)
    if bad.size:
        i = bad[0]
        pytest.fail(f"{what}: {bad.size} / {a.size} elements differ, first at {i}: "
                    f"{a[i:i + 1].view(np.float16)} vs {b[i:i + 1].view(np.float16)}")


class Runner:
    """The same calls in-process (Mac) or on the phone (RemoteDevice, KV as a device tensor)."""

    def __init__(self, dev, config=None):
        self.dev, self.config = dev, config

    def load(self, m):
        return m if self.dev is None else self.dev.load(m)

    def kv(self, a):
        if self.dev is None:
            return lk.from_numpy(a, device="gpu")
        t = self.dev.alloc_tensor(np.float16, a.shape)
        self.dev.write_tensor(t, a)
        return t

    def run(self, m, ids, pos, kv):
        ids, pos = np.asarray(ids, np.int64).reshape(-1), np.array([pos], np.int64)
        if self.dev is None:
            out = m(lk.from_numpy(ids), lk.from_numpy(pos), kv)
            return np.asarray(out.numpy())
        self._count()
        return np.asarray(self.dev.run2(m, [ids, pos, kv])[0][0])

    def _count(self):
        """Tell the suite's guard this test ran on the device (tests/conftest.py reports a passing test that ran no
        graph there as skipped; these tests call the RemoteDevice directly)."""
        for plugin in self.config.pluginmanager.get_plugins():
            st = getattr(plugin, "_state", None)
            if isinstance(st, dict) and "remote_runs" in st:
                st["remote_runs"] += 1
                return

    def read(self, kv):
        return kv.numpy() if self.dev is None else self.dev.read_tensor(kv)

    def free_model(self, mid):
        if self.dev is not None:
            self.dev.free_model(mid)

    def free(self, kv):
        if self.dev is not None:
            self.dev.free_tensor(kv)


@pytest.fixture(scope="module")
def setup(request, device_name):
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    from models.llama3 import model as M
    if os.path.exists("/tmp/lokinfer-phone-disabled") and device_name == "iphone":
        pytest.skip("iPhone disabled by the user")
    sd = M.load_weights("1b")
    opts = M.runtime_options("iphone-gpu")  # the iPhone's graph kernels on both sides, Mac included
    c = M._consts(sd, "gpu")
    dev = request.getfixturevalue("remote_device") if device_name == "iphone" else None
    r = Runner(dev, request.config)
    models = {
        "ref_tok": r.load(M.build_generate(sd, "1b", "gpu", "opt", options=opts, token_io=True)),
        "ref_norm": r.load(_ref_normed(M, c, opts)),
        # the graph's own split rule: every body checked bit for bit against the unchanged graph
        "mk_tok": r.load(MK1.build_decode(c, dict(opts, **{"mk.attn_splits": "0", "mk.head": "0"}))),
        "mk_norm": r.load(MK1.build_decode(c, dict(opts, **{"mk.attn_splits": "0"}), out="normed")),
        # the default (mk.attn_splits = 3): test_step_bitwise_default_splits
        "mk_tok_def": r.load(MK1.build_decode(c, opts)),
        "mk_norm_def": r.load(MK1.build_decode(c, opts, out="normed")),
        # K6 v12: the certified head inside the megakernel (graph split rule: the graph's token bit for bit);
        # mk.head = 2 rescores every row (the select's fallback path)
        "mk_head": r.load(MK1.build_decode(c, dict(opts, **{"mk.attn_splits": "0", "mk.head": "1"}))),
        "mk_head_fb": r.load(MK1.build_decode(c, dict(opts, **{"mk.attn_splits": "0", "mk.head": "2"}))),
    }
    return M, sd, opts, r, models


def _ref_normed(M, c, opts):
    """The per-op decode graph up to the final RMSNorm (build_generate's layer_opt + rmsnorm, token-io embedding)."""
    from lokinfer.graph import current_graph
    from lokinfer.ops._def import _as_value
    F = lk.ops.f16_gpu
    P = lk.Sym("P")

    def view(kv, i, which):
        g = current_graph()
        return g.view(_as_value(g, kv), lk.MutableType(lk.f16, [P, W]), (2 * i + which) * P * W)

    def fn(ids, pos, kv):
        h = F.embedding_dev_f16_gpu(ids, c("embed"))
        for i in range(L):
            p = f"layer.{i}."
            qkv = F.rmsnorm_gemm_nk_opt_f16_gpu(h, c(p + "ln1.g"), c(p + "qkv.wt"), MK1.EPS)
            att = F.attention_rope_kv_opt_f16_gpu(qkv, c("rope.inv_freq"), pos, view(kv, i, 0), view(kv, i, 1),
                                                  q_heads=32, kv_heads=8)
            h = F.gemm_add_nk_opt_f16_gpu(att, c(p + "o.wt"), h)
            mlp = F.rmsnorm_gemm_swiglu_nk_opt_f16_gpu(h, c(p + "ln2.g"), c(p + "gateup.wt"), MK1.EPS)
            h = F.gemm_add_nk_opt_f16_gpu(mlp, c(p + "down.wt"), h)
        return lk.ops.to_cpu(F.rmsnorm_f16_gpu(h, c("norm.g"), MK1.EPS))
    opts = {k: v for k, v in opts.items() if not k.startswith("model.")}
    return lk.compile(fn, input_types=[lk.TensorType(lk.i64, [1]), lk.TensorType(lk.i64, [1]),
                                       lk.MutableType(lk.f16, [L, 2, P, W])], options=opts)


def _kv(c, pad=0, seed=0):
    """Synthetic cache: rows 0 .. c-1 of every layer random (scaled like real K / V), row c zero (written by the step),
    pad rows past it NaN (poisoned: never read)."""
    r = np.random.default_rng(seed)
    a = np.zeros((L, 2, c + 1 + pad, W), np.float16)
    a[:, :, :c] = (r.standard_normal((L, 2, c, W), dtype=np.float32) * 0.8).astype(np.float16)
    if pad:
        a[:, :, c + 1:] = np.float16("nan")
    return a


def _step(r, m, tok, c, kv0):
    kv = r.kv(kv0)
    out = r.run(m, [tok], c, kv)
    k = r.read(kv)
    r.free(kv)
    return out, k


@pytest.mark.parametrize("c", CONTEXTS)
def test_step_bitwise(setup, c):
    """Level 5: token, final normed row and KV (row c written, all else untouched) == the per-op graph, bit for bit;
    then again with the rows past c poisoned."""
    M, sd, opts, r, m = setup
    tok = 9906 + c  # any id < V
    kv0 = _kv(c, seed=c)
    want_n, want_kv = _step(r, m["ref_norm"], tok, c, kv0)
    got_n, got_kv = _step(r, m["mk_norm"], tok, c, kv0)
    _same(got_n, want_n, f"final normed row C={c}")
    _same(got_kv[:, :, c], want_kv[:, :, c], f"KV row C={c}")
    _same(got_kv, want_kv, f"whole KV C={c}")
    want_t, _ = _step(r, m["ref_tok"], tok, c, kv0)
    got_t, _ = _step(r, m["mk_tok"], tok, c, kv0)
    assert int(got_t.reshape(-1)[0]) == int(want_t.reshape(-1)[0]), f"token C={c}"
    # poisoned: NaN rows past the context; the outputs must not change
    kvp = _kv(c, pad=POISON, seed=c)
    pn, pkv = _step(r, m["mk_norm"], tok, c, kvp)
    _same(pn, want_n, f"final normed row C={c}, rows past C poisoned")
    _same(pkv[:, :, :c + 1], want_kv, f"KV C={c}, rows past C poisoned")
    pt, _ = _step(r, m["mk_tok"], tok, c, kvp)
    assert int(pt.reshape(-1)[0]) == int(want_t.reshape(-1)[0]), f"token C={c}, poisoned"


@pytest.mark.parametrize("c", [128, 1536, 8320])
def test_step_bitwise_default_splits(setup, c):
    """The default megakernel (mk.attn_splits = 3) == the per-op graph run at the same split boundaries (keys per split
    ceil(n / 3), n = c + 1 keys: 3 splits at these contexts), bit for bit: final normed row, KV, token."""
    M, sd, opts, r, m = setup
    n = c + 1
    o2 = dict(opts, **{"f16.attn_keys_per_split": f"*:{(n + 2) // 3}"})
    ref_norm, ref_tok = r.load(_ref_normed(M, c_consts(M, sd), o2)), r.load(M.build_generate(sd, "1b", "gpu", "opt",
                                                                                                options=o2, token_io=True))
    tok = 9906 + c
    kv0 = _kv(c, seed=c)
    want_n, want_kv = _step(r, ref_norm, tok, c, kv0)
    got_n, got_kv = _step(r, m["mk_norm_def"], tok, c, kv0)
    _same(got_n, want_n, f"final normed row C={c}, 3 splits")
    _same(got_kv, want_kv, f"whole KV C={c}, 3 splits")
    want_t, _ = _step(r, ref_tok, tok, c, kv0)
    got_t, _ = _step(r, m["mk_tok_def"], tok, c, kv0)
    assert int(got_t.reshape(-1)[0]) == int(want_t.reshape(-1)[0]), f"token C={c}, 3 splits"
    r.free_model(ref_norm)
    r.free_model(ref_tok)


def c_consts(M, sd):
    return M._consts(sd, "gpu")


@pytest.mark.parametrize("c", [1536, 8320])
def test_step_repeat(setup, c):
    """Level 6: the same step 30 times on one cache (row c rewritten each time) gives the same bits every time."""
    M, sd, opts, r, m = setup
    kv = r.kv(_kv(c, seed=1))
    first = r.run(m["mk_norm"], [128000], c, kv)
    k0 = r.read(kv)
    for i in range(29):
        _same(r.run(m["mk_norm"], [128000], c, kv), first, f"repeat {i + 1} C={c}")
    _same(r.read(kv), k0, f"KV after 30 repeats C={c}")
    r.free(kv)


@pytest.mark.parametrize("c", [128, 1536, 8320])
def test_step_decode_sequence(setup, c):
    """20 decode steps in a row on one cache (positions c .. c + 19, each step reading the rows the previous ones wrote)
    == the graph bit for bit at every step (final normed row) and on the whole KV after them. K6 v10 stores the scratch
    through plain device pointers and relies on the grid barriers to publish them: a store not yet visible to another
    threadgroup would show up as a stale input here."""
    M, sd, opts, r, m = setup
    kv0 = _kv(c, pad=20, seed=c + 11)  # rows c .. c + 19 written in turn
    kv_a, kv_b = r.kv(kv0), r.kv(kv0)
    for i in range(20):
        tok = [9906 + 41 * i + c]
        _same(r.run(m["mk_norm"], tok, c + i, kv_b), r.run(m["ref_norm"], tok, c + i, kv_a), f"normed row C={c} step {i}")
    _same(r.read(kv_b), r.read(kv_a), f"KV after 20 steps C={c}")
    r.free(kv_a)
    r.free(kv_b)


@pytest.mark.parametrize("c", [128, 1536, 8320])
def test_step_head_in_kernel_sequence(setup, c):
    """K6 v12: 20 greedy decode steps (each step's token fed to the next) with the certified head inside the megakernel
    == the per-op graph's token at every step, and the whole KV after them."""
    M, sd, opts, r, m = setup
    kv0 = _kv(c, pad=20, seed=c + 23)
    kv_a, kv_b = r.kv(kv0), r.kv(kv0)
    tok = 9906 + c
    for i in range(20):
        want = int(r.run(m["ref_tok"], [tok], c + i, kv_a).reshape(-1)[0])
        got = int(r.run(m["mk_head"], [tok], c + i, kv_b).reshape(-1)[0])
        assert got == want, f"token C={c} step {i}: {got} vs {want}"
        tok = want
    _same(r.read(kv_b), r.read(kv_a), f"KV after 20 steps C={c}")
    r.free(kv_a)
    r.free(kv_b)


@pytest.mark.parametrize("c", [128, 1536])
def test_step_head_fallback(setup, c):
    """K6 v12: the head's all-rows path (mk.head = 2: every row rescored, as when no row or more than MK_HEAD_K rows
    survive the screen) gives the graph's token."""
    M, sd, opts, r, m = setup
    for k in range(3):
        tok = 791 + 1000 * k + c
        want, _ = _step(r, m["ref_tok"], tok, c, _kv(c, seed=c + k))
        got, _ = _step(r, m["mk_head_fb"], tok, c, _kv(c, seed=c + k))
        assert int(got.reshape(-1)[0]) == int(want.reshape(-1)[0]), f"token C={c} case {k}"


@pytest.mark.parametrize("case", ["short", "medium"])
def test_greedy_golden(setup, case, device_name):
    """Level 7: decode on the megakernel from the per-op graph's prefill: tokens == the per-op token-io decode, and the
    reference sequence (or a float64 near-tie at the first difference)."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bench" / "models"))
    from bench_llama3_baselines import golden_of
    M, sd, opts, r, m = setup
    gen = r.load(M.build_generate(sd, "1b", "gpu", "opt", options=opts))
    g = golden_of("1b", case)
    ids, gold = g["prompt"], g["tokens"].tolist()
    seqs = {}
    for name in ("ref_tok", "mk_tok", "mk_head"):
        kv = r.kv(np.zeros((L, 2, len(ids) + len(gold), W), np.float16))
        for s in range(0, len(ids), M.PREFILL_CHUNK):
            logits = r.run(gen, ids[s:s + M.PREFILL_CHUNK], s, kv)
        tok, toks, pos = int(np.asarray(logits).reshape(-1).argmax()), [], len(ids)
        while True:
            toks.append(tok)
            if tok in M.EOS or len(toks) >= len(gold):
                break
            tok = int(r.run(m[name], [tok], pos, kv).reshape(-1)[0])
            pos += 1
        r.free(kv)
        seqs[name] = toks
    assert seqs["mk_tok"] == seqs["ref_tok"], "megakernel decode != per-op decode"
    assert seqs["mk_head"] == seqs["ref_tok"], "megakernel decode (head inside) != per-op decode"
    toks = seqs["mk_tok"]
    if toks != gold:
        i = next((k for k, (x, y) in enumerate(zip(toks, gold)) if x != y), min(len(toks), len(gold)))
        gap = float(g["g_true_margin"][i]) if i < len(g["g_true_margin"]) else float("inf")
        assert gap < 0.05, f"{case}: first difference at token {i}, f64 gap {gap:.3f}"


def test_step_varying_inputs(setup):
    """Level 6: ONE compiled model called alternately on two caches / positions / ids (new input buffers every call):
    every call == the per-op graph's. Guards the runtime's record / replay (2026-12-13, K4: a replayed call kept the
    recorded call's operand addresses -> stale pos -> GPU timeout); the megakernel turns replay off."""
    M, sd, opts, r, m = setup
    cases = [(1024, 791), (1536, 30)]
    want = {}
    for c, tok in cases:
        want[c] = _step(r, m["ref_norm"], tok, c, _kv(c, seed=c))[0]
    kvs = {c: r.kv(_kv(c, seed=c)) for c, _ in cases}
    for i in range(6):
        for c, tok in cases:
            _same(r.run(m["mk_norm"], [tok], c, kvs[c]), want[c], f"call {i} C={c}")
    for k in kvs.values():
        r.free(k)
