"""The MN5 fold: the NemoChonk MXFP4 GGUF in lokinfer's layouts, built once, lossless (docs/impl-notes/mn5-port-plan.md
"Ops list ... Expert storage decision").

    .venv/bin/python -m models.mn5.fold          # ~/.cache/lokinfer/mn5/{trunk/*.npy, experts.bin, experts.json}

- trunk/: every non-expert tensor. Q8_0 matrices planar (`<name>.q` i8 [N, K], `<name>.s` f16 [N, K / 32]); F32 and
  BF16 tensors as float32 `.npy` (BF16 -> f32 is exact). Names keep the GGUF names (`blk.4.attn_q.weight.q`, ...).
  GDP blocks: q / k / v concatenated as `blk.N.gdp_qkv.{q,s}` (rows q 3072 | k 9216 | v 4608: the conv input in one
  GEMM; the separate attn_q / attn_k / attn_v of GDP blocks are not stored). Wide-residual mixes are checked diagonal
  (the kernels take the diagonal). Memory-mapped by the model; the whole trunk is ~5.4 GB.
- experts.bin: the 28 MoE blocks x 512 routed experts, one SLOT per (MoE block, expert) at offset
  ((moe_index * 512) + e) * SLOT, SLOT = 3,342,336 B = 204 x 16 KiB pages (page aligned: one aligned pread per expert
  straight into a cache slot). Slot = up.q u8 [4096, 384] | up.s u8 [4096, 24] | down.q u8 [768, 2048] |
  down.s u8 [768, 128]: lokinfer's mx4 layout (lk_mx.h: byte i = element 2i low | 2i + 1 high; scales E8M0,
  w = E2M1(code) * 2^(e - 127)). The GGUF block (u8 e, 16 bytes: element j low / j + 16 high, w = 2 E2M1 * 2^(e - 128))
  holds the same codes and exponents: only the nibble order changes.
- experts.json: geometry + the MoE block list.
"""
from __future__ import annotations

import fcntl
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.llama3 import gguf  # noqa: E402
from models.mn5 import reference_gguf as R  # noqa: E402

ROOT = Path(os.environ.get("LOKINFER_MN5_DIR", Path.home() / ".cache" / "lokinfer" / "mn5"))
FOLD_VERSION = "1"
LATENT, EXP_FF, N_EXPERT = 768, 4096, 512
UP_Q, UP_S = EXP_FF * LATENT // 2, EXP_FF * LATENT // 32
DN_Q, DN_S = LATENT * EXP_FF // 2, LATENT * EXP_FF // 32
SLOT = UP_Q + UP_S + DN_Q + DN_S
assert SLOT == 3_342_336 and SLOT % 16384 == 0


def mx4_from_gguf(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """GGUF MXFP4 rows u8 [N, K / 32 * 17] -> (q u8 [N, K / 2] lokinfer nibble order, e u8 [N, K / 32])."""
    codes, e = gguf.mxfp4_parts(raw)
    q = (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)
    return q, e


def expert_slot(g, layer: int, e: int) -> np.ndarray:
    up = g.raw(f"blk.{layer}.ffn_up_exps.weight")[e * EXP_FF:(e + 1) * EXP_FF]
    dn = g.raw(f"blk.{layer}.ffn_down_exps.weight")[e * LATENT:(e + 1) * LATENT]
    uq, us = mx4_from_gguf(np.asarray(up))
    dq, ds = mx4_from_gguf(np.asarray(dn))
    return np.concatenate([uq.ravel(), us.ravel(), dq.ravel(), ds.ravel()])


def fold(log=print) -> Path:
    done = ROOT / "DONE"
    if done.exists() and done.read_text().strip() == FOLD_VERSION:
        return ROOT
    ROOT.mkdir(parents=True, exist_ok=True)
    lock = open(ROOT / "fold.lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    if done.exists() and done.read_text().strip() == FOLD_VERSION:
        return ROOT
    t0 = time.time()
    g = gguf.read(R.path())
    meta = g.meta
    n_layer = int(meta["nemochonk.block_count"])
    moe = [i for i in range(n_layer) if int(meta["nemochonk.expert_feed_forward_length"][i])]
    trunk = ROOT / "trunk"
    trunk.mkdir(exist_ok=True)

    def save(name, a):
        tmp = trunk / (name + ".tmp.npy")
        np.save(tmp, np.ascontiguousarray(a))
        os.replace(tmp, trunk / (name + ".npy"))

    gdp = {i for i in range(n_layer) if int(meta["nemochonk.attention.head_count_kv"][i]) == 0}

    def q80(names):
        qs, ds = [], []
        for n in names:
            raw = g.raw(n)
            for s in range(0, raw.shape[0], 16384):
                q, d = gguf.split_q8_0(np.asarray(raw[s:s + 16384]))
                qs.append(q)
                ds.append(d)
        return np.concatenate(qs), np.concatenate(ds)

    for i in sorted(gdp):
        q, d = q80([f"blk.{i}.attn_{x}.weight" for x in "qkv"])
        save(f"blk.{i}.gdp_qkv.q", q)
        save(f"blk.{i}.gdp_qkv.s", d)
    for name, ti in g.tensors.items():
        if name.endswith("_exps.weight"):
            continue
        parts = name.split(".")
        if parts[0] == "blk" and int(parts[1]) in gdp and parts[2] in ("attn_q", "attn_k", "attn_v"):
            continue
        if name.endswith("_mix.weight"):
            m = gguf.dequant(ti.type, g.raw(name)).reshape(3, 3)
            assert np.array_equal(m, np.diag(np.diag(m))), f"{name}: not diagonal"
        if ti.type == "Q8_0":
            q, d = q80([name])
            save(name + ".q", q)
            save(name + ".s", d)
        elif ti.type in ("F32", "BF16"):
            shape = list(ti.shape)
            while len(shape) > 1 and shape[0] == 1:
                shape.pop(0)
            save(name, gguf.dequant(ti.type, g.raw(name)).astype(np.float32).reshape(shape))
        else:
            raise ValueError(f"{name}: unexpected type {ti.type}")
    log(f"trunk folded ({time.time() - t0:.0f} s)")

    path = ROOT / "experts.bin"
    with open(path, "wb") as f:
        f.truncate(len(moe) * N_EXPERT * SLOT)
        for mi, layer in enumerate(moe):
            for e0 in range(0, N_EXPERT, 64):
                buf = np.concatenate([expert_slot(g, layer, e) for e in range(e0, e0 + 64)])
                os.pwrite(f.fileno(), buf.tobytes(), (mi * N_EXPERT + e0) * SLOT)
            log(f"experts of block {layer} ({mi + 1} / {len(moe)}) written ({time.time() - t0:.0f} s)")
        f.flush()
        os.fsync(f.fileno())
    (ROOT / "experts.json").write_text(json.dumps(dict(
        slot=SLOT, n_expert=N_EXPERT, moe_blocks=moe, latent=LATENT, ff=EXP_FF,
        parts=dict(up_q=[0, UP_Q], up_s=[UP_Q, UP_S], down_q=[UP_Q + UP_S, DN_Q], down_s=[UP_Q + UP_S + DN_Q, DN_S]),
    ), indent=1))
    done.write_text(FOLD_VERSION)
    log(f"fold done ({time.time() - t0:.0f} s)")
    return ROOT


PACK_VERSION = "1"


def pack(log=print) -> Path:
    """The opt forward pass's packed trunk projections, written once next to the fold's trunk files so they are
    memory-mapped (and aliased by an export) instead of concatenated in memory at every load (~1.9 GB), in their own
directory `packed/` (a loader that does not know them never loads them):
    DSA layers `blk.N.dsa_all.{q,s}` = [attn_q | attn_k | attn_v | indexer.attn_k] rows (N 4736); GDP layers
    `blk.N.gdp_all.{q,s}` = [gdp_qkv | ssm_beta | ssm_alpha | 32 zero rows | attn_gate] rows (N 18560). The inputs stay
    (the basic forward pass and the reference use them). Same layouts as models/mn5/model.py builds."""
    root = fold(log)
    done = root / "packed" / "DONE"
    if done.exists() and done.read_text().strip() == PACK_VERSION:
        return root
    trunk = root / "trunk"
    outd = root / "packed"
    outd.mkdir(exist_ok=True)
    lock = open(root / "fold.lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    if done.exists() and done.read_text().strip() == PACK_VERSION:
        return root
    t0 = time.time()

    def ld(name):
        return np.load(trunk / (name + ".npy"), mmap_mode="r")

    def save(name, a):
        tmp = outd / (name + ".tmp.npy")
        np.save(tmp, np.ascontiguousarray(a))
        os.replace(tmp, outd / (name + ".npy"))

    names = {f[:-4] for f in os.listdir(trunk) if f.endswith(".npy") and ".tmp" not in f}
    for k in sorted(n for n in names if n.endswith("indexer.attn_k.weight.q")):
        pb = k[: -len("indexer.attn_k.weight.q")]
        for e in (".q", ".s"):
            save(pb + "dsa_all" + e, np.concatenate(
                [ld(pb + n + e) for n in ("attn_q.weight", "attn_k.weight", "attn_v.weight", "indexer.attn_k.weight")]))
    for k in sorted(n for n in names if n.endswith("gdp_qkv.q")):
        pb = k[: -len("gdp_qkv.q")]
        for e in (".q", ".s"):
            ba = np.concatenate([ld(pb + "ssm_beta.weight" + e), ld(pb + "ssm_alpha.weight" + e)])
            save(pb + "gdp_all" + e, np.concatenate(
                [ld(pb + "gdp_qkv" + e), ba, np.zeros((32,) + ba.shape[1:], ba.dtype), ld(pb + "attn_gate.weight" + e)]))
    done.write_text(PACK_VERSION + "\n")
    log(f"packed trunk projections in {time.time() - t0:.0f} s")
    return root


def check(samples: int = 64, seed: int = 0) -> None:
    """Random experts of the fold decode to exactly the GGUF's dequantized weights."""
    g = gguf.read(R.path())
    info = json.loads((ROOT / "experts.json").read_text())
    rng = np.random.default_rng(seed)
    mm = np.memmap(ROOT / "experts.bin", dtype=np.uint8, mode="r")
    e2m1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])

    def dec(q, s, n, k):
        codes = np.stack([q & 15, q >> 4], axis=-1).reshape(n, k)
        return (e2m1[codes].reshape(n, k // 32, 32) * np.ldexp(1.0, s.astype(np.int64) - 127)[:, :, None]).reshape(n, k)

    for _ in range(samples):
        mi, e = int(rng.integers(len(info["moe_blocks"]))), int(rng.integers(N_EXPERT))
        layer = info["moe_blocks"][mi]
        s = mm[(mi * N_EXPERT + e) * SLOT:(mi * N_EXPERT + e + 1) * SLOT]
        up = dec(s[:UP_Q].reshape(EXP_FF, -1), s[UP_Q:UP_Q + UP_S].reshape(EXP_FF, -1), EXP_FF, LATENT)
        o = UP_Q + UP_S
        dn = dec(s[o:o + DN_Q].reshape(LATENT, -1), s[o + DN_Q:].reshape(LATENT, -1), LATENT, EXP_FF)
        ref_up = gguf.dequant_mxfp4(g.raw(f"blk.{layer}.ffn_up_exps.weight")[e * EXP_FF:(e + 1) * EXP_FF])
        ref_dn = gguf.dequant_mxfp4(g.raw(f"blk.{layer}.ffn_down_exps.weight")[e * LATENT:(e + 1) * LATENT])
        assert np.array_equal(up, ref_up) and np.array_equal(dn, ref_dn), (layer, e)
    print(f"fold check: {samples} random experts bit-exact")


if __name__ == "__main__":
    fold(lambda m: print(m, flush=True))
    check()
