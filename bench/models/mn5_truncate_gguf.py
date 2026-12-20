"""Layer-truncated copy of the NemoChonk (Mistral 5 Nano) MXFP4 GGUF, for the MN5 Level 2 forward-pass comparison:
the first N blocks + the global tensors (embedding, head, final norm), small enough to sit in RAM, run by lokinfer and
by llama.cpp at the same shapes (docs/impl-notes/mn5-port-plan.md, "Perf references per level").

    .venv/bin/python bench/models/mn5_truncate_gguf.py --blocks 8 --out <dir>/nemochonk-8blk.gguf

N = 8 keeps every block kind: 0-1 GDP + dense FFN, 2 and 6 GDP alone, 3 and 7 DSA + MoE, 4-5 GDP + MoE (~9.5 GB).
Rewrite at the byte level: every metadata pair is copied verbatim except `<arch>.block_count` (set to N) and the
per-layer arrays (length = the old block count, cut to N); tensor infos of blocks >= N are dropped, the kept ones get
new offsets (same 32-byte alignment); tensor bytes are copied unchanged. (llama-quantize --prune-layers leaves the
per-layer arrays at full length, which the loader rejects.)
"""
from __future__ import annotations

import argparse
import os
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _parse(buf: memoryview):
    pos = 0

    def take(fmt):
        nonlocal pos
        v = struct.unpack_from(fmt, buf, pos)[0]
        pos += struct.calcsize(fmt)
        return v

    def skip_value(t):
        nonlocal pos
        if t == 8:
            n = take("<Q")  # take() moves pos: read the length before adding it
            pos += n
        elif t == 9:
            it, n = take("<I"), take("<Q")
            if it in _SIZES:
                pos += n * _SIZES[it]
            else:
                for _ in range(n):
                    skip_value(it)
        else:
            pos += _SIZES[t]

    assert bytes(buf[:4]) == b"GGUF" and struct.unpack_from("<I", buf, 4)[0] == 3
    pos = 8
    n_tensors, n_kv = take("<Q"), take("<Q")
    kvs = []  # (key, type, start, end) byte ranges of whole pairs
    for _ in range(n_kv):
        start = pos
        key = bytes(buf[pos + 8:pos + 8 + struct.unpack_from("<Q", buf, pos)[0]]).decode()
        pos += 8 + len(key.encode())
        t = take("<I")
        skip_value(t)
        kvs.append((key, t, start, pos))
    tensors = []  # (name, dims, type, offset)
    for _ in range(n_tensors):
        n = take("<Q")
        name = bytes(buf[pos:pos + n]).decode()
        pos += n
        nd = take("<I")
        dims = [take("<Q") for _ in range(nd)]
        tensors.append((name, dims, take("<I"), take("<Q")))
    return kvs, tensors, pos


def _str(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def truncate(src: str, dst: str, blocks: int) -> None:
    from models.llama3 import gguf
    g = gguf.read(src)
    arch = g.meta["general.architecture"]
    old = int(g.meta[f"{arch}.block_count"])
    assert 0 < blocks < old, (blocks, old)
    align = int(g.meta.get("general.alignment", 32))
    mm = g.mm
    kvs, tensors, end = _parse(memoryview(mm))
    data_start = (end + align - 1) // align * align

    out_kv = []
    for key, t, s, e in kvs:
        v = g.meta[key]
        if key == f"{arch}.block_count":
            out_kv.append(_str(key) + struct.pack("<II", 4, blocks))
        elif t == 9 and isinstance(v, list) and len(v) == old and v and not isinstance(v[0], (str, list)):
            it = struct.unpack_from("<I", mm, s + 8 + len(key.encode()) + 4)[0]
            hdr = s + 8 + len(key.encode()) + 4 + 4 + 8
            out_kv.append(_str(key) + struct.pack("<IIQ", 9, it, blocks) + bytes(mm[hdr:hdr + blocks * _SIZES[it]]))
        else:
            out_kv.append(bytes(mm[s:e]))

    def keep(name):
        return not name.startswith("blk.") or int(name.split(".")[1]) < blocks

    kept = [t for t in tensors if keep(t[0])]
    sizes = {n: g.tensors[n].nbytes for n, *_ in kept}
    infos, off, layout = [], 0, []
    for name, dims, t, src_off in kept:
        infos.append(_str(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
                     + struct.pack("<IQ", t, off))
        layout.append((data_start + src_off, off, sizes[name]))
        off = (off + sizes[name] + align - 1) // align * align
    header = b"GGUF" + struct.pack("<IQQ", 3, len(kept), len(out_kv)) + b"".join(out_kv) + b"".join(infos)
    pad = (-len(header)) % align
    tmp = dst + ".tmp"
    with open(tmp, "wb") as f:
        f.write(header + b"\0" * pad)
        base = f.tell()
        for s_abs, o, n in layout:
            f.seek(base + o)
            for c in range(0, n, 1 << 28):
                f.write(mm[s_abs + c:s_abs + min(n, c + (1 << 28))])
        f.truncate(base + off)
    os.replace(tmp, dst)
    print(f"{dst}: {blocks} / {old} blocks, {len(kept)} tensors, {(base + off) / 1e9:.2f} GB")


def main():
    from models.mn5 import reference_gguf
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--src", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    truncate(a.src or reference_gguf.path(), a.out, a.blocks)


if __name__ == "__main__":
    main()
