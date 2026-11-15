"""tokenizer.json (HF `tokenizers`, byte-level BPE) -> lokinfer's compact tokenizer file (.lktok), read by
src/speech/tokenizer.cpp (phase 3 F2, docs/impl-notes/phase3-plan.md). Only the byte-level BPE family with an NFC
normalizer and the Qwen2 split pre-tokenizer is accepted (anything else raises).

Format v1, little endian:
  magic b"LKTOK1\\0\\0" | u32 flags (bit 0: NFC, bit 1: Qwen2 pre-tokenizer) | u32 n_ids | u32 n_merges
  | u32 offsets[n_ids + 1] (into the byte blob) | u8 kinds[n_ids] (0 unused, 1 vocab, 2 added, 3 added + special)
  | pad to 4 | u32 merges[n_merges][3] (left id, right id, merged id; rank = index) | bytes blob
Vocab entries are stored as raw bytes (the GPT-2 byte-to-unicode alphabet undone); added tokens as their UTF-8 content.
"""
import json
import struct
from pathlib import Path

MAGIC = b"LKTOK1\0\0"
QWEN2_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|"
               r"\s*[\r\n]+|\s+(?!\S)|\s+")


def _byte_decoder() -> dict[str, int]:
    """GPT-2's bytes_to_unicode, inverted: alphabet character -> byte."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def convert(tokenizer_json: str | Path, out: str | Path) -> Path:
    t = json.loads(Path(tokenizer_json).read_text(encoding="utf-8"))
    model = t["model"]
    if model["type"] != "BPE":
        raise ValueError(f"only byte-level BPE is supported, got {model['type']}")
    if model.get("ignore_merges") or model.get("byte_fallback") or model.get("dropout"):
        raise ValueError("ignore_merges / byte_fallback / dropout BPE options are not supported")
    if (t.get("normalizer") or {}).get("type") != "NFC":
        raise ValueError(f"only the NFC normalizer is supported, got {t.get('normalizer')}")
    pre = t["pre_tokenizer"]
    pts = pre["pretokenizers"] if pre["type"] == "Sequence" else [pre]
    split = [p for p in pts if p["type"] == "Split"]
    if not split or split[0]["pattern"].get("Regex") != QWEN2_SPLIT or split[0]["behavior"] != "Isolated":
        raise ValueError("only the Qwen2 split pre-tokenizer is supported")
    if not any(p["type"] == "ByteLevel" for p in pts) or t["decoder"]["type"] != "ByteLevel":
        raise ValueError("only ByteLevel pre-tokenizer + decoder are supported")
    dec = _byte_decoder()
    vocab = model["vocab"]
    added = {a["id"]: a for a in t["added_tokens"]}
    n_ids = max(max(vocab.values()), max(added) if added else 0) + 1
    entries: list[bytes] = [b""] * n_ids
    kinds = bytearray(n_ids)
    for s, i in vocab.items():
        entries[i] = bytes(dec[c] for c in s)
        kinds[i] = 1
    for i, a in added.items():
        entries[i] = a["content"].encode("utf-8")
        kinds[i] = 3 if a["special"] else 2
    merges = []
    for m in model["merges"]:
        a, b = (m.split(" ", 1) if isinstance(m, str) else m)
        merges.append((vocab[a], vocab[b], vocab[a + b]))
    offsets, blob = [0], bytearray()
    for e in entries:
        blob += e
        offsets.append(len(blob))
    head = MAGIC + struct.pack("<III", 0b11, n_ids, len(merges))
    body = struct.pack(f"<{n_ids + 1}I", *offsets) + bytes(kinds)
    body += b"\0" * (-(len(head) + len(body)) % 4)
    body += struct.pack(f"<{3 * len(merges)}I", *[v for m in merges for v in m])
    out = Path(out)
    out.write_bytes(head + body + bytes(blob))
    return out
