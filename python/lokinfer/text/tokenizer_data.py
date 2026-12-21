"""tokenizer.json (HF `tokenizers`, byte-level BPE) -> lokinfer's compact tokenizer file (.lktok), read by
src/text/tokenizer.cpp (phase 3 F2, docs/impl-notes/phase3-plan.md; Llama 3 added 2026-11-29,
docs/impl-notes/llama3-e2e-plan.md). Accepted: byte-level BPE, normalizer NFC or none, the Qwen2 or Llama 3 split
pre-tokenizer, ignore_merges on or off; or the SentencePiece-style BPE family (Gemma 4, 2026-12-19: byte_fallback,
normalizer Replace(" " -> "\u2581"), decoder Replace + ByteFallback + Fuse). Anything else raises, naming the field. Added tokens: the union of
tokenizer.json's added_tokens and the added_tokens_decoder of the tokenizer_config.json next to it (transformers'
AutoTokenizer view; details doc "The encode pipeline").

Format v1, little endian:
  magic b"LKTOK1\\0\\0" | u32 flags (bit 0: NFC, bit 1: Qwen2-family split, bit 2: \\p{N}{1,3} digit runs (Llama 3),
  bit 3: ignore_merges, bit 4: SPM BPE, bit 5: combining marks in letter runs (Qwen3.5 / 3.8)) | u32 n_ids | u32 n_merges
  | u32 offsets[n_ids + 1] (into the byte blob) | u8 kinds[n_ids] (0 unused, 1 vocab, 2 added, 3 added + special,
  4 byte-fallback row: its byte)
  | pad to 4 | u32 merges[n_merges][3] (left id, right id, merged id; rank = index) | bytes blob
Vocab entries are stored as raw bytes (the GPT-2 byte-to-unicode alphabet undone; SPM: "\u2581" -> " ", "<0xHH>" -> the
byte); added tokens as their UTF-8 content.
"""
import json
import struct
from pathlib import Path

MAGIC = b"LKTOK1\0\0"
QWEN2_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|"
               r"\s*[\r\n]+|\s+(?!\S)|\s+")
LLAMA3_SPLIT = QWEN2_SPLIT.replace(r"|\p{N}|", r"|\p{N}{1,3}|")
# Qwen3.5 / 3.8: combining marks join letter runs (flag bit 5)
QWEN35_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|"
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


SPM_DECODER = [{"type": "Replace", "pattern": {"String": "\u2581"}, "content": " "}, {"type": "ByteFallback"},
               {"type": "Fuse"}]


def _is_spm(t: dict) -> bool:
    """The SentencePiece-style BPE family (Gemma 4): byte_fallback, normalizer Replace(" " -> "\u2581"), no effective
    pre-split, decoder Replace(\u2581 -> " ") + ByteFallback + Fuse."""
    norm, pre, dec = t.get("normalizer") or {}, t.get("pre_tokenizer"), t.get("decoder") or {}
    return (t["model"].get("byte_fallback") is True and norm.get("type") == "Replace"
            and norm.get("pattern") == {"String": " "} and norm.get("content") == "\u2581"
            and (pre is None or (pre.get("type") == "Split" and pre.get("pattern") == {"String": " "}))
            and dec.get("type") == "Sequence" and dec.get("decoders") == SPM_DECODER)


def _convert_spm(t: dict, added: dict, out: Path) -> Path:
    """Entries stored decoded: "\u2581" -> " " in vocab rows, a byte-fallback row "<0xHH>" -> the byte (kind 4), so
    decode is a byte concatenation; merges as ids (rank = index)."""
    import re
    model = t["model"]
    if model.get("dropout") or model.get("continuing_subword_prefix") or model.get("end_of_word_suffix"):
        raise ValueError("SPM BPE: dropout / subword prefix / suffix are not supported")
    vocab = model["vocab"]
    n_ids = max(max(vocab.values()), max(added) if added else 0) + 1
    entries: list[bytes] = [b""] * n_ids
    kinds = bytearray(n_ids)
    for s, i in vocab.items():
        m = re.fullmatch(r"<0x([0-9A-F]{2})>", s)
        if m:
            entries[i], kinds[i] = bytes([int(m.group(1), 16)]), 4
        else:
            entries[i], kinds[i] = s.replace("\u2581", " ").encode("utf-8"), 1
    if sorted(e[0] for e, k in zip(entries, kinds) if k == 4) != list(range(256)):
        raise ValueError("SPM BPE: byte_fallback needs the 256 <0xHH> rows")
    for i, a in added.items():
        entries[i] = a["content"].encode("utf-8")
        kinds[i] = 3 if a["special"] else 2
    merges = []
    for m in model["merges"]:
        a, b = (m.split(" ", 1) if isinstance(m, str) else m)
        merges.append((vocab[a], vocab[b], vocab[a + b]))
    return _write(out, 0b10000, n_ids, entries, kinds, merges)


def _write(out, flags, n_ids, entries, kinds, merges) -> Path:
    offsets, blob = [0], bytearray()
    for e in entries:
        blob += e
        offsets.append(len(blob))
    head = MAGIC + struct.pack("<III", flags, n_ids, len(merges))
    body = struct.pack(f"<{n_ids + 1}I", *offsets) + bytes(kinds)
    body += b"\0" * (-(len(head) + len(body)) % 4)
    body += struct.pack(f"<{3 * len(merges)}I", *[v for m in merges for v in m])
    out = Path(out)
    out.write_bytes(head + body + bytes(blob))
    return out


def _added(t: dict, tokenizer_json) -> dict:
    added = {a["id"]: a for a in t["added_tokens"]}
    cfg = Path(tokenizer_json).with_name("tokenizer_config.json")
    if cfg.exists():  # added tokens declared only in tokenizer_config.json (Qwen3.5: 7 of them)
        for k, a in (json.loads(cfg.read_text(encoding="utf-8")).get("added_tokens_decoder") or {}).items():
            added.setdefault(int(k), a)
    return added


def convert(tokenizer_json: str | Path, out: str | Path) -> Path:
    t = json.loads(Path(tokenizer_json).read_text(encoding="utf-8"))
    model = t["model"]
    if model["type"] != "BPE":
        raise ValueError(f"only byte-level BPE is supported, got {model['type']}")
    if _is_spm(t):
        return _convert_spm(t, _added(t, tokenizer_json), Path(out))
    if model.get("byte_fallback") or model.get("dropout"):
        raise ValueError("model.byte_fallback / model.dropout BPE options are not supported")
    flags = 0b10
    norm = t.get("normalizer")
    if norm is not None and norm.get("type") != "NFC":
        raise ValueError(f"normalizer: only NFC or none is supported, got {norm}")
    if norm is not None:
        flags |= 0b1
    if model.get("ignore_merges"):
        flags |= 0b1000
    pre = t["pre_tokenizer"]
    pts = pre["pretokenizers"] if pre["type"] == "Sequence" else [pre]
    split = [p for p in pts if p["type"] == "Split"]
    regex = split[0]["pattern"].get("Regex") if split else None
    if not split or regex not in (QWEN2_SPLIT, LLAMA3_SPLIT, QWEN35_SPLIT) or split[0]["behavior"] != "Isolated":
        raise ValueError(f"pre_tokenizer: only the Qwen2, Qwen3.5 or Llama 3 split regex is supported, got {regex!r}")
    if regex == LLAMA3_SPLIT:
        flags |= 0b100
    if regex == QWEN35_SPLIT:
        flags |= 0b100000
    if not any(p["type"] == "ByteLevel" for p in pts) or t["decoder"]["type"] != "ByteLevel":
        raise ValueError("pre_tokenizer / decoder: only ByteLevel is supported")
    dec = _byte_decoder()
    vocab = model["vocab"]
    added = _added(t, tokenizer_json)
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
    return _write(out, flags, n_ids, entries, kinds, merges)


# GGUF tokenizer.ggml.token_type values (llama.cpp llama_token_type)
_GGUF_NORMAL, _GGUF_UNKNOWN, _GGUF_CONTROL, _GGUF_USER, _GGUF_UNUSED, _GGUF_BYTE = 1, 2, 3, 4, 5, 6


def convert_gguf(meta: dict, out: str | Path) -> Path:
    """A GGUF file's tokenizer.ggml.* metadata -> .lktok (2026-12-21, Mistral 5 Nano). Byte-level BPE ("gpt2") with the
    tekken-num3 pre-tokenizer; as llama.cpp's vocab loader: ignore_merges on, control tokens special, user-defined
    tokens added (non-special), everything else a byte-level vocabulary row."""
    if meta.get("tokenizer.ggml.model") != "gpt2":
        raise ValueError(f"only byte-level BPE (gpt2) is supported, got {meta.get('tokenizer.ggml.model')!r}")
    pre = meta.get("tokenizer.ggml.pre")
    if pre != "tekken-num3":
        raise ValueError(f"tokenizer.ggml.pre: only tekken-num3 is supported from GGUF, got {pre!r}")
    flags = 0b10 | 0b1000 | 0b1000000  # kTokQwen2Split | kTokIgnoreMerges | kTokTekkenNum3
    tokens, types = list(meta["tokenizer.ggml.tokens"]), list(meta["tokenizer.ggml.token_type"])
    dec = _byte_decoder()
    n_ids = len(tokens)
    entries: list[bytes] = [b""] * n_ids
    kinds = bytearray(n_ids)
    ids = {}
    for i, (s, ty) in enumerate(zip(tokens, types)):
        if ty == _GGUF_CONTROL:
            entries[i], kinds[i] = s.encode("utf-8"), 3
        elif ty == _GGUF_USER:
            entries[i], kinds[i] = s.encode("utf-8"), 2
        else:
            entries[i], kinds[i] = bytes(dec[c] for c in s), 1
            ids.setdefault(s, i)
    merges = []
    for m in meta["tokenizer.ggml.merges"]:
        a, b = m.split(" ", 1)
        merges.append((ids[a], ids[b], ids[a + b]))
    return _write(out, flags, n_ids, entries, kinds, merges)
