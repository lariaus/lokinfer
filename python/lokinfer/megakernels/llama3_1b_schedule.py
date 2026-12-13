"""Static schedule of the Llama-3.2-1B decode megakernel (megakernels/llama3_1b/mk_llama3_1b.metal) and its validator.

`build(pos, groups, ...)` reproduces, in Python, exactly what every threadgroup of the kernel does in one decode step:
the phases, their units (round robin over the threadgroups), the elements each unit writes and reads, and the grid
barrier index each phase ends with. `validate(schedule)` checks the properties the kernel's correctness rests on (the
public megakernel validators check some of these; none checks exactly-once coverage, docs/megakernels/prior-art.md):

  1. every output element of every phase is written exactly once (coverage, no duplicate unit);
  2. no unit reads an element another unit of the same phase writes (no intra-phase race; a unit may read what it
     writes itself, e.g. the in-place residual row or this step's KV row);
  3. every read is of an element written by an earlier phase (behind a grid barrier) or by the step's inputs;
  4. every threadgroup passes the same number of grid barriers, in the same order (the kernel's barrier targets
     (k + 1) * G assume it);
  5. the KV row `pos` is written by exactly one unit of each layer's attention phase, before any read of it.

The kernel derives its units at run time from pos; tests/megakernels/test_mk_schedule.py keeps this model and the kernel
in step (a changed kernel must change both) and checks that the validator rejects injected faults.
"""
from __future__ import annotations

from dataclasses import dataclass, field

D, QKV, FF, QH, KVH, HD, G_ATTN, NSG = 2048, 3072, 8192, 32, 8, 64, 4, 8
MAX_SPLITS = 32
ALL = "*"  # a read of the whole vector (every element of the buffer)
SIZES = {"h": D, "qkv": QKV, "att": D, "mlp": FF}
PHASES = ("qkv", "attn", "combine", "o", "gateup", "down")


@dataclass
class Unit:
    phase: str
    layer: int
    index: int
    tg: int
    writes: set = field(default_factory=set)  # (buffer, element) pairs; buffers: h, qkv, att, mlp, part, kv<layer>
    reads: set = field(default_factory=set)


@dataclass
class Phase:
    name: str
    layer: int
    units: list
    barrier: int  # the grid barrier index the phase ends with (every threadgroup)


@dataclass
class Schedule:
    pos: int
    groups: int
    splits: int
    tr: bool
    phases: list
    barriers_per_tg: list  # barriers each threadgroup passes (must all be equal)
    inputs: set  # buffers / elements defined before the step: weights are not modelled; kv rows < pos, ids, pos


def splits_for(n: int, kps_steps=((4096, 0),), kps_otherwise: int = 512) -> int:
    """mk_splits / the graph's rule (f16.attn_keys_per_split "keys<=4096:0; *:512" on the iPhone)."""
    kps = kps_otherwise
    for bound, val in kps_steps:
        if n <= bound:
            kps = val
            break
    if kps == 0:
        return min(16, max(1, (n + 127) // 128))
    return min(MAX_SPLITS, max(1, (n + kps - 1) // kps))


def _attn_unit_io(u: Unit, pos: int, splits: int, layer: int):
    n = pos + 1
    chunk = (n + splits - 1) // splits
    hx, s = u.index % (QH // G_ATTN), u.index // (QH // G_ATTN)
    hq0 = hx * G_ATTN
    kvh = hq0 // (QH // KVH)
    j_beg = min(n, s * chunk)
    j_end = min(n, j_beg + chunk)
    for g in range(G_ATTN):
        u.reads |= {("qkv", (hq0 + g) * HD + j) for j in range(HD)}
    owns = j_beg <= pos < j_end
    kvb = f"kv{layer}"
    if owns:  # RoPE'd K row and the V row at pos
        u.reads |= {("qkv", (QH + kvh) * HD + j) for j in range(HD)}
        u.reads |= {("qkv", (QH + KVH + kvh) * HD + j) for j in range(HD)}
        u.writes |= {(kvb, ("k", pos, kvh * HD + j)) for j in range(HD)}
        u.writes |= {(kvb, ("v", pos, kvh * HD + j)) for j in range(HD)}
    for j in range(j_beg, j_end):
        u.reads |= {(kvb, ("k", j, kvh * HD)), (kvb, ("v", j, kvh * HD))}  # one representative element per row
    if splits == 1:
        u.writes |= {("att", (hq0 + g) * HD + e) for g in range(G_ATTN) for e in range(HD)}
    else:
        u.writes |= {("part", (hq0 + g, s)) for g in range(G_ATTN)}


def build(pos: int, groups: int, layers: int = 16, tr_min_keys: int = 1024, kps_steps=((4096, 0),),
          kps_otherwise: int = 512) -> Schedule:
    n = pos + 1
    splits = splits_for(n, kps_steps, kps_otherwise)
    inputs = {("kvrow", j) for j in range(pos)}
    phases, barrier = [], 0
    emb = Unit("embed", -1, 0, 0, writes={("h", c) for c in range(D)})
    phases.append(Phase("embed", -1, [emb], barrier))
    barrier += 1
    for layer in range(layers):
        for name in PHASES:
            if name == "combine" and splits == 1:
                continue
            count = {"qkv": QKV, "attn": (QH // G_ATTN) * splits, "combine": QH // NSG, "o": D, "gateup": FF,
                     "down": D}[name]
            units = []
            for i in range(count):
                u = Unit(name, layer, i, i % groups)
                if name == "qkv":
                    u.reads.add(("h", ALL))
                    u.writes.add(("qkv", i))
                elif name == "attn":
                    _attn_unit_io(u, pos, splits, layer)
                elif name == "combine":
                    for hh in range(i * NSG, (i + 1) * NSG):
                        u.reads |= {("part", (hh, s)) for s in range(splits)}
                        u.writes |= {("att", hh * HD + e) for e in range(HD)}
                elif name == "o":
                    u.reads |= {("att", ALL), ("h", i)}
                    u.writes.add(("h", i))
                elif name == "gateup":
                    u.reads.add(("h", ALL))
                    u.writes.add(("mlp", i))
                elif name == "down":
                    u.reads |= {("mlp", ALL), ("h", i)}
                    u.writes.add(("h", i))
                units.append(u)
            phases.append(Phase(name, layer, units, barrier))
            barrier += 1
    return Schedule(pos, groups, splits, n >= tr_min_keys > 0, phases, [barrier] * groups, inputs)


def expected_outputs(ph: Phase, sched: Schedule) -> set:
    """The elements phase `ph` must write (each exactly once)."""
    if ph.name == "embed":
        return {("h", c) for c in range(D)}
    if ph.name == "qkv":
        return {("qkv", i) for i in range(QKV)}
    if ph.name == "attn":
        kv = {(f"kv{ph.layer}", (w, sched.pos, h * HD + j)) for w in ("k", "v") for h in range(KVH) for j in range(HD)}
        if sched.splits == 1:
            return kv | {("att", c) for c in range(D)}
        return kv | {("part", (h, s)) for h in range(QH) for s in range(sched.splits)}
    if ph.name == "combine":
        return {("att", c) for c in range(D)}
    if ph.name in ("o", "down"):
        return {("h", i) for i in range(D)}
    if ph.name == "gateup":
        return {("mlp", i) for i in range(FF)}
    raise ValueError(ph.name)


def validate(s: Schedule) -> list[str]:
    """[] when the schedule is correct, else one message per violation (stops early per phase)."""
    errors = []
    if len(set(s.barriers_per_tg)) != 1:
        errors.append(f"threadgroups pass different barrier counts: {sorted(set(s.barriers_per_tg))}")
    written_before = set()  # elements written by earlier phases (visible after their barrier)
    last_barrier = -1
    for ph in s.phases:
        if ph.barrier <= last_barrier:
            errors.append(f"{ph.name} L{ph.layer}: barrier {ph.barrier} not after {last_barrier}")
        last_barrier = ph.barrier
        count = {}
        for u in ph.units:
            if not 0 <= u.tg < s.groups:
                errors.append(f"{ph.name} L{ph.layer} unit {u.index}: threadgroup {u.tg} outside the grid")
            for w in u.writes:
                count[w] = count.get(w, 0) + 1
        want = expected_outputs(ph, s)
        dup = [w for w, c in count.items() if c > 1]
        missing = want - count.keys()
        extra = count.keys() - want
        if dup:
            errors.append(f"{ph.name} L{ph.layer}: {len(dup)} elements written more than once, e.g. {sorted(dup)[:2]}")
        if missing:
            errors.append(f"{ph.name} L{ph.layer}: {len(missing)} output elements never written, e.g. {sorted(missing)[:2]}")
        if extra:
            errors.append(f"{ph.name} L{ph.layer}: {len(extra)} unexpected writes, e.g. {sorted(extra)[:2]}")
        owner = {}
        for u in ph.units:
            for w in u.writes:
                owner.setdefault(w, u.index)
        phase_bufs = {w[0] for w in owner}
        full_ok = {}
        for u in ph.units:
            for r in u.reads:
                if r[1] == ALL:
                    buf = r[0]
                    if buf in phase_bufs:
                        errors.append(f"{ph.name} L{ph.layer} unit {u.index}: reads all of {buf}, which this phase "
                                      "writes (race)")
                        break
                    if buf not in full_ok:
                        full_ok[buf] = all((buf, c) in written_before for c in range(SIZES[buf]))
                    if not full_ok[buf]:
                        errors.append(f"{ph.name} L{ph.layer} unit {u.index}: reads all of {buf} before every element "
                                      "is written")
                        break
                    continue
                if r in owner and owner[r] != u.index:
                    errors.append(f"{ph.name} L{ph.layer} unit {u.index}: reads {r} written by unit {owner[r]} in the "
                                  "same phase (race)")
                    break
                if r in owner:  # its own write (in-place residual, this step's KV row): fine
                    continue
                buf, el = r
                if buf.startswith("kv"):
                    if el[1] < s.pos or (buf, (el[0], el[1], el[2])) in written_before:
                        continue
                    if (buf, el) in written_before:
                        continue
                    errors.append(f"{ph.name} L{ph.layer} unit {u.index}: reads KV row {el[1]} before it is written")
                    break
                if r not in written_before:
                    errors.append(f"{ph.name} L{ph.layer} unit {u.index}: reads {r} before any phase wrote it")
                    break
        written_before |= set(count)
    return errors
