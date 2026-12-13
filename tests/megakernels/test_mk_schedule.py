"""The Llama-3.2-1B megakernel's static schedule model + validator (python/lokinfer/megakernels/llama3_1b_schedule.py):
the real schedules validate at every plan context and grid size, and every injected fault is rejected. Pure Python."""
import copy

import pytest

from lokinfer.megakernels import llama3_1b_schedule as S

pytestmark = pytest.mark.megakernels

POSITIONS = [0, 127, 1023, 1535, 4095, 4096, 8319]  # plan contexts (C = pos): 1 split, TR edge, 12 / 17 splits


@pytest.mark.parametrize("pos", POSITIONS)
@pytest.mark.parametrize("groups", [1, 7, 84])
def test_real_schedules_validate(pos, groups):
    s = S.build(pos, groups, layers=2)
    assert S.validate(s) == []
    assert s.splits == S.splits_for(pos + 1)


def test_split_rule_matches_the_graph():
    # attention_rope_kv_opt on the iPhone: auto (min(16, ceil(n / 128))) up to 4096 keys, then 512 keys per split
    assert [S.splits_for(n) for n in (1, 128, 129, 1536, 2048, 4096, 4097, 8320, 20000)] == [1, 1, 2, 12, 16, 16, 9, 17, 32]


def _sched(pos=1535):
    return S.build(pos, 84, layers=1)


def _phase(s, name):
    return next(p for p in s.phases if p.name == name)


def _fault(fn, pos=1535):
    s = _sched(pos)
    fn(s)
    return S.validate(s)


def test_rejects_dropped_unit():
    assert any("never written" in e for e in _fault(lambda s: _phase(s, "o").units.pop(5)))


def test_rejects_duplicated_unit():
    assert any("more than once" in e for e in _fault(lambda s: _phase(s, "gateup").units.append(
        copy.deepcopy(_phase(s, "gateup").units[3]))))


def test_rejects_wrong_split_count():
    def f(s):  # the attention units computed with one split fewer than the combine expects
        s.splits += 1
    assert S.validate(_sched()) == [] and _fault(f)


def test_rejects_read_before_barrier():
    def f(s):  # the O rows moved into the attention phase: they read att in the phase that writes it
        o, a = _phase(s, "o"), _phase(s, "attn")
        a.units.append(o.units.pop(0))
    errs = _fault(f)
    assert any("race" in e or "unexpected" in e for e in errs) and any("never written" in e for e in errs)


def test_rejects_missing_barrier_between_phases():
    def f(s):  # gate/up and down in one phase (no barrier): down reads all of mlp while it is being written
        gu, dn = _phase(s, "gateup"), _phase(s, "down")
        gu.units += dn.units
        s.phases.remove(dn)
    assert any("race" in e for e in _fault(f))


def test_rejects_uneven_barrier_counts():
    def f(s):
        s.barriers_per_tg[3] -= 1
    assert any("different barrier counts" in e for e in _fault(f))


def test_rejects_kv_row_read_before_write():
    def f(s):  # the unit owning pos no longer writes the new K / V row
        a = _phase(s, "attn")
        for u in a.units:
            u.writes = {w for w in u.writes if not w[0].startswith("kv")}
    errs = _fault(f)
    assert any("never written" in e for e in errs) and any("KV row" in e for e in errs)


def test_rejects_threadgroup_outside_grid():
    def f(s):
        _phase(s, "qkv").units[0].tg = s.groups
    assert any("outside the grid" in e for e in _fault(f))
