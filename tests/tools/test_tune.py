"""lokinfer.tune (docs/autotuning.md): spaces, rule synthesis, the measurement loop's pruning, strategies and budget
fitting, on a fake runner with known per-config costs (no GPU)."""
import random

import pytest

from lokinfer.tune import Space, key_of, measure, run_strategy, synthesize
from lokinfer.tune.search import fit_budget


class FakeRunner:
    """Each config's per-call time = cost(config) * (1 +- noise); counts the timed calls."""

    def __init__(self, cost, noise=0.005, seed=0):
        self.cost, self.noise, self.rng, self.calls = cost, noise, random.Random(seed), {}

    def prepare(self, config):
        return dict(config)

    def time(self, h, calls):
        k = key_of(h)
        self.calls[k] = self.calls.get(k, 0) + calls
        return [self.cost(h) * (1 + self.rng.uniform(-self.noise, self.noise)) for _ in range(calls)]

    def warm(self, h, seconds):
        pass


def test_space_grid_neighbors_random():
    s = Space.parse(["a=1,2,3", "b=x,y"])
    assert s.size == 6 and len(s.grid()) == 6
    nb = s.neighbors({"a": "2", "b": "x"})
    assert {key_of(c) for c in nb} == {"a=1,b=x", "a=3,b=x", "a=2,b=y"}
    r = s.random(4, seed=1)
    assert len(r) == 4 and len({key_of(c) for c in r}) == 4
    assert len(s.random(100)) == 6
    with pytest.raises(ValueError):
        Space.parse(["nope"])


def test_rule_synthesis_keeps_the_default_inside_the_noise():
    def pt(v, w, **med):
        return (v, w, med)
    pts = [pt(32, "direct", direct=1.0, tensor=1.1, unpack=1.3), pt(64, "tensor", tensor=1.0, direct=1.2, unpack=1.5),
           pt(90, "tensor", tensor=1.0, direct=1.3, unpack=1.4), pt(149, "unpack", unpack=1.0, tensor=1.1),
           pt(401, "unpack", unpack=1.0, tensor=1.4)]
    assert synthesize("rows", pts, default="unpack") == "rows<=32:direct; rows<=90:tensor; *:unpack"
    # nominal winners inside the noise (the 2026-11-11 iPhone split-size sweep): the default stays, except where
    # another choice clearly wins
    noisy = [pt(480, "256", **{"0": 1.006, "256": 1.0}), pt(1024, "1024", **{"0": 1.001, "1024": 1.0}),
             pt(2048, "512", **{"0": 1.005, "512": 1.0}), pt(4096, "256", **{"0": 1.003, "256": 1.0}),
             pt(6000, "512", **{"0": 1.034, "512": 1.0})]
    assert synthesize("C", noisy, default="0") == "C<=4096:0; *:512"
    assert synthesize("rows", [pt(5, "x", x=1.0)]) == "x"
    # a 3.6 % "win" on a workload whose rounds wander +-2 % is noise: with the shape's noise attached, the default stays
    assert synthesize("S", [(60, "64x128", {"auto": 1.036, "64x128": 1.0}, 0.02)], default="auto") == "auto"
    assert synthesize("S", [(60, "64x128", {"auto": 1.036, "64x128": 1.0}, 0.002)], default="auto") == "64x128"


def test_measure_prunes_clear_losers_and_ranks():
    cost = {"a=1": 1.0, "a=2": 1.5, "a=3": 1.01}
    r = FakeRunner(lambda c: cost[key_of(c)] * 1e-3)
    res = measure(r, [{"a": "1"}, {"a": "2"}, {"a": "3"}], rounds=6, calls=5, warm_s=0, log=lambda *_: None)
    assert key_of(res[0].config) == "a=1"
    loser = next(x for x in res if key_of(x.config) == "a=2")
    assert loser.dropped_after is not None  # pruned early: fewer calls spent on it
    assert r.calls["a=2"] < r.calls["a=1"]


def test_local_search_walks_to_the_optimum():
    s = Space.parse(["t=1,2,3,4,5,6", "u=a,b"])
    best = {"t": "5", "u": "b"}

    def cost(c):
        return (1.0 + 0.1 * abs(int(c["t"]) - 5) + (0.0 if c["u"] == "b" else 0.2)) * 1e-3
    res = run_strategy(FakeRunner(cost), "local", s, base={"t": "1", "u": "a"}, budget_s=1e6, rounds=3, calls=3,
                       warm_s=0, log=lambda *_: None)
    assert res[0].config == best


def test_explicit_includes_base_and_budget_fit_shrinks():
    res = run_strategy(FakeRunner(lambda c: 1e-3 if c.get("k") == "fast" else 2e-3), "explicit", Space(),
                       base={"k": "slow"}, configs=[{"k": "fast"}], budget_s=1e6, rounds=3, calls=3, warm_s=0,
                       log=lambda *_: None)
    assert {key_of(x.config) for x in res} == {"k=fast", "k=slow"} and res[0].config == {"k": "fast"}
    r, c = fit_budget(0.1, 10, 60.0, rounds=6, calls=10, warm_s=0.5, log=lambda *_: None)
    assert r * c < 60  # shrank from 6 x 10
    assert r >= 3 and c >= 3


def test_pruned_config_never_ranks_above_survivors_under_drift():
    """A config dropped early keeps its early (pre-drift) median; survivors slow down later (heat). The survivor
    must still rank first: medians over different rounds are not comparable."""
    class Drift(FakeRunner):
        def __init__(self):
            super().__init__(lambda c: 0.0)
            self.t = 0

        def time(self, h, calls):
            self.t += 1
            slow = 1.0 + 0.1 * self.t  # everything gets slower over time
            base = {"a=1": 1.0, "a=2": 1.05}[key_of(h)]
            return [base * slow * 1e-3] * calls
    res = measure(Drift(), [{"a": "1"}, {"a": "2"}], rounds=6, calls=3, warm_s=0, min_margin=0.01, noise_k=0,
                  log=lambda *_: None)
    assert key_of(res[0].config) == "a=1" and res[0].dropped_after is None
    assert res[1].dropped_after is not None


def test_local_search_does_not_walk_on_noise():
    """All configs cost the same +- 3 %: the walk must stay at the base (2026-11-11: a Mac decode search moved 7
    steps on 1-3 % noise), and the returned ranking comes from one final alternating run that includes the base."""
    s = Space.parse(["a=1,2,3", "b=1,2,3", "c=x,y"])
    r = FakeRunner(lambda c: 1e-3, noise=0.03, seed=3)
    res = run_strategy(r, "local", s, base={"a": "2", "b": "2", "c": "x"}, budget_s=1e6, rounds=4, calls=3,
                       warm_s=0, log=lambda *_: None)
    assert {"a": "2", "b": "2", "c": "x"} in [x.config for x in res]
    assert len(res) <= 4  # the confirm run: base + final + best few, not every config of every step
