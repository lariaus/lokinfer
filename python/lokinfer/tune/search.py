"""Search strategies and the measurement loop (docs/autotuning.md).

measure(): every candidate runs `calls` timed calls per round, candidates alternating within each round so heat and
background load drift hit them equally; after `min_rounds`, candidates whose median is worse than the best by more
than the margin (max(min_margin, k x the observed round-to-round noise)) are dropped (successive halving), so the
rounds are spent on the contenders. Strategies decide WHICH configs to measure:
- explicit: the given list (you already know the candidates; the common case)
- grid: the full product of the space (small spaces only)
- local: coordinate descent from a base config, one param moved one step at a time while it helps (refinement)
- random: n samples of a big space, then a local polish of the best (thorough, long)
"""
from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field

from .space import Space, key_of


@dataclass
class Result:
    config: dict
    samples: list[float] = field(default_factory=list)  # seconds per call (all rounds)
    round_medians: list[float] = field(default_factory=list)
    dropped_after: int | None = None  # round index it was pruned at

    @property
    def median(self) -> float:
        return statistics.median(self.samples) if self.samples else float("inf")

    @property
    def noise(self) -> float:
        """Relative spread of its per-round medians (0 with < 2 rounds)."""
        r = self.round_medians
        if len(r) < 2:
            return 0.0
        return (max(r) - min(r)) / (2 * statistics.median(r))


def measure(runner, configs: list[dict], *, rounds: int = 6, calls: int = 10, warm_s: float = 0.5,
            min_rounds: int = 2, min_margin: float = 0.02, noise_k: float = 3.0, prune: bool = True,
            log=print) -> list[Result]:
    """Alternating timed rounds over `configs` with successive halving. Returns results, best first."""
    handles, results = [], []
    for c in configs:
        handles.append(runner.prepare(c))
        results.append(Result(dict(c)))
    alive = list(range(len(configs)))
    for r in range(rounds):
        for i in alive:
            runner.warm(handles[i], warm_s)
            ts = runner.time(handles[i], calls)
            results[i].samples += ts
            results[i].round_medians.append(statistics.median(ts))
        if prune and r + 1 >= min_rounds and len(alive) > 1:
            best = min(results[i].median for i in alive)
            noise = statistics.median([results[i].noise for i in alive]) if alive else 0.0
            margin = max(min_margin, noise_k * noise)
            keep = [i for i in alive if results[i].median <= best * (1 + margin)]
            for i in alive:
                if i not in keep:
                    results[i].dropped_after = r
            if len(keep) < len(alive):
                log(f"    round {r + 1}: kept {len(keep)} / {len(alive)} (margin {margin * 100:.1f} %)")
            alive = keep
    # survivors first (all rounds: comparable); pruned ones after, whatever their early medians (drift across rounds
    # can make an early, partial median look best: 2026-11-11, a config dropped at round 2 ranked first)
    return sorted(results, key=lambda x: (x.dropped_after is not None, x.median))


def estimate_seconds(per_call_s: float, n_configs: int, rounds: int, calls: int, warm_s: float,
                     prepare_s: float = 1.0) -> float:
    """Upper bound (no pruning) of a measure() run's wall time."""
    return n_configs * (prepare_s + rounds * (warm_s + calls * per_call_s))


def probe(runner, config: dict, calls: int = 3) -> float:
    """Median seconds per call of one config (to size the plan)."""
    h = runner.prepare(config)
    runner.warm(h, 0.2)
    return statistics.median(runner.time(h, calls))


def fit_budget(per_call_s: float, n_configs: int, budget_s: float, rounds: int, calls: int, warm_s: float,
               log=print) -> tuple[int, int]:
    """Shrink calls, then rounds, until the unpruned estimate fits the budget (rounds >= 3, calls >= 3)."""
    est = estimate_seconds(per_call_s, n_configs, rounds, calls, warm_s)
    while est > budget_s and (calls > 3 or rounds > 3):
        if calls > 3:
            calls = max(3, calls // 2)
        else:
            rounds -= 1
        est = estimate_seconds(per_call_s, n_configs, rounds, calls, warm_s)
    log(f"  plan: {n_configs} configs x {rounds} rounds x {calls} calls, ~{est / 60:.1f} min unpruned"
        f" (budget {budget_s / 60:.1f} min)")
    if est > budget_s * 1.5:
        log("  WARNING: still over budget at the minimum rounds / calls: fewer configs needed (explicit / local)")
    return rounds, calls


def run_strategy(runner, strategy: str, space: Space, *, base: dict | None = None, configs: list[dict] | None = None,
                 n_random: int = 24, budget_s: float = 600.0, rounds: int = 6, calls: int = 10, warm_s: float = 0.5,
                 log=print) -> list[Result]:
    """Runs a strategy within the time budget; returns every measured config's result, best first."""
    base = dict(base or {})
    t0 = time.time()
    per_call = probe(runner, base)
    log(f"  probe: {per_call * 1e3:.3f} ms per call")
    if strategy == "explicit":
        cands = [dict(c) for c in (configs or [])] or [base]
        if base not in cands:
            cands.insert(0, base)
    elif strategy == "grid":
        cands = [{**base, **c} for c in space.grid()]
    elif strategy == "random":
        cands = [{**base, **c} for c in space.random(n_random)]
    elif strategy == "local":
        return _local(runner, space, base, per_call, budget_s, rounds, calls, warm_s, log)
    else:
        raise ValueError(f"unknown strategy {strategy}")
    cands = _dedup(cands)
    r, c = fit_budget(per_call, len(cands), budget_s, rounds, calls, warm_s, log)
    res = measure(runner, cands, rounds=r, calls=c, warm_s=warm_s, log=log)
    if strategy == "random" and time.time() - t0 < budget_s * 0.6:  # polish the winner locally with what is left
        log("  random: local polish around the best")
        left = budget_s - (time.time() - t0)
        res = _merge(res, _local(runner, space, res[0].config, per_call, left, r, c, warm_s, log))
    return res


def _local(runner, space, base, per_call, budget_s, rounds, calls, warm_s, log, min_margin: float = 0.02,
           noise_k: float = 3.0) -> list[Result]:
    """Coordinate descent: measure the current config + its neighbors; move while a neighbor wins clearly."""
    t0, seen, cur, all_res = time.time(), set(), dict(base), []
    while True:
        cands = _dedup([cur] + [n for n in space.neighbors(cur) if key_of(n) not in seen])
        if len(cands) == 1:
            break
        left = budget_s - (time.time() - t0)
        if left <= 0:
            log("  local: budget spent")
            break
        r, c = fit_budget(per_call, len(cands), left, rounds, calls, warm_s, log)
        res = measure(runner, cands, rounds=r, calls=c, warm_s=warm_s, log=log)
        for x in res:
            seen.add(key_of(x.config))
        all_res = _merge(all_res, res)
        cur_res = next(x for x in res if key_of(x.config) == key_of(cur))
        if key_of(res[0].config) == key_of(cur) or not _clear_win(res[0], cur_res, min_margin, noise_k):
            break  # only move on a clear win (2026-11-11: moving on 1-3 % noise walked 7 steps into a worse config)
        log(f"  local: moved to {key_of(res[0].config)}")
        cur = res[0].config
    return _confirm(runner, all_res, cur, base, rounds, calls, warm_s, log)


def _clear_win(a: Result, b: Result, min_margin: float, noise_k: float) -> bool:
    """a beats b by more than max(min_margin, noise_k x their noise), both measured in the same run."""
    margin = max(min_margin, noise_k * max(a.noise, b.noise))
    return a.median * (1 + margin) < b.median


def _confirm(runner, res: list[Result], cur: dict, base: dict, rounds: int, calls: int, warm_s: float, log,
             top: int = 3) -> list[Result]:
    """Medians from different steps are not comparable (heat drifts between steps): re-measure the base, the final
    config and the best few once more in ONE alternating run, which is the ranking returned."""
    cands = _dedup([base, cur] + [x.config for x in res if x.dropped_after is None][:top])
    if len(cands) == 1:
        return res
    log(f"  confirm: {len(cands)} configs in one alternating run")
    return measure(runner, cands, rounds=max(rounds, 5), calls=calls, warm_s=warm_s, log=log)


def _dedup(cands: list[dict]) -> list[dict]:
    seen, out = set(), []
    for c in cands:
        k = key_of(c)
        if k not in seen:
            seen.add(k)
            out.append(c)
    return out


def _merge(a: list[Result], b: list[Result]) -> list[Result]:
    by = {key_of(x.config): x for x in a}
    for x in b:
        if key_of(x.config) not in by or x.median < by[key_of(x.config)].median:
            by[key_of(x.config)] = x
    return sorted(by.values(), key=lambda x: (x.dropped_after is not None, x.median))
