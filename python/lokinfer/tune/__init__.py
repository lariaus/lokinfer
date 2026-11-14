"""Autotuning (docs/autotuning.md): search spaces of runtime settings, device runners, strategies (explicit / grid /
local / random) under a time budget with successive-halving pruning, per-shape sweeps collapsed into tune rules,
a results log. CLI: prof-lokinfer autotune."""
from .rules import synthesize
from .search import Result, measure, run_strategy
from .space import Param, Space, key_of

__all__ = ["Param", "Space", "key_of", "Result", "measure", "run_strategy", "synthesize", "tune", "sweep"]


def tune(workload: str, device: str, *, shape: dict | None = None, strategy: str = "explicit", space=None,
         base: dict | None = None, configs: list[dict] | None = None, budget_s: float = 600.0, rounds: int = 6,
         calls: int = 10, warm_s: float = 0.5, n_random: int = 24, log=print) -> list[Result]:
    """One workload at one shape: run the strategy, log the ranking, record it (perf/tuning/<device>.jsonl)."""
    from . import store, workloads
    from .runners import make_runner

    make_model, inputs = workloads.get(workload, device, dict(shape or {}))
    runner = make_runner(device, make_model, inputs)
    try:
        res = run_strategy(runner, strategy, space or Space(), base=base, configs=configs, n_random=n_random,
                           budget_s=budget_s, rounds=rounds, calls=calls, warm_s=warm_s, log=log)
    finally:
        runner.close()
    best = res[0].median
    log(f"  ranking ({workload} {shape or ''}):")
    for r in res:
        cut = f"  (dropped after round {r.dropped_after + 1})" if r.dropped_after is not None else ""
        log(f"    {r.median * 1e3:9.3f} ms  +{100 * (r.median / best - 1):5.1f} %  {key_of(r.config)}{cut}")
    store.record(device, {"workload": workload, "shape": shape or {}, "strategy": strategy,
                          "results": [{"config": r.config, "median_ms": r.median * 1e3, "noise": r.noise,
                                       "samples": len(r.samples), "dropped_after": r.dropped_after} for r in res]})
    return res


def sweep(workload: str, device: str, var: str, values: list, *, setting: str, choices: list[str],
          budget_s: float = 1200.0, rounds: int = 5, calls: int = 8, warm_s: float = 0.3, tie: float = 0.02,
          case_template: str | None = None, shape: dict | None = None, fixed: dict | None = None,
          log=print) -> str:
    """The same explicit candidate set (setting = each choice) at every shape value -> per-shape winners -> a rule
    'var<=...:choice; *:choice' for `setting`. The budget is split evenly over the shapes. case_template ("decode C={C}")
    turns each value into a whole-model workload's case; `shape` holds the workload's other, fixed shape parameters;
    `fixed` settings apply to every candidate (e.g. the kernel options a path choice depends on)."""
    points = []
    per = budget_s / max(len(values), 1)
    for v in values:
        log(f"== {workload} {var}={v}")
        sh = {**(shape or {}), **({"case": case_template.format(**{var: v})} if case_template else {var: v})}
        fx = dict(fixed or {})
        res = tune(workload, device, shape=sh, strategy="explicit", base={**fx, setting: choices[0]},
                   configs=[{**fx, setting: ch} for ch in choices], budget_s=per, rounds=rounds, calls=calls,
                   warm_s=warm_s, log=log)
        med = {r.config.get(setting): r.median for r in res if setting in r.config}
        import statistics as _st
        noise = _st.median([r.noise for r in res if r.dropped_after is None] or [0.0])
        points.append((int(v), res[0].config.get(setting, choices[0]), med, noise))
    rule = synthesize(var, points, tie=tie, default=choices[0])  # choices[0] = the incumbent
    log(f"  rule for {setting}: {rule}")
    return rule
