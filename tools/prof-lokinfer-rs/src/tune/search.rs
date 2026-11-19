//! lokinfer/tune/search.py: search strategies and the measurement loop (docs/autotuning.md).
//!
//! measure(): every candidate runs `calls` timed calls per round, candidates alternating within each round so heat
//! and background load drift hit them equally; after `min_rounds`, candidates whose median is worse than the best by
//! more than the margin (max(min_margin, k x the observed round-to-round noise)) are dropped (successive halving).
//! Strategies decide WHICH configs to measure: explicit / grid / local / random.
use std::cmp::Ordering;
use std::collections::HashSet;
use std::time::Instant;

use super::config::Config;
use super::space::{key_of, Space};
use crate::pyfmt::fmt_f64;
use crate::stats::median;

/// A device runner: one handle per config, timed calls, warm-up (python/lokinfer/tune/runners.py).
pub trait Runner {
    type Handle;
    fn prepare(&mut self, config: &Config) -> Self::Handle;
    /// Seconds per call, `calls` of them.
    fn time(&mut self, h: &Self::Handle, calls: usize) -> Vec<f64>;
    fn warm(&mut self, h: &Self::Handle, secs: f64);
    fn close(&mut self);
}

/// The log sink (Python's `log=print`: one call per line, no trailing newline).
pub type Log<'a> = &'a mut dyn FnMut(&str);

/// One measured config (Python's `Result` dataclass).
#[derive(Debug, Clone, PartialEq)]
pub struct Result {
    pub config: Config,
    /// Seconds per call (all rounds).
    pub samples: Vec<f64>,
    pub round_medians: Vec<f64>,
    /// The round index it was pruned at.
    pub dropped_after: Option<usize>,
}

impl Result {
    pub fn new(config: Config) -> Self {
        Result { config, samples: Vec::new(), round_medians: Vec::new(), dropped_after: None }
    }

    /// `statistics.median(samples)`, inf without samples.
    pub fn median(&self) -> f64 {
        if self.samples.is_empty() {
            f64::INFINITY
        } else {
            median(&self.samples)
        }
    }

    /// Relative spread of its per-round medians (0 with < 2 rounds).
    pub fn noise(&self) -> f64 {
        let r = &self.round_medians;
        if r.len() < 2 {
            return 0.0;
        }
        let mx = r.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mn = r.iter().copied().fold(f64::INFINITY, f64::min);
        (mx - mn) / (2.0 * median(r))
    }
}

fn cmp_f64(a: f64, b: f64) -> Ordering {
    a.partial_cmp(&b).unwrap_or(Ordering::Equal)
}

/// `sorted(results, key=lambda x: (x.dropped_after is not None, x.median))` (stable).
fn rank(mut v: Vec<Result>) -> Vec<Result> {
    v.sort_by(|a, b| {
        (a.dropped_after.is_some())
            .cmp(&b.dropped_after.is_some())
            .then_with(|| cmp_f64(a.median(), b.median()))
    });
    v
}

/// measure()'s keyword arguments, with Python's defaults.
#[derive(Debug, Clone, Copy)]
pub struct MeasureParams {
    pub rounds: usize,
    pub calls: usize,
    pub warm_s: f64,
    pub min_rounds: usize,
    pub min_margin: f64,
    pub noise_k: f64,
    pub prune: bool,
}

impl Default for MeasureParams {
    fn default() -> Self {
        MeasureParams { rounds: 6, calls: 10, warm_s: 0.5, min_rounds: 2, min_margin: 0.02, noise_k: 3.0, prune: true }
    }
}

impl MeasureParams {
    /// The defaults with these rounds / calls / warm-up (how the strategies call measure()).
    pub fn with(rounds: usize, calls: usize, warm_s: f64) -> Self {
        MeasureParams { rounds, calls, warm_s, ..Default::default() }
    }
}

/// Alternating timed rounds over `configs` with successive halving. Returns results, best first: survivors (all
/// rounds: comparable) by median, then the pruned ones by median.
pub fn measure<R: Runner + ?Sized>(runner: &mut R, configs: &[Config], p: MeasureParams, log: Log) -> Vec<Result> {
    let mut handles = Vec::with_capacity(configs.len());
    let mut results = Vec::with_capacity(configs.len());
    for c in configs {
        handles.push(runner.prepare(c));
        results.push(Result::new(c.clone()));
    }
    let mut alive: Vec<usize> = (0..configs.len()).collect();
    for r in 0..p.rounds {
        for &i in &alive {
            runner.warm(&handles[i], p.warm_s);
            let ts = runner.time(&handles[i], p.calls);
            results[i].round_medians.push(median(&ts));
            results[i].samples.extend(ts);
        }
        if p.prune && r + 1 >= p.min_rounds && alive.len() > 1 {
            let best = alive.iter().map(|&i| results[i].median()).fold(f64::INFINITY, |a, b| if b < a { b } else { a });
            let noises: Vec<f64> = alive.iter().map(|&i| results[i].noise()).collect();
            let noise = median(&noises);
            let margin = py_max(p.min_margin, p.noise_k * noise);
            let keep: Vec<usize> =
                alive.iter().copied().filter(|&i| results[i].median() <= best * (1.0 + margin)).collect();
            for &i in &alive {
                if !keep.contains(&i) {
                    results[i].dropped_after = Some(r);
                }
            }
            if keep.len() < alive.len() {
                log(&format!(
                    "    round {}: kept {} / {} (margin {} %)",
                    r + 1,
                    keep.len(),
                    alive.len(),
                    fmt_f64(margin * 100.0, ".1f")
                ));
            }
            alive = keep;
        }
    }
    rank(results)
}

/// Python's `max(a, b)`: the first argument unless the second is greater.
fn py_max(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

/// Upper bound (no pruning) of a measure() run's wall time.
pub fn estimate_seconds(per_call_s: f64, n_configs: usize, rounds: usize, calls: usize, warm_s: f64, prepare_s: f64) -> f64 {
    n_configs as f64 * (prepare_s + rounds as f64 * (warm_s + calls as f64 * per_call_s))
}

/// Median seconds per call of one config (to size the plan).
pub fn probe<R: Runner + ?Sized>(runner: &mut R, config: &Config, calls: usize) -> f64 {
    let h = runner.prepare(config);
    runner.warm(&h, 0.2);
    median(&runner.time(&h, calls))
}

/// Shrink calls, then rounds, until the unpruned estimate fits the budget (rounds >= 3, calls >= 3).
pub fn fit_budget(per_call_s: f64, n_configs: usize, budget_s: f64, rounds: usize, calls: usize, warm_s: f64,
                  log: Log) -> (usize, usize) {
    let (mut rounds, mut calls) = (rounds, calls);
    let mut est = estimate_seconds(per_call_s, n_configs, rounds, calls, warm_s, 1.0);
    while est > budget_s && (calls > 3 || rounds > 3) {
        if calls > 3 {
            calls = (calls / 2).max(3);
        } else {
            rounds -= 1;
        }
        est = estimate_seconds(per_call_s, n_configs, rounds, calls, warm_s, 1.0);
    }
    log(&format!(
        "  plan: {n_configs} configs x {rounds} rounds x {calls} calls, ~{} min unpruned (budget {} min)",
        fmt_f64(est / 60.0, ".1f"),
        fmt_f64(budget_s / 60.0, ".1f")
    ));
    if est > budget_s * 1.5 {
        log("  WARNING: still over budget at the minimum rounds / calls: fewer configs needed (explicit / local)");
    }
    (rounds, calls)
}

/// run_strategy()'s keyword arguments, with Python's defaults.
#[derive(Debug, Clone)]
pub struct StrategyParams {
    pub base: Config,
    pub configs: Vec<Config>,
    pub n_random: usize,
    pub budget_s: f64,
    pub rounds: usize,
    pub calls: usize,
    pub warm_s: f64,
}

impl Default for StrategyParams {
    fn default() -> Self {
        StrategyParams { base: Config::new(), configs: Vec::new(), n_random: 24, budget_s: 600.0, rounds: 6, calls: 10,
                         warm_s: 0.5 }
    }
}

/// Runs a strategy ("explicit", "grid", "random", "local") within the time budget; returns every measured config's
/// result, best first. An unknown strategy is an error (after the probe, as in Python): `unknown strategy <s>`.
pub fn run_strategy<R: Runner + ?Sized>(runner: &mut R, strategy: &str, space: &Space, p: &StrategyParams,
                                        log: Log) -> std::result::Result<Vec<Result>, String> {
    let base = p.base.clone();
    let t0 = Instant::now();
    let per_call = probe(runner, &base, 3);
    log(&format!("  probe: {} ms per call", fmt_f64(per_call * 1e3, ".3f")));
    let cands = match strategy {
        "explicit" => {
            let mut cands = p.configs.clone();
            if cands.is_empty() {
                cands.push(base.clone());
            }
            if !cands.contains(&base) {
                cands.insert(0, base.clone());
            }
            cands
        }
        "grid" => space.grid().iter().map(|c| base.merged(c)).collect(),
        "random" => space.random(p.n_random, 0).iter().map(|c| base.merged(c)).collect(),
        "local" => {
            return Ok(local(runner, space, &base, per_call, p.budget_s, p.rounds, p.calls, p.warm_s, log, 0.02, 3.0))
        }
        _ => return Err(format!("unknown strategy {strategy}")),
    };
    let cands = dedup(cands);
    let (r, c) = fit_budget(per_call, cands.len(), p.budget_s, p.rounds, p.calls, p.warm_s, log);
    let mut res = measure(runner, &cands, MeasureParams::with(r, c, p.warm_s), log);
    if strategy == "random" && t0.elapsed().as_secs_f64() < p.budget_s * 0.6 {
        // polish the winner locally with what is left
        log("  random: local polish around the best");
        let left = p.budget_s - t0.elapsed().as_secs_f64();
        let start = res[0].config.clone();
        let polished = local(runner, space, &start, per_call, left, r, c, p.warm_s, log, 0.02, 3.0);
        res = merge(res, polished);
    }
    Ok(res)
}

/// `_local`: coordinate descent: measure the current config + its neighbors; move while a neighbor wins clearly;
/// then `_confirm`.
#[allow(clippy::too_many_arguments)]
pub fn local<R: Runner + ?Sized>(runner: &mut R, space: &Space, base: &Config, per_call: f64, budget_s: f64,
                                 rounds: usize, calls: usize, warm_s: f64, log: Log, min_margin: f64, noise_k: f64)
                                 -> Vec<Result> {
    let t0 = Instant::now();
    let mut seen: HashSet<String> = HashSet::new();
    let mut cur = base.clone();
    let mut all_res: Vec<Result> = Vec::new();
    loop {
        let mut cands = vec![cur.clone()];
        cands.extend(space.neighbors(&cur, 1).into_iter().filter(|n| !seen.contains(&key_of(n))));
        let cands = dedup(cands);
        if cands.len() == 1 {
            break;
        }
        let left = budget_s - t0.elapsed().as_secs_f64();
        if left <= 0.0 {
            log("  local: budget spent");
            break;
        }
        let (r, c) = fit_budget(per_call, cands.len(), left, rounds, calls, warm_s, log);
        let res = measure(runner, &cands, MeasureParams::with(r, c, warm_s), log);
        for x in &res {
            seen.insert(key_of(&x.config));
        }
        let kc = key_of(&cur);
        let cur_res = res.iter().find(|x| key_of(&x.config) == kc).expect("the current config is measured").clone();
        let top = res[0].clone();
        all_res = merge(all_res, res);
        // only move on a clear win (2026-11-11: moving on 1-3 % noise walked 7 steps into a worse config)
        if key_of(&top.config) == kc || !clear_win(&top, &cur_res, min_margin, noise_k) {
            break;
        }
        log(&format!("  local: moved to {}", key_of(&top.config)));
        cur = top.config;
    }
    confirm(runner, all_res, &cur, base, rounds, calls, warm_s, log, 3)
}

/// `_clear_win`: a beats b by more than max(min_margin, noise_k x their noise), both measured in the same run.
pub fn clear_win(a: &Result, b: &Result, min_margin: f64, noise_k: f64) -> bool {
    let margin = py_max(min_margin, noise_k * py_max(a.noise(), b.noise()));
    a.median() * (1.0 + margin) < b.median()
}

/// `_confirm`: re-measure the base, the final config and the best few once more in ONE alternating run, which is
/// the ranking returned (medians from different steps are not comparable).
#[allow(clippy::too_many_arguments)]
pub fn confirm<R: Runner + ?Sized>(runner: &mut R, res: Vec<Result>, cur: &Config, base: &Config, rounds: usize,
                                   calls: usize, warm_s: f64, log: Log, top: usize) -> Vec<Result> {
    let mut cands = vec![base.clone(), cur.clone()];
    cands.extend(res.iter().filter(|x| x.dropped_after.is_none()).take(top).map(|x| x.config.clone()));
    let cands = dedup(cands);
    if cands.len() == 1 {
        return res;
    }
    log(&format!("  confirm: {} configs in one alternating run", cands.len()));
    measure(runner, &cands, MeasureParams::with(rounds.max(5), calls, warm_s), log)
}

/// `_dedup`: first occurrence of each key_of.
pub fn dedup(cands: Vec<Config>) -> Vec<Config> {
    let mut seen = HashSet::new();
    cands.into_iter().filter(|c| seen.insert(key_of(c))).collect()
}

/// `_merge`: per key_of, the lower median wins (a first, b's new keys appended); ranked.
pub fn merge(a: Vec<Result>, b: Vec<Result>) -> Vec<Result> {
    let mut by: Vec<(String, Result)> = Vec::new();
    for x in a {
        let k = key_of(&x.config);
        match by.iter_mut().find(|(y, _)| *y == k) {
            Some(slot) => slot.1 = x,
            None => by.push((k, x)),
        }
    }
    for x in b {
        let k = key_of(&x.config);
        match by.iter_mut().find(|(y, _)| *y == k) {
            Some(slot) => {
                if x.median() < slot.1.median() {
                    slot.1 = x;
                }
            }
            None => by.push((k, x)),
        }
    }
    rank(by.into_iter().map(|(_, x)| x).collect())
}
