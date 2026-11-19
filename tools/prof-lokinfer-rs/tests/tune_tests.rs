//! src/tune and src/overhead: the tests of tests/tools/test_tune.py and test_overhead_call_breakdown (same fake
//! runners, same expectations), plus byte-for-byte parity with the Python reference: the `*_LOG` / `*_RES`
//! constants at the end are what python/lokinfer/tune and python/lokinfer/prof/overhead.py print for the same
//! fake-runner scenarios (generated with the repo's .venv; the records' "at" timestamp is replaced by "AT").
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::PathBuf;

use prof_lokinfer::overhead::{
    call_breakdown, config_line, summarize, tune_grid, tune_ranking, variant_entry, variant_line, variant_names, Row,
};
use prof_lokinfer::pyfmt::{dumps, float_value, repr, JsonStyle};
use prof_lokinfer::pyrandom::PyRandom;
use prof_lokinfer::tune::search::fit_budget;
use prof_lokinfer::tune::{
    key_of, measure, run_strategy, store, sweep, synthesize, tune, Config, MeasureParams, Point, Runner, Space,
    StrategyParams, SweepParams, TuneParams, TuneResult,
};
use serde_json::{json, Map, Value};

// ---------------------------------------------------------------------------------------------------------------
// fakes

/// `random.Random(seed).random()` / `.uniform(a, b)` on top of the crate's MT19937.
struct Rng(PyRandom);

impl Rng {
    fn random(&mut self) -> f64 {
        let a = (self.0.next_u32() >> 5) as f64;
        let b = (self.0.next_u32() >> 6) as f64;
        (a * 67108864.0 + b) * (1.0 / 9007199254740992.0)
    }
    fn uniform(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.random()
    }
}

type Cost = Box<dyn Fn(&Config) -> f64>;

/// Each config's per-call time = cost(config) * (1 +- noise); counts the timed calls.
struct FakeRunner {
    cost: Cost,
    noise: f64,
    rng: Rng,
    calls: BTreeMap<String, usize>,
    drift: Option<usize>,
}

impl FakeRunner {
    fn new(cost: impl Fn(&Config) -> f64 + 'static, noise: f64, seed: u64) -> Self {
        FakeRunner { cost: Box::new(cost), noise, rng: Rng(PyRandom::new(seed)), calls: BTreeMap::new(), drift: None }
    }
    /// test_pruned_config_never_ranks_above_survivors_under_drift's runner: everything slows down over time.
    fn drift() -> Self {
        let mut r = FakeRunner::new(|_| 0.0, 0.005, 0);
        r.drift = Some(0);
        r
    }
}

impl Runner for FakeRunner {
    type Handle = Config;
    fn prepare(&mut self, config: &Config) -> Config {
        config.clone()
    }
    fn time(&mut self, h: &Config, calls: usize) -> Vec<f64> {
        if let Some(t) = self.drift.as_mut() {
            *t += 1;
            let slow = 1.0 + 0.1 * *t as f64;
            let base = match key_of(h).as_str() {
                "a=1" => 1.0,
                "a=2" => 1.05,
                k => panic!("{k}"),
            };
            return vec![base * slow * 1e-3; calls];
        }
        *self.calls.entry(key_of(h)).or_insert(0) += calls;
        (0..calls).map(|_| (self.cost)(h) * (1.0 + self.rng.uniform(-self.noise, self.noise))).collect()
    }
    fn warm(&mut self, _h: &Config, _secs: f64) {}
    fn close(&mut self) {}
}

fn cfg(pairs: &[(&str, &str)]) -> Config {
    Config::from_pairs(pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())))
}

fn get(c: &Config, k: &str, d: &str) -> String {
    c.get(k).unwrap_or(d).to_string()
}

fn int(c: &Config, k: &str, d: &str) -> f64 {
    get(c, k, d).parse::<i64>().unwrap() as f64
}

fn quiet() -> impl FnMut(&str) {
    |_: &str| {}
}

fn sp(base: Config, configs: Vec<Config>, budget_s: f64, rounds: usize, calls: usize, warm_s: f64) -> StrategyParams {
    StrategyParams { base, configs, budget_s, rounds, calls, warm_s, ..Default::default() }
}

/// The parity summary of a ranking (the generator's `summary()`).
fn summary(res: &[TuneResult], runner: Option<&FakeRunner>) -> String {
    let mut lines: Vec<String> = res
        .iter()
        .map(|x| {
            format!(
                "{}|{}|{}|{}|{}|{}",
                key_of(&x.config),
                x.samples.len(),
                repr(x.median()),
                repr(x.noise()),
                x.dropped_after.map(|d| d.to_string()).unwrap_or("None".into()),
                x.round_medians.iter().map(|m| repr(*m)).collect::<Vec<_>>().join(",")
            )
        })
        .collect();
    if let Some(r) = runner {
        lines.extend(r.calls.iter().map(|(k, v)| format!("calls {k}={v}")));
    }
    lines.join("\n")
}

/// Runs a scenario with a captured log; returns (log text, result text).
fn scenario(f: impl FnOnce(&mut dyn FnMut(&str)) -> String) -> (String, String) {
    let logs = RefCell::new(Vec::<String>::new());
    let mut log = |s: &str| logs.borrow_mut().push(s.to_string());
    let res = f(&mut log);
    (logs.into_inner().join("\n"), res)
}

fn assert_text(name: &str, got: &str, want: &str) {
    if got != want {
        for (i, (g, w)) in got.lines().zip(want.lines()).enumerate() {
            if g != w {
                panic!("{name}: first difference at line {}:\n  rust:   {g}\n  python: {w}", i + 1);
            }
        }
        panic!("{name}: line counts differ ({} vs {})\nrust:\n{got}\npython:\n{want}", got.lines().count(),
               want.lines().count());
    }
}

fn tmp_root(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("tune-tests-{name}"));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn read_records(root: &std::path::Path, device: &str) -> String {
    let text = std::fs::read_to_string(store::tuning_log_path(root, device)).unwrap();
    regex::Regex::new(r#""at": "[^"]*""#).unwrap().replace_all(&text, r#""at": "AT""#).into_owned()
}

// ---------------------------------------------------------------------------------------------------------------
// tests/tools/test_tune.py

#[test]
fn test_space_grid_neighbors_random() {
    let s = Space::parse(&["a=1,2,3", "b=x,y"]).unwrap();
    assert!(s.size() == 6 && s.grid().len() == 6);
    let nb = s.neighbors(&cfg(&[("a", "2"), ("b", "x")]), 1);
    let mut keys: Vec<String> = nb.iter().map(key_of).collect();
    keys.sort();
    assert_eq!(keys, ["a=1,b=x", "a=2,b=y", "a=3,b=x"]);
    let r = s.random(4, 1);
    let mut ks: Vec<String> = r.iter().map(key_of).collect();
    ks.dedup();
    ks.sort();
    ks.dedup();
    assert!(r.len() == 4 && ks.len() == 4);
    assert_eq!(s.random(100, 0).len(), 6);
    assert!(Space::parse(&["nope"]).is_err());
}

fn pt(v: i64, w: &str, med: &[(&str, f64)]) -> Point {
    Point::new(v, w, med, None)
}

#[test]
fn test_rule_synthesis_keeps_the_default_inside_the_noise() {
    let pts = [
        pt(32, "direct", &[("direct", 1.0), ("tensor", 1.1), ("unpack", 1.3)]),
        pt(64, "tensor", &[("tensor", 1.0), ("direct", 1.2), ("unpack", 1.5)]),
        pt(90, "tensor", &[("tensor", 1.0), ("direct", 1.3), ("unpack", 1.4)]),
        pt(149, "unpack", &[("unpack", 1.0), ("tensor", 1.1)]),
        pt(401, "unpack", &[("unpack", 1.0), ("tensor", 1.4)]),
    ];
    assert_eq!(synthesize("rows", &pts, 0.02, Some("unpack"), 3.0).unwrap(),
               "rows<=32:direct; rows<=90:tensor; *:unpack");
    let noisy = [
        pt(480, "256", &[("0", 1.006), ("256", 1.0)]),
        pt(1024, "1024", &[("0", 1.001), ("1024", 1.0)]),
        pt(2048, "512", &[("0", 1.005), ("512", 1.0)]),
        pt(4096, "256", &[("0", 1.003), ("256", 1.0)]),
        pt(6000, "512", &[("0", 1.034), ("512", 1.0)]),
    ];
    assert_eq!(synthesize("C", &noisy, 0.02, Some("0"), 3.0).unwrap(), "C<=4096:0; *:512");
    assert_eq!(synthesize("rows", &[pt(5, "x", &[("x", 1.0)])], 0.02, None, 3.0).unwrap(), "x");
    let p = |n| [Point::new(60, "64x128", &[("auto", 1.036), ("64x128", 1.0)], Some(n))];
    assert_eq!(synthesize("S", &p(0.02), 0.02, Some("auto"), 3.0).unwrap(), "auto");
    assert_eq!(synthesize("S", &p(0.002), 0.02, Some("auto"), 3.0).unwrap(), "64x128");
    assert_eq!(synthesize("S", &[], 0.02, None, 3.0).unwrap_err(), "no points");
}

#[test]
fn test_measure_prunes_clear_losers_and_ranks() {
    let cost = |c: &Config| match key_of(c).as_str() {
        "a=1" => 1.0,
        "a=2" => 1.5,
        _ => 1.01,
    } * 1e-3;
    let mut r = FakeRunner::new(cost, 0.005, 0);
    let res = measure(&mut r, &[cfg(&[("a", "1")]), cfg(&[("a", "2")]), cfg(&[("a", "3")])],
                      MeasureParams::with(6, 5, 0.0), &mut quiet());
    assert_eq!(key_of(&res[0].config), "a=1");
    let loser = res.iter().find(|x| key_of(&x.config) == "a=2").unwrap();
    assert!(loser.dropped_after.is_some());
    assert!(r.calls["a=2"] < r.calls["a=1"]);
}

#[test]
fn test_local_search_walks_to_the_optimum() {
    let s = Space::parse(&["t=1,2,3,4,5,6", "u=a,b"]).unwrap();
    let cost = |c: &Config| {
        (1.0 + 0.1 * (int(c, "t", "") - 5.0).abs() + if get(c, "u", "") == "b" { 0.0 } else { 0.2 }) * 1e-3
    };
    let res = run_strategy(&mut FakeRunner::new(cost, 0.005, 0), "local", &s,
                           &sp(cfg(&[("t", "1"), ("u", "a")]), vec![], 1e6, 3, 3, 0.0), &mut quiet()).unwrap();
    assert_eq!(res[0].config, cfg(&[("t", "5"), ("u", "b")]));
}

#[test]
fn test_explicit_includes_base_and_budget_fit_shrinks() {
    let cost = |c: &Config| if c.get("k") == Some("fast") { 1e-3 } else { 2e-3 };
    let res = run_strategy(&mut FakeRunner::new(cost, 0.005, 0), "explicit", &Space::default(),
                           &sp(cfg(&[("k", "slow")]), vec![cfg(&[("k", "fast")])], 1e6, 3, 3, 0.0), &mut quiet())
        .unwrap();
    let mut keys: Vec<String> = res.iter().map(|x| key_of(&x.config)).collect();
    keys.sort();
    assert_eq!(keys, ["k=fast", "k=slow"]);
    assert_eq!(res[0].config, cfg(&[("k", "fast")]));
    let (r, c) = fit_budget(0.1, 10, 60.0, 6, 10, 0.5, &mut quiet());
    assert!(r * c < 60);
    assert!(r >= 3 && c >= 3);
}

#[test]
fn test_pruned_config_never_ranks_above_survivors_under_drift() {
    let p = MeasureParams { min_margin: 0.01, noise_k: 0.0, ..MeasureParams::with(6, 3, 0.0) };
    let res = measure(&mut FakeRunner::drift(), &[cfg(&[("a", "1")]), cfg(&[("a", "2")])], p, &mut quiet());
    assert!(key_of(&res[0].config) == "a=1" && res[0].dropped_after.is_none());
    assert!(res[1].dropped_after.is_some());
}

#[test]
fn test_local_search_does_not_walk_on_noise() {
    let s = Space::parse(&["a=1,2,3", "b=1,2,3", "c=x,y"]).unwrap();
    let base = cfg(&[("a", "2"), ("b", "2"), ("c", "x")]);
    let mut r = FakeRunner::new(|_| 1e-3, 0.03, 3);
    let res = run_strategy(&mut r, "local", &s, &sp(base.clone(), vec![], 1e6, 4, 3, 0.0), &mut quiet()).unwrap();
    assert!(res.iter().any(|x| x.config == base));
    assert!(res.len() <= 4);
}

#[test]
fn unknown_strategy_is_an_error() {
    let e = run_strategy(&mut FakeRunner::new(|_| 1e-3, 0.0, 0), "nope", &Space::default(),
                         &StrategyParams::default(), &mut quiet());
    assert_eq!(e.unwrap_err(), "unknown strategy nope");
}

// tests/tools/test_prof_analysis.py::test_overhead_call_breakdown
#[test]
fn test_overhead_call_breakdown() {
    let rows = call_breakdown(&[(0.0, 10.0), (20.0, 30.0)], &[(5.0, 9.0), (1.0, 4.0), (22.0, 29.0)]);
    assert_eq!(Value::Object(rows[0].clone()),
               json!({"e2e": 10.0, "buffers": 2, "start": 1.0, "busy": 7.0, "gaps": 1.0, "tail": 1.0}));
    let f = |k: &str| rows[1][k].as_f64().unwrap();
    assert!(f("start") == 2.0 && f("busy") == 7.0 && f("gaps") == 0.0 && f("tail") == 1.0);
    let s = summarize(&rows);
    assert!((s["idle"].as_f64().unwrap() - 3.0).abs() < 1e-9);
    assert_eq!(s["buffers"].as_f64().unwrap(), 1.5);
}

#[test]
fn config_dict_semantics() {
    let a = cfg(&[("x", "1"), ("y", "2")]);
    assert_eq!(a, cfg(&[("y", "2"), ("x", "1")]));
    let m = a.merged(&cfg(&[("z", "3"), ("x", "9")]));
    assert_eq!(dumps(&m.to_value(), JsonStyle::Default), r#"{"x": "9", "y": "2", "z": "3"}"#);
    assert_eq!(m.py_repr(), "{'x': '9', 'y': '2', 'z': '3'}");
    assert_eq!(key_of(&Config::new()), "{}");
    assert_eq!(prof_lokinfer::tune::format_named("decode C={C} {{x}}", "C", "64").unwrap(), "decode C=64 {x}");
    assert!(prof_lokinfer::tune::format_named("{D}", "C", "64").is_err());
}

// ---------------------------------------------------------------------------------------------------------------
// parity with the Python reference

#[test]
fn parity_measure() {
    let (log, res) = scenario(|log| {
        let cost = |c: &Config| match key_of(c).as_str() {
            "a=1" => 1.0,
            "a=2" => 1.5,
            _ => 1.01,
        } * 1e-3;
        let mut r = FakeRunner::new(cost, 0.005, 0);
        let res = measure(&mut r, &[cfg(&[("a", "1")]), cfg(&[("a", "2")]), cfg(&[("a", "3")])],
                          MeasureParams::with(6, 5, 0.0), log);
        summary(&res, Some(&r))
    });
    assert_text("MEASURE_LOG", &log, MEASURE_LOG);
    assert_text("MEASURE_RES", &res, MEASURE_RES);
}

#[test]
fn parity_local_walk() {
    let (log, res) = scenario(|log| {
        let s = Space::parse(&["t=1,2,3,4,5,6", "u=a,b"]).unwrap();
        let cost = |c: &Config| {
            (1.0 + 0.1 * (int(c, "t", "") - 5.0).abs() + if get(c, "u", "") == "b" { 0.0 } else { 0.2 }) * 1e-3
        };
        let mut r = FakeRunner::new(cost, 0.005, 0);
        let res = run_strategy(&mut r, "local", &s, &sp(cfg(&[("t", "1"), ("u", "a")]), vec![], 1e6, 3, 3, 0.0), log)
            .unwrap();
        summary(&res, Some(&r))
    });
    assert_text("LOCAL_WALK_LOG", &log, LOCAL_WALK_LOG);
    assert_text("LOCAL_WALK_RES", &res, LOCAL_WALK_RES);
}

#[test]
fn parity_local_noise() {
    let (log, res) = scenario(|log| {
        let s = Space::parse(&["a=1,2,3", "b=1,2,3", "c=x,y"]).unwrap();
        let mut r = FakeRunner::new(|_| 1e-3, 0.03, 3);
        let res = run_strategy(&mut r, "local", &s,
                               &sp(cfg(&[("a", "2"), ("b", "2"), ("c", "x")]), vec![], 1e6, 4, 3, 0.0), log)
            .unwrap();
        summary(&res, Some(&r))
    });
    assert_text("LOCAL_NOISE_LOG", &log, LOCAL_NOISE_LOG);
    assert_text("LOCAL_NOISE_RES", &res, LOCAL_NOISE_RES);
}

#[test]
fn parity_explicit() {
    let (log, res) = scenario(|log| {
        let mut r = FakeRunner::new(|c: &Config| if c.get("k") == Some("fast") { 1e-3 } else { 2e-3 }, 0.005, 0);
        let res = run_strategy(&mut r, "explicit", &Space::default(),
                               &sp(cfg(&[("k", "slow")]), vec![cfg(&[("k", "fast")])], 1e6, 3, 3, 0.0), log)
            .unwrap();
        summary(&res, Some(&r))
    });
    assert_text("EXPLICIT_LOG", &log, EXPLICIT_LOG);
    assert_text("EXPLICIT_RES", &res, EXPLICIT_RES);
}

#[test]
fn parity_grid() {
    let (log, res) = scenario(|log| {
        let s = Space::parse(&["a=1,2,3", "b=x,y"]).unwrap();
        let cost = |c: &Config| {
            (1.0 + 0.05 * int(c, "a", "2") + if c.get("b") == Some("y") { 0.1 } else { 0.0 }) * 1e-3
        };
        let mut r = FakeRunner::new(cost, 0.01, 5);
        let res = run_strategy(&mut r, "grid", &s, &sp(cfg(&[("k", "z"), ("b", "y")]), vec![], 1e6, 4, 4, 0.1), log)
            .unwrap();
        summary(&res, Some(&r))
    });
    assert_text("GRID_LOG", &log, GRID_LOG);
    assert_text("GRID_RES", &res, GRID_RES);
}

#[test]
fn parity_random() {
    let (log, res) = scenario(|log| {
        let s = Space::parse(&["a=1,2,3,4", "b=x,y,z", "c=p,q"]).unwrap();
        let cost = |c: &Config| {
            let b = match get(c, "b", "y").as_str() {
                "x" => 0.0,
                "y" => 0.05,
                _ => 0.1,
            };
            (1.0 + 0.03 * int(c, "a", "") + b + if c.get("c") == Some("q") { 0.02 } else { 0.0 }) * 1e-3
        };
        let mut r = FakeRunner::new(cost, 0.02, 7);
        let p = StrategyParams { n_random: 5, ..sp(cfg(&[("a", "4")]), vec![], 1e6, 3, 3, 0.0) };
        let res = run_strategy(&mut r, "random", &s, &p, log).unwrap();
        summary(&res, Some(&r))
    });
    assert_text("RANDOM_LOG", &log, RANDOM_LOG);
    assert_text("RANDOM_RES", &res, RANDOM_RES);
}

#[test]
fn parity_fit_budget() {
    let (log, res) = scenario(|log| {
        let a = fit_budget(1.0, 50, 60.0, 6, 10, 0.5, log);
        let b = fit_budget(0.1, 10, 60.0, 6, 10, 0.5, log);
        let c = fit_budget(0.001, 3, 600.0, 6, 10, 0.5, log);
        [a, b, c].iter().map(|(r, c)| format!("({r}, {c})")).collect::<Vec<_>>().join("\n")
    });
    assert_text("FIT_LOG", &log, FIT_LOG);
    assert_text("FIT_RES", &res, FIT_RES);
}

#[test]
fn parity_drift() {
    let (log, res) = scenario(|log| {
        let p = MeasureParams { min_margin: 0.01, noise_k: 0.0, ..MeasureParams::with(6, 3, 0.0) };
        summary(&measure(&mut FakeRunner::drift(), &[cfg(&[("a", "1")]), cfg(&[("a", "2")])], p, log), None)
    });
    assert_text("DRIFT_LOG", &log, DRIFT_LOG);
    assert_text("DRIFT_RES", &res, DRIFT_RES);
}

#[test]
fn parity_space() {
    let s = Space::parse(&["a=1,2,3", " b = x, y ,", "c=p,q,r,s"]).unwrap();
    let js = |cs: &[Config]| cs.iter().map(|c| dumps(&c.to_value(), JsonStyle::Default)).collect::<Vec<_>>().join(" ");
    let mut lines = vec![
        format!("size {}", s.size()),
        format!("grid {}", s.grid().iter().map(key_of).collect::<Vec<_>>().join(" ")),
        format!("grid0 {}", js(&s.grid()[..1])),
    ];
    for (n, seed) in [(5, 0), (7, 1), (12, 42), (30, 3)] {
        lines.push(format!("random {n} {seed} {}", js(&s.random(n, seed))));
    }
    lines.push(format!("neighbors {}", js(&s.neighbors(&cfg(&[("b", "y"), ("a", "1"), ("z", "0")]), 1))));
    lines.push(format!("neighbors2 {}", js(&s.neighbors(&cfg(&[("c", "q")]), 2))));
    lines.push(format!("neighbors_unknown {}", js(&s.neighbors(&cfg(&[("a", "9")]), 1))));
    for bad in ["nope", "=1,2", "a=", "a=,,"] {
        lines.push(format!("error {}", Space::parse(&[bad]).unwrap_err()));
    }
    lines.push(format!("key_of_empty {}", key_of(&Config::new())));
    assert_text("SPACE_RES", &lines.join("\n"), SPACE_RES);
    assert_eq!(SPACE_LOG, "");
}

/// The generator's runner factory: workloads.get -> (shape, None); make_runner -> a FakeRunner whose costs depend
/// on the shape's C and the "split" setting.
fn shape_runner(shape: &Config) -> Result<FakeRunner, String> {
    let c = match shape.get("case") {
        Some(case) => case.split("C=").nth(1).unwrap().parse::<i64>().unwrap(),
        None => get(shape, "C", "1").parse::<i64>().unwrap(),
    };
    let cf = c as f64;
    let cost = move |cfg: &Config| {
        let sp: i64 = get(cfg, "split", "0").parse().unwrap();
        if sp == 0 {
            return (1.0 + cf / 1000.0) * 1e-3;
        }
        (1.0 + cf / 1000.0 * if sp <= c { 0.97 } else { 1.05 } + 0.001 * (sp / 256) as f64) * 1e-3
    };
    Ok(FakeRunner::new(cost, 0.004, c as u64))
}

#[test]
fn parity_tune_and_records() {
    let root = tmp_root("tune");
    let (log, res) = scenario(|log| {
        let shape = cfg(&[("case", "decode C=600")]);
        let p = TuneParams {
            shape: Some(shape.clone()),
            strategy: "explicit".into(),
            base: cfg(&[("split", "0")]),
            configs: ["0", "256", "1024", "512"].iter().map(|s| cfg(&[("split", s)])).collect(),
            ..Default::default()
        };
        let res = tune(&root, &mut shape_runner(&shape).unwrap(), "w", "mac-gpu", &p, log).unwrap();
        let p2 = TuneParams {
            strategy: "grid".into(),
            space: Space::parse(&["split=0,256,512"]).unwrap(),
            base: cfg(&[("x", "1")]),
            rounds: 3,
            calls: 4,
            ..Default::default()
        };
        tune(&root, &mut shape_runner(&Config::new()).unwrap(), "w", "mac-gpu", &p2, log).unwrap();
        summary(&res, None) + "\n" + &read_records(&root, "mac-gpu")
    });
    assert_text("TUNE_LOG", &log, TUNE_LOG);
    assert_text("TUNE_RES", &res, TUNE_RES);
}

#[test]
fn parity_sweep_and_records() {
    let root = tmp_root("sweep");
    let (log, res) = scenario(|log| {
        let vals = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let p = SweepParams {
            case_template: Some("decode C={C}".into()),
            shape: Some(cfg(&[("model", "x")])),
            fixed: Some(cfg(&[("kopt", "1")])),
            ..SweepParams::new("split", &["0", "256", "512"])
        };
        let rule = sweep(&root, shape_runner, "w", "iphone-gpu", "C", &vals(&["64", "128", "1024", "512", "4096"]),
                         &p, log).unwrap();
        let p2 = SweepParams { budget_s: 0.5, ..SweepParams::new("split", &["0", "512"]) };
        let rule2 = sweep(&root, shape_runner, "w", "iphone-gpu", "C", &vals(&["600", "2000"]), &p2, log).unwrap();
        format!("{rule}\n{rule2}\n{}", read_records(&root, "iphone-gpu"))
    });
    assert_text("SWEEP_LOG", &log, SWEEP_LOG);
    assert_text("SWEEP_RES", &res, SWEEP_RES);
}

#[test]
fn parity_apply_setting() {
    let root = tmp_root("apply");
    let d = root.join("models").join("m");
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join("runtime_options.json"),
                   "{\"mac-gpu\": {\"x\": \"1\", \"_why_x\": \"y\"}, \"other\": {\"n\": 1.0, \"m\": 2, \"f\": 1e-05, \
                    \"u\": \"\\u00e9\"}}\n").unwrap();
    store::apply_setting(&root, "m", "mac-gpu", "x", "2", "why \u{e9} \"q\"").unwrap();
    store::apply_setting(&root, "m", "iphone-gpu", "split", "C<=64:0; *:512", "prof-lokinfer autotune --sweep C=64,128")
        .unwrap();
    let a = std::fs::read_to_string(d.join("runtime_options.json")).unwrap();
    std::fs::create_dir_all(root.join("models").join("n")).unwrap();
    let p = store::apply_setting(&root, "n", "mac-gpu", "k", "v", "w").unwrap();
    let got = a + "----\n" + &std::fs::read_to_string(p).unwrap();
    assert_text("APPLY_RES", &got, APPLY_RES);
    assert_eq!(APPLY_LOG, "");
    // a model directory that does not exist is an error (Python's write_text raises)
    assert!(store::apply_setting(&root, "missing", "mac-gpu", "k", "v", "w").is_err());
    // history reads the records back
    let rec: Map<String, Value> = json!({"workload": "w", "rule": "x"}).as_object().unwrap().clone();
    store::record(&root, "dev", &rec).unwrap();
    let h = store::history(&root, "dev").unwrap();
    assert_eq!(h.len(), 1);
    assert_eq!(h[0]["host"], store::host_machine());
    assert_eq!(h[0]["rule"], "x");
    assert!(store::history(&root, "none").unwrap().is_empty());
}

#[test]
fn parity_overhead() {
    let mut rows: Vec<Row> = call_breakdown(
        &[(0.0, 10.0), (20.0, 30.0), (40.0, 41.5), (50.0, 51.0)],
        &[(5.0, 9.0), (1.0, 4.0), (22.0, 29.0), (23.0, 25.0), (40.1, 40.7), (40.3, 41.2), (49.0, 50.5), (51.0, 50.9)],
    );
    let d = |r: &Row| dumps(&Value::Object(r.clone()), JsonStyle::Default);
    let mut lines: Vec<String> = rows.iter().map(d).collect();
    for (r, (rc, dp, b)) in rows.iter_mut().zip([(0.25, 12.0, 3.0), (0.5, 13.0, 3.0), (0.0, 12.5, 4.0), (0.0, 11.0, 2.0)]) {
        r.insert("residency_commits".into(), float_value(rc));
        r.insert("dispatches".into(), float_value(dp));
        r.insert("barriers".into(), float_value(b));
    }
    lines.push(d(&summarize(&rows)));
    lines.push(d(&summarize(&rows[..3])));
    lines.push(d(&summarize(&rows[3..])));
    let mut z = Map::new();
    z.insert("e2e".into(), float_value(0.0));
    z.insert("busy".into(), float_value(0.0));
    lines.push(d(&summarize(&[z])));
    let mut out = json!({"model": "m", "case": "c", "device": "mac-gpu", "calls": 3, "rounds": 2, "variants": {}});
    let names = variant_names(2);
    let configs = [json!({}), json!({"k": "v", "n": "1"}), json!({"k": "w"})];
    let results: [&[Row]; 3] = [&rows[..3], &rows[1..], &rows[3..]];
    for ((n, c), rs) in names.iter().zip(&configs).zip(results) {
        let s = summarize(rs);
        out["variants"][n.as_str()] = variant_entry(c, &s);
        lines.push(variant_line(n, &s));
    }
    lines.push(dumps(&out, JsonStyle::Default));
    lines.push(config_line("A", &configs[0]));
    lines.push(config_line("B", &configs[1]));
    lines.push(if summarize(&[]).is_empty() { "empty".into() } else { "x".into() });
    assert_text("OVERHEAD_RES", &lines.join("\n"), OVERHEAD_RES);
    assert_eq!(OVERHEAD_LOG, "");
}

#[test]
fn parity_cmd_tune_ranking() {
    let (axes, combos) = tune_grid(&["split=0,256", "path = a , b"]);
    let mut base = json!({"base": "1"});
    for (k, v) in &combos[0] {
        base[k.as_str()] = v.clone();
    }
    let mut configs = vec![base.clone()];
    for v in &combos[1..] {
        let mut c = base.clone();
        for (k, x) in v {
            c[k.as_str()] = x.clone();
        }
        configs.push(c);
    }
    let e2es = [2.0e-3, 1.5e-3, 1.75e-3, 1.5e-3];
    let mut variants = Map::new();
    for ((n, c), e) in ["A", "B", "C", "D"].iter().zip(&configs).zip(e2es) {
        variants.insert(n.to_string(), json!({"options": c, "e2e": e}));
    }
    let lines = tune_ranking(&json!({"variants": variants}), &axes).unwrap();
    // the header line is the CLI's (cmd_tune's print before the overhead run)
    let header = format!("[prof-lokinfer] tune m case=(default) on mac-gpu: {} variants x 2 rounds x 3 calls (A = the \
                          first combination)", combos.len());
    let got = format!("{header}\n{}\n", lines.join("\n"));
    assert_text("CMD_TUNE_RES", &got, CMD_TUNE_RES);
    assert_eq!(CMD_TUNE_LOG, "");
    assert_eq!(tune_grid::<&str>(&[]).1.len(), 1);
}

// ---------------------------------------------------------------------------------------------------------------
// generated by the Python reference (see the module doc)

const MEASURE_LOG: &str = r#"    round 2: kept 2 / 3 (margin 2.0 %)"#;
const MEASURE_RES: &str = r#"a=1|30|0.0010004449145540298|0.0028839431300711625|None|0.0010001127472136862,0.0010040216595043959,0.001000486993038356,0.0009982520436274738,0.0009994796957143556,0.001001031856279614
a=3|30|0.001010722966861667|0.0011148264623193785|None|0.0010111955268664208,0.0010111199584317823,0.0010116983473324418,0.001010681858480269,0.0010105177991855145,0.0010094443891653828
a=2|10|0.0015004498424520554|0.0010361029971286736|1|0.0014996489543122854,0.0015027597589787314
calls a=1=30
calls a=2=10
calls a=3=30"#;
const LOCAL_WALK_LOG: &str = r#"  probe: 1.604 ms per call
  plan: 3 configs x 3 rounds x 3 calls, ~0.1 min unpruned (budget 16666.7 min)
    round 2: kept 1 / 3 (margin 2.0 %)
  local: moved to t=1,u=b
  plan: 2 configs x 3 rounds x 3 calls, ~0.0 min unpruned (budget 16666.7 min)
    round 2: kept 1 / 2 (margin 2.0 %)
  local: moved to t=2,u=b
  plan: 2 configs x 3 rounds x 3 calls, ~0.0 min unpruned (budget 16666.7 min)
    round 2: kept 1 / 2 (margin 2.0 %)
  local: moved to t=3,u=b
  plan: 3 configs x 3 rounds x 3 calls, ~0.1 min unpruned (budget 16666.7 min)
    round 2: kept 1 / 3 (margin 2.0 %)
  local: moved to t=4,u=b
  plan: 3 configs x 3 rounds x 3 calls, ~0.1 min unpruned (budget 16666.7 min)
    round 2: kept 1 / 3 (margin 2.0 %)
  local: moved to t=5,u=b
  plan: 3 configs x 3 rounds x 3 calls, ~0.1 min unpruned (budget 16666.7 min)
    round 2: kept 1 / 3 (margin 2.0 %)
  confirm: 4 configs in one alternating run
    round 2: kept 1 / 4 (margin 2.0 %)"#;
const LOCAL_WALK_RES: &str = r#"t=5,u=b|15|0.0009987013994033518|0.0036922491106515932|None|0.0009989120940932282,0.0009960150021937418,0.0009960092124118897,0.000998585553013116,0.001003383265651934
t=4,u=b|6|0.0010971441203861004|0.0011215854925743355|1|0.0010949003124137264,0.0010973591187877212
t=3,u=b|6|0.0011972115954527636|0.000828535373163837|1|0.0011962196632967692,0.0011982035276087582
t=1,u=a|6|0.0016019307066213254|0.0009700663656281408|1|0.0016017014146840675,0.0016048119454456667
calls t=1,u=a=15
calls t=1,u=b=15
calls t=2,u=a=6
calls t=2,u=b=15
calls t=3,u=a=6
calls t=3,u=b=21
calls t=4,u=a=6
calls t=4,u=b=21
calls t=5,u=a=6
calls t=5,u=b=33
calls t=6,u=b=6"#;
const LOCAL_NOISE_LOG: &str = r#"  probe: 0.992 ms per call
  plan: 6 configs x 4 rounds x 3 calls, ~0.1 min unpruned (budget 16666.7 min)
    round 2: kept 4 / 6 (margin 2.0 %)
  confirm: 3 configs in one alternating run"#;
const LOCAL_NOISE_RES: &str = r#"a=3,b=2,c=x|15|0.000995871493205856|0.015668888854361268|None|0.0009946277096407545,0.0010131064286469109,0.0009818430913857052,0.0009976245779707543,0.0010004216089567395
a=2,b=2,c=x|15|0.001004411941141077|0.024591969311249542|None|0.0009870974477191722,0.0010161275132366408,0.0010288381454106005,0.000979371939460814,0.0010057390143041183
a=1,b=2,c=x|15|0.001005985768527796|0.024508516907653842|None|0.0010212365493053608,0.0009726964146097622,0.0009885802032085804,0.0010220667420356632,0.0010072075681267156
calls a=1,b=2,c=x=27
calls a=2,b=1,c=x=6
calls a=2,b=2,c=x=30
calls a=2,b=2,c=y=12
calls a=2,b=3,c=x=6
calls a=3,b=2,c=x=27"#;
const EXPLICIT_LOG: &str = r#"  probe: 2.005 ms per call
  plan: 2 configs x 3 rounds x 3 calls, ~0.0 min unpruned (budget 16666.7 min)
    round 2: kept 1 / 2 (margin 2.0 %)"#;
const EXPLICIT_RES: &str = r#"k=fast|9|0.0010011836899667533|0.0021631859675534087|None|0.0009997659695415236,0.0010011836899667533,0.0010040974625596824
k=slow|6|0.00200015961577186|0.0008922916369112646|1|0.0019980986827490086,0.002001667640789101
calls k=fast=9
calls k=slow=9"#;
const GRID_LOG: &str = r#"  probe: 1.206 ms per call
  plan: 6 configs x 4 rounds x 4 calls, ~0.1 min unpruned (budget 16666.7 min)
    round 2: kept 1 / 6 (margin 2.0 %)"#;
const GRID_RES: &str = r#"a=1,b=x,k=z|16|0.0010519518189639667|0.004322531036465327|None|0.0010569533474997562,0.0010509123020964648,0.001047863652071003,0.0010519518189639667
a=2,b=x,k=z|8|0.0011001411289771992|0.0032627804573267362|1|0.001096872060684422,0.0011040531966019327
a=3,b=x,k=z|8|0.0011438741243158408|0.006259999579861511|1|0.001156473033095194,0.0011420840666167098
a=1,b=y,k=z|8|0.0011559958966635981|0.0006879118948673857|1|0.001156323563016207,0.0011547337591945378
a=2,b=y,k=z|8|0.001195919745990915|0.003798323411175029|1|0.0011939545459976996,0.0012030591793475865
a=3,b=y,k=z|8|0.0012434583035003347|0.0033911559006262687|1|0.0012408183331368648,0.001249262585737944
calls a=1,b=x,k=z=16
calls a=1,b=y,k=z=8
calls a=2,b=x,k=z=8
calls a=2,b=y,k=z=8
calls a=3,b=x,k=z=8
calls a=3,b=y,k=z=8
calls b=y,k=z=3"#;
const RANDOM_LOG: &str = r#"  probe: 1.162 ms per call
  plan: 5 configs x 3 rounds x 3 calls, ~0.1 min unpruned (budget 16666.7 min)
    round 2: kept 1 / 5 (margin 2.0 %)
  random: local polish around the best
  plan: 6 configs x 3 rounds x 3 calls, ~0.1 min unpruned (budget 16666.7 min)
    round 2: kept 2 / 6 (margin 2.0 %)
    round 3: kept 1 / 2 (margin 2.0 %)
  local: moved to a=2,b=x,c=p
  plan: 4 configs x 3 rounds x 3 calls, ~0.1 min unpruned (budget 16666.7 min)
    round 2: kept 1 / 4 (margin 2.8 %)
  confirm: 3 configs in one alternating run
    round 2: kept 1 / 3 (margin 2.0 %)"#;
const RANDOM_RES: &str = r#"a=1,b=x,c=p|15|0.0010180010432403821|0.011433537593084917|None|0.0010348448212756562,0.0010255660109639204,0.0010121747217727327,0.0010180010432403821,0.001011566114880279
a=2,b=x,c=p|6|0.0010722502633723362|0.004597150983128786|1|0.0010628128678851511,0.0010726298203387347
a=2,b=y,c=p|6|0.00110293358727341|0.008279178686331582|1|0.0010994659498968552,0.0011178232836607579
a=4,b=y,c=p|6|0.0011684219620076049|0.00423312401665769|1|0.0011637142413115091,0.001173608417995299
a=4,b=y,c=q|6|0.0011724367262501722|0.0010874805465174624|1|0.0011705179394351682,0.0011730665419678141
a=3,b=z,c=p|6|0.0011901456405967585|0.003141235043889456|1|0.0011864071134031838,0.0011938841677903334
a=3,b=z,c=q|6|0.0011942121187087746|0.004693446550968639|1|0.0011886071479590959,0.0011998170894584532
calls a=1,b=x,c=p=24
calls a=1,b=y,c=p=9
calls a=2,b=x,c=p=21
calls a=2,b=x,c=q=6
calls a=2,b=y,c=p=21
calls a=2,b=y,c=q=6
calls a=2,b=z,c=p=6
calls a=3,b=x,c=p=6
calls a=3,b=y,c=p=6
calls a=3,b=z,c=p=6
calls a=3,b=z,c=q=6
calls a=4=3
calls a=4,b=y,c=p=6
calls a=4,b=y,c=q=6"#;
const FIT_LOG: &str = r#"  plan: 50 configs x 3 rounds x 3 calls, ~9.6 min unpruned (budget 1.0 min)
  WARNING: still over budget at the minimum rounds / calls: fewer configs needed (explicit / local)
  plan: 10 configs x 6 rounds x 3 calls, ~1.0 min unpruned (budget 1.0 min)
  plan: 3 configs x 6 rounds x 10 calls, ~0.2 min unpruned (budget 10.0 min)"#;
const FIT_RES: &str = r#"(3, 3)
(6, 3)
(6, 10)"#;
const DRIFT_LOG: &str = r#"    round 2: kept 1 / 2 (margin 1.0 %)"#;
const DRIFT_RES: &str = r#"a=1|18|0.0015500000000000002|0.22580645161290325|None|0.0011,0.0013000000000000002,0.0015,0.0016,0.0017000000000000001,0.0018000000000000002
a=2|6|0.001365|0.07692307692307689|1|0.00126,0.00147"#;
const SPACE_LOG: &str = r#""#;
const SPACE_RES: &str = r#"size 24
grid a=1,b=x,c=p a=1,b=x,c=q a=1,b=x,c=r a=1,b=x,c=s a=1,b=y,c=p a=1,b=y,c=q a=1,b=y,c=r a=1,b=y,c=s a=2,b=x,c=p a=2,b=x,c=q a=2,b=x,c=r a=2,b=x,c=s a=2,b=y,c=p a=2,b=y,c=q a=2,b=y,c=r a=2,b=y,c=s a=3,b=x,c=p a=3,b=x,c=q a=3,b=x,c=r a=3,b=x,c=s a=3,b=y,c=p a=3,b=y,c=q a=3,b=y,c=r a=3,b=y,c=s
grid0 {"a": "1", "b": "x", "c": "p"}
random 5 0 {"a": "2", "b": "y", "c": "p"} {"a": "2", "b": "y", "c": "s"} {"a": "2", "b": "y", "c": "r"} {"a": "3", "b": "x", "c": "q"} {"a": "2", "b": "x", "c": "p"}
random 7 1 {"a": "1", "b": "x", "c": "r"} {"a": "1", "b": "y", "c": "s"} {"a": "2", "b": "y", "c": "q"} {"a": "1", "b": "y", "c": "p"} {"a": "2", "b": "y", "c": "p"} {"a": "3", "b": "y", "c": "r"} {"a": "3", "b": "x", "c": "p"}
random 12 42 {"a": "3", "b": "x", "c": "p"} {"a": "3", "b": "y", "c": "q"} {"a": "1", "b": "x", "c": "p"} {"a": "3", "b": "x", "c": "s"} {"a": "1", "b": "y", "c": "r"} {"a": "1", "b": "x", "c": "s"} {"a": "2", "b": "y", "c": "q"} {"a": "1", "b": "y", "c": "p"} {"a": "2", "b": "y", "c": "r"} {"a": "2", "b": "x", "c": "r"} {"a": "3", "b": "x", "c": "r"} {"a": "2", "b": "y", "c": "s"}
random 30 3 {"a": "1", "b": "x", "c": "p"} {"a": "1", "b": "x", "c": "q"} {"a": "1", "b": "x", "c": "r"} {"a": "1", "b": "x", "c": "s"} {"a": "1", "b": "y", "c": "p"} {"a": "1", "b": "y", "c": "q"} {"a": "1", "b": "y", "c": "r"} {"a": "1", "b": "y", "c": "s"} {"a": "2", "b": "x", "c": "p"} {"a": "2", "b": "x", "c": "q"} {"a": "2", "b": "x", "c": "r"} {"a": "2", "b": "x", "c": "s"} {"a": "2", "b": "y", "c": "p"} {"a": "2", "b": "y", "c": "q"} {"a": "2", "b": "y", "c": "r"} {"a": "2", "b": "y", "c": "s"} {"a": "3", "b": "x", "c": "p"} {"a": "3", "b": "x", "c": "q"} {"a": "3", "b": "x", "c": "r"} {"a": "3", "b": "x", "c": "s"} {"a": "3", "b": "y", "c": "p"} {"a": "3", "b": "y", "c": "q"} {"a": "3", "b": "y", "c": "r"} {"a": "3", "b": "y", "c": "s"}
neighbors {"b": "y", "a": "2", "z": "0"} {"b": "x", "a": "1", "z": "0"} {"b": "y", "a": "1", "z": "0", "c": "q"}
neighbors2 {"c": "q", "a": "2"} {"c": "q", "a": "3"} {"c": "q", "b": "y"} {"c": "p"} {"c": "r"} {"c": "s"}
neighbors_unknown {"a": "2"} {"a": "9", "b": "y"} {"a": "9", "c": "q"}
error space entry 'nope': expected key=v1,v2,...
error space entry '=1,2': expected key=v1,v2,...
error space entry 'a=': expected key=v1,v2,...
error param a: no values
key_of_empty {}"#;
const TUNE_LOG: &str = r#"  probe: 1.599 ms per call
  plan: 4 configs x 6 rounds x 10 calls, ~0.3 min unpruned (budget 10.0 min)
    round 2: kept 3 / 4 (margin 2.0 %)
  ranking (w {'case': 'decode C=600'}):
        1.583 ms  +  0.0 %  split=256
        1.585 ms  +  0.2 %  split=512
        1.601 ms  +  1.1 %  split=0
        1.635 ms  +  3.3 %  split=1024  (dropped after round 2)
  probe: 1.003 ms per call
  plan: 3 configs x 3 rounds x 4 calls, ~0.1 min unpruned (budget 10.0 min)
  ranking (w ):
        1.000 ms  +  0.0 %  split=256,x=1
        1.001 ms  +  0.1 %  split=0,x=1
        1.002 ms  +  0.2 %  split=512,x=1"#;
const TUNE_RES: &str = r#"split=256|60|0.0015826168500026423|0.0013407282396621222|None|0.001579887606372623,0.0015841334632835783,0.001581954765333501,0.00158365639160726,0.0015831724894084277,0.001584079876749377
split=512|60|0.0015851794112355221|0.0010319617449786767|None|0.0015850292236213464,0.0015871086027152723,0.0015856067752963972,0.001583836627657137,0.0015858683102125458,0.0015839304013882593
split=0|60|0.0016006912733300327|0.0010150568575454128|None|0.0016020362484665982,0.0016005850743295298,0.001600707813021001,0.0016014874764323846,0.0016018576771202708,0.001598785838178839
split=1024|20|0.0016345250754631795|0.00016129567465159096|1|0.001634930755359,0.0016344034258965728
{"at": "AT", "host": "arm64", "workload": "w", "shape": {"case": "decode C=600"}, "strategy": "explicit", "results": [{"config": {"split": "256"}, "median_ms": 1.5826168500026423, "noise": 0.0013407282396621222, "samples": 60, "dropped_after": null}, {"config": {"split": "512"}, "median_ms": 1.5851794112355222, "noise": 0.0010319617449786767, "samples": 60, "dropped_after": null}, {"config": {"split": "0"}, "median_ms": 1.6006912733300327, "noise": 0.0010150568575454128, "samples": 60, "dropped_after": null}, {"config": {"split": "1024"}, "median_ms": 1.6345250754631795, "noise": 0.00016129567465159096, "samples": 20, "dropped_after": 1}]}
{"at": "AT", "host": "arm64", "workload": "w", "shape": {}, "strategy": "grid", "results": [{"config": {"x": "1", "split": "256"}, "median_ms": 1.000128661939406, "noise": 0.0007251109463736483, "samples": 12, "dropped_after": null}, {"config": {"x": "1", "split": "0"}, "median_ms": 1.00077948431213, "noise": 0.0019044104249301985, "samples": 12, "dropped_after": null}, {"config": {"x": "1", "split": "512"}, "median_ms": 1.0024677641544018, "noise": 0.001202476167916836, "samples": 12, "dropped_after": null}]}
"#;
const SWEEP_LOG: &str = r#"== w C=64
  probe: 1.064 ms per call
  plan: 3 configs x 5 rounds x 8 calls, ~0.1 min unpruned (budget 4.0 min)
  ranking (w {'model': 'x', 'case': 'decode C=64'}):
        1.064 ms  +  0.0 %  kopt=1,split=0
        1.067 ms  +  0.3 %  kopt=1,split=256
        1.070 ms  +  0.5 %  kopt=1,split=512
== w C=128
  probe: 1.128 ms per call
  plan: 3 configs x 5 rounds x 8 calls, ~0.1 min unpruned (budget 4.0 min)
  ranking (w {'model': 'x', 'case': 'decode C=128'}):
        1.129 ms  +  0.0 %  kopt=1,split=0
        1.135 ms  +  0.5 %  kopt=1,split=256
        1.136 ms  +  0.6 %  kopt=1,split=512
== w C=1024
  probe: 2.024 ms per call
  plan: 3 configs x 5 rounds x 8 calls, ~0.1 min unpruned (budget 4.0 min)
  ranking (w {'model': 'x', 'case': 'decode C=1024'}):
        1.994 ms  +  0.0 %  kopt=1,split=512
        1.996 ms  +  0.1 %  kopt=1,split=256
        2.023 ms  +  1.5 %  kopt=1,split=0
== w C=512
  probe: 1.510 ms per call
  plan: 3 configs x 5 rounds x 8 calls, ~0.1 min unpruned (budget 4.0 min)
  ranking (w {'model': 'x', 'case': 'decode C=512'}):
        1.498 ms  +  0.0 %  kopt=1,split=256
        1.499 ms  +  0.1 %  kopt=1,split=512
        1.513 ms  +  1.0 %  kopt=1,split=0
== w C=4096
  probe: 5.109 ms per call
  plan: 3 configs x 5 rounds x 8 calls, ~0.1 min unpruned (budget 4.0 min)
    round 2: kept 2 / 3 (margin 2.0 %)
  ranking (w {'model': 'x', 'case': 'decode C=4096'}):
        4.968 ms  +  0.0 %  kopt=1,split=256
        4.973 ms  +  0.1 %  kopt=1,split=512
        5.103 ms  +  2.7 %  kopt=1,split=0  (dropped after round 2)
  rule for split: C<=1024:0; *:256
== w C=600
  probe: 1.599 ms per call
  plan: 2 configs x 3 rounds x 3 calls, ~0.1 min unpruned (budget 0.0 min)
  WARNING: still over budget at the minimum rounds / calls: fewer configs needed (explicit / local)
  ranking (w {'C': '600'}):
        1.586 ms  +  0.0 %  split=512
        1.599 ms  +  0.8 %  split=0
== w C=2000
  probe: 2.999 ms per call
  plan: 2 configs x 3 rounds x 3 calls, ~0.1 min unpruned (budget 0.0 min)
  WARNING: still over budget at the minimum rounds / calls: fewer configs needed (explicit / local)
    round 2: kept 1 / 2 (margin 2.0 %)
  ranking (w {'C': '2000'}):
        2.944 ms  +  0.0 %  split=512
        3.006 ms  +  2.1 %  split=0  (dropped after round 2)
  rule for split: C<=600:0; *:512"#;
const SWEEP_RES: &str = r#"C<=1024:0; *:256
C<=600:0; *:512
{"at": "AT", "host": "arm64", "workload": "w", "shape": {"model": "x", "case": "decode C=64"}, "strategy": "explicit", "results": [{"config": {"kopt": "1", "split": "0"}, "median_ms": 1.0643620008939234, "noise": 0.0016920665026636025, "samples": 40, "dropped_after": null}, {"config": {"kopt": "1", "split": "256"}, "median_ms": 1.0672505906637857, "noise": 0.0018209499641771158, "samples": 40, "dropped_after": null}, {"config": {"kopt": "1", "split": "512"}, "median_ms": 1.0698761812033697, "noise": 0.0018439823877969233, "samples": 40, "dropped_after": null}]}
{"at": "AT", "host": "arm64", "workload": "w", "shape": {"model": "x", "case": "decode C=128"}, "strategy": "explicit", "results": [{"config": {"kopt": "1", "split": "0"}, "median_ms": 1.1287744580729902, "noise": 0.001193903078328149, "samples": 40, "dropped_after": null}, {"config": {"kopt": "1", "split": "256"}, "median_ms": 1.1346908924658246, "noise": 0.0009834709278232364, "samples": 40, "dropped_after": null}, {"config": {"kopt": "1", "split": "512"}, "median_ms": 1.136055866701454, "noise": 0.0023895804532294423, "samples": 40, "dropped_after": null}]}
{"at": "AT", "host": "arm64", "workload": "w", "shape": {"model": "x", "case": "decode C=1024"}, "strategy": "explicit", "results": [{"config": {"kopt": "1", "split": "512"}, "median_ms": 1.9941859220660476, "noise": 0.0013749395872030671, "samples": 40, "dropped_after": null}, {"config": {"kopt": "1", "split": "256"}, "median_ms": 1.9957777383113953, "noise": 0.0011381985204244886, "samples": 40, "dropped_after": null}, {"config": {"kopt": "1", "split": "0"}, "median_ms": 2.0233045955787814, "noise": 0.0015229380424621264, "samples": 40, "dropped_after": null}]}
{"at": "AT", "host": "arm64", "workload": "w", "shape": {"model": "x", "case": "decode C=512"}, "strategy": "explicit", "results": [{"config": {"kopt": "1", "split": "256"}, "median_ms": 1.4975946396506423, "noise": 0.0024264196017705665, "samples": 40, "dropped_after": null}, {"config": {"kopt": "1", "split": "512"}, "median_ms": 1.499225911773103, "noise": 0.001053817795475256, "samples": 40, "dropped_after": null}, {"config": {"kopt": "1", "split": "0"}, "median_ms": 1.5131617266944375, "noise": 0.0014060008944467698, "samples": 40, "dropped_after": null}]}
{"at": "AT", "host": "arm64", "workload": "w", "shape": {"model": "x", "case": "decode C=4096"}, "strategy": "explicit", "results": [{"config": {"kopt": "1", "split": "256"}, "median_ms": 4.9684114208253165, "noise": 0.0014635201612417225, "samples": 40, "dropped_after": null}, {"config": {"kopt": "1", "split": "512"}, "median_ms": 4.972764953303134, "noise": 0.0016121564995292671, "samples": 40, "dropped_after": null}, {"config": {"kopt": "1", "split": "0"}, "median_ms": 5.10302734196315, "noise": 3.2507902239412807e-06, "samples": 16, "dropped_after": 1}]}
{"at": "AT", "host": "arm64", "workload": "w", "shape": {"C": "600"}, "strategy": "explicit", "results": [{"config": {"split": "512"}, "median_ms": 1.5855878613689196, "noise": 0.0014245776821921693, "samples": 9, "dropped_after": null}, {"config": {"split": "0"}, "median_ms": 1.5985987717059142, "noise": 0.0031654329693545907, "samples": 9, "dropped_after": null}]}
{"at": "AT", "host": "arm64", "workload": "w", "shape": {"C": "2000"}, "strategy": "explicit", "results": [{"config": {"split": "512"}, "median_ms": 2.943756170180047, "noise": 0.0009366334474871575, "samples": 9, "dropped_after": null}, {"config": {"split": "0"}, "median_ms": 3.006283052644249, "noise": 0.002412215593849539, "samples": 6, "dropped_after": 1}]}
"#;
const APPLY_LOG: &str = r#""#;
const APPLY_RES: &str = r#"{
 "mac-gpu": {
  "x": "2",
  "_why_x": "why \u00e9 \"q\""
 },
 "other": {
  "n": 1.0,
  "m": 2,
  "f": 1e-05,
  "u": "\u00e9"
 },
 "iphone-gpu": {
  "split": "C<=64:0; *:512",
  "_why_split": "prof-lokinfer autotune --sweep C=64,128"
 }
}
----
{
 "mac-gpu": {
  "k": "v",
  "_why_k": "w"
 }
}
"#;
const OVERHEAD_LOG: &str = r#""#;
const OVERHEAD_RES: &str = r#"{"e2e": 10.0, "buffers": 2, "start": 1.0, "busy": 7.0, "gaps": 1.0, "tail": 1.0}
{"e2e": 10.0, "buffers": 2, "start": 2.0, "busy": 7.0, "gaps": 0.0, "tail": 1.0}
{"e2e": 1.5, "buffers": 2, "start": 0.10000000000000142, "busy": 1.1000000000000014, "gaps": 0.0, "tail": 0.29999999999999716}
{"e2e": 1.0, "buffers": 0}
{"e2e": 5.75, "start": 1.0, "busy": 7.0, "gaps": 0.0, "tail": 1.0, "buffers": 2.0, "residency_commits": 0.125, "dispatches": 12.25, "barriers": 3.0, "idle": -1.25}
{"e2e": 10.0, "start": 1.0, "busy": 7.0, "gaps": 0.0, "tail": 1.0, "buffers": 2, "residency_commits": 0.25, "dispatches": 12.5, "barriers": 3.0, "idle": 3.0}
{"e2e": 1.0, "buffers": 0, "residency_commits": 0.0, "dispatches": 11.0, "barriers": 2.0}
{"e2e": 0.0, "busy": 0.0}
  A: e2e 10000.000  busy 7000.000  idle 3000.000 = start 1000.000 + gaps    0.000 + tail 1000.000 ms; 2 command buffers, 0.25 residency commits, 12 dispatches, 3 barriers / call
  B: e2e 1500.000  busy 4050.000  idle -2550.000 = start 1050.000 + gaps    0.000 + tail  650.000 ms; 2 command buffers, 0.00 residency commits, 12 dispatches, 3 barriers / call
  C: e2e 1000.000  busy        -  idle        - = start        - + gaps        - + tail        - ms; 0 command buffers, 0.00 residency commits, 11 dispatches, 2 barriers / call
{"model": "m", "case": "c", "device": "mac-gpu", "calls": 3, "rounds": 2, "variants": {"A": {"options": {}, "e2e": 10.0, "start": 1.0, "busy": 7.0, "gaps": 0.0, "tail": 1.0, "buffers": 2, "residency_commits": 0.25, "dispatches": 12.5, "barriers": 3.0, "idle": 3.0}, "B": {"options": {"k": "v", "n": "1"}, "e2e": 1.5, "start": 1.0500000000000007, "busy": 4.050000000000001, "gaps": 0.0, "tail": 0.6499999999999986, "buffers": 2, "residency_commits": 0.0, "dispatches": 12.5, "barriers": 3.0, "idle": -2.5500000000000007}, "C": {"options": {"k": "w"}, "e2e": 1.0, "buffers": 0, "residency_commits": 0.0, "dispatches": 11.0, "barriers": 2.0}}}
  A: (defaults)
  B: {'k': 'v', 'n': '1'}
empty"#;
const CMD_TUNE_LOG: &str = r#""#;
const CMD_TUNE_RES: &str = r#"[prof-lokinfer] tune m case=(default) on mac-gpu: 4 variants x 2 rounds x 3 calls (A = the first combination)
  ranking (e2e median):
    B:     1.500 ms  +  0.0 %  {'split': '0', 'path': 'b'}
    D:     1.500 ms  +  0.0 %  {'split': '256', 'path': 'b'}
    C:     1.750 ms  + 16.7 %  {'split': '256', 'path': 'a'}
    A:     2.000 ms  + 33.3 %  {'split': '0', 'path': 'a'}
  best as a runtime_options.json entry: {"base": "1", "split": "0", "path": "b"}
"#;
