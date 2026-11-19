//! lokinfer/tune (docs/autotuning.md): search spaces of runtime settings, strategies (explicit / grid / local /
//! random) under a time budget with successive-halving pruning, per-shape sweeps collapsed into tune rules, a results
//! log. The device runner is a trait (`search::Runner`): v2's real one forwards to the Python engine; workload
//! resolution (workloads.py) stays on the Python side.
pub mod config;
pub mod rules;
pub mod search;
pub mod space;
pub mod store;

use std::path::Path;

use serde_json::{Map, Value};

pub use config::Config;
pub use rules::{synthesize, Point};
pub use search::{fit_budget, measure, run_strategy, Log, MeasureParams, Result as TuneResult, Runner, StrategyParams};
pub use space::{key_of, Param, Space};

use crate::pyfmt::{float_value, fmt_f64, fmt_str};

/// tune()'s keyword arguments, with Python's defaults.
#[derive(Debug, Clone)]
pub struct TuneParams {
    pub shape: Option<Config>,
    pub strategy: String,
    pub space: Space,
    pub base: Config,
    pub configs: Vec<Config>,
    pub budget_s: f64,
    pub rounds: usize,
    pub calls: usize,
    pub warm_s: f64,
    pub n_random: usize,
}

impl Default for TuneParams {
    fn default() -> Self {
        TuneParams {
            shape: None,
            strategy: "explicit".into(),
            space: Space::default(),
            base: Config::new(),
            configs: Vec::new(),
            budget_s: 600.0,
            rounds: 6,
            calls: 10,
            warm_s: 0.5,
            n_random: 24,
        }
    }
}

/// The ranking lines tune() logs (after "  ranking (...):").
pub fn ranking_lines(res: &[TuneResult]) -> Vec<String> {
    let Some(first) = res.first() else { return Vec::new() };
    let best = first.median();
    res.iter()
        .map(|r| {
            let cut = match r.dropped_after {
                Some(d) => format!("  (dropped after round {})", d + 1),
                None => String::new(),
            };
            format!(
                "    {} ms  +{} %  {}{}",
                fmt_f64(r.median() * 1e3, "9.3f"),
                fmt_f64(100.0 * (r.median() / best - 1.0), "5.1f"),
                key_of(&r.config),
                cut
            )
        })
        .collect()
}

/// The perf/tuning record of one tune() run (without "at" / "host").
pub fn tune_record(workload: &str, shape: Option<&Config>, strategy: &str, res: &[TuneResult]) -> Map<String, Value> {
    let mut e = Map::new();
    e.insert("workload".into(), Value::String(workload.into()));
    e.insert("shape".into(), shape.map(Config::to_value).unwrap_or_else(|| Value::Object(Map::new())));
    e.insert("strategy".into(), Value::String(strategy.into()));
    let results = res
        .iter()
        .map(|r| {
            let mut m = Map::new();
            m.insert("config".into(), r.config.to_value());
            m.insert("median_ms".into(), float_value(r.median() * 1e3));
            m.insert("noise".into(), float_value(r.noise()));
            m.insert("samples".into(), Value::from(r.samples.len()));
            m.insert("dropped_after".into(), r.dropped_after.map(Value::from).unwrap_or(Value::Null));
            Value::Object(m)
        })
        .collect();
    e.insert("results".into(), Value::Array(results));
    e
}

/// One workload at one shape: run the strategy on `runner` (closed at the end, as Python's `finally`), log the
/// ranking, record it in <root>/perf/tuning/<device>.jsonl.
pub fn tune<R: Runner + ?Sized>(root: &Path, runner: &mut R, workload: &str, device: &str, p: &TuneParams, log: Log)
                                -> Result<Vec<TuneResult>, String> {
    let sp = StrategyParams {
        base: p.base.clone(),
        configs: p.configs.clone(),
        n_random: p.n_random,
        budget_s: p.budget_s,
        rounds: p.rounds,
        calls: p.calls,
        warm_s: p.warm_s,
    };
    let res = run_strategy(runner, &p.strategy, &p.space, &sp, log);
    runner.close();
    let res = res?;
    let shape = p.shape.as_ref().filter(|s| !s.is_empty());
    log(&format!("  ranking ({workload} {}):", shape.map(Config::py_repr).unwrap_or_default()));
    for l in ranking_lines(&res) {
        log(&l);
    }
    store::record(root, device, &tune_record(workload, shape, &p.strategy, &res)).map_err(|e| e.to_string())?;
    Ok(res)
}

/// sweep()'s keyword arguments, with Python's defaults.
#[derive(Debug, Clone)]
pub struct SweepParams {
    pub setting: String,
    pub choices: Vec<String>,
    pub budget_s: f64,
    pub rounds: usize,
    pub calls: usize,
    pub warm_s: f64,
    pub tie: f64,
    pub case_template: Option<String>,
    pub shape: Option<Config>,
    pub fixed: Option<Config>,
}

impl SweepParams {
    pub fn new(setting: &str, choices: &[&str]) -> Self {
        SweepParams {
            setting: setting.into(),
            choices: choices.iter().map(|c| c.to_string()).collect(),
            budget_s: 1200.0,
            rounds: 5,
            calls: 8,
            warm_s: 0.3,
            tie: 0.02,
            case_template: None,
            shape: None,
            fixed: None,
        }
    }
}

/// `template.format(**{name: value})` for a template whose only field is `name` (`{{` / `}}` escapes and a
/// `{name:spec}` format spec supported). Other fields are an error (Python's KeyError).
pub fn format_named(template: &str, name: &str, value: &str) -> Result<String, String> {
    let mut out = String::new();
    let mut it = template.chars().peekable();
    while let Some(c) = it.next() {
        match c {
            '{' if it.peek() == Some(&'{') => {
                it.next();
                out.push('{');
            }
            '}' if it.peek() == Some(&'}') => {
                it.next();
                out.push('}');
            }
            '{' => {
                let mut field = String::new();
                loop {
                    match it.next() {
                        Some('}') => break,
                        Some(x) => field.push(x),
                        None => return Err("Single '{' encountered in format string".into()),
                    }
                }
                let (f, spec) = field.split_once(':').unwrap_or((field.as_str(), ""));
                if f != name {
                    return Err(format!("KeyError: '{f}'"));
                }
                out.push_str(&fmt_str(value, spec));
            }
            '}' => return Err("Single '}' encountered in format string".into()),
            c => out.push(c),
        }
    }
    Ok(out)
}

/// Python's `int(s)` for a decimal string (surrounding whitespace allowed).
fn py_int(s: &str) -> Result<i64, String> {
    s.trim().replace('_', "").parse::<i64>().map_err(|_| format!("invalid literal for int() with base 10: '{s}'"))
}

/// The same explicit candidate set (setting = each choice) at every shape value -> per-shape winners -> a rule
/// 'var<=...:choice; *:choice' for `setting`. The budget is split evenly over the shapes. `make_runner(shape)` gives
/// the runner of the workload at that shape (Python's workloads.get + make_runner); each one is closed after its
/// tune().
#[allow(clippy::too_many_arguments)]
pub fn sweep<R, F>(root: &Path, mut make_runner: F, workload: &str, device: &str, var: &str, values: &[String],
                   p: &SweepParams, log: Log) -> Result<String, String>
where
    R: Runner,
    F: FnMut(&Config) -> Result<R, String>,
{
    let mut points = Vec::new();
    let per = p.budget_s / values.len().max(1) as f64;
    let first = p.choices.first().ok_or("sweep: no choices")?.clone();
    for v in values {
        log(&format!("== {workload} {var}={v}"));
        let extra = match &p.case_template {
            Some(t) => Config::from_pairs([("case".to_string(), format_named(t, var, v)?)]),
            None => Config::from_pairs([(var.to_string(), v.clone())]),
        };
        let sh = p.shape.clone().unwrap_or_default().merged(&extra);
        let fx = p.fixed.clone().unwrap_or_default();
        let mut base = fx.clone();
        base.insert(p.setting.clone(), first.clone());
        let configs = p
            .choices
            .iter()
            .map(|ch| {
                let mut c = fx.clone();
                c.insert(p.setting.clone(), ch.clone());
                c
            })
            .collect();
        let tp = TuneParams {
            shape: Some(sh.clone()),
            strategy: "explicit".into(),
            space: Space::default(),
            base,
            configs,
            budget_s: per,
            rounds: p.rounds,
            calls: p.calls,
            warm_s: p.warm_s,
            n_random: 24,
        };
        let mut runner = make_runner(&sh)?;
        let res = tune(root, &mut runner, workload, device, &tp, log)?;
        let mut med = std::collections::BTreeMap::new();
        for r in &res {
            if let Some(c) = r.config.get(&p.setting) {
                med.insert(c.to_string(), r.median());
            }
        }
        let noises: Vec<f64> = res.iter().filter(|r| r.dropped_after.is_none()).map(|r| r.noise()).collect();
        let noise = if noises.is_empty() { crate::stats::median(&[0.0]) } else { crate::stats::median(&noises) };
        let winner = res[0].config.get(&p.setting).unwrap_or(&first).to_string();
        points.push(Point { value: py_int(v)?, winner, medians: med, noise: Some(noise) });
    }
    let rule = synthesize(var, &points, p.tie, Some(&first), 3.0)?;
    log(&format!("  rule for {}: {rule}", p.setting));
    Ok(rule)
}
