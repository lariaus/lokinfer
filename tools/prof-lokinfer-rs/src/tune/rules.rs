//! lokinfer/tune/rules.py: per-shape winners -> a tune rule string (the runtime's TuneRule; docs/autotuning.md
//! "Rules").
use std::collections::BTreeMap;

/// One shape's measurement: (shape value, measured winner, {choice: median seconds}[, noise]).
#[derive(Debug, Clone, PartialEq)]
pub struct Point {
    pub value: i64,
    pub winner: String,
    pub medians: BTreeMap<String, f64>,
    /// The shape's measured round-to-round noise (Python's optional 4th tuple element).
    pub noise: Option<f64>,
}

impl Point {
    pub fn new(value: i64, winner: &str, medians: &[(&str, f64)], noise: Option<f64>) -> Point {
        Point {
            value,
            winner: winner.into(),
            medians: medians.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
            noise,
        }
    }
}

/// At each shape the choice is `default` unless another choice beats it by more than max(`tie`, noise_k x the
/// shape's noise when the point carries it); without a default, the winner. Runs of equal choices collapse into
/// 'var<=last_value_of_the_run:choice' steps and a '*' fallback. Python's defaults: tie 0.02, noise_k 3.0.
/// Errors: `no points`.
pub fn synthesize(var: &str, points: &[Point], tie: f64, default: Option<&str>, noise_k: f64) -> Result<String, String> {
    let mut pts: Vec<&Point> = points.iter().collect();
    pts.sort_by_key(|p| p.value); // stable, as sorted()
    if pts.is_empty() {
        return Err("no points".into());
    }
    let chosen: Vec<&str> = pts
        .iter()
        .map(|p| {
            let margin = match p.noise {
                Some(n) => {
                    let b = noise_k * n;
                    if b > tie {
                        b
                    } else {
                        tie
                    }
                }
                None => tie,
            };
            let w = p.winner.as_str();
            match default {
                Some(d) => match (p.medians.get(d), p.medians.get(w)) {
                    (Some(md), Some(mw)) if *md <= *mw * (1.0 + margin) => d,
                    _ => w,
                },
                None => w,
            }
        })
        .collect();
    let mut steps: Vec<(i64, &str)> = Vec::new();
    let mut i = 0;
    while i < pts.len() {
        let mut j = i;
        while j + 1 < pts.len() && chosen[j + 1] == chosen[i] {
            j += 1;
        }
        steps.push((pts[j].value, chosen[i]));
        i = j + 1;
    }
    if steps.len() == 1 {
        return Ok(steps[0].1.to_string());
    }
    let head: Vec<String> = steps[..steps.len() - 1].iter().map(|(b, c)| format!("{var}<={b}:{c}")).collect();
    Ok(format!("{}; *:{}", head.join("; "), steps[steps.len() - 1].1))
}
