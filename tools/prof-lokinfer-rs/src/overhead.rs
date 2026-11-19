//! overhead.py's pure half (docs/profiling.md "Runtime overhead"): each call's host window and its command buffers'
//! GPU start / end give, per call, the GPU start latency, GPU busy, gaps between command buffers and the end latency;
//! the per-variant medians and their log line; the `tune` command's grid and ranking printout. The measurement loop
//! itself runs in the Python engine.
use serde_json::{Map, Value};

use crate::pyfmt::{dumps, float_value, fmt_f64, fmt_value, py_str, JsonStyle};

/// One call's row: {"e2e", "buffers"[, "start", "busy", "gaps", "tail"]} (the engine adds "residency_commits",
/// "dispatches", "barriers").
pub type Row = Map<String, Value>;

/// Per call window (t0, t1) (host seconds): the command buffers that started inside it -> e2e, start (first GPU
/// start - t0), busy (union of the buffers' intervals), gaps (GPU span - busy), tail (t1 - last GPU end), buffers.
pub fn call_breakdown(windows: &[(f64, f64)], cbs: &[(f64, f64)]) -> Vec<Row> {
    let mut cbs = cbs.to_vec();
    cbs.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    let mut out = Vec::new();
    for &(t0, t1) in windows {
        let mine: Vec<(f64, f64)> = cbs.iter().copied().filter(|&(a, b)| t0 <= a && a <= t1 && b >= a).collect();
        let mut row = Map::new();
        row.insert("e2e".into(), float_value(t1 - t0));
        row.insert("buffers".into(), Value::from(mine.len()));
        if !mine.is_empty() {
            let mut busy = 0.0;
            let mut end: Option<f64> = None;
            for &(a, b) in &mine {
                match end {
                    Some(e) if a <= e => {
                        if b > e {
                            busy += b - e;
                            end = Some(b);
                        }
                    }
                    _ => {
                        busy += b - a;
                        end = Some(b);
                    }
                }
            }
            let first = mine[0].0;
            let last = mine.iter().map(|&(_, b)| b).fold(f64::NEG_INFINITY, |m, b| if b > m { b } else { m });
            row.insert("start".into(), float_value(first - t0));
            row.insert("busy".into(), float_value(busy));
            row.insert("gaps".into(), float_value((last - first) - busy));
            row.insert("tail".into(), float_value(t1 - last));
        }
        out.push(row);
    }
    out
}

fn num(v: &Value) -> f64 {
    v.as_f64().unwrap_or(f64::NAN)
}

fn is_int(v: &Value) -> bool {
    matches!(v, Value::Number(n) if !n.is_f64())
}

/// `statistics.median` over Python numbers: an odd count returns the middle element itself (an int stays an int),
/// an even count `(a + b) / 2` (a float).
fn median_value(xs: &[&Value]) -> Value {
    let mut s: Vec<&Value> = xs.to_vec();
    s.sort_by(|a, b| num(a).partial_cmp(&num(b)).unwrap_or(std::cmp::Ordering::Equal));
    let n = s.len();
    if n % 2 == 1 {
        return s[n / 2].clone();
    }
    let (a, b) = (s[n / 2 - 1], s[n / 2]);
    if is_int(a) && is_int(b) {
        // int + int is exact in Python; i64 sums of counts do not overflow
        let (x, y) = (a.as_i64().unwrap_or(0), b.as_i64().unwrap_or(0));
        return float_value((x + y) as f64 / 2.0);
    }
    float_value((num(a) + num(b)) / 2.0)
}

/// Per-key medians over the rows (keys in Python's order), plus "idle" = e2e - busy.
pub fn summarize(rows: &[Row]) -> Map<String, Value> {
    const KEYS: [&str; 9] = ["e2e", "start", "busy", "gaps", "tail", "buffers", "residency_commits", "dispatches", "barriers"];
    let mut s = Map::new();
    for k in KEYS {
        let xs: Vec<&Value> = rows.iter().filter_map(|r| r.get(k)).collect();
        if !xs.is_empty() {
            s.insert(k.into(), median_value(&xs));
        }
    }
    if let (Some(busy), Some(e2e)) = (s.get("busy"), s.get("e2e")) {
        if num(e2e) != 0.0 {
            let idle = if is_int(e2e) && is_int(busy) {
                Value::from(e2e.as_i64().unwrap_or(0) - busy.as_i64().unwrap_or(0))
            } else {
                float_value(num(e2e) - num(busy))
            };
            s.insert("idle".into(), idle);
        }
    }
    s
}

/// The variant names: "A", then "B", "C", ... per variant.
pub fn variant_names(n_variants: usize) -> Vec<String> {
    let mut v = vec!["A".to_string()];
    v.extend((0..n_variants).map(|i| char::from_u32('B' as u32 + i as u32).unwrap_or('?').to_string()));
    v
}

/// The `  <name>: <options dict or (defaults)>` line logged before the rounds.
pub fn config_line(name: &str, options: &Value) -> String {
    let empty = options.as_object().map(|o| o.is_empty()).unwrap_or(false);
    format!("  {name}: {}", if empty { "(defaults)".to_string() } else { py_str(options) })
}

/// The per-variant result line of run_overhead / _log_variants for a summary `s`.
pub fn variant_line(name: &str, s: &Map<String, Value>) -> String {
    let ms = |k: &str| match s.get(k) {
        Some(v) => fmt_f64(num(v) * 1e3, "8.3f"),
        None => "       -".to_string(),
    };
    let get = |k: &str, spec: &str| match s.get(k) {
        Some(v) => fmt_value(v, spec),
        None => fmt_value(&Value::from(0), spec),
    };
    format!(
        "  {name}: e2e {}  busy {}  idle {} = start {} + gaps {} + tail {} ms; {} command buffers, {} residency \
         commits, {} dispatches, {} barriers / call",
        ms("e2e"),
        ms("busy"),
        ms("idle"),
        ms("start"),
        ms("gaps"),
        ms("tail"),
        get("buffers", ".0f"),
        get("residency_commits", ".2f"),
        get("dispatches", ".0f"),
        get("barriers", ".0f"),
    )
}

/// `out["variants"][name] = {"options": options, **summary}`.
pub fn variant_entry(options: &Value, summary: &Map<String, Value>) -> Value {
    let mut m = Map::new();
    m.insert("options".into(), options.clone());
    for (k, v) in summary {
        m.insert(k.clone(), v.clone());
    }
    Value::Object(m)
}

/// cmd_tune's `--grid k=v1,v2 ...`: the axes' keys and the combinations (itertools.product order; a later duplicate
/// key in a combination overwrites, as `dict(pairs)`), `[{}]` without axes. An axis without values gives no
/// combination at all (as in Python, where `combos[0]` then fails).
/// One `--grid` axis: its (key, value) pairs.
pub type Axis = Vec<(String, String)>;

pub fn tune_grid<S: AsRef<str>>(grid: &[S]) -> (Vec<Axis>, Vec<Map<String, Value>>) {
    let mut axes = Vec::new();
    for g in grid {
        let g = g.as_ref();
        let (k, vs) = g.split_once('=').unwrap_or((g, ""));
        axes.push(
            vs.split(',')
                .map(str::trim)
                .filter(|v| !v.is_empty())
                .map(|v| (k.trim().to_string(), v.to_string()))
                .collect::<Vec<_>>(),
        );
    }
    if axes.is_empty() {
        return (axes, vec![Map::new()]);
    }
    let mut combos: Vec<Map<String, Value>> = vec![Map::new()];
    for ax in &axes {
        let mut next = Vec::new();
        for c in &combos {
            for (k, v) in ax {
                let mut c2 = c.clone();
                c2.insert(k.clone(), Value::String(v.clone()));
                next.push(c2);
            }
        }
        combos = next;
    }
    (axes, combos)
}

/// cmd_tune's printout after the overhead run: "  ranking (e2e median):", one line per variant (sorted by e2e, the
/// options restricted to the grid's axis keys), then "  best as a runtime_options.json entry: <json>".
/// `axes` as from tune_grid. Errors as Python's KeyError / IndexError would.
pub fn tune_ranking(out: &Value, axes: &[Axis]) -> Result<Vec<String>, String> {
    let variants = out.get("variants").and_then(Value::as_object).ok_or("KeyError: 'variants'")?;
    let e2e_or = |v: &Value| v.get("e2e").map(num).unwrap_or(1e9);
    let mut rows: Vec<(&String, &Value)> = variants.iter().collect();
    rows.sort_by(|a, b| e2e_or(a.1).partial_cmp(&e2e_or(b.1)).unwrap_or(std::cmp::Ordering::Equal));
    let best = rows.first().ok_or("IndexError: list index out of range")?.1;
    let best_e2e = best.get("e2e").map(num).ok_or("KeyError: 'e2e'")?;
    let mut axis_keys = Vec::new();
    for ax in axes {
        axis_keys.push(ax.first().ok_or("IndexError: list index out of range")?.0.as_str());
    }
    let mut lines = vec!["  ranking (e2e median):".to_string()];
    for (name, v) in &rows {
        let e2e = v.get("e2e").map(num).ok_or("KeyError: 'e2e'")?;
        let diff = 100.0 * (e2e / best_e2e - 1.0);
        let mut opts = Map::new();
        if let Some(o) = v.get("options").and_then(Value::as_object) {
            for (k, x) in o {
                if axis_keys.contains(&k.as_str()) {
                    opts.insert(k.clone(), x.clone());
                }
            }
        }
        lines.push(format!(
            "    {name}: {} ms  +{} %  {}",
            fmt_f64(e2e * 1e3, "9.3f"),
            fmt_f64(diff, "5.1f"),
            py_str(&Value::Object(opts))
        ));
    }
    let best_opts = best.get("options").cloned().unwrap_or(Value::Object(Map::new()));
    lines.push(format!("  best as a runtime_options.json entry: {}", dumps(&best_opts, JsonStyle::Default)));
    Ok(lines)
}
