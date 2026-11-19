//! collect.py's orchestration: `run` on one device (the engine measures; this builds run.json, notes, the report and
//! the console summary exactly as profile_lokinfer prints it).
use crate::analysis::{build_run, IrPass};
use crate::engine::Engine;
use crate::pyfmt::{dumps, fmt_f64, fmt_value, py_str, JsonStyle};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub struct RunOpts {
    pub iters: i64,
    pub runs: i64,
    pub min_time: f64,
    pub warm_time: f64,
    pub serialize: bool,
    pub udid: Option<String>,
    pub inputs: Option<String>,
    pub with_ir: bool,
    pub report: bool,
    pub dispatch_times: bool,
    pub out_base: Option<PathBuf>,
    /// filled with the engine's measured-phase windows ([label, t0, t1] epoch seconds; --power)
    pub windows: std::cell::RefCell<Vec<(String, f64, f64)>>,
}

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap_or(0.0)
}

fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) | Some(Value::Bool(false)) => false,
        Some(Value::Number(n)) => n.as_f64() != Some(0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
        _ => true,
    }
}

pub fn now_iso() -> String {
    chrono::Local::now().format("%Y-%m-%dT%H:%M:%S").to_string()
}

/// collect.notes_for.
pub fn notes_for(run: &Value) -> Vec<String> {
    let mut n = Vec::new();
    let st = run.get("machine_state").filter(|v| truthy(Some(v))).cloned().unwrap_or(json!({}));
    if truthy(st.get("low_power_mode")) {
        n.push("Low Power Mode was ON: timings are not comparable with the baselines.".to_string());
    }
    let th = st.get("thermal").map(py_str).unwrap_or_else(|| "nominal".into());
    if !["nominal", "unknown", "None"].contains(&th.as_str()) && !th.is_empty() {
        n.push(format!("Thermal state '{th}': the device may be throttled."));
    }
    if st.get("power").and_then(Value::as_str) == Some("battery") {
        n.push("On battery power.".into());
    }
    let s = &run["summary"];
    if s.get("gpu_mode").and_then(Value::as_str) == Some("serialize") {
        n.push("GPU kernels were serialized (commit + wait each): no CPU/GPU overlap in the profiled calls; per-kernel \
                GPU times are exact but the call total is inflated.".into());
    }
    if run["backend"].as_str() == Some("gpu") && truthy(s.get("gpu_kernels")) && !truthy(s.get("gpu_timestamps")) {
        n.push("No GPU timestamps (counter heap unavailable): GPU rows are CPU wall times.".into());
    }
    let ov = s.get("profile_overhead_pct").map(f).unwrap_or(0.0);
    if ov > 10.0 {
        n.push(format!("Profiled calls are {}% slower than unprofiled ones.", fmt_f64(ov, ".0f")));
    }
    n
}

/// profile_lokinfer's console summary (the lines after the measurement).
pub fn summary_lines(run: &Value, run_dir: &Path) -> Vec<String> {
    let s = &run["summary"];
    let e = &s["e2e_ms"];
    let mut out = vec![format!("  e2e median {} ms (p10 {}, p90 {}, n={}); profiled call {} ms",
                               fmt_value(&e["median"], ".3f"), fmt_value(&e["p10"], ".3f"), fmt_value(&e["p90"], ".3f"),
                               py_str(&e["n"]), fmt_value(&s["profiled_ms"]["median"], ".3f"))];
    let or0 = |k: &str| s.get(k).cloned().filter(|v| truthy(Some(v))).unwrap_or(json!(0));
    if truthy(s.get("gpu_busy_ms")) {
        out.push(format!("  GPU busy {} ms, idle {} ms ({} % utilized)", fmt_value(&s["gpu_busy_ms"], ".3f"),
                         fmt_value(&or0("gpu_idle_ms"), ".3f"), fmt_value(&or0("gpu_utilization_pct"), ".1f")));
    }
    if truthy(s.get("encode_ms")) {
        out.push(format!("  encode {} ms per call ({} us per GPU kernel, waits excluded)", fmt_value(&s["encode_ms"], ".3f"),
                         fmt_value(&s["encode_us_per_kernel"], ".2f")));
    }
    if truthy(s.get("sol_ms")) {
        out.push(format!("  speed of light {} ms ({} % of e2e; peaks {} GB/s, {} TF/s)", fmt_value(&s["sol_ms"], ".3f"),
                         fmt_value(&s["sol_pct"], ".0f"), fmt_f64(f(&s["peaks"]["bw"]) / 1e9, ".0f"),
                         fmt_f64(f(&s["peaks"]["flops"]) / 1e12, ".1f")));
    }
    for k in run["kernels"].as_array().into_iter().flatten().take(12) {
        let tf = if truthy(k.get("tflops")) { format!("{} TF/s", fmt_value(&k["tflops"], "6.2f")) } else { " ".repeat(11) };
        let gb = if truthy(k.get("gbs")) { format!("{} GB/s", fmt_value(&k["gbs"], "5.0f")) } else { " ".repeat(10) };
        let sol = match k.get("sol_pct") {
            Some(v) if !v.is_null() => format!("SOL {}% {} +{}", fmt_value(v, "3.0f"),
                                               k["bound"].as_str().unwrap_or("").chars().take(3).collect::<String>(),
                                               fmt_value(&k["headroom_ms"], ".3f")),
            _ => String::new(),
        };
        out.push(format!("  {} ms {}%  x{} {}  {} {}  {} {}", fmt_value(&k["total_ms"], "9.3f"), fmt_value(&k["pct"], "5.1f"),
                         fmt_value(&k["calls"], "<6g"), py_str(&k["device"]), tf, gb, crate::pyfmt::fmt_str(&sol, "24s"),
                         py_str(&k["name"])));
    }
    out.push(format!("  -> {}", run_dir.display()));
    out
}

/// One `run` on one device; returns the run directory (Err = the SystemExit message).
pub fn profile_lokinfer(eng: &mut Engine, model: &str, device: &str, case: Option<&str>, o: &RunOpts)
                        -> Result<PathBuf, String> {
    let root = crate::paths::root();
    // The engine measures, then makes the run directory (collect.new_run_dir, after the measurement as in Python).
    let r = eng.call("profile", json!({"model": model, "device": device, "case": case, "iters": o.iters, "runs": o.runs,
                                       "min_time": o.min_time, "warm_time": o.warm_time, "serialize": o.serialize,
                                       "udid": o.udid, "inputs": o.inputs, "with_ir": o.with_ir,
                                       "dispatch_times": o.dispatch_times,
                                       "out_base": o.out_base.as_ref().map(|p| p.to_string_lossy().to_string())}))?;
    let run_dir = PathBuf::from(r["run_dir"].as_str().unwrap_or(""));
    for w in r["windows"].as_array().into_iter().flatten() {
        o.windows.borrow_mut().push((format!("{} {}", device, w[0].as_str().unwrap_or("")), w[1].as_f64().unwrap_or(0.0),
                                     w[2].as_f64().unwrap_or(0.0)));
    }
    let raw: Value = serde_json::from_str(&std::fs::read_to_string(run_dir.join("raw_profile.json")).map_err(|e| e.to_string())?)
        .map_err(|e| format!("raw_profile.json: {e}"))?;
    let mut meta = Map::new();
    meta.insert("id".into(), json!(run_dir.file_name().unwrap().to_string_lossy()));
    meta.insert("model".into(), r["title"].clone());
    meta.insert("model_key".into(), r["model_key"].clone());
    meta.insert("case".into(), r["case"].clone());
    meta.insert("device".into(), r["device_label"].clone());
    meta.insert("target".into(), r["target"].clone());
    meta.insert("backend".into(), r["backend"].clone());
    meta.insert("created".into(), json!(now_iso()));
    meta.insert("machine_state".into(), r["machine_state"].clone());
    meta.insert("host".into(), r["host"].clone());
    meta.insert("settings".into(), r["settings"].clone());
    meta.insert("files".into(), json!({"raw": "raw_profile.json"}));
    let e2e: Vec<f64> = r["e2e_ms"].as_array().into_iter().flatten().filter_map(Value::as_f64).collect();
    let passes: Option<Vec<IrPass>> = r.get("ir_passes").and_then(Value::as_array).map(|ps| {
        ps.iter()
            .map(|p| {
                let file = p["file"].as_str().map(str::to_string);
                let text = file.as_ref().and_then(|f| std::fs::read_to_string(run_dir.join(f)).ok()).unwrap_or_default();
                IrPass { name: p["name"].as_str().unwrap_or("").to_string(), file, text }
            })
            .collect()
    });
    let scratch: HashMap<String, i64> = r["scratch"].as_object().map(|m| m.iter().map(|(k, v)| (k.clone(), v.as_i64().unwrap_or(0))).collect())
        .unwrap_or_default();
    let mut run = build_run(&raw, &meta, &e2e, passes.as_deref(), &scratch, &root)?;
    let warn = notes_for(&run);
    if !warn.is_empty() {
        run["notes"] = json!(warn);
    }
    std::fs::write(run_dir.join("run.json"), dumps(&run, JsonStyle::Indent(1))).map_err(|e| e.to_string())?;
    if o.report {
        crate::report::write_report(&run_dir)?;
    }
    for l in summary_lines(&run, &run_dir) {
        println!("{l}");
    }
    Ok(run_dir)
}

/// torch_prof.profile_torch: the engine measures into the run directory, this writes run.json / the report.
pub fn profile_torch(eng: &mut Engine, model: &str, device: &str, case: Option<&str>, iters: i64, runs: i64,
                     min_time: f64) -> Result<PathBuf, String> {
    if device != "cpu" && device != "mps" {
        return Err("prof-torch devices: cpu, mps (the iPhone has no PyTorch)".into());
    }
    let r = eng.call("torch_profile", json!({"model": model, "device": device, "case": case, "iters": iters, "runs": runs,
                                            "min_time": min_time}))?;
    let run_dir = PathBuf::from(r["run_dir"].as_str().unwrap_or(""));
    let mut meta = Map::new();
    meta.insert("id".into(), json!(run_dir.file_name().unwrap().to_string_lossy()));
    meta.insert("model".into(), r["title"].clone());
    meta.insert("model_key".into(), r["model_key"].clone());
    meta.insert("case".into(), r["case"].clone());
    meta.insert("device".into(), r["device_label"].clone());
    meta.insert("target".into(), json!("mac"));
    meta.insert("backend".into(), json!(device));
    meta.insert("created".into(), json!(now_iso()));
    meta.insert("machine_state".into(), r["machine_state"].clone());
    meta.insert("host".into(), r["host"].clone());
    meta.insert("settings".into(), json!({"iters": iters, "runs": runs, "per_op_sync": device == "mps"}));
    meta.insert("files".into(), r["files"].clone());
    let events: Vec<Value> = r["events"].as_array().cloned().unwrap_or_default();
    let e2e: Vec<f64> = r["e2e_ms"].as_array().into_iter().flatten().filter_map(Value::as_f64).collect();
    let mut run = crate::analysis::build_torch_run(&events, &meta, &e2e, iters.max(0) as usize);
    let note = format!("Per-op rows come from a TorchDispatchMode timer (leaf aten ops){}",
                       if device == "mps" { "; each MPS op is followed by torch.mps.synchronize(), so rows are serialized \
                                             GPU times and their sum exceeds the e2e time (no overlap)." } else { "." });
    run["notes"] = json!([note]);
    std::fs::write(run_dir.join("run.json"), dumps(&run, JsonStyle::Indent(1))).map_err(|e| e.to_string())?;
    crate::report::write_report(&run_dir)?;
    println!("  e2e median {} ms", fmt_value(&run["summary"]["e2e_ms"]["median"], ".3f"));
    for k in run["kernels"].as_array().into_iter().flatten().take(12) {
        println!("  {} ms {}%  x{} {}", fmt_value(&k["total_ms"], "9.3f"), fmt_value(&k["pct"], "5.1f"),
                 fmt_value(&k["calls"], "<6g"), py_str(&k["name"]));
    }
    println!("  -> {}", run_dir.display());
    Ok(run_dir)
}
