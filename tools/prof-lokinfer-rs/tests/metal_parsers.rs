//! metal.rs on the fixtures of tests/tools/test_prof_metal.py (same expected values), plus byte-for-byte JSON /
//! text parity against the Python module's output on the same fixtures (tests/metal_fixtures/mod.rs).
mod metal_fixtures;

use std::path::{Path, PathBuf};

use metal_fixtures::*;
use prof_lokinfer::metal;
use prof_lokinfer::pyfmt::{dumps, JsonStyle};
use serde_json::{json, Map, Value};

fn j(v: &Value) -> String {
    dumps(v, JsonStyle::Indent(1))
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

#[test]
fn split_air_and_stats() {
    let mods = metal::split_air_dump(AIR_DUMP);
    let names: Vec<&str> = mods.iter().map(|m| m.0.as_str()).collect();
    assert_eq!(names, ["add_f32", "gemm_f32"]);
    let as_dict: Map<String, Value> = mods.iter().map(|(k, v)| (k.clone(), Value::String(v.clone()))).collect();
    assert_eq!(j(&Value::Object(as_dict)), EXP_SPLIT);
    let a = metal::air_stats(&mods[0].1);
    assert_eq!(a["load_device"], 2);
    assert_eq!(a["store_device"], 1);
    assert_eq!(a["fadd"], 1);
    assert_eq!(a["instructions"], 5);
    assert_eq!(a["source"], "/r/kernels/gpu/elementwise.metal");
    assert_eq!(j(&a), EXP_AIR_ADD);
    let g = metal::air_stats(&mods[1].1);
    assert_eq!(g["load_threadgroup"], 1);
    assert_eq!(g["store_threadgroup"], 1);
    assert_eq!(g["fma"], 1);
    assert_eq!(g["barrier"], 1);
    assert_eq!(g["loops"], 1);
    assert_eq!(g["blocks"], 2);
    assert_eq!(g["source"], Value::Null);
    assert_eq!(j(&g), EXP_AIR_GEMM);
}

#[test]
fn find_source_real_kernels() {
    let root = repo_root();
    let (f, line) = metal::find_source(&root, "add_f32").unwrap().unwrap();
    assert_eq!(f.file_name().unwrap(), "elementwise.metal");
    assert!(line > 0);
    // declared through [[host_name("...")]]
    let (f, _) = metal::find_source(&root, "lk_conv1d_lc_f32").unwrap().unwrap();
    assert_eq!(f.file_name().unwrap(), "kokoro_lc.metal");
    assert!(metal::find_source(&root, "definitely_not_a_kernel").unwrap().is_none());
}

#[test]
fn time_profile_summary_resolves_refs() {
    let s = metal::time_profile_summary(TIME_PROFILE, Some("python"), 40).unwrap();
    assert_eq!(s["samples"], 3);
    assert_eq!(s["weight_ns"], 3_000_000);
    let self_: Vec<(&str, f64)> =
        s["self"].as_array().unwrap().iter().map(|r| (r["symbol"].as_str().unwrap(), r["ms"].as_f64().unwrap())).collect();
    assert_eq!(self_, [("lk::kernels::cpu::gemm", 2.0), ("write", 1.0)]);
    let total = |name: &str| s["total"].as_array().unwrap().iter().find(|r| r["symbol"] == name).unwrap()["ms"].clone();
    assert_eq!(total("main"), json!(3.0));
    assert_eq!(total("run"), json!(3.0));
    assert_eq!(j(&s), EXP_TP_PY);
    let all = metal::time_profile_summary(TIME_PROFILE, None, 40).unwrap();
    assert_eq!(all["samples"], 4);
    assert_eq!(j(&all), EXP_TP);
}

#[test]
fn interval_summary() {
    let s = metal::interval_summary(GPU_INTERVALS, Some("channel-name"), None, 40).unwrap();
    assert_eq!(s["count"], 3);
    assert_eq!(s["total_ms"].as_f64().unwrap(), 1800.0 / 1e6);
    let by: Vec<(&str, i64)> =
        s["by_label"].as_array().unwrap().iter().map(|r| (r["label"].as_str().unwrap(), r["count"].as_i64().unwrap())).collect();
    assert_eq!(by, [("Compute", 2), ("Render", 1)]);
    assert_eq!(s["busy_ms"].as_f64().unwrap(), (1000.0 + 500.0) / 1e6);
    assert_eq!(s["span_ms"].as_f64().unwrap(), 4500.0 / 1e6);
    assert_eq!(j(&s), EXP_IV);
    let p = metal::interval_summary(GPU_INTERVALS, Some("channel-name"), Some("python"), 40).unwrap();
    assert_eq!(p["count"], 2);
    assert_eq!(p["busy_ms"].as_f64().unwrap(), 1000.0 / 1e6);
    assert_eq!(j(&p), EXP_IV_PY);
    assert_eq!(j(&metal::interval_summary(GPU_INTERVALS, None, None, 40).unwrap()), EXP_IV_DEFAULT);
}

#[test]
fn counter_summary_and_format() {
    let c = metal::counter_summary(COUNTER_XML, 60).unwrap();
    assert_eq!(c["counters"], json!([{"counter": "ALU Utilization", "mean": 50.0, "max": 60.0}]));
    assert_eq!(j(&c), EXP_CS);
    let mut tables = Map::new();
    tables.insert("metal-gpu-counter-intervals".into(), c);
    tables.insert(
        "metal-gpu-intervals".into(),
        metal::interval_summary(GPU_INTERVALS, Some("channel-name"), None, 40).unwrap(),
    );
    tables.insert("time-profile".into(), metal::time_profile_summary(TIME_PROFILE, None, 40).unwrap());
    let s = json!({"trace": "t.trace", "schemas": ["a"], "tables": Value::Object(tables)});
    let text = metal::format_trace_summary(&s);
    assert!(text.contains("ALU Utilization") && text.contains("Compute") && text.contains("lk::kernels::cpu::gemm"));
    assert_eq!(text, EXP_FMT_TEST);
}

#[test]
fn format_trace_summary_all_table_kinds() {
    let dir = metal::tempdir().unwrap();
    let f = dir.join("v.xml");
    std::fs::write(&f, COUNTER_VALUES).unwrap();
    let mut tables = Map::new();
    let mut put = |k: &str, v: Value| {
        tables.insert(k.to_string(), v);
    };
    put("time-profile", metal::time_profile_summary(TIME_PROFILE, Some("python"), 40).unwrap());
    put("metal-gpu-intervals", metal::interval_summary(GPU_INTERVALS, Some("channel-name"), Some("python"), 40).unwrap());
    put(
        "gpu-performance-state-intervals",
        metal::interval_summary(
            "<trace-query-result><node><schema><col><mnemonic>start</mnemonic></col></schema><row><x>1</x></row></node></trace-query-result>",
            Some("gpu-performance-state"),
            None,
            40,
        )
        .unwrap(),
    );
    put("metal-gpu-counter-intervals", metal::counter_summary(COUNTER_XML, 60).unwrap());
    put("gpu-counter-value", metal::counter_values_summary(&f, COUNTER_INFO).unwrap());
    put("MetricAggregationForProcess", metal::metric_summary(METRIC_XML, Some("python")).unwrap());
    put("metal-shader-profiler-intervals", json!({"error": "xcrun xctrace export ... failed (1): no such table"}));
    let full = json!({"trace": "/x/run.trace", "schemas": ["gpu-counter-value", "metal-gpu-intervals", "time-profile", "tick"],
        "tables": Value::Object(tables)});
    assert_eq!(j(&full), EXP_FULL_JSON);
    assert_eq!(metal::format_trace_summary(&full), EXP_FMT_FULL);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn sample_top_of_stack() {
    let rows = metal::sample_top_of_stack(SAMPLE_REPORT, 30);
    assert_eq!(rows[0], ("__psynch_cvwait  (in libsystem_kernel.dylib)".to_string(), 11823));
    assert_eq!(rows.len(), 3);
    let v = Value::Array(rows.iter().map(|(s, n)| json!([s, n])).collect());
    assert_eq!(j(&v), EXP_SAMPLE);
    assert!(metal::sample_top_of_stack("no section", 30).is_empty());
}

#[test]
fn toc_schemas() {
    let toc = r#"<trace-toc><run number="1"><data><table schema="time-profile"/><table schema="tick" frequency="1"/><table schema="time-profile"/></data></run></trace-toc>"#;
    assert_eq!(metal::toc_schemas(toc).unwrap(), ["time-profile", "tick", "time-profile"]);
}

#[test]
fn counter_values_summary() {
    let dir = metal::tempdir().unwrap();
    assert!(dir.file_name().unwrap().to_str().unwrap().starts_with("lokinfer-metal-"));
    let f = dir.join("v.xml");
    std::fs::write(&f, COUNTER_VALUES).unwrap();
    let s = metal::counter_values_summary(&f, COUNTER_INFO).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(s["rows"], 4);
    let c = |name: &str| s["counters"].as_array().unwrap().iter().find(|r| r["counter"] == name).unwrap().clone();
    assert_eq!(c("ALU Utilization")["mean"], json!(40.0));
    assert_eq!(c("ALU Utilization")["max"], json!(60.0));
    let occ = c("Compute Occupancy");
    assert_eq!(occ["mean"], json!(30.0));
    assert_eq!(occ["mean_nonzero"], json!(60.0));
    assert_eq!(occ["nonzero_pct"], json!(50.0));
    assert_eq!(j(&s), EXP_CV);
}

#[test]
fn metric_summary() {
    let s = metal::metric_summary(METRIC_XML, Some("python")).unwrap();
    let m = |name: &str| s["metrics"].as_array().unwrap().iter().find(|r| r["metric"] == name).unwrap().clone();
    assert_eq!(m("useful")["share_pct"], json!(75.0));
    assert_eq!(m("processing")["mean"], json!(1.0));
    assert_eq!(m("cycle")["int_sum"], json!(500));
    assert_eq!(j(&s), EXP_MS);
    assert_eq!(j(&metal::metric_summary(METRIC_XML, None).unwrap()), EXP_MS_ALL);
}

#[test]
fn disasm_stats() {
    let s = metal::disasm_stats(AGX_DIS);
    assert_eq!(s, json!({"gprs": 59, "halves": 118, "spill_ops": 2, "instructions": 5, "reg_max_threads": 832}));
    assert_eq!(j(&s), EXP_DIS);
}

#[test]
fn threads_for_halves_table() {
    // Apple 7 / 8 band (matches MTLComputePipelineState.maxTotalThreadsPerThreadgroup on the M2 Max)
    let got: Vec<i64> = [50, 104, 112, 118, 136, 174, 208, 256, 300].iter().map(|h| metal::threads_for_halves(*h)).collect();
    assert_eq!(got, [1024, 1024, 896, 832, 768, 576, 512, 384, 384]);
}

#[test]
fn templates_and_curated() {
    assert_eq!(metal::template_label("metal"), "Metal System Trace");
    assert_eq!(metal::template_label("gpu-counters"), "Metal System Trace + Metal GPU Counters");
    assert_eq!(metal::template_label("My Template"), "My Template");
    let names: Vec<&str> = metal::CURATED.iter().map(|c| c.0).collect();
    assert_eq!(names[0], "time-profile");
    assert_eq!(names[names.len() - 1], "MetricAggregationForProcess");
}

#[test]
fn sh_reports_failures_like_python() {
    let e = metal::sh(&["sh", "-c", "echo oops >&2; exit 3"], true, None).unwrap_err();
    assert_eq!(e, metal::MetalError::Command("sh -c echo oops >&2; exit 3 failed (3): oops".into()));
    let p = metal::sh(&["sh", "-c", "printf hi; exit 1"], false, None).unwrap();
    assert_eq!((p.returncode, p.stdout.as_str()), (1, "hi"));
    let e = metal::sh(&["definitely-not-a-command-xyz"], true, None).unwrap_err();
    assert_eq!(e, metal::MetalError::Other("[Errno 2] No such file or directory: 'definitely-not-a-command-xyz'".into()));
}

#[test]
fn edge_cases_match_python() {
    assert_eq!(j(&metal::interval_summary(EDGE_IV, None, None, 40).unwrap()), EXP_IV_EDGE);
    assert_eq!(j(&metal::interval_summary(EDGE_IV, None, Some("py"), 1).unwrap()), EXP_IV_P);
    assert_eq!(j(&metal::counter_summary(EDGE_CS, 60).unwrap()), EXP_CS_EDGE);
    assert_eq!(j(&metal::metric_summary(EDGE_MS, None).unwrap()), EXP_MS_EDGE);
    let dir = metal::tempdir().unwrap();
    let f = dir.join("e.xml");
    std::fs::write(&f, EDGE_CV).unwrap();
    let cv = metal::counter_values_summary(&f, "<x/>").unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(j(&cv), EXP_CV_EDGE);
}
