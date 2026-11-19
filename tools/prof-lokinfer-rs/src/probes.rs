//! Extensions over prof-lokinfer-legacy (D9, from the metal-perf study, docs/impl-notes/research-metal-perf.md section 4):
//!   peaks           measured DRAM read bandwidth per device (grid-stride uint4 reads over resident buffers larger than
//!                   the SLC, rotated; per-kernel GPU timestamps)
//!   access-pattern  row-wise (each lane walks its own row) vs tiled (512 contiguous bytes per load instruction) reads
//! Both run the `probe_read_gpu` / `probe_rows_gpu` kernels through the engine on the Mac or the iPhone (LokiHost).
//! `--save` merges the result into perf/device_probes.json (machine-written; perf/device_peaks.json stays curated).
use crate::argp::{Args, Parser};
use crate::engine::Engine;
use crate::pyfmt::{dumps, fmt_f64, JsonStyle};
use serde_json::{json, Map, Value};

fn ints(s: &str) -> Result<Vec<i64>, String> {
    s.split(',').filter(|x| !x.trim().is_empty()).map(|x| x.trim().parse::<i64>().map_err(|_| format!("not an int: {x}"))).collect()
}

fn common(p: &mut Parser) {
    p.opt(&["--device", "-d"], Some("mac-gpu"), "mac-gpu or iphone-gpu");
    p.int(&["--iters"], 10, "profiled calls (after >= 1 s of warm-up)");
    p.flag(&["--save"], "merge the result into perf/device_probes.json");
    p.opt(&["--udid"], None, "iPhone UDID (default $LOKINFER_IPHONE or the test phone)");
    p.flag(&["--force"], "use the phone even if a bench is running");
}

pub fn parser(prog: &str, cmd: &str) -> Parser {
    match cmd {
        "peaks" => {
            let mut p = Parser::new(&format!("{prog} peaks"), "measured DRAM read bandwidth of a GPU: grid-stride \
                                     16-byte reads of resident buffers larger than the SLC, per-kernel GPU timestamps");
            common(&mut p);
            p.opt(&["--threads"], Some("16384,65536,262144,1048576"), "grid sizes to try (comma-separated)");
            p.int(&["--mb"], 0, "MiB per buffer (default: Mac 512, iPhone 128)");
            p.int(&["--buffers"], 4, "buffers read in rotation per call (defeats the SLC)");
            p
        }
        _ => {
            let mut p = Parser::new(&format!("{prog} access-pattern"), "row-wise vs tiled weight-read order: each \
                                     lane walks its own row vs 512 contiguous bytes per load instruction, same bytes");
            common(&mut p);
            p.int(&["--rows"], 34816, "rows per matrix (a multiple of 32; e.g. a GEMV's output features)");
            p.int(&["--row-bytes"], 2560, "bytes per row (e.g. K x bits / 8)");
            p.opt(&["--steps"], Some("1,2,4,8"), "16-byte loads per lane per step (comma-separated)");
            p.int(&["--buffers"], 0, "matrix copies read in rotation (default: Mac 12, iPhone 6)");
            p
        }
    }
}

fn gbs(bytes: f64, ns: f64) -> f64 {
    bytes / ns
}

fn save(device: &str, key: &str, entry: Value) -> Result<(), String> {
    let p = crate::paths::root().join("perf").join("device_probes.json");
    let mut all: Map<String, Value> = std::fs::read_to_string(&p).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
    let d = all.entry(device.to_string()).or_insert_with(|| json!({}));
    d[key] = entry;
    std::fs::write(&p, dumps(&Value::Object(all), JsonStyle::Indent(1)) + "\n").map_err(|e| e.to_string())?;
    println!("  saved to {}", p.display());
    Ok(())
}

fn run_probe(a: &Args, req: Value) -> Result<Map<String, Value>, String> {
    let device = a.s("device");
    if device != "mac-gpu" && device != "iphone-gpu" {
        return Err("probes: --device mac-gpu or iphone-gpu".into());
    }
    crate::paths::check_phone(&device, a.flag("force"))?;
    let mut eng = Engine::start()?;
    let mut req = req;
    req["device"] = json!(device);
    req["iters"] = json!(a.i("iters"));
    req["udid"] = json!(a.get("udid"));
    eng.call("probe", req)
}

/// (p10..p90 band as text, median GB/s, n). Medians: the first kernel of a call can carry a skewed start stamp.
fn stats_of(c: &Value, bytes: f64) -> (String, f64, usize) {
    let ns: Vec<f64> = c["gpu_ns"].as_array().into_iter().flatten().filter_map(Value::as_f64).collect();
    match crate::stats::percentiles(&ns) {
        None => ("-".into(), 0.0, 0),
        Some([med, p10, p90, _, _]) => (format!("{}-{}", fmt_f64(gbs(bytes, p90), ".0f"), fmt_f64(gbs(bytes, p10), ".0f")),
                                        gbs(bytes, med), ns.len()),
    }
}

pub fn cmd_peaks(a: &Args) -> Result<(), String> {
    let device = a.s("device");
    let mb = if a.i("mb") > 0 { a.i("mb") } else if device.starts_with("iphone") { 128 } else { 512 };
    let threads = ints(&a.s("threads"))?;
    println!("[prof-lokinfer] peaks on {device}: {} x {mb} MiB buffers, grids {threads:?}, {} profiled calls",
             a.i("buffers"), a.i("iters"));
    let configs: Vec<Value> = threads.iter().map(|t| json!({"threads": t})).collect();
    let r = run_probe(a, json!({"kind": "read", "mb": mb, "nbuf": a.i("buffers"), "configs": configs}))?;
    let bytes = r["bytes_per_kernel"].as_f64().unwrap_or(0.0);
    println!("  {:>10} {:>12} {:>12} {:>6}", "threads", "median GB/s", "p90-p10", "n");
    let mut peak = (0.0, 0i64);
    for c in r["configs"].as_array().into_iter().flatten() {
        let (b, m, n) = stats_of(c, bytes);
        let t = c["threads"].as_i64().unwrap_or(0);
        println!("  {t:>10} {:>12} {:>12} {n:>6}", fmt_f64(m, ".1f"), b);
        if m > peak.0 {
            peak = (m, t); // medians: a single kernel's timestamps can be skewed when neighbours overlap
        }
    }
    let curated = crate::analysis::device_peaks(Some(&device), &crate::paths::root()).and_then(|p| p["bw"].as_f64());
    println!("  read peak {} GB/s (median) at {} threads{}", fmt_f64(peak.0, ".1f"), peak.1,
             curated.map(|c| format!(" (perf/device_peaks.json bw: {} GB/s)", fmt_f64(c / 1e9, ".0f"))).unwrap_or_default());
    if !r["gpu_timestamps"].as_bool().unwrap_or(false) {
        println!("  note: no GPU timestamps (counter heap unavailable): the numbers are CPU-side and pessimistic");
    }
    if a.flag("save") {
        save(&device, "read", json!({"gbs": crate::pyfmt::float_value((peak.0 * 10.0).round() / 10.0), "threads": peak.1,
                                     "buffers": a.i("buffers"), "mib_per_buffer": mb,
                                     "measured": crate::collect::now_iso(), "host": r["host"]}))?;
    }
    Ok(())
}

pub fn cmd_access_pattern(a: &Args) -> Result<(), String> {
    let device = a.s("device");
    let nbuf = if a.i("buffers") > 0 { a.i("buffers") } else if device.starts_with("iphone") { 6 } else { 12 };
    let (rows, rb) = (a.i("rows"), a.i("row_bytes"));
    let steps = ints(&a.s("steps"))?;
    if rows % 32 != 0 || steps.iter().any(|s| *s < 1 || rb % (16 * s) != 0) {
        return Err("access-pattern: rows must be a multiple of 32 and row bytes a multiple of 16 x every step".into());
    }
    println!("[prof-lokinfer] access-pattern on {device}: {rows} x {rb} B = {} MiB per matrix, {nbuf} copies, steps {steps:?}",
             fmt_f64((rows * rb) as f64 / 1048576.0, ".0f"));
    let mut configs = Vec::new();
    for tiled in [0, 1] {
        for s in &steps {
            configs.push(json!({"step": s, "tiled": tiled}));
        }
    }
    let r = run_probe(a, json!({"kind": "rows", "rows": rows, "row_bytes": rb, "nbuf": nbuf, "configs": configs}))?;
    let bytes = r["bytes_per_kernel"].as_f64().unwrap_or(0.0);
    let res: Vec<(i64, i64, f64, String)> = r["configs"].as_array().into_iter().flatten().map(|c| {
        let (b, m, _) = stats_of(c, bytes);
        (c["tiled"].as_i64().unwrap_or(0), c["step"].as_i64().unwrap_or(0), m, b)
    }).collect();
    println!("  {:8} {}", "order", steps.iter().map(|s| format!("{:>12}", format!("{} B/step", s * 16))).collect::<Vec<_>>().join(""));
    for (t, name) in [(0, "rowwise"), (1, "tiled")] {
        let cells: Vec<String> = steps.iter().map(|s| {
            res.iter().find(|x| x.0 == t && x.1 == *s).map(|x| format!("{:>12}", fmt_f64(x.2, ".1f"))).unwrap_or_default()
        }).collect();
        println!("  {name:8} {}", cells.join(""));
    }
    let best = |t: i64| res.iter().filter(|x| x.0 == t).map(|x| x.2).fold(0.0, f64::max);
    let (rw, tl) = (best(0), best(1));
    println!("  GB/s, median of the profiled kernels; row-wise reaches {} % of tiled", fmt_f64(if tl > 0.0 { 100.0 * rw / tl } else { 0.0 }, ".0f"));
    if a.flag("save") {
        save(&device, "access_pattern", json!({"rowwise_gbs": crate::pyfmt::float_value((rw * 10.0).round() / 10.0),
                                               "tiled_gbs": crate::pyfmt::float_value((tl * 10.0).round() / 10.0),
                                               "rows": rows, "row_bytes": rb, "copies": nbuf,
                                               "measured": crate::collect::now_iso(), "host": r["host"]}))?;
    }
    Ok(())
}

pub fn idle_gap_parser(prog: &str) -> Parser {
    let mut p = Parser::new(&format!("{prog} idle-gap"), "first-call latency after idle periods: a model is \
                             warmed up, then each round idles 0.05-5 s before one timed call (GPU clock ramp-down, \
                             driver pool shrink); the bench protocol only measures back-to-back calls");
    p.pos("model", "a prof-lokinfer target (gpt2, kokoro, llama3_3b_q4_decode, ...)");
    p.opt(&["--device", "-d"], Some("mac-gpu"), "mac-cpu, mac-gpu, iphone-cpu, iphone-gpu");
    p.opt(&["--case", "-c"], None, "input case (default: the model's dashboard case)");
    p.opt(&["--inputs"], None, ".npz with the arguments of a .lkm model");
    p.opt(&["--idles"], Some("0.05,0.25,0.5,1,1.5,3,5"), "idle lengths in seconds (comma-separated)");
    p.int(&["--rounds"], 5, "rounds (each idle length once per round, shuffled)");
    p.append(&["--set"], "k=v runtime setting for the model (repeatable), e.g. gpu.encode_qos=user-interactive");
    p.flag(&["--profile"], "per-kernel GPU timestamps on the timed calls: GPU busy vs GPU idle per call");
    p.opt(&["--prewarm"], Some("none"), "none, tiny (one 32-thread dispatch) or busy (a 64 MiB read) before the call").choices =
        Some(vec!["none", "tiny", "busy", "cpu", "gpu", "both", "model"]);
    p.float(&["--burn"], 0.03, "--prewarm cpu / gpu / both: seconds of CPU GEMM / GPU reads / both at once before the call");
    p.float(&["--lead"], 0.0, "--prewarm: seconds between the warm-up dispatch and the timed call");
    p.float(&["--keepalive"], 0.0, "a tiny dispatch every this many seconds during the idle (0: off)");
    p.opt(&["--udid"], None, "iPhone UDID (default $LOKINFER_IPHONE or the test phone)");
    p.flag(&["--force"], "use the phone even if a bench is running");
    p
}

pub fn cmd_idle_gap(a: &Args) -> Result<(), String> {
    let device = a.s("device");
    crate::paths::check_phone(&device, a.flag("force"))?;
    let idles: Vec<f64> = a.s("idles").split(',').filter(|x| !x.trim().is_empty())
        .map(|x| crate::argp::py_float(x).ok_or(format!("not a number: {x}"))).collect::<Result<_, _>>()?;
    let total: f64 = idles.iter().sum::<f64>() * a.i("rounds") as f64;
    println!("[prof-lokinfer] idle-gap {} on {device}: idles {:?} s x {} rounds (~{} s of idle)", a.s("model"), idles,
             a.i("rounds"), fmt_f64(total, ".0f"));
    let mut eng = Engine::start()?;
    let r = eng.call("idle_gap", json!({"model": a.s("model"), "device": device, "case": a.get("case"),
                                        "inputs": a.get("inputs"), "idles": idles, "rounds": a.i("rounds"),
                                        "udid": a.get("udid"), "profile": a.flag("profile"), "prewarm": a.s("prewarm"),
                                        "lead": a.f("lead"), "keepalive": a.f("keepalive"), "burn": a.f("burn"),
                                        "options": Value::Object(crate::argp::kv(&a.list("set")).into_iter()
                                            .map(|(k, v)| (k, json!(v))).collect())}))?;
    if a.s("prewarm") != "none" || a.f("keepalive") > 0.0 {
        println!("  mitigation: prewarm {} (lead {} s), keepalive {} s", a.s("prewarm"), crate::pyfmt::repr(a.f("lead")),
                 crate::pyfmt::repr(a.f("keepalive")));
    }
    // a timed value is seconds, or {"t", "e2e", "busy", "kernel_sum"} with --profile
    let field = |v: &Value, k: &str| -> Vec<f64> {
        v.as_array().into_iter().flatten().filter_map(|x| if k == "t" && x.is_number() { x.as_f64() } else { x[k].as_f64() })
            .map(|x| x * 1e3).collect()
    };
    let ms = |v: &Value| field(v, "t");
    let steady = ms(&r["steady"]);
    let s_med = crate::stats::median(&steady);
    println!("  {} case={} on {}: steady state {} ms (median of {})", crate::pyfmt::py_str(&r["model"]),
             crate::pyfmt::py_str(&r["case"]), crate::pyfmt::py_str(&r["device"]), fmt_f64(s_med, ".3f"), steady.len());
    let prof = a.flag("profile");
    let med0 = |v: &[f64]| if v.is_empty() { 0.0 } else { crate::stats::median(v) };
    let (s_busy, s_e2e) = (med0(&field(&r["steady"], "busy")), med0(&field(&r["steady"], "e2e")));
    if prof {
        println!("  steady: profiled call {} ms, GPU busy {} ms, GPU idle {} ms", fmt_f64(s_e2e, ".3f"), fmt_f64(s_busy, ".3f"),
                 fmt_f64(s_e2e - s_busy, ".3f"));
        // host side of the call: CPU kernels, GPU encode, sync waits (medians, ms; steady -> after each idle)
        let host = |v: &Value| -> String {
            ["cpu_kernels", "encode", "sync_wait"].iter()
                .map(|k| format!("{} {}", k, fmt_f64(med0(&field(v, k)), ".1f"))).collect::<Vec<_>>().join(", ")
        };
        println!("  host side, steady: {}", host(&r["steady"]));
        // CPU kernels: steady vs after the longest idle (medians per kernel, ms), the 8 largest increases
        let per = |v: &Value| -> std::collections::BTreeMap<String, f64> {
            let mut acc: std::collections::BTreeMap<String, Vec<f64>> = Default::default();
            for x in v.as_array().into_iter().flatten() {
                for (k, t) in x["cpu_by_kernel"].as_object().into_iter().flatten() {
                    acc.entry(k.clone()).or_default().push(t.as_f64().unwrap_or(0.0) * 1e3);
                }
            }
            acc.into_iter().map(|(k, v)| (k, crate::stats::median(&v))).collect()
        };
        if let Some(last) = idles.iter().cloned().reduce(f64::max) {
            let (st, af) = (per(&r["steady"]), per(&r["after_idle"][&crate::pyfmt::repr(last)]));
            let mut d: Vec<(String, f64, f64)> = af.iter().map(|(k, v)| (k.clone(), *st.get(k).unwrap_or(&0.0), *v)).collect();
            d.sort_by(|x, y| (y.2 - y.1).partial_cmp(&(x.2 - x.1)).unwrap());
            for (k, a0, a1) in d.iter().take(8) {
                println!("    cpu {k:44} {} -> {} ms", fmt_f64(*a0, "7.3f"), fmt_f64(*a1, "7.3f"));
            }
        }
        for i in &idles {
            let key = crate::pyfmt::repr(*i);
            println!("  host side, after {key} s: {}", host(&r["after_idle"][&key]));
        }
    }
    println!("  {:>8} {:>11} {:>11} {:>11} {:>10}{}", "idle s", "median ms", "max ms", "extra ms", "x steady",
             if prof { "    GPU busy ms   GPU idle ms" } else { "" });
    for i in &idles {
        let key = crate::pyfmt::repr(*i);
        let t = ms(&r["after_idle"][&key]);
        if t.is_empty() {
            continue;
        }
        let med = crate::stats::median(&t);
        let mx = t.iter().cloned().fold(f64::MIN, f64::max);
        let extra = if prof {
            let v = &r["after_idle"][&key];
            let (b, e) = (med0(&field(v, "busy")), med0(&field(v, "e2e")));
            format!(" {:>14} {:>13}", format!("{} ({})", fmt_f64(b, ".1f"), fmt_f64(b - s_busy, "+.1f")),
                    format!("{} ({})", fmt_f64(e - b, ".1f"), fmt_f64((e - b) - (s_e2e - s_busy), "+.1f")))
        } else {
            String::new()
        };
        println!("  {:>8} {:>11} {:>11} {:>11} {:>10}{extra}", key, fmt_f64(med, ".3f"), fmt_f64(mx, ".3f"),
                 fmt_f64(med - s_med, "+.3f"), fmt_f64(if s_med > 0.0 { med / s_med } else { 0.0 }, ".2f"));
    }
    Ok(())
}
