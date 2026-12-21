//! cli.py's cmd_metal / cmd_trace / cmd_counters / cmd_sample on metal.rs; the engine provides what needs lokinfer
//! (the default metallib, gpu_inspect, the workload loop, the iPhone drive thread).
use crate::argp::Args;
use crate::engine::Engine;
use crate::metal;
use crate::pyfmt::{dumps, fmt_f64, fmt_str, fmt_value, py_str, JsonStyle};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::BufRead;
use std::path::{Path, PathBuf};

type R = Result<(), String>;

fn me(e: metal::MetalError) -> String {
    e.to_string()
}

fn trunc(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

fn cell(v: Option<&Value>, spec: &str) -> String {
    match v {
        Some(x) if !x.is_null() => fmt_value(x, spec),
        _ => fmt_str("-", spec),
    }
}

pub fn dispatch(cmd: &str, a: &Args) -> R {
    match cmd {
        "metal" => cmd_metal(a),
        "trace" => cmd_trace(&TraceArgs::from(a)),
        "counters" => cmd_trace(&TraceArgs {
            model: format!("kcase:{}", a.s("case")), device: "mac-gpu".into(), case: None, inputs: None, udid: None,
            force: false, template: "gpu-counters".into(), time_limit: a.s("time_limit"),
        }),
        "sample" => cmd_sample(a),
        _ => Err(format!("unknown command {cmd}")),
    }
}

fn default_metallib(eng: &mut Option<Engine>) -> Result<PathBuf, String> {
    let e = engine(eng)?;
    Ok(PathBuf::from(e.call("default_metallib", json!({}))?["path"].as_str().unwrap_or("").to_string()))
}

fn engine(eng: &mut Option<Engine>) -> Result<&mut Engine, String> {
    if eng.is_none() {
        *eng = Some(Engine::start()?);
    }
    Ok(eng.as_mut().unwrap())
}

fn gpu_inspect(eng: &mut Engine, iphone: bool, udid: Option<&str>, fns: &[String], archive: Option<&Path>)
               -> Result<Value, String> {
    let r = eng.call("gpu_inspect", json!({"functions": fns, "archive": archive.map(|p| p.to_string_lossy().to_string()),
                                           "iphone": iphone, "udid": udid}))?;
    Ok(r.get("info").cloned().unwrap_or(Value::Null))
}

fn cmd_metal(a: &Args) -> R {
    let mut eng: Option<Engine> = None;
    let what = a.s("what");
    let fns_arg = a.list("functions");
    let lib = |eng: &mut Option<Engine>| -> Result<PathBuf, String> {
        match a.get("metallib") {
            Some(m) => Ok(PathBuf::from(m)),
            None => default_metallib(eng),
        }
    };
    let root = crate::paths::root();
    match what.as_str() {
        "list" => {
            for f in metal::list_functions(&lib(&mut eng)?).map_err(me)? {
                println!("{f}");
            }
        }
        "air" | "air-stats" => {
            let mods = metal::air_modules(&lib(&mut eng)?).map_err(me)?;
            let get = |n: &str| mods.iter().find(|m| m.0 == n).map(|m| m.1.clone());
            let names: Vec<String> = if fns_arg.is_empty() {
                let mut v: Vec<String> = mods.iter().map(|m| m.0.clone()).collect();
                v.sort();
                v
            } else {
                fns_arg.clone()
            };
            if what == "air" {
                for f in &names {
                    let Some(t) = get(f) else { return Err(format!("{f}: not in the metallib (prof-lokinfer metal list)")) };
                    println!("// ---- {f}\n{t}");
                }
                return Ok(());
            }
            let rows: Vec<Value> = names.iter().filter_map(|f| get(f).map(|t| {
                let mut m = serde_json::Map::new();
                m.insert("function".into(), json!(f));
                if let Value::Object(s) = metal::air_stats(&t) {
                    m.extend(s);
                }
                Value::Object(m)
            })).collect();
            if a.flag("json") {
                println!("{}", dumps(&Value::Array(rows), JsonStyle::Indent(1)));
                return Ok(());
            }
            let keys = ["instructions", "blocks", "loops", "load_device", "store_device", "load_threadgroup",
                        "store_threadgroup", "fma", "fmul", "fadd", "simdgroup_matrix", "simd_shuffle", "barrier", "math_call"];
            println!("{:34} {}", "function", keys.iter().map(|k| format!("{:>10}", trunc(k, 10))).collect::<Vec<_>>().join(" "));
            for r in &rows {
                let vals: Vec<String> = keys.iter().map(|k| fmt_value(r.get(*k).unwrap_or(&json!(0)), ">10")).collect();
                println!("{:34} {}", trunc(r["function"].as_str().unwrap_or(""), 34), vals.join(" "));
            }
        }
        "regs" => {
            if a.flag("iphone") {
                return Err("metal regs: Mac GPU only for now (Apple 9+ allocates registers dynamically; use --arch to \
                            compile for another target offline)".into());
            }
            let work = a.get("out").map(PathBuf::from).map(Ok).unwrap_or_else(|| metal::tempdir().map_err(me))?;
            std::fs::create_dir_all(&work).map_err(|e| e.to_string())?;
            let l = lib(&mut eng)?;
            let fns = if fns_arg.is_empty() { metal::list_functions(&l).map_err(me)? } else { fns_arg.clone() };
            let e = engine(&mut eng)?;
            let mut inspect = |f: &[String], arc: Option<&Path>| -> Result<Value, metal::MetalError> {
                gpu_inspect(e, false, None, f, arc).map_err(metal::MetalError::Other)
            };
            let rows = metal::native_regs(&fns, &l, &work, a.get("arch"), &mut inspect).map_err(me)?;
            if a.flag("json") {
                println!("{}", dumps(&Value::Array(rows), JsonStyle::Indent(1)));
                return Ok(());
            }
            println!("{:44} {:>4} {:>6} {:>6} {:>6} {:>7} {:>7}", "function", "GPRs", "halves", "spills", "instrs", "reg thr", "PSO thr");
            for r in &rows {
                let name = trunc(r["function"].as_str().unwrap_or(""), 44);
                if let Some(err) = r.get("error") {
                    println!("{name:44} error: {}", py_str(err));
                    continue;
                }
                println!("{name:44} {} {} {} {} {} {}", fmt_value(&r["gprs"], ">4"), fmt_value(&r["halves"], ">6"),
                         fmt_value(&r["spill_ops"], ">6"), fmt_value(&r["instructions"], ">6"),
                         fmt_value(&r["reg_max_threads"], ">7"), cell(r.get("pipeline_max_threads"), ">7"));
            }
            let arch = rows.first().map(|r| py_str(&r["arch"])).unwrap_or_else(|| "-".into());
            println!("arch {arch}; reg thr = max threads / threadgroup allowed by the register count (Apple 7 / 8 table); \
                      disassembly: {}", work.display());
        }
        "source" => {
            for f in &fns_arg {
                let loc = metal::find_source(&root, f).map_err(me)?;
                match &loc {
                    Some((p, l)) => println!("{f}: {}:{l}", p.display()),
                    None => println!("{f}: not found in kernels/gpu/*.metal"),
                }
                if let (Some((p, _)), true) = (&loc, a.flag("emit_air")) {
                    let dir = a.get("out").map(PathBuf::from).map(Ok).unwrap_or_else(|| metal::tempdir().map_err(me))?;
                    let out = dir.join(format!("{}.ll", p.file_stem().unwrap().to_string_lossy()));
                    metal::compile_air_text(&root, p, &out, if a.flag("iphone") { "iphoneos" } else { "macosx" }, "-O3")
                        .map_err(me)?;
                    println!("  textual AIR of {}: {}", p.file_name().unwrap().to_string_lossy(), out.display());
                }
            }
        }
        "stats" | "info" | "native" => {
            let iphone = a.flag("iphone");
            if iphone && crate::paths::phone_busy() && !a.flag("force") {
                return Err("bench_remote_models.py is using the iPhone right now; retry later (or --force)".into());
            }
            let udid = a.get("udid").map(str::to_string);
            let l = if what == "native" && fns_arg.is_empty() { Some(lib(&mut eng)?) } else { None };
            let e = engine(&mut eng)?;
            if what == "info" {
                let info = gpu_inspect(e, iphone, udid.as_deref(), &[], None)?;
                println!("{}", dumps(&info["device"], JsonStyle::Indent(1)));
            } else if what == "stats" {
                let info = gpu_inspect(e, iphone, udid.as_deref(), &fns_arg, None)?;
                if a.flag("json") {
                    println!("{}", dumps(&info, JsonStyle::Indent(1)));
                    return Ok(());
                }
                let d = &info["device"];
                let ws = d["recommended_max_working_set"].as_i64().unwrap_or(0) >> 20;
                println!("{} ({}): max threadgroup memory {} B, working set {ws} MiB", py_str(&d["name"]),
                         d.get("architecture").map(py_str).unwrap_or_else(|| "?".into()), py_str(&d["max_threadgroup_memory"]));
                println!("{:40} {:>9} {:>5} {:>8} {:>8}", "function", "maxThr/TG", "SIMD", "TG mem", "PSO ms");
                for f in info["functions"].as_array().into_iter().flatten() {
                    let name = trunc(f["name"].as_str().unwrap_or(""), 40);
                    if let Some(err) = f.get("error") {
                        println!("{name:40} error: {}", py_str(err));
                        continue;
                    }
                    println!("{name:40} {} {} {} {}", fmt_value(&f["max_total_threads_per_threadgroup"], ">9"),
                             fmt_value(&f["thread_execution_width"], ">5"), fmt_value(&f["static_threadgroup_memory"], ">8"),
                             fmt_value(&f["pipeline_create_ms"], ">8.2f"));
                }
            } else {
                let work = a.get("out").map(PathBuf::from).map(Ok).unwrap_or_else(|| metal::tempdir().map_err(me))?;
                std::fs::create_dir_all(&work).map_err(|e| e.to_string())?;
                let fns = match &l { Some(l) => metal::list_functions(l).map_err(me)?, None => fns_arg.clone() };
                let mut inspect = |f: &[String], arc: Option<&Path>| -> Result<Value, metal::MetalError> {
                    gpu_inspect(e, iphone, udid.as_deref(), f, arc).map_err(metal::MetalError::Other)
                };
                let rows = metal::native_sizes(&fns, &mut inspect, &work).map_err(me)?;
                if a.flag("json") {
                    println!("{}", dumps(&Value::Array(rows), JsonStyle::Indent(1)));
                    return Ok(());
                }
                println!("{:40} {:16} {:>11} {:>9} {:>8}", "function", "arch", "__compute B", "maxThr/TG", "TG mem");
                for r in &rows {
                    let nb = match r.get("native_compute_bytes") { Some(v) if !v.is_null() && v.as_f64() != Some(0.0) => v.clone(), _ => json!(0) };
                    println!("{:40} {} {} {} {}", trunc(r["function"].as_str().unwrap_or(""), 40), cell(r.get("arch"), "16"),
                             fmt_value(&nb, ">11"), cell(r.get("max_total_threads_per_threadgroup"), ">9"),
                             cell(r.get("static_threadgroup_memory"), ">8"));
                }
                println!("native binaries (no public disassembler): {}", work.display());
            }
        }
        _ => return Err(format!("unknown metal tool {what}")),
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------ trace / sample

pub struct TraceArgs {
    pub model: String,
    pub device: String,
    pub case: Option<String>,
    pub inputs: Option<String>,
    pub udid: Option<String>,
    pub force: bool,
    pub template: String,
    pub time_limit: String,
}

impl TraceArgs {
    fn from(a: &Args) -> TraceArgs {
        TraceArgs { model: a.s("model"), device: a.s("device"), case: a.get("case").map(str::to_string),
                    inputs: a.get("inputs").map(str::to_string), udid: a.get("udid").map(str::to_string),
                    force: a.flag("force"), template: a.s("template"), time_limit: a.s("time_limit") }
    }
}

fn trace_dir(model: &str, device: &str, what: &str) -> Result<PathBuf, String> {
    crate::paths::new_run_dir(what, model, device, "", Some(&crate::paths::runs_dir().join("traces"))).map_err(|e| e.to_string())
}

/// The `workload` loop process (python, so xctrace / sample see the model's own threads); returns once it is warm.
fn start_workload(model: &str, device: &str, case: Option<&str>, inputs: Option<&str>) -> Result<std::process::Child, String> {
    // ext:<engine>:<args> (2026-12-03): another engine's kernel in its own process, outside lokinfer, for the same
    // traces / counters as our own (user: external kernels for testing / investigation only, never inside lokinfer).
    // ext:mlx_sdpa:T:POS:QH:KVH:HD -> bench/external/mlx_sdpa_loop.py under $LOKINFER_MLX_PYTHON (a Python with mlx).
    let mut c = if let Some(rest) = model.strip_prefix("ext:mlx_sdpa:") {
        let py = std::env::var("LOKINFER_MLX_PYTHON")
            .map_err(|_| "ext:mlx_sdpa needs LOKINFER_MLX_PYTHON (a Python with the mlx package)".to_string())?;
        let mut c = std::process::Command::new(py);
        c.arg(crate::paths::root().join("bench/external/mlx_sdpa_loop.py"));
        c.args(rest.split(':'));
        c
    } else if let Some(rest) = model.strip_prefix("ext:mlx_matmul:") {
        // ext:mlx_matmul:M:N:K[:BITS] -> MLX's f16 A @ W^T, or its quantized_matmul (group 32) with BITS (bench/external/mlx_matmul_loop.py)
        let py = std::env::var("LOKINFER_MLX_PYTHON")
            .map_err(|_| "ext:mlx_matmul needs LOKINFER_MLX_PYTHON (a Python with the mlx package)".to_string())?;
        let mut c = std::process::Command::new(py);
        c.arg(crate::paths::root().join("bench/external/mlx_matmul_loop.py"));
        c.args(rest.split(':'));
        c
    } else if model.starts_with("ext:") {
        return Err(format!("unknown external target {model:?} (known: ext:mlx_sdpa:T:POS:QH:KVH:HD, ext:mlx_matmul:M:N:K[:BITS])"));
    } else {
        crate::engine::workload_command(model, device, case, inputs)
    };
    let mut p = c.stdout(std::process::Stdio::piped()).spawn().map_err(|e| format!("workload: {e}"))?;
    let mut lines = std::io::BufReader::new(p.stdout.take().unwrap()).lines();
    while let Some(Ok(line)) = lines.next() {
        if line.trim() == "ready" {
            // keep reading: the pipe stays open for anything the loop prints later (as the Python tool's Popen)
            std::thread::spawn(move || for _ in lines {});
            return Ok(p);
        }
    }
    let _ = p.kill();
    let _ = p.wait();
    Err("workload exited before warming up".into())
}

fn stop(mut p: std::process::Child) {
    let _ = p.kill();
    let _ = p.wait();
}

fn cmd_trace(a: &TraceArgs) -> R {
    crate::paths::check_phone(&a.device, a.force)?;
    let out = trace_dir(&a.model, &a.device, &format!("xctrace-{}", a.template))?;
    let trace = out.join(format!("{}.trace", a.template));
    let (r, process) = if let Some(rest) = a.model.strip_prefix("pid:") {
        // pid:<PID>[:<process name>] (MN5 L3.10, 2026-12-21): attach to a process that is already running (another
        // engine's worker mid-request, e.g. llama.cpp) for the same summary as our own traces; the name filters the
        // per-process tables (default: every process)
        let (pid, name) = rest.split_once(':').map(|(p, n)| (p.to_string(), Some(n))).unwrap_or((rest.to_string(), None));
        println!("[trace] xctrace {} for {} (attached to pid {}) ...", metal::template_label(&a.template), a.time_limit, pid);
        let r = metal::xctrace_record(&a.template, &trace, None, Some(&pid), None, &a.time_limit, &[]).map_err(me)?;
        (r, name.unwrap_or(""))
    } else if a.device.starts_with("mac") {
        println!("[trace] warming up {} on {} ...", a.model, a.device);
        let p = start_workload(&a.model, &a.device, a.case.as_deref(), a.inputs.as_deref())?;
        println!("[trace] xctrace {} for {} (pid {}) ...", metal::template_label(&a.template), a.time_limit, p.id());
        let pid = p.id().to_string();
        let r = metal::xctrace_record(&a.template, &trace, None, Some(&pid), None, &a.time_limit, &[]);
        stop(p);
        (r.map_err(me)?, "python")
    } else {
        let udid = a.udid.clone().or_else(|| crate::paths::local("iphone_udid"))
            .ok_or("iphone_udid is not set: add it to lokinfer.local.json or set $LOKINFER_IPHONE")?;
        let mut eng = Engine::start()?;
        let d = eng.call("trace_drive_start", json!({"model": a.model, "device": a.device, "case": a.case,
                                                     "inputs": a.inputs, "udid": udid}))?;
        let rec = (|| -> Result<metal::Completed, String> {
            println!("[trace] xctrace {} on the iPhone for {} ...", metal::template_label(&a.template), a.time_limit);
            let pid = metal::device_pid(&udid, "LokiHost.app/LokiHost").map_err(me)?
                .map(|p| p.to_string()).unwrap_or_else(|| "LokiHost".into());
            let mut r = metal::xctrace_record(&a.template, &trace, None, Some(&pid), Some(&udid), &a.time_limit, &[]).map_err(me)?;
            if r.returncode != 0 && !trace.exists() && format!("{}{}", r.stdout, r.stderr).contains("Cannot find process") {
                println!("[trace] xctrace can't attach to that pid on the device; recording all processes instead");
                r = metal::xctrace_record(&a.template, &trace, None, None, Some(&udid), &a.time_limit, &[]).map_err(me)?;
            }
            Ok(r)
        })();
        let stopped = eng.call("trace_drive_stop", json!({"drive": d["drive"]}));
        let r = rec?;
        stopped?;
        (r, "LokiHost")
    };
    std::fs::write(out.join("xctrace.log"), format!("{}\n{}", r.stdout, r.stderr)).map_err(|e| e.to_string())?;
    if !trace.exists() {
        let s = r.stderr.trim();
        let tail: String = s.chars().rev().take(800).collect::<Vec<_>>().into_iter().rev().collect();
        return Err(format!("xctrace produced no trace (exit {}): {tail}", r.returncode));
    }
    let s = metal::summarize_trace(&trace, &out, if process.is_empty() { None } else { Some(process) }).map_err(me)?;
    println!("{}", metal::format_trace_summary(&s));
    println!("-> {}\n   (open {} in Instruments yourself if you want the GUI; this tool never launches it)", out.display(),
             trace.file_name().unwrap().to_string_lossy());
    Ok(())
}

fn cmd_sample(a: &Args) -> R {
    let device = a.s("device");
    if !device.starts_with("mac") {
        return Err("sample(1) is Mac-only; on the iPhone use `prof-lokinfer trace MODEL --device iphone-cpu --template time`".into());
    }
    let out = trace_dir(&a.s("model"), &device, "sample")?;
    let p = start_workload(&a.s("model"), &device, a.get("case"), a.get("inputs"))?;
    let text = metal::sample_pid(p.id() as i64, a.i("seconds"), &out.join("sample.txt"));
    stop(p);
    let text = text.map_err(me)?;
    println!("top of stack (samples):");
    for (sym, n) in metal::sample_top_of_stack(&text, 30) {
        println!("  {n:7}  {sym}");
    }
    println!("-> {}", out.join("sample.txt").display());
    Ok(())
}

// ------------------------------------------------------------------------------------------ lines (D9)

pub fn lines_parser(prog: &str) -> crate::argp::Parser {
    let mut p = crate::argp::Parser::new(&format!("{prog} lines"), "native GPU code per source line of kernels (metal-tt \
                                         + DWARF line table + applegpu disassembly): instructions, device loads, waits, \
                                         spill ops per line");
    p.pos("functions", "Metal function names (prof-lokinfer metal list)").many = true;
    p.opt(&["--arch"], None, "native target (default: this Mac's GPU, e.g. applegpu_g14s; e.g. applegpu_g17p for an iPhone)");
    p.opt(&["--metallib"], None, "metallib to read (default: the Python package's)");
    p.int(&["--top"], 25, "lines to show per function (most instructions first)");
    p.opt(&["--mode"], Some("lines"), "lines (per source line, most instructions first) or layout (address-ordered runs)")
        .choices = Some(vec!["lines", "layout"]);
    p.opt(&["--out"], None, "work directory (native binaries, disassembly)");
    p
}

pub fn cmd_lines(a: &Args) -> R {
    let fns = a.list("functions");
    if fns.is_empty() {
        return Err("lines: name at least one function (prof-lokinfer metal list)".into());
    }
    let mut eng: Option<Engine> = None;
    let lib = match a.get("metallib") { Some(m) => PathBuf::from(m), None => default_metallib(&mut eng)? };
    let work = a.get("out").map(PathBuf::from).map(Ok).unwrap_or_else(|| metal::tempdir().map_err(me))?;
    std::fs::create_dir_all(&work).map_err(|e| e.to_string())?;
    let e = engine(&mut eng)?;
    let mut inspect = |f: &[String], arc: Option<&Path>| -> Result<Value, metal::MetalError> {
        gpu_inspect(e, false, None, f, arc).map_err(metal::MetalError::Other)
    };
    // an iPhone GPU target (applegpu_g1Np / g1Ng with an iOS chip) needs metal-tt's ios platform; try macos first
    let mut rows = metal::native_regs_on(&fns, &lib, &work, a.get("arch"), &mut inspect, "macos").map_err(me)?;
    if rows.iter().any(|r| r.get("error").is_some()) && a.get("arch").is_some() {
        let ios = metal::native_regs_on(&fns, &lib, &work, a.get("arch"), &mut inspect, "ios").map_err(me)?;
        if ios.iter().filter(|r| r.get("error").is_none()).count() > rows.iter().filter(|r| r.get("error").is_none()).count() {
            rows = ios;
        }
    }
    let root = crate::paths::root();
    for r in &rows {
        let f = r["function"].as_str().unwrap_or("");
        if let Some(err) = r.get("error") {
            println!("{f}: error: {}", py_str(err));
            continue;
        }
        let bin = std::fs::read(work.join(format!("{f}.bin"))).map_err(|e| format!("{f}.bin: {e}"))?;
        let dis = std::fs::read_to_string(work.join(format!("{f}.dis"))).map_err(|e| format!("{f}.dis: {e}"))?;
        let Some(g) = crate::lines::read_gpu_binary(&bin) else {
            println!("{f}: no DWARF line table in the native binary (build the metallib with -gline-tables-only: \
                      LOKI_METAL_DEBUG_INFO=ON)");
            continue;
        };
        let spans = crate::lines::line_spans(&g)?;
        let mut ins = crate::lines::parse_disassembly(&dis, &g);
        let text = g.sections.get("__text").map(|t| t.len() as u64).unwrap_or(0);
        let decoded: u64 = ins.iter().map(|i| i.size).sum();
        if text > 0 && decoded * 2 < text {
            // applegpu does not decode this ISA (e.g. the A20 / M5 generation): bytes per line from the DWARF spans
            println!("{f}: applegpu decodes only {decoded} of {text} code bytes for {}: counts below are code BYTES per \
                      line (DWARF spans), not instructions", py_str(&r["arch"]));
            ins = spans.iter().flat_map(|sp| (sp.0..sp.1).step_by(2).map(|a| crate::lines::Instr { addr: a, size: 2, op: String::new() }))
                .collect();
        }
        let stats = crate::lines::attribute(&ins, &spans);
        let bytes_mode = text > 0 && decoded * 2 < text;
        let stats: BTreeMap<(String, u64), crate::lines::LineStat> = if bytes_mode {
            stats.into_iter().map(|(k, mut v)| { v.instrs = v.bytes; (k, v) }).collect()
        } else {
            stats
        };
        let total: u64 = stats.values().map(|s| s.instrs).sum();
        println!("{f} ({}, {} {}, {} source lines; line 0 = compiler-generated):", py_str(&r["arch"]), total,
                 if bytes_mode { "code bytes" } else { "instructions" }, stats.len());
        let short = |file: &str| -> String {
            let p = Path::new(file);
            p.strip_prefix(&root).map(|x| x.display().to_string()).unwrap_or_else(|_| {
                p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default()
            })
        };
        if a.s("mode") == "layout" {
            // address-ordered runs of one file:line (a loop shows its header at the start and at the back edge)
            let mut prev: Option<(String, u64)> = None;
            let mut run = (0u64, 0u64);
            let flush = |p: &Option<(String, u64)>, run: (u64, u64)| {
                if let Some((file, line)) = p {
                    println!("  {:>6x} {:>4} instr  {}:{}  {}", run.0, run.1, short(file), line,
                             crate::lines::source_line(&root, file, *line));
                }
            };
            for ins in &ins {
                let i = spans.partition_point(|s| s.0 <= ins.addr);
                let key = if i > 0 && ins.addr < spans[i - 1].1 { (spans[i - 1].2.clone(), spans[i - 1].3) } else { (String::new(), 0) };
                if prev.as_ref() != Some(&key) {
                    flush(&prev, run);
                    prev = Some(key);
                    run = (ins.addr, 0);
                }
                run.1 += 1;
            }
            flush(&prev, run);
            continue;
        }
        let mut v: Vec<(&(String, u64), &crate::lines::LineStat)> = stats.iter().collect();
        v.sort_by(|x, y| y.1.instrs.cmp(&x.1.instrs).then(x.1.first_addr.cmp(&y.1.first_addr)));
        println!("  {:>6} {:>5} {:>5} {:>5} {:>6}  {:28} source", if bytes_mode { "bytes" } else { "instr" }, "%", "ld", "wait",
                 "spill", "file:line");
        for ((file, line), s) in v.iter().take(a.i("top").max(0) as usize) {
            let loc = if file.is_empty() { "(no line)".to_string() } else { format!("{}:{line}", short(file)) };
            println!("  {:>6} {:>5} {:>5} {:>5} {:>6}  {:28} {}", s.instrs, fmt_f64(100.0 * s.instrs as f64 / total.max(1) as f64, ".1f"),
                     s.device_loads, s.waits, s.spills, loc, crate::lines::source_line(&root, file, *line));
        }
    }
    Ok(())
}
