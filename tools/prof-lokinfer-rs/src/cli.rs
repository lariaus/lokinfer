//! cli.py: prof-lokinfer <command> (the same commands, flags and defaults as prof-lokinfer), `torch` (prof-torch)
//! and `viewer` (mlogs-viewer).
use crate::argp::{kv, Args, Parser};
use crate::engine::Engine;
use crate::pyfmt::{dumps, fmt_f64, fmt_value, py_str, JsonStyle};
use crate::tune::config::Config;
use crate::tune::search::Runner;
use serde_json::{json, Map, Value};
use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;

pub const DEVICE_CHOICES: [&str; 4] = ["mac-cpu", "mac-gpu", "iphone-cpu", "iphone-gpu"];

pub type CmdResult = Result<(), String>;

fn open_url(url: &str) {
    let _ = std::process::Command::new("open").arg(url).status();
}

fn model_args(p: &mut Parser, devices: &'static str) {
    p.pos("model", "kokoro, mnist, resnet18, mobilenet_v2, dcgan_g, dcgan_d, gpt2, or a .lkm path");
    let h: &'static str = Box::leak(format!("{devices} (run: also 'all' or a,b)").into_boxed_str());
    p.opt(&["--device", "-d"], Some("mac-cpu"), h);
    p.opt(&["--case", "-c"], None, "input case (default: the model's dashboard case)");
    p.opt(&["--inputs"], None, ".npz with the arguments of a .lkm model");
    p.opt(&["--udid"], None, "iPhone UDID (default $LOKINFER_IPHONE or the test phone)");
    p.flag(&["--force"], "use the phone even if a bench is running");
}

const COMMANDS: &[(&str, &str)] = &[
    ("run", "profile a model: per-kernel table, GPU timestamps, IR per pass, memory, report"),
    ("overhead", "runtime overhead at full speed (command-buffer GPU times; no per-kernel timestamps): GPU start latency, busy, gaps, tail; --ab alternates runtime-setting variants"),
    ("tune", "autotune runtime / kernel settings: the cartesian product of --grid values as alternating variants in one process (overhead protocol), ranked by e2e"),
    ("autotune", "autotune settings on a workload (docs/autotuning.md): strategies explicit / grid / local / random under a time budget, or a per-shape --sweep -> rule"),
    ("counters", "per-kernel GPU counters (ncu-like): one op of the kernel bench's case list repeated in a loop under the Metal GPU Counters instrument (Mac GPU)"),
    ("ls", "list profile runs"),
    ("compare", "compare two runs (ids or paths): e2e, categories, kernels"),
    ("report", "(re)generate a run's report.html"),
    ("trace", "record an Instruments trace with xctrace (Mac process or LokiHost on the iPhone)"),
    ("sample", "CPU call-stack sampling of a Mac run with sample(1)"),
    ("metal", "shader / pipeline tools: list, air, air-stats, source, stats, native, regs, info"),
    ("torch", "same as prof-torch (PyTorch reference profile): prof-lokinfer torch MODEL ..."),
    ("devices", "check which devices can be profiled"),
    ("viewer", "same as mlogs-viewer (the profile web viewer): prof-lokinfer viewer ..."),
    ("peaks", "measured DRAM read bandwidth of the Mac / iPhone GPU (probe kernels, GPU timestamps)"),
    ("access-pattern", "row-wise vs tiled weight-read order bandwidth on the Mac / iPhone GPU"),
    ("idle-gap", "a model's first-call latency after 0.05-5 s of idle (GPU ramp-down, driver pools)"),
    ("lines", "a kernel's native GPU instructions per source line (DWARF + applegpu)"),
    ("power", "run any command (a benchmark of any framework) under powermetrics: its GPU clock / power (Mac)"),
];

fn top_usage(prog: &str) -> String {
    let names: Vec<&str> = COMMANDS.iter().map(|c| c.0).collect();
    format!("usage: {prog} [-h] {{{}}} ...", names.join(","))
}

fn top_help(prog: &str) -> String {
    let mut h = format!("{}\n\nProfile lokinfer models on Mac CPU/GPU and iPhone CPU/GPU (docs/profiling.md, \
                         docs/prof-lokinfer.md).\n\npositional arguments:\n", top_usage(prog));
    for (n, d) in COMMANDS {
        h += &format!("    {n:20} {d}\n");
    }
    h + "\noptions:\n  -h, --help            show this help message and exit\n"
}

fn sub(prog: &str, cmd: &str) -> Parser {
    let d = COMMANDS.iter().find(|c| c.0 == cmd).map(|c| c.1).unwrap_or("");
    Parser::new(&format!("{prog} {cmd}"), d)
}

/// Entry point: argv without the program name. Returns the process exit code.
pub fn main(argv: Vec<String>) -> i32 {
    let prog = "prof-lokinfer";
    let Some(cmd) = argv.first().cloned() else {
        eprintln!("{}\n{prog}: error: the following arguments are required: cmd", top_usage(prog));
        return 2;
    };
    if cmd == "-h" || cmd == "--help" {
        print!("{}", top_help(prog));
        return 0;
    }
    let rest = &argv[1..];
    let res = match cmd.as_str() {
        "torch" => prof_torch(rest),
        "viewer" => viewer_main(rest),
        "_analysis" => hidden_analysis(),
        "peaks" => crate::probes::cmd_peaks(&crate::probes::parser(prog, "peaks").parse(rest)),
        "lines" => crate::commands_metal::cmd_lines(&crate::commands_metal::lines_parser(prog).parse(rest)),
        "power" => match crate::power::cmd_power(rest) {
            Ok(code) => return code,
            Err(e) => Err(e),
        },
        "idle-gap" => crate::probes::cmd_idle_gap(&crate::probes::idle_gap_parser(prog).parse(rest)),
        "access-pattern" => crate::probes::cmd_access_pattern(&crate::probes::parser(prog, "access-pattern").parse(rest)),
        "run" | "overhead" | "tune" | "autotune" | "counters" | "ls" | "compare" | "report" | "trace" | "sample"
        | "metal" | "devices" => {
            let p = parser_for(prog, &cmd);
            let a = p.parse(rest);
            dispatch(&cmd, &a)
        }
        _ => {
            let names: Vec<String> = COMMANDS.iter().map(|c| format!("'{}'", c.0)).collect();
            eprintln!("{}\n{prog}: error: argument cmd: invalid choice: '{cmd}' (choose from {})", top_usage(prog),
                      names.join(", "));
            return 2;
        }
    };
    match res {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("{e}");
            1
        }
    }
}

pub fn parser_for(prog: &str, cmd: &str) -> Parser {
    let mut p = sub(prog, cmd);
    let devs = "mac-cpu, mac-gpu, iphone-cpu, iphone-gpu";
    match cmd {
        "run" => {
            model_args(&mut p, devs);
            p.int(&["--iters"], 10, "profiled calls (after the timed ones; the kernel tables use the quiet ones, within 5 %% of the fastest)");
            p.int(&["--runs"], 10, "min timed calls for the e2e number");
            p.float(&["--min-time"], 2.0, "min seconds of timed calls");
            p.flag(&["--serialize"], "commit + wait after each GPU kernel (no overlap)");
            p.flag(&["--dispatch-times"], "also a GPU timestamp after every dispatch: per-dispatch times in the Metal dispatches table (kernels with several dispatches, e.g. audio_cnn; Mac)");
            p.flag(&["--no-ir"], "skip the IR-per-pass dump");
            p.flag(&["--open"], "open the report in mlogs-viewer");
            p.flag(&["--power"], "GPU / CPU frequency and power (powermetrics) during the timed calls (Mac)");
        }
        "overhead" => {
            model_args(&mut p, devs);
            p.int(&["--calls"], 50, "calls per round and variant");
            p.int(&["--rounds"], 4, "rounds (variants alternate within each)");
            p.append(&["--set"], "k=v runtime setting for every variant (repeatable)");
            p.append(&["--ab"], "a variant: k=v[,k=v] (repeatable; A = no change)");
            p.flag(&["--power"], "GPU / CPU frequency and power (powermetrics) per variant (Mac)");
        }
        "tune" => {
            model_args(&mut p, devs);
            p.append(&["--grid"], "key=v1,v2,... (repeatable; values of one setting)");
            p.append(&["--set"], "k=v for every variant (repeatable)");
            p.int(&["--calls"], 20, "calls per round and variant");
            p.int(&["--rounds"], 4, "");
            p.flag(&["--power"], "GPU / CPU frequency and power (powermetrics) per variant (Mac)");
        }
        "autotune" => {
            p.pos("workload", "model:<target> (whole model; --shape case=...) or an op workload (qwen3asr_w12_layer; --shape rows=N)");
            p.opt(&["--device", "-d"], Some("mac-gpu"), "mac-gpu, iphone-gpu, ...");
            p.append(&["--shape"], "k=v shape parameters of the workload (repeatable)");
            p.opt(&["--strategy"], Some("explicit"), "").choices = Some(vec!["explicit", "grid", "local", "random"]);
            p.append(&["--space"], "setting=v1,v2,... (repeatable; grid / local / random)");
            p.opt(&["--base"], None, "k=v,k2=v2: the starting / reference config (--sweep: settings fixed for every candidate)");
            p.append(&["--config"], "k=v,k2=v2: one explicit candidate (repeatable)");
            p.int(&["--random"], 24, "random: configs to sample");
            p.opt(&["--sweep"], None, "var=v1,v2,...: the explicit --choices of --setting at each shape value -> a rule");
            p.opt(&["--setting"], None, "--sweep: the setting the rule is for");
            p.opt(&["--case-template"], None, "--sweep on a model:<target>: the case per value, e.g. 'decode C={C}'");
            p.opt(&["--choices"], None, "--sweep: comma-separated choices");
            p.float(&["--budget-min"], 10.0, "wall-time budget in minutes (the plan shrinks)");
            p.int(&["--rounds"], 6, "");
            p.int(&["--calls"], 10, "");
            p.opt(&["--apply"], None, "write the result into models/MODEL/runtime_options.json").metavar = Some("MODEL");
            p.flag(&["--power"], "GPU / CPU frequency and power (powermetrics) per measured config (Mac)");
        }
        "counters" => {
            p.pos("case", "a case name of bench/kernels/bench_f16_fused_gpu.py, e.g. 'gemm qkv M=401 [2048x4096]'");
            p.opt(&["--time-limit"], Some("2s"), "recording length (xctrace syntax)");
        }
        "compare" => {
            p.pos("a", "");
            p.pos("b", "");
            p.int(&["--top"], 30, "");
            p.flag(&["--open"], "open the side-by-side view in mlogs-viewer");
        }
        "report" => {
            p.pos("run", "");
        }
        "trace" => {
            model_args(&mut p, devs);
            p.opt(&["--template", "-t"], Some("metal"), "metal (Metal System Trace), gpu-counters, time (Time Profiler), cpu-counters, system, or a template name");
            p.opt(&["--time-limit"], Some("10s"), "recording length (xctrace syntax: 10s, 1m)");
        }
        "sample" => {
            model_args(&mut p, "mac-cpu, mac-gpu");
            p.int(&["--seconds"], 5, "");
        }
        "metal" => {
            p.pos("what", "").choices = Some(vec!["list", "air", "air-stats", "source", "stats", "native", "regs", "info"]);
            p.opt(&["--arch"], None, "regs: native target (default: this Mac's GPU, e.g. applegpu_g14s)");
            p.pos("functions", "").many = true;
            p.opt(&["--metallib"], None, "metallib to read (default: the Python package's)");
            p.flag(&["--iphone"], "stats / native / info from the iPhone (remote executor)");
            p.opt(&["--udid"], None, "");
            p.flag(&["--json"], "");
            p.flag(&["--emit-air"], "source: also recompile the file to textual AIR (metal -S)");
            p.opt(&["--out"], None, "output directory (native binaries, AIR)");
            p.flag(&["--force"], "");
        }
        "devices" => {
            p.opt(&["--udid"], None, "");
        }
        _ => {}
    }
    p
}

fn dispatch(cmd: &str, a: &Args) -> CmdResult {
    match cmd {
        "run" => cmd_run(a),
        "ls" => cmd_ls(a),
        "compare" => cmd_compare(&a.s("a"), &a.s("b"), a.i("top"), a.flag("open")),
        "report" => cmd_report(a),
        "overhead" => cmd_overhead(a),
        "tune" => cmd_tune(a),
        "autotune" => cmd_autotune(a),
        "devices" => cmd_devices(a),
        "metal" | "trace" | "sample" | "counters" => crate::commands_metal::dispatch(cmd, a),
        _ => Err(format!("unknown command {cmd}")),
    }
}

fn opt_s(a: &Args, k: &str) -> Option<String> {
    a.get(k).map(str::to_string)
}

// ------------------------------------------------------------------------------------------------------- run

fn cmd_run(a: &Args) -> CmdResult {
    let d = a.s("device");
    let devices: Vec<String> = if d == "all" { DEVICE_CHOICES.iter().map(|s| s.to_string()).collect() }
                               else { d.split(',').map(str::to_string).collect() };
    let o = crate::collect::RunOpts {
        iters: a.i("iters"), runs: a.i("runs"), min_time: a.f("min_time"), warm_time: 1.0, serialize: a.flag("serialize"),
        udid: opt_s(a, "udid"), inputs: opt_s(a, "inputs"), with_ir: !a.flag("no_ir"), report: true,
        dispatch_times: a.flag("dispatch_times"), out_base: None, windows: Default::default(),
    };
    let sampler = start_power(a.flag("power"), devices.iter().any(|d| d.starts_with("mac")))?;
    let mut eng = Engine::start()?;
    let mut dirs: Vec<PathBuf> = Vec::new();
    // cmd_run: a busy phone aborts; a user-level error of one device (Python's SystemExit) skips it when several
    // devices were asked for; anything else aborts.
    for dev in &devices {
        crate::paths::check_phone(dev, a.flag("force"))?;
        match crate::collect::profile_lokinfer(&mut eng, &a.s("model"), dev, a.get("case"), &o) {
            Ok(dir) => dirs.push(dir),
            Err(e) if devices.len() > 1 && eng.last_error_exit => println!("  {dev}: skipped ({e})"),
            Err(e) => return Err(e),
        }
    }
    if let Some(s) = sampler {
        let samples = s.stop();
        let mut labelled: Vec<(String, Vec<(f64, f64)>)> = Vec::new();
        for (l, t0, t1) in o.windows.borrow().iter().filter(|w| w.0.starts_with("mac")) {
            labelled.push((l.split(' ').next().unwrap_or("").to_string(), vec![(*t0, *t1)]));
        }
        crate::power::print_block(&samples, &labelled, POWER_MS);
    }
    if a.flag("open") && !dirs.is_empty() {
        crate::viewer::ensure_server(dirs[0].parent().unwrap(), crate::viewer::DEFAULT_PORT)?;
        let url = crate::viewer::url_for(crate::viewer::DEFAULT_PORT, Some(&dirs.last().unwrap().file_name().unwrap().to_string_lossy()), None);
        println!("{url}");
        open_url(&url);
    }
    Ok(())
}

// ------------------------------------------------------------------------------------- ls / compare / report

fn cmd_ls(_a: &Args) -> CmdResult {
    for r in crate::viewer::list_runs(&crate::paths::runs_dir()) {
        let e2e = if r["e2e_ms"].is_null() { "-".to_string() } else { fmt_value(&r["e2e_ms"], ".3f") };
        let s = |k: &str| if r[k].is_null() { String::new() } else { py_str(&r[k]) };
        println!("{}  {} {} {} {} {} ms  {}", crate::pyfmt::fmt_str(&s("created"), "19"),
                 crate::pyfmt::fmt_str(&s("kind"), "8"), crate::pyfmt::fmt_str(&s("model"), "12"),
                 crate::pyfmt::fmt_str(&s("case"), "14"), crate::pyfmt::fmt_str(&s("device"), "11"),
                 crate::pyfmt::fmt_str(&e2e, ">10"), s("id"));
    }
    Ok(())
}

fn load_run(r: &str) -> Result<Value, String> {
    let mut p = PathBuf::from(r);
    if !p.exists() {
        p = crate::paths::runs_dir().join(r);
    }
    if p.is_dir() {
        p = p.join("run.json");
    }
    let t = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    serde_json::from_str(&t).map_err(|e| format!("{}: {e}", p.display()))
}

fn truthy_num(v: &Value) -> bool {
    v.as_f64().map(|x| x != 0.0).unwrap_or(false)
}

pub fn cmd_compare(ra_ref: &str, rb_ref: &str, top: i64, open: bool) -> CmdResult {
    let (ra, rb) = (load_run(ra_ref)?, load_run(rb_ref)?);
    let c = crate::analysis::compare_runs(&ra, &rb);
    println!("A: {}\nB: {}", py_str(&c["a"]), py_str(&c["b"]));
    let e = &c["e2e"];
    println!("e2e: A {} ms, B {} ms, B/A {}x\n", fmt_value(&e["a_ms"], ".3f"), fmt_value(&e["b_ms"], ".3f"),
             fmt_value(&e["ratio"], ".3f"));
    println!("{:16} {:>10} {:>10} {:>8}", "category", "A ms", "B ms", "B/A");
    for r in c["categories"].as_array().into_iter().flatten() {
        let ratio = if truthy_num(&r["ratio"]) { format!("{}x", fmt_value(&r["ratio"], ".2f")) } else { "-".into() };
        println!("{} {} {} {:>8}", crate::pyfmt::fmt_str(&py_str(&r["category"]), "16"), fmt_value(&r["a_ms"], "10.3f"),
                 fmt_value(&r["b_ms"], "10.3f"), ratio);
    }
    println!("\nkernels in both: {}", py_str(&c["kernels_matched"]));
    let rows = c["kernels"].as_array().cloned().unwrap_or_default();
    let n = if top >= 0 { (top as usize).min(rows.len()) } else { rows.len().saturating_sub((-top) as usize) };
    for r in &rows[..n] {
        let f = |x: &Value| if x.is_null() { format!("{:>10}", "-") } else { fmt_value(x, "10.3f") };
        let ratio = if truthy_num(&r["ratio"]) { format!("{}x", fmt_value(&r["ratio"], ".2f")) } else { "-".into() };
        println!("{} {} {:>8}  {}", f(&r["a_ms"]), f(&r["b_ms"]), ratio, py_str(&r["name"]));
    }
    if open {
        let port = crate::viewer::DEFAULT_PORT;
        crate::viewer::ensure_server(&crate::paths::runs_dir(), port)?;
        let url = crate::viewer::url_for(port, None, Some((ra["id"].as_str().unwrap_or(""), rb["id"].as_str().unwrap_or(""))));
        println!("{url}");
        open_url(&url);
    }
    Ok(())
}

fn cmd_report(a: &Args) -> CmdResult {
    let r = a.s("run");
    let d = if Path::new(&r).is_dir() { PathBuf::from(&r) } else { crate::paths::runs_dir().join(&r) };
    println!("{}", crate::report::write_report(&d)?.display());
    Ok(())
}

// ------------------------------------------------------------------------------------ overhead / tune

fn pairs_to_value(p: &[(String, String)]) -> Value {
    Value::Object(p.iter().map(|(k, v)| (k.clone(), json!(v))).collect())
}

/// overhead.run_overhead: the engine measures, this summarizes and prints. Returns the `out` dict.
pub fn run_overhead(eng: &mut Engine, model: &str, device: &str, case: Option<&str>, calls: i64, rounds: i64, base: &Value,
                    variants: &[Value], udid: Option<&str>, inputs: Option<&str>) -> Result<Value, String> {
    // inputs: a .lkm target's --inputs .npz (2026-12-11: was not forwarded, so .lkm overhead / tune always failed)
    let r = eng.call("overhead", json!({"model": model, "device": device, "case": case, "calls": calls, "rounds": rounds,
                                        "base": base, "variants": variants, "warm_time": 1.0, "udid": udid,
                                        "inputs": inputs}))?;
    let mut vars = Map::new();
    let names: Vec<String> = r["names"].as_array().into_iter().flatten().map(py_str).collect();
    for (i, n) in names.iter().enumerate() {
        let rows: Vec<crate::overhead::Row> = r["results"][n].as_array().into_iter().flatten()
            .filter_map(|x| x.as_object().cloned()).collect();
        let s = crate::overhead::summarize(&rows);
        vars.insert(n.clone(), crate::overhead::variant_entry(&r["configs"][i], &s));
        println!("{}", crate::overhead::variant_line(n, &s));
    }
    Ok(json!({"model": r["model"], "case": r["case"], "device": r["device"], "calls": calls, "rounds": rounds,
              "variants": vars, "_windows": r.get("windows").cloned().unwrap_or(Value::Null)}))
}

fn cmd_overhead(a: &Args) -> CmdResult {
    let case = a.get("case");
    println!("[prof-lokinfer] overhead {} case={} on {}: {} rounds x {} calls per variant", a.s("model"),
             case.unwrap_or("(default)"), a.s("device"), a.i("rounds"), a.i("calls"));
    crate::paths::check_phone(&a.s("device"), a.flag("force"))?;
    let base = pairs_to_value(&kv(&a.list("set")));
    let variants: Vec<Value> = a.list("ab").iter().map(|v| pairs_to_value(&kv(std::slice::from_ref(v)))).collect();
    let sampler = start_power(a.flag("power"), a.s("device").starts_with("mac"))?;
    let mut eng = Engine::start()?;
    let out = run_overhead(&mut eng, &a.s("model"), &a.s("device"), case, a.i("calls"), a.i("rounds"), &base, &variants,
                           a.get("udid"), a.get("inputs"))?;
    finish_power(sampler, &out);
    Ok(())
}

fn cmd_tune(a: &Args) -> CmdResult {
    let (axes, combos) = crate::overhead::tune_grid(&a.list("grid"));
    if combos.is_empty() {
        return Err("tune: a --grid setting has no values (key=v1,v2,...)".into());
    }
    let case = a.get("case");
    println!("[prof-lokinfer] tune {} case={} on {}: {} variants x {} rounds x {} calls (A = the first combination)",
             a.s("model"), case.unwrap_or("(default)"), a.s("device"), combos.len(), a.i("rounds"), a.i("calls"));
    crate::paths::check_phone(&a.s("device"), a.flag("force"))?;
    let mut base = match pairs_to_value(&kv(&a.list("set"))) { Value::Object(m) => m, _ => Map::new() };
    for (k, v) in &combos[0] {
        base.insert(k.clone(), v.clone());
    }
    let variants: Vec<Value> = combos[1..].iter().map(|m| Value::Object(m.clone())).collect();
    let sampler = start_power(a.flag("power"), a.s("device").starts_with("mac"))?;
    let mut eng = Engine::start()?;
    let out = run_overhead(&mut eng, &a.s("model"), &a.s("device"), case, a.i("calls"), a.i("rounds"),
                           &Value::Object(base), &variants, a.get("udid"), a.get("inputs"))?;
    for l in crate::overhead::tune_ranking(&out, &axes)? {
        println!("{l}");
    }
    finish_power(sampler, &out);
    Ok(())
}

// --------------------------------------------------------------------------------------------- autotune

/// The tuner's device runner on the engine (tune.runners.MacRunner / RemoteRunner in the engine process).
pub struct EngineRunner {
    eng: Rc<RefCell<Engine>>,
    id: u64,
    closed: bool,
    /// handle -> its config (py repr) and the windows of its timed calls (--power)
    pub windows: Rc<RefCell<Vec<(u64, String, f64, f64)>>>,
    configs: std::collections::HashMap<u64, String>,
}

impl EngineRunner {
    pub fn open(eng: Rc<RefCell<Engine>>, workload: &str, device: &str, shape: &Value) -> Result<EngineRunner, String> {
        let r = eng.borrow_mut().call("tune_open", json!({"workload": workload, "device": device, "shape": shape}))?;
        Ok(EngineRunner { eng, id: r["runner"].as_u64().unwrap_or(0), closed: false, windows: Default::default(),
                          configs: Default::default() })
    }
    /// The Runner trait has no error path: an engine error ends the process, after freeing the runner's models /
    /// tensors (Python's tune() closes the runner in `finally`).
    fn call(&mut self, cmd: &str, mut args: Value) -> Map<String, Value> {
        args["runner"] = json!(self.id);
        let r = self.eng.borrow_mut().call(cmd, args);
        match r {
            Ok(m) => m,
            Err(e) => {
                if !self.closed && cmd != "tune_close" {
                    self.closed = true;
                    let _ = self.eng.borrow_mut().call("tune_close", json!({"runner": self.id}));
                }
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
    }
}

impl Runner for EngineRunner {
    type Handle = u64;
    fn prepare(&mut self, config: &Config) -> u64 {
        let h = self.call("tune_prepare", json!({"config": config.to_value()}))["handle"].as_u64().unwrap_or(0);
        self.configs.insert(h, config.py_repr());
        h
    }
    fn time(&mut self, h: &u64, calls: usize) -> Vec<f64> {
        let t0 = crate::power::now();
        let r: Vec<f64> = self.call("tune_time", json!({"handle": h, "calls": calls}))["seconds"].as_array().into_iter()
            .flatten().filter_map(Value::as_f64).collect();
        let c = self.configs.get(h).cloned().unwrap_or_default();
        self.windows.borrow_mut().push((*h, c, t0, crate::power::now()));
        r
    }
    fn warm(&mut self, h: &u64, secs: f64) {
        self.call("tune_warm", json!({"handle": h, "seconds": secs}));
    }
    fn close(&mut self) {
        if !self.closed {
            self.closed = true;
            self.call("tune_close", json!({}));
        }
    }
}

fn config_of(p: &[(String, String)]) -> Config {
    Config::from_pairs(p.iter().cloned())
}

fn autotune_kv(items: &[String]) -> Vec<(String, String)> {
    kv(&items.iter().map(|s| s.split(',').filter(|p| !p.trim().is_empty()).collect::<Vec<_>>().join(",")).collect::<Vec<_>>())
}

fn cmd_autotune(a: &Args) -> CmdResult {
    use crate::tune::{self, space::Space, store};
    let root = crate::paths::root();
    let shape = config_of(&autotune_kv(&a.list("shape")));
    let base = config_of(&autotune_kv(&a.get("base").map(|b| vec![b.to_string()]).unwrap_or_default()));
    let configs: Vec<Config> = a.list("config").iter().map(|c| config_of(&autotune_kv(std::slice::from_ref(c)))).collect();
    let space = Space::parse(&a.list("space"))?;
    let budget = a.f("budget_min") * 60.0;
    let strategy = a.s("strategy");
    let (workload, device) = (a.s("workload"), a.s("device"));
    println!("[prof-lokinfer] autotune {workload} on {device}: strategy {}, budget {} min",
             if a.get("sweep").is_some() { "sweep".to_string() } else { strategy.clone() }, fmt_f64(a.f("budget_min"), "g"));
    let eng = Rc::new(RefCell::new(Engine::start()?));
    let mut log = |l: &str| println!("{l}");
    if let Some(sw) = a.get("sweep") {
        let (var, vs) = sw.split_once('=').unwrap_or((sw, ""));
        let (Some(setting), Some(choices)) = (a.get("setting"), a.get("choices")) else {
            return Err("--sweep needs --setting and --choices".into());
        };
        let choices: Vec<&str> = choices.split(',').filter(|c| !c.is_empty()).collect();
        let values: Vec<String> = vs.split(',').filter(|v| !v.is_empty()).map(str::to_string).collect();
        let mut sp = tune::SweepParams::new(setting, &choices);
        sp.budget_s = budget;
        sp.rounds = a.i("rounds") as usize;
        sp.calls = a.i("calls") as usize;
        sp.case_template = opt_s(a, "case_template");
        sp.shape = Some(shape.clone());
        sp.fixed = Some(base.clone());
        let e2 = eng.clone();
        let (w2, d2) = (workload.clone(), device.clone());
        let rule = tune::sweep(&root, move |sh: &Config| EngineRunner::open(e2.clone(), &w2, &d2, &sh.to_value()),
                               &workload, &device, var, &values, &sp, &mut log)?;
        let mut entry = Map::new();
        entry.insert("workload".into(), json!(workload));
        entry.insert("sweep".into(), json!(sw));
        entry.insert("setting".into(), json!(setting));
        entry.insert("rule".into(), json!(rule));
        store::record(&root, &device, &entry).map_err(|e| e.to_string())?;
        if let Some(m) = a.get("apply") {
            let p = store::apply_setting(&root, m, &device, setting, &rule, &format!("prof-lokinfer autotune --sweep {sw}"))?;
            println!("  wrote {setting} = {} to {}", crate::pyfmt::py_repr_str(&rule), p.display());
        }
        return Ok(());
    }
    let sampler = start_power(a.flag("power"), device.starts_with("mac"))?;
    let mut runner = EngineRunner::open(eng.clone(), &workload, &device, &shape.to_value())?;
    let wins = runner.windows.clone();
    let mut tp = tune::TuneParams::default();
    tp.shape = Some(shape);
    tp.strategy = strategy.clone();
    tp.space = space;
    tp.base = base;
    tp.configs = configs;
    tp.budget_s = budget;
    tp.rounds = a.i("rounds") as usize;
    tp.calls = a.i("calls") as usize;
    tp.n_random = a.i("random") as usize;
    let res = tune::tune(&root, &mut runner, &workload, &device, &tp, &mut log)?;
    if let Some(s) = sampler {
        let samples = s.stop();
        let mut by: Vec<(String, Vec<(f64, f64)>)> = Vec::new();
        for (_, c, t0, t1) in wins.borrow().iter() {
            match by.iter_mut().find(|x| &x.0 == c) {
                Some(e) => e.1.push((*t0, *t1)),
                None => by.push((c.clone(), vec![(*t0, *t1)])),
            }
        }
        let labelled: Vec<(String, Vec<(f64, f64)>)> = by.iter().enumerate().map(|(i, (_, w))| (format!("#{}", i + 1), w.clone())).collect();
        crate::power::print_block(&samples, &labelled, POWER_MS);
        for (i, (c, _)) in by.iter().enumerate() {
            println!("  #{} = {c}", i + 1);
        }
    }
    println!("  best as a runtime_options.json entry: {}", dumps(&res[0].config.to_value(), JsonStyle::Default));
    if let Some(m) = a.get("apply") {
        for (k, v) in res[0].config.iter() {
            store::apply_setting(&root, m, &device, k, v, &format!("prof-lokinfer autotune ({strategy})"))?;
        }
        println!("  wrote {} to models/{m}/runtime_options.json [{device}]", res[0].config.py_repr());
    }
    Ok(())
}

// ----------------------------------------------------------------------------------------------- devices

fn cmd_devices(a: &Args) -> CmdResult {
    let busy = crate::paths::phone_busy();
    let udid = opt_s(a, "udid").or_else(|| crate::paths::local("iphone_udid"));
    let mut eng = Engine::start()?;
    let r = eng.call("devices", json!({"udid": udid, "skip_phone": busy}))?;
    match r.get("mac_gpu") {
        Some(g) => println!("mac-gpu: {} ({}) ok", py_str(&g["name"]), py_str(&g["architecture"])),
        None => println!("mac-gpu: unavailable ({})", py_str(&r["mac_gpu_error"])),
    }
    println!("mac-cpu: ok");
    if busy {
        println!("iphone: busy (bench_remote_models.py is running)");
        return Ok(());
    }
    if let Some(e) = r.get("udid_error") {
        return Err(py_str(e));
    }
    let host = py_str(&r["iphone_host"]);
    match r.get("iphone_info") {
        Some(info) => {
            println!("iphone: {host} {}", dumps(info, JsonStyle::Default));
            println!("  profiling: {}", if r["iphone_profile"].as_bool() == Some(true) { "yes" }
                     else { "NO (redeploy LokiHost: scripts/ios_deploy.sh)" });
        }
        None => println!("iphone: unreachable at {host} ({}); start it with scripts/ios_deploy.sh", py_str(&r["iphone_error"])),
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------- prof-torch

fn prof_torch(argv: &[String]) -> CmdResult {
    let mut p = Parser::new("prof-lokinfer torch", "Profile the PyTorch reference of a lokinfer model (same inputs) \
                             into the prof-lokinfer run format.");
    p.pos("model", "a prof-lokinfer target with a PyTorch reference");
    p.opt(&["--device", "-d"], Some("cpu"), "").choices = Some(vec!["cpu", "mps"]);
    p.opt(&["--case", "-c"], None, "");
    p.int(&["--iters"], 3, "per-op profiled calls");
    p.int(&["--runs"], 10, "");
    p.float(&["--min-time"], 2.0, "");
    p.flag(&["--open"], "");
    p.opt(&["--compare"], None, "after profiling, print a comparison with this lokinfer run id");
    let a = p.parse(argv);
    let mut eng = Engine::start()?;
    let d = crate::collect::profile_torch(&mut eng, &a.s("model"), &a.s("device"), a.get("case"), a.i("iters"),
                                          a.i("runs"), a.f("min_time"))?;
    if let Some(c) = a.get("compare") {
        return cmd_compare(c, &d.to_string_lossy(), 30, a.flag("open"));
    }
    if a.flag("open") {
        let port = crate::viewer::DEFAULT_PORT;
        crate::viewer::ensure_server(d.parent().unwrap(), port)?;
        let url = crate::viewer::url_for(port, Some(&d.file_name().unwrap().to_string_lossy()), None);
        println!("{url}");
        open_url(&url);
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------ mlogs-viewer

fn viewer_main(argv: &[String]) -> CmdResult {
    let mut p = Parser::new("prof-lokinfer viewer", "mlogs-viewer: a localhost web viewer for profile runs \
                             (prof-lokinfer, prof-torch).");
    let port_default = std::env::var("MLOGS_PORT").unwrap_or_else(|_| crate::viewer::DEFAULT_PORT.to_string());
    let pd: &'static str = Box::leak(port_default.into_boxed_str());
    p.opt(&["--port"], Some(pd), "").ty = 'i';
    p.opt(&["--dir"], None, "profile runs directory (default: $LOKINFER_PROF_DIR or <repo>/prof-runs)");
    p.flag(&["--no-open"], "do not open the browser");
    p.flag(&["--foreground"], "serve in this process (blocks)");
    p.flag(&["--stop"], "stop the background server");
    p.opt(&["--run"], None, "open this run's report");
    let c = p.opt(&["--compare"], None, "open the side-by-side view of two runs");
    c.nargs = 2;
    c.metavar = Some("A B");
    let a = p.parse(argv);
    let port: u16 = a.get("port").and_then(|x| x.trim().parse().ok())
        .ok_or_else(|| format!("mlogs-viewer: invalid port {:?} (0-65535)", a.s("port")))?;
    let base = a.get("dir").map(PathBuf::from).unwrap_or_else(crate::paths::runs_dir);
    if a.flag("stop") {
        crate::viewer::stop(port);
        return Ok(());
    }
    if a.flag("foreground") {
        return crate::viewer::serve(&base, port);
    }
    crate::viewer::ensure_server(&base, port)?;
    let cmp = a.list("compare");
    let url = crate::viewer::url_for(port, a.get("run"), if cmp.len() == 2 { Some((&cmp[0], &cmp[1])) } else { None });
    println!("{url}");
    if !a.flag("no_open") {
        open_url(&url);
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------ parity entry point

/// `prof-lokinfer _analysis` (hidden): one JSON request on stdin {"fn": build_run | build_torch_run | compare_runs |
/// notes_for | summary_lines, ...}; prints the result as json.dumps(indent=1) (tests/tools/test_prof_parity.py).
fn hidden_analysis() -> CmdResult {
    use std::io::Read;
    let mut s = String::new();
    std::io::stdin().read_to_string(&mut s).map_err(|e| e.to_string())?;
    let r: Value = serde_json::from_str(&s).map_err(|e| e.to_string())?;
    let f64s = |v: &Value| -> Vec<f64> { v.as_array().into_iter().flatten().filter_map(Value::as_f64).collect() };
    let meta = r["meta"].as_object().cloned().unwrap_or_default();
    let out = match r["fn"].as_str().unwrap_or("") {
        "build_run" => {
            let passes: Option<Vec<crate::analysis::IrPass>> = r.get("ir_passes").and_then(Value::as_array).map(|ps| {
                ps.iter().map(|p| crate::analysis::IrPass { name: py_str(&p["name"]), file: p["file"].as_str().map(str::to_string),
                                                            text: p["text"].as_str().unwrap_or("").to_string() }).collect()
            });
            let scratch = r["scratch"].as_object().map(|m| m.iter().map(|(k, v)| (k.clone(), v.as_i64().unwrap_or(0))).collect())
                .unwrap_or_default();
            crate::analysis::build_run(&r["raw"], &meta, &f64s(&r["e2e_ms"]), passes.as_deref(), &scratch, &crate::paths::root())?
        }
        "build_torch_run" => crate::analysis::build_torch_run(r["events"].as_array().map(|v| v.as_slice()).unwrap_or(&[]), &meta,
                                                               &f64s(&r["e2e_ms"]), r["ncalls"].as_u64().unwrap_or(1) as usize),
        "compare_runs" => crate::analysis::compare_runs(&r["a"], &r["b"]),
        "notes_for" => json!(crate::collect::notes_for(&r["run"])),
        "summary_lines" => json!(crate::collect::summary_lines(&r["run"], Path::new(r["run_dir"].as_str().unwrap_or("")))),
        f => return Err(format!("_analysis: unknown fn {f}")),
    };
    println!("{}", dumps(&out, JsonStyle::Indent(1)));
    Ok(())
}

// ----------------------------------------------------------------------------------------------- --power

const POWER_MS: u32 = 100;

fn start_power(on: bool, mac: bool) -> Result<Option<crate::power::Sampler>, String> {
    if !on {
        return Ok(None);
    }
    if !mac {
        println!("  --power: Mac devices only (powermetrics); ignored");
        return Ok(None);
    }
    crate::power::Sampler::start(POWER_MS).map(Some)
}

/// The --power block of overhead / tune: samples attributed to each variant's measured rounds.
fn finish_power(sampler: Option<crate::power::Sampler>, out: &Value) {
    let Some(s) = sampler else { return };
    let samples = s.stop();
    let mut by: Vec<(String, Vec<(f64, f64)>)> = Vec::new();
    for w in out["_windows"].as_array().into_iter().flatten() {
        let n = py_str(&w[0]);
        let iv = (w[1].as_f64().unwrap_or(0.0), w[2].as_f64().unwrap_or(0.0));
        match by.iter_mut().find(|x| x.0 == n) {
            Some(e) => e.1.push(iv),
            None => by.push((n, vec![iv])),
        }
    }
    crate::power::print_block(&samples, &by, POWER_MS);
}
