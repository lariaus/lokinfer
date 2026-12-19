//! metal.py: the Apple-side tooling of prof-lokinfer (docs/profiling.md "Tool map"):
//!
//!   shader code   metal-objdump on the metallib -> AIR (LLVM IR) per function       (the "PTX" level)
//!                 MTLBinaryArchive -> native GPU binary per GPU architecture        (the "SASS" level: size;
//!                 metal-tt + dougallj/applegpu -> AGX disassembly, registers, spills (`metal regs`))
//!   traces        xcrun xctrace: Metal System Trace, Metal GPU Counters, Time Profiler, CPU Counters (Mac + iPhone)
//!   CPU sampling  /usr/bin/sample (Mac)
//!
//! Everything shells out to Xcode's CLI tools (xcrun); nothing opens a GUI. The pipeline-state inspection
//! (`_C.gpu_inspect` / the phone's `gpu_inspect`) comes from the Python engine: functions that need it take it as a
//! closure (`inspect(functions, archive)` -> the inspect JSON).
//!
//! Python semantics kept: dict insertion order (Counter keys in first-occurrence order, `most_common` = count
//! descending with ties in insertion order), `str.splitlines` / `str.strip` / `\s` whitespace sets, ElementTree's
//! tag / text / attribute rules (namespaced names never match plain ones; comments are skipped in `.text`), `int()` /
//! `float()` parsing, `sum()` of floats (Neumaier, CPython >= 3.12), `max(a, b)` with NaN, and the exceptions that
//! propagate vs the ones caught (`MetalError::Command` = Python's RuntimeError from `sh`).
use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::hash::{BuildHasher, Hash};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::LazyLock;

use regex::Regex;
use roxmltree::{Document, Node, ParsingOptions};
use serde_json::{Map, Value};

use crate::pyfmt::{dumps, float_value, fmt_value, py_repr_str, py_str, JsonStyle};

// ------------------------------------------------------------------------------------------------------- errors

/// A Python exception of metal.py. `Command` is the RuntimeError raised by `sh` (the one `summarize_trace` catches);
/// `Other` is any other exception (OSError, ParseError, ValueError, IndexError, KeyError, ...), which propagates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MetalError {
    Command(String),
    Other(String),
}

impl fmt::Display for MetalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MetalError::Command(m) | MetalError::Other(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for MetalError {}

pub type Result<T> = std::result::Result<T, MetalError>;

fn other(msg: impl Into<String>) -> MetalError {
    MetalError::Other(msg.into())
}

/// `str(OSError)` as Python prints it: `[Errno 2] No such file or directory: 'name'`.
fn os_error(e: &std::io::Error, name: &str) -> MetalError {
    match e.raw_os_error() {
        Some(code) => {
            let full = std::io::Error::from_raw_os_error(code).to_string();
            let desc = full.split(" (os error").next().unwrap_or(&full).to_string();
            other(format!("[Errno {code}] {desc}: {}", py_repr_str(name)))
        }
        None => other(format!("{e}: {}", py_repr_str(name))),
    }
}

// ------------------------------------------------------------------------------------------ Python string helpers

/// `str.isspace()`: Unicode White_Space plus the separators U+001C..U+001F.
fn py_isspace(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// `str.strip()`.
fn py_strip(s: &str) -> &str {
    s.trim_matches(py_isspace)
}

/// `str.split()` (no argument).
fn py_split(s: &str) -> Vec<&str> {
    s.split(py_isspace).filter(|p| !p.is_empty()).collect()
}

/// `str.splitlines()`: \n, \r, \r\n, \v, \f, \x1c, \x1d, \x1e, \x85,  ,  ; no empty last line.
fn py_splitlines(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut it = s.char_indices().peekable();
    while let Some((i, c)) = it.next() {
        let is_break = matches!(
            c,
            '\n' | '\r' | '\u{0b}' | '\u{0c}' | '\u{1c}' | '\u{1d}' | '\u{1e}' | '\u{85}' | '\u{2028}' | '\u{2029}'
        );
        if !is_break {
            continue;
        }
        out.push(&s[start..i]);
        let mut end = i + c.len_utf8();
        if c == '\r' {
            if let Some(&(j, '\n')) = it.peek() {
                it.next();
                end = j + 1;
            }
        }
        start = end;
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out
}

/// The last `n` characters of `s` (Python `s[-n:]`).
fn tail_chars(s: &str, n: usize) -> &str {
    let count = s.chars().count();
    if count <= n {
        return s;
    }
    let skip = count - n;
    let idx = s.char_indices().nth(skip).map(|(i, _)| i).unwrap_or(s.len());
    &s[idx..]
}

/// Removes the underscores Python's `int()` / `float()` accept (single, between two digits); None when misplaced.
fn strip_underscores(s: &str) -> Option<String> {
    if !s.contains('_') {
        return Some(s.to_string());
    }
    let cs: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    for (i, &c) in cs.iter().enumerate() {
        if c == '_' {
            let prev = i.checked_sub(1).map(|j| cs[j]);
            let next = cs.get(i + 1).copied();
            if !(prev.is_some_and(|p| p.is_ascii_digit()) && next.is_some_and(|n| n.is_ascii_digit())) {
                return None;
            }
        } else {
            out.push(c);
        }
    }
    Some(out)
}

/// Python `int(text)` for a base-10 string (ints beyond i64 are reported as a ValueError here).
fn py_int(text: &str) -> Result<i64> {
    let err = || other(format!("invalid literal for int() with base 10: {}", py_repr_str(text)));
    let s = py_strip(text);
    let (neg, body) = match s.as_bytes().first() {
        Some(b'-') => (true, &s[1..]),
        Some(b'+') => (false, &s[1..]),
        _ => (false, s),
    };
    if body.is_empty() || body.starts_with('_') {
        return Err(err());
    }
    let digits = strip_underscores(body).ok_or_else(err)?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err(err());
    }
    let v: i64 = digits.parse().map_err(|_| err())?;
    Ok(if neg { -v } else { v })
}

/// Python `float(text)`.
fn py_float(text: &str) -> Result<f64> {
    let err = || other(format!("could not convert string to float: {}", py_repr_str(text)));
    let s = py_strip(text);
    let t = strip_underscores(s).ok_or_else(err)?;
    if t.is_empty() || t.contains(|c: char| c.is_whitespace()) {
        return Err(err());
    }
    t.parse::<f64>().map_err(|_| err())
}

/// Builtin `max(a, b)` on floats: `b` replaces `a` only when `b > a` (NaN never wins, and a NaN `a` stays).
fn py_max(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

/// Builtin `sum()` of floats (CPython >= 3.12: Neumaier compensated summation).
fn py_sum_floats(xs: impl IntoIterator<Item = f64>) -> f64 {
    let (mut hi, mut lo) = (0.0f64, 0.0f64);
    for x in xs {
        let t = hi + x;
        if hi.abs() >= x.abs() {
            lo += (hi - t) + x;
        } else {
            lo += (x - t) + hi;
        }
        hi = t;
    }
    if lo != 0.0 && lo.is_finite() {
        hi + lo
    } else {
        hi
    }
}

/// Python truthiness of a JSON value.
fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().map(|x| x != 0.0).unwrap_or(true),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

fn nonempty(s: Option<&str>) -> Option<&str> {
    s.filter(|x| !x.is_empty())
}

/// A regex with Python's `\s` / `\S` (str patterns also count U+001C..U+001F as whitespace).
fn py_re(pat: &str) -> Regex {
    let p = pat.replace(r"\S", "\u{0}").replace(r"\s", r"[\s\x1C-\x1F]").replace('\u{0}', r"[^\s\x1C-\x1F]");
    Regex::new(&p).expect("valid regex")
}

/// A JSON object from (key, value) pairs, in order.
fn obj<const N: usize>(items: [(&str, Value); N]) -> Value {
    let mut m = Map::new();
    for (k, v) in items {
        m.insert(k.to_string(), v);
    }
    Value::Object(m)
}

fn opt_str(s: Option<&str>) -> Value {
    s.map(|x| Value::String(x.to_string())).unwrap_or(Value::Null)
}

/// `collections.Counter` / an insertion-ordered dict of accumulators.
struct Ordered<K, V> {
    keys: Vec<K>,
    vals: Vec<V>,
    index: HashMap<K, usize>,
}

impl<K: Eq + Hash + Clone, V> Ordered<K, V> {
    fn new() -> Self {
        Ordered { keys: Vec::new(), vals: Vec::new(), index: HashMap::new() }
    }

    fn entry(&mut self, k: K, init: impl FnOnce() -> V) -> &mut V {
        let i = match self.index.get(&k) {
            Some(&i) => i,
            None => {
                self.keys.push(k.clone());
                self.vals.push(init());
                self.index.insert(k, self.keys.len() - 1);
                self.keys.len() - 1
            }
        };
        &mut self.vals[i]
    }

    fn items(&self) -> impl Iterator<Item = (&K, &V)> {
        self.keys.iter().zip(self.vals.iter())
    }
}

impl<K: Eq + Hash + Clone> Ordered<K, i64> {
    fn add(&mut self, k: K, n: i64) {
        *self.entry(k, || 0) += n;
    }

    /// `Counter.most_common(n)`: count descending, ties in insertion order.
    fn most_common(&self, n: usize) -> Vec<(K, i64)> {
        let mut v: Vec<(K, i64)> = self.items().map(|(k, c)| (k.clone(), *c)).collect();
        v.sort_by_key(|x| std::cmp::Reverse(x.1));
        v.truncate(n);
        v
    }
}

// --------------------------------------------------------------------------------------------------------- sh

/// `subprocess.CompletedProcess` (text mode).
#[derive(Debug, Clone)]
pub struct Completed {
    pub returncode: i32,
    pub stdout: String,
    pub stderr: String,
}

fn run(cmd: &[String], cwd: Option<&Path>) -> Result<Completed> {
    let (prog, args) = cmd.split_first().ok_or_else(|| other("empty command"))?;
    let mut c = Command::new(prog);
    c.args(args).stdin(Stdio::inherit());
    if let Some(d) = cwd {
        c.current_dir(d);
    }
    let out = c.output().map_err(|e| os_error(&e, prog))?;
    let returncode = match out.status.code() {
        Some(code) => code,
        None => {
            use std::os::unix::process::ExitStatusExt;
            -out.status.signal().unwrap_or(0)
        }
    };
    Ok(Completed {
        returncode,
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    })
}

/// Runs a command and captures its output; with `check`, a non-zero exit is a `MetalError::Command` carrying the last
/// 2000 characters of the stripped stderr (`"<cmd> failed (<code>): <stderr>"`).
pub fn sh<S: AsRef<str>>(cmd: &[S], check: bool, cwd: Option<&Path>) -> Result<Completed> {
    let cmd: Vec<String> = cmd.iter().map(|s| s.as_ref().to_string()).collect();
    let p = run(&cmd, cwd)?;
    if check && p.returncode != 0 {
        return Err(MetalError::Command(format!(
            "{} failed ({}): {}",
            cmd.join(" "),
            p.returncode,
            tail_chars(py_strip(&p.stderr), 2000)
        )));
    }
    Ok(p)
}

fn ps(p: &Path) -> String {
    p.to_string_lossy().into_owned()
}

// --------------------------------------------------------------------------------------------- metallib / AIR

/// Function names of a metallib (`xcrun metal-nm`), sorted.
pub fn list_functions(metallib: &Path) -> Result<Vec<String>> {
    let out = sh(&["xcrun".to_string(), "metal-nm".into(), ps(metallib)], true, None)?.stdout;
    let mut names: Vec<String> = py_splitlines(&out)
        .into_iter()
        .filter(|ln| ln.contains(" T "))
        .filter_map(|ln| py_split(ln).last().map(|s| s.to_string()))
        .collect();
    names.sort();
    names.dedup();
    Ok(names)
}

static FN_HDR: LazyLock<Regex> = LazyLock::new(|| py_re(r"^0x[0-9a-f]+ -- (\S+):\s*$"));

/// `metal-objdump -d lib.metallib` output -> [(function, its AIR module text)] in dict order.
pub fn split_air_dump(dump: &str) -> Vec<(String, String)> {
    let mut out: Ordered<String, Vec<&str>> = Ordered::new();
    let mut cur: Option<String> = None;
    for line in py_splitlines(dump) {
        if let Some(m) = FN_HDR.captures(line) {
            let name = m[1].to_string();
            *out.entry(name.clone(), Vec::new) = Vec::new();
            cur = Some(name);
        } else if let Some(c) = &cur {
            out.entry(c.clone(), Vec::new).push(line);
        }
    }
    out.items().map(|(k, v)| (k.clone(), format!("{}\n", py_strip(&v.join("\n"))))).collect()
}

/// AIR text per function of a metallib (`xcrun metal-objdump -d`).
pub fn air_modules(metallib: &Path) -> Result<Vec<(String, String)>> {
    Ok(split_air_dump(&sh(&["xcrun".to_string(), "metal-objdump".into(), "-d".into(), ps(metallib)], true, None)?.stdout))
}

fn addrspace(d: &str) -> &'static str {
    match d {
        "1" => "device",
        "2" => "constant",
        "3" => "threadgroup",
        "0" => "thread",
        _ => "other",
    }
}

static AIR_BLOCK: LazyLock<Regex> = LazyLock::new(|| py_re(r"^\d+:"));
static AIR_LDST: LazyLock<Regex> = LazyLock::new(|| py_re(r"=\s*(load|store)\b|^(store)\b"));
static AIR_SPACE: LazyLock<Regex> = LazyLock::new(|| py_re(r"addrspace\((\d)\)\*"));
static AIR_OPS: LazyLock<Vec<(&'static str, Regex)>> = LazyLock::new(|| {
    [
        ("fma", r"@llvm\.fma|@air\.fma"),
        ("fmul", r"\bfmul\b"),
        ("fadd", r"\bfadd\b|\bfsub\b"),
        ("simdgroup_matrix", r"simdgroup_matrix"),
        ("simd_shuffle", r"simd_shuffle|simd_sum|simd_max"),
        ("barrier", r"air\.wg\.barrier|threadgroup_barrier|air\.mem\.barrier"),
        ("math_call", r"@air\.(fast_)?(exp|log|sin|cos|tanh|sqrt|rsqrt|pow)"),
        ("call", r"\bcall\b"),
    ]
    .into_iter()
    .map(|(k, p)| (k, py_re(p)))
    .collect()
});
static AIR_BR: LazyLock<Regex> = LazyLock::new(|| py_re(r"\bbr\b.*label"));
static AIR_FILE: LazyLock<Regex> = LazyLock::new(|| py_re(r#"!DIFile\(filename: "([^"]+\.metal)""#));

/// Static instruction mix of one function's AIR: instruction count, loads / stores per address space, FP ops,
/// simdgroup-matrix ops, barriers, loops (back edges), source file. Keys in first-occurrence order, "source" last.
pub fn air_stats(text: &str) -> Value {
    const SKIP: [&str; 9] = [";", "!", "declare", "attributes", "target", "source_filename", "define", "}", "%struct"];
    let mut c: Ordered<String, i64> = Ordered::new();
    for line in py_splitlines(text) {
        let s = py_strip(line);
        if s.is_empty() || SKIP.iter().any(|p| s.starts_with(p)) {
            continue;
        }
        if AIR_BLOCK.is_match(s) {
            c.add("blocks".into(), 1);
            continue;
        }
        c.add("instructions".into(), 1);
        if let Some(m) = AIR_LDST.captures(s) {
            let op = m.get(1).or_else(|| m.get(2)).map(|g| g.as_str()).unwrap_or("");
            if !op.is_empty() {
                let space = AIR_SPACE.captures(s).map(|sp| addrspace(&sp[1])).unwrap_or("thread");
                c.add(format!("{op}_{space}"), 1);
            }
        }
        for (k, pat) in AIR_OPS.iter() {
            if pat.is_match(s) {
                c.add((*k).into(), 1);
            }
        }
        if AIR_BR.is_match(s) && s.contains("!llvm.loop") {
            c.add("loops".into(), 1);
        }
    }
    let mut out = Map::new();
    for (k, v) in c.items() {
        out.insert(k.clone(), Value::from(*v));
    }
    let src = AIR_FILE.captures(text).map(|m| Value::String(m[1].to_string())).unwrap_or(Value::Null);
    out.insert("source".into(), src);
    Value::Object(out)
}

fn metal_files(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = match fs::read_dir(dir) {
        Ok(rd) => rd
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.ends_with(".metal")))
            .collect(),
        Err(_) => Vec::new(),
    };
    v.sort();
    v
}

/// The .metal file + line (1-based) declaring `function` (plain `kernel void name(` or `[[host_name("name")]]`),
/// searched in `<root>/kernels/gpu/*.metal` then `<root>/bench/kernels/*.metal`, exact patterns first, then the bare
/// name (macro-generated kernels: `LK_BINARY_F32(add_f32, ...)`).
pub fn find_source(root: &Path, function: &str) -> Result<Option<(PathBuf, usize)>> {
    let esc = regex::escape(function);
    let exact = vec![
        py_re(&format!(r"\bkernel\s+void\s+{esc}\s*\(")),
        py_re(&format!(r#"host_name\("{esc}"\)"#)),
    ];
    let loose = vec![py_re(&format!(r"\b{esc}\b"))];
    let mut files = metal_files(&root.join("kernels").join("gpu"));
    files.extend(metal_files(&root.join("bench").join("kernels")));
    for pats in [&exact, &loose] {
        for f in &files {
            let text = fs::read_to_string(f).map_err(|e| os_error(&e, &ps(f)))?;
            for (i, line) in py_splitlines(&text).into_iter().enumerate() {
                if pats.iter().any(|p| p.is_match(line)) {
                    return Ok(Some((f.clone(), i + 1)));
                }
            }
        }
    }
    Ok(None)
}

/// Recompiles one .metal to textual AIR (`metal -S`), with the build's flags (cmake/LokiMetal.cmake).
pub fn compile_air_text(root: &Path, source: &Path, out: &Path, sdk: &str, opt: &str) -> Result<PathBuf> {
    let minver = if sdk == "iphoneos" { "-mios-version-min=27.0" } else { "-mmacosx-version-min=27.0" };
    let cmd = [
        "xcrun".to_string(),
        "-sdk".into(),
        sdk.into(),
        "metal".into(),
        "-std=metal4.1".into(),
        minver.into(),
        opt.into(),
        "-S".into(),
        ps(source),
        "-o".into(),
        ps(out),
    ];
    sh(&cmd, true, None)?;
    Ok(out.to_path_buf())
}

// ----------------------------------------------------------------------------------------- pipelines / native

static LIPO_ARCH: LazyLock<Regex> = LazyLock::new(|| py_re(r"(applegpu_\w+|air64\w*)"));
static OBJDUMP_SEC: LazyLock<Regex> = LazyLock::new(|| py_re(r"^\s*\d+\s+(\S+)\s+([0-9a-f]+)\s"));

/// Native GPU slices of a binary archive: {arch: {"sections": {name: bytes}, "file": path}}. The air64 slice is the
/// AIR fallback; applegpu_* slices hold machine code (__compute).
pub fn archive_slices(archive: &Path) -> Result<Map<String, Value>> {
    let info = sh(&["xcrun".to_string(), "metal-lipo".into(), "-info".into(), ps(archive)], false, None)?.stdout;
    let mut archs: Vec<&str> = Vec::new();
    for m in LIPO_ARCH.find_iter(&info) {
        if !archs.contains(&m.as_str()) {
            archs.push(m.as_str());
        }
    }
    let stem = archive.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let mut out = Map::new();
    for arch in archs {
        if !arch.starts_with("applegpu") {
            continue;
        }
        let thin = archive.with_file_name(format!("{stem}.{arch}"));
        sh(
            &["xcrun".to_string(), "metal-lipo".into(), "-thin".into(), arch.into(), ps(archive), "-output".into(), ps(&thin)],
            true,
            None,
        )?;
        let hdr = sh(&["xcrun".to_string(), "metal-objdump".into(), "-h".into(), ps(&thin)], false, None)?.stdout;
        let mut secs = Map::new();
        for ln in py_splitlines(&hdr) {
            if let Some(m) = OBJDUMP_SEC.captures(ln) {
                let n = u64::from_str_radix(&m[2], 16).map_err(|e| other(e.to_string()))?;
                secs.insert(m[1].to_string(), Value::from(n));
            }
        }
        out.insert(arch.to_string(), obj([("sections", Value::Object(secs)), ("file", Value::String(ps(&thin)))]));
    }
    Ok(out)
}

/// The GPU-inspect call (`_C.gpu_inspect` locally, `dev.gpu_inspect` on the phone, both through the Python engine):
/// `(functions, archive to write or None)` -> `{"device": {...}, "functions": [{"name", ...pipeline stats}]}`.
pub type Inspect<'a> = dyn FnMut(&[String], Option<&Path>) -> Result<Value> + 'a;

/// Per function: native code size (__compute bytes) on the inspected device's GPU, plus its pipeline stats.
pub fn native_sizes(functions: &[String], inspect: &mut Inspect, workdir: &Path) -> Result<Vec<Value>> {
    let mut rows = Vec::new();
    for f in functions {
        let arc = workdir.join(format!("{f}.binarchive"));
        let info = inspect(std::slice::from_ref(f), Some(&arc))?;
        let first = match info.get("functions") {
            Some(Value::Array(a)) if !a.is_empty() => a[0].clone(),
            _ => Value::Object(Map::new()),
        };
        let mut row = Map::new();
        row.insert("function".into(), Value::String(f.clone()));
        if let Value::Object(st) = first {
            for (k, v) in st {
                if k != "name" {
                    row.insert(k, v);
                }
            }
        }
        if arc.exists() {
            for (arch, s) in archive_slices(&arc)? {
                row.insert("arch".into(), Value::String(arch));
                row.insert(
                    "native_compute_bytes".into(),
                    s["sections"].get("__compute").cloned().unwrap_or(Value::Null),
                );
                row.insert("native_file".into(), s["file"].clone());
            }
        }
        rows.push(Value::Object(row));
    }
    Ok(rows)
}

// ------------------------------------------------------------------------------------ native disassembly (regs)

/// dougallj/applegpu: the open AGX (Apple GPU) disassembler; it reads metal-tt's output directly. Pinned commit,
/// cloned on first use into the user cache (not vendored: third-party tool, only needed for this report).
pub const APPLEGPU_URL: &str = "https://github.com/dougallj/applegpu";
pub const APPLEGPU_COMMIT: &str = "28dd80468d4a6c94fa4dac34ed488196f5fedc5f";

/// Apple 7 / 8 (M1 / M2): max threads per threadgroup the compiler allows for a register count, in 16-bit half
/// registers (docs/impl-notes/research-register-occupancy.md). Apple 9+ allocates registers dynamically.
pub const REG_BANDS: [(i64, i64); 10] = [
    (104, 1024),
    (112, 896),
    (128, 832),
    (136, 768),
    (144, 704),
    (160, 640),
    (184, 576),
    (208, 512),
    (232, 448),
    (256, 384),
];

pub fn threads_for_halves(halves: i64) -> i64 {
    for (lim, thr) in REG_BANDS {
        if halves <= lim {
            return thr;
        }
    }
    384
}

/// `~/.cache/lokinfer/applegpu` (via $HOME), cloned at the pinned commit on first use.
pub fn applegpu_dir() -> Result<PathBuf> {
    let home = std::env::var_os("HOME").map(PathBuf::from).ok_or_else(|| other("HOME is not set"))?;
    let d = home.join(".cache").join("lokinfer").join("applegpu");
    if !d.join("compiler_explorer.py").exists() {
        let parent = d.parent().expect("has a parent");
        fs::create_dir_all(parent).map_err(|e| os_error(&e, &ps(parent)))?;
        sh(&["git".to_string(), "clone".into(), "-q".into(), APPLEGPU_URL.into(), ps(&d)], true, None)?;
        sh(&["git".to_string(), "-C".into(), ps(&d), "checkout".into(), "-q".into(), APPLEGPU_COMMIT.into()], true, None)?;
    }
    Ok(d)
}

/// The Mac GPU's compiler target (e.g. applegpu_g14s on an M2 Max), from an inspect of no function.
pub fn gpu_arch_local(inspect: &mut Inspect) -> Result<String> {
    let info = inspect(&[], None)?;
    let dev = info.get("device").ok_or_else(|| other("KeyError: 'device'"))?;
    Ok(dev.get("architecture").and_then(|a| a.as_str()).unwrap_or("").to_string())
}

static INSTR: LazyLock<Regex> = LazyLock::new(|| py_re(r"^\s*[0-9a-f]+:\s+[0-9a-f]+\s+(\S+)\s*(.*)$"));
static GPR: LazyLock<Regex> = LazyLock::new(|| py_re(r"\br(\d+)([lh])?\b"));

/// Registers (highest rN + 1, 32-bit), spill ops (stack_load / stack_store) and instruction count of one kernel's
/// applegpu disassembly.
pub fn disasm_stats(text: &str) -> Value {
    let (mut top, mut n, mut spills) = (-1i64, 0i64, 0i64);
    for ln in py_splitlines(text) {
        let Some(m) = INSTR.captures(ln) else { continue };
        n += 1;
        if m[1].starts_with("stack_") {
            spills += 1;
        }
        for r in GPR.captures_iter(m.get(2).map(|g| g.as_str()).unwrap_or("")) {
            if let Ok(v) = r[1].parse::<i64>() {
                top = top.max(v);
            }
        }
    }
    let regs = top + 1;
    obj([
        ("gprs", Value::from(regs)),
        ("halves", Value::from(2 * regs)),
        ("spill_ops", Value::from(spills)),
        ("instructions", Value::from(n)),
        ("reg_max_threads", Value::from(threads_for_halves(2 * regs))),
    ])
}

/// Per function: compile the metallib's function to native code for `arch` (metal-tt), disassemble it (applegpu)
/// and count registers / spills; plus the pipeline's actual maxTotalThreadsPerThreadgroup (from `inspect`).
pub fn native_regs(
    functions: &[String],
    metallib: &Path,
    workdir: &Path,
    arch: Option<&str>,
    inspect: &mut Inspect,
) -> Result<Vec<Value>> {
    native_regs_on(functions, metallib, workdir, arch, inspect, "macos")
}

/// native_regs for a metal-tt platform ("macos", or "ios" for an iPhone GPU target: `lines --arch applegpu_g19p`).
pub fn native_regs_on(
    functions: &[String],
    metallib: &Path,
    workdir: &Path,
    arch: Option<&str>,
    inspect: &mut Inspect,
    platform: &str,
) -> Result<Vec<Value>> {
    let mut arch = match nonempty(arch) {
        Some(a) => a.to_string(),
        None => gpu_arch_local(inspect)?,
    };
    if !arch.starts_with("applegpu_") {
        arch = format!("applegpu_{arch}");
    }
    let metal = sh(&["xcrun", "-f", "metal"], true, None)?.stdout;
    let tt = PathBuf::from(py_strip(&metal)).with_file_name("metal-tt");
    let ce = applegpu_dir()?.join("compiler_explorer.py");
    let sdk_out = sh(&["xcrun", "--show-sdk-version"], false, None)?.stdout;
    let sdk = match py_strip(&sdk_out) {
        "" => "27.0".to_string(),
        s => s.to_string(),
    };
    let known = list_functions(metallib)?;
    let wanted: Vec<String> = functions.iter().filter(|f| known.contains(f)).cloned().collect();
    let info = inspect(&wanted, None)?;
    let mut pso: HashMap<String, Value> = HashMap::new();
    match info.get("functions") {
        None => {}
        Some(Value::Array(a)) => {
            for f in a {
                let name = f.get("name").ok_or_else(|| other("KeyError: 'name'"))?;
                pso.insert(py_str(name), f.clone());
            }
        }
        Some(_) => return Err(other("TypeError: 'functions' is not a list")),
    }
    let mut rows = Vec::new();
    for f in functions {
        if !known.contains(f) {
            rows.push(obj([
                ("function", Value::String(f.clone())),
                ("arch", Value::String(arch.clone())),
                ("error", Value::String("not in the metallib (prof-lokinfer metal list)".into())),
            ]));
            continue;
        }
        let spec = workdir.join(format!("{f}.mtlp-json"));
        let spec_json = obj([
            (
                "libraries",
                obj([("paths", Value::Array(vec![obj([("label", "lib".into()), ("path", Value::String(ps(metallib)))])]))]),
            ),
            (
                "pipelines",
                obj([(
                    "compute_pipelines",
                    Value::Array(vec![obj([("compute_function", Value::String(format!("alias:lib#{f}")))])]),
                )]),
            ),
        ]);
        fs::write(&spec, dumps(&spec_json, JsonStyle::Default)).map_err(|e| os_error(&e, &ps(&spec)))?;
        let binf = workdir.join(format!("{f}.bin"));
        let p = sh(
            &[
                ps(&tt),
                "-arch".into(),
                arch.clone(),
                "-platform_version".into(),
                platform.into(),
                sdk.clone(),
                sdk.clone(),
                ps(metallib),
                ps(&spec),
                "-o".into(),
                ps(&binf),
            ],
            false,
            None,
        )?;
        let mut row = Map::new();
        row.insert("function".into(), Value::String(f.clone()));
        row.insert("arch".into(), Value::String(arch.clone()));
        if p.returncode != 0 {
            let src = if p.stderr.is_empty() { &p.stdout } else { &p.stderr };
            let lines = py_splitlines(py_strip(src));
            let last: Vec<Value> = match lines.last() {
                Some(l) => vec![Value::String(l.to_string())],
                None => vec![Value::String("metal-tt failed".into())],
            };
            row.insert("error".into(), Value::Array(last));
            rows.push(Value::Object(row));
            continue;
        }
        let ce_dir = ce.parent().map(Path::to_path_buf);
        let dis = sh(&["python3".to_string(), ps(&ce), ps(&binf)], false, ce_dir.as_deref())?.stdout;
        let dis_path = workdir.join(format!("{f}.dis"));
        fs::write(&dis_path, &dis).map_err(|e| os_error(&e, &ps(&dis_path)))?;
        if let Value::Object(st) = disasm_stats(&dis) {
            for (k, v) in st {
                row.insert(k, v);
            }
        }
        row.insert("disassembly".into(), Value::String(ps(&dis_path)));
        if let Some(p) = pso.get(f) {
            row.insert(
                "pipeline_max_threads".into(),
                p.get("max_total_threads_per_threadgroup").cloned().unwrap_or(Value::Null),
            );
        }
        rows.push(Value::Object(row));
    }
    Ok(rows)
}

// -------------------------------------------------------------------------------------------------- xctrace

/// Short name -> (xctrace template, extra instruments). "Metal GPU Counters" is an instrument, not a template.
pub const TEMPLATES: [(&str, &str, &[&str]); 5] = [
    ("metal", "Metal System Trace", &[]),
    ("gpu-counters", "Metal System Trace", &["Metal GPU Counters"]),
    ("time", "Time Profiler", &[]),
    ("cpu-counters", "CPU Counters", &[]),
    ("system", "System Trace", &[]),
];

/// `TEMPLATES.get(name, (name, []))`.
pub fn template(name: &str) -> (&str, &'static [&'static str]) {
    TEMPLATES.iter().find(|t| t.0 == name).map(|t| (t.1, t.2)).unwrap_or((name, &[]))
}

pub fn template_label(name: &str) -> String {
    let (t, extra) = template(name);
    let mut s = t.to_string();
    for i in extra {
        s.push_str(" + ");
        s.push_str(i);
    }
    s
}

/// `xcrun xctrace record` (never raises on a non-zero exit; the caller reads the returned process).
pub fn xctrace_record(
    template_name: &str,
    output: &Path,
    launch: Option<&[String]>,
    attach: Option<&str>,
    device: Option<&str>,
    time_limit: &str,
    env: &[(String, String)],
) -> Result<Completed> {
    let (tmpl, instruments) = template(template_name);
    let mut cmd: Vec<String> = vec![
        "xcrun".into(),
        "xctrace".into(),
        "record".into(),
        "--template".into(),
        tmpl.into(),
        "--output".into(),
        ps(output),
        "--time-limit".into(),
        time_limit.into(),
        "--no-prompt".into(),
    ];
    for i in instruments {
        cmd.push("--instrument".into());
        cmd.push((*i).into());
    }
    if let Some(d) = nonempty(device) {
        cmd.push("--device".into());
        cmd.push(d.into());
    }
    for (k, v) in env {
        cmd.push("--env".into());
        cmd.push(format!("{k}={v}"));
    }
    if let Some(a) = nonempty(attach) {
        cmd.push("--attach".into());
        cmd.push(a.into());
    } else if let Some(l) = launch.filter(|l| !l.is_empty()) {
        cmd.push("--launch".into());
        cmd.push("--".into());
        cmd.extend(l.iter().cloned());
    } else {
        cmd.push("--all-processes".into());
    }
    run(&cmd, None)
}

/// PID of a process on an attached device (`devicectl device info processes`), by executable path suffix.
pub fn device_pid(udid: &str, path_suffix: &str) -> Result<Option<i64>> {
    let out = sh(&["xcrun", "devicectl", "device", "info", "processes", "--device", udid], false, None)?.stdout;
    for line in py_splitlines(&out) {
        let parts = py_split(line);
        if parts.len() >= 2 && parts[0].bytes().all(|b| b.is_ascii_digit()) && parts[1].ends_with(path_suffix) {
            if let Ok(pid) = parts[0].parse() {
                return Ok(Some(pid));
            }
        }
    }
    Ok(None)
}

pub fn xctrace_toc(trace: &Path) -> Result<String> {
    Ok(sh(&["xcrun".to_string(), "xctrace".into(), "export".into(), "--input".into(), ps(trace), "--toc".into()], true, None)?
        .stdout)
}

// ElementTree emulation on roxmltree: ET tags of namespaced elements are "{ns}name", so a plain name never matches
// them; `.text` is the character data before the first child element (comments are not part of the tree).

/// `ET.fromstring` (any parse failure is an `Other` error, like `ET.ParseError`).
pub fn parse_xml(text: &str) -> Result<Document<'_>> {
    let opt = ParsingOptions { allow_dtd: true, ..Default::default() };
    Document::parse_with_options(text, opt).map_err(|e| other(format!("ParseError: {e}")))
}

fn is_tag(n: &Node, name: &str) -> bool {
    n.is_element() && n.tag_name().namespace().is_none() && n.tag_name().name() == name
}

/// `el.iter(tag)`: the element itself and its descendants, document order.
fn iter_tag<'a, 'i: 'a>(n: Node<'a, 'i>, name: &'a str) -> impl Iterator<Item = Node<'a, 'i>> + 'a {
    n.descendants().filter(move |d| is_tag(d, name))
}

/// `el.find(tag)`: the first direct child element with that tag.
fn find_child<'a, 'i: 'a>(n: Node<'a, 'i>, name: &str) -> Option<Node<'a, 'i>> {
    n.children().find(|c| is_tag(c, name))
}

/// `el.text`.
pub fn et_text(n: Node) -> Option<String> {
    let mut s: Option<String> = None;
    for c in n.children() {
        if c.is_element() {
            break;
        }
        if c.is_text() {
            s.get_or_insert_with(String::new).push_str(c.text().unwrap_or(""));
        }
    }
    s.filter(|t| !t.is_empty())
}

/// Table schemas listed in an `xctrace export --toc` (document order, duplicates kept).
pub fn toc_schemas(toc_xml: &str) -> Result<Vec<String>> {
    let doc = parse_xml(toc_xml)?;
    Ok(iter_tag(doc.root_element(), "table")
        .filter_map(|t| t.attribute("schema").filter(|s| !s.is_empty()).map(str::to_string))
        .collect())
}

fn table_xpath(schema: &str, run: i64) -> String {
    format!("/trace-toc/run[@number=\"{run}\"]/data/table[@schema=\"{schema}\"]")
}

pub fn xctrace_table(trace: &Path, schema: &str, run: i64) -> Result<String> {
    let cmd = ["xcrun".to_string(), "xctrace".into(), "export".into(), "--input".into(), ps(trace), "--xpath".into(),
        table_xpath(schema, run)];
    Ok(sh(&cmd, true, None)?.stdout)
}

/// Columns of an xctrace export (the `mnemonic` text of each `col`; None when a `col` has no `mnemonic`).
pub type Columns = Vec<Option<String>>;

/// xctrace export rows with id/ref de-duplication resolved: (column mnemonics, rows of resolved elements).
pub fn parse_rows<'a, 'i: 'a>(doc: &'a Document<'i>) -> (Columns, Vec<Vec<Node<'a, 'i>>>) {
    let root = doc.root_element();
    let cols: Columns =
        iter_tag(root, "col").map(|c| find_child(c, "mnemonic").map(|m| et_text(m).unwrap_or_default())).collect();
    let mut ids: HashMap<&'a str, Node<'a, 'i>> = HashMap::new();
    let mut rows: Vec<Vec<Node<'a, 'i>>> = Vec::new();
    for row in iter_tag(root, "row") {
        for d in row.descendants().filter(|d| d.is_element()) {
            if let Some(id) = d.attribute("id") {
                ids.insert(id, d);
            }
        }
        rows.push(row.children().filter(|c| c.is_element()).map(|el| resolve(el, &ids)).collect());
    }
    // second pass: refs to elements of later rows resolve against the full index
    let rows = rows.into_iter().map(|r| r.into_iter().map(|el| resolve(el, &ids)).collect()).collect();
    (cols, rows)
}

fn ropt<'a, 'i>(ids: &HashMap<&'a str, Node<'a, 'i>>, el: Option<Node<'a, 'i>>) -> Option<Node<'a, 'i>> {
    el.map(|e| resolve(e, ids))
}

fn resolve<'a, 'i>(el: Node<'a, 'i>, ids: &HashMap<&'a str, Node<'a, 'i>>) -> Node<'a, 'i> {
    match el.attribute("ref") {
        Some(r) => ids.get(r).copied().unwrap_or(el),
        None => el,
    }
}

fn col_index(cols: &Columns, name: &str) -> Option<usize> {
    cols.iter().position(|c| c.as_deref() == Some(name))
}

fn columns_value(cols: &Columns) -> Value {
    Value::Array(cols.iter().map(|c| opt_str(c.as_deref())).collect())
}

fn index_error() -> MetalError {
    other("IndexError: list index out of range")
}

/// Self (leaf frame) and total (any frame) weight per symbol from a `time-profile` table. Python iterates a set of a
/// sample's frame names (hash order) when adding the totals; here they go in first-occurrence order, so ties in
/// "total" come out in a fixed order.
pub fn time_profile_summary(xml_text: &str, process: Option<&str>, top: usize) -> Result<Value> {
    let doc = parse_xml(xml_text)?;
    let root = doc.root_element();
    let mut ids: HashMap<&str, Node> = HashMap::new();
    for el in root.descendants().filter(|d| d.is_element()) {
        if let Some(id) = el.attribute("id") {
            ids.insert(id, el);
        }
    }
    let ids = &ids;
    let mut self_w: Ordered<String, i64> = Ordered::new();
    let mut total_w: Ordered<String, i64> = Ordered::new();
    let mut threads: Ordered<Option<String>, i64> = Ordered::new();
    let mut n = 0i64;
    let process = nonempty(process);
    for row in iter_tag(root, "row") {
        let proc = ropt(ids, find_child(row, "process"));
        if let (Some(p), Some(pe)) = (process, proc) {
            if !pe.attribute("fmt").unwrap_or("").to_lowercase().contains(&p.to_lowercase()) {
                continue;
            }
        }
        let w = match ropt(ids, find_child(row, "weight")).and_then(et_text) {
            Some(t) => py_int(&t)?,
            None => 1,
        };
        let bt = ropt(ids, find_child(row, "tagged-backtrace")).or_else(|| ropt(ids, find_child(row, "backtrace")));
        let names: Vec<String> = match bt {
            None => Vec::new(),
            Some(b) => iter_tag(b, "frame")
                .map(|f| resolve(f, ids))
                .map(|f| {
                    let name = f.attribute("name").filter(|s| !s.is_empty());
                    let addr = f.attribute("addr").filter(|s| !s.is_empty());
                    name.or(addr).unwrap_or("?").to_string()
                })
                .collect(),
        };
        let th = ropt(ids, find_child(row, "thread"));
        let tkey = match th {
            Some(t) => t.attribute("fmt").map(str::to_string),
            None => Some("?".to_string()),
        };
        threads.add(tkey, w);
        n += 1;
        if let Some(first) = names.first() {
            self_w.add(first.clone(), w);
            let mut seen: Vec<&String> = Vec::new();
            for nm in &names {
                if !seen.contains(&nm) {
                    seen.push(nm);
                    total_w.add(nm.clone(), w);
                }
            }
        }
    }
    let sum: i64 = self_w.items().map(|(_, v)| *v).sum();
    let tot = if sum == 0 { 1 } else { sum };
    let rows = |c: &Ordered<String, i64>| -> Value {
        Value::Array(
            c.most_common(top)
                .into_iter()
                .map(|(k, v)| {
                    obj([
                        ("symbol", Value::String(k)),
                        ("ms", float_value(v as f64 / 1e6)),
                        ("pct", float_value((100 * v) as f64 / tot as f64)),
                    ])
                })
                .collect(),
        )
    };
    Ok(obj([
        ("samples", Value::from(n)),
        ("weight_ns", Value::from(tot)),
        ("self", rows(&self_w)),
        ("total", rows(&total_w)),
        (
            "threads",
            Value::Array(
                threads
                    .most_common(12)
                    .into_iter()
                    .map(|(k, v)| obj([("thread", opt_str(k.as_deref())), ("ms", float_value(v as f64 / 1e6))]))
                    .collect(),
            ),
        ),
    ]))
}

/// `(el.get("fmt") or el.text or "").strip()`.
fn cell(el: Node) -> String {
    if let Some(f) = el.attribute("fmt").filter(|s| !s.is_empty()) {
        return py_strip(f).to_string();
    }
    et_text(el).map(|t| py_strip(&t).to_string()).unwrap_or_default()
}

/// `el.text or 0` / `el.text or 1`: the text, or None when empty.
fn text_or_none(el: Node) -> Option<String> {
    et_text(el)
}

/// Total length of the union of [t0, t1) intervals (analysis.union_ns).
fn union_ns(intervals: &[(i64, i64)]) -> i64 {
    let mut v: Vec<(i64, i64)> = intervals.iter().copied().filter(|i| i.1 > i.0).collect();
    v.sort();
    let (mut total, mut end): (i64, Option<i64>) = (0, None);
    for (t0, t1) in v {
        match end {
            Some(e) if t0 <= e => {
                if t1 > e {
                    total += t1 - e;
                    end = Some(t1);
                }
            }
            _ => {
                total += t1 - t0;
                end = Some(t1);
            }
        }
    }
    total
}

/// Interval table (start / duration columns): total duration and count per `label_col` (default: the first of
/// name / label / channel-name ...), optionally only rows whose `process` column contains `process`.
pub fn interval_summary(xml_text: &str, label_col: Option<&str>, process: Option<&str>, top: usize) -> Result<Value> {
    let doc = parse_xml(xml_text)?;
    let (cols, rows) = parse_rows(&doc);
    let mut out = Map::new();
    out.insert("rows".into(), Value::from(rows.len()));
    out.insert("columns".into(), columns_value(&cols));
    let Some(di) = col_index(&cols, "duration").filter(|_| !rows.is_empty()) else {
        return Ok(Value::Object(out));
    };
    let cands: Vec<&str> = match nonempty(label_col) {
        Some(l) => vec![l],
        None => vec!["name", "label", "channel-name", "event-label", "event-type"],
    };
    let mut li = cands.iter().find_map(|c| col_index(&cols, c));
    if li.is_none() {
        li = cols.iter().position(|c| !matches!(c.as_deref(), Some("start" | "duration" | "timestamp")));
    }
    let pi = if nonempty(process).is_some() { col_index(&cols, "process") } else { None };
    let si = col_index(&cols, "start");
    let mut acc: Ordered<String, (i64, i64)> = Ordered::new();
    let mut busy: Vec<(i64, i64)> = Vec::new();
    for r in &rows {
        if di >= r.len() {
            continue;
        }
        if let (Some(pi), Some(p)) = (pi, process) {
            if pi < r.len() && !cell(r[pi]).to_lowercase().contains(&p.to_lowercase()) {
                continue;
            }
        }
        let d = match text_or_none(r[di]) {
            None => 0,
            Some(t) => match py_int(&t) {
                Ok(v) => v,
                Err(_) => continue,
            },
        };
        let lab = match li {
            Some(li) if li < r.len() => cell(r[li]),
            _ => "(all)".to_string(),
        };
        let a = acc.entry(lab, || (0, 0));
        a.0 += d;
        a.1 += 1;
        if let Some(si) = si {
            let el = *r.get(si).ok_or_else(index_error)?;
            let t0 = match text_or_none(el) {
                None => Some(0),
                Some(t) => py_int(&t).ok(),
            };
            if let Some(t0) = t0 {
                busy.push((t0, t0 + d));
            }
        }
    }
    let mut items: Vec<(&String, &(i64, i64))> = acc.items().collect();
    items.sort_by_key(|x| std::cmp::Reverse(x.1 .0));
    items.truncate(top);
    let total: i64 = acc.items().map(|(_, v)| v.0).sum();
    let count: i64 = acc.items().map(|(_, v)| v.1).sum();
    out.insert("label_column".into(), li.map(|i| opt_str(cols[i].as_deref())).unwrap_or(Value::Null));
    out.insert("filtered_process".into(), opt_str(process));
    out.insert("total_ms".into(), float_value(total as f64 / 1e6));
    out.insert("count".into(), Value::from(count));
    out.insert(
        "by_label".into(),
        Value::Array(
            items
                .into_iter()
                .map(|(k, v)| {
                    obj([
                        ("label", Value::String(k.clone())),
                        ("ms", float_value(v.0 as f64 / 1e6)),
                        ("count", Value::from(v.1)),
                    ])
                })
                .collect(),
        ),
    );
    if !busy.is_empty() {
        out.insert("busy_ms".into(), float_value(union_ns(&busy) as f64 / 1e6));
        let hi = busy.iter().map(|b| b.1).max().unwrap_or(0);
        let lo = busy.iter().map(|b| b.0).min().unwrap_or(0);
        out.insert("span_ms".into(), float_value((hi - lo) as f64 / 1e6));
    }
    Ok(Value::Object(out))
}

/// GPU counter intervals (Metal GPU Counters template): duration-weighted mean value per counter name.
pub fn counter_summary(xml_text: &str, top: usize) -> Result<Value> {
    let doc = parse_xml(xml_text)?;
    let (cols, rows) = parse_rows(&doc);
    let mut out = Map::new();
    out.insert("rows".into(), Value::from(rows.len()));
    out.insert("columns".into(), columns_value(&cols));
    let Some(ni) = col_index(&cols, "name").filter(|_| !rows.is_empty()) else {
        return Ok(Value::Object(out));
    };
    let di = col_index(&cols, "duration");
    let Some(vi) = col_index(&cols, "percent-value").or_else(|| col_index(&cols, "value")) else {
        return Ok(Value::Object(out));
    };
    let mut acc: Ordered<String, [f64; 3]> = Ordered::new(); // weighted sum, weight, max
    for r in &rows {
        let parsed = (|| -> Result<(f64, f64)> {
            let v = match text_or_none(*r.get(vi).ok_or_else(index_error)?) {
                None => 0.0,
                Some(t) => py_float(&t)?,
            };
            let w = match di {
                Some(di) => match text_or_none(*r.get(di).ok_or_else(index_error)?) {
                    None => 1.0,
                    Some(t) => py_float(&t)?,
                },
                None => 1.0,
            };
            Ok((v, w))
        })();
        let Ok((v, w)) = parsed else { continue };
        let a = acc.entry(cell(*r.get(ni).ok_or_else(index_error)?), || [0.0; 3]);
        a[0] += v * w;
        a[1] += w;
        a[2] = py_max(a[2], v);
    }
    let mut items: Vec<(&String, &[f64; 3])> = acc.items().collect();
    items.sort_by(|a, b| a.0.cmp(b.0));
    items.truncate(top);
    out.insert(
        "counters".into(),
        Value::Array(
            items
                .into_iter()
                .map(|(k, a)| {
                    obj([
                        ("counter", Value::String(k.clone())),
                        ("mean", float_value(if a[1] != 0.0 { a[0] / a[1] } else { 0.0 })),
                        ("max", float_value(a[2])),
                    ])
                })
                .collect(),
        ),
    );
    Ok(Value::Object(out))
}

// Python's `<([\w-]+)((?:\s+[\w-]+="[^"]*")*)\s*(?:/>|>([^<]*)</\1>)` without the back-reference: the closing tag
// is captured and compared (the parse is unambiguous, so this finds the same elements).
static ELEM: LazyLock<Regex> =
    LazyLock::new(|| py_re(r#"^<([\w-]+)((?:\s+[\w-]+="[^"]*")*)\s*(?:/>|>([^<]*)</([\w-]+)>)"#));
static ATTR_ID: LazyLock<Regex> = LazyLock::new(|| py_re(r#"\bid="(\d+)""#));
static ATTR_REF: LazyLock<Regex> = LazyLock::new(|| py_re(r#"\bref="(\d+)""#));

/// The first `limit` (attrs, text) of `_ELEM.findall(s)`.
fn find_elems(s: &str, limit: usize) -> Vec<(&str, &str)> {
    let mut out = Vec::new();
    let mut pos = 0;
    while out.len() < limit {
        let Some(off) = s[pos..].find('<') else { break };
        let i = pos + off;
        if let Some(c) = ELEM.captures(&s[i..]) {
            let closed_ok = match c.get(4) {
                Some(close) => close.as_str() == &c[1],
                None => true,
            };
            if closed_ok {
                out.push((c.get(2).map_or("", |g| g.as_str()), c.get(3).map_or("", |g| g.as_str())));
                pos = i + c.get(0).expect("match").end();
                continue;
            }
        }
        pos = i + 1;
    }
    out
}

/// Text-mode line reading (universal newlines: \n, \r\n and \r all end a line), strict UTF-8.
fn for_each_line(path: &Path, mut f: impl FnMut(&str) -> Result<()>) -> Result<()> {
    let file = fs::File::open(path).map_err(|e| os_error(&e, &ps(path)))?;
    let mut rd = BufReader::with_capacity(1 << 20, file);
    let mut buf: Vec<u8> = Vec::new();
    loop {
        buf.clear();
        let n = rd.read_until(b'\n', &mut buf).map_err(|e| os_error(&e, &ps(path)))?;
        if n == 0 {
            break;
        }
        let mut chunk: &[u8] = &buf;
        if chunk.last() == Some(&b'\n') {
            chunk = &chunk[..chunk.len() - 1];
        }
        if chunk.last() == Some(&b'\r') {
            chunk = &chunk[..chunk.len() - 1];
        }
        let text = std::str::from_utf8(chunk).map_err(|e| other(format!("UnicodeDecodeError: {e}")))?;
        for piece in text.split('\r') {
            f(piece)?;
        }
    }
    Ok(())
}

/// GPU counter samples (`gpu-counter-value`, millions of rows for a few seconds) streamed line by line: mean, mean
/// over non-zero samples (~ while the GPU works) and max per counter, named through `gpu-counter-info`.
pub fn counter_values_summary(value_xml: &Path, info_xml: &str) -> Result<Value> {
    let doc = parse_xml(info_xml)?;
    let (cols, rows) = parse_rows(&doc);
    let mut names: HashMap<i64, String> = HashMap::new();
    if let (Some(ci), Some(ni)) = (col_index(&cols, "counter-id"), col_index(&cols, "name")) {
        for r in &rows {
            if ci < r.len() && ni < r.len() {
                let t = et_text(r[ci]).ok_or_else(|| other("TypeError: int() argument must be a string, not 'NoneType'"))?;
                names.insert(py_int(&t)?, cell(r[ni]));
            }
        }
    }
    let mut vals: Vec<f64> = Vec::new(); // element id -> numeric value (ids are dense and increasing)
    let mut acc: std::collections::BTreeMap<i64, (f64, i64, f64, i64, f64)> = Default::default();
    let mut n_rows = 0i64;
    for_each_line(value_xml, |line| {
        let Some(rest) = line.strip_prefix("<row>") else { return Ok(()) };
        let els = find_elems(rest, 3);
        if els.len() < 3 {
            return Ok(());
        }
        let mut got = [0.0f64; 2];
        for (j, (attrs, text)) in els[1..3].iter().enumerate() {
            if let Some(m) = ATTR_REF.captures(attrs) {
                let i: usize = m[1].parse().map_err(|_| other("ValueError: id"))?;
                got[j] = vals.get(i).copied().unwrap_or(0.0);
                continue;
            }
            let v = py_float(text).unwrap_or(0.0);
            if let Some(m) = ATTR_ID.captures(attrs) {
                let i: usize = m[1].parse().map_err(|_| other("ValueError: id"))?;
                if i >= vals.len() {
                    vals.resize(i + 1 + 4096, 0.0);
                }
                vals[i] = v;
            }
            got[j] = v;
        }
        // ids of the other columns (timestamps, accelerator) are never referenced as counter ids / values
        let (c, v) = (got[0], got[1]);
        if !c.is_finite() {
            return Err(other("ValueError: cannot convert float NaN or infinity to integer"));
        }
        let cid = c.trunc() as i64;
        let a = acc.entry(cid).or_insert((0.0, 0, 0.0, 0, 0.0));
        a.0 += v;
        a.1 += 1;
        if v != 0.0 {
            a.2 += v;
            a.3 += 1;
        }
        a.4 = py_max(a.4, v);
        n_rows += 1;
        Ok(())
    })?;
    let out: Vec<Value> = acc
        .iter()
        .map(|(c, a)| {
            obj([
                ("counter", Value::String(names.get(c).cloned().unwrap_or_else(|| format!("counter {c}")))),
                ("mean", float_value(if a.1 != 0 { a.0 / a.1 as f64 } else { 0.0 })),
                ("mean_nonzero", float_value(if a.3 != 0 { a.2 / a.3 as f64 } else { 0.0 })),
                ("nonzero_pct", float_value(if a.1 != 0 { 100.0 * a.3 as f64 / a.1 as f64 } else { 0.0 })),
                ("max", float_value(a.4)),
            ])
        })
        .collect();
    Ok(obj([("rows", Value::from(n_rows)), ("counters", Value::Array(out))]))
}

/// CPU Counters (`MetricAggregationForProcess`): per metric name the mean of its double value, the sum of its int
/// value, and each double metric's share of their total (the top-down breakdown).
pub fn metric_summary(xml_text: &str, process: Option<&str>) -> Result<Value> {
    let doc = parse_xml(xml_text)?;
    let (cols, rows) = parse_rows(&doc);
    let mut out = Map::new();
    out.insert("rows".into(), Value::from(rows.len()));
    out.insert("columns".into(), columns_value(&cols));
    let idx = |c| col_index(&cols, c);
    let (Some(ni), Some(di), Some(ii)) = (idx("metric-name"), idx("metric-value-double"), idx("metric-value-int")) else {
        return Ok(Value::Object(out));
    };
    if rows.is_empty() {
        return Ok(Value::Object(out));
    }
    let pi = if nonempty(process).is_some() { col_index(&cols, "process") } else { None };
    let mut acc: Ordered<String, (f64, i64, i64)> = Ordered::new(); // sum double, n, sum int
    for r in &rows {
        if let (Some(pi), Some(p)) = (pi, process) {
            let el = *r.get(pi).ok_or_else(index_error)?;
            if !cell(el).to_lowercase().contains(&p.to_lowercase()) {
                continue;
            }
        }
        let Some(name_el) = r.get(ni) else { continue };
        let a = acc.entry(cell(*name_el), || (0.0, 0, 0));
        let Some(del) = r.get(di) else { continue };
        let dv = match text_or_none(*del) {
            None => 0.0,
            Some(t) => match py_float(&t) {
                Ok(v) => v,
                Err(_) => continue,
            },
        };
        a.0 += dv;
        a.1 += 1;
        let Some(iel) = r.get(ii) else { continue };
        let iv = match text_or_none(*iel) {
            None => 0,
            Some(t) => match py_int(&t) {
                Ok(v) => v,
                Err(_) => continue,
            },
        };
        a.2 += iv;
    }
    let s = py_sum_floats(acc.items().map(|(_, a)| a.0));
    let tot = if s == 0.0 { 1.0 } else { s };
    let mut items: Vec<(&String, &(f64, i64, i64))> = acc.items().collect();
    items.sort_by(|a, b| (-a.1 .0).partial_cmp(&-b.1 .0).unwrap_or(std::cmp::Ordering::Equal));
    out.insert(
        "metrics".into(),
        Value::Array(
            items
                .into_iter()
                .map(|(k, a)| {
                    obj([
                        ("metric", Value::String(k.clone())),
                        ("mean", float_value(if a.1 != 0 { a.0 / a.1 as f64 } else { 0.0 })),
                        ("share_pct", float_value(100.0 * a.0 / tot)),
                        ("int_sum", Value::from(a.2)),
                    ])
                })
                .collect(),
        ),
    );
    Ok(Value::Object(out))
}

// ------------------------------------------------------------------------------------------ trace summaries

/// How a curated table is summarized.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum How {
    TimeProfile,
    /// interval_summary with this label column
    Intervals(&'static str),
    Counters,
    /// streamed to a file, summarized line by line, then deleted
    CounterValues,
    Metrics,
}

/// Tables summarized from a trace (schema -> how), in this order. Everything else stays in the .trace.
pub const CURATED: [(&str, How); 8] = [
    ("time-profile", How::TimeProfile),
    ("metal-gpu-intervals", How::Intervals("channel-name")),
    ("gpu-performance-state-intervals", How::Intervals("gpu-performance-state")),
    ("device-thermal-state-intervals", How::Intervals("thermal-state")),
    ("metal-shader-profiler-intervals", How::Intervals("name")),
    ("metal-gpu-counter-intervals", How::Counters),
    ("gpu-counter-value", How::CounterValues),
    ("MetricAggregationForProcess", How::Metrics),
];

fn write_text(p: &Path, s: &str) -> Result<()> {
    fs::write(p, s).map_err(|e| os_error(&e, &ps(p)))
}

fn error_table(e: &str) -> Value {
    obj([("error", Value::String(tail_chars(e, 300).to_string()))])
}

/// Exports the TOC and the curated tables (CURATED); writes toc.xml, the per-schema XML, trace_summary.json and
/// trace_summary.txt into `out_dir`.
pub fn summarize_trace(trace: &Path, out_dir: &Path, process: Option<&str>) -> Result<Value> {
    let toc = xctrace_toc(trace)?;
    write_text(&out_dir.join("toc.xml"), &toc)?;
    let schemas = toc_schemas(&toc)?;
    let mut uniq = schemas.clone();
    uniq.sort();
    uniq.dedup();
    let mut tables = Map::new();
    for (schema, how) in CURATED {
        if !schemas.iter().any(|s| s == schema) {
            continue;
        }
        if how == How::CounterValues {
            let dest = out_dir.join(format!("{schema}.xml"));
            let res = (|| -> Result<Value> {
                let cmd = ["xcrun".to_string(), "xctrace".into(), "export".into(), "--input".into(), ps(trace),
                    "--xpath".into(), table_xpath(schema, 1), "--output".into(), ps(&dest)];
                sh(&cmd, true, None)?;
                let info = if schemas.iter().any(|s| s == "gpu-counter-info") {
                    xctrace_table(trace, "gpu-counter-info", 1)?
                } else {
                    "<x/>".to_string()
                };
                counter_values_summary(&dest, &info)
            })();
            let _ = fs::remove_file(&dest);
            match res {
                Ok(v) => tables.insert(schema.into(), v),
                Err(MetalError::Command(e)) => tables.insert(schema.into(), error_table(&e)),
                Err(e) => return Err(e),
            };
            continue;
        }
        let x = match xctrace_table(trace, schema, 1) {
            Ok(x) => x,
            Err(MetalError::Command(e)) => {
                tables.insert(schema.into(), error_table(&e));
                continue;
            }
            Err(e) => return Err(e),
        };
        write_text(&out_dir.join(format!("{schema}.xml")), &x)?;
        let t = match how {
            How::TimeProfile => time_profile_summary(&x, process, 40)?,
            How::Counters => counter_summary(&x, 60)?,
            How::Metrics => metric_summary(&x, process)?,
            How::Intervals(label) => {
                let p = if matches!(schema, "metal-gpu-intervals" | "metal-shader-profiler-intervals") {
                    process
                } else {
                    None
                };
                interval_summary(&x, Some(label), p, 40)?
            }
            How::CounterValues => unreachable!(),
        };
        tables.insert(schema.into(), t);
    }
    let summary = obj([
        ("trace", Value::String(ps(trace))),
        ("schemas", Value::Array(uniq.into_iter().map(Value::String).collect())),
        ("tables", Value::Object(tables)),
    ]);
    write_text(&out_dir.join("trace_summary.json"), &dumps(&summary, JsonStyle::Indent(1)))?;
    write_text(&out_dir.join("trace_summary.txt"), &format_trace_summary(&summary))?;
    Ok(summary)
}

fn field<'v>(v: &'v Value, k: &str) -> &'v Value {
    static NULL: Value = Value::Null;
    v.get(k).unwrap_or(&NULL)
}

fn list<'v>(v: &'v Value, k: &str) -> &'v [Value] {
    v.get(k).and_then(|x| x.as_array()).map(|a| a.as_slice()).unwrap_or(&[])
}

/// The text form of a trace summary (trace_summary.txt).
pub fn format_trace_summary(s: &Value) -> String {
    let f = fmt_value;
    let mut lines: Vec<String> = vec![
        format!("trace: {}", py_str(field(s, "trace"))),
        format!("tables in the trace: {} (toc.xml)", list(s, "schemas").len()),
        String::new(),
    ];
    let empty = Map::new();
    let tables = s.get("tables").and_then(|t| t.as_object()).unwrap_or(&empty);
    for (schema, t) in tables {
        lines.push(format!("== {schema}"));
        let has = |k: &str| t.get(k).is_some();
        if has("self") {
            let w = field(t, "weight_ns").as_f64().unwrap_or(0.0) / 1e6;
            lines.push(format!(
                "  {} samples, {} ms weight; top self:",
                py_str(field(t, "samples")),
                crate::pyfmt::fmt_f64(w, ".1f")
            ));
            for r in list(t, "self").iter().take(20) {
                lines.push(format!("  {} ms {}%  {}", f(field(r, "ms"), "9.2f"), f(field(r, "pct"), "5.1f"),
                    py_str(field(r, "symbol"))));
            }
            lines.push("  top total (inclusive):".into());
            for r in list(t, "total").iter().take(15) {
                lines.push(format!("  {} ms {}%  {}", f(field(r, "ms"), "9.2f"), f(field(r, "pct"), "5.1f"),
                    py_str(field(r, "symbol"))));
            }
        } else if has("by_label") {
            let extra = if has("busy_ms") {
                format!(", busy {} ms of a {} ms span", f(field(t, "busy_ms"), ".1f"), f(field(t, "span_ms"), ".1f"))
            } else {
                String::new()
            };
            let flt = if truthy(t.get("filtered_process")) {
                format!(" (process ~ {})", py_str(field(t, "filtered_process")))
            } else {
                String::new()
            };
            lines.push(format!(
                "  {} intervals{flt}, {} ms total{extra}; by {}:",
                py_str(field(t, "count")),
                f(field(t, "total_ms"), ".1f"),
                py_str(field(t, "label_column"))
            ));
            for r in list(t, "by_label").iter().take(20) {
                lines.push(format!("  {} ms  x{} {}", f(field(r, "ms"), "10.3f"), f(field(r, "count"), "<6"),
                    py_str(field(r, "label"))));
            }
        } else if has("counters") && truthy(t.get("counters")) && list(t, "counters")[0].get("mean_nonzero").is_some() {
            lines.push(format!("  {} samples; mean | mean while non-zero (share of samples) | max:", py_str(field(t, "rows"))));
            for r in list(t, "counters") {
                lines.push(format!(
                    "  {} | {} ({}%) | {}  {}",
                    f(field(r, "mean"), "9.2f"),
                    f(field(r, "mean_nonzero"), "9.2f"),
                    f(field(r, "nonzero_pct"), "5.1f"),
                    f(field(r, "max"), "9.2f"),
                    py_str(field(r, "counter"))
                ));
            }
        } else if has("counters") {
            for r in list(t, "counters") {
                lines.push(format!("  {} (max {})  {}", f(field(r, "mean"), "12.3f"), f(field(r, "max"), ".3f"),
                    py_str(field(r, "counter"))));
            }
        } else if has("metrics") {
            lines.push("  metric: mean per sample | share of the double-valued metrics | int sum".into());
            for r in list(t, "metrics") {
                lines.push(format!(
                    "  {} | {}% | {}  {}",
                    f(field(r, "mean"), "12.4f"),
                    f(field(r, "share_pct"), "5.1f"),
                    f(field(r, "int_sum"), ">16"),
                    py_str(field(r, "metric"))
                ));
            }
        } else if has("error") {
            lines.push(format!("  export failed: {}", py_str(field(t, "error"))));
        } else {
            let rows = t.get("rows").map(py_str).unwrap_or_else(|| "0".into());
            lines.push(format!("  {rows} rows"));
        }
        lines.push(String::new());
    }
    lines.join("\n")
}

// ------------------------------------------------------------------------------------------- CPU: sample(1)

/// `/usr/bin/sample <pid> <seconds> -file <out>`; the report text ("" when no file was written).
pub fn sample_pid(pid: i64, seconds: i64, out: &Path) -> Result<String> {
    sh(&["/usr/bin/sample".to_string(), pid.to_string(), seconds.to_string(), "-file".into(), ps(out)], false, None)?;
    if !out.exists() {
        return Ok(String::new());
    }
    let bytes = fs::read(out).map_err(|e| os_error(&e, &ps(out)))?;
    String::from_utf8(bytes).map_err(|e| other(format!("UnicodeDecodeError: {e}")))
}

static SAMPLE_ROW: LazyLock<Regex> = LazyLock::new(|| py_re(r"^\s+(.+?)\s+(\d+)\s*$"));

/// The 'Sort by top of stack' section of sample(1)'s report: [(symbol, samples)].
pub fn sample_top_of_stack(text: &str, top: usize) -> Vec<(String, i64)> {
    let Some(i) = text.find("Sort by top of stack") else { return Vec::new() };
    let mut rows = Vec::new();
    for ln in py_splitlines(&text[i..]).into_iter().skip(1) {
        let m = SAMPLE_ROW.captures(ln).and_then(|m| m[2].parse::<i64>().ok().map(|n| (py_strip(&m[1]).to_string(), n)));
        let Some(row) = m else {
            if !rows.is_empty() {
                break;
            }
            continue;
        };
        rows.push(row);
        if rows.len() >= top {
            break;
        }
    }
    rows
}

/// `shutil.which(name)` or `xcrun -f name` succeeds.
pub fn have_tool(name: &str) -> bool {
    which(name) || sh(&["xcrun", "-f", name], false, None).map(|p| p.returncode == 0).unwrap_or(false)
}

fn is_executable(p: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    fs::metadata(p).map(|m| m.is_file() && m.permissions().mode() & 0o111 != 0).unwrap_or(false)
}

fn which(name: &str) -> bool {
    if name.contains('/') {
        return is_executable(Path::new(name));
    }
    let path = std::env::var_os("PATH").unwrap_or_default();
    std::env::split_paths(&path).any(|d| is_executable(&d.join(name)))
}

/// `tempfile.mkdtemp(prefix="lokinfer-metal-")`: a new 0700 directory in $TMPDIR (or /tmp).
pub fn tempdir() -> Result<PathBuf> {
    use std::os::unix::fs::DirBuilderExt;
    let base = ["TMPDIR", "TEMP", "TMP"]
        .iter()
        .filter_map(std::env::var_os)
        .map(PathBuf::from)
        .find(|p| !p.as_os_str().is_empty() && p.is_dir())
        .unwrap_or_else(|| PathBuf::from("/tmp"));
    sweep_stale_tempdirs(&base);
    const CHARS: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789_";
    let state = std::collections::hash_map::RandomState::new();
    for attempt in 0u64..10000 {
        let mut h = state.hash_one((attempt, std::process::id(), std::time::SystemTime::now()));
        let mut name = String::from("lokinfer-metal-");
        for _ in 0..8 {
            name.push(CHARS[(h % CHARS.len() as u64) as usize] as char);
            h /= CHARS.len() as u64;
        }
        let p = base.join(name);
        match fs::DirBuilder::new().mode(0o700).create(&p) {
            Ok(()) => return Ok(p),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(os_error(&e, &ps(&p))),
        }
    }
    Err(other("[Errno 17] No usable temporary directory name found"))
}

/// Scratch dirs of earlier runs (traces, native binaries, register reports: several GB over a few days of profiling,
/// 2026-12-19) older than a day are removed when a new one is made; a recent one (still being read) stays.
fn sweep_stale_tempdirs(base: &Path) {
    let Ok(rd) = fs::read_dir(base) else { return };
    let day = std::time::Duration::from_secs(24 * 3600);
    for e in rd.flatten() {
        let name = e.file_name();
        if !name.to_string_lossy().starts_with("lokinfer-metal-") {
            continue;
        }
        let old = e.metadata().and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).is_some_and(|age| age > day);
        if old && e.file_type().is_ok_and(|t| t.is_dir()) {
            let _ = fs::remove_dir_all(e.path());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitlines_and_strip_like_python() {
        assert_eq!(py_splitlines("a\r\nb\rc\n\nd\x0be\u{2028}"), vec!["a", "b", "c", "", "d", "e"]);
        assert_eq!(py_splitlines(""), Vec::<&str>::new());
        assert_eq!(py_strip("\x1c x \t"), "x");
        assert_eq!(tail_chars("héllo", 3), "llo");
    }

    #[test]
    fn int_float_parse_like_python() {
        assert_eq!(py_int(" 1_000 ").unwrap(), 1000);
        assert_eq!(py_int("-7").unwrap(), -7);
        assert!(py_int("1.0").is_err() && py_int("").is_err() && py_int("1__0").is_err());
        assert_eq!(py_float(" 2.5 ").unwrap(), 2.5);
        assert!(py_float("inf").unwrap().is_infinite());
        assert!(py_float("x").is_err() && py_float("").is_err());
    }

    #[test]
    fn sum_is_neumaier() {
        assert_eq!(py_sum_floats([1e16, 1.0, -1e16]), 1.0);
        assert_eq!(py_sum_floats([0.1, 0.2, 0.3]), 0.6);
    }

    #[test]
    fn union_ns_matches_analysis() {
        assert_eq!(union_ns(&[(1000, 1500), (1200, 2000), (5000, 5500)]), 1500);
        assert_eq!(union_ns(&[(5, 5), (3, 1)]), 0);
    }

    #[test]
    fn python_whitespace_regex() {
        assert!(py_re(r"^\s+x\S$").is_match("\x1c xy"));
        assert!(!py_re(r"^\S$").is_match("\x1d"));
    }

    #[test]
    fn templates() {
        assert_eq!(template_label("gpu-counters"), "Metal System Trace + Metal GPU Counters");
        assert_eq!(template_label("Custom"), "Custom");
    }
}
