//! Port of python/lokinfer/prof/analysis.py: raw profiles -> the run format ("lokinfer-prof/1"), shared by
//! prof-lokinfer, prof-torch and mlogs-viewer. Pure functions on serde_json values; every float is computed in the
//! same order as the Python code (sums left to right, fsum for fmean) so the JSON is identical.
use crate::pyfmt::float_value as fv;
use crate::stats;
use regex::{Regex, RegexBuilder};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::path::Path;
use std::sync::OnceLock;

pub const SCHEMA: &str = "lokinfer-prof/1";

// ------------------------------------------------------------------------------------------------- categories

/// (category, lokinfer kernel regex, torch op regex); first match wins. `upsample(?!_conv)` (a look-ahead the regex
/// crate lacks) is checked separately in `category`.
const CATEGORIES: &[(&str, &str, &str)] = &[
    ("lstm", r"lstm", r"lstm|rnn|gru"),
    ("attention", r"attention|softmax|flash", r"softmax|scaled_dot_product|attention|baddbmm"),
    ("conv_transpose", r"convt|conv_transpose|upsample_conv|deconv", r"conv_transpose|convolution_backward"),
    ("conv", r"conv|resblock|resblk", r"conv|convolution|mkldnn_conv"),
    ("matmul", r"gemm|gemv|matmul|linear|style_bank|lm_head|qkv",
     r"addmm|\bmm\b|aten::mm$|bmm|matmul|linear|addmv|einsum|\bdot\b"),
    ("norm", r"norm|adain|layernorm|ln\d?\b|_ln|instance|stats",
     r"norm|instance_norm|layer_norm|group_norm|batch_norm|native_batch"),
    ("signal", r"stft|istft|sine|harmonic|source|noise|rng|randn|f0|phase|window|interp",
     r"stft|istft|fft|cumsum|randn|rand|interpolate|upsample|_fft|atan2|angle|polar"),
    ("embedding", r"embed|gather_rows|lookup", r"embedding|index_select"),
    ("layout", r"transpose|concat|broadcast|copy|pad|gather|expand|repeat|align|duration|cast|to_|slice|view",
     r"copy_|\bcat\b|aten::cat|transpose|permute|contiguous|clone|pad|index|repeat|zeros|ones|empty|_to_copy|aten::to$|expand|stack|slice|select|narrow|reshape|view|flip|fill_|scatter|arange|where|masked_fill|unsqueeze|squeeze"),
    ("activation", r"relu|gelu|snake|act|sigmoid|tanh|leaky|silu|exp|sin_|clamp",
     r"relu|gelu|sigmoid|tanh|leaky|silu|\bexp\b|aten::exp|clamp|hardtanh|elu|softplus|snake|aten::sin\b|aten::cos\b"),
    ("elementwise", r"add|mul|sub|div|scale|bias|axpy|residual|sum|mean|reduce|round",
     r"add|mul|sub|div|pow|sqrt|rsqrt|neg|abs|sum|mean|round|reciprocal|max|min|argmax|lerp|addcmul|rsub"),
];

fn cat_res() -> &'static Vec<(&'static str, Regex, Regex)> {
    static R: OnceLock<Vec<(&'static str, Regex, Regex)>> = OnceLock::new();
    R.get_or_init(|| {
        CATEGORIES
            .iter()
            .map(|(c, lk, tt)| {
                let b = |p: &str| RegexBuilder::new(p).case_insensitive(true).build().expect("category regex");
                (*c, b(lk), b(tt))
            })
            .collect()
    })
}

/// "upsample" not followed by "_conv" (case-insensitive), the Python pattern's `upsample(?!_conv)` alternative.
fn upsample_not_conv(name: &str) -> bool {
    let l = name.to_lowercase();
    l.match_indices("upsample").any(|(i, _)| !l[i + "upsample".len()..].starts_with("_conv"))
}

/// Coarse op category of a lokinfer kernel name (`torch` false) or a torch op name.
pub fn category(name: &str, torch: bool) -> &'static str {
    for (c, lk, tt) in cat_res() {
        let hit = if torch { tt.is_match(name) } else { lk.is_match(name) || (*c == "signal" && upsample_not_conv(name)) };
        if hit {
            return c;
        }
    }
    "other"
}

// ------------------------------------------------------------------------------------------------ helpers

fn ints_of(v: &Value) -> Vec<i64> {
    v.as_array().map(|a| a.iter().map(|x| x.as_i64().unwrap_or(0)).collect()).unwrap_or_default()
}

pub fn fmt_shape(dtype: &str, dims: &[i64]) -> String {
    format!("{dtype}[{}]", dims.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(","))
}

/// A kernel's int args = every argument's dims (in argument order) then its int attributes.
pub fn split_ints(ints: &[i64], ranks: &[i64]) -> (Vec<Vec<i64>>, Vec<i64>) {
    let mut shapes = Vec::new();
    let mut at = 0usize;
    for &r in ranks {
        let r = r.max(0) as usize;
        let end = (at + r).min(ints.len());
        shapes.push(ints[at.min(ints.len())..end].to_vec());
        at += r;
    }
    (shapes, ints[at.min(ints.len())..].to_vec())
}

/// "f32[1,128] f32[128,64] -> f32[1,64] {attrs}" for one kernel instance (op_info = [op, name, dev, nin, ranks,
/// dtypes]).
pub fn signature(op_info: &Value, ints: &[i64]) -> String {
    let nin = op_info[3].as_i64().unwrap_or(0).max(0) as usize;
    let ranks = ints_of(&op_info[4]);
    let dtypes: Vec<String> =
        op_info[5].as_array().map(|a| a.iter().map(|x| x.as_str().unwrap_or("?").to_string()).collect()).unwrap_or_default();
    let (shapes, attrs) = split_ints(ints, &ranks);
    let args: Vec<String> = shapes
        .iter()
        .enumerate()
        .map(|(i, s)| fmt_shape(dtypes.get(i).map(String::as_str).unwrap_or("?"), s))
        .collect();
    let nin = nin.min(args.len());
    let mut sig = format!("{} -> {}", args[..nin].join(" "), args[nin..].join(" "));
    if !attrs.is_empty() {
        sig += &format!(" {{{}}}", attrs.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(","));
    }
    sig
}

type Tensor = (String, Vec<i64>);

/// (inputs, outputs) of a signature as (dtype, dims); None when a dim is not an int (Python raises there).
fn sig_tensors(sig: &str) -> Option<(Vec<Tensor>, Vec<Tensor>)> {
    let parse = |part: &str| -> Option<Vec<Tensor>> {
        let mut out = Vec::new();
        for a in part.split_whitespace() {
            if !a.contains('[') || !a.ends_with(']') {
                continue;
            }
            let i = a.find('[').unwrap();
            let dims = &a[i + 1..a.len() - 1];
            let mut d = Vec::new();
            for x in dims.split(',').filter(|x| !x.is_empty()) {
                d.push(x.parse::<i64>().ok()?);
            }
            out.push((a[..i].to_string(), d));
        }
        Some(out)
    };
    let body = sig.split(" {").next().unwrap_or("");
    match body.split_once(" -> ") {
        None => Some((vec![], vec![])),
        Some((ins, outs)) => Some((parse(ins)?, parse(outs)?)),
    }
}

/// QK^T + PV FLOPs of the attention kernels (see the Python docstring).
fn attention_flops(name: &str, sig: &str) -> Option<f64> {
    let (ins, outs) = sig_tensors(sig)?;
    if name.contains("attention_window") {
        let attrs_part = sig.split('{').nth(1)?.trim_end_matches('}');
        let attrs: Option<Vec<i64>> = attrs_part.split(',').map(|a| a.parse::<i64>().ok()).collect();
        let attrs = attrs?;
        let o = outs.first()?;
        let (s_rows, width) = (*o.1.first()?, *o.1.last()?);
        let win = (*attrs.last()?).min(s_rows);
        return Some(4.0 * s_rows as f64 * win as f64 * width as f64);
    }
    if name.contains("attention_gqa") || name.contains("attention_causal") {
        let q = ins.first()?;
        let (t, width) = (*q.1.first()?, *q.1.last()?);
        let c = *ins.get(1)?.1.first()?;
        let keys = if t == 1 { c as f64 } else { c as f64 - (t - 1) as f64 / 2.0 };
        return Some(4.0 * t as f64 * keys * width as f64);
    }
    None
}

/// Qwen3-ASR audio CNN FLOPs (3 stride-2 3x3 convs then a GEMM).
fn audio_cnn_flops(sig: &str) -> Option<f64> {
    let (ins, _) = sig_tensors(sig)?;
    let d0 = &ins.first()?.1;
    if d0.len() != 3 {
        return None;
    }
    let (n, mut h, mut w) = (d0[0], d0[1], d0[2]);
    let mut total = 0.0f64;
    for wi in [1usize, 3, 5] {
        let d = &ins.get(wi)?.1;
        if d.len() != 4 {
            return None;
        }
        let (co, kh, kw, ci) = (d[0], d[1], d[2], d[3]);
        h = (h + 1).div_euclid(2);
        w = (w + 1).div_euclid(2);
        total += 2.0 * n as f64 * h as f64 * w as f64 * co as f64 * kh as f64 * kw as f64 * ci as f64;
    }
    let d7 = &ins.get(7)?.1;
    if d7.len() != 2 {
        return None;
    }
    total += 2.0 * n as f64 * w as f64 * d7[0] as f64 * d7[1] as f64;
    Some(total)
}

const MATMUL_LIKE: [&str; 5] = ["gemm", "gemv", "conv1d", "conv2d", "dwconv"];

/// Arithmetic FLOPs (2 per multiply-add) of one GEMM / GEMV / conv / attention kernel instance, else None.
pub fn flops_of(name: &str, sig: &str) -> Option<f64> {
    if name.contains("attention") {
        return attention_flops(name, sig);
    }
    if name.starts_with("audio_cnn") {
        return audio_cnn_flops(sig);
    }
    if !MATMUL_LIKE.iter().any(|t| name.contains(t)) || name.contains("gather") || name.contains("im2col") {
        return None;
    }
    if name.contains("wino") {
        return None;
    }
    let parts: Vec<&str> = sig.split(" -> ").collect();
    if parts.len() != 2 {
        return None;
    }
    let (ins, outs) = (parts[0], parts[1]);
    let mut shapes: Vec<Vec<i64>> = Vec::new();
    for a in ins.split_whitespace() {
        let (i, j) = (a.find('[')?, a.find(']')?);
        if j < i + 1 {
            return None;
        }
        let mut d = Vec::new();
        for x in a[i + 1..j].split(',').filter(|x| !x.is_empty()) {
            d.push(x.parse::<i64>().ok()?);
        }
        shapes.push(d);
    }
    let first_out = outs.split_whitespace().next()?;
    let inner = first_out.split('[').nth(1)?.split(']').next()?;
    let mut out: Vec<i64> = Vec::new();
    for x in inner.split(',') {
        out.push(x.parse::<i64>().ok()?);
    }
    if shapes.len() < 2 || out.is_empty() {
        return None;
    }
    if name.contains("splitk") && out.len() == 3 {
        out.remove(0);
    }
    let channel_first = name.contains("conv1d") && !name.contains("_lc") && name.ends_with("_cpu");
    let mut rows: i64 = if channel_first { *out.last().unwrap() } else { 1 };
    if !channel_first {
        for d in &out[..out.len() - 1] {
            rows *= d;
        }
    }
    let mut wi = 1usize;
    if name.starts_with("rmsnorm_gemm") && shapes.len() > 2 {
        wi = if name.contains("_ss") && shapes.len() > 3 { 3 } else { 2 };
    }
    let mut w: i64 = 1;
    for d in &shapes[wi] {
        w *= d;
    }
    Some(2.0 * rows as f64 * w as f64)
}

fn dtype_bytes(dt: &str) -> i64 {
    match dt {
        "f64" | "i64" | "u64" => 8,
        "f32" | "i32" | "u32" => 4,
        "f16" | "bf16" | "i16" | "u16" => 2,
        "i8" | "u8" | "bool" => 1,
        _ => 4,
    }
}

fn nbytes(t: &Tensor) -> i64 {
    let mut n = dtype_bytes(&t.0);
    for d in &t.1 {
        n *= d;
    }
    n
}

/// Compulsory DRAM traffic of one kernel instance (operands read once, results written once; gathers read only the
/// rows they output; an op's trailing scratch results excluded). `scratch`: kernel name -> scratch result count (the
/// Python op registry's `KERNEL_OPS[name].scratch`, provided by the engine).
pub fn bytes_of(name: &str, sig: &str, scratch: &HashMap<String, i64>) -> Option<f64> {
    let (ins, mut outs) = sig_tensors(sig)?;
    if ins.is_empty() && outs.is_empty() {
        return None;
    }
    let k = *scratch.get(name).unwrap_or(&0);
    if k > 0 && outs.len() as i64 > k {
        outs.truncate(outs.len() - k as usize);
    }
    if name.contains("embedding") || name.contains("gather") {
        let small: i64 = ins.iter().map(nbytes).filter(|b| *b <= 8 * 1024 * 1024).sum();
        return Some((small + 2 * outs.iter().map(nbytes).sum::<i64>()) as f64);
    }
    Some((ins.iter().map(nbytes).sum::<i64>() + outs.iter().map(nbytes).sum::<i64>()) as f64)
}

/// The built-in device peaks (analysis.DEVICE_PEAKS), used when perf/device_peaks.json has no entry.
fn builtin_peaks(device: &str) -> Option<Value> {
    let (bw, fl, src) = match device {
        "mac-gpu" => (335e9, 9.8e12, "research-kernels.md (M2 Max)"),
        "mac-cpu" => (116e9, 2.4e12, "research-kernels.md (M2 Max, AMX f16 via BNNS)"),
        "iphone-gpu" => (110e9, 9.0e12, "estimate (decode / LM head ~105 GB/s; tensor-op GEMM ~8 TF/s)"),
        "iphone-cpu" => (90e9, 1.0e12, "estimate"),
        _ => return None,
    };
    Some(json!({"bw": fv(bw), "flops": fv(fl), "source": src}))
}

/// Peaks for a device key ("mac-gpu") or label ("Mac GPU"): <root>/perf/device_peaks.json first, then the built-ins.
pub fn device_peaks(device: Option<&str>, root: &Path) -> Option<Value> {
    let key = device.unwrap_or("").trim().to_lowercase().replace(' ', "-");
    if let Ok(text) = std::fs::read_to_string(root.join("perf").join("device_peaks.json")) {
        if let Ok(Value::Object(m)) = serde_json::from_str::<Value>(&text) {
            if let Some(v) = m.get(&key) {
                return Some(v.clone());
            }
        }
    }
    builtin_peaks(&key)
}

fn num(v: &Value) -> f64 {
    v.as_f64().unwrap_or(0.0)
}

/// Adds gbytes / gbs / sol_ms / sol_pct / headroom_ms / bound to every row with a byte count (`_bytes`).
pub fn add_speed_of_light(table: &mut [Map<String, Value>], peaks: Option<&Value>) {
    let Some(p) = peaks else { return };
    let (bw, flops) = (num(&p["bw"]), num(&p["flops"]));
    for r in table.iter_mut() {
        let b = match r.get("_bytes") {
            Some(v) if !v.is_null() => num(v),
            _ => continue,
        };
        let f = r.get("gflop").map(num).filter(|x| *x != 0.0).unwrap_or(0.0) * 1e9;
        let (t_mem, t_cmp) = (b / bw, f / flops);
        let sol = t_mem.max(t_cmp) * 1e3;
        r.insert("gbytes".into(), fv(b / 1e9));
        let total = r.get("total_ms").map(num).unwrap_or(0.0);
        if total != 0.0 {
            r.insert("gbs".into(), fv(b / (total * 1e-3) / 1e9));
            r.insert("sol_ms".into(), fv(sol));
            r.insert("sol_pct".into(), fv(100.0 * sol / total));
            let h = total - sol;
            r.insert("headroom_ms".into(), fv(if h > 0.0 { h } else { 0.0 }));
        }
        r.insert("bound".into(), json!(if t_cmp > t_mem { "compute" } else { "memory" }));
    }
}

/// Total length of the union of [t0, t1) intervals.
pub fn union_ns(intervals: impl IntoIterator<Item = (i64, i64)>) -> i64 {
    let mut iv: Vec<(i64, i64)> = intervals.into_iter().filter(|i| i.1 > i.0).collect();
    iv.sort();
    let (mut total, mut end): (i64, Option<i64>) = (0, None);
    for (t0, t1) in iv {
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

/// analysis.percentiles as a JSON object ({"n": 0} when empty).
pub fn percentiles(xs: &[f64]) -> Value {
    match stats::percentiles(xs) {
        None => json!({"n": 0}),
        Some([med, p10, p90, mn, mx]) => {
            json!({"median": fv(med), "p10": fv(p10), "p90": fv(p90), "min": fv(mn), "max": fv(mx), "n": xs.len()})
        }
    }
}

/// Max over time of the sum of live aligned sizes (mirrors planLowerBound).
pub fn plan_lower_bound(buffers: &[Value], align: i64) -> i64 {
    let mut events: std::collections::BTreeMap<i64, i64> = std::collections::BTreeMap::new();
    for b in buffers {
        let v = ints_of(b);
        if v.len() < 3 {
            continue;
        }
        let (size, start, end) = (v[0], v[1], v[2]);
        let a = (size + align - 1).div_euclid(align) * align;
        *events.entry(start).or_insert(0) += a;
        *events.entry(end + 1).or_insert(0) -= a;
    }
    let (mut live, mut peak) = (0i64, 0i64);
    for (_, d) in events {
        live += d;
        peak = peak.max(live);
    }
    peak
}

// --------------------------------------------------------------------------------- lokinfer: raw -> run

/// One kernel instance (call, kernel) with derived times.
#[derive(Clone, Debug)]
pub struct Instance {
    pub call: Value,
    pub op: Option<Value>,
    pub name: String,
    pub device: String,
    pub time_ns: i64,
    pub cpu_ns: i64,
    pub wait_ns: i64,
    pub sig: String,
    pub torch: bool,
    pub category: Option<String>,
}

fn ops_index(raw: &Value) -> HashMap<String, Value> {
    let mut m = HashMap::new();
    if let Some(a) = raw["ops"].as_array() {
        for o in a {
            m.insert(o[0].to_string(), o.clone());
        }
    }
    m
}

fn op_info(ops: &HashMap<String, Value>, op: &Value) -> Value {
    ops.get(&op.to_string())
        .cloned()
        .unwrap_or_else(|| json!([op, format!("op{}", op), "cpu", 0, [], []]))
}

pub fn kernel_instances(raw: &Value) -> Vec<Instance> {
    let ops = ops_index(raw);
    let mut rows = Vec::new();
    for call in raw["calls"].as_array().into_iter().flatten() {
        for k in call["kernels"].as_array().into_iter().flatten() {
            let (op, t0, t1, g0, g1) = (&k[0], k[1].as_i64().unwrap_or(0), k[2].as_i64().unwrap_or(0),
                                        k[3].as_i64().unwrap_or(-1), k[4].as_i64().unwrap_or(-1));
            let ints = ints_of(&k[5]);
            let wait = k.get(6).and_then(Value::as_i64).unwrap_or(0);
            let info = op_info(&ops, op);
            let dev = info[2].as_str().unwrap_or("cpu").to_string();
            let gpu_ns = if g0 >= 0 && g1 >= g0 { Some(g1 - g0) } else { None };
            let cpu_ns = t1 - t0;
            let time_ns = if dev == "gpu" { gpu_ns.unwrap_or(cpu_ns) } else { cpu_ns };
            rows.push(Instance {
                call: call["call"].clone(),
                op: Some(op.clone()),
                name: info[1].as_str().unwrap_or("").to_string(),
                device: dev,
                time_ns,
                cpu_ns,
                wait_ns: wait,
                sig: signature(&info, &ints),
                torch: false,
                category: None,
            });
        }
    }
    rows
}

/// A grouping key of `aggregate`.
pub enum Key {
    Name,
    NameSig,
    Op,
}

fn key_of(r: &Instance, k: &Key) -> String {
    match k {
        Key::Name => r.name.clone(),
        Key::NameSig => format!("{}\u{0}{}", r.name, r.sig),
        Key::Op => r.op.as_ref().map(|o| o.to_string()).unwrap_or_default(),
    }
}

/// Python's builtin sum() of floats (Neumaier-compensated since CPython 3.12).
fn pysum(xs: impl IntoIterator<Item = f64>) -> f64 {
    stats::py_sum(xs)
}

/// Per-key table (see analysis.aggregate). Rows keep the internal `_bytes` until `add_speed_of_light` + removal.
pub fn aggregate(rows: &[Instance], key: Key, ncalls: usize, e2e_ns: f64, scratch: &HashMap<String, i64>) -> Vec<Map<String, Value>> {
    let mut order: Vec<String> = Vec::new();
    let mut groups: HashMap<String, Vec<&Instance>> = HashMap::new();
    for r in rows {
        let k = key_of(r, &key);
        groups.entry(k.clone()).or_insert_with(|| {
            order.push(k.clone());
            Vec::new()
        });
        groups.get_mut(&k).unwrap().push(r);
    }
    let nc = ncalls.max(1) as f64;
    let mut out = Vec::new();
    for k in order {
        let rs = &groups[&k];
        let times: Vec<i64> = rs.iter().map(|r| r.time_ns).collect();
        let tsum: i64 = times.iter().sum();
        let total = tsum as f64 / nc;
        let first = rs[0];
        let tf: Vec<f64> = times.iter().map(|t| *t as f64).collect();
        let mut row = Map::new();
        row.insert("name".into(), json!(first.name));
        row.insert("device".into(), json!(first.device));
        row.insert("calls".into(), fv(rs.len() as f64 / nc));
        row.insert("total_ms".into(), fv(total / 1e6));
        row.insert("mean_us".into(), fv(stats::fmean(&tf) / 1e3));
        row.insert("min_us".into(), fv(*times.iter().min().unwrap() as f64 / 1e3));
        row.insert("max_us".into(), fv(*times.iter().max().unwrap() as f64 / 1e3));
        row.insert("pct".into(), fv(if e2e_ns != 0.0 { 100.0 * total / e2e_ns } else { 0.0 }));
        let cat = first.category.clone().unwrap_or_else(|| category(&first.name, first.torch).to_string());
        row.insert("category".into(), json!(cat));
        if first.device == "gpu" {
            let enc: Vec<f64> = rs.iter().map(|r| (r.cpu_ns - r.wait_ns) as f64).collect();
            let wait: Vec<f64> = rs.iter().map(|r| r.wait_ns as f64).collect();
            row.insert("encode_us".into(), fv(stats::fmean(&enc) / 1e3));
            row.insert("wait_us".into(), fv(stats::fmean(&wait) / 1e3));
        }
        let with_sig: Vec<&&Instance> = rs.iter().filter(|r| !r.sig.is_empty()).collect();
        let fl: Vec<Option<f64>> = with_sig.iter().map(|r| flops_of(&r.name, &r.sig)).collect();
        if !fl.is_empty() && fl.iter().all(Option::is_some) && tsum != 0 {
            let s = pysum(fl.iter().map(|x| x.unwrap()));
            row.insert("gflop".into(), fv(s / nc / 1e9));
            row.insert("tflops".into(), fv(s / (tsum as f64 * 1e-9) / 1e12));
        }
        let by: Vec<Option<f64>> = with_sig.iter().map(|r| bytes_of(&r.name, &r.sig, scratch)).collect();
        if !by.is_empty() && by.iter().all(Option::is_some) {
            row.insert("_bytes".into(), fv(pysum(by.iter().map(|x| x.unwrap())) / nc));
        }
        let mut sigs: Vec<String> = rs.iter().filter(|r| !r.sig.is_empty()).map(|r| r.sig.clone()).collect();
        sigs.sort();
        sigs.dedup();
        row.insert("shapes".into(), json!(sigs.iter().take(12).collect::<Vec<_>>()));
        row.insert("num_shapes".into(), json!(sigs.len()));
        if first.op.is_some() {
            let mut ops: Vec<Value> = rs.iter().filter_map(|r| r.op.clone()).collect();
            sort_values(&mut ops);
            ops.dedup();
            ops.truncate(64);
            row.insert("ops".into(), Value::Array(ops));
        }
        out.push(row);
    }
    out.sort_by(|a, b| num(&b["total_ms"]).partial_cmp(&num(&a["total_ms"])).unwrap());
    out
}

/// Python's ordering of ints (or strings) in `sorted({...})`.
fn sort_values(v: &mut [Value]) {
    v.sort_by(|a, b| match (a.as_f64(), b.as_f64()) {
        (Some(x), Some(y)) => x.partial_cmp(&y).unwrap(),
        _ => a.to_string().cmp(&b.to_string()),
    });
}

pub fn category_table(kernels: &[Map<String, Value>], e2e_ms: f64) -> Vec<Value> {
    let mut order: Vec<String> = Vec::new();
    let mut acc: HashMap<String, (f64, f64, i64)> = HashMap::new();
    for k in kernels {
        let c = k["category"].as_str().unwrap_or("other").to_string();
        let a = acc.entry(c.clone()).or_insert_with(|| {
            order.push(c.clone());
            (0.0, 0.0, 0)
        });
        a.0 += num(&k["total_ms"]);
        a.1 += num(&k["calls"]);
        a.2 += 1;
    }
    let mut rows: Vec<Value> = order
        .iter()
        .map(|c| {
            let (t, n, k) = acc[c];
            json!({"category": c, "total_ms": fv(t), "calls": fv(n), "kernels": k,
                   "pct": fv(if e2e_ms != 0.0 { 100.0 * t / e2e_ms } else { 0.0 })})
        })
        .collect();
    rows.sort_by(|a, b| num(&b["total_ms"]).partial_cmp(&num(&a["total_ms"])).unwrap());
    rows
}

/// Lanes for one call: host thread (CPU kernels, GPU encodes, syncs) and GPU (timestamped kernels).
pub fn timeline(raw: &Value, call: &Value) -> Value {
    let ops = ops_index(raw);
    let mut ev: Vec<Value> = Vec::new();
    for k in call["kernels"].as_array().into_iter().flatten() {
        let (op, t0, t1, g0, g1) = (&k[0], k[1].as_i64().unwrap_or(0), k[2].as_i64().unwrap_or(0),
                                    k[3].as_i64().unwrap_or(-1), k[4].as_i64().unwrap_or(-1));
        let wait = k.get(6).and_then(Value::as_i64).unwrap_or(0);
        let info = op_info(&ops, op);
        let sig = signature(&info, &ints_of(&k[5]));
        let name = info[1].clone();
        if info[2].as_str() == Some("gpu") {
            if wait > 0 {
                ev.push(json!({"lane": "CPU: sync", "name": "wait in-flight segment", "t0": t0, "t1": t0 + wait, "op": op}));
            }
            ev.push(json!({"lane": "CPU: encode", "name": name, "t0": t0 + wait, "t1": t1, "op": op, "sig": sig}));
            if g0 >= 0 && g1 >= g0 {
                ev.push(json!({"lane": "GPU", "name": name, "t0": g0, "t1": g1, "op": op, "sig": sig}));
            }
        } else {
            ev.push(json!({"lane": "CPU: kernels", "name": name, "t0": t0, "t1": t1, "op": op, "sig": sig}));
        }
    }
    for e in call["events"].as_array().into_iter().flatten() {
        let (t0, t1) = (e[2].as_i64().unwrap_or(0), e[3].as_i64().unwrap_or(0));
        ev.push(json!({"lane": "CPU: sync", "name": e[1], "t0": t0, "t1": if t1 >= 0 { t1 } else { t0 }, "op": e[0]}));
    }
    let lanes: Vec<&str> = ["CPU: kernels", "CPU: encode", "CPU: sync", "GPU"]
        .into_iter()
        .filter(|l| ev.iter().any(|e| e["lane"].as_str() == Some(l)))
        .collect();
    json!({"call": call["call"], "total_ns": call["total_ns"], "lanes": lanes, "events": ev})
}

pub fn memory_summary(call: &Value) -> Value {
    let mut plans: Vec<Value> = Vec::new();
    let mut allocs: Vec<Value> = Vec::new();
    for m in call["memory"].as_array().into_iter().flatten() {
        if m["kind"].as_str() == Some("plan") {
            let bufs = m["buffers"].as_array().cloned().unwrap_or_default();
            let total = m["total"].as_i64().unwrap_or(0);
            let lb = if bufs.is_empty() { 0 } else { plan_lower_bound(&bufs, m["align"].as_i64().unwrap_or(1)) };
            plans.push(json!({"op": m["op"], "pool": m.get("pool").cloned().unwrap_or(json!(0)), "total": m["total"],
                              "arena": m["arena"], "align": m["align"], "num_buffers": bufs.len(), "lower_bound": lb,
                              "efficiency": fv(if total != 0 { lb as f64 / total as f64 } else { 1.0 }),
                              "buffers": bufs}));
        } else {
            allocs.push(m.clone());
        }
    }
    let mut pool_order: Vec<String> = Vec::new();
    let mut pools: HashMap<String, (i64, i64)> = HashMap::new();
    for p in &plans {
        let k = p["pool"].to_string();
        let q = pools.entry(k.clone()).or_insert_with(|| {
            pool_order.push(k.clone());
            (0, 0)
        });
        q.0 = q.0.max(p["total"].as_i64().unwrap_or(0));
        q.1 = q.1.max(p["arena"].as_i64().unwrap_or(0));
    }
    let arena: i64 = pool_order.iter().map(|k| pools[k].1).sum();
    let planned: i64 = pool_order.iter().map(|k| pools[k].0).sum();
    let alloc: i64 = allocs.iter().map(|a| a["bytes"].as_i64().unwrap_or(0)).sum();
    json!({"plans": plans, "allocs": allocs, "arena_bytes": arena, "planned_bytes": planned, "alloc_bytes": alloc})
}

/// Total GPU ns per Metal function from the per-dispatch end stamps (profile level 2), in first-seen order.
pub fn dispatch_times(raw: &Value) -> Vec<(String, f64)> {
    let mut order: Vec<String> = Vec::new();
    let mut out: HashMap<String, f64> = HashMap::new();
    for call in raw["calls"].as_array().into_iter().flatten() {
        let mut begin: HashMap<String, i64> = HashMap::new();
        for k in call["kernels"].as_array().into_iter().flatten() {
            if let Some(g0) = k.get(3).and_then(Value::as_i64) {
                if g0 >= 0 {
                    begin.insert(k[0].to_string(), g0);
                }
            }
        }
        let mut prev: HashMap<String, i64> = HashMap::new();
        for d in call["dispatches"].as_array().into_iter().flatten() {
            let a = d.as_array().cloned().unwrap_or_default();
            if a.len() < 10 || a[9].as_i64().unwrap_or(-1) < 0 {
                continue;
            }
            let (op, fun, end) = (a[0].to_string(), a[1].as_str().unwrap_or("").to_string(), a[9].as_i64().unwrap());
            let start = prev.get(&op).or_else(|| begin.get(&op)).copied();
            if let Some(s) = start {
                if end >= s {
                    if !out.contains_key(&fun) {
                        order.push(fun.clone());
                    }
                    *out.entry(fun).or_insert(0.0) += (end - s) as f64;
                }
            }
            prev.insert(op, end);
        }
    }
    order.into_iter().map(|f| {
        let v = out[&f];
        (f, v)
    }).collect()
}

pub fn dispatch_table(raw: &Value) -> Vec<Value> {
    let ops = ops_index(raw);
    let ncalls = raw["calls"].as_array().map(|a| a.len()).unwrap_or(0).max(1) as f64;
    struct Acc {
        dispatches: i64,
        kernels: Vec<String>,
        grids: Vec<String>,
    }
    let mut order: Vec<String> = Vec::new();
    let mut acc: HashMap<String, Acc> = HashMap::new();
    for call in raw["calls"].as_array().into_iter().flatten() {
        for d in call["dispatches"].as_array().into_iter().flatten() {
            let a = d.as_array().cloned().unwrap_or_default();
            if a.len() < 9 {
                continue;
            }
            let fun = a[1].as_str().unwrap_or("").to_string();
            let e = acc.entry(fun.clone()).or_insert_with(|| {
                order.push(fun.clone());
                Acc { dispatches: 0, kernels: vec![], grids: vec![] }
            });
            e.dispatches += 1;
            let kname = ops.get(&a[0].to_string()).map(|o| o[1].as_str().unwrap_or("").to_string())
                .unwrap_or_else(|| a[0].to_string());
            if !e.kernels.contains(&kname) {
                e.kernels.push(kname);
            }
            if e.grids.len() < 6 {
                let unit = if a[8].as_i64().unwrap_or(0) != 0 || a[8].as_bool() == Some(true) { "tg" } else { "threads" };
                let g = format!("{}x{}x{} {unit} of {}x{}x{}", a[2], a[3], a[4], a[5], a[6], a[7]);
                if !e.grids.contains(&g) {
                    e.grids.push(g);
                }
            }
        }
    }
    let times: HashMap<String, f64> = dispatch_times(raw).into_iter().collect();
    let mut out: Vec<Value> = order
        .iter()
        .map(|f| {
            let a = &acc[f];
            let mut k = a.kernels.clone();
            k.sort();
            let mut g = a.grids.clone();
            g.sort();
            let mut row = json!({"function": f, "dispatches": fv(a.dispatches as f64 / ncalls), "kernels": k, "grids": g});
            if let Some(t) = times.get(f) {
                row["total_ms"] = fv(t / ncalls / 1e6);
            }
            row
        })
        .collect();
    out.sort_by(|a, b| num(&b["dispatches"]).partial_cmp(&num(&a["dispatches"])).unwrap());
    out
}

/// 0-based line of the exec region header in the final IR.
pub fn ir_exec_line(final_ir: &str) -> Option<usize> {
    final_ir.lines().position(|l| {
        let s = l.trim_start();
        s.starts_with("exec(") || s.starts_with("exec ")
    })
}

/// Op counts of an IR text (kernels per name, views, allocs, syncs, constants).
pub fn ir_stats(text: &str) -> Value {
    static KRE: OnceLock<Regex> = OnceLock::new();
    static ORE: OnceLock<Regex> = OnceLock::new();
    let kre = KRE.get_or_init(|| Regex::new(r#"kernel "([^"]+)""#).unwrap());
    let ore = ORE.get_or_init(|| Regex::new(r"=\s*([a-z_]+(?:\.[a-z_]+)?)\b").unwrap());
    let mut kinds: Vec<(String, i64)> = Vec::new();
    let mut kernels: Vec<(String, i64)> = Vec::new();
    let bump = |v: &mut Vec<(String, i64)>, k: &str| {
        if let Some(e) = v.iter_mut().find(|e| e.0 == k) {
            e.1 += 1;
        } else {
            v.push((k.to_string(), 1));
        }
    };
    for line in python_splitlines(text) {
        if let Some(m) = kre.captures(line) {
            bump(&mut kinds, "kernel");
            bump(&mut kernels, &m[1]);
            continue;
        }
        if let Some(m) = ore.captures(line) {
            bump(&mut kinds, &m[1]);
        } else {
            let s = line.trim();
            if s.starts_with("sync") || s.starts_with("buffer.free") || s.starts_with("return") {
                let w = s.split_whitespace().next().unwrap_or("");
                bump(&mut kinds, w);
            }
        }
    }
    kernels.sort_by(|a, b| b.1.cmp(&a.1));
    let ops: Map<String, Value> = kinds.into_iter().map(|(k, v)| (k, json!(v))).collect();
    let ks: Map<String, Value> = kernels.into_iter().map(|(k, v)| (k, json!(v))).collect();
    json!({"ops": ops, "kernels": ks})
}

/// str.splitlines() on \n / \r\n (the IR texts use those).
fn python_splitlines(t: &str) -> impl Iterator<Item = &str> {
    t.lines()
}

/// An IR pass of the run: name, file (relative path, if written) and its text.
pub struct IrPass {
    pub name: String,
    pub file: Option<String>,
    pub text: String,
}

/// The run.json of a lokinfer profile (analysis.build_run). `meta`: id, model, ..., settings, files.
pub fn build_run(raw: &Value, meta: &Map<String, Value>, e2e_ms: &[f64], ir_passes: Option<&[IrPass]>,
                 scratch: &HashMap<String, i64>, root: &Path) -> Result<Value, String> {
    let all_calls = raw["calls"].as_array().cloned().unwrap_or_default();
    if all_calls.is_empty() {
        return Err("the profile recorded no calls".into());
    }
    let profiled: Vec<i64> = all_calls.iter().map(|c| c["total_ns"].as_i64().unwrap_or(0)).collect();
    let fastest = *profiled.iter().min().unwrap();
    let calls: Vec<Value> = if all_calls.len() >= 4 {
        all_calls.iter().filter(|c| (c["total_ns"].as_i64().unwrap_or(0) as f64) <= 1.05 * fastest as f64).cloned().collect()
    } else {
        all_calls.clone()
    };
    let mut raw_q = raw.clone();
    raw_q["calls"] = Value::Array(calls.clone());
    let ncalls = calls.len();
    let rows = kernel_instances(&raw_q);
    let profiled_ms: Vec<f64> = profiled.iter().map(|p| *p as f64 / 1e6).collect();
    let e2e = if e2e_ms.is_empty() { percentiles(&profiled_ms) } else { percentiles(e2e_ms) };
    let e2e_med = num(&e2e["median"]);
    let e2e_ns = e2e_med * 1e6;
    let mut kernels = aggregate(&rows, Key::Name, ncalls, e2e_ns, scratch);
    let mut by_shape = aggregate(&rows, Key::NameSig, ncalls, e2e_ns, scratch);
    let mut per_op = aggregate(&rows, Key::Op, ncalls, e2e_ns, scratch);
    let mut sorted_calls = calls.clone();
    sorted_calls.sort_by_key(|c| c["total_ns"].as_i64().unwrap_or(0));
    let med_call = sorted_calls[ncalls / 2].clone();
    let ops = ops_index(raw);
    let dev_of = |k: &Value| ops.get(&k[0].to_string()).and_then(|o| o[2].as_str()).unwrap_or("cpu").to_string();
    let gpu_busy: Vec<f64> = calls
        .iter()
        .map(|c| {
            union_ns(c["kernels"].as_array().into_iter().flatten().filter_map(|k| {
                let (g0, g1) = (k[3].as_i64().unwrap_or(-1), k[4].as_i64().unwrap_or(-1));
                if g0 >= 0 && g1 > g0 { Some((g0, g1)) } else { None }
            })) as f64
        })
        .collect();
    let cpu_kern: Vec<f64> = calls
        .iter()
        .map(|c| c["kernels"].as_array().into_iter().flatten().filter(|k| dev_of(k) == "cpu")
            .map(|k| k[2].as_i64().unwrap_or(0) - k[1].as_i64().unwrap_or(0)).sum::<i64>() as f64)
        .collect();
    let sync_wait: Vec<f64> = calls
        .iter()
        .map(|c| c["events"].as_array().into_iter().flatten().filter(|e| e[1].as_str() != Some("commit"))
            .map(|e| (e[3].as_i64().unwrap_or(0) - e[2].as_i64().unwrap_or(0)).max(0)).sum::<i64>() as f64)
        .collect();
    let inflight: Vec<f64> = calls
        .iter()
        .map(|c| c["kernels"].as_array().into_iter().flatten()
            .filter_map(|k| k.get(6).and_then(Value::as_i64)).sum::<i64>() as f64)
        .collect();
    let quiet_tot: Vec<f64> = calls.iter().map(|c| c["total_ns"].as_i64().unwrap_or(0) as f64).collect();
    let mk = med_call["kernels"].as_array().cloned().unwrap_or_default();
    let mut summary = Map::new();
    summary.insert("e2e_ms".into(), e2e.clone());
    summary.insert("profiled_ms".into(), percentiles(&profiled_ms));
    summary.insert("profile_overhead_pct".into(),
                   fv(if e2e_ns != 0.0 { 100.0 * (stats::median(&quiet_tot) / e2e_ns - 1.0) } else { 0.0 }));
    summary.insert("gpu_busy_ms".into(), fv(stats::fmean(&gpu_busy) / 1e6));
    summary.insert("cpu_kernel_ms".into(), fv(stats::fmean(&cpu_kern) / 1e6));
    summary.insert("sync_wait_ms".into(), fv(stats::fmean(&sync_wait) / 1e6));
    summary.insert("inflight_wait_ms".into(), fv(stats::fmean(&inflight) / 1e6));
    summary.insert("kernel_calls".into(), json!(mk.len()));
    summary.insert("gpu_kernels".into(), json!(mk.iter().filter(|k| dev_of(k) == "gpu").count()));
    summary.insert("dispatches".into(), json!(med_call["dispatches"].as_array().map(|a| a.len()).unwrap_or(0)));
    summary.insert("gpu_mode".into(), med_call.get("gpu_mode").cloned().unwrap_or(Value::Null));
    summary.insert("gpu_timestamps".into(), med_call.get("gpu_timestamps").cloned().unwrap_or(Value::Null));
    summary.insert("profiled_calls".into(), json!(profiled.len()));
    summary.insert("quiet_calls".into(), json!(ncalls));
    let enc: Vec<&Map<String, Value>> = kernels.iter().filter(|k| k.contains_key("encode_us")).collect();
    if !enc.is_empty() {
        let n = pysum(enc.iter().map(|k| num(&k["calls"])));
        let em = pysum(enc.iter().map(|k| num(&k["encode_us"]) * num(&k["calls"]))) / 1e3;
        summary.insert("encode_ms".into(), fv(em));
        summary.insert("encode_us_per_kernel".into(), fv(if n != 0.0 { 1e3 * em / n } else { 0.0 }));
    }
    let busy = num(&summary["gpu_busy_ms"]);
    if busy != 0.0 && e2e_med != 0.0 {
        summary.insert("gpu_utilization_pct".into(), fv(100.0 * busy / e2e_med));
        let idle = e2e_med - busy;
        summary.insert("gpu_idle_ms".into(), fv(if idle > 0.0 { idle } else { 0.0 }));
    }
    let peaks = device_peaks(meta.get("device").and_then(Value::as_str), root);
    for t in [&mut kernels, &mut by_shape, &mut per_op] {
        add_speed_of_light(t, peaks.as_ref());
        for r in t.iter_mut() {
            r.shift_remove("_bytes");
        }
    }
    if let Some(p) = &peaks {
        let sol = pysum(kernels.iter().map(|k| k.get("sol_ms").map(num).unwrap_or(0.0)));
        summary.insert("peaks".into(), p.clone());
        summary.insert("sol_ms".into(), fv(sol));
        if e2e_med != 0.0 {
            summary.insert("sol_pct".into(), fv(100.0 * sol / e2e_med));
        }
        let mut head: Vec<Value> = kernels
            .iter()
            .filter(|k| k.contains_key("headroom_ms"))
            .map(|k| json!({"name": k["name"], "headroom_ms": k["headroom_ms"], "sol_pct": k["sol_pct"], "bound": k["bound"]}))
            .collect();
        head.sort_by(|a, b| num(&b["headroom_ms"]).partial_cmp(&num(&a["headroom_ms"])).unwrap());
        head.truncate(15);
        summary.insert("headroom".into(), Value::Array(head));
    }
    let mut run = Map::new();
    run.insert("schema".into(), json!(SCHEMA));
    run.insert("kind".into(), json!("lokinfer"));
    for (k, v) in meta {
        run.insert(k.clone(), v.clone());
    }
    run.insert("summary".into(), Value::Object(summary));
    let cats = category_table(&kernels, e2e_med);
    run.insert("kernels".into(), Value::Array(kernels.into_iter().map(Value::Object).collect()));
    run.insert("kernels_by_shape".into(), Value::Array(by_shape.into_iter().map(Value::Object).collect()));
    run.insert("ops".into(), Value::Array(per_op.into_iter().map(Value::Object).collect()));
    run.insert("categories".into(), Value::Array(cats));
    run.insert("dispatches".into(), Value::Array(dispatch_table(&raw_q)));
    run.insert("memory".into(), memory_summary(&calls[0]));
    run.insert("timeline".into(), timeline(&raw_q, &med_call));
    if let Some(passes) = ir_passes {
        if !passes.is_empty() {
            let ps: Vec<Value> = passes
                .iter()
                .map(|p| json!({"name": p.name, "file": p.file, "stats": ir_stats(&p.text),
                                "lines": p.text.matches('\n').count()}))
                .collect();
            let el = ir_exec_line(&passes.last().unwrap().text);
            run.insert("ir".into(), json!({"passes": ps, "exec_line": el}));
        }
    }
    Ok(Value::Object(run))
}

// ------------------------------------------------------------------------------------- torch: raw -> run

/// run.json from per-op torch events (analysis.build_torch_run).
pub fn build_torch_run(events: &[Value], meta: &Map<String, Value>, e2e_ms: &[f64], ncalls: usize) -> Value {
    let mut rows = Vec::new();
    for e in events {
        let base = e["name"].as_str().unwrap_or("").to_string();
        let ecat = e.get("category").and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string);
        let name = match &ecat {
            Some(c) => format!("{base} @{c}"),
            None => base.clone(),
        };
        let dt = e["t1"].as_i64().unwrap_or(0) - e["t0"].as_i64().unwrap_or(0);
        let module = e.get("module").and_then(Value::as_str).filter(|s| !s.is_empty());
        let sig = format!("{}{}", module.map(|m| format!("{m}: ")).unwrap_or_default(),
                          e.get("shapes").and_then(Value::as_str).unwrap_or(""));
        rows.push(Instance {
            call: e["call"].clone(),
            op: None,
            name,
            device: e.get("device").and_then(Value::as_str).unwrap_or("cpu").to_string(),
            time_ns: dt,
            cpu_ns: dt,
            wait_ns: 0,
            sig,
            torch: true,
            category: Some(ecat.unwrap_or_else(|| category(&base, true).to_string())),
        });
    }
    let e2e = percentiles(e2e_ms);
    let e2e_med = num(&e2e["median"]);
    let empty = HashMap::new();
    let kernels = aggregate(&rows, Key::Name, ncalls, e2e_med * 1e6, &empty);
    let by_shape = aggregate(&rows, Key::NameSig, ncalls, e2e_med * 1e6, &empty);
    let mut call_ids: Vec<Value> = events.iter().map(|e| e["call"].clone()).collect();
    sort_values(&mut call_ids);
    call_ids.dedup();
    let mid = call_ids.get(call_ids.len() / 2).cloned().unwrap_or(json!(0));
    let tl: Vec<Value> = events
        .iter()
        .filter(|e| e["call"] == mid)
        .map(|e| {
            let lane = e.get("lane").or_else(|| e.get("device")).and_then(Value::as_str).unwrap_or("cpu");
            json!({"lane": format!("torch: {lane}"), "name": e["name"], "t0": e["t0"], "t1": e["t1"],
                   "sig": e.get("shapes").cloned().unwrap_or(json!(""))})
        })
        .collect();
    let tl_total = tl.iter().map(|e| e["t1"].as_i64().unwrap_or(0)).max().unwrap_or(0);
    let mut lanes: Vec<String> = tl.iter().map(|e| e["lane"].as_str().unwrap_or("").to_string()).collect();
    lanes.sort();
    lanes.dedup();
    let cpu_ms = pysum(rows.iter().map(|r| r.time_ns as f64)); // Python: sum of ints, exact here
    let cats = category_table(&kernels, e2e_med);
    let mut run = Map::new();
    run.insert("schema".into(), json!(SCHEMA));
    run.insert("kind".into(), json!("torch"));
    for (k, v) in meta {
        run.insert(k.clone(), v.clone());
    }
    run.insert("summary".into(), json!({"e2e_ms": e2e,
        "kernel_calls": events.iter().filter(|e| e["call"] == mid).count(), "profiled_calls": ncalls,
        "cpu_kernel_ms": fv(cpu_ms / ncalls.max(1) as f64 / 1e6)}));
    run.insert("kernels".into(), Value::Array(kernels.into_iter().map(Value::Object).collect()));
    run.insert("kernels_by_shape".into(), Value::Array(by_shape.into_iter().map(Value::Object).collect()));
    run.insert("categories".into(), Value::Array(cats));
    run.insert("timeline".into(), json!({"call": mid, "total_ns": tl_total, "lanes": lanes, "events": tl}));
    Value::Object(run)
}

// --------------------------------------------------------------------------------------------------- compare

fn label(r: &Value) -> String {
    let g = |k: &str| crate::pyfmt::py_str(r.get(k).unwrap_or(&Value::Null));
    let gs = |k: &str| r.get(k).map(crate::pyfmt::py_str).unwrap_or_default();
    format!("{} {} {} {} ({})", g("kind"), g("model"), gs("case"), gs("device"), gs("id")).trim().to_string()
}

fn ratio(x: Option<f64>, y: Option<f64>) -> Value {
    match (x, y) {
        (Some(x), Some(y)) if x != 0.0 => fv(y / x),
        _ => Value::Null,
    }
}

/// Side-by-side of two runs (ratios b / a). Rows of equal size keep a deterministic order (a's names, then b's
/// new ones), where Python's set iteration makes its own tie order vary between processes.
pub fn compare_runs(a: &Value, b: &Value) -> Value {
    let (sa, sb) = (&a["summary"]["e2e_ms"], &b["summary"]["e2e_ms"]);
    let (ma, mb) = (sa.get("median").and_then(Value::as_f64), sb.get("median").and_then(Value::as_f64));
    let mut out = Map::new();
    out.insert("a".into(), json!(label(a)));
    out.insert("b".into(), json!(label(b)));
    out.insert("e2e".into(), json!({"a_ms": sa.get("median").cloned().unwrap_or(Value::Null),
                                    "b_ms": sb.get("median").cloned().unwrap_or(Value::Null), "ratio": ratio(ma, mb)}));
    let index = |r: &Value, key: &str| -> Vec<(String, Value)> {
        r.get(if key == "category" { "categories" } else { "kernels" })
            .and_then(Value::as_array)
            .map(|v| v.iter().map(|x| (x[key].as_str().unwrap_or("").to_string(), x.clone())).collect())
            .unwrap_or_default()
    };
    let union = |x: &[(String, Value)], y: &[(String, Value)]| -> Vec<String> {
        let mut u: Vec<String> = Vec::new();
        for (k, _) in x.iter().chain(y.iter()) {
            if !u.contains(k) {
                u.push(k.clone());
            }
        }
        u
    };
    let find = |v: &[(String, Value)], k: &str| v.iter().rev().find(|e| e.0 == k).map(|e| e.1.clone());
    let (ca, cb) = (index(a, "category"), index(b, "category"));
    let mut cats: Vec<Value> = union(&ca, &cb)
        .into_iter()
        .map(|c| {
            let x = find(&ca, &c);
            let y = find(&cb, &c);
            let g = |o: &Option<Value>, k: &str| o.as_ref().and_then(|v| v.get(k)).and_then(Value::as_f64).unwrap_or(0.0);
            json!({"category": c, "a_ms": fv(g(&x, "total_ms")), "b_ms": fv(g(&y, "total_ms")),
                   "a_calls": fv(g(&x, "calls")), "b_calls": fv(g(&y, "calls")),
                   "ratio": ratio(Some(g(&x, "total_ms")), Some(g(&y, "total_ms")))})
        })
        .collect();
    cats.sort_by(|p, q| {
        let m = |r: &Value| num(&r["a_ms"]).max(num(&r["b_ms"]));
        m(q).partial_cmp(&m(p)).unwrap()
    });
    out.insert("categories".into(), Value::Array(cats));
    let (ka, kb) = (index(a, "name"), index(b, "name"));
    let mut matched = 0usize;
    let mut rows: Vec<Value> = union(&ka, &kb)
        .into_iter()
        .map(|n| {
            let x = find(&ka, &n);
            let y = find(&kb, &n);
            if x.is_some() && y.is_some() {
                matched += 1;
            }
            let cat = x.as_ref().or(y.as_ref()).map(|v| v["category"].clone()).unwrap_or(Value::Null);
            let f = |o: &Option<Value>, k: &str| o.as_ref().map(|v| v[k].clone()).unwrap_or(Value::Null);
            let r = if x.is_some() && y.is_some() {
                ratio(x.as_ref().unwrap()["total_ms"].as_f64(), y.as_ref().unwrap()["total_ms"].as_f64())
            } else {
                Value::Null
            };
            json!({"name": n, "category": cat, "a_ms": f(&x, "total_ms"), "b_ms": f(&y, "total_ms"),
                   "a_calls": f(&x, "calls"), "b_calls": f(&y, "calls"), "ratio": r})
        })
        .collect();
    rows.sort_by(|p, q| {
        let m = |r: &Value| r["a_ms"].as_f64().unwrap_or(0.0).max(r["b_ms"].as_f64().unwrap_or(0.0));
        m(q).partial_cmp(&m(p)).unwrap()
    });
    out.insert("kernels".into(), Value::Array(rows));
    out.insert("kernels_matched".into(), json!(matched));
    Value::Object(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Expected values: python/lokinfer/prof/analysis.py on the same inputs.
    #[test]
    fn categories() {
        for (n, torch, c) in [("gemv_q4_f16_gpu", false, "matmul"), ("upsample_f32", false, "signal"),
                              ("upsample_conv_x", false, "conv_transpose"), ("UpSample_x_upsample_convy", false, "conv_transpose"),
                              ("attention_rope_kv_opt", false, "attention"), ("foo", false, "other"),
                              ("conv1d_lc_res_f32_gpu", false, "conv"), ("stft_magphase_f32_cpu", false, "signal"),
                              ("aten::mm", true, "matmul"), ("aten::native_layer_norm", true, "norm"),
                              ("aten::cat", true, "layout"), ("aten::sin", true, "activation"), ("aten::add_", true, "elementwise")] {
            assert_eq!(category(n, torch), c, "{n}");
        }
    }

    #[test]
    fn flops_bytes() {
        let none = HashMap::new();
        assert_eq!(flops_of("gemm_f16_gpu", "f16[4,64] f16[128,64] -> f16[4,128]"), Some(65536.0));
        assert_eq!(flops_of("attention_gqa_f16", "f16[1,64] f16[100,64] -> f16[1,64]"), Some(25600.0));
        assert_eq!(flops_of("attention_causal_f16", "f16[8,64] f16[100,64] -> f16[8,64]"), Some(197632.0));
        assert_eq!(flops_of("relu_f16", "f16[4] -> f16[4]"), None);
        assert_eq!(bytes_of("gemv_f16", "f16[1,64] f16[128,64] -> f16[1,128]", &none), Some(16768.0));
    }

    #[test]
    fn helpers() {
        assert_eq!(union_ns([(0, 10), (5, 20), (30, 40), (40, 41)]), 31);
        let bufs = vec![json!([100, 0, 2, 0]), json!([50, 1, 3, 0]), json!([30, 3, 4, 0])];
        assert_eq!(plan_lower_bound(&bufs, 64), 192);
        let info = json!([1, "k", "gpu", 2, [2, 2, 2], ["f16", "f16", "f32"]]);
        assert_eq!(signature(&info, &[1, 64, 128, 64, 1, 128, 7, 9]), "f16[1,64] f16[128,64] -> f32[1,128] {7,9}");
        assert_eq!(crate::pyfmt::dumps(&percentiles(&[3.0, 1.0, 2.0, 10.0]), crate::pyfmt::JsonStyle::Default),
                   r#"{"median": 2.5, "p10": 1.0, "p90": 10.0, "min": 1.0, "max": 10.0, "n": 4}"#);
    }
}
