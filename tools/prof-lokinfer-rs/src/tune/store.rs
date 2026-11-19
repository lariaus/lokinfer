//! lokinfer/tune/store.py: the tuning results log (perf/tuning/<device>.jsonl, one JSON record per tuning run) and
//! the per-model tuned settings (models/<model>/runtime_options.json) that the runtime reads. Every function takes
//! the repo root.
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

use crate::pyfmt::{dumps, JsonStyle};

/// `platform.machine()` on these hosts ("arm64" on Apple silicon macOS).
pub fn host_machine() -> &'static str {
    match std::env::consts::ARCH {
        "aarch64" => "arm64",
        a => a,
    }
}

/// `datetime.datetime.now().isoformat(timespec="seconds")`.
pub fn now_iso() -> String {
    chrono::Local::now().format("%Y-%m-%dT%H:%M:%S").to_string()
}

/// The JSONL line (without the newline): `json.dumps({"at": at, "host": host, **entry})`.
pub fn record_line(at: &str, host: &str, entry: &Map<String, Value>) -> String {
    let mut m = Map::new();
    m.insert("at".into(), Value::String(at.into()));
    m.insert("host".into(), Value::String(host.into()));
    for (k, v) in entry {
        m.insert(k.clone(), v.clone());
    }
    dumps(&Value::Object(m), JsonStyle::Default)
}

pub fn tuning_log_path(root: &Path, device: &str) -> PathBuf {
    root.join("perf").join("tuning").join(format!("{device}.jsonl"))
}

/// Appends one record to <root>/perf/tuning/<device>.jsonl (stamped with the local time and the host).
pub fn record(root: &Path, device: &str, entry: &Map<String, Value>) -> std::io::Result<PathBuf> {
    let p = tuning_log_path(root, device);
    if let Some(d) = p.parent() {
        fs::create_dir_all(d)?;
    }
    let line = record_line(&now_iso(), host_machine(), entry);
    let mut f = fs::OpenOptions::new().create(true).append(true).open(&p)?;
    f.write_all(format!("{line}\n").as_bytes())?;
    Ok(p)
}

/// Every record of the device's log (empty when there is none).
pub fn history(root: &Path, device: &str) -> Result<Vec<Value>, String> {
    let p = tuning_log_path(root, device);
    if !p.exists() {
        return Ok(Vec::new());
    }
    let text = fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).map_err(|e| format!("{}: {e}", p.display())))
        .collect()
}

/// Writes one tuned setting into <root>/models/<model>/runtime_options.json for the device (with a '_why_<key>'
/// note), as `json.dumps(data, indent=1) + "\n"`.
pub fn apply_setting(root: &Path, model: &str, device: &str, key: &str, value: &str, why: &str)
                     -> Result<PathBuf, String> {
    let p = root.join("models").join(model).join("runtime_options.json");
    let mut data: Value = if p.exists() {
        let text = fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", p.display()))?
    } else {
        Value::Object(Map::new())
    };
    let obj = data.as_object_mut().ok_or_else(|| format!("{}: not a JSON object", p.display()))?;
    let entry = obj
        .entry(device.to_string())
        .or_insert_with(|| Value::Object(Map::new()))
        .as_object_mut()
        .ok_or_else(|| format!("{}: '{device}' is not a JSON object", p.display()))?;
    entry.insert(key.into(), Value::String(value.into()));
    entry.insert(format!("_why_{key}"), Value::String(why.into()));
    fs::write(&p, dumps(&data, JsonStyle::Indent(1)) + "\n").map_err(|e| format!("{}: {e}", p.display()))?;
    Ok(p)
}
