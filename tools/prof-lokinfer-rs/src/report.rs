//! report.py: the self-contained report.html of a run (the viewer app with the run and its IR files embedded). The
//! app is the Python tool's own python/lokinfer/prof/web/app.html (one shared asset).
use crate::pyfmt::{dumps, py_str, JsonStyle};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

const MARK: &str = "/*EMBEDDED_DATA*/null";

pub fn app_path() -> PathBuf {
    crate::paths::root().join("python").join("lokinfer").join("prof").join("web").join("app.html")
}

pub fn bundle(run_dir: &Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(run_dir.join("run.json")).map_err(|e| format!("{}: {e}", run_dir.display()))?;
    let run: Value = serde_json::from_str(&text).map_err(|e| format!("run.json: {e}"))?;
    let mut files = Map::new();
    for p in run["ir"]["passes"].as_array().into_iter().flatten() {
        if let Some(f) = p.get("file").and_then(Value::as_str).filter(|f| !f.is_empty()) {
            if let Ok(t) = std::fs::read_to_string(run_dir.join(f)) {
                files.insert(f.to_string(), json!(t));
            }
        }
    }
    Ok(json!({"run": run, "files": files}))
}

fn html(v: Option<&Value>) -> String {
    let s = match v {
        None | Some(Value::Null) | Some(Value::Bool(false)) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Number(n)) if n.as_f64() == Some(0.0) => String::new(),
        Some(x) => py_str(x),
    };
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

pub fn render(data: &Value) -> Result<String, String> {
    let app = std::fs::read_to_string(app_path()).map_err(|e| format!("app.html: {e}"))?;
    if !app.contains(MARK) {
        return Err("app.html lost its embedding marker".into());
    }
    let payload = dumps(data, JsonStyle::Compact).replace("</", "<\\/");
    let run = &data["run"];
    let title = format!("<title>{} {} profile</title>", html(run.get("model")), html(run.get("device")));
    Ok(app.replacen(MARK, &format!("/*EMBEDDED_DATA*/{payload}"), 1).replacen("<title>lokinfer profiles</title>", &title, 1))
}

pub fn write_report(run_dir: &Path) -> Result<PathBuf, String> {
    let out = run_dir.join("report.html");
    std::fs::write(&out, render(&bundle(run_dir)?)?).map_err(|e| format!("{}: {e}", out.display()))?;
    Ok(out)
}
