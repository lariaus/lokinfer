//! viewer.py (mlogs-viewer): a localhost web viewer for profile runs. Same routes, JSON and safe-path rules:
//!   /  /api/runs  /api/run/<id>  /api/run/<id>/file/<relpath>  /api/compare?a=&b=  /runs/<id>/<file>
use crate::pyfmt::{dumps, JsonStyle};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::Duration;

pub const DEFAULT_PORT: u16 = 8766;

pub fn list_runs(base: &Path) -> Vec<Value> {
    let Ok(rd) = std::fs::read_dir(base) else { return vec![] };
    let mut names: Vec<String> = rd.filter_map(|e| e.ok()).map(|e| e.file_name().to_string_lossy().to_string()).collect();
    names.sort();
    names.reverse();
    let mut out = Vec::new();
    for n in names {
        let f = base.join(&n).join("run.json");
        if !f.is_file() {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&f) else { continue };
        let Ok(r) = serde_json::from_str::<Value>(&text) else { continue };
        let s = r.get("summary").cloned().unwrap_or(json!({}));
        let g = |k: &str| r.get(k).cloned().unwrap_or(Value::Null);
        out.push(json!({"id": n, "kind": g("kind"), "model": g("model"), "case": g("case"), "device": g("device"),
                        "created": g("created"),
                        "e2e_ms": s.get("e2e_ms").and_then(|e| e.get("median")).cloned().unwrap_or(Value::Null),
                        "kernel_calls": s.get("kernel_calls").cloned().unwrap_or(Value::Null)}));
    }
    // Python: sort(key=created or "", reverse=True), stable.
    out.sort_by(|a, b| {
        let k = |r: &Value| r["created"].as_str().unwrap_or("").to_string();
        k(b).cmp(&k(a))
    });
    out
}

/// base/parts resolved, only if it stays under base (viewer._safe_child; missing paths are None here: every caller
/// needs an existing file).
pub fn safe_child(base: &Path, parts: &[&str]) -> Option<PathBuf> {
    let mut p = base.to_path_buf();
    for x in parts {
        p.push(x);
    }
    let p = p.canonicalize().ok()?;
    let b = base.canonicalize().ok()?;
    p.starts_with(&b).then_some(p)
}

fn guess_type(p: &Path) -> &'static str {
    match p.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).as_deref() {
        Some("html" | "htm") => "text/html; charset=utf-8",
        Some("json") => "application/json",
        Some("txt" | "log" | "mlir" | "ll" | "s") => "text/plain; charset=utf-8",
        Some("csv") => "text/csv; charset=utf-8",
        Some("css") => "text/css; charset=utf-8",
        Some("js") => "text/javascript; charset=utf-8",
        Some("svg") => "image/svg+xml",
        Some("png") => "image/png",
        Some("xml") => "text/xml; charset=utf-8",
        _ => "application/octet-stream",
    }
}

fn pct_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() + 0 && i + 2 <= b.len() - 1 {
            if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(if b[i] == b'+' { b'+' } else { b[i] });
        i += 1;
    }
    String::from_utf8_lossy(&out).to_string()
}

fn query_param(q: &str, key: &str) -> String {
    for kv in q.split('&') {
        let (k, v) = kv.split_once('=').unwrap_or((kv, ""));
        if pct_decode(&k.replace('+', " ")) == key {
            return pct_decode(&v.replace('+', " "));
        }
    }
    String::new()
}

/// (status, body, content type) of one GET.
pub fn route(base: &Path, url: &str) -> (u16, Vec<u8>, String) {
    let jsn = |code: u16, v: &Value| (code, dumps(v, JsonStyle::Default).into_bytes(), "application/json".to_string());
    let (raw_path, q) = url.split_once('?').unwrap_or((url, ""));
    let raw_path = raw_path.split('#').next().unwrap_or("");
    let path = pct_decode(raw_path);
    if path == "/" || path == "/index.html" {
        return match std::fs::read(crate::report::app_path()) {
            Ok(b) => (200, b, "text/html; charset=utf-8".into()),
            Err(_) => jsn(404, &json!({"error": "not found"})),
        };
    }
    if path == "/api/runs" {
        return jsn(200, &Value::Array(list_runs(base)));
    }
    if path == "/api/compare" {
        let (a, b) = (query_param(q, "a"), query_param(q, "b"));
        let (fa, fb) = (safe_child(base, &[&a, "run.json"]), safe_child(base, &[&b, "run.json"]));
        let load = |f: &Option<PathBuf>| -> Option<Value> {
            f.as_ref().filter(|p| p.is_file()).and_then(|p| std::fs::read_to_string(p).ok()).and_then(|t| serde_json::from_str(&t).ok())
        };
        return match (load(&fa), load(&fb)) {
            (Some(x), Some(y)) => jsn(200, &crate::analysis::compare_runs(&x, &y)),
            _ => jsn(404, &json!({"error": "unknown run"})),
        };
    }
    let parts: Vec<&str> = path.split('/').filter(|p| !p.is_empty()).collect();
    if parts.len() >= 3 && parts[0] == "api" && parts[1] == "run" {
        let rel: Option<Vec<&str>> = if parts.len() == 3 {
            Some(vec!["run.json"])
        } else if parts.len() > 4 && parts[3] == "file" {
            Some(parts[4..].to_vec())
        } else {
            None
        };
        let Some(rel) = rel else { return jsn(404, &json!({"error": "bad path"})) };
        let mut all = vec![parts[2]];
        all.extend(rel);
        return match safe_child(base, &all).filter(|f| f.is_file()) {
            None => jsn(404, &json!({"error": "not found"})),
            Some(f) => {
                let ct = if f.extension().and_then(|e| e.to_str()) == Some("json") { "application/json" } else { "text/plain; charset=utf-8" };
                (200, std::fs::read(&f).unwrap_or_default(), ct.into())
            }
        };
    }
    if parts.len() >= 3 && parts[0] == "runs" {
        return match safe_child(base, &parts[1..]).filter(|f| f.is_file()) {
            None => jsn(404, &json!({"error": "not found"})),
            Some(f) => (200, std::fs::read(&f).unwrap_or_default(), guess_type(&f).into()),
        };
    }
    jsn(404, &json!({"error": "not found"}))
}

pub fn serve(base: &Path, port: u16) -> Result<(), String> {
    std::fs::create_dir_all(base).map_err(|e| e.to_string())?;
    let server = tiny_http::Server::http(("127.0.0.1", port)).map_err(|e| format!("mlogs-viewer: {e}"))?;
    println!("mlogs-viewer: http://127.0.0.1:{port}/ serving {}", base.display());
    let base = base.to_path_buf();
    let server = std::sync::Arc::new(server);
    let mut threads = Vec::new();
    for _ in 0..4 {
        let (s, b) = (server.clone(), base.clone());
        threads.push(std::thread::spawn(move || {
            for req in s.incoming_requests() {
                let (code, body, ct) = if *req.method() == tiny_http::Method::Get {
                    route(&b, req.url())
                } else {
                    (501, b"Unsupported method".to_vec(), "text/plain".into())
                };
                let h = |k: &str, v: &str| tiny_http::Header::from_bytes(k.as_bytes(), v.as_bytes()).unwrap();
                let resp = tiny_http::Response::from_data(body).with_status_code(code)
                    .with_header(h("Content-Type", &ct)).with_header(h("Cache-Control", "no-store"));
                let _ = req.respond(resp);
            }
        }));
    }
    for t in threads {
        let _ = t.join();
    }
    Ok(())
}

fn alive(port: u16) -> bool {
    use std::io::{Read, Write};
    let Ok(mut s) = std::net::TcpStream::connect_timeout(&([127, 0, 0, 1], port).into(), Duration::from_secs(1)) else {
        return false;
    };
    let _ = s.set_read_timeout(Some(Duration::from_secs(1)));
    if s.write_all(b"GET /api/runs HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n").is_err() {
        return false;
    }
    let mut buf = [0u8; 16];
    matches!(s.read(&mut buf), Ok(n) if n >= 12 && &buf[9..12] == b"200")
}

/// Starts `prof-lokinfer viewer --foreground` in the background (log <base>/viewer.log) unless a server (either
/// tool's) already answers on `port`.
pub fn ensure_server(base: &Path, port: u16) -> Result<(), String> {
    if alive(port) {
        return Ok(());
    }
    std::fs::create_dir_all(base).map_err(|e| e.to_string())?;
    let log = std::fs::OpenOptions::new().create(true).append(true).open(base.join("viewer.log")).map_err(|e| e.to_string())?;
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    use std::os::unix::process::CommandExt;
    std::process::Command::new(exe)
        .args(["viewer", "--foreground", "--port", &port.to_string(), "--dir", &base.to_string_lossy()])
        .stdout(log.try_clone().map_err(|e| e.to_string())?)
        .stderr(log)
        .stdin(std::process::Stdio::null())
        .process_group(0)
        .spawn()
        .map_err(|e| e.to_string())?;
    for _ in 0..100 {
        if alive(port) {
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    Err(format!("mlogs-viewer did not start; see {}", base.join("viewer.log").display()))
}

/// Stops the background servers of both tools on `port`.
pub fn stop(port: u16) {
    let mut n = 0;
    for pat in [format!("lokinfer.prof.cli mlogs-viewer --foreground --port {port}"),
                format!("prof-lokinfer viewer --foreground --port {port}")] {
        let out = std::process::Command::new("pgrep").args(["-f", &pat]).output();
        if let Ok(o) = out {
            for pid in String::from_utf8_lossy(&o.stdout).split_whitespace() {
                if std::process::Command::new("kill").arg(pid).status().map(|s| s.success()).unwrap_or(false) {
                    n += 1;
                }
            }
        }
    }
    println!("stopped {n} server(s)");
}

/// urllib.parse.quote (safe "/").
pub fn quote(s: &str) -> String {
    s.bytes()
        .map(|b| if b.is_ascii_alphanumeric() || b"_.-~/".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") })
        .collect()
}

pub fn url_for(port: u16, run_id: Option<&str>, compare: Option<(&str, &str)>) -> String {
    let u = format!("http://127.0.0.1:{port}/");
    if let Some((a, b)) = compare {
        return format!("{u}#a={}&b={}", quote(a), quote(b));
    }
    if let Some(r) = run_id {
        return format!("{u}runs/{}/report.html", quote(r));
    }
    u
}
