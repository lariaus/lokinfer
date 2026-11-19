//! Repo root, run directories and machine-local settings (collect.runs_dir / new_run_dir, lokinfer.localconfig).
use std::path::{Path, PathBuf};

/// The lokinfer repo: $LOKINFER_ROOT, else the first ancestor of the executable, then of the working directory, that
/// holds python/lokinfer/prof.
pub fn root() -> PathBuf {
    if let Ok(r) = std::env::var("LOKINFER_ROOT") {
        return PathBuf::from(r);
    }
    let is_root = |p: &Path| p.join("python").join("lokinfer").join("prof").is_dir();
    let mut starts = Vec::new();
    if let Ok(e) = std::env::current_exe() {
        starts.push(e.canonicalize().unwrap_or(e));
    }
    if let Ok(c) = std::env::current_dir() {
        starts.push(c);
    }
    for s in starts {
        for a in s.ancestors() {
            if is_root(a) {
                return a.to_path_buf();
            }
        }
    }
    PathBuf::from(".")
}

/// $LOKINFER_PROF_DIR, else <root>/prof-runs.
pub fn runs_dir() -> PathBuf {
    match std::env::var("LOKINFER_PROF_DIR") {
        Ok(d) if !d.is_empty() => PathBuf::from(d),
        _ => root().join("prof-runs"),
    }
}

/// collect.new_run_dir: <base>/<stamp>-<kind>-<model stem>-<device>-<case> (non [alnum-_.] -> _), created new.
pub fn new_run_dir(kind: &str, model: &str, device: &str, case: &str, base: Option<&Path>) -> std::io::Result<PathBuf> {
    let stamp = chrono::Local::now().format("%Y%m%d-%H%M%S").to_string();
    let stem = Path::new(model).file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    let parts: Vec<&str> = [stamp.as_str(), kind, stem.as_str(), device, case].into_iter().filter(|x| !x.is_empty()).collect();
    let slug: String = parts.join("-").chars().map(|c| if c.is_alphanumeric() || "-_.".contains(c) { c } else { '_' }).collect();
    let d = base.map(Path::to_path_buf).unwrap_or_else(runs_dir).join(slug);
    std::fs::create_dir_all(d.parent().unwrap())?;
    std::fs::create_dir(&d)?;
    Ok(d)
}

/// lokinfer.localconfig.get for the keys this tool reads: env var, else lokinfer.local.json, else the default.
pub fn local(key: &str) -> Option<String> {
    let env = match key {
        "iphone_udid" => "LOKINFER_IPHONE",
        _ => "",
    };
    if !env.is_empty() {
        if let Ok(v) = std::env::var(env) {
            if !v.is_empty() {
                return Some(v);
            }
        }
    }
    let text = std::fs::read_to_string(root().join("lokinfer.local.json")).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    v.get(key).and_then(|x| x.as_str()).filter(|s| !s.is_empty()).map(str::to_string)
}

/// collect._iphone_host.
pub fn iphone_host(udid: &str) -> String {
    std::env::var("LOKINFER_IPHONE_HOST").unwrap_or_else(|_| format!("{udid}.coredevice.local"))
}

/// cli._phone_busy: a Python interpreter running bench_remote_models.py.
pub fn phone_busy() -> bool {
    let out = std::process::Command::new("ps").args(["-axo", "args="]).output();
    let Ok(out) = out else { return false };
    String::from_utf8_lossy(&out.stdout).lines().any(|l| {
        let a: Vec<&str> = l.split_whitespace().collect();
        a.len() >= 2
            && Path::new(a[0]).file_name().map(|n| n.to_string_lossy().to_lowercase().contains("python")).unwrap_or(false)
            && a[1].ends_with("bench_remote_models.py")
    })
}

/// cli._check_phone (Err = the SystemExit message).
pub fn check_phone(device: &str, force: bool) -> Result<(), String> {
    if device.starts_with("iphone") && !force && phone_busy() {
        return Err("bench_remote_models.py is using the iPhone right now; retry later (or --force)".into());
    }
    Ok(())
}

/// The repo .venv's interpreter (the same one the Python tool runs with), else python3.
pub fn python() -> PathBuf {
    if let Ok(p) = std::env::var("LOKINFER_PYTHON") {
        return PathBuf::from(p);
    }
    let v = root().join(".venv").join("bin").join("python");
    if v.exists() { v } else { PathBuf::from("python3") }
}
