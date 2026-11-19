//! The Python engine client (python/lokinfer/prof/engine.py): one long-lived process, JSON lines. Requests carry an
//! id; stdout lines that are not this engine's replies (e.g. the editable install's rebuild note printed while
//! `lokinfer` is imported) are skipped; {"log"} lines are printed on stdout; the engine's stderr passes through.
use serde_json::{json, Map, Value};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

pub struct Engine {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next: u64,
    dead: bool,
    /// The last error was a SystemExit of the Python code (a user-level error: `run --device a,b` skips the device),
    /// not an exception (which aborts, as in the Python tool).
    pub last_error_exit: bool,
}

impl Engine {
    pub fn start() -> Result<Engine, String> {
        let root = crate::paths::root();
        // The user's working directory (not the repo): relative paths (a .lkm, --inputs, --out, $LOKINFER_PROF_DIR)
        // mean what they mean to the Python tool.
        let mut child = Command::new(crate::paths::python())
            .args(["-m", "lokinfer.prof.engine"])
            .env("PYTHONPATH", join_pythonpath(&root))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("cannot start the Python engine: {e}"))?;
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        Ok(Engine { child, stdin, stdout, next: 1, dead: false, last_error_exit: false })
    }

    /// Sends {"cmd": cmd, ...args}; returns the reply object (without id / ok) or the engine's error message.
    pub fn call(&mut self, cmd: &str, args: Value) -> Result<Map<String, Value>, String> {
        self.last_error_exit = false;
        if self.dead {
            return Err(format!("the Python engine is not running (`{cmd}`)"));
        }
        let id = self.next;
        self.next += 1;
        let mut req = Map::new();
        req.insert("id".into(), json!(id));
        req.insert("cmd".into(), json!(cmd));
        if let Value::Object(m) = args {
            for (k, v) in m {
                req.insert(k, v);
            }
        }
        if let Err(e) = writeln!(self.stdin, "{}", Value::Object(req)).and_then(|_| self.stdin.flush()) {
            self.dead = true;
            return Err(format!("the Python engine exited before `{cmd}` ({e}); run with PROF_V2_DEBUG=1 or check \
                                `.venv/bin/python -m lokinfer.prof.engine`"));
        }
        let mut line = String::new();
        loop {
            line.clear();
            let n = self.stdout.read_line(&mut line).map_err(|e| format!("engine read: {e}"))?;
            if n == 0 {
                self.dead = true;
                return Err(format!("the Python engine exited during `{cmd}`"));
            }
            let parsed = serde_json::from_str::<Value>(line.trim());
            if parsed.is_err() && line.starts_with("{\"id\": ") {
                return Err(format!("unreadable engine reply to `{cmd}`: {}", line.trim()));
            }
            let Ok(Value::Object(mut m)) = parsed else { continue };
            if !m.contains_key("id") {
                if let Some(l) = m.get("log").and_then(Value::as_str) {
                    println!("{l}");
                }
                continue;
            }
            if m.get("id").and_then(Value::as_u64) != Some(id) {
                continue;
            }
            m.remove("id");
            let ok = m.remove("ok").and_then(|v| v.as_bool()).unwrap_or(false);
            if ok {
                return Ok(m);
            }
            self.last_error_exit = m.get("exit").and_then(Value::as_bool).unwrap_or(false);
            if std::env::var("PROF_V2_DEBUG").is_ok() {
                if let Some(tb) = m.get("traceback").and_then(Value::as_str) {
                    eprintln!("{tb}");
                }
            }
            return Err(m.get("error").and_then(Value::as_str).unwrap_or("engine error").to_string());
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        if !self.dead && matches!(self.child.try_wait(), Ok(None)) {
            let _ = writeln!(self.stdin, "{}", json!({"id": 0, "cmd": "exit"}));
            let _ = self.stdin.flush();
        }
        let _ = self.child.wait();
    }
}

/// <root>/python first on PYTHONPATH (the editable install already maps it; this keeps a plain checkout working).
pub fn join_pythonpath(root: &std::path::Path) -> String {
    let mine = root.join("python").to_string_lossy().to_string();
    match std::env::var("PYTHONPATH") {
        Ok(p) if !p.is_empty() => format!("{mine}:{p}"),
        _ => mine,
    }
}

/// `python -m lokinfer.prof.engine workload ...` (stdout piped: it prints `ready` once warm).
pub fn workload_command(model: &str, device: &str, case: Option<&str>, inputs: Option<&str>) -> Command {
    let root = crate::paths::root();
    let mut c = Command::new(crate::paths::python());
    c.args(["-m", "lokinfer.prof.engine", "workload", model, "--device", device])
        .env("PYTHONPATH", join_pythonpath(&root));
    if let Some(x) = case {
        c.args(["--case", x]);
    }
    if let Some(x) = inputs {
        c.args(["--inputs", x]);
    }
    c
}
