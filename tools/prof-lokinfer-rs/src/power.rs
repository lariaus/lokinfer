//! `--power` (extension over prof-lokinfer-legacy, D9): GPU / CPU frequency and power from powermetrics, sampled next to a measurement and
//! attributed to its phases (a variant's timed rounds, a run's timed calls). Mac only; needs powermetrics to run under
//! `sudo -n` (a sudoers rule for /usr/bin/powermetrics). Samples are time-stamped on arrival: powermetrics writes one
//! record (a plist, NUL-terminated) at the end of each interval, and its own timestamp has 1 s resolution.
use crate::pyfmt::fmt_f64;
use std::io::Read;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Clone, Debug, Default)]
pub struct Sample {
    /// interval [t0, t1], seconds since the epoch
    pub t0: f64,
    pub t1: f64,
    pub gpu_mhz: f64,
    pub gpu_active: f64,
    pub gpu_mw: f64,
    pub cpu_mw: f64,
    /// the highest P-cluster frequency (MHz)
    pub p_mhz: f64,
}

pub struct Sampler {
    child: Child,
    samples: Arc<Mutex<Vec<Sample>>>,
    reader: Option<std::thread::JoinHandle<()>>,
}

pub fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

fn num(d: &plist::Dictionary, k: &str) -> f64 {
    d.get(k).and_then(|v| v.as_real().or_else(|| v.as_signed_integer().map(|i| i as f64))
        .or_else(|| v.as_unsigned_integer().map(|i| i as f64))).unwrap_or(0.0)
}

fn parse(rec: &[u8], t1: f64) -> Option<Sample> {
    let v: plist::Value = plist::from_bytes(rec).ok()?;
    let d = v.as_dictionary()?;
    let gpu = d.get("gpu")?.as_dictionary()?;
    let cpu = d.get("processor").and_then(|p| p.as_dictionary());
    let elapsed = num(d, "elapsed_ns") * 1e-9;
    let p_mhz = cpu.and_then(|c| c.get("clusters")).and_then(|c| c.as_array()).map(|cl| {
        cl.iter().filter_map(|c| c.as_dictionary())
            .filter(|c| c.get("name").and_then(|n| n.as_string()).map(|n| n.starts_with('P')).unwrap_or(false))
            .map(|c| num(c, "freq_hz") / 1e6).fold(0.0, f64::max)
    }).unwrap_or(0.0);
    Some(Sample {
        t0: t1 - elapsed,
        t1,
        gpu_mhz: num(gpu, "freq_hz"),
        gpu_active: 1.0 - num(gpu, "idle_ratio"),
        gpu_mw: cpu.map(|c| num(c, "gpu_power")).unwrap_or(0.0),
        cpu_mw: cpu.map(|c| num(c, "cpu_power")).unwrap_or(0.0),
        p_mhz,
    })
}

impl Sampler {
    /// Starts powermetrics (GPU + CPU samplers, `interval_ms`). Err when it cannot run without a password.
    pub fn start(interval_ms: u32) -> Result<Sampler, String> {
        let mut child = Command::new("sudo")
            .args(["-n", "powermetrics", "--samplers", "gpu_power,cpu_power", "-i", &interval_ms.to_string(), "-f", "plist"])
            .stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null())
            .spawn().map_err(|e| format!("--power: cannot start powermetrics: {e}"))?;
        let mut out = child.stdout.take().unwrap();
        let samples: Arc<Mutex<Vec<Sample>>> = Arc::default();
        let s2 = samples.clone();
        let reader = std::thread::spawn(move || {
            let mut buf: Vec<u8> = Vec::new();
            let mut chunk = [0u8; 65536];
            while let Ok(n) = out.read(&mut chunk) {
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
                while let Some(i) = buf.iter().position(|b| *b == 0) {
                    let rec: Vec<u8> = buf.drain(..=i).collect();
                    if let Some(s) = parse(&rec[..rec.len() - 1], now()) {
                        s2.lock().unwrap().push(s);
                    }
                }
            }
        });
        std::thread::sleep(std::time::Duration::from_millis(300));
        if let Ok(Some(st)) = child.try_wait() {
            return Err(format!("--power: powermetrics exited ({st}); it must run under `sudo -n` (a sudoers rule)"));
        }
        Ok(Sampler { child, samples, reader: Some(reader) })
    }

    /// Stops sampling; returns every sample.
    pub fn stop(mut self) -> Vec<Sample> {
        // SIGTERM to sudo, which relays it to powermetrics (a SIGKILL would orphan powermetrics)
        extern "C" {
            fn kill(pid: i32, sig: i32) -> i32;
        }
        unsafe {
            kill(self.child.id() as i32, 15);
        }
        let _ = self.child.wait();
        if let Some(r) = self.reader.take() {
            let _ = r.join();
        }
        std::mem::take(&mut *self.samples.lock().unwrap())
    }
}

/// Mean of the samples whose midpoint lies in one of `windows` ([t0, t1] epoch seconds).
pub fn summarize(samples: &[Sample], windows: &[(f64, f64)]) -> Option<(Sample, usize)> {
    let sel: Vec<&Sample> = samples.iter()
        .filter(|s| windows.iter().any(|(a, b)| (s.t0 + s.t1) / 2.0 >= *a && (s.t0 + s.t1) / 2.0 <= *b)).collect();
    if sel.is_empty() {
        return None;
    }
    let n = sel.len() as f64;
    let m = |f: fn(&Sample) -> f64| sel.iter().map(|s| f(s)).sum::<f64>() / n;
    // the GPU frequency weighted by activity (idle samples report the idle clock)
    let act: f64 = sel.iter().map(|s| s.gpu_active).sum();
    let gpu_mhz = if act > 0.0 { sel.iter().map(|s| s.gpu_mhz * s.gpu_active).sum::<f64>() / act } else { m(|s| s.gpu_mhz) };
    Some((Sample { t0: 0.0, t1: 0.0, gpu_mhz, gpu_active: m(|s| s.gpu_active), gpu_mw: m(|s| s.gpu_mw),
                   cpu_mw: m(|s| s.cpu_mw), p_mhz: m(|s| s.p_mhz) }, sel.len()))
}

/// The `--power` block: one line per label.
pub fn print_block(samples: &[Sample], labelled: &[(String, Vec<(f64, f64)>)], interval_ms: u32) {
    println!("  power (powermetrics, {interval_ms} ms samples; GPU MHz weighted by activity):");
    // 2026-11-19: an `overhead --power` clock (~900 MHz, on the logits decode graph with command-buffer times
    // recorded) was compared with MLX's benchmark clock (1396 MHz) and read as "MLX gets the top clock": in the
    // benchmark itself both ran at 1398 MHz. The clock follows the workload and the measurement mode.
    println!("  (clocks of THIS command's workload and mode: compare rows of one A/B, not runs of other commands; for a \
              benchmark's clock run it under `prof-lokinfer power -- <bench command>`)");
    println!("  {:>10} {:>9} {:>9} {:>8} {:>8} {:>9} {:>5}", "", "GPU MHz", "GPU act", "GPU W", "CPU W", "P MHz", "n");
    for (label, w) in labelled {
        match summarize(samples, w) {
            Some((s, n)) => println!("  {label:>10} {:>9} {:>8}% {:>8} {:>8} {:>9} {n:>5}", fmt_f64(s.gpu_mhz, ".0f"),
                                     fmt_f64(100.0 * s.gpu_active, ".0f"), fmt_f64(s.gpu_mw / 1e3, ".2f"),
                                     fmt_f64(s.cpu_mw / 1e3, ".2f"), fmt_f64(s.p_mhz, ".0f")),
            None => println!("  {label:>10} (no sample inside its windows: make the phase longer than {interval_ms} ms)"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(freq: f64, idle: f64, gpu_mw: f64) -> Vec<u8> {
        // the shape of one powermetrics -f plist record (gpu_power + cpu_power samplers), as captured on macOS 27
        let mut gpu = plist::Dictionary::new();
        gpu.insert("freq_hz".into(), plist::Value::Real(freq));
        gpu.insert("idle_ratio".into(), plist::Value::Real(idle));
        let mut cl = plist::Dictionary::new();
        cl.insert("name".into(), plist::Value::String("P0-Cluster".into()));
        cl.insert("freq_hz".into(), plist::Value::Real(3.0e9));
        let mut cpu = plist::Dictionary::new();
        cpu.insert("gpu_power".into(), plist::Value::Real(gpu_mw));
        cpu.insert("cpu_power".into(), plist::Value::Real(1500.0));
        cpu.insert("clusters".into(), plist::Value::Array(vec![plist::Value::Dictionary(cl)]));
        let mut d = plist::Dictionary::new();
        d.insert("elapsed_ns".into(), plist::Value::Integer(100_000_000i64.into()));
        d.insert("gpu".into(), plist::Value::Dictionary(gpu));
        d.insert("processor".into(), plist::Value::Dictionary(cpu));
        let mut out = Vec::new();
        plist::Value::Dictionary(d).to_writer_xml(&mut out).unwrap();
        out
    }

    #[test]
    fn parse_and_attribute() {
        let a = parse(&record(1398.0, 0.0, 30000.0), 10.1).unwrap();
        assert_eq!((a.gpu_mhz, a.gpu_active, a.gpu_mw, a.p_mhz), (1398.0, 1.0, 30000.0, 3000.0));
        assert!((a.t0 - 10.0).abs() < 1e-9);
        let b = parse(&record(444.0, 0.75, 100.0), 10.2).unwrap();
        let c = parse(&record(1000.0, 0.5, 5000.0), 20.1).unwrap();
        let samples = vec![a, b, c];
        let (s, n) = summarize(&samples, &[(10.0, 10.25)]).unwrap();
        assert_eq!(n, 2);
        // GPU MHz weighted by activity: (1398 * 1 + 444 * 0.25) / 1.25
        assert!((s.gpu_mhz - (1398.0 + 111.0) / 1.25).abs() < 1e-9);
        assert!(summarize(&samples, &[(30.0, 31.0)]).is_none());
        assert_eq!(summarize(&samples, &[(10.0, 10.25), (20.0, 20.2)]).unwrap().1, 3);
    }
}

/// `prof-lokinfer power [--interval MS] -- CMD ARGS...`: runs any command (a lokinfer or baseline benchmark, a
/// microbenchmark) under the sampler; prints its output, then the GPU clock / activity / power of the busy samples
/// (GPU active >= 80 %) and of the whole run. The same sampler for every framework: clock comparisons made here are
/// like for like.
pub fn cmd_power(argv: &[String]) -> Result<i32, String> {
    let (mut interval, mut i) = (100u32, 0usize);
    while i < argv.len() && argv[i] != "--" {
        match argv[i].as_str() {
            "--interval" if i + 1 < argv.len() => {
                interval = argv[i + 1].parse().map_err(|_| "power: --interval MS".to_string())?;
                i += 2;
            }
            "-h" | "--help" => {
                println!("usage: prof-lokinfer power [--interval MS] -- CMD [ARGS...]\n\nRuns CMD under powermetrics \
                          (Mac) and prints the GPU clock, activity and power of the run: compare frameworks' clocks in \
                          their real benchmarks, not across measurement modes.");
                return Ok(0);
            }
            other => return Err(format!("power: unknown argument {other} (usage: power [--interval MS] -- CMD ...)")),
        }
    }
    let cmd = &argv[(i + 1).min(argv.len())..];
    if cmd.is_empty() {
        return Err("power: give the command after `--`".into());
    }
    let sampler = Sampler::start(interval)?;
    let t0 = now();
    let status = std::process::Command::new(&cmd[0]).args(&cmd[1..]).status().map_err(|e| format!("power: {}: {e}", cmd[0]));
    let t1 = now();
    let samples = sampler.stop();
    let code = status.map(|s| s.code().unwrap_or(1))?;
    let busy: Vec<Sample> = samples.iter().filter(|s| s.gpu_active >= 0.8 && s.t0 >= t0 && s.t1 <= t1 + 1.0).cloned().collect();
    println!("power: {} samples over {} s ({} with the GPU >= 80 % active)", samples.len(), fmt_f64(t1 - t0, ".1f"), busy.len());
    let row = |label: &str, set: &[Sample]| {
        let w: Vec<(f64, f64)> = set.iter().map(|s| (s.t0, s.t1)).collect();
        match summarize(set, &w) {
            Some((s, n)) => println!("  {label:>10} {:>9} {:>8}% {:>8} {:>8} {:>9} {n:>5}", fmt_f64(s.gpu_mhz, ".0f"),
                                     fmt_f64(100.0 * s.gpu_active, ".0f"), fmt_f64(s.gpu_mw / 1e3, ".2f"),
                                     fmt_f64(s.cpu_mw / 1e3, ".2f"), fmt_f64(s.p_mhz, ".0f")),
            None => println!("  {label:>10} (no samples)"),
        }
    };
    println!("  {:>10} {:>9} {:>9} {:>8} {:>8} {:>9} {:>5}", "", "GPU MHz", "GPU act", "GPU W", "CPU W", "P MHz", "n");
    row("busy", &busy);
    let all: Vec<Sample> = samples.iter().filter(|s| s.t0 >= t0 - 1.0 && s.t1 <= t1 + 1.0).cloned().collect();
    row("whole run", &all);
    Ok(code)
}
