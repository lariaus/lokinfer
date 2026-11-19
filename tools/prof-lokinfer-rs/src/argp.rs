//! A small argparse work-alike: the Python tool's flags, defaults and error / usage texts ("usage: ...",
//! "error: ...", exit 2), without a CLI framework dependency.
use std::collections::HashMap;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind {
    Store,
    Flag,
    Append,
}

#[derive(Clone, Debug)]
pub struct Opt {
    pub names: Vec<&'static str>,
    pub dest: String,
    pub kind: Kind,
    pub default: Option<String>,
    pub choices: Option<Vec<&'static str>>,
    pub help: &'static str,
    pub metavar: Option<&'static str>,
    pub nargs: usize,
    pub ty: char, // 's' str, 'i' int, 'f' float
}

#[derive(Clone, Debug)]
pub struct Pos {
    pub name: &'static str,
    pub help: &'static str,
    pub many: bool, // nargs="*"
    pub choices: Option<Vec<&'static str>>,
}

#[derive(Clone, Debug, Default)]
pub struct Parser {
    pub prog: String,
    pub description: &'static str,
    pub opts: Vec<Opt>,
    pub pos: Vec<Pos>,
}

/// Parsed values: dest -> values (Store: 0..1, Append: n, Flag: "1" when set).
#[derive(Debug, Default, Clone)]
pub struct Args {
    pub v: HashMap<String, Vec<String>>,
}

impl Args {
    pub fn get(&self, k: &str) -> Option<&str> {
        self.v.get(k).and_then(|x| x.last()).map(String::as_str)
    }
    pub fn s(&self, k: &str) -> String {
        self.get(k).unwrap_or("").to_string()
    }
    pub fn flag(&self, k: &str) -> bool {
        self.get(k) == Some("1")
    }
    pub fn list(&self, k: &str) -> Vec<String> {
        self.v.get(k).cloned().unwrap_or_default()
    }
    pub fn i(&self, k: &str) -> i64 {
        self.get(k).and_then(py_int).unwrap_or(0)
    }
    pub fn f(&self, k: &str) -> f64 {
        self.get(k).and_then(py_float).unwrap_or(0.0)
    }
}

fn dest_of(names: &[&str]) -> String {
    let long = names.iter().find(|n| n.starts_with("--")).unwrap_or(&names[0]);
    long.trim_start_matches('-').replace('-', "_")
}

impl Parser {
    pub fn new(prog: &str, description: &'static str) -> Parser {
        Parser { prog: prog.into(), description, ..Default::default() }
    }
    fn add(&mut self, names: &[&'static str], kind: Kind, default: Option<&str>, help: &'static str, ty: char) -> &mut Opt {
        self.opts.push(Opt { names: names.to_vec(), dest: dest_of(names), kind, default: default.map(str::to_string),
                             choices: None, help, metavar: None, nargs: 1, ty });
        self.opts.last_mut().unwrap()
    }
    pub fn opt(&mut self, names: &[&'static str], default: Option<&str>, help: &'static str) -> &mut Opt {
        self.add(names, Kind::Store, default, help, 's')
    }
    pub fn int(&mut self, names: &[&'static str], default: i64, help: &'static str) -> &mut Opt {
        let d = default.to_string();
        self.add(names, Kind::Store, Some(&d), help, 'i')
    }
    pub fn float(&mut self, names: &[&'static str], default: f64, help: &'static str) -> &mut Opt {
        let d = default.to_string();
        self.add(names, Kind::Store, Some(&d), help, 'f')
    }
    pub fn flag(&mut self, names: &[&'static str], help: &'static str) -> &mut Opt {
        self.add(names, Kind::Flag, None, help, 's')
    }
    pub fn append(&mut self, names: &[&'static str], help: &'static str) -> &mut Opt {
        self.add(names, Kind::Append, None, help, 's')
    }
    pub fn pos(&mut self, name: &'static str, help: &'static str) -> &mut Pos {
        self.pos.push(Pos { name, help, many: false, choices: None });
        self.pos.last_mut().unwrap()
    }

    pub fn usage(&self) -> String {
        let mut u = format!("usage: {} [-h]", self.prog);
        for o in &self.opts {
            let n = o.names[0];
            let mv = o.metavar.map(str::to_string).unwrap_or_else(|| o.dest.to_uppercase());
            match o.kind {
                Kind::Flag => u += &format!(" [{n}]"),
                _ if o.nargs > 1 && mv.contains(' ') => u += &format!(" [{n} {mv}]"),
                _ if o.nargs > 1 => u += &format!(" [{n} {}]", vec![mv; o.nargs].join(" ")),
                _ => u += &format!(" [{n} {mv}]"),
            }
        }
        for p in &self.pos {
            let n = match &p.choices {
                Some(c) => format!("{{{}}}", c.join(",")),
                None => p.name.to_string(),
            };
            u += &if p.many { format!(" [{n} ...]") } else { format!(" {n}") };
        }
        u
    }

    pub fn help(&self) -> String {
        let mut h = format!("{}\n\n{}\n", self.usage(), self.description);
        if !self.pos.is_empty() {
            h += "\npositional arguments:\n";
            for p in &self.pos {
                h += &format!("  {:22} {}\n", p.name, p.help);
            }
        }
        h += "\noptions:\n  -h, --help             show this help message and exit\n";
        for o in &self.opts {
            let mv = o.metavar.map(str::to_string).unwrap_or_else(|| o.dest.to_uppercase());
            let names = if o.kind == Kind::Flag { o.names.join(", ") } else {
                o.names.iter().map(|n| format!("{n} {mv}")).collect::<Vec<_>>().join(", ")
            };
            let help = match &o.choices {
                Some(c) if o.help.is_empty() => format!("{{{}}}", c.join(",")),
                _ => o.help.replace("%%", "%"),
            };
            if names.len() > 22 {
                h += &format!("  {names}\n  {:22} {help}\n", "");
            } else {
                h += &format!("  {names:22} {help}\n");
            }
        }
        h
    }

    fn fail(&self, msg: &str) -> ! {
        eprintln!("{}\n{}: error: {msg}", self.usage(), self.prog);
        std::process::exit(2);
    }

    /// argparse's test for "an option string": `-x...` that is not `-`, not a negative number (none of our options
    /// look like one) and has no space unless it is exactly an option.
    fn is_option(&self, t: &str) -> bool {
        if !t.starts_with('-') || t == "-" {
            return false;
        }
        // argparse's order: a known option (exact, `name=value`, `-xVALUE`, a long prefix) first, then the
        // negative-number and space rules
        let known = |n: &str| self.opts.iter().any(|o| o.names.contains(&n));
        let name = t.split_once('=').map(|x| x.0).unwrap_or(t);
        if known(name) || (!t.starts_with("--") && t.len() > 2 && known(&t[..2]))
            || (t.starts_with("--") && self.opts.iter().any(|o| o.names.iter().any(|x| x.starts_with("--") && x.starts_with(name)))) {
            return true;
        }
        let neg = t[1..].parse::<f64>().is_ok() && !t[1..].starts_with(['+', '-']);
        !(neg || t.contains(' '))
    }

    /// (option, explicit value) for an option token, as argparse's _parse_optional: exact name, `--name=value`,
    /// `-xVALUE` / `-x=VALUE` for a short option, else a unique long-option prefix.
    fn find_option(&self, t: &str) -> (&Opt, Option<String>) {
        if let Some(o) = self.opts.iter().find(|o| o.names.contains(&t)) {
            return (o, None);
        }
        if let Some((n, v)) = t.split_once('=') {
            if let Some(o) = self.opts.iter().find(|o| o.names.contains(&n)) {
                return (o, Some(v.to_string()));
            }
        }
        if !t.starts_with("--") && t.len() > 2 {
            let (n, rest) = t.split_at(2);
            if let Some(o) = self.opts.iter().find(|o| o.names.contains(&n)) {
                return (o, Some(rest.strip_prefix('=').unwrap_or(rest).to_string()));
            }
        }
        if t.starts_with("--") {
            let (n, v) = match t.split_once('=') {
                Some((n, v)) => (n, Some(v.to_string())),
                None => (t, None),
            };
            let m: Vec<(&Opt, &str)> = self.opts.iter()
                .flat_map(|o| o.names.iter().filter(|x| x.starts_with("--") && x.starts_with(n)).map(move |x| (o, *x)))
                .collect();
            if m.len() == 1 {
                return (m[0].0, v);
            }
            if m.len() > 1 {
                let names: Vec<&str> = m.iter().map(|x| x.1).collect();
                self.fail(&format!("ambiguous option: {n} could match {}", names.join(", ")));
            }
        }
        self.fail(&format!("unrecognized arguments: {t}"))
    }

    pub fn parse(&self, argv: &[String]) -> Args {
        let mut a = Args::default();
        for o in &self.opts {
            if let Some(d) = &o.default {
                a.v.insert(o.dest.clone(), vec![d.clone()]);
            }
        }
        // positionals arrive in chunks between options; argparse fills the positional slots chunk by chunk
        let mut chunks: Vec<Vec<String>> = vec![vec![]];
        let mut i = 0;
        let mut only_pos = false;
        while i < argv.len() {
            let t = &argv[i];
            if only_pos || !self.is_option(t) {
                chunks.last_mut().unwrap().push(t.clone());
                i += 1;
                continue;
            }
            if t == "--" {
                only_pos = true;
                i += 1;
                continue;
            }
            if t == "-h" || t == "--help" {
                print!("{}", self.help());
                std::process::exit(0);
            }
            let (o, explicit) = self.find_option(t);
            let n = o.names.join("/");
            i += 1;
            chunks.push(vec![]);
            if o.kind == Kind::Flag {
                if let Some(v) = explicit {
                    self.fail(&format!("argument {n}: ignored explicit argument '{v}'"));
                }
                a.v.insert(o.dest.clone(), vec!["1".into()]);
                continue;
            }
            let mut vals = Vec::new();
            if let Some(v) = explicit {
                vals.push(v);
            }
            while vals.len() < o.nargs {
                if i >= argv.len() || self.is_option(&argv[i]) {
                    self.fail(&if o.nargs == 1 { format!("argument {n}: expected one argument") }
                              else { format!("argument {n}: expected {} arguments", o.nargs) });
                }
                vals.push(argv[i].clone());
                i += 1;
            }
            for v in &vals {
                if o.ty == 'i' && py_int(v).is_none() {
                    self.fail(&format!("argument {n}: invalid int value: '{v}'"));
                }
                if o.ty == 'f' && py_float(v).is_none() {
                    self.fail(&format!("argument {n}: invalid float value: '{v}'"));
                }
                if let Some(c) = &o.choices {
                    if !c.contains(&v.as_str()) {
                        let cs: Vec<String> = c.iter().map(|x| format!("'{x}'")).collect();
                        self.fail(&format!("argument {n}: invalid choice: '{v}' (choose from {})", cs.join(", ")));
                    }
                }
            }
            match o.kind {
                Kind::Append => {
                    let e = a.v.entry(o.dest.clone()).or_default();
                    if o.default.is_some() && e.len() == 1 && e[0] == *o.default.as_ref().unwrap() {
                        e.clear();
                    }
                    e.extend(vals);
                }
                _ => {
                    a.v.insert(o.dest.clone(), vals);
                }
            }
        }
        let mut next = 0; // the first unfilled positional slot
        let mut extras: Vec<String> = Vec::new();
        for chunk in chunks.iter().filter(|c| !c.is_empty()) {
            let mut k = 0;
            while next < self.pos.len() {
                let p = &self.pos[next];
                if p.many {
                    let later = self.pos[next + 1..].iter().filter(|q| !q.many).count();
                    let take = (chunk.len() - k).saturating_sub(later);
                    a.v.insert(p.name.into(), chunk[k..k + take].to_vec());
                    k += take;
                } else {
                    if k >= chunk.len() {
                        break;
                    }
                    self.check_choice(p, &chunk[k]);
                    a.v.insert(p.name.into(), vec![chunk[k].clone()]);
                    k += 1;
                }
                next += 1;
            }
            extras.extend(chunk[k..].iter().cloned());
        }
        let missing: Vec<&str> = self.pos[next..].iter().filter(|p| !p.many).map(|p| p.name).collect();
        for p in &self.pos[next..] {
            if p.many {
                a.v.entry(p.name.into()).or_default();
            }
        }
        if !missing.is_empty() {
            self.fail(&format!("the following arguments are required: {}", missing.join(", ")));
        }
        if !extras.is_empty() {
            self.fail(&format!("unrecognized arguments: {}", extras.join(" ")));
        }
        a
    }

    fn check_choice(&self, p: &Pos, v: &str) {
        if let Some(c) = &p.choices {
            if !c.contains(&v) {
                let cs: Vec<String> = c.iter().map(|x| format!("'{x}'")).collect();
                self.fail(&format!("argument {}: invalid choice: '{v}' (choose from {})", p.name, cs.join(", ")));
            }
        }
    }
}

/// Python's int(str): surrounding whitespace, a sign, digits with single underscores between them.
pub fn py_int(v: &str) -> Option<i64> {
    let t = v.trim();
    let body = t.strip_prefix(['+', '-']).unwrap_or(t);
    if body.is_empty() || body.starts_with('_') || body.ends_with('_') || body.contains("__")
        || !body.chars().all(|c| c.is_ascii_digit() || c == '_') {
        return None;
    }
    t.replace('_', "").parse().ok()
}

/// Python's float(str) for the forms a CLI sees (whitespace, underscores between digits, inf / nan).
pub fn py_float(v: &str) -> Option<f64> {
    let t = v.trim();
    if t.contains("__") || t.starts_with('_') || t.ends_with('_') {
        return None;
    }
    let low = t.to_ascii_lowercase();
    let b = low.trim_start_matches(['+', '-']);
    if ["inf", "infinity", "nan"].contains(&b) {
        return low.parse::<f64>().ok().or(Some(if low.starts_with('-') { f64::NEG_INFINITY } else if b == "nan" { f64::NAN } else { f64::INFINITY }));
    }
    t.replace('_', "").parse().ok()
}

/// cli._kv: "k=v,k2=v2" items -> ordered pairs (later keys overwrite in place).
pub fn kv(items: &[String]) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    for it in items {
        for part in it.split(',') {
            if part.trim().is_empty() && part.is_empty() {
                continue;
            }
            if part.is_empty() {
                continue;
            }
            let (k, v) = part.split_once('=').unwrap_or((part, ""));
            let (k, v) = (k.trim().to_string(), v.trim().to_string());
            if let Some(e) = out.iter_mut().find(|e| e.0 == k) {
                e.1 = v;
            } else {
                out.push((k, v));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sv(xs: &[&str]) -> Vec<String> {
        xs.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn options_defaults_and_positionals() {
        let p = crate::cli::parser_for("prof-lokinfer", "run");
        let a = p.parse(&sv(&["gpt2", "-d", "mac-gpu", "--iters=3", "--no-ir", "--min-t", "0.5"]));
        assert_eq!((a.s("model"), a.s("device"), a.i("iters"), a.i("runs")), ("gpt2".into(), "mac-gpu".into(), 3, 10));
        assert!(a.flag("no_ir") && !a.flag("open"));
        assert_eq!(a.f("min_time"), 0.5); // unique prefix, as argparse's allow_abbrev
        assert_eq!(a.get("case"), None);
    }

    #[test]
    fn append_and_nargs_star() {
        let p = crate::cli::parser_for("prof-lokinfer", "overhead");
        let a = p.parse(&sv(&["m", "--set", "a=1", "--ab", "x=1,y=2", "--ab", "z=3"]));
        assert_eq!(a.list("ab"), sv(&["x=1,y=2", "z=3"]));
        assert_eq!(a.list("set"), sv(&["a=1"]));
        let m = crate::cli::parser_for("prof-lokinfer", "metal");
        let a = m.parse(&sv(&["stats", "f1", "f2", "--json"]));
        assert_eq!((a.s("what"), a.list("functions"), a.flag("json")), ("stats".into(), sv(&["f1", "f2"]), true));
        let a = m.parse(&sv(&["--json", "stats", "f1"]));
        assert_eq!((a.s("what"), a.list("functions")), ("stats".into(), sv(&["f1"])));
        assert!(m.parse(&sv(&["list"])).list("functions").is_empty());
    }

    #[test]
    fn short_values_negative_numbers_and_python_ints() {
        let p = crate::cli::parser_for("prof-lokinfer", "run");
        let a = p.parse(&sv(&["m", "-dmac-gpu", "-c=decode C=128", "--iters", " 5", "--runs", "1_0"]));
        assert_eq!((a.s("device"), a.s("case"), a.i("iters"), a.i("runs")), ("mac-gpu".into(), "decode C=128".into(), 5, 10));
        let c = crate::cli::parser_for("prof-lokinfer", "compare");
        let a = c.parse(&sv(&["x", "y", "--top", "-5"]));
        assert_eq!(a.i("top"), -5);
        assert_eq!(py_int("5__0"), None);
        assert_eq!(py_float(" 1_0.5 "), Some(10.5));
    }

    #[test]
    fn kv_items() {
        assert_eq!(kv(&sv(&["a=1,b=2", "a=3", "c"])),
                   vec![("a".into(), "3".into()), ("b".into(), "2".into()), ("c".into(), "".into())]);
    }
}
