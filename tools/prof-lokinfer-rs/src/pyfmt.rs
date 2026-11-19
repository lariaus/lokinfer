//! Python-compatible text formatting: `repr(float)`, `format(x, spec)` for the specs prof-lokinfer uses
//! (`9.3f`, `g`, `<6g`, `>10`, ...), and `json.dumps` (default, `indent=1`, and compact separators) on
//! `serde_json::Value` with insertion-ordered objects. Rust's own `{}` differs (`1e-5`, `5`, `NaN`), so every number
//! the tool prints or writes goes through here.
use serde_json::Value;

/// Shortest round-trip digits and the decimal point position: value = 0.d1d2... x 10^decpt.
fn shortest_digits(x: f64) -> (String, i32) {
    // Rust's LowerExp prints the shortest representation that round-trips: "d.ddde<exp>"
    let s = format!("{:e}", x.abs());
    let (mant, exp) = s.split_once('e').expect("LowerExp has an exponent");
    let exp: i32 = exp.parse().expect("exponent");
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    (digits, exp + 1)
}

/// Python's `repr(float)` (float_repr_style 'short': exponent when decpt <= -4 or decpt > 16).
pub fn repr(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let sign = if x.is_sign_negative() { "-" } else { "" };
    if x == 0.0 {
        return format!("{sign}0.0");
    }
    let (digits, decpt) = shortest_digits(x);
    let n = digits.len() as i32;
    if decpt <= -4 || decpt > 16 {
        let exp = decpt - 1;
        let mant = if n > 1 { format!("{}.{}", &digits[..1], &digits[1..]) } else { digits.clone() };
        let es = if exp < 0 { '-' } else { '+' };
        return format!("{sign}{mant}e{es}{:02}", exp.abs());
    }
    if decpt <= 0 {
        format!("{sign}0.{}{}", "0".repeat((-decpt) as usize), digits)
    } else if decpt >= n {
        format!("{sign}{}{}.0", digits, "0".repeat((decpt - n) as usize))
    } else {
        format!("{sign}{}.{}", &digits[..decpt as usize], &digits[decpt as usize..])
    }
}

/// A parsed format spec: `[[fill]align][sign][width][.precision][type]` (the subset prof-lokinfer uses).
#[derive(Debug, Default, Clone)]
pub struct Spec {
    pub fill: Option<char>,
    pub align: Option<char>,
    pub sign: Option<char>,
    pub width: usize,
    pub precision: Option<usize>,
    pub ty: Option<char>,
}

pub fn parse_spec(spec: &str) -> Spec {
    let c: Vec<char> = spec.chars().collect();
    let mut i = 0;
    let mut s = Spec::default();
    if c.len() >= 2 && matches!(c[1], '<' | '>' | '^' | '=') {
        s.fill = Some(c[0]);
        s.align = Some(c[1]);
        i = 2;
    } else if !c.is_empty() && matches!(c[0], '<' | '>' | '^' | '=') {
        s.align = Some(c[0]);
        i = 1;
    }
    if i < c.len() && matches!(c[i], '+' | '-' | ' ') {
        s.sign = Some(c[i]);
        i += 1;
    }
    let mut w = String::new();
    while i < c.len() && c[i].is_ascii_digit() {
        w.push(c[i]);
        i += 1;
    }
    s.width = w.parse().unwrap_or(0);
    if i < c.len() && c[i] == '.' {
        i += 1;
        let mut p = String::new();
        while i < c.len() && c[i].is_ascii_digit() {
            p.push(c[i]);
            i += 1;
        }
        s.precision = Some(p.parse().unwrap_or(0));
    }
    if i < c.len() {
        s.ty = Some(c[i]);
    }
    s
}

fn pad(body: String, spec: &Spec, default_align: char) -> String {
    let len = body.chars().count();
    if len >= spec.width {
        return body;
    }
    let fill = spec.fill.unwrap_or(' ');
    let n = spec.width - len;
    match spec.align.unwrap_or(default_align) {
        '<' => body + &fill.to_string().repeat(n),
        '^' => {
            let l = n / 2;
            fill.to_string().repeat(l) + &body + &fill.to_string().repeat(n - l)
        }
        '=' => {
            // sign first, then the fill (numbers only)
            if body.starts_with('-') || body.starts_with('+') {
                let (s, rest) = body.split_at(1);
                s.to_string() + &fill.to_string().repeat(n) + rest
            } else {
                fill.to_string().repeat(n) + &body
            }
        }
        _ => fill.to_string().repeat(n) + &body,
    }
}

fn nonfinite(x: f64) -> Option<String> {
    if x.is_nan() {
        Some("nan".into())
    } else if x.is_infinite() {
        Some(if x > 0.0 { "inf".into() } else { "-inf".into() })
    } else {
        None
    }
}

/// Python 'e' formatting body (no padding): mantissa with `p` decimals, `e`, sign, >= 2 exponent digits.
fn fmt_e(x: f64, p: usize) -> String {
    let s = format!("{:.*e}", p, x);
    let (m, e) = s.split_once('e').unwrap();
    let e: i32 = e.parse().unwrap();
    format!("{m}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs())
}

/// Python 'g' formatting body.
fn fmt_g(x: f64, p: usize) -> String {
    if let Some(s) = nonfinite(x) {
        return s;
    }
    let p = if p == 0 { 1 } else { p };
    if x == 0.0 {
        return if x.is_sign_negative() { "-0".into() } else { "0".into() };
    }
    // the exponent after rounding to p significant digits
    let s = format!("{:.*e}", p - 1, x);
    let exp: i32 = s.split_once('e').unwrap().1.parse().unwrap();
    let strip = |t: String| -> String {
        if t.contains('.') {
            let t = t.trim_end_matches('0');
            t.trim_end_matches('.').to_string()
        } else {
            t
        }
    };
    if exp >= -4 && exp < p as i32 {
        strip(format!("{:.*}", (p as i32 - 1 - exp) as usize, x))
    } else {
        let (m, _) = s.split_once('e').unwrap();
        format!("{}e{}{:02}", strip(m.to_string()), if exp < 0 { '-' } else { '+' }, exp.abs())
    }
}

fn signed(body: String, x_neg: bool, spec: &Spec) -> String {
    if x_neg || body.starts_with('-') {
        return body;
    }
    match spec.sign {
        Some('+') => format!("+{body}"),
        Some(' ') => format!(" {body}"),
        _ => body,
    }
}

/// `format(x, spec)` for a Python float.
pub fn fmt_f64(x: f64, spec: &str) -> String {
    let s = parse_spec(spec);
    let body = match s.ty {
        Some('f') | Some('F') => {
            nonfinite(x).unwrap_or_else(|| format!("{:.*}", s.precision.unwrap_or(6), x))
        }
        Some('e') => nonfinite(x).unwrap_or_else(|| fmt_e(x, s.precision.unwrap_or(6))),
        Some('g') => fmt_g(x, s.precision.unwrap_or(6)),
        Some('%') => nonfinite(x * 100.0)
            .map(|v| v + "%")
            .unwrap_or_else(|| format!("{:.*}%", s.precision.unwrap_or(6), x * 100.0)),
        _ => match s.precision {
            // no type: repr, or 'g'-like with at least one digit after the point when a precision is given
            None => repr(x),
            Some(p) => {
                let g = fmt_g(x, p);
                if g.contains('.') || g.contains('e') || g.contains("inf") || g.contains("nan") {
                    g
                } else {
                    g + ".0"
                }
            }
        },
    };
    pad(signed(body, x < 0.0, &s), &s, '>')
}

/// `format(i, spec)` for a Python int (types d / f / g / none).
pub fn fmt_i64(i: i64, spec: &str) -> String {
    let s = parse_spec(spec);
    match s.ty {
        Some('f') | Some('F') | Some('g') | Some('e') | Some('%') => fmt_f64(i as f64, spec),
        _ => pad(signed(i.to_string(), i < 0, &s), &s, '>'),
    }
}

/// `format(s, spec)` for a Python str (left-aligned by default; precision truncates).
pub fn fmt_str(v: &str, spec: &str) -> String {
    let s = parse_spec(spec);
    let body: String = match s.precision {
        Some(p) => v.chars().take(p).collect(),
        None => v.to_string(),
    };
    pad(body, &s, '<')
}

/// `format(v, spec)` for a JSON value as Python would hold it (int, float, str, None -> 'None', bool).
pub fn fmt_value(v: &Value, spec: &str) -> String {
    match v {
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                if !n.is_f64() {
                    return fmt_i64(i, spec);
                }
            }
            fmt_f64(n.as_f64().unwrap_or(0.0), spec)
        }
        Value::String(s) => fmt_str(s, spec),
        Value::Null => fmt_str("None", spec),
        Value::Bool(b) => fmt_str(if *b { "True" } else { "False" }, spec),
        other => fmt_str(&py_str(other), spec),
    }
}

/// Python `str(v)` of a JSON-like value (dict / list in Python's repr style).
pub fn py_str(v: &Value) -> String {
    match v {
        Value::Null => "None".into(),
        Value::Bool(b) => if *b { "True".into() } else { "False".into() },
        Value::Number(n) => num_text(n, false),
        Value::String(s) => s.clone(),
        Value::Array(a) => format!("[{}]", a.iter().map(py_repr).collect::<Vec<_>>().join(", ")),
        Value::Object(o) => format!(
            "{{{}}}",
            o.iter().map(|(k, v)| format!("{}: {}", py_repr_str(k), py_repr(v))).collect::<Vec<_>>().join(", ")
        ),
    }
}

/// Python `repr(v)` of a JSON-like value.
pub fn py_repr(v: &Value) -> String {
    match v {
        Value::String(s) => py_repr_str(s),
        other => py_str(other),
    }
}

/// Python `repr(str)`: single quotes unless the string contains one and no double quote.
pub fn py_repr_str(s: &str) -> String {
    let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::new();
    out.push(q);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == q => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => out.push_str(&format!("\\x{:02x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push(q);
    out
}

fn num_text(n: &serde_json::Number, json: bool) -> String {
    if !n.is_f64() {
        if let Some(i) = n.as_i64() {
            return i.to_string();
        }
        if let Some(u) = n.as_u64() {
            return u.to_string();
        }
    }
    let x = n.as_f64().unwrap_or(0.0);
    if json {
        if x.is_nan() {
            return "NaN".into();
        }
        if x.is_infinite() {
            return if x > 0.0 { "Infinity".into() } else { "-Infinity".into() };
        }
    }
    repr(x)
}

/// A float JSON value (keeps Python's int / float distinction: `float_value(5.0)` dumps as `5.0`). NaN / inf, which
/// serde_json cannot hold, become null.
pub fn float_value(x: f64) -> Value {
    serde_json::Number::from_f64(x).map(Value::Number).unwrap_or(Value::Null)
}

fn json_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 || (c as u32) > 0x7e => {
                let mut buf = [0u16; 2];
                for u in c.encode_utf16(&mut buf) {
                    out.push_str(&format!("\\u{:04x}", u));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// How `json.dumps` separates items: default (", ", ": "), indented (",", ": " + newlines) or compact (",", ":").
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum JsonStyle {
    Default,
    Indent(usize),
    Compact,
}

fn dump_into(v: &Value, style: JsonStyle, level: usize, out: &mut String) {
    let (item_sep, key_sep) = match style {
        JsonStyle::Default => (", ", ": "),
        JsonStyle::Indent(_) => (",", ": "),
        JsonStyle::Compact => (",", ":"),
    };
    let nl = |out: &mut String, lvl: usize| {
        if let JsonStyle::Indent(n) = style {
            out.push('\n');
            out.push_str(&" ".repeat(n * lvl));
        }
    };
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&num_text(n, true)),
        Value::String(s) => json_str(s, out),
        Value::Array(a) => {
            if a.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                nl(out, level + 1);
                dump_into(x, style, level + 1, out);
            }
            nl(out, level);
            out.push(']');
        }
        Value::Object(o) => {
            if o.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push('{');
            for (i, (k, x)) in o.iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                nl(out, level + 1);
                json_str(k, out);
                out.push_str(key_sep);
                dump_into(x, style, level + 1, out);
            }
            nl(out, level);
            out.push('}');
        }
    }
}

/// `json.dumps(v)` / `json.dumps(v, indent=n)` / `json.dumps(v, separators=(",", ":"))`.
pub fn dumps(v: &Value, style: JsonStyle) -> String {
    let mut out = String::new();
    dump_into(v, style, 0, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn repr_matches_cpython() {
        // values printed by CPython 3.14's repr()
        let cases = [
            (5.0, "5.0"), (0.1, "0.1"), (1e-5, "1e-05"), (1e16, "1e+16"), (1e15, "1000000000000000.0"),
            (1.5e16, "1.5e+16"), (123.456, "123.456"), (-0.0, "-0.0"), (2.5e-7, "2.5e-07"),
            (1.0 / 3.0, "0.3333333333333333"), (1e22, "1e+22"), (100.0, "100.0"), (0.0001, "0.0001"),
            (1234567890123456.7, "1234567890123456.8"),
        ];
        for (x, want) in cases {
            assert_eq!(repr(x), want, "repr({x})");
        }
        assert_eq!(repr(f64::NAN), "nan");
        assert_eq!(repr(f64::NEG_INFINITY), "-inf");
    }

    #[test]
    fn format_specs_match_cpython() {
        let cases = [
            (2.0, "g", "2"), (0.5, "g", "0.5"), (1234567.0, "g", "1.23457e+06"), (3.0, "<6g", "3     "),
            (1e-5, "g", "1e-05"), (12.3456, "9.3f", "   12.346"), (2.675, ".2f", "2.67"), (0.125, ".2f", "0.12"),
            (1.0, "5.1f", "  1.0"),
        ];
        for (x, spec, want) in cases {
            assert_eq!(fmt_f64(x, spec), want, "format({x}, {spec:?})");
        }
        assert_eq!(fmt_i64(42, ">7"), "     42");
        assert_eq!(fmt_str("abc", ">5"), "  abc");
        assert_eq!(fmt_str("abcdef", "4.3"), "abc ");
        assert_eq!(fmt_value(&json!("-"), ">7"), "      -");
        assert_eq!(fmt_value(&json!(1024), ">9"), "     1024");
    }

    #[test]
    fn json_dumps_matches_cpython() {
        let v = json!({"a": [1, 2.0, {"b": "é\n"}], "c": {}, "d": []});
        assert_eq!(
            dumps(&v, JsonStyle::Indent(1)),
            "{\n \"a\": [\n  1,\n  2.0,\n  {\n   \"b\": \"\\u00e9\\n\"\n  }\n ],\n \"c\": {},\n \"d\": []\n}"
        );
        assert_eq!(dumps(&v, JsonStyle::Default), "{\"a\": [1, 2.0, {\"b\": \"\\u00e9\\n\"}], \"c\": {}, \"d\": []}");
        assert_eq!(dumps(&v, JsonStyle::Compact), "{\"a\":[1,2.0,{\"b\":\"\\u00e9\\n\"}],\"c\":{},\"d\":[]}");
        assert_eq!(dumps(&float_value(1e-5), JsonStyle::Default), "1e-05");
    }

    #[test]
    fn python_str_of_containers() {
        assert_eq!(py_str(&json!({"a": "x", "b": [1, 2.5, null]})), "{'a': 'x', 'b': [1, 2.5, None]}");
    }
}
