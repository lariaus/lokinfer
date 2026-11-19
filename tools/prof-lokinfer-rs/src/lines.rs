//! `metal lines` (extension over prof-lokinfer-legacy, D9; the idea of metal-perf's `lines`, docs/impl-notes/research-metal-perf.md): which
//! source lines a kernel's native GPU code comes from. The native binary is the one `metal regs` builds (metal-tt from
//! the package's metallib, compiled with -gline-tables-only): metal-tt keeps the DWARF of the native code (verified
//! 2026-11-18: `__debug_line` / `__debug_info` next to `__text` in the inner GPU Mach-O), so this works for any GPU
//! target metal-tt knows, iPhone ones included, with no shader-cache carving. One step further than metal-perf: the
//! line spans are joined with the applegpu disassembly, so each source line gets instructions (and device loads,
//! waits, spill ops), not just bytes.
use gimli::{EndianSlice, LittleEndian};
use std::collections::BTreeMap;
use std::path::Path;

const GPU_MACHO: [u8; 8] = [0xCF, 0xFA, 0xED, 0xFE, 0x13, 0x00, 0x00, 0x01];

/// The inner GPU Mach-O of a metal-tt output: (sections by name -> bytes, symbols name -> address).
pub struct GpuBinary {
    pub sections: BTreeMap<String, Vec<u8>>,
    pub symbols: BTreeMap<String, u64>,
}

fn u32le(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn u64le(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}
fn cstr(b: &[u8]) -> String {
    String::from_utf8_lossy(&b[..b.iter().position(|c| *c == 0).unwrap_or(b.len())]).to_string()
}

/// Parses the GPU Mach-O that holds `__TEXT,__text` with DWARF (the first one at a non-zero offset whose sections
/// include `__debug_line`).
pub fn read_gpu_binary(file: &[u8]) -> Option<GpuBinary> {
    let mut at = 0usize;
    while let Some(i) = file[at..].windows(8).position(|w| w == GPU_MACHO) {
        let off = at + i;
        at = off + 8;
        if let Some(g) = parse_macho(file, off) {
            if g.sections.contains_key("__debug_line") && g.sections.contains_key("__text") {
                return Some(g);
            }
        }
    }
    None
}

fn parse_macho(b: &[u8], off: usize) -> Option<GpuBinary> {
    if off + 32 > b.len() {
        return None;
    }
    let ncmds = u32le(b, off + 16) as usize;
    let mut p = off + 32;
    let mut sections = BTreeMap::new();
    let mut symbols = BTreeMap::new();
    for _ in 0..ncmds {
        if p + 8 > b.len() {
            return None;
        }
        let (cmd, cs) = (u32le(b, p), u32le(b, p + 4) as usize);
        if cmd == 0x19 {
            // LC_SEGMENT_64: sections of 80 bytes after the 72-byte command
            let nsect = u32le(b, p + 64) as usize;
            for j in 0..nsect {
                let q = p + 72 + 80 * j;
                let name = cstr(&b[q..q + 16]);
                let size = u64le(b, q + 40) as usize;
                let fo = off + u32le(b, q + 48) as usize;
                if size > 0 && fo + size <= b.len() {
                    sections.entry(name).or_insert_with(|| b[fo..fo + size].to_vec());
                }
            }
        } else if cmd == 0x2 {
            // LC_SYMTAB: nlist_64 entries (strx u32, type u8, sect u8, desc u16, value u64)
            let (symoff, nsyms, stroff) = (off + u32le(b, p + 8) as usize, u32le(b, p + 12) as usize, off + u32le(b, p + 16) as usize);
            for k in 0..nsyms {
                let e = symoff + 16 * k;
                if e + 16 > b.len() {
                    break;
                }
                let name = cstr(&b[stroff + u32le(b, e) as usize..]);
                symbols.insert(name, u64le(b, e + 8));
            }
        }
        p += cs;
    }
    Some(GpuBinary { sections, symbols })
}

/// Address spans of the line table: (start, end, file path, line), sorted by start.
pub fn line_spans(g: &GpuBinary) -> Result<Vec<(u64, u64, String, u64)>, String> {
    let empty: Vec<u8> = Vec::new();
    let sec = |n: &str| EndianSlice::new(g.sections.get(n).map(|v| v.as_slice()).unwrap_or(&empty), LittleEndian);
    let dwarf = gimli::Dwarf {
        debug_abbrev: sec("__debug_abbrev").into(),
        debug_info: sec("__debug_info").into(),
        debug_line: sec("__debug_line").into(),
        debug_str: sec("__debug_str").into(),
        debug_line_str: sec("__debug_line_str").into(),
        ranges: gimli::RangeLists::new(sec("__debug_ranges").into(), sec("__debug_rnglists").into()),
        ..Default::default()
    };
    let mut rows: Vec<(u64, String, u64, bool)> = Vec::new();
    let mut units = dwarf.units();
    while let Some(h) = units.next().map_err(|e| e.to_string())? {
        let unit = dwarf.unit(h).map_err(|e| e.to_string())?;
        let Some(lp) = unit.line_program.clone() else { continue };
        let mut r = lp.rows();
        while let Some((header, row)) = r.next_row().map_err(|e| e.to_string())? {
            let file = row.file(header).map(|f| {
                let mut s = String::new();
                if let Some(dir) = f.directory(header) {
                    if let Ok(d) = dwarf.attr_string(&unit, dir) {
                        s.push_str(&d.to_string_lossy());
                    }
                }
                if let Ok(n) = dwarf.attr_string(&unit, f.path_name()) {
                    let n = n.to_string_lossy();
                    if n.starts_with('/') || s.is_empty() {
                        s = n.to_string();
                    } else {
                        s = format!("{s}/{n}");
                    }
                }
                s
            }).unwrap_or_default();
            rows.push((row.address(), file, row.line().map(|l| l.get()).unwrap_or(0), row.end_sequence()));
        }
    }
    let mut spans = Vec::new();
    for w in rows.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        if !a.3 && b.0 > a.0 {
            spans.push((a.0, b.0, a.1.clone(), a.2));
        }
    }
    spans.sort_by_key(|s| s.0);
    Ok(spans)
}

/// One disassembled instruction: absolute `__text` address, size, mnemonic.
pub struct Instr {
    pub addr: u64,
    pub size: u64,
    pub op: String,
}

/// applegpu's compiler_explorer output -> instructions at absolute `__text` addresses: each "<kind> shader:" /
/// "<kind> shader prolog:" / "<kind> <name>:" block is offset by its symbol's address, unless the output already uses
/// absolute offsets (it does when helper functions exist besides the prolog and main).
pub fn parse_disassembly(dis: &str, g: &GpuBinary) -> Vec<Instr> {
    let headers: Vec<&str> = dis.lines().filter(|l| !l.starts_with(' ') && l.ends_with(':')).collect();
    let absolute = headers.iter().any(|h| !h.ends_with("shader:") && !h.ends_with("shader prolog:"));
    let mut out = Vec::new();
    let mut base = 0u64;
    for l in dis.lines() {
        if !l.starts_with(' ') && l.ends_with(':') {
            let sym = if l.ends_with("shader prolog:") { "_agc.main.constant_program" } else if l.ends_with("shader:") { "_agc.main" } else { "" };
            base = if absolute { 0 } else { g.symbols.get(sym).copied().unwrap_or(0) };
            continue;
        }
        let t = l.trim_start();
        let Some((a, rest)) = t.split_once(':') else { continue };
        let Ok(addr) = u64::from_str_radix(a.trim(), 16) else { continue };
        let mut it = rest.split_whitespace();
        let Some(hex) = it.next() else { continue };
        let op = it.next().unwrap_or("").to_string();
        out.push(Instr { addr: base + addr, size: (hex.len() / 2) as u64, op });
    }
    out
}

#[derive(Default, Clone)]
pub struct LineStat {
    pub instrs: u64,
    pub bytes: u64,
    pub device_loads: u64,
    pub device_stores: u64,
    pub waits: u64,
    pub spills: u64,
    pub first_addr: u64,
}

/// Per (file, line): instruction statistics, plus the instructions no span covers (file "", line 0).
pub fn attribute(instrs: &[Instr], spans: &[(u64, u64, String, u64)]) -> BTreeMap<(String, u64), LineStat> {
    let mut m: BTreeMap<(String, u64), LineStat> = BTreeMap::new();
    for ins in instrs {
        let i = spans.partition_point(|s| s.0 <= ins.addr);
        let key = if i > 0 && ins.addr < spans[i - 1].1 { (spans[i - 1].2.clone(), spans[i - 1].3) } else { (String::new(), 0) };
        let e = m.entry(key).or_insert_with(|| LineStat { first_addr: ins.addr, ..Default::default() });
        e.instrs += 1;
        e.bytes += ins.size;
        e.first_addr = e.first_addr.min(ins.addr);
        match ins.op.as_str() {
            "device_load" => e.device_loads += 1,
            "device_store" => e.device_stores += 1,
            "wait" => e.waits += 1,
            o if o.starts_with("stack_") => e.spills += 1,
            _ => {}
        }
    }
    m
}

/// The source text of `file:line` (paths from the DWARF: absolute, or relative to the repo).
pub fn source_line(root: &Path, file: &str, line: u64) -> String {
    if file.is_empty() || line == 0 {
        return String::new();
    }
    let p = if Path::new(file).is_absolute() { Path::new(file).to_path_buf() } else { root.join(file) };
    std::fs::read_to_string(&p).ok()
        .and_then(|t| t.lines().nth(line as usize - 1).map(|l| l.trim().to_string()))
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disassembly_bases_and_attribution() {
        let mut symbols = BTreeMap::new();
        symbols.insert("_agc.main.constant_program".to_string(), 0u64);
        symbols.insert("_agc.main".to_string(), 0xc0u64);
        let g = GpuBinary { sections: BTreeMap::new(), symbols };
        let dis = "compute shader prolog:\n   0: 0501080d10c43200     device_load      0, i32\n   8: 3800                 wait             0\n\n\
                   compute shader:\n   0: 0e11421a00000000     isub             r4, r1, 1\n   8: 0511180d10c41200     device_load      0\n  10: 8800                 stop\n";
        let ins = parse_disassembly(dis, &g);
        assert_eq!(ins.iter().map(|i| i.addr).collect::<Vec<_>>(), vec![0x0, 0x8, 0xc0, 0xc8, 0xd0]);
        assert_eq!(ins[1].size, 2);
        let spans = vec![(0x0, 0x10, "a.metal".to_string(), 3), (0xc0, 0xc8, "a.metal".to_string(), 7),
                         (0xc8, 0xd2, "a.metal".to_string(), 9)];
        let m = attribute(&ins, &spans);
        let l3 = &m[&("a.metal".to_string(), 3)];
        assert_eq!((l3.instrs, l3.device_loads, l3.waits, l3.bytes), (2, 1, 1, 10));
        assert_eq!(m[&("a.metal".to_string(), 9)].instrs, 2);
        assert!(!m.contains_key(&(String::new(), 0)));
    }
}
