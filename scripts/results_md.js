#!/usr/bin/env node
// Markdown versions of the two result pages (user, 2026-12-14): docs/results/model-results.md (perf/results.html) and
// docs/results/e2e-results.md (perf/e2e.html). Generated only, never edited by hand.
//
// The pages' OWN code renders them: each page's script runs in a Node vm against a tiny stand-in for the browser
// (elements that keep their innerHTML, a fetch that reads perf/ from disk, a Chart that records its data), so the
// markdown carries exactly what the page shows (totals, model index, every card's title, status, Overall lines,
// description, chart values, verdict lines) without a second copy of any rule. The captured HTML is then converted:
// charts become tables, status colours become the legend's emoji, links point at anchors in the file.
//
//   node scripts/results_md.js            # (re)write both files
//   node scripts/results_md.js --check    # exit 1 if a file is out of date (tests/python/test_results_md.py)
//
// bench/perfdb.py (model results) and bench/e2e/run.py (E2E) run it after every recorded save.
"use strict";
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const ROOT = path.resolve(__dirname, "..");
const PERF = path.join(ROOT, "perf");
const PAGES = [
  { page: "results.html", out: "docs/results/model-results.md", data: "perf/results.json, perf/summary.json" },
  { page: "e2e.html", out: "docs/results/e2e-results.md", data: "perf/e2e-results.json" },
];
const ST_EMOJI = { best: "🟢", near: "🔵", slow: "🟡", missing: "🔴", off: "⚪" };
const BG_EMOJI = { "#16a34a": "🟢", "#2563eb": "🔵", "#ca8a04": "🟡", "#dc2626": "🔴" };

// ------------------------------------------------------------------ browser stand-in
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
class El {
  constructor(tag) {
    this.tag = tag; this.id = ""; this.className = ""; this._html = ""; this.children = []; this.subs = [];
    this.style = {}; this.dataset = {}; this.cfg = null;
    this.classList = { add: c => { this.className = (this.className + " " + c).trim(); }, remove() {}, toggle() {},
                       contains: c => this.className.split(/\s+/).includes(c) };
  }
  set innerHTML(v) { this._html = String(v); this.children = []; this.subs = []; }
  get innerHTML() { return this.inner(); }
  set textContent(v) { this.innerHTML = esc(v); }
  get textContent() { return this.inner().replace(/<[^>]+>/g, ""); }
  appendChild(c) { this.children.push(c); return c; }
  // Only what the pages query inside a card they just built: ".summary" and "canvas".
  querySelector(sel) { const e = new El(sel === "canvas" ? "canvas" : "div"); e.sel = sel; this.subs.push(e); return e; }
  querySelectorAll(sel) {
    const n = sel === "canvas" ? (this._html.match(/<canvas><\/canvas>/g) || []).length : 0;
    return Array.from({ length: n }, () => this.querySelector(sel));
  }
  addEventListener() {} removeEventListener() {} insertAdjacentHTML() {} scrollIntoView() {} setAttribute() {}
  closest() { return null; }
  inner() {
    let h = this._html;
    for (const s of this.subs) {
      if (s.sel === ".summary") h = h.replace('<div class="summary"></div>', `<div class="summary">${s.inner()}</div>`);
      else if (s.sel === "canvas") h = h.replace("<canvas></canvas>", chartTable(s.cfg));
    }
    return h + this.children.map(c => c.outer()).join("");
  }
  outer() {
    let inner = this.inner();
    const st = (this.className.match(/\bst-(\w+)/) || [])[1];
    if (st && /\bcard\b/.test(this.className)) inner = inner.replace("<h3>", `<h3><span class="dot st-${st}"></span>`);
    return `<${this.tag}${this.id ? ` id="${this.id}"` : ""}${this.className ? ` class="${this.className}"` : ""}>` +
           `${inner}</${this.tag}>`;
  }
}
// A chart = the bars the page draws: one row per case (X label), one column per series, values to 3 digits.
function chartTable(cfg) {
  if (!cfg) return "";
  const labels = (cfg.data.labels || []).map(l => (Array.isArray(l) ? l.join(" ") : String(l)));
  const sets = cfg.data.datasets || [];
  const y = (((cfg.options || {}).scales || {}).y || {}).title || {};
  const num = v => (v == null ? "—" : String(+(+v).toPrecision(3)));
  return (y.text ? `<p><i>${esc(y.text)}</i></p>` : "") + "<table><tr><th>case</th>" +
    sets.map(d => `<th>${esc(d.label)}</th>`).join("") + "</tr>" +
    labels.map((l, i) => `<tr><td>${esc(l)}</td>${sets.map(d => `<td>${num(d.data[i])}</td>`).join("")}</tr>`).join("") +
    "</table>";
}

async function renderPage(page) {
  const file = path.join(PERF, page);
  const html = fs.readFileSync(file, "utf8");
  const byId = {};
  const document = {
    getElementById: id => byId[id] || (byId[id] = Object.assign(new El("div"), { id })),
    createElement: tag => new El(tag),
    addEventListener() {}, visibilityState: "visible", title: "",
    head: new El("head"), documentElement: new El("html"),
  };
  const fetch = async url => {
    const p = path.join(PERF, String(url).split("?")[0]);
    const ok = fs.existsSync(p);
    const text = ok ? fs.readFileSync(p, "utf8") : "";
    return { ok, status: ok ? 200 : 404, text: async () => text, json: async () => JSON.parse(text) };
  };
  class Chart { constructor(canvas, cfg) { if (canvas) canvas.cfg = cfg; } destroy() {} update() {} static register() {} }
  // "now" far in the future: every "last updated" prints its absolute date, so the file only changes with the data.
  class FixedDate extends Date { constructor(...a) { if (a.length) super(...a); else super("9999-12-31T00:00:00"); } }
  const ctx = vm.createContext({
    document, fetch, Chart, ChartDataLabels: {}, Date: FixedDate, Math, JSON, console,
    location: { pathname: "/" + page, hash: "", reload() {} }, localStorage: { getItem: () => null, setItem() {} },
    matchMedia: () => ({ matches: false, addEventListener() {} }), getComputedStyle: () => ({ getPropertyValue: () => "" }),
    setInterval: () => 0, setTimeout: () => 0, addEventListener() {}, Promise,
  });
  const scripts = [...html.matchAll(/<script(?: src="([^"]+)")?>([\s\S]*?)<\/script>/g)];
  for (const [, src, body] of scripts) {
    if (src && /^https?:/.test(src)) continue;  // Chart.js from a CDN: the stand-in above
    vm.runInContext(src ? fs.readFileSync(path.join(PERF, src), "utf8") : body, ctx, { filename: src || page });
  }
  for (let i = 0; i < 50 && !(byId.main && (byId.main.children.length || byId.main._html)); i++)
    await new Promise(r => setImmediate(r));  // the page's poll(): fetch -> render
  // The page's static HTML with its filled containers.
  let body = html.slice(html.indexOf("<body>") + 6, html.indexOf("</body>")).replace(/<script[\s\S]*?<\/script>/g, "");
  body = body.replace(/<(\w+)([^>]*)\bid="(\w+)"([^>]*)>[\s\S]*?<\/\1>/g,
                      (m, tag, a, id, b) => (byId[id] ? `<${tag}${a}id="${id}"${b}>${byId[id].inner()}</${tag}>` : m));
  return body;
}

// ------------------------------------------------------------------ HTML -> markdown
const slug = id => decodeURIComponent(id).toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
function hrefOf(h) {
  const m = h.match(/^#\/model\/([^/]+)(?:\/([^/]+))?$/);
  if (!m) return h;
  const model = decodeURIComponent(m[1]), dev = m[2] ? decodeURIComponent(m[2]) : null;
  return "#" + slug(dev ? `c-${model}-${dev}` : `m-${model}`);
}
const decode = s => s.replace(/&nbsp;/g, " ").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"')
  .replace(/&#39;/g, "'").replace(/&amp;/g, "&");

function toMarkdown(html) {
  // tokens: tags and text
  const toks = html.match(/<[^>]+>|[^<]+/g) || [];
  const out = [];        // finished blocks
  let line = "";         // current inline text
  const stack = [];      // open tags { name, attrs }
  let table = null, row = null, cell = null;
  const flush = (prefix = "") => { const t = line.replace(/\s+/g, " ").trim(); if (t) out.push(prefix + t); line = ""; };
  const attr = (a, k) => ((a.match(new RegExp(`\\b${k}="([^"]*)"`)) || [])[1] || "");
  const emit = s => { if (cell !== null) cell += s; else line += s; };
  const headLevel = { h1: "# ", h2: "## ", h3: "### " };
  for (const t of toks) {
    if (t[0] !== "<") { emit(decode(t).replace(/▾/g, "")); continue; }
    const close = t[1] === "/";
    const name = (t.match(/^<\/?(\w+)/) || [])[1];
    if (!name) continue;
    const a = t;
    if (!close) {
      const cls = attr(a, "class"), id = attr(a, "id");
      if (name === "table") { flush(); table = []; continue; }
      if (name === "tr") { row = []; continue; }
      if (name === "td" || name === "th") { cell = ""; continue; }
      if (/^(div|p|section|header|footer|nav|main|h1|h2|h3|br)$/.test(name)) {
        flush(stack.length && stack[stack.length - 1].prefix || "");
        if (id && /^(m|c)-/.test(id)) out.push(`<a id="${slug(id)}"></a>`);
      }
      if (name === "br") continue;
      let prefix = headLevel[name] || "";
      if (/\bmodel-h\b/.test(cls)) prefix = "## ";
      if (name === "h3") prefix = "### ";
      if (name === "h1") prefix = "# ";
      if (name === "h2") prefix = "## ";
      if (/\bdot\b/.test(cls)) { emit((ST_EMOJI[(cls.match(/\bst-(\w+)/) || [])[1]] || "") + " "); }
      // items the page lays out side by side (totals per device, a title's count / last update): " · " between them
      if (name === "span" && /\b(dev|wins|upd)\b/.test(cls)) emit(" · ");
      if (name === "i") {
        const bg = (attr(a, "style").match(/background:\s*(#[0-9a-f]{6})/i) || [])[1];
        if (bg) { emit((BG_EMOJI[bg.toLowerCase()] || "") + " "); stack.push({ name, mark: "" }); continue; }
        emit("*"); stack.push({ name, mark: "*" }); continue;
      }
      if (name === "b" || name === "strong") { emit("**"); stack.push({ name, mark: "**" }); continue; }
      if (name === "code") { emit("`"); stack.push({ name, mark: "`" }); continue; }
      if (name === "a") { emit("["); stack.push({ name, href: hrefOf(attr(a, "href")) }); continue; }
      if (name === "button" || name === "canvas") { stack.push({ name }); continue; }
      stack.push({ name, prefix });
      continue;
    }
    // closing tags
    if (name === "td" || name === "th") { row.push((cell || "").replace(/\s+/g, " ").trim().replace(/\|/g, "\\|")); cell = null; continue; }
    if (name === "tr") { table.push(row); row = null; continue; }
    if (name === "table") {
      if (table.length) {
        const w = Math.max(...table.map(r => r.length));
        const pad = r => [...r, ...Array(w - r.length).fill("")];
        out.push(["| " + pad(table[0]).join(" | ") + " |", "|" + " --- |".repeat(w),
                  ...table.slice(1).map(r => "| " + pad(r).join(" | ") + " |")].join("\n"));
      }
      table = null; continue;
    }
    let k = stack.length - 1;
    while (k >= 0 && stack[k].name !== name) k--;
    if (k < 0) continue;
    const o = stack.splice(k)[0];
    if (o.mark) emit(o.mark);
    else if (o.name === "a") emit(o.href ? `](${o.href})` : "]");
    else if (/^(div|p|section|header|footer|nav|main|h1|h2|h3)$/.test(name)) flush(o.prefix || "");
  }
  flush();
  return out.map(s => s.replace(/\*\*\s*\*\*/g, "").replace(/ +([·,)])/g, " $1")).join("\n\n") + "\n";
}

async function build(p) {
  const md = toMarkdown(await renderPage(p.page))
    .replace(/^\[?← lokinfer\]?(\([^)]*\))?\n\n/m, "");  // the page's "back to the dashboard" link
  return `<!-- Generated by scripts/results_md.js from ${p.data} with perf/${p.page}'s own code. Do not edit: ` +
         `re-run \`node scripts/results_md.js\` (the bench recorders do it on every save). -->\n\n` + md;
}

(async () => {
  const check = process.argv.includes("--check");
  let stale = 0;
  for (const p of PAGES) {
    const md = await build(p);
    const out = path.join(ROOT, p.out);
    const old = fs.existsSync(out) ? fs.readFileSync(out, "utf8") : null;
    if (check) {
      if (old !== md) { stale++; console.log(`${p.out} is out of date: run node scripts/results_md.js`); }
    } else if (old !== md) {
      fs.mkdirSync(path.dirname(out), { recursive: true });
      fs.writeFileSync(out, md);
      console.log(`wrote ${p.out}`);
    }
  }
  process.exit(stale ? 1 : 0);
})().catch(e => { console.error(e); process.exit(2); });
