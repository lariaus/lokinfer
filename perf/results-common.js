// Shared by the result pages (results.html: model results, e2e.html: E2E pipeline results). Plain script, loaded
// with <script src="results-common.js"> before each page's own script; anything both pages do goes here.

// Model blocks in "last updated first" order (user, 2026-12-14): a model's update time is its newest measurement
// (measured_at) on any device; models with no measurement go last, in their original order.
function modelsByLastUpdate(models, rows) {
  const newest = {};
  for (const r of rows) if (r.measured_at && r.measured_at > (newest[r.model] || "")) newest[r.model] = r.measured_at;
  return models.map((m, i) => ({ m, i, t: newest[m] || "" }))
    .sort((a, b) => (a.t === b.t ? a.i - b.i : a.t < b.t ? 1 : -1))
    .map(x => x.m);
}

// Display labels for recorded implementation ids, applied by both pages before anything else reads the rows. A
// baseline that is lokinfer itself (the normal build an experimental variant is compared with) is named "lokinfer
// (...)" for the reader but is NOT lokinfer for the win rule (user, 2026-12-14: the megakernel is the special version,
// the per-op graph is just normal lokinfer). Data ids stay as recorded (bench/perfdb.py counts on them).
const IMPL_LABELS = { "lokinfer-megakernel": "lokinfer MegaKernel", "per-op-graph": "lokinfer (normal)" };
const LOKINFER_BASELINES = new Set(["lokinfer (normal)"]);
const implLabel = impl => IMPL_LABELS[impl] || impl;
const isLk = impl => impl.startsWith("lokinfer") && !LOKINFER_BASELINES.has(impl);
// What the reader sees for an implementation: the normal-lokinfer baseline is simply "lokinfer" (user, 2026-12-14).
// The internal name keeps it apart from the contender for the win rule; every name shown on a page goes through this.
const shown = impl => (LOKINFER_BASELINES.has(impl) ? "lokinfer" : impl);
// Subject of a card's "Overall" sentence: "lokinfer", or the special version's name when the baseline is lokinfer itself
// ("lokinfer MegaKernel 3% faster than best (lokinfer)").
const subjectVs = (impls, baseImpl) => (LOKINFER_BASELINES.has(baseImpl) ? impls.filter(isLk).join(" / ") : "lokinfer");
const isTarget = impl => impl === "target";
const RANK = { best: 0, near: 1, slow: 2, missing: 3 };
const worst = sts => sts.reduce((w, s) => (w === null || RANK[s] > RANK[w] ? s : w), null);

// ONE rule for every number and colour on the result pages (user, 2026-12-14: the totals line said 21 / 23 while every
// card was green): a case (one metric of a scenario on the E2E page) is won when lokinfer's best variant is at least as
// fast as the best baseline (targets excluded), exactly bench/perfdb.py _wins / _status and the pages' wins counts.
// A card's colour is its WORST case: best (every case won), near (worst case within 10 %), slow (worse), missing (a
// case has a baseline but no lokinfer number). Cases without a baseline don't count; a card with no baseline at all
// is "best" only if lokinfer has every case.
function status(cases, impls, at) {
  const fastest = (c, pick) => impls.filter(pick).map(i => at(c, i)).filter(Boolean)
    .sort((x, y) => x.value - y.value)[0];
  const sts = [];
  for (const c of cases) {
    const lk = fastest(c, isLk), base = fastest(c, i => !isLk(i) && !isTarget(i));
    if (!base) continue;
    if (!lk) { sts.push("missing"); continue; }
    const r = base.value / lk.value;
    sts.push(r >= 1 ? "best" : r >= 1 / 1.1 ? "near" : "slow");
  }
  if (!sts.length) return cases.every(c => fastest(c, isLk)) ? "best" : "missing";
  return worst(sts);
}

// Routes: "#/model/<model>" scrolls to the model's section, "#/model/<model>/<device>" to that device's card (and
// expands the section if it was collapsed). A route is { model, device } (device null for the section).
const blockId = model => "m-" + encodeURIComponent(model);
const cardId = (model, device) => "c-" + encodeURIComponent(model) + "-" + encodeURIComponent(device);
function routeModel() {
  const m = (typeof location !== "undefined" && location.hash || "").match(/^#\/model\/([^/]+)(?:\/([^/]+))?$/);
  if (!m) return null;
  try { return { model: decodeURIComponent(m[1]), device: m[2] ? decodeURIComponent(m[2]) : null }; }
  catch (e) { return null; }
}
const routeHref = (model, device) =>
  "#/model/" + encodeURIComponent(model) + (device ? "/" + encodeURIComponent(device) : "");
function scrollToRoute(route) {
  if (!route) return;
  const target = (route.device && document.getElementById(cardId(route.model, route.device))) ||
                 document.getElementById(blockId(route.model));
  if (target && target.scrollIntoView) target.scrollIntoView({ block: "start" });
}

// Model index under the colour legend of both result pages (user, 2026-12-14: a small table, no dots, the link text in
// the legend's colours): one row per model, in the page's order, one aligned column per device that any model has;
// the model name links to its section, a device name to that card; a device the model does not have is an empty cell.
// rows: [{ model, st, devices: [{ device, st }] }]; devices: the page's device order.
function modelIndexHTML(rows, devices) {
  const e = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  const cols = devices.filter(d => rows.some(r => r.devices.some(x => x.device === d)));
  return `<table>` + rows.map(r => `<tr><td><a class="st-${r.st}" href="${routeHref(r.model)}">${e(r.model)}</a></td>` +
    cols.map(d => {
      const x = r.devices.find(v => v.device === d);
      return `<td>${x ? `<a class="st-${x.st}" href="${routeHref(r.model, d)}">${e(d)}</a>` : ""}</td>`;
    }).join("") + `</tr>`).join("") + `</table>`;
}
document.head.insertAdjacentHTML("beforeend", `<style>
  .mindex { margin: 0 24px 10px; font-size: 12px; }
  .mindex table { border-collapse: collapse; }
  .mindex td { padding: 1px 14px 1px 0; white-space: nowrap; }
  .mindex a { text-decoration: none; }
  .mindex a:hover { text-decoration: underline; }
  .mindex a.st-best { color: #16a34a; } .mindex a.st-near { color: #2563eb; }
  .mindex a.st-slow { color: #ca8a04; } .mindex a.st-missing { color: #dc2626; }
  @media (max-width: 640px) { .mindex { margin-left: 16px; margin-right: 16px; overflow-x: auto; } }
</style>`);
// A device route opens its model's section if it was collapsed (uses the page's view state and save()).
function openRoute(route) {
  if (route && route.device && state.collapsed[route.model]) { delete state.collapsed[route.model]; save(); }
  return route;
}
