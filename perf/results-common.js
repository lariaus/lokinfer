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
