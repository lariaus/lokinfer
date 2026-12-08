"""Step 4: the reading page, <run>/index.html (static; audio as relative paths).

    .venv/bin/python tests/e2e/qwen_asr/page.py [--run NAME]
    cd e2e-runs/qwen_asr/<run> && ../../../.venv/bin/python -m http.server 8768 --bind 127.0.0.1

Section 1, TTS: per text: the original text, a play button (the Kokoro audio the models heard), then the Python
reference's transcript and every other backend's (Python bf16 baseline, lokinfer Mac GPU, lokinfer iPhone GPU) with
the words that differ from the reference highlighted, their WER against the reference and against the original.
Section 2, recordings: the same without an original text. Filter: "only items where lokinfer differs".
"""
import html
import json
import sys

import numpy as np

from common import BACKENDS, SR, arg, read_audio16, run_dir, write_wav


def main():
    run = run_dir(arg(sys.argv[1:], "--run"))
    rows = json.loads((run / "rows.json").read_text())
    summary = json.loads((run / "summary.json").read_text())
    for r in rows:  # 16-bit copies to play (every browser plays them; audio16 is float32)
        p = run / "audio_play" / f"{r['id']}.wav"
        if not p.exists():
            write_wav(p, np.clip(read_audio16(run, r), -1.0, 1.0), SR)
    labels = {b: BACKENDS[b] for b in BACKENDS}
    page = (PAGE.replace("__DATA__", json.dumps({"rows": rows, "summary": summary, "labels": labels}, ensure_ascii=False)
                         .replace("</", "<\\/"))
            .replace("__TITLE__", html.escape(run.name)))
    (run / "index.html").write_text(page)
    print("wrote", run / "index.html")


PAGE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Qwen3-ASR e2e __TITLE__</title>
<style>
  body { font: 14px/1.45 -apple-system, system-ui, sans-serif; margin: 0 auto; max-width: 1500px; padding: 16px; background: #fafafa; color: #222; }
  h1 { font-size: 20px; margin: 0 0 4px; } h2 { font-size: 17px; margin: 22px 0 6px; }
  .summary { background: #fff; border: 1px solid #ddd; border-radius: 8px; padding: 10px 14px; margin: 10px 0 14px; }
  .summary td, .summary th { padding: 2px 12px 2px 0; text-align: left; }
  .pass { color: #276749; font-weight: 700; } .fail { color: #c53030; font-weight: 700; }
  .controls { display: flex; gap: 14px; align-items: center; position: sticky; top: 0; background: #fafafa; padding: 6px 0; z-index: 2; }
  input[type=search] { flex: 1; padding: 6px 8px; }
  table.items { width: 100%; border-collapse: collapse; background: #fff; table-layout: fixed; }
  table.items td, table.items th { border-bottom: 1px solid #eee; padding: 6px; vertical-align: top; text-align: left; }
  table.items th { background: #f0f0f0; position: sticky; top: 40px; }
  .meta { color: #666; font-size: 12px; } .orig { font-weight: 600; }
  .d { background: #fed7d7; border-radius: 3px; } .w { font-size: 11px; color: #666; white-space: nowrap; }
  .same { color: #276749; font-size: 11px; } .err { color: #c53030; }
  button { padding: 3px 10px; border-radius: 6px; border: 1px solid #bbb; background: #fff; cursor: pointer; }
  button.playing { background: #2b6cb0; color: #fff; border-color: #2b6cb0; }
  tr.diff { background: #fffaf0; }
</style></head><body>
<h1>Qwen3-ASR-1.7B speech-to-text end to end: Python (english-practice) vs lokinfer &mdash; __TITLE__</h1>
<div class="summary" id="summary"></div>
<div class="controls"><input type="search" id="filter" placeholder="Search text / id...">
  <label><input type="checkbox" id="onlyDiff"> only items where lokinfer differs from Python</label><span id="count" class="meta"></span></div>
<h2>1. Text &rarr; Kokoro TTS (Python) &rarr; speech-to-text</h2>
<table class="items" id="tts"></table>
<h2>2. LibriSpeech clips, edge clips, request variants</h2>
<table class="items" id="clip"></table>
<h2>3. Recordings</h2>
<table class="items" id="rec"></table>
<script>
const D = __DATA__, S = D.summary;
const BK = ['python', 'python_b', 'mac_gpu', 'ios_gpu'].filter(b => D.rows.some(r => r.out[b]));
const SHORT = {python: 'Python reference (f16, MPS)', python_b: 'Python bf16 (baseline)', mac_gpu: 'lokinfer Mac GPU', ios_gpu: 'lokinfer iPhone GPU'};
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
function diffWords(ref, hyp) {  // LCS over whitespace words: hyp's words not in the LCS are highlighted
  const a = ref.split(/\s+/).filter(Boolean), b = hyp.split(/\s+/).filter(Boolean);
  const L = Array.from({length: a.length + 1}, () => new Array(b.length + 1).fill(0));
  for (let i = a.length - 1; i >= 0; i--) for (let j = b.length - 1; j >= 0; j--)
    L[i][j] = a[i] === b[j] ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
  const out = []; let i = 0, j = 0;
  while (j < b.length) {
    if (i < a.length && a[i] === b[j]) { out.push(esc(b[j])); i++; j++; }
    else if (i < a.length && L[i + 1][j] >= L[i][j + 1]) i++;
    else { out.push('<span class="d">' + esc(b[j]) + '</span>'); j++; }
  }
  return out.join(' ');
}
const audio = new Audio(); let playing = null;
function play(btn, id) {
  if (playing === btn) { audio.pause(); btn.classList.remove('playing'); playing = null; return; }
  if (playing) playing.classList.remove('playing');
  audio.src = 'audio_play/' + id + '.wav'; audio.play(); btn.classList.add('playing'); playing = btn;
  audio.onended = () => { btn.classList.remove('playing'); playing = null; };
}
function cell(r, b) {
  const o = r.out[b]; if (!o) return '<td class="meta">-</td>';
  if (o.error) return `<td class="err">${esc(o.error)}</td>`;
  const py = r.out.python?.text ?? '';
  let t = b === 'python' ? esc(o.text) : (o.exact_py ? esc(o.text) : diffWords(py, o.text));
  let w = [];
  if (b !== 'python') w.push(o.exact_py ? '<span class="same">= Python</span>' : `WER vs Python ${(100 * o.wer_py).toFixed(1)} %`);
  if (o.wer_orig !== undefined) w.push(`vs original ${(100 * o.wer_orig).toFixed(1)} %`);
  w.push(`${(o.ms / 1000).toFixed(2)} s`);
  return `<td>${t || '<span class="meta">(empty)</span>'}<div class="w">${w.join(' · ')}</div></td>`;
}
const differs = r => ['mac_gpu', 'ios_gpu'].some(b => r.out[b] && !r.out[b].exact_py);
function render() {
  const q = document.getElementById('filter').value.toLowerCase(), only = document.getElementById('onlyDiff').checked;
  let n = 0;
  for (const [kind, el] of [['tts', 'tts'], ['clip', 'clip'], ['recording', 'rec']]) {
    const head = '<tr><th style="width:' + (kind === 'tts' ? '22%' : '12%') + '">' + (kind === 'tts' ? 'Original text' : 'Recording') +
      '</th>' + BK.map(b => `<th>${SHORT[b]}</th>`).join('') + '</tr>';
    const body = D.rows.filter(r => kind === 'clip' ? (r.kind === 'clip' || r.kind === 'edge' || (r.variant && r.kind === 'tts'))
                                                     : r.kind === kind && !(kind === 'tts' && r.variant)).filter(r => !only || differs(r))
      .filter(r => !q || JSON.stringify(r).toLowerCase().includes(q)).map(r => {
        n++;
        const info = kind !== 'recording'
          ? `<div class="orig">${esc(r.text || '(no text)')}</div><div class="meta">${r.id} · ${r.cls} · ${r.voice} · ${r.seconds} s` +
            `${r.context ? ' · context ' + r.context.length + ' chars' : ''}${r.language ? ' · language ' + r.language : ''}</div>`
          : `<div class="orig">${esc(r.id)}</div><div class="meta">${r.seconds} s · ${r.src_rate} Hz</div>`;
        return `<tr class="${differs(r) ? 'diff' : ''}"><td>${info}<button onclick="play(this, '${r.id}')">&#9654; play</button></td>` +
          BK.map(b => cell(r, b)).join('') + '</tr>';
      }).join('');
    document.getElementById(el).innerHTML = head + body;
  }
  document.getElementById('count').textContent = n + ' items';
}
function summaryHtml() {
  const pct = x => (100 * x).toFixed(2) + ' %';
  let h = `<div>Overall: <span class="${S.pass ? 'pass' : 'fail'}">${S.pass ? 'PASS' : 'FAIL'}</span> &mdash; ${S.items} items (${S.tts} TTS, ${S.recordings} recordings).
    WER = word error rate after normalization (case, punctuation, number formats); lower is better.</div><table><tr><th>backend</th><th>vs Python: WER (TTS / recordings)</th><th>identical to Python</th><th>vs original text (TTS)</th><th>verdict</th></tr>`;
  for (const b of BK) {
    const s = S.backends[b]; if (!s) continue;
    const ag = s.agreement;
    h += `<tr><td>${SHORT[b]}</td><td>${ag ? pct(ag.wer) + ' (' + pct(ag.wer_tts) + ' / ' + pct(ag.wer_recording) + ')' : '(reference)'}</td>
      <td>${ag ? ag.exact + ' / ' + ag.n : ''}</td><td>${pct(s.accuracy.wer)}</td>
      <td>${s.pass === undefined ? (b === 'python_b' ? 'baseline' : '') : `<span class="${s.pass ? 'pass' : 'fail'}">${s.pass ? 'PASS' : 'FAIL'}</span>`}</td></tr>`;
  }
  return h + '</table>';
}
document.getElementById('summary').innerHTML = summaryHtml();
document.getElementById('filter').oninput = render; document.getElementById('onlyDiff').onchange = render;
render();
</script></body></html>
'''

if __name__ == "__main__":
    main()
