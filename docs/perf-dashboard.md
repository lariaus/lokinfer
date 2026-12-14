# Performance dashboard

**[built]** The standard way lokinfer reports speed: one grouped bar chart per **(model, device)**. The Y axis is the
E2E average time per forward pass in milliseconds (lower is better), the X axis lists the setups (input cases or
shapes), and each implementation (torch eager, torch.compile, MLX, the lokinfer variants, ...) is a bar of its own
color. Artificial targets are drawn as a dashed grey marker over the group.

| piece | role |
|---|---|
| `perf/results.json` | the only data store: the latest measurement per entry (checked in, human-readable) |
| `bench/perfdb.py` | read/write API for the store (`record`, `remove`, `load`, `machine_state`) |
| `perf/index.html` | main page: renders `perf/pages.json` (the links) and each link's summary JSON; no data of its own |
| `perf/pages.json` | the main page's links: title, href, description, optional summary JSON |
| `perf/summary.json` | derived data (lokinfer #1 counts in total / per device / per model, each card's newest `measured_at`), rewritten by `bench/perfdb.py` on every save (`python bench/perfdb.py` regenerates it) |
| `perf/results.html` | model results page (Chart.js 4.4.1 + chartjs-plugin-datalabels 2.2.0 from CDNs, no build step) |
| `scripts/perf_dashboard.sh` | serves `perf/` on `http://127.0.0.1:8765/` and opens the browser |

| `perf/e2e-results.json` | E2E text-LLM results (schema `lokinfer.e2e.results/1`), written by `bench/e2e/run.py --record` / `bench/e2e/iphone_baselines.py --record`; raw per-run records in `perf/e2e-raw/` |
| `perf/e2e.html` | E2E Text LLM Results page: the same viewer as `results.html` |
| `perf/results-common.js` | code shared by both result pages (loaded before each page's own script): model blocks ordered by last update (newest `measured_at` on any device first) |

**Done means the recorded results meet the goal on every card.** A phase or perf item is complete only when the recorded result pages (perf/e2e.html, perf/results.html) show the goal met on every cell (for a "beat the references" goal: lokinfer #1 on every scenario / case, by a clear margin). Before marking anything done, open the page, quote its #1 counts and compare them with the goal. Side measurements, roofline or "hardware limit" arguments and "no levers left" never substitute; if blocked, say so and ask. (2026-11-30: the Llama 3 E2E phase was closed while perf/e2e.html showed the Mac card at 2 / 6, and had to be reopened.)

**What "explode the references" means (user, revised 2026-12-01)** - (1) lead the fastest references on all three levels independently: kernels, forward pass, E2E pipeline (the leads compound into a faster E2E); (2) have tried really hard to beat ourselves, not only the references, and be close to the hardware ceilings (measured: bandwidth floor for decode, compute peak for prefill). A tie is acceptable only at a proven ceiling (see below).
**NEVER SKIP AHEAD (user, 2026-12-01, asked many times):** Level 1 kernels at every E2E shape must win before the Level 2 forward pass starts, Level 2 before Level 3 E2E -- no "quick" E2E record with losers open; every step begins with its own online research pass; status updates go level by level with the open losers.
**Every shape, every state (user, 2026-12-01: "update the doc to mention that explicitly, that it's every shape"):** the kernel and forward-pass scorecards must cover EVERY op shape that ANY E2E scenario executes on that device -- derived from the scenarios, never hand-picked; measured the standard way (warm, steady state, idle GPU; user, 2026-12-01: kernel benches in a post-decode state are "terrible, no one does that"). Per scenario: every prefill chunk (its row count AND its cached-key position: prompt-xl = chunks at keys 0 / 2k / 4k / 6k; multiturn-warm = the new tokens over the cached prefix), every decode position up to isl + osl, every op of the layer (qkv, attention, o, gate|up + SwiGLU, down, norms, LM head, sampling) and each engine's own chunking for the reference side. A level is "led" only when every case on that list wins; a lead on a subset says nothing about E2E (2026-12-01: kernels + forward pass "all ahead" from an idle GPU and 2k-token prefills only, while the Mac long prompts tied after a decode and iPhone prompt-xl led by only x1.05 -- long-context prefill attention and the post-decode state were never raced).
**Slow E2E cell -> its shapes at kernel level first (user, 2026-12-01: "as soon as you see a slow E2E, test those shapes at kernel level and optimize them first"):** a tie or thin lead on an E2E cell is answered by racing that scenario's op shapes at kernel level against the reference and optimizing the losers there, then the forward pass at those shapes, then re-recording E2E -- never by E2E-level experiments first.
Earlier wording (2026-11-30, superseded by the above): **What "explode the references" means (user, 2026-11-30)** - a port beats the fastest reference frameworks at all three levels, each by its own margin, so the wins compound into a much larger overall lead:
1. kernel level: every kernel beats the references' kernels at every shape the scenarios use (prefill rows, KV lengths, decode), measured sustained (under the device's power cap), not only on a cool first run;
2. forward-pass level: the whole forward pass (prefill chunk, decode step) beats the references' forward pass at every shape of the scenarios;
3. E2E pipeline level: the recorded E2E scenarios beat the references' pipelines on every scenario (TTFT and TPOT).
Winning (3) alone is possible without (1) and (2), but is not the goal: a win on each level is required. A tie at any level is not done; the recorded result pages decide.
**Work the levels in order (user, 2026-12-01: "kernels first to finish, then forward pass, then E2E; do things in order to go faster"):** finish the kernel scorecard (every kernel ahead at every scenario shape), then the forward-pass scorecard, then the E2E scorecard. E2E sessions are long and noisy; a kernel or forward-pass loss shows up there anyway and is far cheaper to find and fix at its own level. Re-record E2E only once levels 1 and 2 are won.
**A tie is acceptable only at a proven hardware ceiling (user, 2026-12-01):** when a kernel is bound by a hardware limit that the references hit too (e.g. Llama 8B decode gate|up / down GEMVs: every engine streams f16 weights at ~338 GB/s vs a ~357 GB/s pure-read ceiling on the M2 Max), a tie at that level is accepted, but only when it is proven: the limit measured directly (a pure read / pure FMA kernel), the references measured at the same limit, and the best attempts (several structurally different kernels, fusions) giving no improvement beyond ~1 % (which could be noise). Otherwise a tie is not done.

## One design for both result pages (user, 2026-11-30)

Both result pages, `perf/results.html` (model results) and `perf/e2e.html` (E2E Text LLM Results), follow one design (user, 2026-11-30): strictly structured JSON data written by the benches + a simple HTML viewer that renders everything client-side.

- **Data:** one strictly structured JSON file per page (`results.json`, `e2e-results.json`), with a schema field and
  required fields, written only by the bench tooling (`bench/perfdb.py`, `bench/e2e/*`). No hand edits, no HTML
  generated by scripts. The viewer validates the schema and the fields and lists malformed rows with the reason
  instead of crashing or guessing.
- **Viewer:** plain HTML + JS, no build step, fetches the JSON, renders everything in the page, polls the JSON and
  reloads itself when its own HTML changes.
- **Consistency:** the two pages are as close as possible in structure, implementation and logic, reusing as much code
  as possible: a feature that applies to both pages goes into `perf/results-common.js` (user, 2026-12-14), and code
  touched by such a feature moves there too, rather than being copied into each page. Same skeleton and section order (header with measurement count and last update, totals line "lokinfer
  #1 in N / M ... (all models)" with per-device counts, colour legend, collapsible model headers with
  their own #1 count), same card layout (title + last updated, "Overall" line(s), description, the chart(s) full width,
  then the per-case verdict lines "best lokinfer (...) k× faster than the best baseline (...)" below the charts), same
  colour code, same win / ratio / geomean rules, same wording. Differences only where the data truly differs: E2E has
  scenarios instead of shapes / cases, and two metrics (TTFT, TPOT) instead of one, so an E2E card shows two charts
  side by side, two Overall lines, a verdict line per scenario and metric, and a scenario counts as #1 only when
  lokinfer is #1 on both metrics.
- **Any change to one page's layout or logic is made to the other in the same change** (or recorded here as a
  deliberate difference). Check both after an edit: sha256 of the untouched page's files unchanged, a headless render of
  each page with no console errors.

What every non-lokinfer bar is and how it is measured: [baselines.md](baselines.md).

## Opening it

```sh
scripts/perf_dashboard.sh            # starts the server if it is not already up, then opens the page
scripts/perf_dashboard.sh --no-open  # server only
PERF_PORT=9000 scripts/perf_dashboard.sh
```

The server is `.venv/bin/python -m http.server --bind 127.0.0.1 --directory perf` (localhost only), started in the
background with `nohup`; its log is `build/perf_dashboard.log`. The script is idempotent: if
`http://127.0.0.1:8765/results.json` already answers, it reuses that server. Stop it with
`pkill -f "http.server 8765"`.

The page polls `results.json` every 3 s and redraws when it changes, so a bench run shows up without a reload.
Charts use a linear y axis (the log-scale toggle was removed, user 2026-12-14). Collapsed sections are remembered
per browser; the data never is. Under each chart, a summary line per case gives the
best lokinfer bar against the best baseline (`N× faster` / `N× slower`) and against the target when one exists.
Tooltips show the full value, the measurement time, the power-state caveat and the notes. Dark mode follows the
system.

## Navigation

**Model index** (both pages, user 2026-12-14): plain links under the colour legend, one line per model in the page's
order: "model: Mac GPU · iPhone GPU · 81 / 84 · 2026-12-07" = the device versions it has (the only links, each to its
card), its #1 count (the section title's numbers; green = all won, red = not all) and the date of its newest
measurement in italic. Styled as a card like the result cards (model name in bold, a hairline between rows,
device links with a soft underline). No table; no other colours. The
model name jumps to its section, a device to that card (`#/model/<name>/<device>`, which also expands a collapsed
section). Built by `modelIndexHTML` in `perf/results-common.js`.

One section per model, the most recently updated first (newest `measured_at` on any device; user, 2026-12-14), each
with its title and one card per device that has measurements (Mac CPU, Mac GPU, iPhone CPU, iPhone GPU; devices without
data are not shown, user 2026-12-14; a model with no data at all shows one red "No data yet" card). **Click a model's title to
collapse / expand its section**; the choice is remembered per browser. The dot next to the title is the worst status
of its cards. Cards sit two per row; a model with more than 8 cases (Kokoro: 16) gets one full-width card per row (user, 2026-11-01). `#/model/<name>` in the URL scrolls to that model, `#/model/<name>/<device>` to that card.

## Recording from a bench

Each bench records what it just measured; recording an entry again overwrites only that entry, so nothing else
has to be re-run.

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the bench/ directory
import perfdb

state = perfdb.machine_state()  # {"low_power_mode": False, "power": "AC", "thermal": "nominal"}
perfdb.record("Kokoro-82M", "Mac CPU", "rand510", "lokinfer fused", median_ms, state=state,
              notes="optional free text shown in the tooltip")
perfdb.remove("Kokoro-82M", device="Mac CPU", impl="lokinfer basic")  # drop retired bars (None = any)
```

Wired in today: `bench/models/bench_kokoro.py` (torch eager, torch MPS, lokinfer basic, lokinfer fused),
`bench/models/bench_kokoro_remote.py` (lokinfer fused or basic on the iPhone CPU, with the device's own state)
`bench/models/bench_mnist.py` (all its columns) and `bench/models/bench_other_baselines.py` (reference
baselines for ResNet-18, MobileNetV2, DCGAN G/D, GPT-2 124M: torch CPU/MPS/compile + MLX via
`bench/models/runners/other_mlx.py`; `--model X` reruns one model). Their own `results_*.json` outputs are unchanged.
Qwen3-ASR-1.7B, with `--record`: `bench/models/bench_qwen3asr.py` (lokinfer basic / fused, Mac),
`bench/models/bench_qwen3asr_iphone.py` (lokinfer fused, iPhone, on-device times),
`bench/models/bench_qwen3asr_baselines.py` (Mac baselines) and `bench/models/record_qwen3asr_iphone_baselines.py`
(iPhone baseline logs); f16, own verification rules: [baselines.md § 8](baselines.md#8-qwen3-asr-17b-f16).
Numbers that come from elsewhere (baselines from `docs/impl-notes/`, targets) are recorded by hand with an
explicit `measured_at` and a `notes` saying where they come from.

## JSON schema

```json
{
 "meta": {
  "models": {
   "Kokoro-82M": {"cases": ["real28", "real117", "rand510"], "description": "..."},
   "MNIST MLP": {"cases": ["B=1", "B=64", "B=1024"], "description": "..."}
  },
  "devices": ["Mac CPU", "Mac GPU", "iPhone CPU", "iPhone GPU"]
 },
 "entries": [
  {"section": "models", "model": "Kokoro-82M", "device": "Mac CPU", "case": "rand510", "impl": "lokinfer fused",
   "value": 1064.0, "unit": "ms", "measured_at": "2026-11-01T14:30:00",
   "state": {"low_power_mode": false, "power": "AC", "thermal": "nominal"},
   "notes": "M3 fused generator + profile fixes"}
 ]
}
```

- **Key**: `(section, model, device, case, impl)`. One entry per key, latest value only: there is no history
  (re-measuring replaces the old number and its timestamp). Git history of the file is the history.
- `value` + `unit`: milliseconds per call by default (E2E, one forward pass, median over runs).
- `measured_at`: local ISO time of the measurement; `state` and `notes` are optional.
- `meta.<section>.<model>.cases` fixes the X-axis order (cases not listed sort after, naturally);
  `description` is the subtitle of that model's cards. `meta.devices` fixes the device order.
  `perfdb.py` merges `DEFAULT_META`'s per-model entries into the file's `meta` on every save (DEFAULT_META wins;
  since 2026-11-19 — before, only a new file got it, and every Llama model added later was missing its description /
  case order on the results page): add a model or a case in `DEFAULT_META`.
- Writes are atomic (temp file + rename), so the page never reads a half-written file.

## Naming conventions

- **section**: `models` (end-to-end model forwards). A later kernel section would use e.g. `kernels`, with
  the kernel family as `model`.
- **device**: exactly one of `Mac CPU`, `Mac GPU`, `iPhone CPU`, `iPhone GPU` (M2 Max Mac, iPhone 18 Pro Max).
  CPU and GPU of the same machine are separate charts: compare CPU to CPU and GPU to GPU.
- **case**: the model's reference input name (`real28`, `real117`, `rand510` for Kokoro) or a shape (`B=64`).
  Qwen3-ASR-1.7B (shown first, "f16 on every device") uses `<stage> <clip length>`: `enc` / `prefill` / `decode` /
  `e2e` × `2s` … `300s`, `1200s`, `30min` (the long ones Mac only; definitions in docs/models/qwen3-asr.md).
- **impl**: frameworks by their usual name (`torch eager`, `torch.compile`, `torch MPS`, `torch.compile MPS`,
  `MLX`, `CoreML`, `ONNX Runtime`). **Any name starting with `lokinfer` is ours** (`lokinfer basic`,
  `lokinfer fused`, `lokinfer GPU`, `lokinfer accelerate`, ...): ours are drawn in greens, after the baselines,
  and the summary compares the best `lokinfer*` bar against the best non-lokinfer bar.
- **`target`** is reserved for an artificial goal (e.g. the iPhone targets derived from the Mac bars in
  `docs/impl-notes/m2-conv-proof.md`): drawn as a dashed marker, never as a bar, never counted as a baseline.
  A chart with only a target still renders (iPhone GPU today).

## Power state ⚠

The project requires every benchmark result to record Low Power Mode and the thermal state, and baselines only
change with Low Power Mode off. Every entry measured by a bench therefore carries `state`
(`perfdb.machine_state()` on the Mac, `RemoteDevice.state()` on the iPhone). The page appends ⚠ to a bar's label
and flags it in the tooltip and summary when `state.low_power_mode` is true, `state.power` is `battery`, or
`state.thermal` is anything other than `nominal` / `unknown`. A ⚠ number is not a valid comparison: re-run it
with Low Power Mode off on AC power. (Today the MNIST numbers carry ⚠: they were measured in Low Power Mode.)


## Timing protocol (every implementation, every device)

Median of the measured runs after a warm-up of **≥ 3 calls and ≥ ~1 s**, measuring **≥ the bench's run count and
≥ ~2 s** — the reference apps' protocol, applied to lokinfer too (`bench_kokoro.timeit`, `bench_remote_models.timed_run`).
The time-based part matters for small models: GPU clocks ramp up under load (DVFS) — on the iPhone a 1-kernel GPU call
takes ~290 µs cold and < 50 µs warm — so a few-milliseconds measurement would time a cold GPU (fixed 2026-11-01;
earlier small-model rows used 3 + 11 calls). iPhone sweeps cool down once at the start (wait for thermal
"nominal", capped at 5 min) and briefly before each model (capped at 60 s) — MLPerf Mobile also breaks between tests,
never between runs (user decision 2026-11-01: "wait a bit, but not much"). Each entry records the thermal state at the
start and end of its case (⚠ if throttled), and `perfdb.record` never replaces an entry measured at "nominal" with a
throttled one: a sweep that started hot measured 35 of 37 rows throttled (25-40 % slower) and overwrote good rows.

**Sustained vs burst (Mac GPU, 2026-11-02).** A dashboard sweep keeps the GPU busy for minutes; mid-size Kokoro
cases then read ~20-25 % slower than in a short loop (s6f 87 vs 69 ms) while the thermal state stays "nominal".
Every implementation is measured the same way (a sweep), so comparisons stay fair; one-off app calls are closer to
the short-loop numbers.

## Apples-to-apples rule (baselines)

Every baseline must run the same model on the same inputs as lokinfer: Kokoro-82M v1.0 weights in f32, the exact
reference cases (`models/kokoro/reference.py`: ids incl. the `[0, …, 0]` padding, the voice row, speed), and the
same amount of work — the output length must equal the reference audio's (600·F samples, i.e. the same durations).
`bench/models/bench_kokoro_baselines.py` enforces it for torch.compile (CPU / MPS) and MLX (via
`bench/models/runners/kokoro_mlx.py` in a separate venv with mlx + mlx-audio; set `LOKINFER_MLX_PYTHON` and
`LOKINFER_MLX_MODEL`). A framework that computes its own durations may land a frame off: within 0.2 % the entry is
recorded with the exact F difference in its notes, beyond that it is not recorded. torch eager / MPS come from
`bench/models/bench_kokoro.py` (english-practice's exact `infer()` math on the same cases).

## iPhone reference baselines

**[built]** `ExecuTorch XNNPACK` (iPhone CPU, Mac CPU) and `MLX Swift` (iPhone GPU, Mac GPU) are reference bars
measured outside the repo: separate measurement apps in `<baselines>/`, signed with LokiHost's bundle
id, so they install over it. They follow the apples-to-apples rule above. Both run the full forward with the
reference durations **forced**, so the output is exactly 600·F samples, which is checked on every run, and both
use f32 weights, which are checked. lokinfer depends on neither framework. Versions, patches, the exact commands to
reproduce each number, and the fairness and fidelity notes (threads, memory entitlement, correlation with the
reference) are in [impl-notes/iphone-baselines.md](impl-notes/iphone-baselines.md). They are recorded with
`<baselines>/scripts/record_baselines.py`.
The same two bars exist for every other model (ResNet-18, MobileNetV2, DCGAN G/D, GPT-2 124M, MNIST MLP) on
"iPhone CPU" / "iPhone GPU". They use the Mac baselines' weights, inputs and cases, are verified on the phone
(rel err ≤ 1e-3 vs torch eager CPU), and run MLX with `MLX_ENABLE_TF32=0`. By default, MLX runs f32 matmuls as
TF32 on the A19 GPU. They are recorded with `<baselines>/other/record_other.py`; see the same impl note.

## Configuration counts (user, 2026-11-02)

A **configuration** is one model × device × case that has a lokinfer number and at least one baseline; lokinfer is
**#1** there when its best variant is at least as fast as the best baseline (targets excluded). Each model title shows
"lokinfer #1 in X / Y configurations" on the right; the bar under the page title shows the total over all models and
the same count per device (Mac CPU, Mac GPU, iPhone CPU, iPhone GPU). Colors in the model titles: green = all, amber =
some, red = none; in the top totals line: green = all, red = not all.

**One rule everywhere (user, 2026-12-14: "they should use the same rule, like really").** Counts, card borders, model
dots and the main page's rows all come from the same per-case test above (on the E2E page a scenario is won when both
TTFT and TPOT are). A card is green only when every case on it is won; otherwise it takes its worst case's colour
(blue within 10 %, amber further, red when lokinfer has no number). The overall geomean line on a card is a summary
figure only and never sets a colour. The pages' rule lives once in `perf/results-common.js` (`status`), the counts in
`bench/perfdb.py` (`_wins`) and e2e.html (`wins`). (2026-12-14: the E2E totals said 21 / 23 while every card was
green, because the borders used the geomean.)

## Card headline and coverage

Each card (model × device) shows, under its title, **"Overall: lokinfer X% faster/slower than best (impl)"**: for
every baseline implementation, the geometric mean over the cases both have of (baseline time / lokinfer time), with
lokinfer's best variant per case; "best" is the baseline with the lowest ratio (the closest competitor). Per-case lines
below the chart give the same comparison case by case.

Coverage rule (user, 2026-11-01): every model has all four device cards — Mac CPU, Mac GPU, iPhone CPU, iPhone GPU —
each with lokinfer's numbers and measured baselines. lokinfer's iPhone numbers come from
`bench/models/bench_remote_models.py` (remote executor in LokiHost); the iPhone baselines from the apps described in
`impl-notes/iphone-baselines.md`.

**Last updated** (2026-11-11): each device card shows, next to its title, when its newest measurement was taken (the
`measured_at` that `bench/perfdb.py` stamps on every record, so updating a row dates it automatically): the time if
today, "N days ago" under 7 days, else the date; the exact timestamp is in its tooltip.

**Data in JSON, pages only render** (user, 2026-11-11): every number a page shows comes from a JSON file
(`results.json`, `summary.json` derived from it on each save, `pages.json`); both pages poll them every 3 s, so the
main page's one-line summary ("#1 in 171/198 · Mac CPU 42/44 · ...", "updated today 12:28" next to the link title) and the results page stay
in sync with no code shared between them.

**Main model table** (user, 2026-11-11): `pages.json` `main_model` names the model being worked on (now
Qwen3-ASR-1.7B; changed on request). The main page shows its "overall results" table from `summary.json` `configs`:
the rows listed in `pages.json` `main_variants` (25, chosen for coverage, not by result: every device and stage at
30 s plus short / long clips; empty = every row with a reference), each with a reference (the fastest baseline): lokinfer, reference (+ implementation), speedup =
reference / lokinfer − 1 (+ = lokinfer faster), the row coloured like the cards (best / near / slow / missing).
Pages reload themselves when their HTML changes on disk (the 3 s polls only refresh data). Polls run only while the tab is
visible (`document.visibilityState`; a hidden dashboard re-parsing results every 3 s loaded the benchmark Mac,
2026-12-01) and refresh at once when it becomes visible.

**Compare switch** (2026-11-11): next to the GPU / CPU filters, `pages.json` `compare` lists what the table compares
lokinfer's latest numbers with: "Reference" (the fastest baseline, default) or "lokinfer <version>" (the latest tag:
`v0.0.3` since 2026-12-08, was `v0.0.2` from 2026-11-14 and `v0.0.1` before): its snapshot `perf/tags/<tag>.json` = `{model: {"<device> <case>": value}}` (from v0.0.3 also an `e2e` section: the tag's lokinfer E2E rows, `{model: {"<device> <case>": {ttft_ms, tpot_ms}}}`, baseline of the full test's step 6); columns latest / 0.0.1 /
speedup (0.0.1 / latest − 1), same colour code; a missing file or value shows N.A (the snapshot is not created yet).
On the results page, the main model's Mac GPU and iPhone GPU cards also draw the latest stable release (the last
tagged `compare` entry only; older releases are not kept) as an extra bar series ("lokinfer 0.0.1", light green),
from the same snapshot; display only (not in the card status, wins or overall figures); N.A (no bar) until the
snapshot exists.

**TODO column sync rule** (user, 2026-11-15): "why do you always forget")**: every time docs/todo.md changes (an item starts, finishes, appears, or its status line changes), update perf/todo.json IN THE SAME TURN — the TODO column of http://127.0.0.1:8766/ (perf/index.html): item statuses, sub-items, eta_hours, and the progress bar's done / total recounted from docs/todo.md's checkboxes of the CURRENT phase only (finished phases are archived off the page, e.g. perf/todo-phase2-archive.json). Then check the served page data (curl 127.0.0.1:8766/todo.json).

**TODO column** (2026-11-11): the main page's right column renders `perf/todo.json` (kept by hand in sync with
`docs/todo.md`): a flat list, one line per item (sub-items one level, only when needed), doing / todo / done, with a single
progress bar over phases 2 + 3 (`progress`: done / total from the detailed `docs/todo.md` checklist; the condensed list is not
counted: a first version counted it and showed 44 % for phase 2 instead of 93 %) and its ETA (those phases'
open items' rough `eta_hours`; 0 = waits on the user or deferred).
