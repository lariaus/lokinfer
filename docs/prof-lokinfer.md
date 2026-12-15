# prof-lokinfer: the profiler in Rust

> **Before any kernel work, read [how-to-optimize-kernels.txt](how-to-optimize-kernels.txt)** (the user's kernel optimization checklist).

Status (2026-11-19): **the profiler** (`tools/prof-lokinfer`; named `prof-lokinfer-v2` while it was ported, renamed
2026-11-19 by the user's decision). The Python tool it reproduces is now `tools/prof-lokinfer-legacy`
(`python/lokinfer/prof/`), kept as the reference of the parity tests. Parity port complete and reviewed (every command;
D0-D8 in docs/todo.md "prof-lokinfer-v2" (its historical name)); extensions built: `peaks`, `access-pattern`,
`idle-gap`, `lines`, `power`, `--power` (gpudebug replay dropped). Install with `tools/install-prof-tools.sh`. This
page is the design, the parity contract, the module map and the test plan; usage: [profiling.md](profiling.md).

## Goals

1. **The same tool**: every command, flag, default and text output of prof-lokinfer (`run`, `overhead`, `tune`,
   `autotune`, `counters`, `ls`, `compare`, `report`, `trace`, `sample`, `metal ...`, `torch`, `devices`, `_workload`),
   and the same artifacts (`run.json` in the `lokinfer-prof/1` schema, `raw_profile.json`, `ir/*.mlir`, `report.html`,
   `trace_summary.json` / `.txt`, `perf/tuning/<device>.jsonl` records, `runtime_options.json` writes). A run written
   by either tool is read by the other and by mlogs-viewer. `mlogs-viewer` and `prof-torch` get Rust equivalents too
   (`prof-lokinfer viewer ...`, `prof-lokinfer torch ...`).
2. **Unit tests in Rust** (`cargo test`) for every pure part, plus **parity tests** that run both tools on the same
   inputs and compare the outputs.
3. **Then extensions** that the Python tool does not have, inspired by metal-perf
   ([impl-notes/research-metal-perf.md](impl-notes/research-metal-perf.md)): measured device peaks (Mac and iPhone),
   access-pattern probes over lokinfer's real read orders, per-source-line code attribution of GPU binaries, idle-gap
   checks, GPU clock / power capture next to A/B results, gpudebug replay. Extensions are Rust-only (new subcommands or
   new flags): they never change an existing command's output, so parity holds.

## The split: native Rust vs the Python engine

lokinfer's models (`models/*/model.py`, `python/lokinfer/prof/targets.py`) are built with the Python API, the
runtime is reached through `lokinfer._lokinfer` (pybind) and the remote iPhone through `lokinfer.remote`. Re-creating
that in Rust would be a second frontend, not a profiler port. So:

| Rust (native) | Python engine (`python -m lokinfer.prof.engine`) |
|---|---|
| CLI parsing, help, defaults, validation | build a target (`targets.target_for` + `build`), its inputs / remote inputs |
| run directories, `ls`, `compare`, `report`, viewer HTTP server | timed calls (dashboard protocol), profiled calls (`set_profile` / `take_profile`), IR passes |
| `analysis.py` (all of it: categories, signatures, FLOPs / bytes, speed of light, tables, timeline, memory, dispatches, IR stats, torch runs, compare) | the remote device (LokiHost: load, run2, profile, cb_times, gpu_inspect) |
| `metal.py` tooling: metal-nm / metal-objdump / metal-lipo / metal-tt / applegpu, AIR stats, source lookup, xctrace record / export / summaries, sample(1) | `gpu_inspect` (pipeline stats) on the Mac, the kernel scratch-result table (`bytes_of`) |
| overhead statistics (`call_breakdown`, `summarize`), tune grid / ranking | overhead measurement loop (`measure`: host windows + command-buffer times) |
| autotune: spaces, strategies (explicit / grid / local / random), successive halving, budget fitting, rule synthesis, results store, `--apply` | the tuner's runner (prepare a config = an executable with those options; warm; time N calls) |
| phone-busy check, device-pid lookup, `devices` printing | the `workload` loop (for xctrace / sample to attach to), the PyTorch reference profile (`torch_prof`) |

The engine (`python/lokinfer/prof/engine.py`) is one long-lived process per Rust command, speaking **JSON lines**: a
request `{"id", "cmd", ...}` per stdin line, a reply `{"id", "ok": true, ...}` or `{"id", "ok": false, "error"}` on
stdout, preceded by any `{"log": line}` messages, which the Rust side prints on its own stdout (where the Python tool
prints them). Replies go to a private duplicate of fd 1; fd 1 itself is pointed at stderr, so whatever lokinfer, numpy
or the editable install's rebuild step print never corrupts the protocol (the client also skips any non-reply line).
It reuses the Python tool's own functions (`collect.timed`, `ir_passes`, `write_ir`, `overhead.measure`,
`call_breakdown`, the tuner's `make_runner`, `torch_prof.per_op_events`), so both tools measure the same way.

| cmd | does | returns |
|---|---|---|
| `hello` | imports lokinfer | `{"python", "lokinfer", "root", "pid"}` |
| `target_info` | `targets.target_for` without building | title, name, default case, has a torch reference |
| `profile` | `collect.profile_lokinfer`'s measurement half into the run directory the Rust tool made: build, time, profile, `raw_profile.json`, IR files | meta pieces, settings, e2e list, IR pass names / files, the scratch table of the kernels present |
| `overhead` | `overhead.run_overhead` / `_run_overhead_remote`'s measurement (variants alternate per round) | names, configs, per-call rows per variant (the Rust tool summarizes and prints) |
| `tune_open` / `tune_prepare` / `tune_warm` / `tune_time` / `tune_close` | `workloads.get` + `make_runner`, then the runner's operations (the Rust tuner drives them through its `Runner` trait) | runner / handle ids, per-call seconds |
| `gpu_inspect` | `metal.inspect_local` / `inspect_remote` (writing the binary archive) | device + functions JSON |
| `default_metallib` | the metallib the Python package loads | path |
| `devices` | the Mac GPU probe and LokiHost info | names / info / errors (the Rust tool prints) |
| `trace_drive_start` / `trace_drive_stop` | the iPhone trace's load + drive thread | a drive id |
| `torch_profile` | `torch_prof.profile_torch`'s measurement half into the run directory the Rust tool made | per-op events, e2e list, meta pieces |
| `py_analysis` | the Python analysis on given inputs (parity checks) | run / compare JSON |

`python -m lokinfer.prof.engine workload MODEL --device D [--case C] [--inputs NPZ]` is the loop process `trace` and
`sample` attach to (prints `ready` after 1 s of warm-up, runs until killed).

Rust owns the policy (which calls, how many, when to stop, what to write); the engine is a thin executor. Commands that
run nothing (`ls`, `compare`, `report`, `metal list/air/air-stats/source` with `--metallib`, the viewer) never start
Python; `metal` without `--metallib` starts it once to learn the package's metallib path.

## Parity contract

"The same output" is tested byte for byte where the Python tool's output is deterministic:

- **Floats**: Python's shortest round-trip `repr` (e.g. `1e-05`, `0.1`, `1e+16`, `5.0`) for JSON; Python's format-spec
  semantics for the text tables (`{x:9.3f}`, `{x:g}`, `{x:5.1f}%`, `{x:>10}` on str / int). the Rust tool has a `pyfmt` module
  for both (Rust's `{}` differs: `1e-5`, `0.00001`, no `.0`).
- **JSON**: `json.dumps(obj, indent=1)` (2-character separators, insertion-ordered keys, `NaN` / `Infinity` literals,
  `\uXXXX` escapes for non-ASCII) for files, and the compact `separators=(",", ":")` form for the report payload.
  the Rust tool keeps objects in insertion order (serde_json `preserve_order`) and serializes with its own writer.
- **Statistics**: `statistics.median`, `statistics.fmean` (which uses `math.fsum`: exact summation; the Rust tool implements
  Shewchuk's algorithm as CPython does), the percentile picks of `analysis.percentiles`, and the builtin `sum()` of
  floats, which since CPython 3.12 is Neumaier-compensated (a plain left fold differs in the last digit on ~all runs).
- **Float parsing**: serde_json's default float parser is not correctly rounded (it read 25.278499999999998 one ulp
  high, which printed 25.279 instead of 25.278); the crate enables serde_json's `float_roundtrip` feature.
- **Randomness**: the tuner's `random` strategy uses `random.Random(0)`: the Rust tool implements CPython's Mersenne Twister
  (`init_by_array` seeding, `getrandbits`, `_randbelow`, `choice`), so the same seed draws the same configs.
- **Sorting**: Python's `sorted` is stable; the Rust tool uses stable sorts with the same keys (ties keep insertion order).
  Where Python iterates a `set` before sorting (`compare_runs` rows of equal size, time-profile totals in trace
  summaries), its tie order depends on the process's hash seed; the Rust tool uses first-seen order, and the parity tests compare
  those rows with ties normalized.
- **Regexes**: the category / AIR / disassembly / sample regexes are re-expressed for Rust's `regex` crate (no
  look-around there: the one negative look-ahead, `upsample(?!_conv)`, is implemented as a match + check).
- **Not byte-comparable** (timing-dependent): timings, run ids (timestamps), machine state; those are compared on
  structure and keys.

## Crate layout (`tools/prof-lokinfer-rs/`)

```
Cargo.toml              edition 2021, Rust 1.95 (rust-toolchain.toml); deps: serde_json (preserve_order,
                        float_roundtrip), regex, roxmltree (xctrace XML), chrono, tiny_http (viewer). No CLI framework.
src/main.rs             entry (restores default SIGPIPE so `... | head` ends quietly)
src/cli.rs              the commands (same names, flags, defaults and printed lines as cli.py), `torch`, `viewer`,
                        the hidden `_analysis` parity entry point, the tuner's EngineRunner
src/argp.rs             an argparse work-alike (usage / error texts, exit 2, prefix matching, append, nargs)
src/commands_metal.rs   metal / trace / sample / counters
src/pyfmt.rs            Python float repr, format-spec, json.dumps writer
src/stats.rs            median, fmean (fsum), percentiles, sum() (Neumaier)
src/pyrandom.rs         CPython MT19937 (Random(seed), choice)
src/engine.rs           the Python engine client (spawn, request / reply, log lines, workload command)
src/paths.rs            repo root, runs_dir ($LOKINFER_PROF_DIR), new_run_dir, local config, phone-busy check
src/analysis.rs         analysis.py
src/collect.rs          profile_lokinfer / profile_torch orchestration, console summary, notes_for
src/report.rs           report.py (reads python/lokinfer/prof/web/app.html: one shared asset)
src/viewer.rs           viewer.py (routes, list_runs, safe paths, ensure_server / stop / url_for)
src/metal.rs            metal.py (AIR, native, regs, xctrace, summaries, sample)
src/overhead.rs         overhead.py's statistics and printouts
src/tune/{config,space,search,rules,store}.rs   lokinfer/tune
tests/                  metal_parsers.rs (+ metal_fixtures/), tune_tests.rs
```

`tools/prof-lokinfer` (a shell wrapper next to `tools/prof-lokinfer`) builds the crate when the binary is missing or
older than a source file (`cargo build --release`, cached in `build/prof-lokinfer/`) and runs it from any directory;
`tools/install-prof-tools.sh` links it. The engine runs with the repo's `.venv` (the same interpreter as the Python
tool). The crate directory is `tools/prof-lokinfer-rs/` because the wrapper needs the `tools/prof-lokinfer` name.

## Tests

- `cargo test` (in `tools/prof-lokinfer-rs/`, `CARGO_TARGET_DIR=../../build/prof-lokinfer`): 57 tests:
  pyfmt (repr / format-spec corner cases), fsum, MT19937 (CPython-generated sequences), analysis (categories, FLOPs,
  bytes, helpers against Python values), argp, metal parsers (the fixtures of `tests/tools/test_prof_metal.py`, outputs
  byte-identical to Python's), tune / overhead (the fake runners of `tests/tools/test_tune.py`; logs, records and
  printouts byte-identical to Python's).
- `tests/tools/test_prof_parity.py` (pytest, seconds): the Python analysis and the the Rust tool binary's hidden `_analysis`
  entry point (JSON in, `json.dumps(indent=1)` out) on the analysis fixtures and on a sample of recorded runs
  (`build_run`, `build_torch_run`, `compare_runs`, `notes_for`, the console summary); `report` (report.html), the
  viewer's JSON routes, `ls` / `compare` of both tools on real runs; argparse errors; the engine protocol.
- Verified once by hand (2026-11-18): `build_run` identical on all 775 recorded lokinfer runs; report.html on 31; the
  console summary + notes on 111; `metal list / air / air-stats / source / info / regs` identical; a live `run`,
  `overhead`, `tune`, `autotune`, `torch`, `sample`, `trace` and `devices` on MNIST / the Mac (same printed lines up to
  timings, same files and run.json keys).

## Extensions (D9, after parity)

From the metal-perf study ([impl-notes/research-metal-perf.md](impl-notes/research-metal-perf.md)), in order:
1. **`peaks` [built 2026-11-18]**: measured DRAM read bandwidth per GPU. Kernel `probe_read_gpu`
   (`kernels/gpu/f16_basic.metal` `lk_probe_read`: grid-stride 16-byte reads, 4 independent loads in flight per
   iteration, XOR accumulator stored only under an impossible condition), run through the engine as one lokinfer
   graph over `--buffers` resident constant buffers (distinct contents: LokiHost dedups identical weights) larger
   than the SLC, so it runs on the Mac in process and on the iPhone through LokiHost's RUN2 with no protocol change.
   Times are per-kernel GPU timestamps from the profiler in **serialized** mode: in stream mode the independent probe
   kernels overlap and share timestamps (single samples of 900,000 "GB/s"); the result is the median per grid size
   (the first kernel of a call can still carry a skewed start stamp, so the table shows the p90-p10 band, not a max).
   `--save` merges it into `perf/device_probes.json` (machine-written; `perf/device_peaks.json` stays curated, with
   the probe cited in its `source`).
   Mac (M2 Max, 4 x 512 MiB): 324-334 GB/s at 16-64 K threads, 347 at 256 K, **363.6 GB/s at 1 M threads** (metal-perf:
   366.7; same kernel without serialization and host-timed: 337). **iPhone (A20 Pro GPU, applegpu_g19p, 4 x 128 MiB): 110-112 GB/s at
   every grid, 111.7 at 1 M threads**: the first measured streaming ceiling on the phone. It confirms the curated
   112 GB/s (taken from the in-model LM head) and so that the decode GEMVs (103-111 GB/s) already run at DRAM speed;
   (spec sites list ~77 GB/s for the previous A19 Pro's LPDDR5X-9600 on 64 bits; this phone's A20 Pro measures well above that).
2. **`access-pattern` [built 2026-11-18]**: kernel `probe_rows_gpu` (`lk_probe_rows`): metal-perf's row-wise order
   (each lane walks its own row: 32 rows per load instruction, like a per-row fragment loader) vs the tiled order
   (512 contiguous bytes per instruction), same bytes, `--rows` / `--row-bytes` set to a real kernel's geometry.
   Mac (34816 x 2560 B, 12 copies): row-wise 268 GB/s at every step size, tiled 355: **row-wise = 76 % of tiled**
   (metal-perf: 272 / 363.5). **iPhone (6 copies): row-wise 81 GB/s, tiled 110: 73 %**. So a kernel whose lanes
   stream separate rows (the few-row MMA path, the iPhone tensor-op loader's per-row fragments) loses ~25 % of DRAM
   bandwidth when memory-bound, on both devices; run the probe with the kernel's real geometry before a repack.
3. **`lines` [built 2026-11-18]** (a top-level command, so `metal`'s choices / errors stay Python's): native GPU
   instructions per source line. The open question of the metal-perf study is answered: **metal-tt's native output
   keeps the DWARF of the native code** (the inner GPU Mach-O, magic `CF FA ED FE 13 00 00 01`, has `__debug_line`,
   `__debug_info`, `__debug_ranges`, `__debug_str` next to `__text`; the package's metallib is built with
   `-gline-tables-only`, `LOKI_METAL_DEBUG_INFO=ON`), so no shader-cache carving is needed and any metal-tt target
   works. `src/lines.rs`: Mach-O sections + symbol table (`_agc.main` / `_agc.main.constant_program` = the shader /
   prolog bases in `__text`), the line program through gimli, joined with the applegpu disassembly `metal regs` already
   makes: per line the instructions, device loads, waits and spill ops (metal-perf counts bytes only), `--mode layout`
   for address-ordered runs (a loop's header appears at its start and back edge). iPhone targets (`--arch
   applegpu_g19p`, the A20 Pro; metal-tt's `ios` platform): applegpu does not decode that ISA (50 of 2786 bytes), so the
   report falls back to code bytes per line and says so. First result, `lk_q4_gemv_ks_4x4_f32` (4-bit decode GEMV):
   56 % of its 373 Mac instructions (55 % of the iPhone code bytes) are the nibble unpack + dot (f16_fused.metal
   3245-3246 + the inlined `dot`), 8 device loads in the K loop: ALU headroom next to a DRAM-bound kernel.
   Limit: Metal 4 tensor-op (MPP `cooperative_tensor`) kernels cannot be compiled offline at all (`applegpu-nt:
   unsupported deferred-static-alloca-size function body`), so `lines` (and `metal regs`) do not cover the
   `lk_f16t_*_nax` GEMMs; their sizes come from the runtime pipelines only.
   Function constants (2026-12-15, Metal toolchain 27.2): metal-tt refuses any kernel that declares one ("cannot
   lower module with unresolved function constants": every steel / Q4_0 GEMM reading lk_gemm_al_fc (41) or
   lk_q_aligned_fc (40)); a pipelines script with `specialized_functions` + `constant_values` (metal-pipelines-script(5)
   in the toolchain's man5) then fails with "cannot find private metadata" on the package metallib. Workaround: copy
   kernels/gpu/f16_fused.metal, replace the two constant pairs by `constant bool lk_gemm_al = true;` /
   `constant bool lk_q_al = true;`, compile it with the build's flags (build.ninja: `metal -std=metal4.1
   -mmacosx-version-min=27.0 -O3 -frecord-sources -gline-tables-only -I kernels/gpu -I .`, ~13 s) + `metallib`, then
   `prof-lokinfer metal --metallib <it> regs ...` / `lines --metallib <it> ...` (options before the subcommand).
   First use: Q4_0 64x64 GEMMs 61 GPRs (832 threads) vs lk_f16o_gemm_64x64 65 (768).
4. **`idle-gap` [built 2026-11-18]**: a model's first-call latency after idle periods (engine `idle_gap`: the target
   warmed up, then per round and idle length, shuffled per round: one call to return to steady state, sleep, one timed
   call; Mac host wall time, iPhone on-device RUN2 time). Not metal-perf's private-memory kernel: lokinfer's
   question is what a user waiting after a pause gets. Mac GPU (3 rounds, medians): GPT-2 prefill 4.65 ms steady ->
   9.1 ms after 50 ms idle, 12.0-12.4 after 0.25-1 s, 30-40 after >= 1.5 s; Kokoro (case app59f) 49.6 ms -> 52.5 /
   67-75 / **87-90 ms (+40 ms, 1.8x) after >= 1.5 s**. iPhone GPU (on-device RUN2 times, so no network in them):
   Kokoro 64.7 ms steady -> **92.5 ms after only 50 ms idle (+28 ms)**, 97-107 ms (+32..+42 ms, 1.5-1.65x) after
   0.25-5 s: the phone has no grace period at all.
   **Where the time goes** (`--profile`: per-kernel timestamps on the timed calls, split into GPU busy, CPU kernels,
   encode and sync waits). Mac Kokoro after >= 1.5 s: CPU kernels unchanged (13 ms), GPU busy +8-12 ms (GPU clock),
   GPU idle +20-27 ms (launch latency of a GPU that powered down). iPhone Kokoro: CPU kernels **7 -> 35 ms after
   only 50 ms idle**, every CPU kernel 3-6x slower (LSTM 3.5 -> 21.7 ms): the CPU clock drops within ~50 ms and a
   call that mostly waits on the GPU never looks busy enough to ramp it back (an Apple forum thread reports the same
   for alternating CPU / GPU phases, developer.apple.com/forums/thread/768160; M1 P-cores need ~70 ms from idle to
   full clock, eclecticlight.co 2022-05-31); plus GPU busy +13-17 ms after >= 0.5 s. QoS user-interactive on the
   calling thread changes nothing.
   **Mitigations** (`--prewarm tiny|busy|cpu|gpu|both|model`, `--burn`, `--lead`, `--keepalive`, `--set`), extra ms
   after 1.5 s idle: a tiny GPU dispatch before the call or every 100 ms: no effect; a memory-bound 64 MiB GPU read:
   partial (Mac +27); 100 ms of CPU GEMM: iPhone CPU kernels back to 7 ms (+45 -> +13, the rest GPU clock);
   **one throwaway call of the model right before the real one**: Mac +35 -> +1.5 ms; iPhone fixes the GPU half only
   (CPU stays slow); **runtime option `gpu.wait_spin_ms=500` (new: GPU waits spin instead of blocking, keeping the
   core busy)**: iPhone +28 -> +1.2 ms after 50 ms idle, and **with the throwaway call: +0.7..+1.2 ms after 1.5-5 s**
   (steady state unchanged, 65.9 vs 65.8 ms). Default stays 2 ms (user decision, 2026-11-18; a core spins while the GPU works: a battery cost
   not measured here). For an interactive app: issue one warm-up call when the user starts an action (e.g. starts
   recording / typing), and spin during waits in latency-critical sessions. The dashboard / bench protocol (back-to-back calls) never sees
   this; interactive TTS / STT pays it on every utterance after a pause.
5. **`--power` [built 2026-11-18]** on `run`, `overhead`, `tune`, `autotune` (Mac): powermetrics (`gpu_power,cpu_power`,
   100 ms, plist records; needs `sudo -n powermetrics`, which this Mac's sudoers allows) sampled in a thread, samples
   time-stamped on arrival (powermetrics' own timestamp has 1 s resolution) and attributed to the measured phases the
   engine reports (`windows`: each variant's timed rounds in `overhead` / `tune`, the timed calls of `run`; the Rust
   tuner's `tune_time` calls in `autotune`). Prints GPU MHz (weighted by activity), GPU active %, GPU / CPU W and the
   P-cluster MHz per variant; without the flag the output is unchanged. First use: an `overhead` A/B on GPT-2
   (f16.gemm tensor vs steel) ran the variants at 1247 vs 1179 MHz: part of B's 6 % is the governor's clock choice,
   now visible next to every A/B. GPT-2 prefill: 1398 MHz (the top state), GPU 33.6 W.
6. **gpudebug replay [blocked, 2026-11-18]**. Tried by hand: `MTL_CAPTURE_ENABLED=1` on the engine's `workload`
   process makes it capturable; `gpucapture boundaries --pid P` lists the command queue (GPT-2: boundary 3) and
   `gpucapture start --pid P --boundary 3 --count 4` captures one call's 4 command buffers in 1.4 s (790 MB: the trace
   holds every resource, weights included); `gpudebug -t trace -c list` opens a session (ready in seconds). But
   `profile run` fails on this Mac: "GPU profiling requires Apple M3 / A17 Pro or later" (M2 Max). The iPhone's A20 Pro
   qualifies, but `gpucapture` / `gpudebug` only list remote devices while the Xcode app is running ("Remote device
   browsing requires Xcode to be running"), and nothing here launches GUI apps on its own. Dropped (user,
   2026-11-18). Had it been kept: with Xcode open, capture LokiHost (launched with `MTL_CAPTURE_ENABLED=1`) and replay
   with `gpudebug -d <iphone>`.

## Plan verification against the source (2026-11-18, step 3)

- Toolchain: the crate pins Rust 1.95 (`rust-toolchain.toml`; the default cargo 1.84 cannot parse current crates.io manifests that use edition 2024), edition 2021; dependencies (serde_json
  1.0 with `preserve_order`, regex 1.11, roxmltree for the xctrace XML (read-only DOM, like ElementTree's use here),
  chrono 0.4, tiny_http 0.12).
- `report.py` embeds into `python/lokinfer/prof/web/app.html` at the single `/*EMBEDDED_DATA*/null` marker and rewrites
  `<title>lokinfer profiles</title>`: both present once; the Rust tool reads the same file (no second copy of the app).
- `analysis.device_peaks` prefers `perf/device_peaks.json` (present: mac-gpu 375 GB/s / 10 TF/s, iphone-gpu 112 GB/s /
  9 TF/s) over the built-in table: the Rust tool reads the same file with the same key normalization.
- `analysis.bytes_of` needs each kernel's scratch-result count from the Python op registry (`lokinfer.ops._def`): the
  engine's `profile` reply carries `{kernel: scratch}` for the kernels in the profile; the `_analysis` parity entry
  takes the same table as input.
- Regexes: one look-ahead (`upsample(?!_conv)` in the "signal" category); everything else maps to the `regex` crate.
- `runs_dir()` = `$LOKINFER_PROF_DIR` or `<repo>/prof-runs` (git-ignored); the crate builds into `build/` (git-ignored).
- `tools/install-prof-tools.sh` gets `prof-lokinfer`.

## Review (2026-11-18, step 5: an independent reviewer read the Rust code against the Python tool)

14 findings, all fixed except the help-text layout (argparse's wrapping is not reproduced; usage / error lines are):
the engine runs in the user's working directory (relative `.lkm` / `--inputs` / `--out` / `$LOKINFER_PROF_DIR` paths
resolved like the Python tool's); a dead engine is an error message, never a silent SIGPIPE exit (stdout's broken
pipe ends quietly through a panic hook instead); user errors keep Python's text (SystemExit, no `RuntimeError:`
prefix) and `run --device a,b` skips a device only on those, as cmd_run; `devices` prints the Mac lines before a
missing-UDID error; engine replies are NaN-safe; argparse rules: positionals in chunks between options, `-dVALUE` /
`-d=VALUE`, ambiguous prefixes, explicit values on flags rejected, negative numbers and values with spaces, Python's
`int()` / `float()` forms; the viewer validates `--port`; `tune --grid k=` errors instead of panicking; the tuner
frees its iPhone models when the engine fails; one phone connection for `metal --iphone` inspects; the workload's
stdout is drained after `ready`; run directories are made after the measurement (by the engine, with
`collect.new_run_dir`), as in Python. Kept on purpose: `overhead` / `tune` check the phone lock and honour `--udid`.

## Known differences

- NaN / infinite floats become `null` in the Rust tool's JSON (serde_json cannot hold them) where Python writes `NaN` /
  `Infinity`; only reachable through NaN counter values in a trace or an empty variant.
- Timing-dependent values (e2e, pipeline-create ms, run ids, `created`) differ between any two runs, of either tool.
- The viewer's default port 8766 is also the port of the perf dashboard's static server (`perf/`), as with the Python
  viewer: start either viewer with `--port` when the dashboard is up.
