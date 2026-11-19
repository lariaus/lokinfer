# Research: metal-perf (Apple GPU performance CLI + book)

Written 2026-11-18 for the profiler work (prof-lokinfer and its Rust port prof-lokinfer, design in
[../prof-lokinfer.md](../prof-lokinfer.md)). Subject: <https://github.com/computer-graphics-tools/metal-perf>
(MIT). Everything below was read from the source tree (Rust code, Metal kernels, book, skill), not only from the
README; paths in `code font` without a prefix are repo-relative paths inside metal-perf. lokinfer paths are marked as
such (e.g. lokinfer `python/lokinfer/prof/analysis.py`). Numbers marked "measured 2026-11-18 on the lokinfer dev Mac"
were taken on the Apple M2 Max (30-core GPU) with the metal-perf release binary; all other metal-perf numbers come
from its book and are for an M5 Max.

## 1. Summary

metal-perf is a single Rust binary with 13 subcommands for Metal compute performance work, plus an mdBook ("Apple GPU
compute reference", 18 chapters, 1919 lines of markdown) and an agent skill. In one sentence: it measures the memory
ceiling with three microbenchmarks, records and replays GPU traces headlessly through Xcode 27's new `gpucapture` /
`gpudebug` command-line tools, attributes compiled GPU code to source lines through DWARF in the Metal shader cache,
prints AIR call trees (including Apple's Metal Performance Primitives archives), and decides changes with interleaved
A/B runs.

| Property | Value |
| --- | --- |
| Version | `0.1.0` (`Cargo.toml`) |
| History | 4 commits, all dated 2026-10-19 (`587e832` add CLI, skill and M5 book; `b4eb319` firmware event types; `980ccb5` private-memory pool lifecycle; `3026eb6` add idle-gap probe). One author. No tags, no releases, no crates.io package (install is `cargo install --git ... --locked`). |
| Size | 3557 lines of Rust (incl. tests) in 67 files, 103 lines of Metal (3 probe kernels), 403 lines of skill text |
| Tests | 12 unit tests (parsers and statistics only; nothing that touches a GPU or an Apple tool). CI (`.github/workflows/ci.yml`): `cargo fmt --check` (nightly rustfmt, `rustfmt.toml` uses unstable options), `cargo clippy -D warnings`, `cargo test`, `mdbook build`. |
| License | MIT (`LICENSE`) |
| Dependencies | `clap` 4.6, `gimli` 0.34 (DWARF), `object` 0.40 (Mach-O and `ar` archives), `quick-xml` 0.42, `regex`, `serde`/`serde_json`, `thiserror`, and `mtl-rs` 0.3 (Metal bindings on `objc2`, same author, library name `metal`, used only by the probes) |
| Platform | macOS on Apple silicon only. `capture` / `profile` need Xcode 27+ (`gpucapture`, `gpudebug` in `/usr/bin`); `air` needs the Metal toolchain (`xcrun metal-objdump`; `xcodebuild -downloadComponent MetalToolchain` if missing); the `xctrace` subcommand only parses exports, the user runs `xctrace` |
| Rust toolchain | `edition = "2024"` needs cargo >= 1.85, but the code also uses let-chains (`if let ... && ...`, stable in 1.88) and `usize::is_multiple_of` (1.87), so the real minimum is **Rust 1.88**; no `rust-version` field is declared. The dev Mac's default `cargo` is 1.84, too old: build with a newer rustup toolchain. |
| Reference hardware of the book | M5 Max 40-core, 128 GiB, macOS 27.0.1 build 26A434, Metal toolchain 27.1.266.1, compiler `32023.921.6` (`book/src/evidence.md`) |

What it does **not** do:

- **No iOS / iPhone.** Probes run on `MTLCreateSystemDefaultDevice` in-process; `capture` launches a local process;
  `profile` calls `gpudebug` without `-d`, so replay is on the local GPU (`gpudebug` itself has `-d/--device` and
  `--list-devices`, and on this Mac lists only the Mac plus "Remote device browsing requires Xcode to be running"; whether
  an iPhone replay works is untested). `extract` reads the Mac's per-user Metal shader cache.
- **No per-dispatch timing inside an app.** It never instruments the workload; per-shader time comes only from a
  `gpudebug` profiling replay (serial execution, high GPU state), which the README itself says is "for attribution,
  not acceptance".
- **No AGX disassembly.** `lines` / `inlines` count code **bytes** per source line / inlined function ("bytes measure
  code, not time", `src/dwarf/mod.rs`). The book says `metal-objdump` cannot print AGX3 instructions.
- **No compute peak (FLOP/s) probe**, no frequency / power capture, no HTML or JSON output (every subcommand prints
  plain text; `profile` writes the raw `gpudebug` JSON to disk).
- No graph / model awareness: it is application-agnostic. The `ab` command only runs shell commands and regex-scrapes
  their logs.

## 2. Architecture

### Crate layout

```
src/main.rs            clap parse, run, print error + "caused by" chain, exit code
src/lib.rs, cli.rs     Cli { command: Command }
src/command.rs         enum Command (13 variants) -> each module's Args::run()
src/error.rs           thiserror enum wrapping each module's Error
src/statistics.rs      median, quantile (nearest-rank on a sorted slice), geometric_mean
src/text.rs            truncate on char boundaries
src/probe/             bandwidth, access-pattern, idle-gap (+ gpu.rs: device, queue, pipelines, timing)
src/capture/           gpucapture driver
src/gpudebug/          gpudebug session driver (profile_args.rs, session.rs)
src/profile/           analysis of the profile directory: shaders, counters
src/cache/             Metal shader cache extraction (extract)
src/dwarf/             lines, inlines (gimli over GPU Mach-O)
src/air/               AIR disassembly (metal-objdump) + a small LLVM IR parser
src/ab/                ab run / ab report
src/xctrace/           streaming parser of xctrace export XML + filter/group/sum
```

Each subcommand is a clap `Args` struct with a `run()`; there is no shared state, no config file, no persistent
database. Output is `println!` text. Errors are typed per module (`thiserror`) and carry the failing tool's output.

### Apple tools and formats it wraps

| Subcommand | Wraps | Parses |
| --- | --- | --- |
| `bandwidth`, `access-pattern`, `idle-gap` | Metal API via `mtl-rs` (`newLibraryWithSource`, private buffers, one compute encoder per command buffer) | `gpuStartTime` / `gpuEndTime` of the command buffer, plus host `Instant` around commit + `waitUntilCompleted` |
| `capture` | `gpucapture list`, `gpucapture start --pid P --until-exit --output X.gputrace`; env `MTL_CAPTURE_ENABLED=1`, `MTLCAPTURE_WAIT_FOR_SIGNAL=1` | `gpucapture list` rows (first word = pid) |
| `profile` | `gpudebug -q --timeout 0 -t X.gputrace -c list` (opens a session), `gpudebug -l` (status), `gpudebug -s ID -q --json -c "go /" -c "go performance" ... -c "<cmd>"`, `profile run --gpu-state high --exec serial`, `fetch NAME --out FILE`, `info compN --all`, `--terminate ID` | `gpudebug` JSON documents (one per `-c`), textual `error:` lines |
| `shaders`, `counters` | none (reads the profile directory) | `timeline_encoders.json`, `shader__*.json`, `compiler_statistics.json`, `counters/<group>__<counter>.json` |
| `extract` | `getconf DARWIN_USER_CACHE_DIR` | `<cache>/com.apple.metal/<a>_<b>/functions*.data`: concatenated GPU Mach-O images |
| `lines`, `inlines` | none | GPU Mach-O (`object`) + DWARF `.debug_line` / `.debug_info` (`gimli`) |
| `air` | `xcrun metal-objdump -d` | textual LLVM IR (regex parser); `ar` archives (`!<arch>\n`) incl. symbol table (`object::read::archive`) |
| `xctrace` | none (user runs `xctrace export --xpath '/trace-toc/run/data/table[@schema="..."]'`) | export XML with `id` / `ref` / `fmt` de-duplication |
| `ab` | `sh -c <command>` per variant | user regex over the logs |

### Notable implementation techniques

- **gpudebug as a non-interactive API.** `session.rs` turns each query into one `gpudebug` process: `go /`, then one
  `go <node>` per path element, then the command, each as its own `-c` (a combined path like `go /performance/shaders`
  is an error). With `--json` every `-c` prints one JSON document; `json()` checks that exactly `path.len() + 2`
  documents came back and parses the last one. Because `gpudebug` exits 0 on failure, any output line starting with
  `error:` is turned into an error. `fetch` writes to `$TMPDIR/metal-perf-<pid>-<name>.json` first and then copies,
  because `gpudebug`'s parser splits `--out` paths at spaces (quotes do not help). Readiness is polled every 3 s:
  `gpudebug -l` until the session row (matched by its first word, since device names contain spaces) says `ready`;
  after `profile run` (which must print `Profile data collected`), until `performance/commands` lists `disp0`, because
  the performance tree fills asynchronously. One fetch per process call (the skill notes several fetches in one call
  do not all complete). Sessions it creates are terminated unless `--keep-open`.
- **Encoder segmentation by largest gaps.** Shader intervals and encoders are on different time bases
  (`shader__*.json` has gaps between command buffers; encoders are "continuous from 0" per the skill's notes).
  `profile_directory.rs::split_at_largest_gaps` sorts all merged shader intervals and cuts them at the N-1 largest
  gaps, N = encoder count. `counters` then shifts an encoder's intervals by `encoder.begin_ns - first_interval.begin_ns`
  to line them up with counter samples ("a heuristic", README).
- **Interval merging.** `shader_timeline.rs` merges a shader's intervals that are less than 50 ns apart (one API
  dispatch can produce several intervals; a validated one-dispatch copy showed two intervals 320 ns apart, which
  survive the merge). Merged-interval counts are explicitly *not* dispatch counts.
- **Counter window means.** `counter_series.rs::window_mean` binary-searches (`partition_point`) the sorted samples
  falling inside each selected interval and averages them; it returns the sample count too, printed as
  `mean (samples)`. Units are copied from the capture's metadata (`"GiB / Second"` etc.); a missing unit prints
  `unavailable`, never 0. Samples are about every 20 µs, so a 5 µs kernel can get none (NaN).
- **Shader cache carving.** `extract` scans each `functions*.data` file for the GPU Mach-O magic
  `CF FA ED FE 13 00 00 01` (64-bit Mach-O, cputype `0x01000013`), slices from one match to the next, and keeps
  slices whose bytes contain the kernel-name substring, optionally a `--path` substring (build hash or source path)
  and `__debug_line` (`--require-debug`). The default cache is the largest `<digits>_<digits>` directory under
  `$(getconf DARWIN_USER_CACHE_DIR)com.apple.metal`. No index file is parsed; it is a byte-pattern carve.
- **DWARF attribution.** `gpu_binary.rs::line_spans` walks the line program rows and turns each row into a span
  `[row.address, next_row.address)` tagged with file and line; `lines` sums span sizes per (file, line) and per file,
  or (`--mode layout`) prints address-ordered runs, so a loop header shows up at the loop start and again at the back
  edge, giving the loop's address range for `--range lo:hi`. `inlines` walks the DIE tree: each `DW_TAG_subprogram` /
  `DW_TAG_inlined_subroutine` with address ranges gets the bytes of its ranges minus the union of its children's
  ranges (`range_set.rs` merges and intersects sorted ranges); names come from `DW_AT_name` / `DW_AT_linkage_name` or
  through `DW_AT_abstract_origin` / `DW_AT_specification`. Exclusive bytes add up to the kernel size.
- **AIR archive closure.** For `.rtlib` / `.a` inputs, `air` disassembles only the members whose name or bytes contain
  `--member`, then repeatedly parses the IR, collects callees of the selected functions (to `--depth`) that are not
  defined yet, looks them up in the archive symbol table, disassembles those members too, and loops until nothing new
  is loaded. The IR parser is two regexes (`define ... @name`, `call ... @name`); instruction count = non-empty,
  non-comment, non-label lines inside a function body. `print_calls` expands defined callees and accumulates `air.*`
  call sites weighted by call multiplicity.
- **xctrace exports streamed.** `table.rs` reads the XML with `quick-xml` events (no DOM), records column mnemonics
  from `<schema>`, and resolves `ref` to any earlier element with that `id`, including ids nested inside other cells
  (a process inside a thread). `<sentinel/>` is an empty cell. Filters are substring matches on the displayed (`fmt`)
  value; minimums and sums use the raw numeric text.

### Statistics used by `ab`

`ab run` (`src/ab/run_args.rs`, `report_options.rs`, `run_summary.rs`):

- **Order**: round r runs the variants in declared order when r is odd and in reverse when r is even (ABBA for two
  variants; for three: ABC, CBA, ...).
- **Cooldown**: `thread::sleep(cooldown)` before *every* run (default 20 s).
- **Isolation**: every run is a fresh process, `sh -c <command>`, stdout+stderr to `<out>/<variant>_<round>.log`, with
  `METAL_PERF_VARIANT` and `METAL_PERF_ROUND` in the environment. A non-zero exit aborts the whole run.
- **Warm-up discard**: rounds `<= --discard` (default 1) are ignored by the report (they still run).
- **Samples**: every log line matching `--metric` (exactly one capture group, checked) gives one number; thousands
  separators are accepted only in valid groups of three (`8,802`, `1,234,567.25`; `1,23` is rejected).
- **Per run**: median and a tail quantile of that run's samples: p10 when lower is better (default), p90 with
  `--higher-is-better`. `quantile` is nearest-rank: `sorted[min(floor(n * f), n - 1)]`.
- **Per variant**: the list of per-run medians and tails, the best run (min or max of the medians), the best tail, and
  the minimum sample count per run.
- **Paired ratios**: for each kept round, `variant_median / baseline_median` of the same round, summarized as the
  geometric mean with the individual ratios printed; the same for the tails; and a **best-run ratio** = best variant
  median / best baseline median. Baseline = first `--variant` (`ab report` takes `--baseline`).
- No confidence interval, no significance test, no outlier rejection. The skill's rule of thumb: at least 4 rounds;
  "ratios within about ±2 % with inconsistent per-round signs are noise"; 8+ rounds for bimodal small kernels. The book
  (`autotuning.md`) adds an A/A control (`baseline_repeat=` the same command) and a positive control (doubling known
  work) and says no numeric gate in the book is universal.

## 3. Subcommands in detail

Help text below is the binary's own (`metal-perf <cmd> --help`), trimmed of blank lines.

### `bandwidth`

```
Measure peak GPU read and copy bandwidth: the roofline ceiling
Usage: metal-perf bandwidth [OPTIONS]
  --gib <GIB>          Size of each buffer in GiB; keep it well above the system-level cache [default: 2]
  --threads <THREADS>  Grid sizes in threads; the kernels use grid-stride loops [default: 16384 65536 262144 1048576]
  --repeats <REPEATS>  Timed runs per configuration; the fastest one is reported [default: 6]
```

Allocates two private buffers of `gib` GiB (element count must fit in u32), runs `read4` and `copy4` (section 4) for
each grid size, reports `bytes / fastest GPU time / 1e9` (decimal GB/s; copy counts 2x bytes) and the peak over grid
sizes. Each timed run is one command buffer with one dispatch; there is no separate warm-up except that the fastest of
`repeats` is taken. Caveat in the skill: under an active `gpucapture` the M5 Max read 209 GB/s vs 587 GB/s without.

### `access-pattern`

```
Compare row-wise and tiled weight read orders over the same bytes
`rowwise`: lane l of simdgroup s streams row 32s+l, like an MXU fragment cursor over a row-major weight matrix.
`tiled`: each block of 32 rows x step bytes is contiguous and the lanes read consecutive 16-byte chunks. Both read
every byte once.
  --rows <ROWS>            Matrix rows, a multiple of 32 [default: 34816]
  --row-bytes <ROW_BYTES>  Bytes per row, a multiple of 128 [default: 2560]
  --copies <COPIES>        Matrix copies to rotate through so reads miss the system-level cache [default: 12]
  --steps <STEPS>          Bytes each lane reads per K step, multiples of 16 that divide the row [default: 16 32 64 128]
  --repeats <REPEATS>      Timed runs per configuration; the fastest one is reported [default: 5]
```

One command buffer encodes `copies` dispatches, one per matrix copy (buffer offset `copy * matrix_bytes`), each
`rows / 32` threadgroups of 32 threads. Reports GB/s over all copies and µs per matrix; fastest of `repeats`.

### `idle-gap`

```
Time the first command buffer after idle periods against back-to-back ones
The kernel uses a dynamically indexed thread-local array, so the driver backs it with a private-memory pool that it
shrinks while the GPU is idle and regrows on the host before the next command runs. Reports the extra GPU time and
the extra host time per idle period.
  --private-bytes <PRIVATE_BYTES>  Private storage per thread in bytes, a multiple of 4 [default: 16384]
  --threads <THREADS>              Grid size in threads, a multiple of 256 [default: 1048576]
  --gaps-ms <GAPS_MS>              Idle times in milliseconds [default: 50 500 1000 1500 3000 12000]
  --repeats <REPEATS>              Measured command buffers per idle time; the median is reported [default: 3]
```

Algorithm: 3 warm runs; then per gap and repeat: 3 back-to-back runs (keep the one with the median wall time as
"warm"), sleep `gap`, one measured run ("first"). Medians over repeats, column by column. Extra GPU = first GPU span -
warm GPU span; extra host = (wall - GPU) of first - (wall - GPU) of warm, where wall = host time from `commit` to
`waitUntilCompleted` return. Encoding happens before the clock starts, so "host time" is submission + scheduling +
driver preparation (incl. private-pool growth) + completion latency.

### `capture`

```
Launch a command with Metal capture enabled and record a .gputrace until it exits
Usage: metal-perf capture [OPTIONS] --out <OUT> -- <COMMAND>...
  --out <OUT>          Path of the .gputrace to write
  --process <PROCESS>  Capture the process whose `gpucapture list` row contains this text instead of the launched
                       command, for commands that are wrapper scripts
  --timeout <TIMEOUT>  Seconds to wait for the target to become capturable [default: 120]
```

Refuses an existing output path. Polls `gpucapture list` every 250 ms until the pid (or `--process` text) appears,
then blocks in `gpucapture start --until-exit`. Every command buffer of the process lands in the trace: keep the
workload to 1-2 iterations. The book shows the bounded alternative (not wrapped): `gpucapture boundaries --pid P` then
`gpucapture start --pid P --boundary ID --count 1`.

### `profile`

```
Replay a .gputrace with gpudebug and fetch timelines, counters and compiler statistics
Usage: metal-perf profile [OPTIONS] --out <OUT> [TRACE]
  --session <SESSION>  Use an open gpudebug session instead of creating one; it is left open
  --skip-profile       Skip `profile run` because the session is profiled already
  --top <TOP>          Fetch compiler statistics for this many of the costliest shaders [default: 12]
  --groups <GROUPS>    Counter groups to fetch [default: every group in the trace]
  --keep-open          Leave the session this command creates open
  --timeout <TIMEOUT>  Seconds to wait for the replayer and the profiler [default: 1800]
```

Output directory: `timeline_encoders.json`, `timeline_shaders.json`, `shaders.json` (cost-sorted, with
producer-reported invocations), `shader__compN.json` (`{name, intervals:[{begin_ns,end_ns}]}`),
`compiler_statistics.json` (`info compN --all` for the top N: instructions, ALU, FP16/FP32/INT16/INT32, device and
threadgroup loads/stores, temp and uniform registers, spilled bytes, threadgroup memory),
`counters/<group>__<counter>.json` (`{name, unit, average, samples:[{t,v}]}`). Counter groups seen on M5 (skill):
`bandwidth`, `gpu_peak_bandwidth`, `occupancy`, `occupancy_manager`, `occupancy_target_influences`,
`instruction_throughput`, `shader_launch_limiter`, `alu`, `f32`, `f16`, `integer_and_conditional`,
`integer_and_complex`, `neural_accelerator`, `control_flow`, `address_generation`, `mmu`, `last_level_cache`,
`l2_bandwidth`, `l1_cache`, `l1_read_bandwidth`, `l1_residency`, `simd_groups_inflight_per_core`, `active_cores`
("they differ between GPU generations"; M2 Max has no `neural_accelerator`). Already-fetched files are skipped, so a
re-run resumes. Reported costs: "seconds for a 100 MB trace and minutes for a 20 GB one"; 15-27 GB traces replay on a
128 GB machine with `profile run` taking 80-210 s.

### `shaders`

```
Per-encoder, per-shader GPU time from a fetched profile
Usage: metal-perf shaders [OPTIONS] <DIRECTORY>
  --top <TOP>  Shaders listed per encoder [default: 25]
```

Per encoder segment: encoder duration, interval span, summed intervals, merged interval count; per shader: total ms,
% of summed intervals, `intervals=N`, mean merged interval, and `regs` / `spill` from `compiler_statistics.json`
(`Temp registers`, `Spilled bytes`) when the shader was in the top N.

### `counters`

```
Timeline counters averaged over the merged intervals of selected shaders
Usage: metal-perf counters [OPTIONS] --group <GROUPS> <DIRECTORY>
  --encoder <ENCODER>    Encoder index, in timeline order [default: 0]
  --group <GROUPS>       Column of shader timeline intervals as label=regex over shader names; repeat
  --counters <COUNTERS>  Regex over group/counter names [default: every fetched counter]
```

One row per counter, one column per `--group`; each cell `mean (samples)` over the samples inside that group's
intervals. Caveats stated: different clocks for intervals and counters (alignment heuristic), short intervals can pick
up neighbouring work, kernels under ~40 µs get unreliable windows.

### `extract`, `lines`, `inlines`

```
extract: Extract compiled GPU binaries from the Metal shader cache
  --name <NAMES>   Substring of the kernel name; repeat for several kernels
  --path <PATH>    Substring that must also appear in the binary, such as a source path or build hash
  --require-debug  Keep only binaries that carry a DWARF line table
  --cache <CACHE>  Metal cache directory [default: the largest one under $(getconf DARWIN_USER_CACHE_DIR)com.apple.metal]
  --out <OUT>      Output directory
lines <BINARY>: Code bytes per source line from the DWARF line table of a GPU binary
  --mode <MODE>    lines (code bytes per source line, most expensive first) | layout (address-ordered runs of file:line)
  --top <TOP>      [default: 45]   --root <ROOT>  resolve relative source paths to print the source text
  --range <RANGE>  Only count code in this hex address range, lo:hi
inlines <BINARY>: Exclusive code bytes per inlined function from the DWARF of a GPU binary
  --top <TOP>      [default: 40]
```

Workflow from the skill: compile the shaders with `-O2 -gline-tables-only` (same optimization as release so the code
is identical; `-frecord-sources` to embed source), run the workload (the cache is written at process exit and is shared
with other apps), `extract --name K --path <build hash> --require-debug`. Line 0 = compiler-generated code (moves,
spills/reloads, intrinsics without a line). Bytes are a proxy for instructions, not time: "a byte in the K loop costs
far more than a byte in the prologue".

### `air`

```
AIR call trees and intrinsic counts of a metallib, AIR archive or LLVM IR file
Usage: metal-perf air [OPTIONS] <INPUT>      (.metallib, .air, .rtlib/.a archive, or .ll text)
  --function <FUNCTION>  Regex over defined function names whose call trees to print [default: a module summary]
  --depth <DEPTH>        Levels of defined callees to expand [default: 1]
  --member <MEMBER>      For archives: start from members whose name or bytes contain this text
  --dump <DUMP>          Also write the disassembled IR to this file
  --top <TOP>            Rows listed in summaries [default: 40]
```

Without `--function`: largest functions by IR instruction count and module-wide `air.*` call-site counts. Main use
case in the README: reading how MPP implements a tensor op, e.g. `libTensorOps.rtlib` member
`cooperative_dv_i8_dv_i4_i32_v2` (device int8 x device int4 -> int32). Wrapper names follow
`__tensorops_impl_matmul2d_op_run_cooperative_<A>_<B>_<C>[_v2]` and call `__loweringlib.internal.N` (numbering changes
between OS builds). Pitfalls listed in the skill: AIR is the backend's *input* (e.g. on M5 the backend folds
`float(bfloat(x))` round trips that AIR keeps, so rounding must be forced with `as_type`); `-O2 -emit-llvm` output is
pre-unroll; simdgroup builtins must share one integer type.

### `ab run` / `ab report`

```
ab run: Run every variant once per round in alternating order, then report
  --variant <VARIANTS>   name=command, run with `sh -c`; repeat for each variant, the first is the baseline
  --rounds <ROUNDS>      Rounds; the variant order reverses every round [default: 4]
  --cooldown <COOLDOWN>  Seconds of idle time before every run [default: 20]
  --out <OUT>            Directory for the <variant>_<round>.log files (stdout and stderr)
  --metric <METRIC>      Regex with one capture group that extracts a number from a log line
  --discard <DISCARD>    Leading rounds dropped as warm-up [default: 1]
  --higher-is-better     Larger values are better [default: smaller is better]
ab report <DIRECTORY>: Summarize the logs of an earlier run, for example with another metric
  --baseline <BASELINE>  (+ --metric, --discard, --higher-is-better)
```

Wall time of the defaults: 4 rounds x V variants x (20 s + run time); two variants of a 10 s benchmark = 4 min. The
recommended metric (skill `references/measurement.md`) is GPU time per command buffer printed by the application
(`GPUTIME\tstep 8\t1234567`, regex `^GPUTIME\tstep \d+\t(\S+)`), then a benchmark's own GPU timing, and only last
wall time / throughput.

### `xctrace`

```
Filter, group and sum an `xctrace export` table
Usage: metal-perf xctrace [OPTIONS] <EXPORT>
  --filter <FILTERS>     column~text (substring of the displayed value); repeat to require all
  --min <MINIMUMS>       column=number (numeric value >= number); repeat to require all
  --group-by <GROUP_BY>  Columns whose displayed values form the group key
  --sum <SUM>            Numeric columns summed per group, such as duration
  --top <TOP>            Groups listed, largest first [default: 20]
```

Intended use: a System Trace `syscall` table to confirm CPU-side gaps between command buffers, because Metal System
Trace's own overhead shows up as GPU idle time.

## 4. The probes

All three share `src/probe/gpu.rs`: one `MTLDevice` (system default), one queue, pipelines compiled at runtime from
the embedded `.metal` source, `MTLResourceOptions::STORAGE_MODE_PRIVATE` buffers (never initialized: content does not
matter, only bytes moved), and `timed()` = new command buffer, one compute encoder, encode, `end_encoding`, start host
clock, `commit`, `wait_until_completed`, stop clock; GPU time = `gpu_end_time - gpu_start_time`. Both kernels that only
read keep the loads alive with an XOR accumulator and a store guarded by an impossible condition
(`all(accumulator == uint4(0x12345678))`).

### bandwidth: kernels and geometry

```metal
kernel void read4(const device uint4* source, device uint* sink, constant uint& count,
                  uint index [[thread_position_in_grid]], uint grid [[threads_per_grid]]) {
  uint4 accumulator = 0;
  for (uint i = index; i < count; i += grid) accumulator ^= source[i];
  if (all(accumulator == uint4(0x12345678))) sink[index] = accumulator.x;
}
kernel void copy4(...) { for (uint i = index; i < count; i += grid) destination[i] = source[i]; }
```

Grid-stride loop over 16-byte elements: one simdgroup load instruction covers 32 x 16 = 512 contiguous bytes; the grid
covers `threads x 16` bytes per sweep. Threadgroups of 1024 threads, `dispatchThreads(threads)`. One dispatch per
command buffer. Note: one 16-byte load per loop iteration and a dependent XOR; there is no unrolling to put more
loads in flight per thread, so at small grids the probe can be latency-limited rather than bandwidth-limited.

Measured 2026-11-18 on the lokinfer dev Mac (M2 Max, 2048 MiB buffers, fastest of 6):

| threads | read GB/s | copy GB/s (read + write) |
| ---: | ---: | ---: |
| 16384 | 333.8 | 366.2 |
| 65536 | 328.8 | 341.3 |
| 262144 | 349.0 | 358.2 |
| 1048576 | **366.7** | 363.4 |
| peak | **366.7** | **366.2** |

At 366.7 GB/s one 2 GiB read pass takes 5.86 ms. How this compares with what prof-lokinfer uses today:

- prof-lokinfer's speed-of-light peaks come from lokinfer `perf/device_peaks.json`, which overrides the built-in table
  in lokinfer `python/lokinfer/prof/analysis.py` (`DEVICE_PEAKS["mac-gpu"]["bw"] = 335e9` there is only the fallback).
  `device_peaks.json` sets **mac-gpu bw = 375e9** (2026-11-09: DRAM streaming read 341-345 GB/s from lokinfer
  `bench/research/kernels/gpu.mm` on 1 GB, in-model LM head GEMV 373 GB/s, MPS GEMV 403 GB/s SLC-assisted on 77 MB ->
  375), flops 10.0e12; iphone-gpu bw = 112e9 (in-model w12 LM head 111 GB/s, decode GEMVs 103-106; no standalone
  streaming microbench on the phone), flops 9.0e12; mac-cpu 116e9 / 2.4e12; iphone-cpu 90e9 / 1.0e12 (estimate).
- metal-perf's measured read peak, **366.7 GB/s, is 2.2 % below our 375 GB/s SOL** (which is derived from the LM head)
  and **6-8 % above our own streaming microbench (341-345 GB/s)**. Our `read_bw` kernel in `gpu.mm` is the same idea
  (grid-stride over `float4`, float add accumulator) on 1 GB; the difference is plausibly the grid size (metal-perf's
  peak needs 1M threads; at 65536 threads it reads only 328.8) and the 2 GiB buffer; we have not isolated it.
- The in-model LM head at ~370-373 GB/s is above the probe's 366.7, so the probe is not the absolute ceiling either:
  read 366.7 as a lower bound of the achievable DRAM read rate on this Mac, and 375 as a reasonable SOL. lokinfer's
  4-bit decode GEMVs at ~315-340 GB/s are 86-93 % of 366.7 (84-91 % of 375): the remaining headroom per GEMV is small,
  and launch / tail effects of short GEMVs probably account for part of it.
- **The real gap is the iPhone**: its 112 GB/s is in-model only. A probe running in LokiHost would give the first
  measured iPhone streaming ceiling (section 8, item 1).

### access-pattern: kernels and geometry

```metal
// rowwise: lane l of simdgroup s owns row 32s + l and walks it in steps of `step` bytes, 16 B per load
const device uchar* row = base + size_t(simdgroup * 32 + lane) * row_bytes;
for (uint k = 0; k < row_bytes; k += step_bytes)
  for (uint j = 0; j < step_bytes; j += 16) accumulator ^= *(const device uint4*)(row + k + j);

// tiled: the 32 rows of a simdgroup are stored as consecutive blocks of 32 rows x step bytes;
// within a block the 32 lanes read consecutive 16-byte chunks (512 contiguous bytes per load instruction)
const device uchar* tile = base + size_t(simdgroup) * 32 * row_bytes;
for (uint k = 0; k < row_bytes; k += step_bytes) {
  const device uchar* block = tile + size_t(k) * 32;
  for (uint j = lane * 16; j < 32 * step_bytes; j += 32 * 16) accumulator ^= *(const device uint4*)(block + j);
}
```

Threadgroup = one simdgroup of 32 threads; grid = `rows / 32` threadgroups; one dispatch per matrix copy, `copies`
dispatches in one command buffer. In `rowwise` every load instruction of a simdgroup touches 32 different rows,
`row_bytes` apart (32 different cache lines and, for large rows, 32 different DRAM pages); successive k steps of a lane
re-touch the same lines. In `tiled` each load instruction reads 512 contiguous bytes and the simdgroup's 32 rows are
one contiguous `32 x row_bytes` region. Both read every byte exactly once. `step` changes only how many 16-byte loads a
lane issues per k iteration in `rowwise`; in `tiled` it changes the block shape (how the matrix would have to be
repacked).

Measured 2026-11-18 on the lokinfer dev Mac (defaults: 34816 x 2560 B = 85 MiB per matrix, 12 copies = 1020 MiB per
command buffer, fastest of 5):

| order | 16 B/step/lane | 32 | 64 | 128 |
| --- | ---: | ---: | ---: | ---: |
| rowwise | 271-273 GB/s at every step size | | | |
| tiled | 363-364 GB/s at every step size | | | |

So on M2 Max, per-lane row streaming reaches 75 % of the tiled rate (272 / 363.5); tiled reaches 99 % of the bandwidth
probe's read peak. Per 85 MiB matrix that is about 328 µs vs 245 µs. The step size (16 to 128 B per lane per step) does
not matter at all, so the loss is not about the per-lane request size but about how many distinct rows / lines a
simdgroup has in flight at once; the probe does not isolate the mechanism further (cache-line utilization per
instruction, DRAM page locality and prefetching are all candidates).

What it means for lokinfer:

- **Roofline value.** Use the probe's read peak (or the better of it and in-model maxima) per device as `bw` in
  `device_peaks.json`, with provenance. On the Mac this confirms 366-375 GB/s.
- **The 4-bit decode GEMVs already use the fast pattern.** Per the kernel design (lokinfer
  `kernels/gpu/f16_fused.metal`, `lk_q4_*gemv*`), each lane reads 16-byte contiguous chunks along a row and a
  simdgroup's lanes cover consecutive chunks of the same row, which is the `tiled`-like "512 contiguous bytes per load
  instruction" case. That matches their measured 315-340 GB/s; a weight repack would not buy the 25 % this probe
  shows.
- **Per-row fragment readers are the slow pattern.** The few-row MMA kernel (each lane / fragment walks its own row)
  and the iPhone tensor-op loader (per-row fragments of a row-major weight) are structurally closer to `rowwise`. On
  M2 Max the probe bounds the loss of that pattern at ~25 % of streaming bandwidth when the kernel is memory-bound.
  Before writing a repacked layout for them, run the probe with their real geometry (rows = output features,
  `row_bytes = K x bits / 8`, the real lanes-per-row mapping) on both Mac and iPhone; the M5 / A-series result may
  differ (the M5 numbers in the book are not given for this probe).
- The probe's `copies` rotation (1020 MiB) defeats the SLC. Our `prof-lokinfer counters` loop reuses weights
  (SLC-resident) and reads too well for DRAM-bound GEMVs (lokinfer `docs/profiling.md`); the same rotation trick is
  the fix for a kernel-isolation loop.

### idle-gap: kernel and geometry

```metal
kernel void private_array(device float* sink, constant uint& salt, uint index [[thread_position_in_grid]]) {
  float values[PRIVATE_FLOATS];                       // replaced by private_bytes / 4 before compilation
  for (uint i = 0; i < count; i++) values[i] = float(i ^ index ^ salt);
  float sum = 0.0f;
  for (uint i = 0; i < 64; i++) {
    uint k = (index * 7u + i * 13u + salt) % count;  // dynamic index: the array cannot live in registers
    sum += values[k];
    values[(k * 3u + 1u) % count] = sum;
  }
  sink[index] = sum;
}
```

Threadgroups of 256, default 1M threads with 16 KiB per thread. The dynamically indexed array forces per-thread
private (stack) memory, which the driver backs with a per-process private-memory pool sized from "private bytes per
thread x resident threads" (book, `command-memory.md`: on M5 Max this exact configuration wanted 2,110,619,648 bytes
and the pool grew to 2 GiB; block size observed 8 MiB; a kernel with no private storage still gets a 112 MiB pool).
Book-reported M5 driver policy (build 26A434): a 1 s timer keeps `estimate = max(peak, (peak + 4 x estimate) / 5)` and
shrinks the pool to it (20 % per second without submissions); after 10 s idle all blocks are released; regrowth is
synchronous on the host while preparing the next command buffer, about 27 ms per GiB. Separately, after 200 ms - 1 s
idle the next command buffer's *GPU* time rises (35.4 -> 40.3 ms for a 35 ms kernel; 0.9 -> 1.6 ms for a 1 ms
kernel) unless another process keeps the GPU busy, which points at GPU power-state ramp-up.

Measured 2026-11-18 on the lokinfer dev Mac (16384 B per thread, 1M threads, nothing else keeping the GPU busy):

| idle before the command buffer | 50 ms | 500 ms | 1000 ms | 1500 ms | 3000 ms | 12000 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| extra GPU time | +0.01 | +4.69 | +4.31 | +4.46 | +5.51 | +9.10 ms |
| extra host time | +0.53 | +0.39 | +0.48 | **+83.15** | **+80.96** | **+81.43** ms |

Reading:

- Two separate costs, as in the book: GPU-side +4-5.5 ms from 500 ms idle on (clock ramp; +9 ms at 12 s), and a
  host-side step of **~81-83 ms** that appears between 1 s and 1.5 s idle, i.e. after the first tick of a 1 s shrink
  timer.
- Differences from the M5 data: on the M2 Max the host cost is already at its maximum at 1.5 s and stays flat to 12 s,
  where the book's M5 Max table grows gradually (15-28 ms at 1.25 s, 26-34 ms at 1.5-3 s, ~45 ms at 6 s, ~55 ms at
  12 s, measured with a second process keeping the GPU busy). Our run had no such second process, so part of the step
  may be a GPU power-state wake-up and not pool regrowth; the M2 Max uses a different driver family than the book's
  G17X, so its shrink policy may differ too (hypothesis, not verified). The resident thread count, and so the pool
  size, is also different on a 30-core M2 Max.
- **For lokinfer**: the dashboard / bench protocol (warm-up >= 1 s, then back-to-back calls) measures only the "50 ms"
  column. lokinfer's real use is interactive (TTS after a user action, STT after recording), so the first call after
  0.5-5 s of idle pays several ms of GPU ramp-up, and an extra tens of ms on the host if a kernel needs a large private
  pool. lokinfer kernels should need little private memory (runtime-indexed register arrays that spill are a known
  pitfall in lokinfer `docs/profiling.md`, and `prof-lokinfer metal regs` shows `stack_load` / `stack_store`), but the
  pool also covers spills, so a single spilling kernel with a big grid can make the pool large. Worth checking per
  model: first-call latency after 0.5 / 1.5 / 5 s of idle on Mac and iPhone, next to the steady-state number.
- **Warm-up / cool-down protocol**: the numbers support the existing rules (time-based warm-up >= 1 s; one cool-down
  before a case, not between iterations). They add one rule: never leave > ~1 s of idle *inside* a timed region (e.g. a
  bench that sleeps between iterations), or it measures the pool regrowth and the clock ramp.

## 5. The book (`book/src/`, 18 chapters)

The book is written as a reference with an explicit epistemic scheme (`evidence.md`): every statement is one of
language requirement, API requirement, implementation behavior (scoped to build 26A434 / compiler `32023.921.6` /
M5 Max), numerical limitation, unspecified property, or a labelled hypothesis. Implementation chapters come from
reverse engineering of that macOS build (driver `G17X` host code, firmware images `armfw/a000` and `armfw1/a000`,
compiler internals: machine opcodes, MC opcodes, encoding families, register classes) plus small compiled test
programs and microbenchmarks. Public sources cited (`sources.md`): MSL 4.1 spec, Metal feature tables, Metal 4 core
API, the MPP programming guide v1, Apple's M5/A19 ML and profiling tech talks, the WWDC 2026 tensor-operations
session, Xcode GPU tool docs. Most chapters are tables of "what is established / what it does not establish".

| Chapter | Content | Depth |
| --- | --- | --- |
| `introduction.md`, `evidence.md`, `sources.md` | Conventions, the reference configuration, evidence categories, primary references | Short |
| `m5-hardware.md` | M5 Max limits (32 KiB threadgroup memory, 1024 per axis, ~107.5 GiB recommended working set, timestamp-only public counter set, stage-boundary sampling only, 24 MHz timestamps), execution resources, Dynamic Caching gen 2, matrix paths (8x8 simdgroup -> family 56; MPP 16x16x16 FP16/BF16 -> family 64; INT8 -> family 77; mixed half x INT8 converts to half), list of unknowns | Medium |
| `gpu-execution.md` | Scopes, pipeline/dispatch contracts, MPP `execution_simdgroup(s)` participation, active-lane rank/count, a **compiler bug**: `gpu-flattencfg` can hoist conditional half `simd_sum` / quad / `simd_is_first` out of their branch so inactive lanes participate (compiler `32023.921.6`), barriers and ordering, `MTL4CommitFeedback` GPU span semantics | Medium-deep |
| `scheduler.md` | Metal 4 lifecycle (allocator, residency set, commit feedback), dependency scopes, scheduling controls (`forwardProgressUsage`, `contentionRelief`, `optimizeForPersistentKernel`), diagnosing scheduling cost | Medium |
| `matmul.md` | Layout and arithmetic intensity accounting, execution scopes, cooperative tensors, tiling trade-offs, **MPP GEMM starting points for M5**, accumulation and precision, quantized operands and epilogues | Medium |
| `compiler.md` | Representations (MSL -> AIR -> metallib -> specialized pipeline), runtime-linking route (`AlwaysInlinerPass` + `GlobalDCEPass`), function constants vs `constant` memory, AIR metadata, loop-carried matrix accumulators, the participation bug in detail, program-count regions (main entry, constant program, `0600` padding), constant-program inline threshold 256 B, runtime catalogs | Deep |
| `instruction-set.md` | G17 encodings: instruction lengths 2-24 bytes, branch displacement rule, register views (`R0..R143`, halves), special registers, MC opcodes for integer / SIMD / atomic forms, FP32 behavior (subnormals flushed, NaN canonicalized to `0x7fc00000`), FP8 pack/unpack modes, matrix forms per route, strict vs relaxed FP32 | Deep, build-specific |
| `async-copy.md` | The private `air.simdgroup_async_copy_2d.read` ABI (12 args), helper selection (`1d`, `noholes`, `edgeclamped.noholes`, `withholes.v1`), edge modes, a signed-origin bug class (negative stripe counts leave destinations unwritten), remainder masks, event tags, staging cost | Deep, build-specific |
| `command-memory.md` | Host dispatch structure, private-memory pool sizing / growth / shrink / release, measured idle-gap costs, physical backing paths | Deep (driver internals) |
| `firmware-interface.md`, `faults-recovery.md`, `memory-translation.md` | Firmware roles, 256-slot control ring, 72-byte event entries and event types, stamps, interrupt delivery, recovery handshake, UAT page tables (16 KiB granule, 3 levels), TLBI policy, MMU fault decoding | Deep, not actionable for kernels |
| `profiling.md` | Instrument selection table, bounded capture, `gpudebug` handling rules, interpretation order | Medium |
| `gpu-metrics.md` | Glossary of Xcode GPU counters by kind (time, utilization vs limiter, occupancy and occupancy-manager influences, memory/cache, compiler statistics) with "common misreadings" | Medium, broadly useful |
| `telemetry.md` | Run-condition record (`pmset -g batt/custom/therm`, Low Power Mode, thermal state), frequency/power reading limits, `profile run --gpu-state default/low/medium/high --exec overlapping/serial`, the idle-gap table | Short-medium |
| `autotuning.md` | Workload contract, 7-step comparison procedure (A/A calibration, interleaved runs, holdout shapes, independent repeat), correctness checklist, A/A and positive controls, accept / reject / invalid / incomplete outcomes | Medium, broadly useful |

### Actionable facts for lokinfer kernel work

Most of these apply to M5 / A19-class GPUs (the iPhone's tensor-op path); revalidate on our devices.

- **MPP tensor-op GEMM starting points** (from Apple's MPP guide, quoted in `matmul.md`): 2 x 2 simdgroups per
  threadgroup, 32 x 32 output per simdgroup, K = 128 between synchronization points, Morton-order output-tile
  traversal, static tensor extents for full tiles (dynamic only on partial axes). Explicit threadgroup staging is
  "unnecessary for the guide's optimized GEMM paths": direct device access, cache supplies the reuse. A periodic
  `threadgroup_barrier(mem_flags::mem_none)` keeps simdgroups close along K to limit cache working set. Compare with
  the iPhone tensor-op GEMM tiles in lokinfer `kernels/gpu/f16_tensor.metal` (64x128 / 64x64 tiles, K step 512).
- **Async copy is a cooperative instruction sequence, not an engine.** The mode-0 2D FP32 helper lowers to lane
  loops of masked global vector loads and threadgroup stores (`llvm.agx3.load.with.emask.global.v4i32`,
  `...store.with.emask.local...`). So `simdgroup_async_copy` cannot overlap with compute "for free"; it costs issue
  slots like a hand-written cooperative load. Copy/compute overlap "requires separate measurement".
- **Low-bit storage is widened before the matrix op.** INT8 x INT4 widens nibbles to INT8 before family-77 integer
  matrix instructions; half x INT8 converts INT8 to half before the floating matrix op. There is no native INT4 or
  mixed-precision multiply on M5: dequantization cost stays in the kernel, as in our q4 kernels.
- **Relaxed FP32 matrix math** (MPP relaxed FP32 x FP32 -> FP32) uses the family-64 form (2 forms instead of 16 for a
  16x32x16 product) and behaves like truncating the low 13 fraction bits of both multiplicands (about BF16-like
  mantissa with FP32 exponent range), keeping the FP32 accumulator. Usable only with an explicit error budget.
- **Device-destination multiply-accumulate** can lower to a zero-accumulator matrix op plus scalar adds; keep the
  accumulator in a cooperative tensor across K to get the accumulating form.
- **Function constants vs `constant` buffers**: compile-time pitches / extents select inlined, simpler copy code;
  the same values loaded from `constant` memory stay runtime values. Supports lokinfer's existing practice of
  templating shapes.
- **Masked collectives bug** (compiler `32023.921.6`): conditional half `simd_sum`, quad ops and `simd_is_first` can be
  wrong under partial masks after `gpu-flattencfg`. Our reductions inside `if (lane < n)` branches need partial-mask
  tests on M5-class compilers.
- **FP32 subnormals flush to zero** and NaNs canonicalize, even with safe math (tested add/sub/atomic paths).
- **Counter names** to read (gpudebug groups in section 3; Instruments uses similar names): utilization vs
  **limiter** per unit (`instruction_throughput_limiter`, `alu`, `f32`, `f16`, `neural_accelerator_*`,
  `last_level_cache_limiter`, `mmu_limiter`, `l1_cache_limiter`, `address_generation_limiter`), occupancy plus
  `occupancy_manager` target and `occupancy_target_influences` (register pressure, L1 pressure, memory-request
  stalls), `stack_l1_read_bandwidth` as the spill / private-memory signal. Do not add utilizations; a 100 %
  memory-stall *influence* is not 100 % stalled time. The skill's reading rules: read bandwidth above ~75 % of the
  roofline = memory-bound; high instruction-throughput limiter with bandwidth well below roofline = issue-bound (look at
  dequant / address math per byte).
- **gpudebug vs Xcode statistics disagree** on spilled bytes and registers for the same shader; neither is a runtime
  spill measurement.
- **Timestamps**: `MTL4CommitFeedback GPUEndTime - GPUStartTime` includes internal gaps of a multi-dispatch commit;
  inserted counter-heap timestamps can change scheduling (lokinfer already documents the precise-timestamp
  serialization effect).
- **Capture distorts bandwidth**: 209 vs 587 GB/s on M5 Max with a capture active.

Not actionable for lokinfer: the firmware, fault-recovery and memory-translation chapters, most of the instruction
encoding tables (MC opcode numbers change with the compiler build), and graphics counters. They are useful only to
understand why a phenomenon exists (e.g. the private-memory pool).

## 6. The `skills/` directory

`skills/metal-gpu-perf/` is an agent skill (front matter `name`, `description`) that teaches an AI coding agent to use
metal-perf: `SKILL.md` (136 lines: a question -> command table, an 8-step workflow, counter-reading rules, "traps that
cost hours") and four references loaded on demand: `references/gpudebug.md` (what `profile` fetches, the gpudebug tree,
quirks), `references/measurement.md` (A/B methodology and reporting), `references/instruction-level.md` (shader
cache, `-gline-tables-only`, `lines` / `inlines` / `air`, AIR pitfalls, "write a tiny probe kernel" advice),
`references/apple-gpu-notes.md` (which book chapter answers what). It is documentation, not code; the most useful
parts for us are the gpudebug quirks list and the reading rules, both summarized above.

## 7. Comparison with prof-lokinfer

prof-lokinfer (lokinfer `docs/profiling.md`, `python/lokinfer/prof/*.py`, ~3600 lines of Python) is a model-aware
profiler built into the lokinfer runtime; metal-perf is an application-agnostic toolbox around Apple's tools. They
overlap less than the feature lists suggest.

| Area | prof-lokinfer | metal-perf |
| --- | --- | --- |
| Per-kernel GPU time in the real call | Yes: Metal 4 counter-heap timestamps per kernel (and per dispatch with `--dispatch-times`), ~1 % overhead, CPU encode / wait lanes, timeline, memory plan, IR per pass | No (only replay intervals from `gpudebug`) |
| Devices | Mac CPU/GPU, **iPhone CPU/GPU via LokiHost** (`PROFILE` / `TAKE_PROFILE` / `GPU_INSPECT` protocol messages) | Mac only |
| Speed of light | Yes: compulsory bytes / FLOPs per kernel, % SOL, headroom, peaks from `perf/device_peaks.json` | Measures the read/copy ceiling only |
| Measured peaks | Mac from earlier microbenches + in-model maxima; **iPhone in-model only** | `bandwidth` probe (Mac) |
| Layout what-if | No | `access-pattern` |
| Idle / first-call cost | No | `idle-gap` |
| Hardware counters | `counters "<case>"`: one kernel looped under Instruments' Metal GPU Counters (trace-wide summary; SLC-resident weights caveat); `trace -t gpu-counters` with shader profiler intervals | `capture` + `profile` + `counters`: gpudebug replay of a real trace, counter means per shader-interval group, every group, units + sample counts |
| Compiler statistics | `metal regs` (metal-tt + the open applegpu disassembler: GPRs, half regs, spill ops, instruction count, occupancy band; Mac and Apple 7/8-class targets), `metal stats` (pipeline limits), `metal native` (binary-archive slice sizes, iPhone too) | `compiler_statistics.json` from gpudebug (temp/uniform registers, spilled bytes, instruction mix) for the top N shaders |
| Native code | AGX disassembly via applegpu (strong on our M2 Max; support for newer GPU generations not verified here) | None ("no AGX disassembler"); code bytes only |
| Source-line attribution | "GUI only" (Instruments' shader profiler) | `extract` + `lines` / `inlines`: code bytes per source line / inline from DWARF (`-gline-tables-only`) |
| AIR | `metal air`, `air-stats` (static instruction mix per address space), `source --emit-air` | `air` with call trees, depth expansion and **archive closure** (MPP `libTensorOps.rtlib`) |
| A/B | `overhead --ab` and `tune`: variants alternate inside one process (commit-feedback GPU times); bench harness has `LOKINFER_BENCH_COOL_S` cool-downs; big-model decode needs one process per variant (lokinfer `docs/benchmarking.md`) | `ab run`: process per variant, ABBA, cooldown before every run, warm-up round discarded, paired geomean ratios, p10/p90 tails, best-run ratio |
| xctrace | Records traces (Mac and iPhone) and summarizes fixed tables (time profile, GPU intervals, performance states, thermal, counters) | Generic filter / group / sum over any exported table |
| Run conditions | Low Power Mode, power source, thermal state (phone at start and end) | Book recommends `pmset` records; not captured by the tool |
| Frequency / power | Manual `powermetrics --samplers gpu_power` (lokinfer `docs/benchmarking.md`); `trace` shows GPU performance-state intervals | None |
| Output | `run.json`, `report.html`, mlogs-viewer | Plain text, raw gpudebug JSON |

Gaps on the prof-lokinfer side that metal-perf fills: a measured streaming ceiling per device, the layout what-if,
first-call-after-idle cost, headless `.gputrace` capture + replay with per-shader counters inside a real model call
(our "Xcode GPU capture" item is still [planned] in lokinfer `docs/profiling.md`), source-line code attribution without
the GUI, AIR call trees across MPP archives, and a process-per-variant A/B with paired statistics.

Gaps on the metal-perf side that prof-lokinfer covers: everything iPhone, per-kernel timing in uninstrumented-like
conditions, SOL / headroom ranking, model-level structure (IR, memory plan, categories, torch comparison), and real
AGX disassembly with register counts.

## 8. Recommendations for prof-lokinfer

Ordered by priority. Efforts are rough, for one developer, assuming the v2 engine-process split described in lokinfer
`docs/profiling.md` (Rust CLI and analysis; Python engine for anything that runs lokinfer graphs or talks to the phone).
metal-perf is MIT: porting code (e.g. `src/dwarf/`, `src/xctrace/table.rs`, `src/gpudebug/session.rs`) is allowed
with the copyright notice kept; where a feature is Mac-only and needs no lokinfer integration, calling the installed
`metal-perf` binary is cheaper than porting.

1. **Measured per-device peaks, including the iPhone (P1, ~1 day Mac + 2 days iPhone).** Add `prof-lokinfer peaks
   -d mac-gpu|iphone-gpu`: run a read and copy probe (metal-perf's `read4` / `copy4`, plus a 2-4x unrolled variant so
   small grids are not latency-limited) over a buffer well above the SLC, a grid sweep up to 1M+ threads, best of N
   and median. On the iPhone, ship the probe kernels in LokiHost's metallib and add a protocol message (advertised in
   HELLO's `features`, like `gpu_inspect`) that runs them and returns JSON; size the buffer to the phone's memory.
   Write the result into `perf/device_peaks.json` with provenance (device, OS build, date, buffer size, grid, both the
   probe value and the in-model maxima), and keep SOL `bw = max(probe, in-model max)` so the LM-head-derived 375 GB/s
   on the Mac stays valid. The iPhone's 112 GB/s is today the least certain number in every SOL table; this replaces
   it with a measurement. Add a compute peak (FMA loop, f16 / f32, and a tensor-op GEMM on M5/A19-class GPUs) in the
   same command.
2. **Process-per-variant A/B with paired statistics (P1, ~1 day).** Add an `ab` mode next to the in-process `tune` /
   `overhead --ab`: variants as commands (or model settings launched as one process each), order reversed every round,
   cooldown before every run (default 20-30 s, matching our `LOKINFER_BENCH_COOL_S` findings), discard round 1, per-run
   median + p10, paired geomean ratio with per-round ratios, best-run ratio, and an A/A control variant by default.
   Take `scripts/lk-lock` for the whole run and log the estimated wall time first. This is what the big-model decode
   findings already require (one process per variant).
3. **Frequency / power capture next to A/B results (P2, ~1 day Mac).** While each A/B run (or `peaks`) executes, run
   `sudo -n powermetrics --samplers gpu_power -i <ms>` in the background and store per-run mean GPU active frequency,
   active residency and power with the samples; flag pairs whose mean MHz differ by more than a few %. Skip cleanly when
   `sudo -n` is not allowed. iPhone: no powermetrics; record the GPU performance-state intervals from an xctrace Metal
   System Trace for one round instead (already parsed by `trace`). Energy per call = W x time falls out for free.
4. **Access-pattern probe over lokinfer's real read patterns (P2, ~2 days).** Generalize metal-perf's two kernels to
   lokinfer's actual weight geometries and lane mappings: the q4 / q8 GEMV pattern (16 B contiguous per lane along a
   row), the few-row MMA fragment reader, and the iPhone tensor-op loader, each in its current layout and in a
   candidate repacked layout, with `rows`, `row_bytes = K x bits / 8` and copy rotation from the model's real shapes.
   Run on Mac and iPhone (same LokiHost message as item 1). Output: GB/s per pattern vs the device peak, i.e. the most
   a repack can gain before anyone writes it.
5. **Idle-gap check (P2, ~1 day).** Two parts: (a) metal-perf's synthetic probe on both devices, once per OS / device
   (records GPU ramp and pool-regrowth costs); (b) per model: the first call after 0.5 / 1.5 / 5 s of idle vs the
   steady-state call, reported next to the dashboard number for the interactive models (Kokoro, Qwen3-ASR decode).
   Also report each kernel's private-memory use (spill / stack ops from `metal regs`) so a kernel that inflates the pool
   is visible.
6. **Per-source-line code attribution (P3, ~2-3 days).** Build an attribution variant of the metallib with
   `-gline-tables-only` (same `-O` as release; `-frecord-sources` already used), then either carve the compiled
   binaries from the Mac shader cache as `extract` does, or (preferred, also works for iPhone targets if it holds)
   check whether `metal-tt`'s native output for `applegpu_gNN` keeps the DWARF line table; that is unverified. Port
   `src/dwarf/` (gimli, ~350 lines) to get bytes per line / inline, and go one step further than metal-perf: join line
   spans with the applegpu disassembly we already produce, so we report instructions (and spill ops) per source line,
   not bytes, and mark the K loop with the `layout` trick (loop header addresses).
7. **gpudebug replay for in-model counters (P3, ~2 days, Mac).** Wrap `gpucapture` (prefer bounded boundary captures:
   `gpucapture boundaries` + `start --boundary --count 1`, not until-exit) on the `_workload` process, then the
   gpudebug session flow (port `session.rs` with its quirk handling: `error:` lines with exit 0, no spaces in paths, one
   fetch per call, wait for `disp0`, terminate only our own session), and attach per-kernel counter means to the run's
   kernel table by mapping lokinfer pipeline function names to shader intervals. This removes the SLC-resident bias of
   the looped `counters "<case>"` mode. Replay is serial at high GPU state: counters and attribution only, never
   timing. Test `gpudebug -d` against the iPhone before planning any iPhone variant.
8. **AIR tree of MPP tensor ops (P4, use metal-perf directly).** For tensor-op work on the iPhone, run `metal-perf air`
   on `libTensorOps.rtlib` (Mac copy of the framework) to see which wrappers and conversions an MPP call expands to;
   no need to port it.

Not worth adopting: metal-perf's encoder segmentation heuristics (we have exact per-kernel timestamps), its plain-text
reports, and its in-tool statistics beyond item 2 (we already compute medians and percentiles).

## 9. Sources

metal-perf repository (<https://github.com/computer-graphics-tools/metal-perf>, commits up to `3026eb6`, 2026-10-19):

- `README.md`, `Cargo.toml`, `Cargo.lock`, `LICENSE`, `rustfmt.toml`, `.github/workflows/ci.yml`
- CLI: `src/main.rs`, `src/lib.rs`, `src/cli.rs`, `src/command.rs`, `src/error.rs`, `src/statistics.rs`, `src/text.rs`
- Probes: `src/probe/gpu.rs`, `src/probe/timing.rs`, `src/probe/bandwidth_args.rs`, `src/probe/bandwidth.metal`,
  `src/probe/access_pattern_args.rs`, `src/probe/access_pattern.metal`, `src/probe/idle_gap_args.rs`,
  `src/probe/idle_gap.metal`
- Capture / replay: `src/capture/capture_args.rs`, `src/gpudebug/session.rs`, `src/gpudebug/profile_args.rs`
- Profile analysis: `src/profile/profile_directory.rs`, `src/profile/shader_timeline.rs`,
  `src/profile/counter_series.rs`, `src/profile/shaders_args.rs`, `src/profile/counters_args.rs`
- Code attribution: `src/cache/extract_args.rs`, `src/dwarf/gpu_binary.rs`, `src/dwarf/lines_args.rs`,
  `src/dwarf/inlines_args.rs`, `src/dwarf/range_set.rs`
- AIR: `src/air/air_args.rs`, `src/air/ir_module.rs`
- A/B: `src/ab/run_args.rs`, `src/ab/report_options.rs`, `src/ab/run_summary.rs`, `src/ab/variant.rs`
- xctrace: `src/xctrace/table.rs`, `src/xctrace/xctrace_args.rs`
- Book: `book/src/SUMMARY.md` and every chapter listed in section 5
- Skill: `skills/metal-gpu-perf/SKILL.md`, `skills/metal-gpu-perf/references/{gpudebug,measurement,instruction-level,apple-gpu-notes}.md`
- `mtl-rs` 0.3.0 (crates.io; library name `metal`, objc2-based Metal bindings)

Apple documentation cited by the book: MSL specification 4.1
(<https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf>), MPP programming guide
(<https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf>), M5/A19 tech talks
(<https://developer.apple.com/videos/play/tech-talks/111432/>, <https://developer.apple.com/videos/play/tech-talks/111431/>),
GPU investigation with agents (<https://developer.apple.com/documentation/xcode/investigating-gpu-issues-with-ai-agents>),
shader bottlenecks (<https://developer.apple.com/documentation/xcode/reducing-shader-bottlenecks>), memory bandwidth
(<https://developer.apple.com/documentation/xcode/measuring-the-gpus-use-of-memory-bandwidth>), occupancy
(<https://developer.apple.com/documentation/xcode/finding-your-metal-apps-gpu-occupancy>).

lokinfer files compared: `docs/profiling.md`, `docs/benchmarking.md`, `python/lokinfer/prof/analysis.py`
(`DEVICE_PEAKS`, `device_peaks`, speed of light), `python/lokinfer/prof/metal.py` (AIR, native, `regs`, xctrace
parsing), `python/lokinfer/prof/overhead.py`, `python/lokinfer/prof/collect.py`, `python/lokinfer/prof/cli.py`,
`perf/device_peaks.json`, `bench/research/kernels/gpu.mm` (`read_bw`), `include/lokinfer/remote/server.h`,
`kernels/gpu/f16_fused.metal`, `kernels/gpu/f16_tensor.metal`.

Measurements: `metal-perf bandwidth`, `metal-perf access-pattern`, `metal-perf idle-gap` with default arguments,
measured 2026-11-18 on the lokinfer dev Mac (Apple M2 Max, macOS 27, Xcode 27.2).
