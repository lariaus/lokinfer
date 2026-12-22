# How to port a transformer / LLM model pipeline E2E: details

> **Before any kernel work, read [how-to-optimize-kernels.txt](how-to-optimize-kernels.txt)** (the user's kernel optimization checklist).

Agent-facing companion of [how-to-port-transformer-model.txt](how-to-port-transformer-model.txt) (the user's guide:
read it first; never edit it). Same sections, same order, in much more depth: mechanisms, per-model facts verified from
the checkpoints' files, design recommendations for lokinfer, pitfalls (symptom -> cause), test recipes, benchmark and
profiling notes, and sources. Written 2026-11-29 from deep research (engine source code and docs, papers, model files,
two AI-generated reference books treated as leads only). Claims marked UNVERIFIED are leads, not facts.

Maintenance: this doc is living. Every port updates it while the port runs, not at the end: see "Keep this doc and the
optimization diaries alive" in the last section (the user's rule). Keep it vendor-neutral and cite public sources.

Scope: text LLMs (as the guide), plus audio-input models since 2026-12-08 (section "Audio input models"); image /
video pipelines come later. The three levels (kernels -> forward pass -> E2E, every shape) apply to every transformer.

User decisions recorded during the guide's review (2026-11-29), so agents don't re-open them:
- Dashboard metrics: TTFT (text in -> first text out) and TPOT ((E2E - TTFT) / (n - 1)) only.
- Scenarios: a handful of fixed input / output token pairs + one multi-turn warm-cache scenario; per-device sets.
- Greedy; warm process (warm-up before timing); thinking off in benchmark scenarios; best lossless knobs per engine;
  identical weights or lossless conversions only; same measurement points for every engine.
- #1 rule with noise: a gap within the measured run-to-run spread is a tie; #1 = ahead or tied everywhere, no clear loss.
  **NEVER SKIP AHEAD (user, 2026-12-01, asked many times):** Level 1 kernels at every E2E shape must win before the Level 2 forward pass starts, Level 2 before Level 3 E2E -- no "quick" E2E record with losers open; every step begins with its own online research pass; status updates go level by level with the open losers.
**Every shape, every state (user, 2026-12-01: "update the doc to mention that explicitly, that it's every shape"):** the kernel and forward-pass scorecards must cover EVERY op shape that ANY E2E scenario executes on that device -- derived from the scenarios, never hand-picked; measured the standard way (warm, steady state, idle GPU; user, 2026-12-01: kernel benches in a post-decode state are "terrible, no one does that"). Per scenario: every prefill chunk (its row count AND its cached-key position: prompt-xl = chunks at keys 0 / 2k / 4k / 6k; multiturn-warm = the new tokens over the cached prefix), every decode position up to isl + osl, every op of the layer (qkv, attention, o, gate|up + SwiGLU, down, norms, LM head, sampling) and each engine's own chunking for the reference side. A level is "led" only when every case on that list wins; a lead on a subset says nothing about E2E (2026-12-01: kernels + forward pass "all ahead" from an idle GPU and 2k-token prefills only, while the Mac long prompts tied after a decode and iPhone prompt-xl led by only x1.05 -- long-context prefill attention and the post-decode state were never raced).
  **Slow E2E cell -> its shapes at kernel level first (user, 2026-12-01: "as soon as you see a slow E2E, test those shapes at kernel level and optimize them first"):** a tie or thin lead on an E2E cell is answered by racing that scenario's op shapes at kernel level against the reference and optimizing the losers there, then the forward pass at those shapes, then re-recording E2E -- never by E2E-level experiments first.
  **This is the dashboard's verdict, NOT the goal: a port's goal ("explode the fastest references") needs a clear lead on
  every cell; a tie is never "done" (2026-11-30).**
- Config precedence: a CLI flag wins over an environment variable, with a warning on every override.
- On iPhone, the whole E2E pipeline runs on the phone; the Mac only sends requests and collects device-side timings.
- Speculative decoding: deferred (explore later). Open: whether a separate draft model counts as a lossless knob.

## Expert-streaming MoE models (experts larger than RAM): start from the MN5 playbook

A model whose experts stream from the SSD (MN5, 2026-12-22: L3 record 5, 12 / 12 vs llama.cpp, TPOT 2.7-4.2x faster)
wins or loses on the expert path, not on the kernels alone. Before designing its driver, read docs/big-models.md
"What beat llama.cpp end to end" (the 8-point checklist: layer-major prefill, next-block prediction + prefetch, a
two-level exclusive cache sized from free memory, cold prompt sweeps, Level 1 kernels, a C++ driver with async
command buffers, overlap of all expert-independent work with the wait, stage-by-stage measurement against the
reference's own counters) and the MN5 diary (docs/optimization-diaries/mn5-mxfp4-mac-gpu.md) for the rejected ideas.

## Profiling and optimization: tools and docs to use FIRST (read before EVERY measurement, race or profile)

User, 2026-12-09: "for profiling / opti use all the tools and docs you have at your disposal". Agents keep re-deriving
methods that are already written down and get them wrong (2026-12-09, Qwen3-ASR S10: a fresh session raced kernels with
wall time, then independent calls, then single calls on an idle GPU: three false losers, ~1 h lost, while every one of
these pitfalls was already in the docs below). So, literally, before the first measurement of a step, and again after
any context reset or summary (a summary keeps the "what", never the "how"):

1. Open and read (do not rely on recall):
   - `docs/how-to-optimize-kernels.txt` (the user's kernel optimization checklist), first;
   - the previous model's scorecard doc for the same level and device, method section first:
     `docs/impl-notes/llama3-8b-mac-l1-scorecard.md`, `docs/impl-notes/qwen3-asr-mac-l1-scorecard.md`;
   - `docs/benchmarking.md` ("Kernel vs a reference engine: in-process, interleaved", "Kernel vs MLX by GPU time",
     "Iteration protocol", "Long runs: watch them", "Shared-resource locks");
   - `docs/profiling.md` + `docs/prof-lokinfer.md` (every profiler command, the clocks lesson);
   - `docs/autotuning.md` (explicit / grid / local / random under a budget, per-shape `--sweep` -> rule);
   - `docs/kernels/*.md` (gemm, attention, reductions, elementwise, convolution: kernel designs and their history);
   - the optimization diaries `docs/optimization-diaries/*.md` of the same kernel family and device;
   - `docs/big-models.md` (GB-size models: transport, device-resident state, machine-state gotchas);
   - `docs/model-inference-optimization-guide-details.txt` and this doc's sections "General guidelines for
     profiling / benchmarking" and "Racing that list against the reference".
2. Pick the existing tool for the job (extend it with a MODEL / case switch rather than writing a new script):

| job | tool |
|---|---|
| E2E shape list (every scenario, call counts) | `bench/e2e/asr_shapes.py` (trace with `LOKINFER_PROFILE=2`) |
| kernel vs MLX, Mac (THE Level 1 tool) | `bench/external/ab_gpu_time.py CASE ROWS BLOCKS` (GPU time, interleaved in one process; `MODEL=llama3 / qwen3-asr / qwen3-asr-enc`; `CHAIN=16` for every call < ~0.5 ms; `OURS_OPTS` arms) |
| attention vs MLX (decode, chained) | `bench/external/ab_vs_mlx_attention.py` (`CHAIN=32`, `HQ / HKV`, variant `model`) |
| our own variants against each other | `bench/external/ab_own_arms.py` (alternating 1 s blocks, rotated) |
| kernel vs MLX Swift, iPhone | `bench/external/iphone_kernel_race.py` + the baseline app's KernelBench (`scripts/ios_run_app.py`) |
| why is a kernel slow | `prof-lokinfer counters '<case>'` (ALU vs buffer-read limiter vs occupancy; case in `bench/kernels/bench_f16_fused_gpu.py`), `prof-lokinfer lines --top N` + disassembly weighted by cycle cost, `prof-lokinfer metal regs` (GPRs -> occupancy class; compare every tiled kernel with its aligned dense twin: row masks alone took the MoE expert GEMM from 62 to 106 GPRs, G26X.8), counters of the exact race cell via `SAVE_LKM=PATH` on `ab_gpu_time.py` + `prof-lokinfer trace PATH.lkm --inputs PATH.npz -t gpu-counters` (the bench case may miss the model's runtime options), `prof-lokinfer peaks` / `access-pattern` (bandwidth ceilings) |
| per-kernel table of a model / forward pass | `prof-lokinfer run` (+ `-d iphone-gpu --inputs x.npz model.lkm` for any op on the phone), `compare`, `report`, `viewer` |
| runtime overhead, setting A/B, tuning | `prof-lokinfer overhead --ab`, `tune`, `autotune` |
| clocks / power of any framework's benchmark | `prof-lokinfer power -- <command>` (never compare clocks across different workloads) |
| idle / ramp effects | `prof-lokinfer idle-gap`, `scripts/mac_wait_cool.py` |
| instruments | `prof-lokinfer trace` (xctrace), `sample` (CPU stacks) |
| DRAM read ceiling by access pattern (width, loads in flight, chunk order, dispatch split, SLC size) | `bench/kernels/stream_probe.mm` (LokiHost `--run-stream-probe`, ~30 s; Mac CLI `-DLK_STREAM_MAIN`); A20 Pro: 112.0 GB/s best, 111.0 for one-simdgroup-per-row GEMV loads |
| is the bandwidth ceiling the DRAM or the GPU? | the same probe, mix mode (LokiHost `--run-stream-mix`): CPU threads + the GPU streaming together; A20 Pro: never above 113.3 GB/s = the DRAM limit, so the theoretical decode bound is bytes / ~113 (docs/megakernels/theoretical-limits.md) |
| option A/B on the phone (fastest loop) | `bench/external/iphone_tune.py --ref <race jsonl> --arms '[...]' cases` (rotated arms, 20-60 s per run; "est vs MLX" drifts with the phone's heat between sessions: trust the arm ratios, confirm flips with a race) |
| race only some cells, iPhone | `LK_ONLY=<file of icases> bench/l1/run_iphone.py OUT 32` (e.g. the current losers; 30 cells ~3-7 min) |

3. Measurement rules that keep being relearned (all already in the docs above):
   - GPU time, both engines interleaved in one process; never wall time per call (~0.1 ms host overhead).
   - Calls shorter than ~0.5 ms: DEPENDENT chains (16-32 calls in one graph / one evaluation, residual or zero-cost
     output view as the dependency). Never N independent calls per evaluation (MLX overlaps them) and never single
     calls with a sync each (the GPU stays at a low clock).
   - Sanity check every row: time must scale with the work across rows, and per-pair spread must stay under ~5 %;
     otherwise the clock or the method is wrong, not the kernel.
   - The reference side mirrors the reference engine's own model code (read it first).
   - Ablations (skip one kernel of a pair to time the other) must leave REAL data in every buffer the kept kernel
     reads: Apple GPU clocks depend on the data, so a skipped producer that leaves zeros makes the consumer look ~14 %
     faster (Gemma 4 global attention P V, 2026-12-15). Skip the producer only after a few full calls.
   - Before calling a kernel "at the hardware ceiling", time the reference's plain building blocks at the same shapes
     (e.g. its GEMMs as a dependent chain) and lokinfer's own stock path: on Gemma 4's hd 512 attention that showed
     9.5-9.7 TF/s available vs 7.2-8.4 in the custom kernels; rebuilding the score GEMM on the stock lkm::Gemm loop
     flipped the cell. A "~80 % of peak" estimate from published per-cycle numbers had said there was nothing left.
   - A kernel whose output cannot feed its own input (e.g. attention: out [M, C], in qkv [M, 3C]): chain it with the op
     that feeds it in the model and subtract that op's chained row; independent repeats let MLX overlap tiny kernels.
   - Small kernel slower than the reference: `prof-lokinfer counters` first. Low occupancy with every limiter low = a
     serial latency chain: count barriers and dependent memory round trips and cut them (one fused reduction, loads
     hoisted before the reduction), rather than adding threads.
   - Suspect the runtime's per-dispatch cost? Separate it from the kernel: a chained trivial kernel (`ab_gpu_time.py
     add`) with and without the barrier, then a raw-Metal microbench of the same launch shape at full power (Low Power
     Mode off; an earlier table taken in Low Power Mode with 1-threadgroup kernels was misleading). On the M2 Max every
     dependency form costs the same (classic concurrent + memoryBarrier, serial encoder, MTL4 encoder barrier: ~6 us at
     104 threadgroups, 2026-12-09), so the barrier API is not a lever there. Check each engine's GPU clock on its
     own loop (`prof-lokinfer power -- <loop>`): tiny dependent chains sit at the lowest DVFS states.
   - Prologue fusion of a full-row reduction (LayerNorm / RMSNorm statistics in the next GEMM): every column tile
     re-reads its rows for the statistics (N / BN times), so it lost to norm + GEMM at every Qwen3-ASR encoder row
     (2026-12-09). It pays for GEMVs (one row, rms_gemv) or when the producer's epilogue emits the statistics
     (CUTLASS example 37). Race the fused kernel against the two-dispatch op before switching.
   - Forward pass: balanced on / off / off / on with `mac_wait_cool`; check the forward-pass delta before trusting a
     kernel ratio.
   - Fast and right (2026-12-10, docs/benchmarking.md "Benchmark fast without losing the answer"): sample shapes
     (min / max / even points / kernel-switch and alignment edges), fastest reference only, one pass + repeat the
     marginal cells, cross-check each reference number with its recorded E2E, read the thermal PRESSURE level (pmset
     says nothing while the GPU throttles to ~440 MHz), cool only before blocks that heat.

   - Before building a lever, grep every optimization diary of the same kernel family for it (2026-12-21, MN5: a
     hybrid split-K and a fused split-K reduce were rebuilt and lost again; both had lost on Qwen3.8 three days
     earlier). Then count the work outside the loop first: `C.gpu_counts()` around one call of the race cell
     (dispatches, barriers). Independent repeats that each show a barrier mean the hazard tracker serializes them
     (a shared scratch / partial buffer) while the reference overlaps them: MN5 latent_down / idx_qb flipped from
     1.03 / 1.02 with f16.q8_overlap, no kernel change.

   - ARMS races with more than ~2 arms per row drift (2026-12-21, MN5 Q8_0 GEMMs, M2 Max): from about the third arm
     on, BOTH engines read slower within the same recording, and MLX slows more than ours (gdp_qkv 512: MLX 6960 ->
     8106 us, ours 6335 -> 6939), so later arms look 4-7 % better by ratio while being identical code (a swizzle arm
     that changes nothing "won" 0.910 -> 0.847). Keep a candidate only after a 2-arm race (current, candidate) in both
     orders; in a wide tune, trust only the first two arms' ratios.

   - A compute-bound tile at ALU ~91 % with MMA utilization stuck a few points under the big-M figure: check the
     register step before any loader idea (2026-12-21, MN5 Q8_0 64x64 tiles, M2 Max). `prof-lokinfer metal regs
     <kernel>` gives GPRs and the threads per core they allow; the table steps (here 72 -> 704, 68 -> 768 threads), so
     one or two GPRs can cost a whole resident threadgroup (5 vs 6 tiles of 128 threads = 20 vs 24 simdgroups; the
     ALU saturates around 24). Cheap cuts that moved it: 32-bit element offsets from the kernel-argument (uniform)
     base pointers instead of per-thread 64-bit loader pointers, an index derived from another (scale = byte offset
     >> 5), a half instead of a float for a held scale, one 32-bit output offset computed before the loop, and the
     unchecked store on tiles that are always whole. 71 -> 67 GPRs = -2..-4 % on every such cell, bit-identical. Two
     loader redesigns (paired / shuffled 32-bit stores) had lost before this; a measured ablation (skip the operand's
     loads after the first K step) bounded the whole loader at ~7 % and pointed away from the loader itself.
     A kernel with two roles behind a branch (whole-K tiles to half, K-sliced tiles to float partials) is allocated for
     the union of both branches' live values (here 69 vs 67 for either alone); recomputing values after the loop does
     not fix it. Split it into two kernels dispatched back to back with no barrier when their outputs are disjoint
     (Metal runs barrier-free dispatches of one encoder concurrently, so the short role still fills the long one's last
     wave), and give the 3-level index its own grid dimensions instead of divisions (69 -> 67): -1.5..-2.3 % on every
     such cell, and a schedule that had lost at the old register step (latent_up 1024 hybrid) won after it.

   - A per-op harness that times cells one after another drifts with the GPU clock (2026-12-21, M2 Max): the same
     call read 585 us on a cool GPU and 639 us after ~20 s of continuous load (prof-lokinfer power: 1342 MHz average
     vs 1398 max), so separate processes disagree by up to 10 % depending on what ran first. For A / B decisions race
     the arms in one process, interleaved in short blocks (bench/models/mn5_l1.py ARMS, ab_gpu_time ARMS); record in
     the same thermal regime as the reference was measured (test-backend-ops: ~1 s per op back to back, ~1330 MHz).
     Better still, never record against a stored reference column: a full sequential record (heavy cells first) read
     ours 10-16 % slower than in isolation (gdp_out 512 619 vs 533 us) while the stored llama.cpp numbers were
     themselves off in both directions when re-timed (latent_down 512 337.9 -> 344.6, gdp_out 512 692 -> 656 us).
     Re-time the reference next to ours: bench/models/mn5_l1.py LIVE_REF=1 runs test-backend-ops perf on only the
     cell's exported ops (their lines of the ops file) and alternates it with ours LIVE_ROUNDS times (medians); the
     MLX harness already interleaves both sides in one process.

   - Iterate fast on the last losers (user, 2026-12-11 iPhone L1: "go faster", "fix forward"):
     - Specialize, never regress (user, 2026-12-11): a change applies ONLY to the shapes where it is faster. If it
       wins on 5 shapes and loses on 20, keep the old kernel / parameters for the 20 and pick per shape (dispatch
       code, a runtime rule, template parameters or an if / else in the kernel). Never look for one kernel that fits
       every shape, never accept "wins N, loses M". So every kernel change lands as a NEW variant next to the old
       one (no in-place rewrite); the tune decides per shape, or by a condition that held on every measured shape
       (e.g. edge tile >= half full); unmeasured shapes keep the old path.
     - Few kernels, many parameters (user, 2026-12-11): 4-5 templated kernels per complex op (GEMM: specialized tile
       GEMM, split-K, thin rows, ...) with compile-time parameters (tile, K depth, epilogue, edge handling), and ONE
       per-op dispatch (a big switch on the shape is fine) that calls kernel X with parameters Y -- what MLX's
       matmul.cpp does. Build on the existing kernels and dispatch (no rewrite): each new optimization is one more
       case / parameter set for the shapes it wins, every other shape keeps its code, so nothing regresses.
     - Losers first: race ONLY the losers with a new rule (~5 min for ~20 cells). Only if some flip, run a short guard
       race (<= ~15 min) of the cells the rule touches that are at risk (ratio >= ~0.98 of the reference) -- a rule set
       from qkv 1167 alone flipped 3 near-1.0 winners (1473 / 1872 / 2048). Never the guard race first, never a
       100+-cell race (a 230-cell / 1 h radius race before knowing any loser flipped was pure waste).
     - Before launching any race / tune, state its cell count and wall time (~16 s per iPhone cell); cut anything
       over ~15 min.
     - A bad rule: revert it and mark the rows it produced `"void"` (the count skips them, the cells score from their
       earlier rows of the same code). Never re-race code that is identical to what earlier rows measured.
     - The race tool re-races (after a cool-down) any cell more than 2 % below its best clean ratio before it can lower
       the scorecard: a heating phone recorded enc proj2 3902 at 1.14 while the A/B of the same minute said 0.93.
     - One deploy carries several kernel ideas; one wide tune runs every lever as an arm over ALL losers (rotated
       rounds); then rules restricted to the shapes that won; then the losers race, then the short guard race. No per-idea
       deploy / test / tune / race cycles, and never let the phone idle between steps (queue the next step behind).

## The Tokenizer

### What "correct" means here

The model was trained on one exact function from text to ids. Any other function gives a model that "works" but is
quietly dumber. Tokenizer bugs never crash: a doubled BOS, a missing stop id, a wrong pre-tokenizer arm or a lost
`ignore_merges` flag all produce valid id sequences that name the wrong text. So the contract is bit-exact parity with
the reference, in both directions. The reference is Hugging Face `tokenizers` loading the checkpoint's own
`tokenizer.json`, plus `transformers` `AutoTokenizer` for the extras in `tokenizer_config.json`.

- **encode**: text -> ids, identical to `tok(text, add_special_tokens=False)["input_ids"]` for every input. That
  includes inputs containing literal special-token strings, combining marks, CJK, emoji, `\r\n`, NBSP and long
  whitespace runs.
- **decode**: ids -> text, identical to `tok.decode(ids, skip_special_tokens=...)` for every id sequence. That includes
  sequences that end mid-UTF-8-character and padding ids (embedding rows past the tokenizer size).
- **stream decode**: the streamed deltas plus the final flush concatenate to the one-shot decode. No delta ever contains
  a U+FFFD that the one-shot decode would not contain. The end-of-stream policy is in "Decode and streaming" below.

Speed is secondary. The guide says "Tokenization is microseconds, a tiny share of TTFT". But see "Performance" below:
re-tokenizing, and on Gemma re-rendering, a long multi-turn conversation every turn is *not* negligible once the KV
cache makes that turn's prefill cheap.

### What lokinfer already has

lokinfer's existing tokenizer is phase 3's, written for Qwen3-ASR. Files: `src/speech/tokenizer.cpp`,
`src/speech/tokenizer_encode.cpp`, `src/speech/tokenizer_convert.cpp`, `include/lokinfer/speech/tokenizer.h`.

- **Model:** a byte-level BPE for the Qwen2 regex.
- **Artifact:** a compact `.lktok` file converted from `tokenizer.json`. The C++ `convertTokenizerJson` and
  `python/lokinfer/speech/tokenizer_data.py` must produce identical bytes.
- **Added tokens:** literal matching, longest first, with a linear scan per position.
- **NFC:** via CoreFoundation, with an ASCII / `< 0xCC` fast path.
- **Split regex:** a hand-coded scanner for the Qwen2 regex. The code comment says "no regex engine: llama.cpp's
  std::regex version overflowed the stack, #21257". Its category tables are generated from Python 3.14's
  `unicodedata` (Unicode 16.0.0, `src/speech/unicode_tables.inc`).
- **Merge loop:** a naive O(n^2) loop (`Tokenizer::bpe` rescans all pairs and calls `erase` once per merge).
- **Streaming:** a `StreamDecoder` that holds back an incomplete trailing UTF-8 sequence.
- **Converter limits:** it rejects `ignore_merges=true`, `byte_fallback` and any normalizer other than NFC.
- **Llama reference:** `models/llama3/reference.py` still uses `AutoTokenizer.apply_chat_template(..., tokenize=True)`
  and hard-codes `EOS = (128001, 128008, 128009)`.

**Update (Llama 3 port, 2026-11-29, measured).** The tokenizer now lives in the text layer (`src/text/tokenizer*`,
`include/lokinfer/text/tokenizer.h`, namespace `lk::text`; `lk::speech` keeps aliases) and accepts the Llama 3 family:
- `.lktok` header flags: bit 2 = `\p{N}{1,3}` digit runs (the Llama 3 regex is the Qwen2 one with that single arm
  changed), bit 3 = `ignore_merges`; normalizer NFC *or none*. The Python and C++ converters stay byte-identical (4.84 MB
  file for Llama 3) and both take the union of `tokenizer.json` added tokens and `tokenizer_config.json`
  `added_tokens_decoder`.
- The merge loop is now O(n log n) (heap of candidate merges, stale entries skipped by re-checking both symbol ids,
  ties to the lowest position): `"a" * 100000` encodes in 37 ms, `"ab" * 40000` in 26 ms, all identical to HF.
- `encode(text, allowSpecial)`: `allowSpecial = false` treats *special* added tokens as text (HF
  `split_special_tokens=True` / `encode_special_tokens`); non-special added tokens still match.
- Results: 166 seed strings x both special modes, every template / greedy golden prompt, and a 28,000-string fuzz
  (7 generators: vocab words, vocab words + exotic whitespace, random Unicode incl. astral, ASCII punctuation /
  whitespace, digit runs incl. non-ASCII digits, added tokens mixed in, contraction / long-s runs) x 2 modes: **0
  mismatches** against HF `tokenizers` 0.23.3, first run. Decode and stream decode identical too.
- Load: 16 ms for the 128,256-id / 280,147-merge file (two hash tables built at load), vs HF's 193 ms from JSON. The
  mmap-only artifact proposed below is therefore not urgent for Llama; measure it on the iPhone before building it.
- Lesson: porting a second regex family was one arm of the hand-written scanner plus two flags, because the scanner
  was already written as "the alternatives in order" with Oniguruma semantics. Write new scanners the same way.

**Known divergence, verified 2026-11-29: CoreFoundation NFC is not the reference's NFC.**

| Composition (Unicode version) | macOS `precomposedStringWithCanonicalMapping` | HF `tokenizers` 0.23.3 `NFC` | Python 3.14 `unicodedata` 16.0 |
|---|---|---|---|
| U+11935 U+11930 -> U+11938 (Dives Akuru, 13.0) | composes | leaves it alone | composes |
| U+113C2 U+113C2 -> U+113C5 (Tulu-Tigalari, 16.0) | composes | leaves it alone | composes |
| U+1611E U+1611E -> U+16121 (Gurung Khema, 16.0) | composes | leaves it alone | composes |
| U+16D67 U+16D67 -> U+16D68 (Kirat Rai, 16.0) | leaves it alone | leaves it alone | composes |

HF still composes Unicode 7.0 pairs such as Grantha U+1134B, Tirhuta U+114BB and Siddham U+115BA. So its normalization
tables date from somewhere between Unicode 7.0 and 12.x.

Its split regex is another story. The Oniguruma `\p{L}` in HF knows Unicode 16 letters: Garay U+10D50 joins the
surrounding letters. So one reference tokenizer mixes two Unicode versions, and neither CoreFoundation nor Python's
tables match both.

Fix: generate both tables *from the oracle*. Run every code point, and every (starter, combining) pair that
`unicodedata` says composes, through the HF normalizer and the HF pre-tokenizer, and store the results. Keep the
per-code-point sweep (Tests, item 2) as the guard. lokinfer's existing category tables (Unicode 16) match the
reference on the probes above.

Recommendation:
- Promote this tokenizer to a text-layer tokenizer, e.g. `src/text/tokenizer*` and `include/lokinfer/text/`.
- Keep the Qwen2 path as one configuration of a generic engine, parameterized by the five `tokenizer.json` components:
  normalizer, pre-tokenizer, model, decoder and added tokens.
- Make the converter a strict whitelist. Any component or flag value it does not implement is a conversion error that
  names the field. Never approximate silently: a vocabulary wrong on 2 % of rows still passes an English test corpus.

### Per-model tokenizer facts (verified from the checkpoints' files, 2026-11-29)

Checked by parsing `tokenizer.json`, `tokenizer_config.json`, `generation_config.json` and `config.json` of these
checkpoints:
- `meta-llama/Llama-3.2-1B-Instruct`. Its `tokenizer.json` is byte-identical to 3.1-8B's (same md5).
- `Qwen/Qwen3.5-9B`, plus the templates and generation configs of 0.8B, 2B, 4B, 27B and 35B-A3B.
- `Qwen/Qwen3-VL-8B-Instruct` and `-Thinking`.
- `openai/gpt-oss-20b`.
- `zai-org/GLM-4-9B-0414` and `zai-org/GLM-Z1-9B-0414`.
- `google/gemma-4-E2B-it` and `gemma-4-31B-it`.

| | Llama 3.x | Qwen3.5 | Qwen3-VL (text) | gpt-oss-20b | GLM-4 / Z1-0414 | Gemma 4 |
|---|---|---|---|---|---|---|
| model | BPE byte-level | BPE byte-level | BPE byte-level | BPE byte-level (o200k_harmony) | BPE byte-level | BPE, SentencePiece-style, `byte_fallback: true`, unk `<unk>` |
| normalizer | none | NFC | NFC | none | none | `Replace(" " -> "▁")` |
| pre-tokenizer | Split (cl100k-style regex, `\p{N}{1,3}`) + ByteLevel | Split (Qwen regex with `[\p{L}\p{M}]+`, `\p{N}`) + ByteLevel | Split (Qwen2 regex, `\p{L}+`, `\p{N}`) + ByteLevel | Split (o200k regex) + ByteLevel | Split (same regex as Llama 3) + ByteLevel | `Split(" ", MergedWithPrevious)`: a no-op, because the normalizer already removed every space |
| `ignore_merges` | **true** | false | absent (false) | **true** | **true** | false |
| base vocab / merges | 128,000 / 280,147 | 248,044 / 247,587 | 151,643 / 151,387 | 199,998 / 446,189 | 151,329 / 318,088 | 262,144 / 514,639 (E2B, after the 2026-11-03 fix); 514,906 (31B) |
| added tokens | 256, all special, ids 128000-128255 | 26 in tokenizer.json (14 special), plus 7 more special in `added_tokens_decoder` (248070-248076): **union = 33** (21 special), 248,077 ids | 26 (14 special), up to id 151668 | 21, all special, 199998-200018 | 14, all special, 151329-151342 | 24, all special: ids 0-4, 46-52, 98-106, 255999-258884 |
| non-special added tokens | none | 12: `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`, `<think>`, `</think>`, 6 FIM / repo tokens | same set | none | none | none |
| embedding rows (`vocab_size`) | 128,256 | 248,320 | 151,936 | 201,088 | 151,552 | 262,144 |
| BOS | `<|begin_of_text|>` 128000. The TemplateProcessing post-processor adds it on a default encode | none | none | `<|startoftext|>` exists; the template never uses it | none. The `[gMASK]<sop>` prefix comes from the template | `<bos>` 2, emitted by the template. The post-processor adds nothing (raw `"hi"` -> `[2202]`) |
| post-processor | TemplateProcessing (BOS) | ByteLevel (nothing added) | ByteLevel | ByteLevel | Sequence[ByteLevel] (nothing added) | TemplateProcessing (nothing added) |
| tokenizer_config `eos_token` | `<|eot_id|>` | `<|im_end|>` | `<|im_end|>` | `<|return|>` | GLM-4: `<|user|>`; Z1: `<|endoftext|>` | `<eos>` |
| generation_config `eos_token_id` | [128001, 128008, 128009] | **no generation_config.json for 0.8B-9B** (the HF file listing confirms it). 27B / 35B-A3B: [248046, 248044]. config.json `text_config.eos_token_id` = 248044 only | [151645, 151643] | [200002, 199999, 200012] | [151329, 151336, 151338] (both) | [1, 106, 50] (config.json: [1, 106]) |
| `clean_up_tokenization_spaces` | **true** (ignored for BPE by transformers 5.20.2) | false | false | false | false | n/a |
| unreachable rows (measured: valid-UTF-8 rows that merges alone never produce) | 588 | 201 (dead: never produced) | not measured | 0 | 893 | not measured; 232 more since the glitch fix (see drift below) |
| merge rank vs result id | monotone (rank == id order) | monotone, but 27 merges produce a result id smaller than an operand id | monotone, 0 violations | monotone | monotone | **not monotone** (465 inversions): ranks must come from the merge list |
| longest row | 128 chars | 128 | 128 | 128 | 512 | 31 |

Regexes, verbatim from `tokenizer.json`:

- Llama 3 and GLM-4-0414 (identical):
  `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
- Qwen2, Qwen3 and Qwen3-VL: the same, but with `\p{N}` (a single digit) instead of `\p{N}{1,3}`.
- Qwen3.5:
  `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
  - Combining marks stay on their letter; Qwen2 splits them off.
  - `tokenizer_config.json` repeats the regex as `pretokenize_regex`.
  - Declaring the Qwen2 scheme for a Qwen3.5 checkpoint passes English and diverges only on text with combining marks:
    Devanagari, decomposed Latin that NFC cannot compose, Vietnamese, and so on.
  - llama.cpp has a dedicated `unicode_regex_split_custom_qwen35`.
- gpt-oss (o200k):
  `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+`
  - It is case-aware: "CamelCase" splits into "Camel" and "Case".
  - Contractions are suffixes of the word.
  - `/` joins the tail of the punctuation run.
- Gemma 4: no effective pre-split. BPE runs over each whole segment between added tokens, with `▁` in place of spaces.
  - llama.cpp's `LLAMA_VOCAB_PRE_TYPE_GEMMA4` splits only on newlines (`[^\n]+|[\n]+`), "since BPE merge lookup asserts
    no newlines in tokens".
  - It runs on raw UTF-8 without the GPT-2 byte map (`byte_encode = false`).
  - It maps an all-newline word straight to its vocabulary row (PR #21343).

**Checkpoint drift is real. Pin artifacts per checkpoint and per HF revision (commit sha), never per family.**
- **Different blobs per size.** Gemma 4 E2B, E4B and 31B / 26B-A4B ship three different `tokenizer.json` blobs and two
  different chat templates.
- **A tokenizer fix on one size only.** On 2026-11-03, E2B received "Remediate 233 glitch tokens" (HF PR #51):
  - 267 merges were removed (514,906 -> 514,639). The affected rows keep their ids but become unreachable.
  - Id 249788 (U+2127A) was renamed `<glitch_pruned_249788>`.
  - Encodes changed: `"CYCLONEDB"` went from `[192703]` to `[137183, 183870]` (verified on the current file), and
    U+2127A now encodes as 4 byte-fallback ids.
  - The 31B repo has no such commit; its file still has 514,906 merges.
- **Template revisions.** Gemma 4 templates were revised 2026-04-10, 04-28, 05-18 and 07-15. The 07-15 revision was
  "null handling, reasoning preservation, turn-tag balance, input validation". `response_template` was added on
  2026-07-20.

### The encode pipeline, stage by stage (HF semantics to reproduce)

1. **Added-token split (first, on raw text).** HF extracts added tokens before normalization. The text between two
   added tokens is normalized, pre-tokenized and merged independently.
   - **Flags.** Every added token of every target has `single_word=lstrip=rstrip=normalized=false` (verified). So
     matching is a plain literal, leftmost-longest scan.
   - **Whitespace.** Whitespace around an added token stays in the neighbouring segments. Llama 3:
     `"Hello <|eot_id|> there"` -> `[9906, 220, 128009, 1070]`; the space before the token is its own token, 220.
   - **Atomicity.** Special and non-special added tokens are both atomic on encode.
   - **Where the table comes from:** the **union** of `tokenizer.json` `added_tokens` and `tokenizer_config.json`
     `added_tokens_decoder`. On Qwen3.5-9B, `Tokenizer.from_file` gives 248,070 ids and encodes `<|audio_start|>` as six
     text tokens `[27, 91, 16245, 4747, 91, 29]`. `AutoTokenizer` gives 248,077 ids and `[248070]`. The two files never
     conflict on a shared id.
   - **Implementation:** a trie or Aho-Corasick over the added strings, behind a first-byte prefilter. Every target's
     added tokens start with `<` or `[`, so text without those bytes skips the automaton with one `memchr`-class scan.
2. **Normalizer.** NFC (Qwen), `" " -> "▁"` (Gemma), or nothing.
   - NFC fast path: text whose bytes are all `< 0xCC` (no code point >= U+0300) is already NFC. A full quick-check
     (`NFC_QC`) skips more.
   - Composition tables must be the oracle's; see "What lokinfer already has". Verified: composed `é` and decomposed
     `e` + U+0301 both encode to `[933]` on Qwen3.5.
3. **Pre-tokenizer.** HF `tokenizers` compiles `Split` regexes with Oniguruma, and Oniguruma semantics apply:
   - At each position the *first alternative that matches* wins (leftmost-first, not longest). Greedy quantifiers
     backtrack.
   - The two subtle arms:
     - `\s*[\r\n]+`: the greedy `\s*` backtracks to the last newline of the whitespace run.
     - `\s+(?!\S)`: a whitespace run not followed by non-space. At end of text that is the whole run. Otherwise it is
       the run minus its last character, which then glues to the next word as its leading space.
   - `\s` is Unicode White_Space, which includes U+0085, U+00A0, U+2000-200A and U+3000.
   - Contractions are ASCII case-insensitive. HF's case folding also matches U+017F (long s) for `'s`; lokinfer's scanner
     already handles this.
   - The property classes follow Unicode 16 (verified with Garay U+10D50), not the older version used for NFC.
   - **Do not use `std::regex`.** Missing lookahead is not the problem: the ECMAScript grammar supports `(?=...)` and
     `(?!...)`. The real problems:
     - no `\p{L}`, `\p{N}` or `\p{M}` Unicode property classes;
     - no `(?i:...)` inline-flag groups;
     - no possessive quantifiers or atomic groups;
     - it works on `char` bytes (or `wchar_t`), and its `\s` does not match U+0085;
     - libstdc++ and libc++ implement it recursively, so long inputs overflow the stack (llama.cpp #21257);
     - it is slow.
   - llama.cpp's answer in `src/unicode.cpp` is the one to copy:
     - hand-written splitters per known pattern (`unicode_regex_split_custom_gpt2`, `_llama3`, `_qwen35`, `_kimi_k2`,
       ...), selected by an exact match on the regex string;
     - a generic fallback that "collapses" each non-ASCII code point to one byte representing its category, then runs
       `std::regex` over that (PR #6920).
   - For lokinfer: one table-driven scanner whose arms are fields:
     - letter class with or without marks;
     - digit run length 1 or 1-3;
     - case-aware letters;
     - punctuation tail `[\r\n]*` or `[\r\n/]*`.
4. **Byte-level map** (GPT-2 `bytes_to_unicode`). Each byte maps to a printable code point. Bytes 33-126, 161-172 and
   174-255 map to themselves; the other 68 bytes map to U+0100 onwards, in order.
   - Store the vocabulary as raw bytes after conversion, so encode and decode never touch the mapping at runtime.
   - Gemma 4 stores `▁` and real UTF-8 instead, plus 256 `<0xHH>` byte-fallback rows.
5. **BPE merge.** HF repeatedly merges the adjacent pair with the lowest rank (its index in `merges`), leftmost on
   ties, using a priority queue. tiktoken does the same with rank = the id of the merged bytes.
   - **Rank vs id.** For Llama 3, Qwen, gpt-oss and GLM the merge list is ordered by result id (measured: result ids
     never decrease along the list). So "rank = result id" is equivalent, except when two *different* candidate pairs
     produce the same result id. That can happen: Llama 3 has 280,147 merges for 128,000 rows, because the tiktoken
     conversion emits several splits per token. Prove the equivalence with the differential test before relying on it.
     Gemma 4's ranks are not id-ordered: keep the explicit rank table.
   - **`ignore_merges: true`** (Llama 3, gpt-oss, GLM). If the *whole pre-token* is a vocabulary row, emit it directly,
     before any merge (llama.cpp: `vocab.get_ignore_merges() && text_to_token(word) != NULL`). Only the whole pre-token
     counts: a substring of a longer pre-token still merges. Measured: 588 Llama 3 rows and 893 GLM-4 rows are reachable
     only this way. Getting it wrong silently changes the ids of those words.
   - **`byte_fallback: true`** (Gemma). A character with no row becomes its UTF-8 bytes as `<0xHH>` rows. NBSP:
     `"a b"` -> `[236746, 432, 398, 236763]`. `<unk>` appears only if a byte row were missing.
   - **Complexity.** Gemma 4 segments can be a whole paragraph (no pre-split), so the merge loop must be O(n log n):
     a heap plus a linked list, as in llama.cpp's `llm_tokenizer_bpe_session` and in HF. Never the O(n^2) rescan
     lokinfer has today.
6. **Post-processor.**
   - Llama 3's TemplateProcessing prepends `<|begin_of_text|>` on `tok(text)` with the default
     `add_special_tokens=True`. The chat template *also* emits it. Verified: a default encode of the rendered Llama
     prompt starts `[128000, 128000, 128006]`. Always encode rendered prompts with `add_special_tokens=False`
     semantics.
   - Gemma 4's post-processor adds nothing in HF. llama.cpp forces `add_bos=true` for Gemma 4 (PR #21500, with a
     load-time warning) because Gemma degrades badly without BOS.
   - Qwen, GLM and gpt-oss add nothing (verified: raw `"hi"` is a single id on each).

### Mistral 5 Nano (tekken-num3, from the GGUF; 2026-12-21)

- Source: the GGUF's `tokenizer.ggml.*` metadata (no `tokenizer.json` needed): `gpt2` (byte-level BPE), pre
  `tekken-num3`, 262,144 tokens, 532,391 merges, control tokens 0-999 special. `convert_tokenizer_gguf` writes the
  .lktok; llama.cpp's loader sets `ignore_merges` and `add_bos` for this pre-tokenizer, so do we.
- The split is case-aware, not `\p{L}+`: `[^\r\n\p{L}\p{N}]?U*L+ | [^\r\n\p{L}\p{N}]?U+L*` with U = Lu Lt Lm Lo M,
  L = Ll Lm Lo M (overlapping classes: the greedy U* gives back characters until an L follows), no contraction
  alternative, digits in right-aligned groups of 3 (`1234567` -> `1`, `234`, `567`), and the punctuation run also
  takes trailing `/`. Two new Unicode tables (tools/gen_unicode_tables.py).
- Chat template: the GGUF's `tokenizer.chat_template` (4,959 chars) renders byte-identically in our Jinja engine to
  transformers' `render_jinja_template` over 400+ cases (macros mutating a namespace inside `+` expressions,
  `default(x, true)`, `map(attribute=)`, for-if filters, `raise_exception`). It has no generation prompt: the prompt
  ends at `[/INST]` and the model opens `[THINK]` itself. `reasoning_effort` low / high / max (default high) goes into
  `[MODEL_SETTINGS]{...}`; anything else raises.
- Testing against `llama-tokenize`: pass the text with `-f FILE --no-escape`. `-p` and `-f` both unescape `\\` and
  `\"` by default, which looked like 3 tokenizer bugs in 516 strings.
- Generation loop for an out-of-core model (models/mn5/pipeline.py): when the forward pass is Python-orchestrated per
  layer (expert cache, prefetch), the C++ whole-graph pipeline cannot run it, so the loop sits next to the forward
  and reuses the C++ Tokenizer / ChatTemplate / sample_token. Encode the render segment by segment: template literals
  with special tokens parsed, message text without (a user's "[INST]" stays text); no extra BOS (the template writes
  `<s>`). Parse the output like the reference engine's Mistral 3 parser: `[THINK]` reasoning ends at `[/THINK]` or
  `[TOOL_CALLS]`. Check: the encoded golden prompts equal the reference engine's ids, and a free-running greedy run
  may leave the reference tokens only at a float64 near-tie (or onto the float64 argmax); after that the runs are
  different texts and no longer comparable.
- Configuring a Python-loop pipeline: bind the C++ knob registry (`C.text.E2EConfig`) rather than re-implementing
  layers in Python, so the registry, precedence, bench constraints and config hash stay one thing. An out-of-core MoE
  adds load knobs (`moe.gpu_cache_gb`, `moe.host_cache_gb`, `moe.prefetch`: exact, they move only memory and time). A
  template with an effort kwarg and no off switch needs `template.reasoning_effort` and a model `_bench_forced` that
  keeps `template.thinking` at auto (the default bench constraint is off).
- Chat prefix reuse with a recurrent state (GDP / Mamba-style layers can't roll back): keep the ids the state holds;
  when the next prompt extends them, prefill only the suffix. Otherwise restore a host snapshot of the recurrent state
  taken at the previous prompt's end. Store that prompt's last logits with it too, so a regenerate (same prompt, zero
  new tokens) needs no forward pass at all. Positional KV layers need no snapshot: rows past the restore point are
  overwritten before any causal read. Check: logits after each reuse path vs one full prefill. A reasoning template
  that replays `[THINK]` (Mistral recommends keeping the thinking) makes turn N+1 an exact extension of turn N.
- A Python-loop model behind the C++ CLIs: a model-folder manifest (`"format": "lokinfer-python/1"`) makes the CLI
  exec the model's runner with unchanged arguments, before parsing. The runner owns the flags, so it can refuse the
  ones that don't apply instead of ignoring them. When a test spawns the CLI, release the in-process model first
  (`close()`), or two copies share 32 GB and the numbers lie (TPOT 67 -> 140-440 ms).

### Decode and streaming detokenization (tokenizer side)

This is the tokenizer half. The loop half (offsets, stop strings, flush policy) is in Generation Loop §4.

**Decode:** concatenate each id's stored bytes, then apply lossy UTF-8. Each maximal invalid subpart becomes U+FFFD, as
in Rust's `String::from_utf8_lossy`, which lokinfer's `utf8Lossy` already mirrors.
- **Byte-level decoders** do no cross-token rewriting. `add_prefix_space` and `trim_offsets` in the Llama, gpt-oss and
  GLM decoders only affect offsets.
- **Gemma 4's decoder** is `Replace("▁" -> " ") -> ByteFallback -> Fuse`, with **no `Strip`**, unlike older
  SentencePiece decoders that drop the first leading space. A byte-concatenation decoder is exact when each `<0xHH>` row
  maps to its byte. Verified: 3,000 random id sequences decode with 0 mismatches against HF, and `" hello  world"`
  round-trips with its leading space.
- **Padding ids.** Ids >= the tokenizer size decode to nothing. These are padding embedding rows: Qwen3.5 has 248,320
  rows for 248,077 ids, gpt-oss 201,088 for 200,019, GLM 151,552 for 151,343. Better: the sampler masks them.
- **`clean_up_tokenization_spaces`.** Llama 3.x's `tokenizer_config.json` sets it to true. transformers 5.20.2 ignores
  it for BPE tokenizers, with a warning, so `"Hello , world"` stays as is. Older transformers 4.x applied it
  (`" ,"` -> `","`, `" n't"` -> `"n't"`). lokinfer never applies it. When comparing *text* with a reference engine,
  check which behaviour that engine has; ids are unaffected. This resolves the "[verify]" note in Generation Loop §4.1.

`skip_special_tokens` semantics: HF skips only the added tokens marked `special: true`. Verified consequences:

- Qwen `<think>` and `</think>` are `special: false`, so they survive a skip-special decode as text.
- Gemma `<|channel>` (100) and `<channel|>` (101) are special. `"<|channel>thought\nLet me think.<channel|>The answer"`
  decodes with skip to `"thought\nLet me think.The answer"`.
- gpt-oss: every harmony marker is special. A skip-decode of an analysis + final message yields
  `"analysishmmassistantfinalThe answer is 4."`.
- GLM-Z1 has no think tokens at all. `"</think>"` is three ordinary tokens `[522, 26779, 29]` (`"</"`, `"think"`,
  `">"`); followed by a newline it is `[522, 26779, 397]`, where 397 is `">\n"`. Reasoning detection must therefore be
  a string match on decoded text. mlx-lm's `_infer_thinking` treats it the same way: its last-resort "text markers" case
  covers templates that contain `<think>` while the vocabulary has no such token.

So channel and reasoning parsing must run on ids (or on a skip=False decode), never on the user-facing skip-special
stream. Also, an id-based output parser must treat *unknown* special ids as invisible. Otherwise a special token
outside its marker set leaks its literal spelling into content (seen in production serving stacks). See "Text
Templates".

Streaming, tokenizer side: a token's bytes need not be valid UTF-8 on their own. Llama 3 encodes the emoji `🙂` as two
tokens, 9468 and 19044, and decoding either alone gives U+FFFD (verified). There are two correct designs:

- **Byte hold-back.** This is lokinfer's current `StreamDecoder`, and mlx-lm's `BPEStreamingDetokenizer` /
  `SPMStreamingDetokenizer`.
  - Append the token's bytes to a pending buffer. Emit the longest prefix that ends on a complete UTF-8 character, and
    keep the incomplete tail (at most 3 bytes). O(1) per token.
  - It is exact for decoders without cross-token rewriting. That covers every target model: byte-level BPE, and Gemma
    4's Replace / ByteFallback / Fuse.
- **Offset re-decode.** This is vLLM's `FastIncrementalDetokenizer` (wrapping HF `tokenizers.decoders.DecodeStream`,
  available since tokenizers 0.21), and TGI.
  - Keep `prefix_offset` and `read_offset`. Decode `ids[prefix:]` and `ids[prefix:read]`, and emit the difference if it
    does not end in U+FFFD.
  - Seed it with the prompt's last few tokens (vLLM: `INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET = 5`), so the first
    generated token's leading space and Metaspace handling come out right.
  - It is needed only for decoders with `Strip`, `Metaspace(prepend_scheme)` or word-piece joining.
  - vLLM catches a `DecodeStream` "Invalid prefix encountered" error (`INVALID_PREFIX_ERR_MSG` in
    `vllm/v1/engine/detokenizer.py`) and recovers. Re-normalization of earlier text can break the window assumption.

Edge cases the tokenizer API must make explicit:

- **(a) End of stream inside a character** (a max-tokens cut or a cancel). The UI default is to drop the partial
  character, as Generation Loop §4.3 decides: the response stays valid UTF-8. A parity mode instead flushes U+FFFD the
  way one-shot `decode` does, and the golden tests use that mode. Both are a flag on `StreamDecoder::finish`.
- **(b) `skip_special_tokens`** must be applied identically in the streaming and one-shot paths, or the delta identity
  breaks.
- **(c) Leading-space trimming.** mlx-lm drops a leading space only while nothing has been emitted yet:
  - in `BPEStreamingDetokenizer._maybe_trim_space`;
  - in `SPMStreamingDetokenizer`, where `trim_space=True` is the default unless the `tokenizer.json` decoder lacks the
    Strip step.

  HF decode never trims. Reference text captured through mlx-lm can therefore differ from HF by that one space.

### Special-token injection policy

HF `encode` matches added-token strings anywhere in the input, including user content (`split_special_tokens=false` in
every target config). Verified: tokenizing a text that merely *quotes* `<|begin_of_text|>` produces the control id, and
a skip-special decode then silently deletes it. A user typing `<|im_end|>` can close their own turn.

**`add_special_tokens=False` does NOT protect against this.** It only turns off BOS / EOS insertion by the
post-processor. Some write-ups claim otherwise. The flags that do protect are `split_special_tokens=True` at encode, and
the chat-level option below.

The reference now has an oracle for the safe behaviour. transformers 5.x has `apply_chat_template(...,
tokenize=True, sanitize_control_tokens=True)`, default False (verified in 5.20.2):

- **How it marks input.** It wraps every control-token occurrence in messages, tools and documents with private-use
  markers U+F0000 / U+F0001 (dict keys excluded). It renders, splits the rendered text on the markers, and encodes the
  marked pieces with added-token matching off.
- **The control set:** all `special` added tokens, plus the non-special added tokens that appear in the template's
  literals, or `tokenizer.chat_control_tokens` if the checkpoint sets it. None of the targets set it.
  - Qwen3.5: 27 control tokens, i.e. 21 special plus `<think>`, `</think>`, `<tool_call>`, `</tool_call>`,
    `<tool_response>` and `</tool_response>`. The FIM tokens are not in the templates, so they stay atomic even in user
    text.
  - Llama: 256. gpt-oss: 21. GLM: 14. Gemma 4: 24.
- **Verified effect** on a user message quoting `<|im_end|> <think> <|eot_id|> <|end|> <turn|> <|user|>`: the prompt
  grows by 2-7 tokens per model, because the quoted tokens become text.
- **Edge cases.** It raises `Can't sanitize ...: the tokenizer produces it from plain text` if a control token is
  reachable through merges. Lone markers left by template `split()` calls are dropped, but still break the text so the
  two sides cannot re-join into a control token.
- **The same caveat as llama.cpp's.** Templates that *build* control tokens from data (`'<|' + role + '|>'`) are not
  covered. Role names are template literals in every target template, but test it.

**Two different "special tokens as text" semantics (found in the Llama 3 port, 2026-11-29, verified against HF):**
- `split_special_tokens=True` (tokenizers' `encode_special_tokens`): the special-token string is plain text *merged
  through* with its neighbours: `"Quote: <|eot_id|>"` encodes `" <|"` as one token (83739).
- `apply_chat_template(sanitize_control_tokens=True)`: the text is *split* at each control-token occurrence (the
  private-use markers) and each piece is encoded separately, so the same text gives `" "` (220), then `"<"`, `"|"`,
  `"e"`, `"ot"`, `"_id"`, `"|"`, `">"`. A tokenizer that implements only the first mode passes every plain-text fuzz and
  still differs from the chat reference on any message that quotes a control token. lokinfer has both:
  `encodeAppend(text, allowSpecial=false)` and `encodeUserTextAppend` (chat-mode user segments).

Design for lokinfer:
- The template renderer returns a list of segments tagged `template` or `user`. llama.cpp's Jinja engine does exactly
  this, PR #18462:
  - each string carries an `is_input` flag;
  - one-to-one string ops preserve the flag;
  - `split` results are marked only if all their parts are input;
  - `common_chat_templates_apply` returns the parts, each with its text and tokens.
- The tokenizer encodes `user` segments with added-token matching disabled (byte-level BPE of the literal text).
- Expose `--allow-special-in-input`: off in chat, on in raw mode and parity tests.
- Golden: lokinfer chat mode == HF `sanitize_control_tokens=True`; lokinfer parity mode == HF default.

### Reimplement or reuse

The guide prefers a from-scratch C++ tokenizer for famous models. One engine covers all targets: byte-level BPE (Llama
3, Qwen3.5, Qwen3-VL, gpt-oss, GLM), plus a SentencePiece-style BPE variant for Gemma 4 (Metaspace normalizer, no
pre-split, explicit ranks, byte fallback). Nothing needs a Unigram / Viterbi engine or WordPiece.

Libraries considered:

- **HF `tokenizers` (Rust):** the oracle. On iOS it needs a Rust static lib; mlc-ai's `tokenizers-cpp` wraps it plus
  sentencepiece and is used on iOS by MLC LLM. A heavier dependency than the code it would replace.
- **`swift-transformers` `Tokenizers` + `swift-jinja`** (Hugging Face; 1.0 in 2025): Swift, used by mlx-swift-lm. A good
  reference for an iOS-native implementation, slower than Rust.
  - One Apple-forum thread (April 2026) reports that swift-jinja 1.x "silently corrupts" Gemma 4 prompts, producing
    incoherent output. The author worked around it by building the prompt string by hand. There is no diagnosis and no
    upstream fix.
  - Treat it as a reason to test template output byte-for-byte on device, not as an established bug.
- **tiktoken** (Rust core, Python API): tiktoken-format vocabularies only, no NFC, no Gemma.
- **Performance inspiration, not dependencies:**
  - GitHub `rust-gems` `bpe` crate: a backtracking encoder over an Aho-Corasick automaton. Linear time, but it requires
    an "id-topological" vocabulary, and Qwen3.5 has 27 violating merges.
  - `fastokens` (Crusoe), `tokie`, `rs-bpe`.
  - Independent data point: "Incremental BPE Tokenization" (ICML 2026 spotlight, arXiv:2605.30813; Xeon, one thread per
    worker). It swaps a new BPE core into tiktoken and HF:
    - 0.96-1.59x over tiktoken;
    - ~1.0x over HF for regex-pre-tokenized models, 3.1x where there is no pre-tokenizer (CodeLlama);
    - "matches or outperforms" rust-gems' backtracking and table encoders.
  - Absolute rates from that paper: tiktoken cl100k on English ~11 MiB/s per core; HF with cache 0.8-1.6 MiB/s.

Recommendation: reimplement in C++ (lokinfer already did the hard part for Qwen2), and keep HF `tokenizers` as the test
oracle only (Python, Mac side).

### Design recommendations for lokinfer

- **Compact artifact.** Extend `.lktok` to v2, section-aligned so it can be `mmap`ed read-only. Load becomes a header
  check plus pointer fixups. That matters on iPhone, where parsing an 11-32 MB JSON costs hundreds of ms: HF load
  measured 193-527 ms on M2 Max. Sections:
  - a flat id -> bytes table: one byte blob plus offsets, where a zero-length row is a hole;
  - a bytes -> id hash index. Verify each hit against the row, so no collision-free hash search is needed;
  - a pair table (left id, right id) -> (rank, result id);
  - an added-token table with the `special` flag, the union of both config files, and a `control` flag (computed as in
    the injection policy above);
  - a scheme id plus flags (`ignore_merges`, `byte_fallback`, normalizer kind);
  - the oracle-derived Unicode tables;
  - a content hash of the source `tokenizer.json` / `tokenizer_config.json`, and the HF revision.
- **A cache-friendly pair table.** The merge table is far larger than L2 (Gemma 4: 514k merges; Qwen3.5: 248k), and most
  lookups miss.
  - Use open addressing with a separate 1-byte tag array (hashbrown's control-byte idea), so a miss touches only the
    tag line.
  - A naive flat array of entries was reported slower than `std::unordered_map` for the biggest tables. That is an
    unpublished production measurement; treat it as a hint to measure.
- **Piece memo.** Pre-tokens are Zipf-distributed. The reported figures are unverified, so re-measure on lokinfer's own
  corpus: the 1,024 most common pieces of a 700 KB agentic corpus cover 94-98 % of occurrences, the average piece is 4-5
  bytes, and 99.9 % are <= 16 bytes.
  - Use a fixed-size, set-associative cache keyed by the piece bytes packed into two 64-bit words (lossless for <= 16
    bytes). One cache line per set, ~8k slots (sized to a fraction of per-core L2), ids stored inline.
  - That removes the merge loop for almost all pieces. Pieces longer than 16 bytes bypass the cache.
  - fastokens v1 does the same in two levels: a lock-free per-thread L1 of 64K slots, over a shared L2 with 64
    independently locked shards.
- **ASCII fast lane.** On pure-ASCII stretches, every regex arm reduces to byte-class transitions.
  - Use a per-pair table ("do bytes i and i+1 belong to the same piece?") plus a handful of context rules: the optional
    one-char prefix, contractions, the `[\r\n]*` tail, and whitespace before a word.
  - That classifies 16-64 bytes per step, simdjson-style. On aarch64, avoid `movemask` emulation.
  - Anything >= 0x80 drops to the per-code-point scanner, which remains the reference.
  - fastokens v2 uses a hand-written scanner for the o200k family: direct byte checks for ASCII, tables for non-ASCII,
    no regex fallback.
- **Segment cache for chat.** Added tokens split the text into independently tokenized segments (stage 1), so
  tokenization *is* compositional across special-token boundaries.
  - Verified 2026-11-29: on 81-message conversations (~19k tokens, 172-498 segments) for Llama 3, Qwen3.5, gpt-oss, GLM
    and Gemma 4, the whole-prompt encode equals the concatenation of the per-segment encodes. Keep that as a test.
  - So encode per segment and cache ids per segment text for the session: turn N re-encodes only the new message.
  - **Pitfall (Q38E.7, 2026-12-19): "segment" means split at added tokens, not at the template's user / template
    text boundary.** Qwen3.8's tool block wraps a user-supplied description in template quotes: `...city.` + `",` is
    one BPE piece `.",` in HF's whole-text encode. Encoding the user text separately gave `.` + `",`. lokinfer now
    encodes user text on its own only when it holds a special-token string (the sanitized case); otherwise it joins
    the template text around it (`Tokenizer::containsSpecialText`).
  - Within one segment, appending text is not compositional. `" pipe"` (13961) + `"line"` (1074) re-merges into
    `" pipeline"` (15660).
  - TokTier (arXiv:2607.29678) repairs a small window around each append, splices only at a confirmed-stable
    pre-tokenization boundary, and otherwise widens the window or falls back. Zero divergence over 17 tokenizer
    families. Incremental BPE (arXiv:2605.30813) gives an exact O(n log^2 t) per-prefix algorithm. lokinfer does not
    need either, because chat appends always start a new segment.
- **API:**
  - `encode(text, {allowSpecial})` and `encodeSegments(vector<Segment>)`;
  - `decode(ids, skipSpecial)` and `tokenBytes(id)`;
  - `StreamDecoder`: one per stream, sharing the immutable tokenizer;
  - `isSpecial(id)`, `isControl(id)`, and `idOf(string)` for template and stop-token resolution;
  - `size()` (addressable ids), distinct from the model's `vocab_size` (embedding rows);
  - `count(text)`: the same walk as encode with the ids dropped, useful for context budgeting.

  Tokenizer objects are immutable and thread-safe; scratch lives in a per-call workspace.

### Performance: budget, numbers, optimization

Tools and docs (start at "Profiling and optimization: tools and docs to use FIRST" at the top of this doc): the
component bench `bench/components/asr_frontend.py` (tokenizer / detokenizer / front-end rows vs the references, timed
policy: warm-up + >= 30 runs), CPU hot spots `prof-lokinfer sample` (call stacks of a Mac run), the reference numbers
below as the bar; component rules in `docs/benchmarking.md` ("Principles", "Iteration protocol").


Reference numbers: HF `tokenizers` 0.23.3, one thread, M2 Max, 1 MB of English prose, measured 2026-11-29.

| tokenizer | load `tokenizer.json` | encode 1 MB | bytes/token | encode a 9-word prompt (median) | decode 1 MB of ids | template render (jinja2, 1 turn) |
|---|---|---|---|---|---|---|
| Llama 3 | 193 ms | 160 ms (2.7 MB/s) | 4.12 | 16 µs | 18 ms | 0.02 ms |
| Qwen3.5 | 306 ms | 185 ms (2.4 MB/s) | 3.84 | 17 µs | 26 ms | 0.04 ms |
| Gemma 4 | 527 ms | 185 ms (2.4 MB/s) | 3.74 | 11 µs | 66 ms | 0.07 ms |
| gpt-oss | 427 ms | 150 ms (2.9 MB/s) | 4.11 | 15 µs | 19 ms | 0.03 ms |
| GLM-4 | 333 ms | 155 ms (2.8 MB/s) | 4.09 | 15 µs | 23 ms | 0.01 ms |

lokinfer's Qwen3.8 tokenizer (Q38E.2, 2026-12-19): the Qwen2 split with combining marks in letter runs
(`[\p{L}\p{M}]+`, no `\p{M}` in the punctuation run; flag kTokMarks, a third range table from Unicode 16). A 2100-token
prompt encodes in 0.91 ms (HF 1.96), 28.8k tokens in 7.6 ms (HF 21.5), decode 0.69 ms. Two NFC lessons from its fuzz:
- CoreFoundation's NFC drops a **leading U+FEFF** (it reads it as a byte-order mark) and does **not compose a
  precomposed Hangul LV syllable + a trailing jamo** (U+CD24 U+11B1 -> U+CD2E): both handled around the CF call.
- HF's NFC tables and Unicode 16 disagree on a few mark orders (U+089F U+1ABF) and HF's regex knows marks assigned
  after Unicode 16 (U+1ADA): the fuzz skips strings whose HF and Python NFC differ (< 1 %) and unassigned code points.

lokinfer's Gemma 4 SPM BPE (G31E.2, 2026-12-19, M2 Max, one thread; same inputs to HF `tokenizers` 0.23.3): a
2100-token chat prompt encodes in 1.47 ms (HF 2.12), a 25k-token text in 17.4 ms (HF 26.1, no pre-split: one heap merge
over each whole segment), decode of 25k ids 0.57 ms (HF 6.8); `.lktok` load 24 ms. Implementation notes:
- Store the rows *decoded* (`▁` -> space, `<0xHH>` -> its byte, a separate kind so it never shadows the one-character
  row with the same byte): decode is then a plain byte concatenation and the streaming detokenizer's UTF-8 hold-back
  covers byte-fallback runs unchanged. Gemma 4 has no row collision under this mapping (checked: 0 of 262144).
- The normalizer's space -> `▁` becomes "read a literal `▁` in the input as a space" (HF cannot tell them apart either:
  `"▁▁x"` encodes like `"  x"`).
- Initial symbols are the characters' rows; a character without a row becomes its bytes' `<0xHH>` rows (HF
  `merge_word`), then the ordinary rank-ordered merge loop.
- Only invalid byte-fallback runs decode differently: HF's ByteFallback decoder gives one U+FFFD per byte, a
  from_utf8_lossy pass one per maximal invalid subpart (never seen on valid text).

Multi-turn chat, same host (transformers 5.20.2), on an 81-message conversation of ~65k characters / ~19k tokens:

| model | full re-encode | per token | jinja2 render |
|---|---|---|---|
| Llama 3 | 16.7 ms | 0.89 µs | |
| Qwen3.5 | 17.1 ms | 0.89 µs | 0.86 ms |
| gpt-oss | 17.3 ms | 0.92 µs | 0.26 ms |
| GLM-4 | 15.5 ms | 0.84 µs | |
| Gemma 4 | 14.0 ms | 0.68 µs | **10.0 ms** |

Gemma's template runs a `strip_thinking` string-splitting macro on every message.

Cross-check from fastokens v1: HF needs 149-165 ms for 100k tokens on a Grace CPU. That is the same ~1.5 µs/token as the
1 MB numbers here.

So a 40-token chat prompt costs ~15 µs, which is irrelevant. But a 20-30k-token conversation re-encoded every turn costs
15-45 ms on Mac (more on iPhone), plus 10 ms of Gemma re-render. With prefix KV reuse, the prefill of a 50-token new turn
on a 1-3B model is of the same order. Tokenization and templating can become the TTFT bottleneck of warm multi-turn chat.

TokTier measured the same effect in serving: tokenization grows from ~10 % to 64 % of TTFT as the prompt-cache hit rate
approaches 0.99. fastokens: up to -40 % TTFT on gpt-oss-120b at ~90 % KV hit rate.

The fix is the segment cache plus caching each rendered message, not SIMD. Load time (0.2-0.5 s from JSON) matters for
CLI startup and iPhone: use the mmapped binary artifact.

**The bar moved (Llama 3 port research, 2026-11-29, measured on the M2 Max through each library's Python API, one
thread, Llama 3 vocabulary; ids identical to HF 0.23.3).** HF `tokenizers` 1.0 (rc5, 2026-11-20) is a rewrite, and two
other libraries reached the same level:

| engine | 8000-token prompt, repeated text | 8000-token prompt, first call | 1 MB English |
|---|---|---|---|
| HF 0.23.3 | 5,791 µs | 6,508 µs | 3.6 MB/s |
| HF 1.0rc5 | 138 µs | 373 µs | 151 MB/s |
| gigatoken | 138 µs | 306 µs | 144 MB/s |
| fastokens | 124 µs | 370 µs | 281 MB/s |
| tiktoken (`encode_ordinary`) | 1,115 µs | 1,272 µs | 22 MB/s |

A ~10-token prompt: 0.6-1.0 µs on the new engines, 2.3 µs on tiktoken (`encode(..., allowed_special="all")` adds
~25 µs per call: benchmark `encode_ordinary`). Python list building is included, so native costs are lower: compare
with native harnesses. Where the time goes on real text (lokinfer's docs + C++ sources): ~92 % of Llama 3 pre-tokens
are already one whole vocabulary row (a pre-token averages 3.6 bytes / 1.10 tokens; 99.7-99.9 % are <= 16 bytes), so
encode is mostly "split, then one hash lookup per piece"; merges run for ~8 % of pieces. **Correction:** the
"1,024 most common pieces cover 94-98 %" claim below measured 78-86 % here: the vocabulary itself is the cache to
build. Verified: for Llama 3, "whole piece first, else merge the lowest pair (leftmost on ties) with priority = the
merged token's id" matches HF exactly (0 mismatching pieces over 20,000 random vocab-row concatenations + the corpus),
so the 280k merge list is not needed at runtime. Targets for a native lokinfer encoder on the M2 Max: an 8000-token
prompt <= 60 µs (repeated) / <= 150 µs (first call), a 10-token prompt <= 0.3 µs, decoding 8000 ids <= 10 µs.
Other engine facts: Meta's own `tokenizer.py` cuts input at 400k characters and at 25k-character runs and treats
special-token strings as text by default; swift-transformers (mlx-swift-lm's tokenizer on iPhone) honors
`ignore_merges` only since 1.4.0 (2026-11-02): pin >= 1.4.0 in iPhone baselines; mlx-lm's streaming detokenizer emits a
zero byte as "Ā" and rebuilds a table per token; llama.cpp's Llama 3 splitter misses the long-s case folding and invalid
UTF-8 input can crash `llama_tokenize` (#29713): lokinfer validates UTF-8 at the API boundary (lossy repair, like HF's
Python strings, which cannot hold invalid UTF-8); ExecuTorch's C++ tokenizer needs PCRE2 for the Llama 3 regex and
merges quadratically.

Optimization order. Measure each step, and keep a differential test running.
1. Segment cache, mmapped artifact, and caching of the rendered per-message text.
2. O(n log n) merge: a heap with lazy invalidation over a doubly linked symbol list, or a backtracking encoder where the
   vocabulary allows it.
3. Piece memo.
4. Added-token prefilter.
5. ASCII lane.
6. Parallel encode of very long single segments, only if a benchmark shows prompts of >= 10 ms. Cut only at boundaries
   the scanner proves safe, e.g. after a newline run. fastokens splits the text into per-thread zones with 1 KB overlap
   and discards matches that start outside a thread's zone.

Decode is trivially fast with a flat table.

Benchmark protocol:
- **Corpora:** English prose, code, chat transcripts, CJK, Devanagari / combining marks, emoji, numbers,
  whitespace-heavy text.
- **Sizes:** 50 B, 4 KB, 100 KB, 1 MB, plus the 81-message conversation above.
- **Report:** MB/s and µs per call (median of >= 30 runs after a time-based warm-up), load time, RSS.
- **Competitors on the same host:**
  - HF `tokenizers` (Rust via Python; subtract the call overhead by timing large inputs);
  - tiktoken, for o200k / cl100k-compatible models;
  - llama.cpp `llama_tokenize`, via `llama-tokenize` or a small C++ harness on the GGUF;
  - mlx-lm (it uses HF);
  - swift-transformers on iPhone.

### Tests (oracles, corpora, edge cases)

The oracle is HF `tokenizers` + `transformers` in the repo `.venv`, loading the pinned revision. Versions verified here:
`tokenizers` 0.23.3, `transformers` 5.20.2. Pin `transformers`, because the tokenizer class it picks can change ids:
- It was reported that some versions rebuild the Qwen3.5 pre-tokenizer from the declared `Qwen2Tokenizer` class, giving
  `\p{L}+` instead of the shipped `[\p{L}\p{M}]+`.
- In 5.20.2 the class resolves to `Qwen3_5Tokenizer` and matches `tokenizer.json` (verified on Devanagari).
- In 5.20.2, Qwen3-VL resolves to `Qwen2Tokenizer` and Llama / gpt-oss / GLM to `TokenizersBackend`.

Generate goldens offline into the repo (ids + text), and run the C++ tests without Python.

1. **Unit.** Byte-map round-trip; the UTF-8 decoder on invalid input; the scanner arms one by one: `"  hello"`,
   `"\n\n  x"`, `"a  \n"`, `"don't"`, `"DON'T"`, `"'ſ"`, `"12345"` (-> `123|45` vs `1|2|3|4|5`), `"CamelCase"` (o200k),
   `"a/b\n"`.
2. **Per-code-point sweep.** Every scalar value U+0000..U+10FFFF (minus surrogates), alone and between ASCII letters:
   - through the scanner vs the oracle's `pre_tokenizer.pre_tokenize_str`;
   - through the normalizer vs the oracle's `normalizer.normalize_str`, including every composing pair `unicodedata`
     knows. Must-have vectors: U+11935 U+11930, U+113C2 U+113C2, U+1611E U+1611E, U+16D67 U+16D67 (all left unchanged
     by the oracle), and Grantha U+11347 U+1133E -> U+1134B;
   - through the full encode vs HF.
3. **Vocabulary sweep.**
   - Decode every id.
   - Encode the decoded text of every row. This catches `ignore_merges`, byte fallback and unreachable rows, including
     Gemma's pruned glitch rows: `"CYCLONEDB"` -> `[137183, 183870]` on the post-fix E2B file.
   - Random concatenations of vocabulary rows. llama.cpp's `tests/test-tokenizer-random.py` has the generators
     `vocab_words`, `random_vocab_words`, `added_lr_strip` and `random_added_tokens`.
4. **Added tokens in context.** Each special and non-special token with every whitespace / letter neighbour. Overlapping
   prefixes (`<|im_start|>` vs `<|im_end|>`). Partial strings (`<|im_end`). Config-only tokens (`<|audio_start|>` ->
   `[248070]`).
5. **Normalization.** Composed vs decomposed (`é` and `e` + U+0301 both -> `[933]` on Qwen3.5). Hangul jamo
   (U+1100 U+1161 -> U+AC00). Combining-mark order.
6. **Corpus.**
   - Multilingual Wikipedia samples, code, the repo's own docs.
   - Long whitespace runs past the longest whitespace row; 1 MB documents.
   - Catastrophic repetition with a time bound: `"a" * 100000`, `"\n" * 50000` (tiktoken's
     `test_catastrophically_repetitive`). The Incremental BPE paper shows tiktoken's throughput collapsing on repeated
     `a`.
7. **Decode.**
   - Random id streams including specials and padding ids, with skip on and off.
   - Streaming identity: the sum of the deltas plus the flush equals the one-shot decode, in parity mode.
   - No U+FFFD mid-stream unless the one-shot decode has it (vLLM's `tests/tokenizers_/test_detokenize.py`,
     `decode_streaming`).
   - The Gemma byte-concat equivalence (3,000 random sequences).
8. **Round-trip property.** `decode(encode(t)) == t` for text without special strings. It fails by design when the text
   contains them; verified on Llama 3 and Gemma 4 with a document that quotes control tokens.
9. **Segment-cache property.** The whole-prompt encode equals the concatenation of per-segment encodes, for every test
   conversation.
10. **Injection.** lokinfer chat-mode ids == HF `apply_chat_template(..., tokenize=True,
    sanitize_control_tokens=True)`, for messages that quote every control token.
11. **iPhone.** Run the golden tests on device, with the same binary artifact.

### Pitfalls (symptom -> cause)

- Output fine in English, odd in Hindi / Vietnamese -> the Qwen2 regex used for Qwen3.5 (`\p{M}`), or platform NFC
  tables (CoreFoundation composes Unicode 13+ pairs that the reference leaves alone).
- Slightly worse quality on everything, no error -> a double BOS (template BOS + post-processor BOS), or a missing BOS
  in raw mode for Gemma.
- Rare words split differently from the reference -> `ignore_merges` not implemented (588 Llama 3 / 893 GLM rows).
- `<|audio_start|>` (or another config-only token) encodes as 6 tokens -> added tokens read from `tokenizer.json` only.
- Gemma ids differ on rare words between "the same" model in two places -> different HF revisions (the 2026-11-03
  glitch-token merge pruning on E2B).
- Generation never stops -> the stop set came from `config.json` only (small Qwen3.5: 248044 only, while the model
  emits 248046).
- Text loses the user's literal `<|im_end|>`, or the conversation gets truncated -> special-token injection. Note that
  `add_special_tokens=False` does not prevent it.
- Reasoning text leaks into the answer, or `analysis...final` garbage appears -> channels parsed on a skip-special
  decode.
- A stack overflow, or a multi-second encode on long whitespace or long lines -> `std::regex`, or the O(n^2) merge on a
  whole-segment Gemma word.
- Streaming shows `�` and then the right character -> no UTF-8 hold-back.
- Text (not ids) differs from an older reference by spaces before punctuation -> `clean_up_tokenization_spaces` applied
  by transformers 4.x for Llama 3.

### Sources

- HF `tokenizers` pipeline and components: https://huggingface.co/docs/tokenizers/pipeline. Decoders / `DecodeStream`:
  https://huggingface.co/docs/tokenizers/v0.23.2/api/decoders (DecodeStream added in v0.21.0).
- HF transformers 5.20.2 source:
  - `utils/chat_template_utils.py`: `mark_control_tokens`, `encode_marked_chat`, `_get_template_literal_text`;
  - `tokenization_utils_base.py`: `sanitize_control_tokens`, `_get_control_tokens`, `chat_control_tokens`.
- llama.cpp (https://github.com/ggml-org/llama.cpp):
  - `src/unicode.cpp`: custom splitters, including `_qwen35`, and the collapsed-category regex fallback (PR #6920);
  - `src/llama-vocab.cpp`: `LLAMA_VOCAB_PRE_TYPE_*`, `ignore_merges`, and Gemma 4 PRs #21343 and #21500;
  - `common/jinja/README.md`: input marking (PR #18462);
  - tests: `tests/test-tokenizer-0.cpp` and `tests/test-tokenizer-random.py`.
- mlx-lm `mlx_lm/tokenizer_utils.py` (Naive / SPM / BPE streaming detokenizers, `_maybe_trim_space`,
  `_infer_thinking`): https://github.com/ml-explore/mlx-lm
- vLLM `vllm/v1/engine/detokenizer.py` (`FastIncrementalDetokenizer`, DecodeStream seeding, `INVALID_PREFIX_ERR_MSG`):
  https://github.com/vllm-project/vllm
- tiktoken: https://github.com/openai/tiktoken. rust-gems bpe: https://github.com/github/rust-gems
- fastokens: https://www.crusoe.ai/resources/blog/reducing-ttft-by-cpumaxxing-tokenization and
  https://www.crusoe.ai/resources/blog/fastokens-v2-accelerating-inference-and-training-time
- TokTier, arXiv:2607.29678 (tokenization share of TTFT, exact incremental re-tokenization). Incremental BPE
  Tokenization, arXiv:2605.30813 (ICML 2026; Appendix H and J for the tiktoken / HF / rust-gems numbers).
- Llama 3 tokenizer (128K, tiktoken-based): arXiv:2407.21783 §3.
- swift-transformers / swift-jinja: https://huggingface.co/blog/swift-transformers and
  https://github.com/huggingface/swift-jinja. tokenizers-cpp: https://github.com/mlc-ai/tokenizers-cpp
- Gemma 4 glitch-token fix: https://huggingface.co/google/gemma-4-E2B-it/discussions/51. Commit histories:
  https://huggingface.co/google/gemma-4-E2B-it/commits/main and https://huggingface.co/google/gemma-4-31B-it/commits/main
- Model files: https://huggingface.co/{meta-llama/Llama-3.2-1B-Instruct, meta-llama/Llama-3.1-8B-Instruct,
  Qwen/Qwen3.5-9B, Qwen/Qwen3-VL-8B-Instruct, openai/gpt-oss-20b, zai-org/GLM-4-9B-0414, zai-org/GLM-Z1-9B-0414,
  google/gemma-4-E2B-it, google/gemma-4-31B-it}. Parsed and encoded 2026-11-29 with tokenizers 0.23.3 / transformers
  5.20.2.

## The model forward pass

Tools and docs for making it fast (start at "Profiling and optimization: tools and docs to use FIRST" at the top of
this doc): kernel vs MLX `bench/external/ab_gpu_time.py` (GPU time, CHAIN for short calls), why a kernel is slow
`prof-lokinfer counters` / `lines` / `metal regs` / `peaks`, the per-kernel table of a forward pass `prof-lokinfer run`
/ `compare`, forward-pass A/B `bench/models/bench_<model>.py` + `scripts/mac_wait_cool.py`, settings
`prof-lokinfer autotune` (`docs/autotuning.md`); kernel designs `docs/kernels/gemm.md` / `attention.md` /
`reductions.md` / `elementwise.md` / `convolution.md`, history `docs/optimization-diaries/kernel-*.md` and the model
diaries, scorecards `docs/impl-notes/*-l1-scorecard.md`, GB-size models `docs/big-models.md`.

The forward pass is already ported and tuned per model (how-to-port-model). This section covers only what changes once
the forward runs inside a chat pipeline: memory peaks, the rows that actually need logits, prefill on top of an existing
cache, host gaps between steps, and budgeting from measured memory.

### Starting point in lokinfer (read `models/llama3/model.py` before changing anything)

Checked against the code on 2026-11-29:

- `build_generate(sd, size, device, variant, options, token_io)` compiles
  `fn(ids i64[T], pos i64[1], kv f16[layers, 2, P, Hkv·hd]) -> logits f32[1, V]`, with `T` and `P` symbolic
  (`lk.Sym`). The docstring caps T at 2048 new tokens per call.
- KV is one caller-owned buffer, written in place (`lk.MutableType`). `cache_view(kv, layer, 0|1)` is a view
  `[P, Hkv·hd]` at offset `(2·layer + which)·P·W`: per layer, the K plane then the V plane, token-major.
  `kv_cache(size, capacity)` allocates it with `lk.zeros` (every page touched).
- `greedy()` / `greedy_dec()` prefill in chunks of `PREFILL_CHUNK = 2048` (passing `pos = s`), then decode one token per
  call and read it back to the host every step (`.numpy()`): the reference loops are fully synchronous. Pipelining
  is a pipeline feature to build, not something the model scripts do.
- `token_io=True` builds the decode graph (T = 1) whose input token is read on the GPU and whose output is the
  certified-head argmax token, also on the GPU.
- `tail_row()` trims the last layer's attention output and residual to the last row, so only one row goes through the
  last MLP, the final norm and the LM head.
- Decode attention does RoPE and the KV write in its prologue (`attention_rope_kv_opt_f16_gpu`, kernels
  `lk_f16o_attn_decode_rkv_hd128_g{1..4}`; Qwen3-ASR's QK-norm variant `lk_f16o_attn_decode_qkr`). Decode kernels exist
  for **head_dim 64 and 128 only** (`lk_f16o_attn_decode_hd{64,128}_g{1..4}`); Gemma 4 (256 / 512) and Qwen3.5 (256)
  need new ones.

**Found during the Llama 3 port (2026-11-29; code read, to be measured):**
- The f16 Llama graph's decode layer (`layer_opt`) still runs `rope_kv_opt` + `attention_gqa_opt` as two ops; the
  fused RoPE + KV-write decode attention (`attention_rope_kv_opt`) is used only by the quantized graphs, and its kernel
  exists for head_dim 128 only. Switching is bit-identical (it was -2.5 % decode on the 8B 4-bit); the 1B (hd 64)
  needs an hd64 variant. Check every model's graph for this before E2E work: forward-pass ports can leave the fused
  path on some variants only.
- `greedy()` runs the LM head and copies logits back on every prefill chunk, not just the last one. A pipeline must
  run non-final chunks without the head (mlx-lm never evaluates their logits: its graph is lazy).
- `kv_cache()` zero-fills the whole cache (`lk.zeros`): every page touched at allocation. Kernels read only `pos + T`
  keys, so allocate without filling (NaN-poisoned in a test build, per the KV section).
- Decode reads only `pos + 1` keys, so a large preallocated cache costs no time. Apple's Core ML Llama 3.1 8B article
  shows the opposite design: its SDPA reads the whole preallocated cache with a mask, and f16 decode drops from 17.9
  to 12.3 tok/s as the *allocated* context grows from 128 to 8192 (M1 Max). Keep "cost follows the live length" in
  every new path (extend kernel, replay mode).

**Prefill GEMMs at 17-1535 rows on an M2 Max (research pass, 2026-11-29; report gemm_mid_m.md, to measure):**
lokinfer runs steel 32x32x32 tiles for every shape there, with weight (N) tiles fastest and no swizzle; llama.cpp's M1/M2
`kernel_mul_mm` uses 64x32x32 tiles with half fragments and walks *token* (M) tiles fastest; MLX uses 64x64x16 tiles.
For weights larger than the ~48 MB system cache (the 8B's gate|up 235 MB, down 117 MB), N-fastest order re-reads the
weights from DRAM once per M-tile row resident on the GPU (~4x at 128 rows, ~16x at 512), and prefill on the Max is
power-limited (29 W, 1119 MHz measured), so DRAM energy costs clock. Levers to try, in order: M-fastest order behind a
setting; per-op tiles; a one-loop SwiGLU on interleaved gate / up rows. Clean numbers before any of it: prefill 128
202.6 ms (llama.cpp 221.9, Core AI 234, MLX 242.0), 512 777.9 ms (MLX 857.3, llama.cpp 929.0). **Lesson: a single
row recorded while another job loads the Mac (here the phone benches' Mac side) can invert a ranking by 50 %:
compute-bound cases are the most sensitive, decode the least.**

**Long-prompt prefill attention on the iPhone (research pass, 2026-11-29; docs/impl-notes/
llama3-iphone-prefill-attention-research.md):** do the arithmetic before believing a profile share. Causal attention
over an 8k prompt is a fixed 4.4 TFLOP however the prompt is chunked; TTFT minus 4 x the pos-0 chunk's time gives the
deeper chunks' extra attention, ~7.7 TF/s, close to the GEMMs (9-9.4): attention was ~28 % of TTFT, not the 37 % a
mixed-run estimate said, so the whole kernel is worth ~100 ms at most. Compare kernel *structure* against MLX's and
llama.cpp's tensor-op attention before writing anything: ours already matched or beat MLX's (per-simdgroup causal
limit, longest-first blocks, no threadgroup memory), and splitting the keys, larger tiles or fp16 softmax were ruled
out without a build. What was left were cheap inner-loop items, each behind one bitmask setting so one deploy A/Bs
them all: per-block pointer advance (bit-identical), FA4 / llama.cpp lazy rescale (threshold 8 in the log2 domain; P
<= 2^8 keeps its half rounding relative, so the error bound holds), the scale folded into the max subtraction.
**Know the roofline before tuning prefill (2026-11-29):** the GPU neural accelerators (A19 / M5 family) measure
~1.5 TF/s of FP16 matrix throughput per GPU core (~1024 FLOPS / cycle / core; Zakharko's Metal benchmark of the 5-core
A19: ~7.5 TF/s; a MacRumors deep-learning thread reports the same per core). A 6-core phone GPU peaks near ~9 TF/s, so
the 1B's tensor-op prefill GEMMs at 9-9.4 TF/s are at the roof: iPhone TTFT work goes to attention (~7.7 TF/s) and
non-GEMM overheads, not GEMM tiling. Sources: https://tzakharko.github.io/apple-neural-accelerators-benchmark,
https://forums.macrumors.com/threads/apple-silicon-deep-learning-performance.2319673/page-14

### Chunked prefill: for memory, not speed

Tools and docs (start at "Profiling and optimization: tools and docs to use FIRST" at the top of this doc): memory `bench/models/measure_memory.py` / `measure_qwen3asr_memory.py`, `docs/big-models.md`
(GB-size models: transport, device-resident state); chunk-size effects on time: `prof-lokinfer run` per chunk shape,
`prof-lokinfer autotune --sweep` -> a per-shape rule (`docs/autotuning.md`).


- **Why chunk.** One pass over N prompt tokens allocates activations proportional to N: QKV, gate/up (N × ffn), the
  attention scratch, and the logits rows if the head is not restricted. Chunking caps the activation peak at roughly
  `chunk × (largest per-row activation)`.
- **Single-user verdict.** Chunking does not lower TTFT: the first token depends causally on the whole prompt, and
  Sarathi-Serve's stall-free batching only helps *other* users' decode. Choose the largest chunk that fits the memory
  budget, not the smallest.
  - mlx-lm: `prefill_step_size = 2048` (512 in `speculative_generate_step`), `mx.clear_cache()` after each chunk; it
    prefills `remaining − 1` tokens and runs the last prompt token as the first decode step.
  - llama.cpp: `n_ubatch` (default 512) is the physical chunk.
- **Per-device chunk size** (config key `prefill.chunk`, see "E2E Pipeline Configurable"), picked by measurement:
  1. Run a max-length prefill at chunk sizes 256, 512, 1024, 2048, 4096.
  2. Record peak `phys_footprint` and TTFT for each (fresh process per point, warm-up first).
  3. Keep the smallest chunk whose TTFT is within ~2 % of the best.
  - On the iPhone, f32 logits at V = 128k-262k are 0.5-1 MB per row, so last-row-only (next subsection) matters more
    than the chunk size.
- **Chunk boundaries that a model forces:**
  - **Sliding-window layers.** A chunk of C tokens needs `W − 1 + C` ring slots (see "Sliding-window layers" in the KV
    section). The ring size and the chunk size are coupled, and for Gemma 4 12B / 26B / 31B the ring dominates memory
    (31B: 1.2 GiB of SWA ring at C = 512, 2.4 GiB at C = 2048). Derive the ring from the chunk, and on those models
    prefer a smaller chunk or the two-source attention described there.
  - **Recurrent layers** (Qwen3.5 Gated DeltaNet). The chunked-parallel form (WY / UT) has its own *internal* chunk
    width (typically 64): an algorithmic contract of the kernel, not a tuning knob. Only the state carried across
    prefill chunks is sequential.
    - A recurrent state can only be captured where a forward stops. To snapshot at a token boundary (the template's
      divergence point, `prompt_len − 1`), *end a prefill chunk exactly there*. vLLM's hybrid prefix caching
      (`--mamba-cache-mode align`, default for Qwen3.5 with prefix caching, still marked experimental) cuts chunks on
      block boundaries for the same reason; llama.cpp's server splits off the last `4 + n_ubatch` and last 4 prompt
      tokens so checkpoints land just before the prompt end (PR #20288).
  - **Conv state** (GDN short conv, kernel 4). Chunk 1 sees a zero-padded left edge; later chunks read the saved
    `kernel − 1` trailing inputs. *Test with prompt lengths that are not a multiple of the chunk.* Hybrid caches have
    hidden real regressions behind chunk-aligned-only test prompts.

### Only the rows you need go through the LM head (and sometimes the last layers)

- **What exists.** lokinfer computes logits for the last row only and `tail_row()` trims the last layer's MLP to one
  row (llama.cpp and mlx-lm do the same).
- **Make the row selection explicit:** one graph option `model.logit_rows`:
  - `last` (default; chat);
  - `all`, for perplexity / KL-divergence tests (llama.cpp `--kl-divergence`) and logprob comparison;
  - `last_k`, for a speculative verify of K + 1 rows.
  - Cost of `all` at V = 128k-262k: `rows × V × 4 B` plus a `rows × d × V` GEMM, i.e. 1-2 GB f32 and seconds of
    iPhone time on a 2048-token chunk. Never use `all` by accident in a benchmark.
- **KV-shared layers generalize the trick (Gemma 4 E2B / E4B).**
  - The last `num_kv_shared_layers` layers (20 of 35 in E2B, 18 of 42 in E4B; configs) own no K/V projections. They
    read the K/V of the last non-shared layer of the same type (transformers: that layer's `kv_sharing_mode` is
    "store", the shared ones "reuse").
  - Prompt rows' hidden states after the first shared layer feed nothing a later token can see, so for a prompt run
    layers `[0, L − n_shared)` on all T rows and `[L − n_shared, L)` on the rows that need logits only. That skips ~57 %
    of E2B's layer FLOPs on prompt rows.
  - **Verified in the reference:** transformers' `Gemma4TextModel._maybe_slice_kv_shared_inputs` slices the hidden
    states (and per-layer inputs, position embeddings, masks) to `logits_to_keep` rows at
    `first_kv_shared_layer_idx`, "which leads to much faster forward for large seq_len". Google's Gemma 3n material
    credits KV sharing with roughly 2× faster prefill. Test: last-row logits equal the untrimmed graph's.
  - General rule: **after the last KV-producing layer, carry only the rows whose outputs are consumed** (logits, MTP /
    drafter hidden states).

### Multi-token prefill on an existing cache ("extend")

- **Shape.** Every turn after the first, and every speculative verify, is a forward with `q_len = T > 1` on top of a
  cache holding `pos` tokens: `k_len = pos + T`. Kernels written for `q_len == k_len` (prefill) or `q_len == 1`
  (decode) cover it only by accident. SGLang wrote a dedicated "extend" kernel; llama.cpp's Metal backend routes
  attention with fewer than 20 query rows (and head size a multiple of 32) to its vector kernel and larger T to the
  tiled one (`ggml_metal_op_flash_attn_ext_use_vec`); MLX uses its vector kernel for `qL ≤ 8`.
- **Invariants:**
  - **RoPE position of new row i** is `pos + i` (absolute), for both Q and the K written to the cache.
  - **Rotate once.** K is stored *post-RoPE*, so cached K is never rotated again. Double rotation, or restarting
    positions at 0 after a prefix hit, gives fluent text and collapsed recall past the seam, with no crash.
  - **Causal mask with offset.** Key j is visible to new row i iff `j ≤ pos + i`.
    - With a sliding window W (W keys including the query itself; HF and gpt-oss convention) the condition is
      `pos + i − W < j ≤ pos + i`. gpt-oss's reference masks `q − k ≥ W` (`tril(..., diagonal=-sliding_window)`);
      HF Gemma keeps `kv_idx > q_idx − sliding_window`: the same rule. Re-check every new model against its own mask.
  - **Learned sinks (gpt-oss)**: a per-head logit column with zero value. It enters the softmax denominator only,
    costs no KV, and must survive every fast path. Under split-K seed it into exactly one split (or into the combine);
    seeding it in every split counts it `n_splits` times.
  - **Gemma 4** uses `scaling = 1.0` (no `1/√d`; the QK norms absorb it). An extend kernel that "helpfully" applies
    the scale silently breaks the model.
  - **Gemma 4 k_eq_v layers** (12B / 26B-A4B / 31B global layers): there is no `v_proj`; V = `v_norm(k_proj(x))`
    (scale-free RMSNorm, no RoPE) and K = `RoPE(k_norm(k_proj(x)))`, both from the same raw projection.
  - **M-RoPE (Qwen3-VL `mrope_section [24,20,20]`, theta 5e6; Qwen3.5 `[11,11,10]`, theta 1e7, partial rotary
    0.25)**. Text-only positions are equal on all three axes, so the rotation equals 1-D RoPE at position p whatever
    the section interleaving (same angle `p·inv_freq[i]` per frequency). Once images exist, positions stop being token
    indices: store the scalar "next position" (it can exceed the token count) and never derive it from `kv_len`.
- **Tests:**
  - **Cold vs split prefill.** Prefill A+B in one pass versus prefill A then extend B: logits match to fp tolerance,
    argmax identical except at logged near-ties.
  - Repeat across a chunk boundary, a window boundary (`pos` crossing W), a recurrent chunk boundary (not a multiple
    of 64), and for T = 1..8.
- **Found in the Llama 3 port (2026-11-29, measured):** microbench the attention op alone at extend shapes (T in
  {2 .. 128} on caches of 1k / 4k / 8k keys) before any E2E work: it costs minutes and finds what the scenario table
  hides. lokinfer's prefill flash kernel had no key split, so at T <= 64 its grid (query blocks x heads = 32
  threadgroups) walked the whole cache serially: 8B, pos 8000, T = 2..32 all took ~1.85 ms per layer (33 MB of K / V at
  ~18 GB/s, 15x off bandwidth), 5-10x a decode step. Two fixes, each behind a setting with alternating-arm benches:
  - **T rows of the key-split decode kernel** (grid z = row, row r is a decode at pos + r; the combine gets a row
    dimension): -58..-84 % at T <= 8 on deep caches, but every row re-reads K / V, so it loses from T ~ 16 (+40 % at
    T = 32). MLX's sdpa_vector_2pass has the same shape (one simdgroup per row and head, qL <= 8).
  - **A key split in the flash kernel itself** (grid z = split, partial (m, l, O) per row, the same combine): rows keep
    sharing K / V tiles, -40..-52 % at T = 8..32 on 4k-8k caches, -20..-28 % at T = 48-64; it loses on short caches
    (too few splits), so gate it on keys >= 32 T + 1024.
  - In-model (1B, warm turn after 4000 cached tokens): TTFT -33 / -19 / -31 / -22 / -12 % at T = 4 / 8 / 16 / 32 / 48.
  - Size the split partials scratch for T x splits, not for decode only; a graph compiled with the old size must fall
    back to the unsplit path, not fail (exported folders outlive a kernel change).

### Host gaps between steps

The mechanics (launch step N+1 before reading token N, the wasted step at EOS, stop strings) are specified in "The
Generation Loop" (§6). What the forward pass must provide, and what is specific to model state:

- **The gap.** Batch-1 decode on Apple GPUs is weight-bandwidth-bound, so GPU idle time between tokens is pure loss.
  lokinfer already has the token-io graph (token stays on the GPU), `gpu.inflight` = 2 command buffers and early
  commit (`kEarlyCommit = 2`: the first kernels of a call are committed while the CPU encodes the rest).
- **Pipelining rule.** Encode and commit step N+1 with its token input bound to step N's output buffer *before*
  reading step N's token on the host; `pos` needs no readback (it is `pos + 1`). Read tokens from a shared buffer
  after the earlier command buffer completes (completion handler or shared event). This is mlx-lm's `async_eval`
  loop and serving engines' overlap scheduling. Config key: `decode.pipeline_depth`.
- **What the wasted step does to model state:**
  - **Attention KV:** harmless as long as the committed length is not advanced; the row is overwritten later.
  - **Recurrent state** (Qwen3.5) has advanced irreversibly. Normally the next turn's template starts with exactly that
    token (the end-of-turn token closes the assistant message), so the state is still right. When it is not (stop
    string, `max_tokens`, cancellation, thinking-stripped history), restore the latest snapshot at or below the new
    LCP. Track "tokens consumed by the state" separately from "tokens committed" so this is a lookup, not a guess.
- **Graph capture and pipelining are substitutes.** Measure host time per step first (Metal System Trace, or
  prof-lokinfer's runtime-overhead case). If the gap between command buffers is < 2 % of TPOT, do nothing.
- **Idle-time prefill (optional).** After a reply ends, the next turn's fixed prefix is often known (Llama 3:
  `<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n`). Prefilling it while the user types takes ~5-10 tokens off
  the next TTFT. If the next message has a different role, truncate (free for KV; restore a snapshot for recurrent
  state). Off in benchmarks (or applied to every engine).

- **Early commit vs long decode steps (Gemma 4 31B, 2026-12-15; Llama 3 8B, 2026-11-15).** The default early commit
  (2 kernels, then segments growing x4) helps ~10 ms steps; on a 40-80 ms step the CPU finishes encoding long before
  the GPU, and the GPU waits between the step's command buffers. Gemma 4 decode: 484 kernels, GPU span 57.8 ms in a
  74 ms call; `gpu.early_commit 0` (+ `gpu.work_budget_gflop 1000` so long prefills still split under the watchdog):
  67-70 -> 54.0 ms. Profile first (kernel sum vs GPU span vs call time); set it in the model's runtime_options.json.
- **Fold the next RMSNorm into the post-norm / residual kernel (Gemma 4, 2026-12-15).** A pre-norm block's input
  norm folded into the decode GEMV makes every 4-row threadgroup re-read x and gamma (as many bytes as its weights:
  the q-proj GEMV lost to MLX at 1.046). The kernel that writes the residual row already holds it whole: let it also
  write `y = half(h * r' * g_next)` (the reference's rounding, bit-exact with the separate norm); the projections
  become plain GEMVs (decode 79.9 -> 74.2 ms). The last layer's kernel writes the final norm for the LM head.
- **Row kernels at batch 1 are latency, not bandwidth.** One 256-thread threadgroup walking a 5376-wide row with
  scalar strided loads takes ~30 us per row (21 dependent steps per pass); 1024 threads with half4 chunks kept in
  registers across the passes (MLX rms_norm's single-pass form) remove the steps. Same for per-head kernels: spread
  the heads over threadgroups (grid rows x head groups), not 8 deep in one threadgroup.

### Command-buffer reuse / replay on Metal

- **lokinfer's measurement** (docs/runtime.md, 2026-11-02): `gpu.replay` (ICB record / replay) loses: MobileNetV2 N=1
  +3 % on the Mac, +4 % on the iPhone. The GPU runs an ICB's dependent chain slower (≈2.6 vs 2.05 µs per dependent
  dispatch; ≈5.5 % on the whole call), while the CPU encoding it saves is already overlapped with the GPU.
  - This inverts the CUDA-graph story. **Default: direct encoding plus pipelining; replay stays opt-in** for CPU-bound
    cases (tiny graphs, energy).
- **If replay is ever enabled for a decode graph, it must be position-independent:**
  - **No host-side reads of input values.** Qwen3-ASR's replay divergence at token 2 came from the attention's host
    code sizing splits from `pos`; the fix is `f16.attn_decode_pos_free = 1` (split count from the capacity P, split
    span computed on the GPU from `pos`). `gpu.replay = 2` (private-copy mode) still diverges: open bug.
  - **Stable buffer addresses** (same KV buffer, same token buffer; re-binding is allowed but costs time).
  - Growing the KV capacity changes `P`, so it re-records: grow rarely.
  - Launch the upper-bound grid and early-return extra threadgroups, so one recorded graph stays valid up to its baked
    maximum context. A graph replayed *past* that maximum attends over a truncated window, silently.

### Measured-memory budgeting

- **The iPhone memory limit is 6.1 GB** (iPhone 18 Pro Max, 12 GB RAM): what `os_proc_available_memory()` reports to
  LokiHost with the increased-memory-limit entitlement. Budget 5.6 GB (0.5 GB margin) for weights + KV + activations +
  runtime. Mac (M2 Max, 32 GB): `recommendedMaxWorkingSetSize` = 26.8 GB.
- **Budget from measurement, not formulas.** On unified memory the failure is swap (Mac) or jetsam (iPhone), not an
  exception. A PyTorch/MPS demo (secondary source) measured peak RSS at 2.9× its allocator's weight ledger.
- **What counts, measured in lokinfer** (docs/runtime.md "Memory footprint", "Memory pressure"; worklog 2026-11-07):
  - Clean mmapped weight pages are **not** in `phys_footprint` (the `.lkm` weights are wrapped without copies), and the
    GPU queue's own residency set keeps them resident during GPU work without charging the footprint (iPhone GPU
    decode under a 3.5 GB balloon: 0 page-ins).
  - `mlock`, or an explicitly requested residency set (`requestResidency`), **does** charge the footprint on iOS
    (Qwen3-ASR: +3.2 GB). On iOS there is no free pin.
  - Activations, KV and recurrent state are anonymous memory: they count once touched. *Whether never-touched pages
    of a `newBufferWithLength` buffer count is unverified*; measure (recipe in the KV section, "Metal specifics").
- **Procedure at load time, per device:**
  1. Load the weights (mmapped).
  2. Warm up, including one max-size prefill chunk, so kernels, scratch and activation pools reach their high-water
     mark.
  3. Read `task_info(TASK_VM_INFO).phys_footprint` (what jetsam enforces) and its peak
     (`ledger_phys_footprint_peak`).
  4. iOS: `os_proc_available_memory()`. macOS: `MTLDevice.recommendedMaxWorkingSetSize` (26.8 GB on the M2 Max 32 GB)
     minus `currentAllocatedSize`. Every lokinfer allocation sits in one residency set the GPU must wire; past the OS
     wire limit `newBuffer` still succeeds but **the GPU reads zeros, with no error** (lokinfer bug X1; guarded by
     `gpuWorkingSetCheck`, overridable with `LOKINFER_GPU_WORKING_SET_LIMIT_MB`). KV allocation must go through that
     check.
  5. `kv_budget = available − safety_margin − snapshot_reserve − ring_and_state_fixed`, then
     `max_context = min(model_max, kv_budget / full_kv_bytes_per_token)`. SWA rings and recurrent state are fixed per
     sequence (KV section tables). Margin: 0.5 GiB on the iPhone (same value as the config validator in "E2E Pipeline
     Configurable"), ≥ 1 GiB on the Mac; tune.
  6. Print the budget in `--dump-stats`: weights (mapped / resident), activation peak, KV allocated / used, rings,
     recurrent state, snapshots.
- **Pitfalls:**
  - **Zero-filling a large KV buffer** (`lk.zeros` today) makes every page resident and counted. If untouched pages
    turn out not to count, "reserve the maximum, touch only what is used" gives growth for free. The catch is NaN:
    never read slots ≥ `kv_len`; masking by multiplying a probability of 0 with uninitialized V gives `0 × NaN = NaN`
    (vLLM issue #641).
  - **`MTLDevice.maxBufferLength`** bounds one allocation: 20.1 GB on the M2 Max (measured, research-metal-runtime.md);
    Apple documents only a 256 MB floor, so query the iPhone at runtime. One `[layers, 2, P, W]` buffer can exceed it
    at long contexts; split per layer group if so.
  - **Never hold the weights twice** (a second process, framework copies, stale arrays): the main cause of thrash.

**Sources (forward pass):**
- mlx-lm `generate.py` (`prefill_step_size`, `async_eval`, `remaining − 1`): https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/generate.py
- llama.cpp server (prompt-end checkpoint split, PR #20288): tools/server/server-context.cpp; Metal vec-kernel rule: ggml/src/ggml-metal/ggml-metal-ops.cpp (release b12125)
- Sarathi-Serve, chunked prefill: arXiv:2403.02310
- SGLang (extend kernel): arXiv:2312.07104
- vLLM NaN-in-unwritten-V: https://github.com/vllm-project/vllm/issues/641 ; hybrid `align` mode: https://github.com/vllm-project/vllm/issues/40696
- gpt-oss reference attention (sinks, window mask): https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/model.py
- transformers Gemma 4 (`scaling = 1.0`, k_eq_v, `_maybe_slice_kv_shared_inputs`): https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma4/modeling_gemma4.py
- Gemma 3n KV sharing: https://developers.googleblog.com/en/introducing-gemma-3n-developer-guide/
- Model configs: https://huggingface.co/google/gemma-4-E2B-it/raw/main/config.json (and E4B / 12B / 26B-A4B / 31B), https://huggingface.co/Qwen/Qwen3.5-4B/raw/main/config.json
- Apple: `maxBufferLength` (≥ 256 MB): https://developer.apple.com/documentation/metal/mtldevice/maxbufferlength
- lokinfer: docs/runtime.md (replay, memory footprint, memory pressure), docs/kernels/attention.md, docs/impl-notes/research-metal-runtime.md, src/runtime/gpu.cpp (`gpuWorkingSetCheck`)

## The KV Cache

### Ground rules for a single-user Apple GPU

1. **Bytes per token** are fixed by the architecture:
   `kv_bytes/token = Σ over KV-owning full-attention layers of 2 × n_kv × head_dim × dtype_bytes`.
   On top come per-sequence fixed costs: SWA rings (`R × swa_bytes/token`), recurrent state, conv state.
2. **Decode cost.** Each decode step reads all live KV once:
   `TPOT ≈ intercept (weight read) + slope × context`, `slope ≈ kv_bytes/token ÷ achieved bandwidth`.
   - vLLM's fit for Llama-3.1-8B on one H100 at concurrency 1: slope 4.37e-5 ms per context token, intercept
     6.44 ms; FP8 KV cuts the slope to 2.37e-5 (54 %) while the intercept rises slightly (6.58 ms), so FP8 only pays
     past ~7k tokens there.
   - KV quantization attacks the slope; weight quantization attacks the intercept. Independent levers.
3. **Single-user verdict on serving machinery.** Paging, radix trees, eviction and cross-request sharing solve
   fragmentation and multi-tenancy, which one conversation does not have. The PagedAttention paper's own ablation
   (§7.1) measured its kernel 20-26 % slower than a contiguous one. What transfers: multi-turn prefix reuse, per
   layer-type allocation, snapshots for non-rewindable state, split-K decode, in-kernel KV write.

### Per-model facts (computed from the HF config.json files, re-checked 2026-11-29)

f16 KV. "full KiB/tok" is per token of growth; "W-ring" is the SWA cost at exactly W slots (the snapshot size);
the real ring is larger (next table).

| Model | KV-owning layers (full / SWA or GDN) | n_kv × hd (full; SWA) | Window | full KiB/tok | Fixed per sequence |
|---|---|---|---|---|---|
| Llama-3.2-1B | 16 / 0 | 8 × 64 | – | 32 | – |
| Llama-3.2-3B | 28 / 0 | 8 × 128 | – | 112 | – |
| Llama-3.1-8B | 32 / 0 | 8 × 128 | – | 128 | – |
| gpt-oss-20b | 12 / 12 (alternating, SWA first) | 8 × 64 | 128 | 24 | W-ring 3 MiB |
| Gemma 4 E2B | 3 / 12 (20 more layers KV-shared) | full 1 × 512; SWA 1 × 256 | 512 | 6 | W-ring 6 MiB |
| Gemma 4 E4B | 4 / 20 (18 KV-shared) | full 2 × 512; SWA 2 × 256 | 512 | 16 | W-ring 20 MiB |
| Gemma 4 12B | 8 / 40 | full 1 × 512 (k_eq_v); SWA 8 × 256 | 1024 | 16 | W-ring 320 MiB |
| Gemma 4 26B-A4B (MoE, 128 experts, top-8) | 5 / 25 | full 2 × 512 (k_eq_v); SWA 8 × 256 | 1024 | 20 | W-ring 200 MiB |
| Gemma 4 31B | 10 / 50 | full 4 × 512 (k_eq_v); SWA 16 × 256 | 1024 | 80 | W-ring 800 MiB |
| Qwen3.5-0.8B / 2B | 6 full / 18 GDN | 2 × 256 | – | 12 | GDN 18.6 MiB (18 state + 0.63 conv) |
| Qwen3.5-4B / 9B | 8 / 24 | 4 × 256 | – | 32 | GDN 49.1 MiB |
| Qwen3.5-27B | 16 / 48 | 4 × 256 | – | 64 | GDN 146.8 MiB |
| Qwen3.5-35B-A3B (MoE) | 10 / 30 | 2 × 256 | – | 20 | GDN 61.4 MiB |
| Qwen3-VL-2B / 4B / 8B | 28 / 36 / 36 | 8 × 128 | – | 112 / 144 / 144 | – |
| GLM-4-9B-0414 = GLM-Z1-9B-0414 | 40 | 2 × 128 | – | 40 | – |

Full-attention KV at a given context (GiB, f16):

| Model | 4k | 8k | 32k | 128k |
|---|---|---|---|---|
| Llama-3.2-1B | 0.12 | 0.25 | 1.0 | 4.0 |
| Llama-3.2-3B / Qwen3-VL-2B | 0.44 | 0.88 | 3.5 | 14 |
| Llama-3.1-8B | 0.5 | 1.0 | 4.0 | 16 |
| Qwen3-VL-4B / 8B | 0.56 | 1.12 | 4.5 | 18 |
| GLM-4-9B (max 32k) | 0.16 | 0.31 | 1.25 | – |
| gpt-oss-20b | 0.09 | 0.19 | 0.75 | 3.0 |
| Gemma 4 E2B / E4B | 0.02 / 0.06 | 0.05 / 0.12 | 0.19 / 0.5 | 0.75 / 2.0 |
| Gemma 4 12B / 26B / 31B | 0.06 / 0.08 / 0.31 | 0.12 / 0.16 / 0.62 | 0.5 / 0.62 / 2.5 | 2.0 / 2.5 / 10 |
| Qwen3.5-0.8B-2B / 4B-9B / 27B | 0.05 / 0.12 / 0.25 | 0.09 / 0.25 / 0.5 | 0.38 / 1.0 / 2.0 | 1.5 / 4.0 / 8.0 |

Notes:

- **Gemma 4 full layers**: `global_head_dim` 512, "proportional" RoPE (theta 1e6, `partial_rotary_factor` 0.25: 128 of
  512 dims rotated); SWA layers: head_dim 256, default RoPE theta 1e4. `final_logit_softcapping` 30.
  `num_global_key_value_heads` (1 / 2 / 4 for 12B / 26B / 31B) applies to the global layers; E2B / E4B use
  `num_key_value_heads` for both types. Layer pattern: E2B / E4B 4 SWA : 1 full, 12B / 26B / 31B 5 : 1, last layer
  always full.
  - **k_eq_v** (12B / 26B / 31B global layers): the reference cache stores K and V separately (table assumes that).
    Storing one raw (pre-norm, pre-RoPE) `k_proj` row and deriving K (`k_norm` + partial RoPE) and V (`v_norm`) in the
    attention kernel would halve the global-layer KV. *Our inference, untested: the derivation must reproduce the
    reference roundings, and it moves two norms into the attention inner loop.*
  - head_dim 512 needs its own decode / prefill kernels. References: llama.cpp Metal has vector kernels for
    `dk512_dv512` (and `dk576_dv512`), and dequantizes quantized KV to f16 up front for heads ≥ 512 to fit threadgroup
    memory; MLX's fused SDPA (mlx-swift checkout) covers head dims 64/96/128/256 (vector) and 64/80/128 (full), so
    512 falls back to unfused matmul-softmax-matmul.
- **Qwen3.5**: `full_attention_interval` 4 (full layers 3, 7, 11, ...), `attn_output_gate` true; GDN
  `linear_num_key_heads` 16, value heads 16 / 32 / 48 (0.8B-2B / 4B-9B-35B / 27B; 35B-A3B 32), k_dim = v_dim = 128,
  conv kernel 4, `mamba_ssm_dtype` float32; `mtp_num_hidden_layers` 1.
  Recurrent state per layer = `n_v × 128 × 128 × 4 B`; conv state = `(2·16·128 + n_v·128) × 3 × 2 B` (bf16). vLLM's
  528-token attention block for Qwen3.5-4B (issue #40696: one block size forced so an attention page is at least a
  state page) only works out with exactly this arithmetic, which independently confirms the dtypes.
- **gpt-oss-20b**: YaRN (theta 150000, factor 32, original 4096), `max_position_embeddings` 131072; sinks are a
  learned `[n_heads]` parameter, not a config field; MoE 32 experts, top-4.
- **GLM-4-9B-0414**: partial rotary 0.5, theta 1e4, `max_position_embeddings` 32768.
- **Llama 3.x**: "llama3" RoPE scaling (factor 32 for 1B / 3B, 8 for 8B; theta 5e5), 131072 positions.
- **Reading it**: on the iPhone's ~6.1 GB app limit, context for 3-4B full-attention models is set by this table
  (Llama-3B at 8k: 0.88 GiB). The hybrid / SWA families are the long-context models there.

### The guide's idea list, item by item (verdict for single-user Apple GPU)

| Idea | Verdict | Detail |
|---|---|---|
| Quantized KV / quantize past a threshold | **Off by default; opt-in memory knob for long contexts on iPhone. Never in the default benchmark config (lossy).** | "Quantized KV" below. |
| Paged / blocked KV | **No.** | Pages buy batch capacity under concurrency and cost an indirection (−20-26 % kernel in the paper). One conversation has no fragmentation. Revisit only for several concurrent conversations. |
| KV prefix sharing (across requests) | **Mostly no; one cheap form yes.** | A *saved prompt cache*: snapshot KV + rings + recurrent state of a fixed prefix (system prompt, benchmark warm scenario) to RAM or disk and copy it into a fresh cache (mlx-lm `save_prompt_cache`, llama.cpp slot save / restore, which also appends context checkpoints). A load pays only if `bytes / load_bandwidth < tokens / prefill_rate`. |
| Preallocate vs grow | **Preallocate to the measured budget; grow rarely and geometrically.** | "Allocation" below. |
| Sliding window + ring buffer | **Yes, required** for gpt-oss and Gemma 4 memory. | Ring of `pad256(W − 1 + chunk)` slots; snapshots for reuse. |
| Prefix caching / matching | **Yes: longest common token prefix (LCP) against the one live conversation.** | The biggest free win in chat. No hash chains or radix tree for one sequence. |
| Per-layer vs one contiguous buffer | **One buffer per layer *group*.** | Full layers `[n_full, 2, P, W]`, SWA layers ring R, none for KV-shared layers, separate recurrent and conv pools. One buffer forces one capacity on all layers. |
| K and V separate vs interleaved | **Keep separate planes** (today's layout). | Decode streams K then V per split; each row is a 128-1024 B contiguous segment. Interleaving buys no measurable locality on 128 B lines (*unmeasured; low priority*). k_eq_v could store one plane (above). |
| Decode layout (token-major vs head-major) | **Keep token-major `[P, Hkv·hd]`** (llama.cpp's layout); revisit only if decode attention falls below ~70 % of achievable bandwidth. | Each threadgroup reads one KV head's `hd × 2 B` row per token at stride `Hkv·hd·2 B`: ≥ 128 B contiguous at hd ≥ 64. Head-major `[Hkv, P, hd]` (MLX / mlx-lm `[B, H, S, D]`) makes each head one stream but turns prefill writes into Hkv scattered segments and every capacity change into a reshape. lokinfer's split decode measured 289 GB/s (77 % of the speed-of-light figure) at C = 15600 on the M2 Max. |
| Defragmentation | **Not applicable.** | One contiguous sequence never fragments. llama.cpp deprecated explicit defrag calls (PR #13921) and later removed `--defrag-thold` (reported as PR #30565; third-party source, PR not checked). |
| Low-rank K/V | **No.** | No target family is natively low-rank (MLA-style); post-hoc low-rank (Palu-style) is lossy and needs calibration. |
| Write new K/V inside the attention kernel | **Yes; done for Llama / Qwen3-ASR decode** (bit-identical; −2.5 % decode on the 8B 4-bit). | Extend to every family (below). |
| Split-K decode (flash-decoding) | **Yes; done** (ceil(n / 128) splits up to 16 + combine; per-shape keys-per-split rules). | Extend to sinks, windows, head_dim 256 / 512; keep it replay-safe. |

### Data structures and API sketch

One `KvState` per conversation, owned by the pipeline, passed to the forward as buffers + scalars. Groups are typed
so code paths cannot confuse a log (truncatable) with a ring or a state (snapshot-only).

```cpp
enum class GroupKind { Full, Ring, Recurrent };     // KV-shared layers own no group
struct KvGroup {
  GroupKind kind; int layers; int rowBytes;          // rowBytes = 2·n_kv·hd·dtype (Full/Ring), state bytes (Recurrent)
  int capacity;                                      // P (Full), R (Ring), 1 (Recurrent)
  MTL::Buffer* buf; size_t offset;                   // one buffer or a slice of an arena; 256 B aligned
};
struct KvState {
  std::vector<KvGroup> groups;
  std::vector<int32_t> tokens;       // tokens whose K/V are written (= "tokens in cache")
  int64_t nextPos;                   // next RoPE position (M-RoPE: can exceed tokens.size())
  int64_t stateConsumed;             // tokens the recurrent / ring groups have absorbed (>= tokens.size() after a wasted step)
  std::vector<Snapshot> snaps;       // sorted by position, bounded, LRU
};
struct Snapshot { int64_t pos; uint64_t prefixHash; std::vector<Region> copies; /* Ring + Recurrent groups only */ };

// allocate: size every group from the measured budget (forward-pass section); Full at P, Ring at pad256(W-1+chunk)+slack
Status allocate(const ModelKvSpec&, int64_t capacity, int prefillChunk, int ringSlack);
// append: no host work; the forward writes rows at nextPos..nextPos+T-1 (ring slot = pos mod R) then the host bumps
void commit(std::span<const int32_t> newTokens);          // called after the forward that wrote them retires (or is ordered)
// truncate: O(1) for Full; for Ring/Recurrent only via restore
Status truncate(int64_t n);                               // refuses if a Ring/Recurrent group would need rewinding
int64_t lcp(std::span<const int32_t> rendered) const;    // capped at rendered.size() - 1
// snapshot: GPU blit of Ring (only the live W-1 rows, ≤ 2 segments) + Recurrent + conv into a snapshot slot,
// encoded on the same queue right after the forward that ends at pos; never read on the host
void snapshotAt(int64_t pos);
Status restore(int64_t pos);                              // deepest snapshot with s ≤ pos; sets tokens/nextPos/stateConsumed
Status grow(int64_t newCapacity);                         // Full group only; geometric; see Metal specifics
void flush();                                             // cold-cache scenarios: length 0, snapshots dropped
```

Rules the API encodes:

- `tokens.size()` (rows written) and "tokens known" (everything sampled, including the last token, which has no K/V
  until the next forward) differ by one after every step. Keep both; getting it wrong double-writes or skips a
  position. After a wasted step, `stateConsumed > tokens.size()` for recurrent / ring groups.
- Rows ≥ `tokens.size()` are never read (NaN hygiene).
- A snapshot is published only after the forward that produced it is ordered before the copy, and only if the Full
  group still holds at least `pos` rows.
- Never release or overwrite a buffer (old KV after a regrowth, a dropped snapshot slot) that a command buffer still in
  flight reads: defer the release to that command buffer's completion.

### Allocation: per layer group, preallocated to a measured budget

- **Groups:**
  - **Full attention:** `[n_full, 2, P, n_kv·hd]` f16, P = context capacity.
  - **SWA:** `[n_swa, 2, R, n_kv·hd]`, `R = pad256(W − 1 + chunk_max) (+ slack)`. llama.cpp:
    `GGML_PAD(min(size_base, n_swa·n_seq + n_ubatch), 256)`; mlx-lm's `RotatingKVCache` grows to
    `max_size + S − 1` during multi-token updates "to ensure every token gets at least max_size context".
  - **KV-shared layers** (Gemma 4 E2B / E4B, and the Gemma 4 assistant drafters): no buffer; bind the owning layer's
    view ("the last non-shared layer of the same type", transformers' `store` / `reuse` modes).
  - **Recurrent** (GDN): state `[n_gdn, n_v, k_dim, v_dim]` fp32 + conv `[n_gdn, kernel − 1, conv_dim]` in the
    activation dtype.
- **Ring size is the expensive part on big Gemma 4** (f16 SWA, MiB):

  | Model | swa KiB/tok | R at chunk 512 | R at chunk 2048 |
  |---|---|---|---|
  | gpt-oss-20b (W 128) | 24 | 768 slots, 18 | 2304 slots, 54 |
  | Gemma 4 E2B (W 512) | 12 | 1024, 12 | 2560, 30 |
  | Gemma 4 E4B (W 512) | 40 | 1024, 40 | 2560, 100 |
  | Gemma 4 12B (W 1024) | 320 | 1536, 480 | 3072, 960 |
  | Gemma 4 26B-A4B (W 1024) | 200 | 1536, 300 | 3072, 600 |
  | Gemma 4 31B (W 1024) | 800 | 1536, 1200 | 3072, 2400 |

  For 12B / 26B / 31B either prefill SWA layers in chunks ≤ 512, or use **two-source attention**: the chunk's
  attention reads the ring's last `W − 1` keys plus the chunk's own fresh K/V (still in the QKV scratch), and only the
  chunk's last `W − 1` rows are written to the ring, so `R = W` (+ slack) whatever the chunk. Same cost as one more
  masked segment in the prefill kernel. *Our design; not seen in an engine.*
- **Preallocate vs grow:**
  - **Default:** preallocate the Full group at `max_context`: one allocation, no copies, a stable address
    (replay-friendly).
  - **When the budget is far above typical use** (Mac 8B: 128 KiB/token, 32k = 4 GiB), grow geometrically: start at
    4k, double, copy live rows with one blit (≈20 ms for 4 GiB at ~200 GB/s). Never grow per token: MLX's guide
    measured concatenation at 3.73 ms/step versus 0.22 ms preallocated at 4k context (secondary source). mlx-lm's
    `KVCache` grows in 256-token steps and re-concatenates the whole cache on every growth.
  - **Graph capacity.** `P` is a symbolic dim, so capacity changes need no recompile. Pass P = the real capacity, not
    the live length. llama.cpp pads `n_kv` handed to its kernels to a multiple of 256 to keep its graphs stable; do
    the same only if a kernel needs it.
- **Overflow** (config `ctx.overflow`, scope session; values and defaults are owned by "E2E Pipeline Configurable"
  and "CLI Tool: Chat": decode `stop`, chat `truncate-oldest`, plus `error`). KV-side behaviour:
  - A prompt longer than `max_context` is refused (never silently truncated); generation stops at the boundary with
    finish reason "length". vLLM likewise rejects such prompts with a 400 ("prompt ... is longer than the maximum
    model length").
  - `truncate-oldest` drops whole old turns, re-renders and re-prefills (prefix reuse is lost for that turn). The only
    overflow mode that keeps the model in-distribution.
  - llama.cpp `--context-shift` (off by default): keep `n_keep`, discard half the rest, re-rotate the kept K by
    `−n_discard`. llama.cpp refuses it for M-RoPE models (`n_pos_per_embd > 1`: Qwen3.5, Qwen3-VL) and for SWA
    models unless the SWA cache is full size (`swa_full`); for recurrent memory it only moves positions, the state
    still remembers the discarded tokens. Lossy; not offered (as "CLI Tool: Chat" says).
  - StreamingLLM sinks + window on a full-attention model is a measurement instrument only: lossy for models not
    trained with windows, and its position re-indexing needs pre-RoPE caching. Models with native windows (gpt-oss,
    Gemma 4) keep absolute positions; gpt-oss's learned sinks are not StreamingLLM's sink tokens.

### Sliding-window layers: ring buffers

- **Mapping.** Logical position p lives in slot `p mod R`. Order inside the ring is irrelevant (softmax is permutation
  invariant over keys; K carries its rotation).
- **Mask on logical positions.** For live length n and slot s, the logical position is the largest `p < n` with
  `p ≡ s (mod R)`. Mask keys with `p ≤ q − W` and `p > q`.
- **Why `R ≥ W − 1 + C`:** within a C-token chunk the first new row still needs its W − 1 predecessors while the chunk
  writes C new slots. **Pitfall:** with `R = W`, a chunk overwrites keys its own early rows need: short prompts pass,
  prompts longer than W silently degrade. (Two-source attention above removes the coupling.)
- **Decode.** Write at `pos mod R` (in-kernel write); attend over `min(n, W)` keys. gpt-oss reads ≤ 128 keys on half
  its layers: route those to the single-split (no combine) path.
- **Rollback in a ring.** Truncating by k is safe only if the overwritten slots are not needed; positions older than
  `n − R` are gone.
  - Option A (llama.cpp `swa_full`): SWA layers at full capacity. Rewindable, but P × SWA bytes: gpt-oss 32k = 768 MiB;
    Gemma 4 31B 32k = 25 GiB, impossible.
  - Option B (mlx-swift `rewindCapacity`): `slack` extra slots; rollback ≤ slack is free. Choose
    `slack ≥ K_spec_max + 1 + pipeline_depth` (≈ 16).
  - Option C: snapshot the live window at reuse points (required for multi-turn reuse past the window anyway).
  - **Recommendation:** B + C; A as a debug mode (`kv.swa_full`) for ring-vs-full tests.
- **lokinfer's implementation (G31E.4, 2026-12-19, Gemma 4 31B).** The manifest lists `kv_groups` (sliding: 50
  layers × 4096, a 2048-row ring, window 1024; global: 10 layers × 2048, `rows "ctx"`), one graph input each. R = 2048
  = W + C with C = 1024 (the prefill chunk). Prefix reuse keeps the LCP only if every ring still holds the window
  before it: `max(0, lcp − W + 1) ≥ live − R` (`ringReusablePrefix`), else it starts over. In the normal multi-turn
  case the whole previous conversation is the prefix (lcp ≈ live), so this holds. Only an edit more than R − W + 1
  tokens back costs a full re-prefill; snapshots (option C) would fix that, and are not built yet.
- **Weights in place, no second copy (G31E.4).** A 16 GB fold plus a model folder of blobs would mean 32 GB of disk.
  Instead, a manifest constant may be a `{file, offset, size}` range of the fold's own `.npy` files. The runtime maps
  each file once and wraps page-rounded ranges for the GPU (`wrapConstantStorage`: an offset inside a page is fine).
  So the folder is ~10 MB and memory holds the weights once: llama.cpp does the same with the GGUF's tensor offsets
  (`llama_model_loader` maps the file, tensors point into it). Export trick: build the graphs over GPU *aliases* of
  the memory-mapped arrays (`from_numpy(a, device="gpu", alias=True)`), so the split's constant views are the
  mapping's addresses. Walk `.base` to the root `np.memmap`, because a slice of a memmap inherits its parent's
  `offset`. First run: load 4.1 s cold, 23-token prompt TTFT 332 ms, decode 20.3 tok/s, phys_footprint 0.26 GiB, and
  65 greedy tokens identical to the reference.

### Multi-turn reuse: longest common token prefix

- **Mechanism.** Each turn: render the whole conversation, tokenize, `n = LCP(cache.tokens, new_tokens)`, truncate to
  n, prefill `new_tokens[n:]`. This is llama.cpp server's `cache_prompt` (default on: `get_common_prefix`, then
  `seq_rm`) and SGLang's radix tree collapsed to one path. A secondary-source PyTorch demo measured warm-turn TTFT
  218 → 35 ms (339 → 16 tokens prefilled); the residual is the fixed per-request floor.
- **Invariants:**
  - **Compare token IDs, never text** (`tok(A) ++ tok(B) ≠ tok(A ++ B)`; the Tokenizer section's segment cache makes
    re-tokenizing cheap).
  - **Always recompute at least one token**: if `n == len(new_tokens)`, `n −= 1` (a forward needs a query row for
    logits). llama.cpp `[TAG_PROMPT_LOGITS]`; vLLM caps hits at `prompt_len − 1`.
- **Where the LCP really ends (check every template; "Text Templates" has the per-family table):**
  - **Thinking stripped from history** (Qwen3 / Qwen3.5 templates drop earlier `<think>` blocks; gpt-oss drops the
    previous `analysis` channel): the re-render diverges *inside the previous assistant turn*, right after the
    assistant header. Correct behaviour; benchmark the multi-turn scenario with thinking off (the guide requires it).
  - **Date injection**: Llama 3.2's template renders `strftime_now("%d %b %Y")` into the system header (3.1 defaults to
    a fixed "26 Jul 2024"); a date change invalidates everything after the header. Pin `date_string` per conversation.
  - **Re-tokenization of the generated answer** can differ from the sampled ids (non-canonical segmentations): LCP
    stops at the first difference; correct, but warm TTFT quietly regresses.
  - **Test**: log `reused / prompt_tokens` per turn in `--verbose`; assert in the multi-turn E2E test that turn 2
    reuses ≥ 95 % of turn 1's prompt (thinking off).
- **Non-rewindable state (SWA rings, recurrent + conv state): snapshots.**
  - **What:** the live SWA window (`W − 1` rows, not the whole ring) and the recurrent and conv pools. Never the Full
    KV, which is a log. Equivalent to llama.cpp's context checkpoints (`LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`) and
    mlx-lm server's per-segment caches (system / user / assistant-tail segments in an LRU prompt cache).
  - **Where** (each needs a prefill chunk to end there, so the state exists):
    1. **The template's divergence point** of the current prompt: just after the assistant header, before any
       thinking prefix (Qwen3.5: after `<|im_start|>assistant\n`, before `<think>\n`; gpt-oss: after
       `<|start|>assistant`; Gemma 4: after `<|turn>model\n`). This is where next turn's re-render diverges when
       thinking is stripped.
    2. **`prompt_len − 1`**: covers "recompute ≥ 1 token" for an identical resubmission.
    3. **End of the system prompt** (survives `/clear` of the history).
    4. **Terminal**: the end of the reply, at the depth the state really consumed. Next turn hits it when the history
       is re-sent exactly (thinking off): no re-prefill of the answer at all.
    5. Optionally every `step` tokens on very long prompts.
    - llama.cpp server (b12125): `--ctx-checkpoints` / `--swa-checkpoints` (default 32 per slot),
      `--checkpoint-min-step` 8192; it checkpoints at the start of the last user message, at user-message starts ≥
      min-step apart, and at `4 + n_ubatch` and 4 tokens before the prompt end. vLLM `align` mode snapshots every
      block (528 tokens on Qwen3.5-4B).
  - **Spacing rule:** a snapshot should cost no more than the KV it makes reusable, i.e. periodic snapshots every
    `≥ snapshot_bytes / full_kv_bytes_per_token` tokens (Qwen3.5-4B: 49 MiB / 32 KiB ≈ 1.6k tokens; Gemma 4 31B:
    800 MiB / 80 KiB = 10k tokens). Keep the mandatory ones of the last turn; drop older ones LRU.
  - **Branch points** (Marconi, arXiv:2411.19379): when an edit / regenerate forks the conversation at depth d, a
    snapshot at d lets the next sibling resume there. In a chat CLI, "regenerate" and "edit last message" are exactly
    this; snapshot at the fork when it happens.
  - **Restore rule:** deepest snapshot with `s ≤ n`; set length to s; prefill `new_tokens[s:]`. For SWA-only models
    (no recurrent state) the live ring is still usable without a snapshot if the window ending at n is resident
    (`n ≥ live_len − R + W`).
  - **Cost:** gpt-oss 3 MiB, Gemma 4 E4B 20 MiB, 31B 800 MiB (Mac only; keep ≤ 2), Qwen3.5-4B 49 MiB, 27B 147 MiB.
    One blit (≈0.1-4 ms), encoded on the GPU queue right after the forward that ends at the boundary (no host
    sync). Count snapshots in the memory budget.
  - **Pitfall:** restoring the state but not the conv window, the ring's position counter or `stateConsumed`: output
    stays fluent but drifts. Test: snapshot → generate → restore → regenerate gives bit-identical tokens.
- **lokinfer's implementation (Q38E.4, 2026-12-19, Qwen3.8 27B).** Two manifest additions, nothing model-specific in
  C++:
  - **State groups.** A `kv_groups` entry with `"kind": "state"`, a dtype and a shape (conv ring f16[48, 4, 10240], ssm
    f32[48, 6144, 128]) is one more graph input. It cannot rewind, so `stateReusablePrefix` keeps the LCP only for an
    exact continuation (`lcp == live`), else falls back to the snapshot (`snap ≤ lcp`), else 0. The kernels reset the
    state at position 0, so a cold start needs no zero-fill.
  - **One snapshot at the divergence point.** `state_snapshot.after` = the ids of `<|im_start|>assistant\n`. The prefill
    ends a chunk at the end of the prompt's last occurrence (`stateSnapshotPoint`), then copies the state groups
    (~150 MB, a host memcpy on unified memory after the synchronous chunk; a blit would avoid the host sync). It records
    the ids it covers, so the restore checks them. The attention KV needs no copy: rows below the snapshot are never
    rewritten while it is valid.
  - **What the template really does (measured).** Qwen3.8's template keeps an empty `<think>\n\n</think>\n\n` on
    history turns, so thinking-off multi-turn is an exact continuation (turn 2 reused 80 / 80, no restore). Thinking
    on drops the history's reasoning, so turn 2 restored the snapshot at 65 of 67 + 36 cached tokens. Both are
    identical to a cold run.
  - Terminal / periodic snapshots (points 2-5 above) are not built: one snapshot covers the chat CLI and the
    multi-turn bench.

### Recurrent state (Gated DeltaNet): why it cannot rewind

- **Recurrence (per value head):** `S_t = S_{t−1}·α_t(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ`, readout `o_t = S_tᵀ q_t`;
  `α = exp(−softplus(...))` decay, `β = sigmoid(...)` write strength; `k`, `q` L2-normalized; Qwen3.5 repeats its 16
  key heads up to the 16 / 32 / 48 value heads (arXiv:2412.06464).
- **Why no rewind.** Every token overwrites S in place; there is no log, and inverting the update is numerically
  unsound. llama.cpp's `seq_rm` on recurrent memory refuses partial removal ("models like Mamba or RWKV can't have a
  state partially erased at the end") except through the per-token snapshot planes below.
- **Dtype: fp32** (`mamba_ssm_dtype: float32`). bf16 state rounds on every update, so the trajectory depends on prefill
  chunking and verify width: spec-on drifts from spec-off. fp32 traffic per decode step (read + write): Qwen3.5-4B
  ≈ 100 MB vs ~8 GB of f16 weights (≈1.2 %); 0.8B ≈ 37 MB vs ~1.6 GB (≈2.3 %). Worth it; reconsider only if measured
  > 3 % of TPOT and with speculation off.
- **Rollback mechanisms** (needed for speculative decoding and for stop / cancel lag), by cost:
  1. **Snapshot + replay.** Copy the state, run, restore, re-run the accepted tokens: one extra target pass per
     rejection. llama.cpp's server falls back to this when the arch has no partial rollback (serializing the whole
     recurrent state each round).
  2. **Per-token snapshot planes.** `(1 + n)` copies of the state; the kernel writes the state after each of the last
     n + 1 tokens, and rollback selects a plane. llama.cpp `n_rs_seq` (set to the draft max for MTP / EAGLE-3;
     enabled for Qwen3.5 via `llm_arch_supports_rs_rollback`); mlx-lm PR #990 keeps one `rollback_state` snapshot
     after the confirmed token (depth-1 MTP). Memory ×(1 + K).
  3. **Cache inputs, not state** (ReplaySSM, arXiv:2610.13778, implemented in vLLM for Mamba-2 and GDN): keep a
     checkpoint plus a buffer of the recent per-token inputs (k, v, α, β, conv inputs); rollback is a buffer-pointer
     move, and committed tokens are folded into the checkpoint periodically. Memory O(K·(k + v)) instead of
     O(K·state); it also halves state write traffic in plain decode. Verify and fold must use the same arithmetic
     (same FMA contraction) so a fold is bit-identical to decoding those tokens.
  - In every variant the **conv window must be restored too**. A short-conv ring indexed by absolute position,
    `R = (kernel − 1) + max_rollback`, makes the conv side free.
  - **Never re-feed a token to a recurrent layer** ("replay the boundary token" tricks that are idempotent for KV
    double-apply it to a state).
- **lokinfer recommendation:** (1) first (simple, correct; with the snapshots above it covers multi-turn reuse); (2) or
  (3) only if speculative decoding is enabled for Qwen3.5.

### Quantized KV (lossy)

- **Evidence:**
  - **q8 is near-free:** llama.cpp q8_0 −0.0 to +0.1 % perplexity over 4k-32k (secondary source).
  - **4-bit costs real quality**, more at long context; measure quality at the context length you deploy.
  - **K and V need different axes:** K has per-channel outliers, V does not. KIVI quantizes K per-channel and V
    per-token with a full-precision window of R = 128 recent tokens; with the wrong axes at 2-bit, CoQA drops
    63.9 → 1.3. KVQuant quantizes K *pre-RoPE* and keeps the first token (attention sink) in fp16.
  - **Rotation.** llama.cpp Hadamard-rotates K (and V, with 64-wide rotations) whenever the KV type is quantized
    (PR #21038; gpt-oss-20b AIME25 with q4_0 KV reported 2.0 % → 21.7 %, f16 37.9 %, at ~7-12 % tg cost).
  - **A cautionary number that is not about FP8 itself:** vLLM's FP8 KV once scored 13 % vs 91 % (bf16) on a 128k
    needle test, while an 8k eval saw nothing; the cause was imprecise FP32 accumulation in the tensor-core kernel,
    fixed with two-level accumulation. Lesson: long-context evals catch kernel accumulation bugs that short evals hide.
- **Apple speed:**
  - Keep dequant *inside* the decode kernel. llama.cpp's up-front dequant to f16 scratch helped M2 Ultra but cost up
    to 34 % tg on M4 / M5 Max (PR #27390); it is now used only for ≥ 32 query rows (or heads ≥ 512).
  - MLX's quantized attention is unfused (`quantized_matmul` → softmax → `quantized_matmul`).
  - The decode slope drops only if the kernel stays bandwidth-bound after the extra ALU work. Measure.
- **Design if implemented:** `kv.dtype ∈ {f16 (default), q8, q4}`; groups of 32-64 along head_dim with scales stored
  in the same group buffer; quantize in the KV-write prologue; `kv.quant_start` (mlx-lm `quantized_kv_start` default
  5000: f16 below, one conversion when crossing); rotate K then quantize; never quantize SWA rings or recurrent state.
- **Benchmark rule:** a lossy knob is excluded from the "best lossless knobs" comparison; report it as a separate
  memory row.

**Llama 3 port findings (2026-11-29; source-read by a research pass, not yet measured here):**
- **Correction:** MLX's 2-pass decode attention routes at >= 1024 keys on Max *and* Ultra GPUs (device class `s` / `d`),
  not only Ultra; base / Pro / phone GPUs take it only with GQA at >= 4096 keys
  (`mlx/backend/metal/scaled_dot_product_attention.cpp`).
- MLX has a dedicated key-split kernel for small query counts (qL <= 8, stacked GQA rows 9-128, keys >= 128): its
  "extend / speculative verify" path. llama.cpp uses its vector FA kernel (32 key splits) below 20 query rows.
  **lokinfer sends every T > 1 to the flash kernel without a key split**, so a warm multi-turn turn of 15-80 new
  tokens on an 8k cache runs with few threadgroups each walking all keys (estimated 10-40 ms of a ~120-150 ms warm
  TTFT on the 8B). Microbench T = 2..128 x pos 0.5k-16k before the warm-scenario work; extend the decode kernel to
  T <= 16 if it is slow (it would also serve speculative verify).
- Attention's share of an 8k prompt's prefill: ~17 % on the 8B Mac, ~37 % on the 1B iPhone (32 heads x hd 64)
  [estimate]. Prefill benchmarks that only start at position 0 miss it: add "prefill 2048 at pos 6144".
- 128K f16 context cannot fit the 8B on a 32 GB M2 Max (16 GB weights + 16 GiB KV vs 26.8 GB working set; the max is
  ~68k tokens). Derive `max_context` from the measured budget, refuse longer prompts.
- llama.cpp hands kernels `n_kv = min(size, max(256, pad256(used)))` keys (graph reuse); its V is stored transposed
  only when flash attention is off. It does not fuse RoPE with the KV write on Metal (Vulkan and CUDA do).
- KV quantization quality (llama.cpp PR #7412, KL divergence vs f16 logits; the model is very likely Llama-3-8B):
  f16 0.00019, q8_0 K+V 0.00098, K q4_0 0.0329, V q4_0 0.0050: K is far more sensitive than V. KIVI on
  Llama-3-8B-Instruct LongBench: 45.21 full, 45.31 KIVI-4, 44.37 KIVI-2. Still lossy: opt-in only.

### Decode attention kernels: split-K, in-kernel KV write

Tools and docs (start at "Profiling and optimization: tools and docs to use FIRST" at the top of this doc): `docs/kernels/attention.md`, diaries `docs/optimization-diaries/kernel-decode-attention.md` /
`kernel-prefill-attention.md`; vs MLX `bench/external/ab_vs_mlx_attention.py` (`CHAIN=32` decode, `HQ / HKV`),
prefill `ab_gpu_time.py attn T:POS`; own variants `bench/kernels/ab_attention_inproc.py`; per-context split rules
`prof-lokinfer autotune --sweep C=...`; inner-loop cost `prof-lokinfer lines` (weigh by cycle cost: simd_sum ~14.5).


- **Split-K (flash-decoding).** At batch 1 the only parallel axes are heads × key splits. Each split runs an online
  softmax and writes `(o, m, l)`; a combine merges them in fp32 (Flash-Decoding blog: FlashAttention-2 used < 1 % of
  an A100 at batch 1; splitting gave up to 8× faster long-sequence generation).
  - **lokinfer:** auto = ceil(n / 128) splits up to 16; Llama mac-gpu rule
    `keys<=256:256; keys<=2048:0; keys<=8192:768; *:1024` (one split up to 256 keys: no combine dispatch). G q heads
    of one KV head per threadgroup share each K/V row read (iPhone 3B, G = 3: 47.2 → 40.2 ms at C = 8192).
  - **References:** llama.cpp Metal `flash_attn_ext_vec` (per-Apple-family tuned workgroup tables, PR #27824; vector
    kernels for head sizes 32-576 incl. 512) plus a separate reduce kernel; MLX `sdpa_vector_2pass` (key blocks; routed
    when keys ≥ 1024 on Ultra-class devices or ≥ 4096 with GQA).
  - **To extend:** (1) window layers: key count `min(n, W)`, usually one split; (2) sinks: seed `(m, l)` in split 0
    only; (3) head_dim 256 (Qwen3.5, Gemma SWA) and 512 (Gemma global): new tiles, fewer keys per split; (4) replay
    safety (`attn_decode_pos_free`); (5) small-T verify (T = 2..8 rows, causal among the new rows).
  - Empty splits must reset `m = −inf, l = 0`. Split count and the combine's expected count must come from the same
    formula; a mismatch reads stale partials and looks fast and plausible.
  - **No 64-bit modulo per key** (Gemma 4 ring caches, 2026-12-14): `cache_row = seq_row % cap` in `long` per key
    is a long software routine on Apple GPUs, and a `ring ? a % cap : a` select evaluated it on linear caches too.
    Compute the window start's slot once per thread and add the key index with one conditional subtract:
    sliding decode 50 -> 32 us at 1024 keys.
  - **Split count = full waves, per head count** (Gemma 4, 2026-12-17): with few KV heads the split count sets the
    whole grid. Global layers (4 KV heads, 8-simdgroup threadgroups): 15 splits = 60 threadgroups = 2 per core on the
    30-core M2 Max beat 128-key splits by 17-23 % from 512 keys up (16384 keys: 129 splits -> 15); 13 splits 60.0 us,
    15 56.6, 17 76.6 at 1024 keys (one more wave). Sliding (16 KV heads, 4-simdgroup groups): 5 splits at the full
    1024-key window (-8 %), but 128-key splits below it (208 there was +4-7 %). Sweep keys-per-split on the real
    context set; keep the multi-row rule separate.
  - **Fold the q / k norm + RoPE + cache write into the decode attention kernel** (Gemma 4, 2026-12-17): each
    simdgroup normalizes and ropes its own q heads from the raw qkv row (lanes hold contiguous dims, so the rotate-half
    partner is lane ^ 16, one `simd_shuffle_xor`); the threadgroup whose split holds the new key writes that K / V row
    before its key loop (device threadgroup barrier). One dependent launch less per layer: decode -0.5 %.
  - **Race attention on cold caches.** A single K / V copy of a decode race (sliding 1024 keys x 16 heads x 256 =
    16.8 MB) stays in the M2 Max's 48 MB SLC across a dependent chain and runs above DRAM bandwidth; rotate over
    >= 128 MB of distinct caches (each layer has its own in the model), on both engines.
- **In-kernel KV write.** The split that owns the new position writes it from registers; no other split reads that
  slot in the same dispatch. Port to SWA rings (`pos mod R`), QK-norm prologues (Gemma 4, Qwen3.5: norm → RoPE →
  write), k_eq_v (one projection, two derived rows), KV-shared layers (no write), partial rotary (Gemma 0.25, GLM 0.5,
  Qwen3.5 0.25; check `rotate_half` vs interleaved pairing per reference). For T > 1 keep a separate write before
  attention (or in the QKV GEMM epilogue): multi-row in-kernel writes need cross-threadgroup ordering a single dispatch
  does not give.

### Metal specifics

- **One buffer + offsets, or a heap.** In Metal 4, binding is `gpuAddress() + offset`, so sub-allocating KV groups from
  one arena costs nothing (alignment 256 B; measured `heapBufferSizeAndAlign` = 256). An `MTLHeap` is only needed for
  aliasing textures / tensors.
- **Limits.** `maxBufferLength`: 20.1 GB on the M2 Max, ≥ 256 MB documented, iPhone unknown (query at startup and log
  it; split the Full group per layer range if one buffer would exceed it). Working set: the sum of allocations must
  stay under `recommendedMaxWorkingSetSize` on macOS or the GPU silently reads zeros (`gpuWorkingSetCheck`).
- **Residency.** Every lokinfer allocation goes into the context's residency set. Freed allocations stay allocated
  until the set's next commit (comment in `gpuWorkingSetCheck`; an Apple forum thread reports residency-set memory not
  freed until GPU work runs): during regrowth, release the old buffer, commit the residency set, then check the
  budget, or the transient counts twice.
- **Regrowth sequence.** Allocate new buffer → add to residency set + commit → blit live rows (one per group plane)
  → bind new buffer for subsequent steps → release the old buffer in the completion handler of the last command
  buffer that used it. With replay on, regrowth re-records.
- **Storage mode.** KV is GPU-only; snapshots that may be saved to disk need CPU access (shared storage, or a blit to a
  shared staging buffer at save time). *Whether private vs shared storage changes decode bandwidth for buffers on
  Apple GPUs is unmeasured.*
- **Footprint measurement recipe** (resolves the "untouched pages" question): fresh process; read `phys_footprint`;
  allocate a 1 GiB KV buffer without `lk.zeros`; read again; run one GPU kernel that writes the first 64 MiB; read
  again; then write all of it; read again. Do it on the Mac and the iPhone; record in docs/runtime.md.

### Measurement protocols

- **TPOT-vs-context sweep.** Per model and device, C = {128, 1k, 2k, 4k, 8k, 16k, 32k (Mac)}: prefill C tokens of real
  text, then time ≥ 30 decode steps after time-based warm-up (median of ≥ 2 s); fit `TPOT = a + b·C`; report `b` and
  the implied bandwidth `kv_bytes/token ÷ b`.
  - Expected: Llama-8B f16 on the M2 Max, 128 KiB/token at ~290 GB/s → b ≈ 0.45 µs per context token (8k adds ≈3.6 ms
    to a ≈45 ms weight read). gpt-oss: `b` from its 12 full layers only. Gemma 4: SWA layers contribute nothing past W.
    Hybrids: `b` covers the full layers; the state term sits in `a`.
  - Diagnosis: attention bandwidth < 60 % of what the GEMVs achieve → split heuristic or layout wrong; `b ≠ 0` for
    window layers → ring / `min(n, W)` not applied.
- **Memory**: footprint at warm-up and at max context for each model / device; ring and state bytes; snapshot count.
- **Microbenchmarks** (prof-lokinfer): decode attention per C, KV write (invisible), snapshot blit, regrowth copy, LCP
  (µs).
- **Dashboard tie-in.** The multi-turn scenario measures warm TTFT (prefix reuse); cold scenarios call `flush()`
  (cache and snapshots) between runs.

### Unit and correctness tests

- **Cache arithmetic:** `kv_bytes/token`, ring and state sizes computed from config equal the tables above.
- **Ring order:** after 6 writes into W = 4: live logical set {2, 3, 4, 5}; masks use logical positions; a chunked
  write of C > W leaves the last `W − 1 + C` correct; two-source attention equals the big-ring result.
- **Ring vs full** (`kv.swa_full` debug mode): identical logits on prompts longer than W, across chunks (gpt-oss,
  Gemma).
- **Extend equivalence:** one-pass prefill vs prefill + extend, T = 1..8, across chunk, window and GDN-chunk
  boundaries.
- **Truncate:** prefill N, truncate to M < N, re-prefill `tokens[M:N]`: logits equal the uninterrupted run (Full);
  refused for ring / recurrent without a snapshot.
- **Snapshot / restore:** generate k, restore, regenerate: bit-identical (recurrent, conv, ring); a snapshot deeper
  than the current Full length is refused; a wasted step after EOS followed by a different next-turn token restores
  correctly.
- **LCP:** identical resubmission recomputes exactly 1 token; a one-token change at i reuses exactly i; a changed date
  invalidates after the header; thinking-on turn 2 restores at the divergence-point snapshot.
- **Overflow:** prompt > max_context → clean error; output clamped with finish reason "length".
- **NaN hygiene:** fill unwritten KV with NaN in a test build; every path (decode, extend, split-K, ring) still gives
  finite logits.
- **Memory:** footprint after warm-up within budget at max context (iPhone: run at the computed `max_context`, no
  jetsam, no growth across 3 conversations).
- **Speed regression:** slope `b` within ±10 % of the recorded value per model and device.

### Consistency notes with other sections

- Config keys here follow "E2E Pipeline Configurable" (`prefill.chunk`, `kv.dtype`, `kv.prefix_reuse`,
  `ctx.overflow`, `decode.pipeline_depth`); the earlier draft's `e2e.prefill_chunk` / `e2e.kv_overflow` /
  `e2e.kv_dtype` names and its `error` chat default are dropped. New keys introduced here: `model.logit_rows`,
  `kv.quant_start`, `kv.swa_full` (debug), `kv.ring_slack`.
- llama.cpp option names (verified, b12125): `-ctxcp, --ctx-checkpoints, --swa-checkpoints`, default 32;
  `--checkpoint-min-step` 8192; `--cache-ram` 8192 MiB.
- iPhone safety margin: 0.5 GiB, as in the config validator example.

**Sources (KV cache):**
- llama.cpp (release b12125, 2026-11-05): src/llama-kv-cache.cpp (n_kv padding, Hadamard rotation, `get_can_shift`), src/llama-kv-cache-iswa.cpp (SWA size), src/llama-memory-recurrent.cpp (partial rollback planes), src/llama-memory-hybrid*.cpp, tools/server/server-context.cpp (LCP, checkpoints), common/common.h (defaults): https://github.com/ggml-org/llama.cpp
- llama.cpp PRs: context checkpoints #15293, host prompt cache #16391, prompt-end checkpoints #20288, Hadamard KV #21038, Metal up-front dequant #27390, fa_vec tuning #27824, defrag deprecation #13921; MTP partial rollback #22673 / #23269
- llama.cpp `--defrag-thold` removal (third-party report): https://computingforgeeks.com/?p=190324
- mlx-lm `models/cache.py` (KVCache step 256, RotatingKVCache, QuantizedKVCache, trim / is_trimmable, LRUPromptCache), `generate.py`, `server.py` (prompt segments): https://github.com/ml-explore/mlx-lm/tree/main/mlx_lm
- MLX SDPA dispatch: mlx/backend/metal/scaled_dot_product_attention.cpp (https://github.com/ml-explore/mlx)
- mlx-swift-lm KVCache (`rewindCapacity`): https://github.com/ml-explore/mlx-swift-lm/blob/main/Libraries/MLXLMCommon/KVCache.swift
- PagedAttention: arXiv:2309.06180 ; SGLang RadixAttention: arXiv:2312.07104 ; Marconi (hybrid prefix caching): arXiv:2411.19379
- vLLM prefix caching: https://docs.vllm.ai/en/latest/design/prefix_caching.html ; hybrid KV manager: https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager.html ; Qwen3.5 block size: https://github.com/vllm-project/vllm/issues/40696
- vLLM FP8 KV (slope / intercept fit, 128k needle bug): https://vllm.ai/blog/2026-04-22-fp8-kvcache
- ReplaySSM: arXiv:2610.13778 ; Gated DeltaNet: arXiv:2412.06464
- StreamingLLM: arXiv:2309.17453 ; KIVI: arXiv:2402.02750 ; KVQuant: arXiv:2401.18079
- Flash-Decoding: https://crfm.stanford.edu/2023/10/12/flashdecoding.html
- Apple forum, residency-set memory release: https://developer.apple.com/forums/thread/839089
- Model configs (2026-11-29): https://huggingface.co/{openai/gpt-oss-20b, google/gemma-4-E2B-it, google/gemma-4-E4B-it, google/gemma-4-12B-it, google/gemma-4-26B-A4B-it, google/gemma-4-31B-it, Qwen/Qwen3.5-0.8B, Qwen/Qwen3.5-2B, Qwen/Qwen3.5-4B, Qwen/Qwen3.5-9B, Qwen/Qwen3.5-27B, Qwen/Qwen3.5-35B-A3B, Qwen/Qwen3-VL-2B-Instruct, Qwen/Qwen3-VL-4B-Instruct, Qwen/Qwen3-VL-8B-Instruct, zai-org/GLM-4-9B-0414, zai-org/GLM-Z1-9B-0414}/raw/main/config.json ; Llama via the unsloth mirrors of the gated Meta repos (config.json, tokenizer_config.json chat template)
- lokinfer: models/llama3/model.py, docs/kernels/attention.md, docs/runtime.md, docs/impl-notes/research-metal-runtime.md, src/runtime/gpu.cpp

## The Sampler

Scope: everything between the LM head's logits row and the committed token id. lokinfer already has greedy on a
token-in/token-out decode graph whose LM head is a *certified* argmax: a low-bit screen (5- or 6-bit codes of the
Q6_K / q8 head), then the exact head on the survivors, giving the same token as the dense head, bit for bit
(`models/llama3/model.py` `build_generate(token_io=True)`, `greedy_dec`). This section covers what a sampled
(non-greedy) path needs on top of that, how other engines do it, concrete Metal kernel designs, and how to test and
benchmark it.

Conventions: `l` = logits row (fp32), `V` = rows of the LM head (may include padding), `V_tok` = real tokenizer
ids, `p = softmax(l)`, `T` = temperature, `K'` = the candidate count the GPU hands to the final stage (e.g. 256).
"[unverified]" = not checked in a primary source; "[design]" = a lokinfer proposal, not measured yet.

### 1. Ground rules (apply to every sampler)

- **fp32 everywhere after the head.** Even if the head is f16, convert the row to fp32 before softmax, sums and
  cumulative mass. In f16 (and even more in bf16) the tails underflow toward zero, and then top-p mass and
  entropies come out wrong. Always subtract the max before `exp`. vLLM's GPU sampler copies the logits into a new
  fp32 tensor as its first step.
- **Temperature 0 is a separate code path, not a limit.** Route `T < 1e-5` to argmax, as vLLM does
  (`_SAMPLING_EPS = 1e-5`). mlx-lm's `make_sampler` returns the greedy sampler *before* building any filter when
  `temp == 0`. llama.cpp's chain ends in greedy instead of `dist` when the last sampler is temperature with
  `temp == 0` (no dynatemp), or `top_k == 1`. Dividing by a tiny `T` overflows to `inf`, and `inf - inf` gives `NaN`.
- **Ties and NaN.** Argmax takes the *first* maximum (lowest index), matching numpy and torch. A GPU two-stage argmax
  only gets this if the combine stage breaks ties by index too (a per-threadgroup "first" is not a global "first").
  A NaN logit is a bug upstream. Do not sample through it:
  - in debug builds, count NaNs in the row *before* any sampler op (vLLM has an opt-in NaN counter at exactly this
    point) and fail loudly;
  - in release, treat NaN as `-inf` (a `max` that never prefers NaN does this for free).
  - The classic symptom is endless `!`: an all-NaN row's argmax is often index 0, and token 0 is `!` in Llama 3.
- **Metal fast-math hazard [verify per kernel].** Metal compiles with fast math by default
  (`MTLCompileOptions.fastMathEnabled` / `mathMode`). Fast math lets the compiler assume no NaN/Inf, so `isnan`,
  `== -INFINITY` checks and `-inf` masks can be optimized away. Two fixes:
  - compile the sampler kernels with safe math; or
  - use `-FLT_MAX` (or a finite sentinel such as `-1e30`) as the mask value, and never test for infinities.

  Also check that `exp` of very negative inputs returns exactly 0, or use `precise::exp`.

  Fast math also drops intermediate roundings: `float(half(v))` is folded back to `v`, even through a `half + half`
  add. A fused kernel that must match a reference that rounds mid-expression (Gemma 4's `half(res + half(x*r*g))`
  post-norm) then differs in ~1 % of elements. Fix: `#pragma METAL fp math_mode(safe)` + `contract(off)` at the top of
  the .metal file, as every lokinfer kernel file has (gemma4_basic.metal lacked it; found 2026-12-14 with a 1-row
  scratch diff "fused vs unrounded: 0 differences").
- **Padded vocabulary.** Some checkpoints have more LM-head rows than tokenizer ids (verified from the HF files; see
  the Tokenizer section's table):

  | model | head rows | tokenizer ids | padding rows |
  |---|---|---|---|
  | Llama 3.x | 128,256 | 128,256 | 0 |
  | Qwen3.5 | 248,320 | 248,077 | 243 |
  | Qwen3-VL (text) | 151,936 | ~151,669 | ~267 |
  | gpt-oss | 201,088 | 200,019 | 1,069 |
  | GLM-4 / Z1-0414 | 151,552 | 151,343 | 209 |
  | Gemma 4 | 262,144 | 262,144 | 0 |

  Padding rows can hold live, nonzero values. Zero rows are not safe either: they give logit 0, which wins whenever
  every real logit is negative.
  - Rule: a *baseline mask* that admits only `[0, V_tok)`, minus ids that must never be sampled, is ANDed into
    every other mask. A grammar mask can then never resurrect a padding id.
  - **Do not ban `pad_token_id` by name.** In several checkpoints it *is* an EOS id: GLM `pad_token_id = 151329`
    (`<|endoftext|>`, an EOS), gpt-oss `199999` (`<|endoftext|>`, in its EOS list), Qwen3.5-27B `248044`
    (`<|endoftext|>`, in its EOS list). Banning it removes a stop token. Only the range `>= V_tok` is banned.
  - The certified greedy head must restrict its candidates in the same way. Its screen must skip rows `>= V_tok`,
    or prove they can never win.
- **Softcapping.** Gemma 4 applies `l = cap * tanh(l / cap)` with `final_logit_softcapping = 30.0` (verified in the
  E2B and 31B `config.json`), *before* the sampler. Llama 3, Qwen3.5, gpt-oss and GLM-4/Z1 have none (`null`).
  tanh is monotone, so:
  - argmax and any top-k *set* are unchanged, and greedy, including the certified head, may skip the softcap
    entirely;
  - but probabilities change, so a sampled path must apply the softcap before temperature, penalties, softmax,
    top-p and min-p. Applying it only to the top-k survivors is exact, because it is elementwise.
  - Penalties and softcap do not commute. The model fixes the order: softcap, then sampler.

### 2. Every item of the guide's list: semantics and exact formulas

**Greedy.** `argmax_i l_i`. This is the correctness and benchmark mode (the dashboard uses greedy). It is
deterministic up to reduction order: a change of dtype or kernel flips near-ties. The certified head already does
this. Keep it as the fast path when `T == 0` and no penalties, bias or grammar are active. Penalties and bias change
the argmax, so with them the head must either apply them to its bounds (§4.4) or fall back to dense logits.

**Temperature.** `l_i <- l_i / T`. It preserves order, so it commutes with top-k but **not** with top-p, min-p's
*mass*, typical, ε or η. llama.cpp's `temp_ext` adds dynamic temperature (only when `dynatemp_range > 0`):
- `T_dyn = min_t + (max_t - min_t) * (H / H_max)^exp`
- `H` is the entropy; `H_max = log(n_candidates)`.

**Top-k** (Fan et al. 2018). Keep the `k` largest logits and set the rest to `-inf`. `k <= 0` or `k >= V` means
off.
- Engine defaults: llama.cpp 40, HF 50, vLLM 0 (off), mlx-lm 0 (off).
- Implementations:
  - threshold form: find `kth = k-th largest`, mask `l < kth`;
  - mlx-lm: `argpartition(-l, kth=k-1)`, then masks everything past position k (no full sort);
  - llama.cpp CPU: `std::partial_sort` for small k, otherwise a bucket histogram then a sort inside buckets;
  - llama.cpp Metal: a radix select with exactly-k output and lowest-index tie-breaking (§4.3).
- Ties at the k-th value: the threshold form keeps all ties, which can be more than `k`; the radix-select form keeps
  exactly `k`, lowest ids first. Pick one convention, document it, and test it.

**Top-p / nucleus** (Holtzman et al. 2020). Keep the smallest prefix of tokens, sorted by descending `p`, whose
cumulative mass reaches `p_top`.
- The token that crosses `p_top` is **kept**. Implementations:
  - HF / vLLM: sort ascending, drop where `cumsum <= 1 - p`;
  - llama.cpp: stop when `cum >= p && i + 1 >= min_keep`, keeping the boundary token;
  - mlx-lm: a full `mx.sort` of the row, then a cumulative sum from the top.
- Always keep at least one token (`min_keep >= 1`). `p >= 1` means off.
- Cost: the naive version sorts V. llama.cpp partial-sorts only the top 256 first when there are more than 1024
  candidates, and falls back to a full sort only if those 256 don't reach `p`.

**Min-p** (Nguyen et al., ICLR 2025, arXiv:2407.01082). Keep `{i : p_i >= min_p * p_max}`.
- In the log domain this is `l_i >= l_max + ln(min_p)`: no softmax and no sort, a single max then a compare
  (llama.cpp's unsorted fast path; mlx-lm `apply_min_p`; vLLM's `min_p` kernel).
- The paper applies temperature **before** min-p (§3.4). Recommended `min_p` 0.05–0.1 (llama.cpp default 0.05).
- Min-p after temperature tests `l_i/T >= l_max/T + ln(min_p)`, i.e. `l_i >= l_max + T*ln(min_p)`. So "before or
  after temperature" changes the set. The two camps differ (§3).

**Repetition penalties.**
- *Repetition* (CTRL, Keskar et al. 2019, HF form): for every token present in the history,
  `l = l < 0 ? l * r : l / r` (sign-aware; `r > 1` penalizes). It applies once per distinct token, not per count.
  - HF and vLLM include **prompt + output** tokens.
  - llama.cpp uses a ring of the last `penalty_last_n = 64` *accepted* tokens (default `penalty_repeat = 1.0`, off).
  - mlx-lm uses the last 20 (`repetition_context_size`; presence and frequency also default to 20).
- *Frequency / presence* (OpenAI semantics, range [-2, 2]): `l -= count * f + (count > 0) * pr`.
  - vLLM counts **generated tokens only**.
  - llama.cpp counts within its `last_n` window.
  - mlx-lm: `presence` subtracts once per distinct token in the window; `frequency` once per occurrence.
- *DRY* (llama.cpp): penalty `= mult * base^(repeat_len - allowed_len)` on the token that would extend a repeated
  sequence. Defaults: base 1.75, allowed 2, last_n 64, sequence breakers `\n : " *`, multiplier 0 (off).
- Known bug: penalizing a stop token that appears in the prompt or history can make the model unable to stop.
  Exempt EOS/EOG ids from penalties, or at least test it.

**No full-vocabulary sort.** Do top-k first, then top-p, min-p or typical on the `k` survivors. Both keep a prefix
of the probability-sorted list, so the result differs only in renormalization:
- top-p computed *after* masking to top-k uses the renormalized mass, so it is at least as strict.
- llama.cpp's default chain does exactly this: top_k, then typ_p, top_p, min_p.

When `top_k` is off (the vLLM and mlx-lm defaults), you need a sort-free top-p (§4.5) or a top-K' candidate stage
that proves the nucleus fits inside K' (§4.1).

**Top-nσ** (Tang et al. 2024, arXiv:2411.07641).
- `M = max l'`, `σ = std(l')` over the vocabulary (`l' = l/T`); keep `l'_i >= M - n*σ`. Default `n = 1.0`
  (llama.cpp default `top_n_sigma = -1`, off).
- The kept set is temperature-invariant (Theorem 4), because M and σ both scale by 1/T.
- Cost: one fused pass for max, mean and M2 (Welford / Chan merge across threadgroups), then a compare. No softmax,
  no sort.
- llama.cpp computes it over non-`-inf` logits only. Apply your masks before it, and exclude masked entries (and
  padding) from σ.

**Typical sampling** (Meister et al., TACL 2023, arXiv:2202.00666).
1. `H = -Σ p log p`.
2. Score `s_i = |-log p_i - H|`.
3. Sort ascending by `s` and keep the smallest prefix whose mass reaches `τ`.

This needs a sort by a non-logit key, so it is CPU-tail territory (§4.8). Of the engines surveyed, only llama.cpp's
CPU chain and HF implement it.

**ε / η sampling** (Hewitt et al., Findings of EMNLP 2022, arXiv:2210.15191).
- ε: keep `p_i > ε` (suggested ε ≈ 3e-4 to 9e-4).
- η: `η = min(ε, sqrt(ε) * exp(-H))`, keep `p_i > η`.
- Both keep at least `min_tokens_to_keep` (HF `EpsilonLogitsWarper` / `EtaLogitsWarper`).
- Both are O(V) with one softmax plus an entropy reduction. GPU-friendly, no sort.

**Logit bias / banned tokens.** `l_i += bias_i` (sparse list). `-inf` bans.
- `ignore_eos` as a ban = bias `-inf` on every EOG id (llama.cpp builds `logit_bias_eog` from `llama_vocab_is_eog`).
  The CLI section chooses between "ban" and "don't stop" semantics; only "ban" touches the sampler.
- Model "suppress tokens" also go here (llama.cpp merges them into the same logit-bias sampler).
- Bias is additive, penalties are multiplicative, so they don't commute. vLLM's GPU sampler orders bias, then
  penalties, and says so in a code comment.

**Constrained / grammar decoding.** A matcher (pushdown automaton over a CFG or JSON schema) answers "which ids are
legal next" after each committed token. The answer is a **bitmask** (`ceil(V/32)` uint32 words) applied as `-inf`.
- It **must be applied before** top-k, top-p and min-p. Otherwise illegal tokens consume top-k slots and nucleus
  mass.
- The mask commutes with temperature (`-inf/T = -inf`).
- Libraries: xgrammar (C++ core), llguidance (Rust; llama.cpp's `%llguidance` grammars), outlines-core, llama.cpp's
  own GBNF engine.
- llama.cpp's cheap trick (`common_sampler_sample`, `grammar_first = false`, verified):
  1. apply the reasoning-budget sampler, then the chain, unconstrained;
  2. check *only the chosen token* against the grammar (valid iff its logit is not `-inf` after the grammar);
  3. only if it is rejected, reload the logits, apply budget + grammar *before* the chain, and resample.

  Most steps then never build a full mask.
- The mask for step N+1 depends on token N, so it is computed **at commit, not at launch**. Two designs:
  - **synchronous** (simple, default): grammar requests run the loop without pipelining;
  - **late mask** [design]: split the decode step into forward and sampler tail. Encode forward N+1 before
    committing token N, as usual. After the commit, the host computes the mask, writes it into a shared buffer and
    then encodes (or releases, via an `MTLSharedEvent` the tail's command buffer waits on) the sampler tail. The
    GPU waits only when "commit + mask" takes longer than the forward. Needs a timeout: if the mask is late, run the
    tail with the baseline mask and **discard** that step's token (it was sampled unconstrained; re-run the step).
    Keep GPU-side waits on host events short; long waits risk GPU watchdog / backgrounding problems on iOS
    [unverified on Metal].
- Other rules:
  - Compile grammars off the critical path and cache them; a large tool schema can take a long time and much memory
    to compile [book claim, not measured].
  - When the mask admits no token and the matcher is in an accepting state, the generation is complete. A dead end
    in a non-accepting state is an error.
  - Always intersect with the baseline (padding) mask.

**Copy back only the top-k candidates.** The GPU reduces the row to `(id, logit)` pairs for the top K' (e.g. 64 or
256). With unified memory, "copy back" just means reading a few hundred bytes from a shared buffer after a wait. The
CPU then runs any exotic sampler on K' items in microseconds: typical, η, XTC, DRY, mirostat, grammar check.
- Exact only if the chain begins with `top_k <= K'`, or if the mass outside K' is provably irrelevant to the filter
  (e.g. top-p when the K' mass already reaches `p`).
- Also return `logsumexp` of the full row, so the candidates' probabilities are true probabilities, not
  renormalized ones.
- Cost: it needs a GPU-to-CPU wait per token, so it is incompatible with one-step-ahead pipelining.
- llama.cpp's backend sampling (PR #17004, merged 2026-01-04, `-bs/--backend-sampling`, default off) supports this
  split: backend samplers can either select the token (only the id is copied back) or only filter, leaving
  filtered logits/probs for CPU samplers. It is disabled when a grammar or a reasoning-budget sampler is active.

**Gumbel-max trick.** `argmax_i (l_i/T + G_i)` with `G_i = -log(-log U_i)` and `U_i ~ U(0,1)` i.i.d. is an exact
sample from `softmax(l/T)`.
- Exponential-race form: `argmax_i p_i / E_i` with `E_i = -log U_i ~ Exp(1)`. vLLM's older sampler did
  `q.exponential_(); probs.div(q).argmax()`, "instead of torch.multinomial because torch.multinomial causes CPU-GPU
  synchronization".
- Why it is the right GPU primitive:
  - no softmax, no normalization, no CDF, no prefix sum;
  - one elementwise op fused into one argmax reduction;
  - `-inf`-masked tokens stay `-inf`.
- MLX's `mx.random.categorical` is Gumbel-max, but unfused: it materializes a V-sized Gumbel array, adds it, then
  runs a separate argmax (`mlx/random.cpp` `categorical_impl`). FlashInfer's `sampling_from_logits` and vLLM's
  `gumbel.py` fuse noise and argmax in one kernel; lokinfer should too (§4.7).
- Uniform construction matters (§5).

**Avoid the per-token GPU-to-CPU sync** (launch step N+1 before reading token N). This needs the sampler *in the
graph*, so the token stays on the GPU and feeds the next step's embedding. lokinfer's `Executable::runAsync` and
ticket `wait` already support this, and STT has an opt-in pipelined decode (`LOKINFER_STT_PIPELINE=1`, Mac gain
~1–3 % per step). Details and hazards are in "The Generation Loop" §8.

**Also in the ecosystem, not in the guide's list** (low priority; CPU-tail candidates):
- XTC (removes all above-threshold tokens except the least likely one, with probability `xtc_probability`);
- mirostat v1/v2 (llama.cpp: replaces the whole chain with temperature + mirostat);
- adaptive-p (llama.cpp; a final selector that replaces `dist`);
- top-H (HF, between temperature and top-k).

**Model defaults (`generation_config.json`, verified 2026-11).** The "chat" mode samples with these unless the user
overrides them (E2E Pipeline Configurable imports them):

| model | T | top_k | top_p | notes |
|---|---|---|---|---|
| Llama 3.2 Instruct | 0.6 | – | 0.9 | `do_sample: true` |
| Qwen3.5-27B | 0.6 | 20 | 0.95 | small Qwen3.5 (0.8B–9B) ship no generation_config; use the model card's values |
| Gemma 4 (E2B, 31B) | 1.0 | 64 | 0.95 | |
| gpt-oss-20b | – | – | – | `do_sample: true` only; engine defaults apply [model-card values unverified] |
| GLM-4 / Z1-0414 | – | – | – | none in generation_config; Z1 model card: T 0.6, top_p 0.95, top_k 40 |

### 3. Order of operations: the engines disagree

| Engine (source, verified 2026-11) | Order |
|---|---|
| llama.cpp `common_sampler_init` default | logit_bias (incl. suppress tokens) → penalties → DRY → top_n_sigma → top_k → typ_p → top_p → min_p → XTC → **temperature** → dist (greedy when T = 0). The reasoning-budget sampler runs before the chain; grammar by rejection (§2). |
| mlx-lm `make_logits_processors` + `make_sampler` | logit_bias → repetition → presence → frequency → `logprobs = l - logsumexp(l)` → top_p → min_p → XTC → top_k → `categorical(logprobs * 1/T)` (**temperature last**) |
| HF `_get_logits_processor` | repetition penalty, no-repeat-ngram, bad words, min_length / min_new_tokens, … → **temperature** → top_h → top_k → top_p → min_p → typical → ε → η → softmax → multinomial |
| vLLM GPU model runner (main; the old `vllm/v1/sample/sampler.py` is gone) | fp32 copy → logit_bias → penalties → bad words → custom processors → thinking-budget forcing ("last so no stage can overwrite the forced end marker") → **temperature** → min_p (log domain) → top_k/top_p → Gumbel |
| vLLM v0.11 (historical) | allowed ids / bad words → min_tokens → logit_bias → penalties → (greedy shortcut) → temperature → min_p → top_k/top_p → exponential race |

Two camps:
- **Temperature first:** HF, vLLM, and the min-p and top-nσ papers.
- **Temperature last:** llama.cpp and mlx-lm. Here top-p and min-p see the T=1 distribution.

With the same knob values the two camps give different distributions. Consequences for lokinfer:
1. The default order should be temperature-first (paper semantics), with `sampler.order = "llama_cpp"` (and
   `"mlx_lm"`) as options so statistical tests can match each reference exactly.
2. Penalties and bias always come before temperature and truncation. The grammar or baseline mask comes before any
   counting filter. Forced tokens (reasoning budget) come after every other logit edit.
3. Document `min_keep` and boundary conventions per filter.

### 4. GPU implementation on Metal

Sizes: `V` = 128,256 (Llama 3), 151,936 (Qwen3-VL), 151,552 (GLM-4/Z1), 201,088 (gpt-oss), 248,320 (Qwen3.5),
262,144 (Gemma 4).
- A row is 0.5–1 MB fp32. One streaming pass at M2 Max bandwidth (~400 GB/s) is ~1.5–3 µs, *if the whole chip
  reads it*.
- **At batch 1 the sampler's cost is dispatch count, synchronization, and parallelism, not bytes.** One threadgroup
  runs on one GPU core (M2 Max has 38). A one-threadgroup-per-row kernel (MLX's `arg_reduce.metal`, llama.cpp's
  Metal top-k) is the right shape for many rows and the wrong shape for one: it reads at one core's bandwidth.
  Split the row across threadgroups.

#### 4.1 Recommended architecture

The sampler is an optional *graph tail* behind `sampler.in_graph`. The knob table (E2E Pipeline Configurable) lists
it as default **false**; flip the default to true for GPU decode only once the pipelined == synchronous tests pass.
The forward graph stays unchanged, so forward tests and benchmarks are unaffected. Its parameters are **data, not
shape**: a small param buffer holds:
- `T`, `top_k`, `top_p`, `min_p`, `nsigma`, `seed`, `min_tokens`;
- the GPU-side counters `pos` and `n_generated` (incremented by the graph, never written by the host mid-flight);
- bias offsets;
- flags.

One compiled graph then serves every request, as captured-graph samplers do by passing `max_k` and `min_top_p` as
batch-wide inputs. Paths:

1. **Greedy path** (exists): the certified head, giving an id on the GPU.
2. **Sampled path, common chain** (bias, penalties, softcap, temperature, top-k, top-p, min-p, top-nσ, then
   Gumbel), fully on the GPU, giving an id on the GPU, so pipelining works. Kernels:
   - **K1, row pass (many threadgroups, fused into the head epilogue or separate):** per-threadgroup partials over
     a vocab tile, with bias, penalties (§4.6), softcap and temperature applied while reading:
     - max and `Σexp(l - local_max)` (online-softmax pair);
     - mean and M2 for σ (only if top-nσ);
     - a coarse radix histogram of the order-preserving keys (§4.3), for candidate selection.
   - **K2, candidate compaction (many threadgroups):** after a tiny merge of the histograms picks the bucket
     boundary `b` with `count(key >= b) >= K'`, every threadgroup appends `(key, id)` pairs with `key >= b` to a
     candidate buffer through one device atomic counter.
   - **K3, finish (one threadgroup):** merge `l_max` and `logZ` (and σ), sort the candidates by `(value desc, id
     asc)` (bitonic in threadgroup memory; the sort makes the result independent of append order), keep the exact
     top K', then:
     - if `top_k <= K'` and no exotic filter is set: apply top-p, min-p and top-nσ thresholds on the sorted items
       using the *full* `logZ`;
     - Gumbel-argmax over the survivors (noise keyed by token id, §5);
     - write the id.
   - **Fallback** when `top_k` is off (or `> K'`) and the nucleus does not fit inside K' (`mass(top K') < top_p`):
     a sort-free threshold search over the whole row (§4.5), then a full-row fused Gumbel-argmax with the threshold
     as mask (§4.7). Detect the need on the GPU, so no host round trip: either always run a cheap kernel that exits
     early, or use indirect dispatch.
3. **Exotic path** (typical, η/ε when not on the GPU, XTC, DRY, mirostat, grammar by rejection): copy back the
   top-K' `(id, logit)` pairs plus `logZ`, then a CPU tail (§4.8). This is synchronous.

#### 4.2 Reduction building blocks on Metal

- **Vectorized streaming reads.** Each thread loads several elements per iteration (`float4`, or `N_READS = 4` as in
  MLX's `arg_reduce.metal`) before folding them, so more loads are in flight. The `(value, index)` update is a
  loop-carried dependency; without unrolled loads a SIMD-group keeps one load in flight.
- **SIMD-group argmax with lowest-index ties**, no shuffle loop: `m = simd_max(v); i = simd_min(v == m ? idx :
  UINT_MAX)`. Then one value per SIMD-group into threadgroup memory, one more SIMD-group reduction.
- **Online-softmax merge** of partials `(m1, s1)`, `(m2, s2)`: `m = max(m1, m2)`,
  `s = s1 * exp(m1 - m) + s2 * exp(m2 - m)`. Variance partials merge with Chan's formula.
- **Cross-threadgroup combine.** Two options:
  - a second small dispatch (always correct: the dispatch boundary orders memory). Cost: a few µs of GPU time per
    extra dispatch at batch 1 [measure];
  - a single dispatch where the *last* threadgroup to finish (device atomic counter) does the combine. On Metal this
    needs MSL 3.2's `coherent(device)` buffers plus `atomic_thread_fence(mem_flags::mem_device,
    memory_order_seq_cst, thread_scope_device)`. Without `coherent(device)`, stores were reported not visible
    across threadgroups on M1 (Apple forums). Use it only with a stress test.
- **Avoid 64-bit atomics** for packed `(value, index)` argmax. The official feature tables list 64-bit atomics as
  Apple9+ (M3/A17 and later); community tests (and Dawn's Metal backend) report that Apple8 (M2, A15/A16) runs
  64-bit `atomic_max`/`atomic_min` only, with no returned value and no compare-exchange; M2 Max is Apple8. Two-stage
  SIMD reductions don't need them. If you ever do pack: order-preserving float key in the high 32 bits and
  `~index` in the low 32 bits gives "max value, lowest index".
- **MPS:** `MPSMatrixFindTopK` is limited to `k <= 16` (Apple's API docs; PyTorch MPS `topk` hit the same limit).
  Not a basis.

#### 4.3 Top-K' selection: radix select (concrete design)

Order-preserving key: `u = as_type<uint>(x); u = (u & 0x80000000) ? ~u : (u | 0x80000000)`. Larger float →
larger uint; `-inf` sorts below every finite value; map NaN to the `-inf` key first.

**llama.cpp's Metal top-k (`kernel_top_k_f32_i32` in `ggml-metal/kernels/argsort.metal`, verified)**, one
threadgroup per row:
1. Four passes over the row, 8 bits each (shift 24, 16, 8, 0). Each pass zeroes a 256-bin
   `threadgroup atomic_uint` histogram, counts keys whose already-fixed high bits match `prefix`, then the first
   SIMD-group scans the bins top-down: each lane sums 8 bins, `simd_prefix_exclusive_sum` gives the running count,
   and `simd_ballot` + `ctz` finds the lane whose range crosses the `desired` count. Append that bucket to `prefix`
   and subtract the count above it from `desired`.
2. After 4 passes, `prefix` is the exact key of the k-th largest value.
3. **Deterministic compaction**: each SIMD-group owns a contiguous chunk; lanes count elements above and tied with
   the threshold; SIMD prefix sums give each lane its output slots; elements are written at ranks that do not depend
   on scheduling. When more ties exist than remaining slots, ties are ranked in column order, so the **lowest
   indices** win. Output: exactly k ids, ordered by column within groups, **not** sorted by value.

lokinfer's batch-1 version: the same algorithm, but spread across threadgroups (K1 histogram of the top 8–11 bits,
K2 compaction, K3 exact select/sort on the small candidate set), because one threadgroup reads at one core's
bandwidth. If the bucket at the boundary is huge (flat distributions), K3 runs further radix passes on the candidates
only. Cap the candidate buffer; overflow falls back to the full-row multi-pass radix.

Alternatives, for reference: per-threadgroup local top-K' lists merged with a bitonic merge (simpler, but each
threadgroup does a K'-sized sort); AIR top-k (adaptive radix, the CUDA reference design).

#### 4.4 Fusing into the LM head: a "certified top-k" head [design]

The certified argmax head screens rows with a low-bit copy that gives a per-row bound, then rescores the possible
winners exactly. The same certificate generalizes to **top-k**. A row is provably outside the top-k if its upper
bound is below the k-th largest *lower* bound among the rescored rows. So:
1. Screen.
2. Pick candidates whose upper bound is at least the k-th best lower bound.
3. Rescore them exactly.
4. Take the exact top-k.

If the chain starts with `top_k` (llama.cpp default 40; Qwen3.5 recommends 20, Gemma 4 64), then top-p, min-p,
temperature, softcap and Gumbel only ever need those k exact logits, plus the normalizer for absolute probabilities.

The normalizer `logZ` needs all rows. The screen's approximate logits give `Z` within known bounds. This matters
only if you report logprobs or use absolute thresholds (ε/η). Top-p and min-p computed *after* top-k renormalization
don't need it at all.

Penalties and bias: apply them to the bounds as well; they are per-token shifts known before the screen. In flat
distributions the candidate set grows, so fall back to dense when it exceeds a cap. Expected gain: sampling at the
certified head's cost, instead of the dense head plus a sampler. Measure the candidate-count distribution on real
chats first.

#### 4.5 Sort-free top-p (threshold search)

- **Radix / histogram select over mass** (AIR top-k; FlashInfer `top_p_renorm_probs`): as §4.3, but accumulate
  `exp(l - l_max)` per bucket instead of counts, and look for the bucket where the cumulative mass from the top
  crosses `p * Z`. 3–4 passes. Deterministic *if* the per-bucket float sums use a fixed reduction order (per
  threadgroup partials, then a fixed-order merge; never float atomics).
- **Pivot search** (Qrita: Park, Kim, Cheung, Stoica, arXiv:2602.01518, "High-performance Top-k and Top-p Algorithm
  for GPUs using Pivot-based Truncation and Selection"; the default Triton top-k/top-p sampler in vLLM):
  - Gaussian σ-truncation first: estimate mean and σ of the row, take only the outliers above `mean + z·σ` into a
    small buffer, which bounds the work at O(n);
  - a *quaternary* pivot search (three pivots per pass) on the truncated set, which halves the iteration count of
    a binary search;
  - duplicate handling (snap pivots onto actual values; track the minimum value above `low` and the maximum at or
    below `high`) so the output matches a stable sort-based top-k/top-p exactly, i.e. deterministic.
  - Reported: up to 1.4× E2E serving throughput and half the memory vs SGLang/FlashInfer kernels (abstract; full
    paper not read).
- **Dual-pivot rejection sampling** (FlashInfer blog, 2025-03-10): sample by inverse transform under the current
  `low` pivot, then test the sampled token against the top-k/top-p condition; each rejection at least halves the
  range. Sort-free, but float prefix sums are non-associative, so the result depends on hardware order, and there is
  no deterministic candidate set. Not the lokinfer default, where reproducibility is wanted.
- **At batch 1 on Metal**, every search iteration is a full-row pass plus a cross-threadgroup reduction, so prefer
  the top-K' path. A top-p nucleus is usually much smaller than V: about 41 tokens at `p = 0.9` and 203 at
  `p = 0.95` on one Llama-3.2-1B context, but 2,995 at `p = 0.99` (book 1 measurement). With `K' = 256` the
  fallback is rare but must exist.

#### 4.6 Penalty state on the GPU

To keep pipelining with penalties, the counts must be updated **in the graph**:
- `counts[V]` (uint16 or uint32);
- for windowed repetition (llama.cpp `last_n`), a ring of the last `n` ids.

The decode graph's sampler tail does:

```
counts[tok_prev] += 1
if window: counts[ring[head]] -= 1; ring[head] = tok_prev; head = (head + 1) % n
```

Then it applies the penalties only to tokens with `count > 0`. A dense pass over V is fine at batch 1 (fused into
K1's read); a sparse list of ≤ n entries is cheaper.

Prompt tokens: HF and vLLM repetition includes the prompt, so initialize `counts_prompt` at prefill. Frequency and
presence (vLLM) count output only, so keep two arrays, or a bit for "seen in prompt".

Pipelined engines that update counts host-side lag by one step: under overlap the just-sampled token is not yet in
the counts. lokinfer avoids it with in-graph state, and the pipelined == synchronous test (Loop §14) catches any lag.

`min_tokens`: while `n_generated < min_tokens`, mask every stop id to `-inf`. The GPU reads `n_generated` from its
own counter, so no host value is needed.

#### 4.7 Fused Gumbel + argmax kernel

Each thread reads its logits (vectorized, §4.2):
1. Apply masks (baseline, bias, penalties, softcap and temperature if not already done).
2. Compute `g = l/T + gumbel(seed, pos, id)` in registers (the noise is never materialized, unlike MLX's
   `categorical`).
3. Keep `(best_g, best_id)`.
4. Reduce: SIMD-group, then threadgroup, then the cross-threadgroup combine (§4.2).

Ties go to the lowest id. Guard `T` with a floor (1e-6) or route to greedy. vLLM's `gumbel_noised_argmax` and
FlashInfer `sampling_from_logits` both fuse noise into the argmax. When running on the K' survivors only (§4.1 K3),
key the noise by *token id*, not by candidate slot, so the draw equals the full-row draw bit for bit.

#### 4.8 The CPU tail (exotic samplers, grammar)

The GPU emits the top-K' `(id, logit)` pairs sorted, plus `logZ` (and `H` if typical or η needs the full entropy:
`H = logZ - Σ p_i l_i`, one more fused sum in K1). The CPU then runs:
- grammar check, llama.cpp style: walk the candidates in sampled order, accept the first legal one; if none of K'
  is legal, compute the full mask on the CPU and re-run the GPU tail with the mask;
- typical, η, XTC, DRY, mirostat;
- the final draw with the same counter RNG (§5).

This path is synchronous per token. Expected overhead on M2 Max: one wait (tens of µs of idle) plus a few µs of CPU
[estimate; measure].

### 5. Seeded, counter-based RNG

Use a **stateless counter-based** generator keyed by `(seed, absolute position, token id)`, not a stateful stream.
Then:
- the noise for a given (request, position, token) is identical no matter how the steps were pipelined, chunked,
  retried or batched;
- the CPU reference sampler can regenerate *bit-identical* noise. GPU and CPU then pick the *same token* (barring
  fp32 near-ties in `log`), which turns many sampler tests from statistical into exact;
- interrupt-and-continue and speculative verification stay consistent. vLLM keys noise by `(seed, pos, token_id)`
  with murmur3 (and salts `pos` with a constant for draft-model draws, so draft and target noise differ);
  FlashInfer uses Philox with `(seed, offset)`; SGLang's seeded path hashes `(seed, position, col)`.

Choices:
- **murmur3-style hash** (what vLLM uses): mix `seed_lo`, `seed_hi`, `pos`, `token_id` with the murmur3 32-bit mix,
  finalize with `fmix32`. Cheapest; statistically adequate for sampling.
- **Philox4x32-10** (Salmon et al., SC'11; Random123): 128-bit counter, 64-bit key, 10 rounds; multipliers
  `0xD2511F53`, `0xCD9E8D57`; key bumps `0x9E3779B9`, `0xBB67AE85`; MSL has `mulhi()` for 32×32 high words;
  counter = `(token_id, position, domain, 0)`, key = seed. One call gives 4 uniforms (4 consecutive ids).
- **Threefry-2x32** (MLX: `random.metal`, JAX-style key splitting).

Uniform to float, open interval (0, 1):
- `u = (r + 0.5) * 2^-32` from a 32-bit integer `r`. vLLM converts the two 16-bit halves separately and adds them,
  so the result is the correctly rounded fp32 value and the small-`u` end keeps full 32-bit resolution.
- **Caveat:** in fp32, `(r + 0.5) * 2^-32` *rounds to 1.0* for the largest `r` (fp32 has 24 mantissa bits). Clamp
  `1 - u` to at least `2^-24` (vLLM clamps to `5.96e-8`), or arrange the formula so `u → 1` is the losing side.
- `u = 1` in `-log(-log u)` gives `+inf` Gumbel, so that token always wins: a real bias. `u = 0` gives `-inf`,
  harmless for argmax but NaN-prone if the logit is `-inf` too.
- Precision where the winner is decided: the large-noise tail. vLLM computes `G = -log(-log1p(-u))`, so the
  winning tail comes from `u → 0`, where fp32 is fine, and evaluates `log1p(-u)` with a degree-8 series for
  `u < 0.25` (no backend `log1p` needed). Torch's `exponential_` and cuRAND return (0, 1], so other engines patch
  the ends (FlashInfer scales by `1 - FLT_EPSILON`; SGLang clamps `log u` in fp64).

Seed policy:
- `seed = -1` means draw a random seed per request and **report it**, so any sampled output can be replayed.
- llama.cpp: `LLAMA_DEFAULT_SEED` means a random seed from `random_device`; `std::mt19937` per sampler; its `dist`
  sampler does one uniform `* sum` with a single-pass cumulative scan.
- mlx-lm's sampler uses MLX's global key state (`mx.random.seed`), a stateful stream: replaying requires the same
  number of draws.

### 6. Cost at batch 1, and where the sync goes

- Compute is noise. Book-1 measurements on PyTorch/MPS, Llama-3.2-1B, V = 128k: greedy 0.26 ms, top-k 1.58 ms,
  top-p 1.80 ms per call. That is mostly dispatch overhead, against a ~20 ms step.
- A fitted cost model (vLLM sampler on an A6000, quoted in book 1): `cost ≈ fixed + rows × passes × V × 4 B / BW`,
  with passes ≈ 2.8 (greedy), 12.7 (sample), 23 (top-k), 76 (top-p via sort).
- Serial-extraction top-k kernels (pull one maximum k times) cost linear in k and almost flat in V. Discriminator:
  sweep k at fixed V. Radix select is flat in k.
- **The sync is the cost.** `argmax().item()` per token was measured at 0.69 ms/token (3.3 % of a 21 ms step) in
  book 1's profile. lokinfer's own number: one GPU graph call has ≈ 94 µs of fixed overhead (runtime.md, M2 Max).
  So a separate sampler *graph call* would cost more than the sampler. Fuse it into the decode graph, and keep it to
  ≤ 3 extra dispatches.
- On iPhone the per-commit idle is larger (runtime.md: `gpu.early_commit`; the phone's GPU sat idle 2.4–3.4 ms per
  decode step with a too-short first segment). Pipelining is worth more there; measure it.
- Thermal/power trade-off: idle-free decode uses up the power budget sooner, and the clock steps down after
  sustained load (speech-to-text.md). Benchmark long decodes, not just short ones.

### 7. Pitfalls with their symptoms

| Symptom | Likely cause |
|---|---|
| Endless `!` or token-0 spam | NaN logits (fp16 overflow upstream, `0×inf` mask), or temperature 0 divided through instead of routed to greedy |
| Sampled text "dumber" than reference at the same knobs | Order mismatch (temperature-first vs temperature-last), or top-p in f16/bf16 |
| Output contains odd tokens / ids ≥ tokenizer size | Padding rows not masked; grammar mask not intersected with baseline |
| Never stops | Stop id penalized by repetition penalty; `pad_token_id` banned although it is an EOS id (GLM, gpt-oss, Qwen3.5); `ignore_eos` leaking; incomplete EOG set (Loop §4) |
| Same seed, different text between runs | Stateful RNG advanced by a different number of draws (pipelined vs sync, retries); fix with counter-based keys |
| Same seed, same text at every position of a flat distribution | Noise not keyed by position (the same `u` vector every step); passes per-step marginal tests |
| Sampled == greedy always | Fast-math removed the `-inf` mask path, or `T` floor too low → overflow → NaN → argmax fallback |
| Top-k keeps > k tokens | Ties at the threshold (document it), or threshold computed on stale (pre-penalty) logits |
| GPU and CPU reference pick different tokens with the same seed | Noise keyed by candidate slot instead of token id; `u` rounded to 1.0; tie-break not "lowest id" in the combine stage |
| Grammar violations under pipelining | Mask computed at launch instead of commit; a late-mask timeout whose unconstrained token was kept |

### 8. Tests

The general sampler test catalogue (llama.cpp and HF unit tables, order-of-operations tests, distribution test
parameters, seeded determinism, triage rule) lives in "General guidelines for writing tests → Sampler tests". This
list adds what is specific to the GPU design above:

- **Exact unit cases:** top-k=2 over `[5, 4, -100, -100]` → support exactly {0, 1}; top-p=0.6 over p =
  `[0.5, 0.3, 0.2]` → {0, 1} (crossing token kept); min-p log-domain == prob-domain on random rows; top-nσ set
  unchanged under `T` ∈ {0.5, 1, 2}; softcap leaves argmax/top-k sets unchanged; `ignore_eos` / `min_tokens` mask
  exactly the EOG set; padding ids never in support; the pad id that is an EOS stays sampleable; NaN row → error in
  debug.
- **Radix select vs reference:** exact top-K' *sets* (and the tie rule) on ~1000 random rows of each real V,
  including rows with massive ties (all equal, a block of equal maxima), `-inf` blocks, and one finite value.
- **GPU vs CPU, same noise:** the scalar C++ reference regenerates the counter-RNG noise. Supports must match
  exactly; tokens must be identical, except where `|g_best - g_second| < 1e-5` (log those).
- **Survivor draw == full-row draw:** the K3 path (Gumbel on K' survivors) and the full-row fused kernel with the
  same mask give the same id for the same `(seed, pos)`.
- **Distribution:** χ² goodness of fit on toy distributions (peaked, flat, long tail, masked entries), plus total
  variation `½Σ|O/N - p|` and the worst per-bin `|z|`. State the test's power next to each PASS (e.g. with
  N = 100k you resolve ~0.5 percentage-point shifts on mid-probability bins; a PASS rules out only shifts above the
  power). Zero samples outside the support (exact check).
- **Independence across positions:** marginal tests cannot catch noise reused across positions. Draw at many
  positions with one seed on a flat distribution and check the sequence is not constant / not periodic, and that
  pairs of consecutive draws are uncorrelated (χ² on the 2-D contingency table).
- **Determinism:** same seed → same tokens across pipelined vs synchronous, in-graph vs CPU tail, chunk sizes, and an
  interrupt/continue.

### 9. Benchmarking the sampler

Tools and docs (start at "Profiling and optimization: tools and docs to use FIRST" at the top of this doc): per-kernel time of the head / sampler kernels `prof-lokinfer run`; head vs MLX
`bench/external/ab_gpu_time.py head | certhead`; host-side cost `prof-lokinfer overhead` and `sample` (CPU stacks).


- **Microbench**, per V ∈ {128,256; 151,552; 201,088; 248,320; 262,144} and settings {greedy, T only, top-k 40,
  top-p 0.95 (no top-k), top-k + top-p + min-p, penalties on}:
  - GPU time from `MTLCommandBuffer.gpuStartTime/gpuEndTime`, or counter sample buffers;
  - plus host wall per call;
  - time-based warm-up, ≥ 30 runs, median.
- **References:**
  - llama.cpp's CPU chain (`common_sampler_sample` on a fixed logits row) and its backend sampling path
    (`--backend-sampling`; the Metal `kernel_top_k_f32_i32` radix select is the kernel to beat for top-k);
  - mlx-lm `make_sampler` (compiled) on an `mx.array` row, with `mx.eval` timing;
  - PyTorch MPS (vLLM-style ops).

  Report µs/token and as a % of TPOT.
- **E2E:** TPOT(greedy) vs TPOT(sampled) on the same prompt, using `ignore_eos` + fixed length. Compare token
  *counts* first: sampled runs differ in length, and a longer generation is not a slower sampler.

### Sources (Sampler)

- llama.cpp `common/common.h` (defaults, default chain), `common/sampling.cpp` (chain construction, grammar
  rejection, reasoning budget, backend-sampling gating), `src/llama-sampler.cpp`,
  `ggml/src/ggml-metal/kernels/argsort.metal` (`kernel_top_k_f32_i32`): https://github.com/ggml-org/llama.cpp ;
  backend sampling PR #17004: https://github.com/ggml-org/llama.cpp/pull/17004
- vLLM GPU sampler (`vllm/v1/worker/gpu/sample/sampler.py`, `gumbel.py`, `min_p.py`), Triton top-k/top-p
  (`vllm/v1/sample/ops/topk_topp_triton.py`): https://github.com/vllm-project/vllm ; v0.11 sampler:
  https://github.com/vllm-project/vllm/tree/v0.11.0/vllm/v1/sample ; MRV2 design:
  https://github.com/vllm-project/vllm/blob/main/docs/design/model_runner_v2.md
- FlashInfer sorting-free sampling: https://flashinfer.ai/2025/03/10/sampling.html ;
  https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/sampling.py
- SGLang sampler: https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/sampler.py
- mlx-lm `sample_utils.py`: https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/sample_utils.py ; MLX
  `mlx/random.cpp` (`categorical_impl`), `mlx/backend/metal/kernels/random.metal`, `arg_reduce.metal`:
  https://github.com/ml-explore/mlx
- HF logits processors and order (`generation/utils.py` `_get_logits_processor`, `logits_process.py`):
  https://github.com/huggingface/transformers
- HF model files (generation_config / config): meta-llama Llama-3.2-1B-Instruct (via unsloth mirror),
  Qwen/Qwen3.5-27B, Qwen/Qwen3.5-4B, google/gemma-4-E2B-it, google/gemma-4-31B-it, openai/gpt-oss-20b,
  zai-org/GLM-4-9B-0414, zai-org/GLM-Z1-9B-0414 (fetched 2026-11-29)
- Papers: nucleus arXiv:1904.09751; top-k arXiv:1805.04833; min-p arXiv:2407.01082; top-nσ arXiv:2411.07641; typical
  arXiv:2202.00666; ε/η arXiv:2210.15191; CTRL arXiv:1909.05858; Qrita arXiv:2602.01518 (abstract read)
- Philox: Salmon et al., "Parallel Random Numbers: As Easy as 1, 2, 3", SC'11
- Metal: feature set tables https://developer.apple.com/metal/feature-sets ; 64-bit atomics on Apple8
  https://developer.apple.com/forums/thread/848400 ,
  https://dawn.googlesource.com/dawn/+/b620b2fe514a5ee2e6a2d924fd998c514019da87 ; MSL 3.2 device coherence
  https://developer.apple.com/forums/thread/756663 , https://developer.apple.com/forums/thread/771118 ;
  `MPSMatrixFindTopK` k ≤ 16: https://discuss.pytorch.org/t/issue-topk-16-raises-error-on-mps/164180
- Book 1 ch. 8 and 15 (MPS measurements; cost model quoted there); lokinfer `docs/runtime.md`,
  `docs/speech-to-text.md`, `models/llama3/model.py`.

## The Generation Loop

Scope: the loop around template, tokenizer, model and sampler: one request in (messages or raw text), a stream of
text deltas and a final result out. Text Templates owns rendering and the reasoning/channel parser; the Tokenizer
section owns the incremental detokenizer's byte rules; the KV section owns prefix reuse and snapshots; the CLI
sections own flags, stats print-out and Ctrl+C UX. This section owns the order of operations, the commit/rollback
rules, stop handling, pipelining, cancellation and the per-step measurement.

### 1. The full loop

```
request(messages, params)
 → render chat template (+ generation prompt; thinking on/off)   [Text Templates]
 → tokenize (no double BOS)                                      [Tokenizer]
 → prefix-match against the KV's id list → prefill only the new suffix   [KV]
 → chunked prefill: chunks of C tokens (lokinfer PREFILL_CHUNK = 2048 today, mlx-lm's default is also 2048; iPhone
   may want 512–1024 for peak memory); the LM head only on the last chunk's last row; the last chunk's graph ends
   with the sampler tail → token 0 on the GPU
 → decode loop (pipelined, §8) until a stop condition (§4)
 → finalize: flush stop matcher + detokenizer, report finish_reason + stats
```

**Two lists, one invariant** (check it in debug builds every step):
- `kv.ids` = the ids whose K/V (or recurrent-state update) has been *written by a completed or in-flight step*.
  `kv.len == len(kv.ids)`; the position passed to the next step equals `kv.len`.
- `out.ids` = the committed output ids (what the user sees, before the stop cut).
- At the top of each iteration: `kv.ids == prompt_ids + out.ids[:-1]` in the synchronous loop (the last committed
  token has not been fed yet), and `kv.ids == prompt_ids + out.ids` with one step in flight in the pipelined loop.

Every off-by-one in this area violates this invariant. Its symptom: the first reply token is fine and the second is
nonsense.

### 2. Per-request state machine and commit/rollback rules

```
IDLE → RENDERED → PREFILLING → DECODING ⇄ (FORCING) → DRAINING → FINISHED
                       ↘ (error at any point) → DRAINING → FINISHED(error)
```

- **PREFILLING:** chunks run; the request is not cancellable mid-chunk (cancellation is checked between chunks; a
  chunk is tens of ms).
- **DECODING:** one iteration = `wait(token n) → [launch n+1] → commit(token n)` (§8).
- **FORCING:** a run of forced ids (reasoning-budget close, harmony headers) is appended without sampling and fed
  as one multi-token chunk (§10).
- **DRAINING:** no new launches; wait for every launched step; then finalize. Always passes through here, so no
  buffer or KV slot is reused while a GPU step still reads it.

`commit(token)` does, in this order: (1) append to `out.ids`; (2) channel parser on the id (Text Templates);
(3) stop-id check (§4) → finish without emitting the id's text; (4) detokenizer (§5) → stop-string matcher (§6) →
emit (§7); (5) length / context / repetition checks.

Rollback rules (all are "set a length", no data movement for full-attention KV):

| event | `out.ids` | `kv.ids` | recurrent / SWA state |
|---|---|---|---|
| EOS id committed | EOS not in content; keep it in `out.ids` for stats only | keep the EOS if a step fed it (pipelined): templates usually start the next render with exactly that id (`<|eot_id|>`, `<|im_end|>`, GLM's `<|user|>`) | same; if the next render differs there, restore the end-of-prompt snapshot (KV section) |
| stop string cut inside token t | keep tokens before t (and t's text up to the cut in content) | the prefix matcher on the next turn decides; no eager truncation needed | snapshot restore if the next render diverges |
| interrupt | keep the in-flight token (§9) | as fed | as fed |
| discard policy (`--interrupt drop`, regenerate) | drop the reply | truncate to the reply start | restore the end-of-prompt snapshot |
| step error | drop the failed step's token | truncate to the last completed step | restore snapshot |

Prefix matching on ids makes either keep-or-discard policy correct by construction; never assume the cache is right,
verify by matching ids.

### 3. Threading model (lokinfer recommendation)

- **One engine thread** owns the model, the KV, GPU submission and the loop: launch, wait, detokenize, stop-check,
  emit. Detokenization and stop matching are µs-scale at batch 1 (book-1 demo measured 0.03 ms per 32 tokens for
  detokenize + callback). Inline is correct; it runs *while the GPU runs step n+1*, so it costs nothing (§8).
- **Front-end thread(s):** stdin/readline, signal handling. Ctrl+C stores to atomics and nothing else; a signal
  handler must be async-signal-safe (see CLI Tool: Chat).
- **Output:** inline `fwrite` + `fflush` per delta for the CLI (µs, three orders of magnitude below a decode step).
  For a slow consumer (pipe to a pager, a network socket, the iPhone UI thread), put a **bounded** SPSC queue
  between the engine and a writer thread (§11).
- Production engines put detokenization on separate threads or processes only because at large batch the host work
  exceeds the GPU step. That doesn't apply here.
- The Python API: if the loop stays in Python, per-step Python overhead lands directly in TPOT. Keep the loop in
  C++ (the CLIs need it anyway) and expose a generator / callback to Python.

### 4. Stop conditions

Checked at **commit** of each token. vLLM's `check_stop` order (verified): the tokenizer's EOS id → `stop_token_ids`
→ length (`num_tokens >= max_model_len` or `num_output_tokens >= max_tokens`) → `min_tokens` gate → repetition
detection; its source notes that the order matters for `min_tokens`. In lokinfer `min_tokens` is enforced in the
sampler (stop ids masked), so the commit-time order is:

1. **EOS / EOG set** (token ids; a set, never a single id). The per-model sets and the loader rule
   (`generation_config.eos_token_id ∪ config.eos_token_id (or text_config) ∪ id(tokenizer_config.eos_token)`, plus a
   per-family override table) are in Text Templates; verified 2026-11-29 against the HF files:
   - Llama 3.x: 128001, 128008, 128009.
   - Qwen3.5: 248046 `<|im_end|>`, 248044 `<|endoftext|>` (the 0.8B–9B checkpoints have no generation_config and
     their config.json lists only 248044, so the override table must add 248046).
   - Gemma 4: 1 `<eos>`, 106 `<turn|>`, 50 `<|tool_response>` (generation_config; config.json omits 50).
   - gpt-oss: 200002 `<|return|>`, 200012 `<|call|>`, 199999 `<|endoftext|>`. **`<|end|>` (200007) is NOT a stop**:
     it ends one message (e.g. the analysis channel) and the model continues with
     `<|start|>assistant<|channel|>final…`. Stopping on it cuts every answer after the reasoning.
   - GLM-4 / Z1-0414: 151329 `<|endoftext|>`, 151336 `<|user|>`, 151338 `<|observation|>`.

   Record *which* stop id fired: `<|call|>` (gpt-oss) and `<|tool_response>` / `<|observation|>` mean "tool call" to
   the caller. Log the resolved set at load.
2. **Stop strings** (user-provided): matched on detokenized content (§6), content cut before the match unless
   `include_stop_str_in_output`.
3. **max_tokens:** `n_generated == max_tokens`. In a pipelined loop, do not launch a step whose token could only
   exceed the limit (mlx-lm `generate_step`: `if n != max_tokens:` gates the next launch).
4. **Context full:** `kv.len + 1 > capacity` (or the model's max position). llama.cpp's server stops by default
   (`ctx_shift` off). Context shifting changes semantics; don't do it by default. If no `max_tokens` is given, this
   is the only bound; an `ignore_eos` benchmark must still respect it.
5. **Multi-token stop sequences** (a stop marker with no single id, e.g. a text marker that tokenizes to several
   ids): match on the id suffix with a lookback of `len(seq) - 1` ids, or treat it as a stop string. When several
   tokens are committed at once (forced runs, later speculative decoding), check every position and stop at the
   *first* terminating one, exactly as one-at-a-time decoding would.
6. **Repetition detection** (optional, off by default): vLLM's `repetition_detection` ends a request with
   `FINISHED_REPETITION` when the output's tail is `min_count` back-to-back copies of a block of
   `min_pattern_size..max_pattern_size` tokens. Useful for thinking models that loop verbatim at low temperature.
   For reasoning loops, a better action than stopping is forcing the reasoning close (§10). Thresholds must be high
   (a real loop is long; normal text repeats short blocks): validate on saved outputs before enabling, and offer a
   log-only mode.
7. **Grammar complete** (if constrained): the mask is empty and the matcher is accepting.
8. **Cancellation** (§9).
9. **Reasoning budget** (§10) is not a stop. It forces tokens, then continues.

`finish_reason` values: use the CLI's table (CLI Tool: Decode): `eos` (EOS id or grammar complete), `stop` (stop
string), `length` (max_tokens), `context` (context full), `interrupt`, `error`, plus `tool_call` (a tool-call stop id
or a parsed tool call; add it to the CLI table) and `repetition` (if detection is on). Map to OpenAI strings only at
an API boundary (`eos`/`stop` → `"stop"`, `length`/`context` → `"length"`, `tool_call` → `"tool_calls"`).

### 5. Incremental UTF-8-safe detokenization

The byte rules (raw bytes per id, hold back an incomplete UTF-8 tail of ≤ 3 bytes, `skip_special_tokens`
semantics, Gemma 4's decoder having no leading-space `Strip`) are in the Tokenizer section ("Decode and streaming
detokenization"); lokinfer's `lk::speech::StreamDecoder` (byte hold-back) already implements them. Here: the state
machines and the loop-side rules.

**Per tokenizer type:**

| tokenizer | detokenizer | state |
|---|---|---|
| byte-level BPE (Llama 3, Qwen3.5, Qwen3-VL, gpt-oss, GLM) | byte buffer: append the id's bytes; emit the longest complete-UTF-8 prefix | `pending` (≤ 3 bytes) |
| SentencePiece-style BPE with byte fallback (Gemma 4) | byte buffer: `<0xHH>` → one byte, else piece bytes with `▁` → space; no first-space strip | `pending` |
| older SPM with `Strip` / `Metaspace(prepend_scheme)`, WordPiece | offset re-decode (below) | ids window, `prefix` text |

**Byte buffer** (default; O(new bytes) per step): check only the last ≤ 4 bytes for a lead byte (`110xxxxx` needs 2,
`1110xxxx` 3, `11110xxx` 4), as llama.cpp's server `validate_utf8` does. Malformed sequences (a lone continuation
byte, a lead byte followed by a non-continuation): emit U+FFFD for the bad byte(s) immediately; hold back only a
*valid-so-far* prefix.

**Offset re-decode** (HF `tokenizers` `DecodeStream`, verified on main; vLLM's fast incremental detokenizer wraps
it):
- state: `ids` (the window), `prefix` (text of `ids[:prefix_index]`), `prefix_index`; `DecodeStream::new(prompt)`
  seeds the window with prompt ids so the first generated token's leading space and merges resolve against real
  context (vLLM seeds with the last 5 prompt ids, `INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET`);
- step: append ids; `decoded = decode(ids)`; if `len(decoded) <= len(prefix)` or `decoded` ends with U+FFFD →
  emit nothing; else `new = decoded.strip_prefix(prefix)` — if `decoded` does **not** start with `prefix`, it fails
  with "Invalid prefix encountered" (a later token re-normalized earlier text; vLLM resets its stream on this error,
  vLLM #17448) — emit `new`, drop the ids before `prefix_index`, `prefix = decode(ids)`, `prefix_index = len(ids)`;
- weaknesses: a legitimately generated U+FFFD stalls emission until a later token; two decodes per step. A
  variant classifies the decode result as "ends in a partial character" from the bytes instead of testing for
  U+FFFD (no stall), and slices at the largest char boundary `<= len(prefix)` instead of failing.

**End-of-stream tail** (generation ended mid-character: max_tokens or cancel cut a multi-byte sequence). Two
policies, both legitimate; this was a contradiction between sections and is resolved as an option:
- *parity* (the existing `StreamDecoder::flush` contract: "concatenating every push() and flush() equals
  Tokenizer::decode of all ids", i.e. the tail becomes U+FFFD like HF's one-shot decode) — use for tests against HF;
- *drop* (the response stays valid UTF-8; nothing can complete the character) — use for chat UI.

  Knob [design]: `detok.partial_tail = replace | drop`, default `replace` in decode/bench mode, `drop` in chat. Record
  the dropped byte count in verbose stats.

**`clean_up_tokenization_spaces`** (verified): Llama 3.x `tokenizer_config.json` sets it `true`; Gemma 4 leaves it
unset. Current transformers (main, 2026) *ignores* it for BPE fast tokenizers with a warning ("destructive for BPE: it
strips spaces before punctuation") unless an explicit override flag is set; older transformers 4.x applied it (`" ,"`
→ `","`, `" n't"` → `"n't"`, …). lokinfer never applies it; reference texts from HF must be produced with
`clean_up_tokenization_spaces=False` (the HF test suite does this too), or the comparison depends on the
transformers version.

**What not to copy:**
- HF `TextStreamer` re-decodes the whole cache each call (O(n²)) and holds text until a space or newline (except CJK),
  so it delays deltas.
- mlx-lm's `NaiveStreamingDetokenizer` is also O(n²) per line.
- The book-1 demo's hold-back is a no-op: it calls `decode([id])`, which already returns a `str` with U+FFFD, and
  `str.encode().decode()` never raises, so nothing is ever held. Its stream test compares the stream with itself.

### 6. Stop strings: exact matching with offsets

**Where it sits:** ids → channel parser (special ids by id; Text Templates) → detokenizer (content channel only,
specials skipped) → **stop matcher** → emit. Stop strings match the *content* channel by default; reasoning text may
legitimately mention the stop string [design choice; vLLM matches the whole detokenized output before reasoning is
parsed]. Special-token stops belong in the EOS id set, never in stop strings, because skip-special makes them
invisible in text.

**Algorithm (byte-level KMP with hold-back)** [design, following the semantics below]:

```
state per pattern k: m_k = length of the longest suffix of the text seen so far that is a proper prefix of
                     pattern k (KMP failure function; Aho-Corasick for many patterns)
held   = bytes not yet emitted (always a suffix of the text)
emitted_bytes = byte count already handed to the sink

feed(bytes):
  for each byte b at absolute offset o:
    advance every m_k with b (KMP)
    if some m_k == len(pattern k):            # completed at o
      cut = o + 1 - len(pattern k)            # absolute start of the match
      pick, among patterns completed at this same o, the earliest start (longest);
      emit text[emitted_bytes : cut] (+ the pattern if include_stop_str_in_output)
      finish(stop, matched = k, cut_offset = cut); return
  release = len(text) - max_k m_k              # keep only what can still begin a match
  emit text[emitted_bytes : release]; emitted_bytes = release
finish(eos | length | ...): emit everything held (no match can complete any more)
```

Rules (vLLM `check_stop_strings`, verified; the KMP hold-back semantics are the same):
- **The match that completes earliest wins** (matches one-token-at-a-time streaming even when several tokens arrive
  at once). Ties at the same end: vLLM breaks them by stop-list order; lokinfer takes the earliest start. The
  previous version of this section said "earliest start wins"; that contradicts streaming and the Testing section,
  and is fixed here.
- A completed match releases the text before it, even if that text began another, still-open partial match.
  Example, stop `"ab"`, chunks `"a"`, `"a"`, `"b"`: the first `"a"` is held; the second rules it out (next byte not
  `"b"`), so the first is released and the second held; `"b"` completes the match; the cut is before the second
  `"a"`.
- Byte-level matching of a valid UTF-8 pattern inside valid UTF-8 text can only match at character boundaries (UTF-8
  is self-synchronizing), so byte KMP is safe. Run it on the detokenizer's emitted (complete-character) text.
- Hold back only while stop strings exist; with none, hold-back must be zero (a test). Hold-back delays at most
  `max(len(stop)) - 1` bytes by a token or more; that is by design, not a latency bug.
- The simple alternative (vLLM): after appending `n` new characters, `text.find(stop, len(text) - n - len(stop) + 1)`
  per pattern, and hold back `max(len(stop)) - 1` characters at all times (`stop_buffer_length`) when streaming.
  llama.cpp's server holds only a *partial* match (`string_find_partial_stop`). mlx-lm's `TextStateMachine` (in
  `generate.py`, verified) is a character-level Aho-Corasick automaton (fail links) that holds back the current node
  depth and handles stop words, `<think>` and tool-call markers in one machine.
- A stop string that appears inside the prompt is irrelevant: only generated text is searched. With `min_tokens`,
  search only text after token `min_tokens`.

**Offsets.** Keep, for every committed token, `byte_end` in the content stream. A match at byte `c` maps to the token
containing `c` (binary search on `byte_end`, as vLLM does with `bisect_left`). Uses: report `n_generated` up to that
token in usage/stats; the history/KV policy (§2); `--verbose` prints id → bytes → emitted.

### 7. Streaming deltas contract

Callback / generator interface (C++ and Python):

```
on_delta(Delta{ text: utf8 (non-empty), channel: content | reasoning | tool, token_index_range })
on_finish(Finish{ reason, stop_id_or_string, n_prompt, n_cached, n_generated, timings })
```

- **Concatenation identity:** `Σ content deltas == final content`, and the final content equals an *independent*
  full decode of the committed ids with the same special-token policy and `clean_up_tokenization_spaces=False`,
  minus the stop cut. This identity is a test.
- A step may emit zero text: held bytes, a special token, held stop prefix. Never send empty deltas.
- One delta may contain several tokens' text (coalescing). Consumers must not assume one token per delta.
- Thinking / harmony: the channel parser (Text Templates) sits between ids and detokenizer. Qwen `<think>` /
  `</think>` are non-special added tokens (Qwen3.5: 248068 / 248069; Qwen3-VL: 151667 / 151668), so they survive a
  skip-special decode and must be parsed by id; Gemma 4 `<|channel>` / `<channel|>` (100 / 101) and every gpt-oss
  harmony marker are special; GLM-Z1's `</think>` is plain multi-token text (match on text with hold-back). Reasoning
  goes out on `channel = reasoning`; the CLI prints it dimmed or hides it.

### 8. One-step-ahead pipelining

#### 8.1 Mechanics

The token stays on the GPU. Step n+1's input buffer is step n's output buffer (lokinfer: `runAsync` + ticket
`wait`; "the GPU runs calls in submission order, so a later call can take an earlier call's output"). A ring of
2 token buffers is enough at depth 1; positions come from a GPU-side counter or a per-step slot, never a host write
into a buffer a queued step still reads.

```
launch prefill_last_chunk → tok_buf[0]                        # sampler tail in graph; produces token 0
n = 0
loop:
    if may_launch(n + 1):                                     # max_tokens / context: exact, no waste
        launch decode(pos = P + n, in = tok_buf[n % 2]) → tok_buf[(n+1) % 2]   # feeds token n, makes n+1
    tok_n = wait_and_read(tok_buf[n % 2])                    # blocks only if the GPU is behind
    commit(tok_n)                                             # overlaps the GPU's step n+1
    if finished: break
    n += 1
drain: wait for the launched-but-unconsumed step before reusing the KV / buffers
```

At most one step is in flight beyond the token being committed. (The previous version of this pseudo-code launched
two steps ahead: one before the loop and one per iteration before reading, so every stop wasted two steps.) This is
the same shape as mlx-lm `generate_step` (verified): `next_y = _step(y); mx.async_eval(next_y)` before
`yield y.item()`, and `if n != max_tokens` gates the launch; vLLM's async scheduling and SGLang's overlap scheduler do
the same at batch scale, with placeholder / "future" token ids resolved on the GPU.

Note: with Metal's `inflight = 2` command buffers and early commit, the host can already encode step n+1 while step
n runs; pipelining adds that the host does not wait for token n before encoding n+1.

#### 8.2 Hazards at stop

- **Wasted step.** When token n is EOS (or a stop string completes, or cancellation arrives), step n+1 is already
  running. It feeds token n (writes its K/V at position `P + n`) and samples token n+1.
  - Its K/V write is *useful* in the common case: the next turn's render starts with that same id (§2 table), so
    keep it in `kv.ids` and the next prefix match extends through it. When the next render differs at that id
    (gpt-oss renders the sampled `<|return|>` as `<|end|>`; a stop string cut), the prefix matcher re-prefills from
    there: one token for attention KV; for recurrent / SWA state, the end-of-prompt snapshot (forward-pass section
    "Host gaps between steps", KV section).
  - Its sampled token n+1 is discarded (vLLM drops the in-flight output of finished requests the same way).
  - Cost: one step of GPU time at the end of each answer. Not part of TPOT (measured on emits), but it delays the
    *next* request's prefill by up to one TPOT. For the multi-turn benchmark scenario, either wait the step out
    (included in turn-2 TTFT, which is honest) or make it cancellable. Measure which it is.
  - Predictable last steps launch nothing: `max_tokens`, context full, and a forced-run end are known before launch.
- **Penalty and grammar state.** Anything the step n+1 sampler reads must already include token n: GPU-resident
  counts updated in-graph, yes; host-updated state, no (one-step lag). Grammar requests run synchronously or with
  late masks (Sampler §2).
- **Forced tokens under pipelining** (reasoning-budget close, §10). When the budget fires at token n, step n+1 is
  already running without the close. Commit the forced ids right after token n (as the synchronous loop would),
  mark step n+1's *sampled token* for discard, but keep its K/V (it fed token n, which stands). Then feed the forced
  ids as one multi-token chunk and resume sampling. Output then matches the synchronous loop exactly (test it).
- **Reading the token too early.** With unified memory the CPU can read the buffer at any time. Always read after
  the ticket's completion (`wait`), never by polling memory.
- **Buffer reuse.** Never let the CPU write an input buffer a queued step still reads. lokinfer's `runAsync`
  requires GPU-memory inputs and untouched outputs until `wait`. Respect it for position / param buffers too.
  Allocate every per-step buffer at warm-up: a first-use allocation inside the loop stalls the GPU.
- **Errors.** A GPU failure in step n+1 surfaces at its wait. Before freeing or truncating anything on an error
  path, wait for (or synchronize) every launched step, so no in-flight step reads memory the error path releases.
  Then map to `error`.
- **Silent fallback.** Count pipelined vs drained iterations (§13). A loop that "supports" pipelining but runs
  synchronously because of one condition (grammar, a host-side sampler, a disabled knob) looks correct and is slower;
  the counter is the only way to notice.

#### 8.3 Evidence and engine practice (Llama 3 port research, 2026-11-29)

- "The Gap Is the Loop" (NeurIPS 2026 workshop; base M4, 8B): a synchronous loop idles the GPU ~6 % per step, partly
  because the waiting CPU core downclocks; launching step n+1 before reading token n removed 95 % of that idle time
  (+9-12 % decode). Light background load made *synchronous* decode faster (cores stayed clocked), so benchmarks that
  time a synchronous loop misreport interference.
- Core AI's pipelined engine (apple/coreai-models `CoreAIPipelinedEngine.swift`) keeps **3** steps in flight: the
  input token is bound to the previous step's sampler output buffer, positions come from buffers pre-filled with
  `0..maxCtx-1`, logits are f16, and the sampler is a separate MPSGraph submission whose completion callback delivers
  the token (>= 2 command buffers per token). Its sequential engine is much slower: **an E2E adapter must use the
  pipelined engine**, or Core AI is under-reported (lokinfer's recorded Core AI decode rows are synchronous calls).
- mlx-swift-lm checks cancellation before launching the next step: launching after the app went to the background
  faulted with `kIOGPUCommandBufferCallbackErrorBackgroundExecutionNotPermitted`. On iOS, check background state
  before every launch and drain on entering the background.
- llama.cpp still waits on every token, even with `--backend-sampling` (the token returns to the host and the next
  inputs are written from the host). ExecuTorch's runner is fully synchronous with detokenization on the critical path.
- vLLM measured no batch-1 latency gain from async scheduling on CUDA, because CUDA graphs already hide the host. On
  Metal, replay loses (+3-4 %, forward-pass section), so pipelining is the only host-hiding mechanism.
- **Commit granularity changes under pipelining** [design, to A/B]: early commit / commit growth exist because a
  synchronous call leaves the GPU queue empty. With a step always queued, one command buffer per step may win. Keep
  separate config keys for the pipelined loop (`decode.pipeline.commit`).
- **Block, don't spin, while waiting in the pipelined loop** [design, to measure]: the host has a full step of slack;
  lokinfer's 2 ms spin-before-block heats a P-core every token, and heat costs GPU clock on the phone.
- TPOT floors for these models (bytes per decode token / measured bandwidth): 8B 14.35 GB (certified head) - 15.01 GB
  (dense head), M2 Max measured 364-375 GB/s -> 38.3-41.3 ms; lokinfer's 40.3 ms is at the floor. 1B 2.14-2.47 GB,
  iPhone 18 Pro Max measured ~112 GB/s -> 19.1-22.1 ms; lokinfer's 19.9 ms is ~96 % of it. **The E2E TPOT race is
  therefore won or lost on host gaps, long-context attention and thermals, not on GEMV speed.**

### 9. Cancellation protocol

The CLI behavior (one Ctrl+C stops the answer, two exit; `--interrupt keep|drop`) is specified in CLI Tool: Chat.
Engine-side protocol:
1. The handler only sets `cancel` (atomic). The loop checks it once per iteration, after `commit` (latency ≤ one
   step), and between prefill chunks.
2. On cancel: launch nothing new; the in-flight step completes; **its token is committed** through the normal commit
   path (stop checks still apply: if it is an EOS id, finish as `eos`). This keeps KV and history consistent and is
   what CLI Tool: Chat specifies. (The Testing section's interrupt test says "the in-flight pipelined step is rolled
   back"; that contradicts CLI Tool: Chat. Keep-the-token is chosen here; the test text should follow.)
3. Finalize: release held stop-string bytes (no match can complete), flush the detokenizer with the chat policy
   (`drop` partial character), finish with `interrupt`.
4. History: `keep` (default) leaves the partial reply as an assistant message. The next render closes it with the
   end-of-turn token; the prefix matcher reuses KV up to the last fed reply token and prefills the end-of-turn
   marker plus the new turn (llama.cpp's `need_insert_eot` does the same). `drop` truncates to the reply start (and
   restores the snapshot for recurrent / SWA state). The cache then equals what a fresh prefill of the rendered
   history would give, up to numerical noise: the "interrupt-continue == fresh prefill" test.
5. Exit: drain the GPU first; never exit with command buffers in flight (on iOS that has caused aborted command
   buffers).
6. Remote (iPhone, LokiHost): `CANCEL(request_id)` message and client-disconnect both reach the same `cancel` flag;
   a dropped connection alone does not stop GPU work.
7. Watchdog (optional): a per-token stall timer ("time since last token", not request lifetime) detects hung GPU
   work; on fire, finish with `error`.

### 10. Reasoning-budget cutoffs and loop breaking

When a thinking model (Qwen3.5 `<think>`, GLM-Z1, gpt-oss analysis channel, Gemma 4 thought channel) has spent
`budget` reasoning tokens:
- **Forced-text method** (Qwen3 quickstart): stop sampling and *append* a fixed string, then `</think>\n\n` (Qwen:
  "Considering the limited time by the user, I have to give the solution based on the thinking directly
  now.\n</think>.\n\n"). Then continue normal decoding for the answer.
  - Run the forced ids as a **small prefill chunk** (one multi-token graph call), not one decode step per forced
    token. Under pipelining, see §8.2 "forced tokens".
  - Forced ids are streamed like generated text (on the right channel) and count against `max_tokens`.
  - On the next turn the template strips thinking content of past turns, so the prefix match diverges there.
    Expected.
- **Logit-forcing method** (llama.cpp reasoning-budget sampler, applied before the chain; vLLM thinking-budget state,
  applied last "so no stage can overwrite the forced end marker"): once the budget is hit, force the end marker id(s)
  through the sampler with a one-hot mask. In-graph compatible: budget counter + forced-token table as graph data.
- **gpt-oss:** end the analysis message by forcing `<|end|><|start|>assistant<|channel|>final<|message|>` [design;
  check the harmony spec for exact tokens].
- **Gemma 4:** force `<channel|>` (101) [design].
- **Loop breaker** [design, optional]: a verbatim-loop detector on the reasoning section only (the same tail-period
  check as vLLM's repetition detection, §4) that forces the reasoning close instead of ending the request. Use high
  thresholds (e.g. ≥ 3 back-to-back copies and a floor of ~2k repeating tokens), a log-only mode to measure fire
  rates on saved outputs first, and stop the request if the *answer* then loops too.
- `max_tokens` counts reasoning + answer (OpenAI semantics). Offer `reasoning_budget` separately. Benchmarks run with
  thinking off (guide).

### 11. Backpressure

The decode loop is the producer, with its period fixed by the GPU (5–30 ms). Consumer costs: terminal write µs; SSE
flush µs–ms; iOS UI update on the main thread ms, and it can stall on layout.

- Never block the GPU loop on the consumer inside a step.
- Use a bounded queue; when full, coalesce deltas (concatenation is associative) rather than block.
- If the consumer is persistently slower (queue still full after coalescing), block *between* steps, which pauses
  generation, rather than growing memory. Count the blocked time in `emit.backpressure_wait`, so it is never
  confused with model time.

### 12. Host-side idle-gap sources, and how to measure them

GPU idle between decode steps is lost throughput. Sources at batch 1 on Apple GPUs:
1. Per-call runtime overhead (lokinfer: ≈ 94 µs per GPU graph call on M2 Max). Hidden by pipelining; removed only by
   fewer calls or by ICB / replay (which loses 3–4 % on Apple, forward-pass section).
2. The synchronous GPU→CPU token read (`.numpy()` / `.item()`) plus Python per-step work (`greedy_dec` does this
   today). Removed by the pipelined loop in C++.
3. Command-buffer commit granularity: the GPU can't start until the first segment is committed (`gpu.early_commit`;
   iPhone measured 2.4–3.4 ms idle per step with a 2-kernel first segment).
4. Host work after reading token n, before launching n+1: detokenize, stop strings, emit, logging. Fixed by
   launching *before* this work (§8.1 order).
5. Allocation on first use of a new shape (first long prompt, first grammar row, first wider forced chunk).
   Pre-size at warm-up.
6. Residency unwiring after idle: macOS unwires an idle residency set after ~1 s (`gpu.keep_alive_s`; the first call
   after a 5 s pause cost 96 vs 48 ms). This hits TTFT of a chat turn typed after a pause.
7. GPU clock ramp: the first call after idle pays a ramp-up, and sustained load drops the clock (speech-to-text.md).
   Keep the warm-up protocol identical across engines.
8. Terminal / UI blocking and GC pauses (Python).

**Measurement:**
- *Device side:* per command buffer, `gpuStartTime` / `gpuEndTime` (or Metal System Trace in Instruments).
  `gap_n = start(n+1) − end(n)`. Report p50 / p90 of gaps and Σgaps / wall. This is the ground truth, independent of
  host timers.
- *Host side:* the phase book (§13). When host phases and device gaps disagree, trust the device and profile the host
  path directly.
- Use `prof-lokinfer` for the per-step breakdown; clocks pinned per the repo's power rules.

### 13. Instrumentation: per-phase timing names and counters

One vocabulary, used by `--dump-stats`, the dashboard and the profilers (the stamps `t_submit … t_last_emit` and the
TTFT/TPOT formulas are defined once in CLI Tool: Decode → "Stats: the measurement points"; this table only adds the
per-step phases):

| Phase | Meaning |
|---|---|
| `e2e.render` / `e2e.tokenize` / `e2e.prefix_match` | template, text → ids, KV prefix lookup (`n_cached` reported) |
| `e2e.prefill` / `e2e.prefill.chunk[i]` | prefill GPU calls (launch → wait) |
| `decode.launch` | host time to submit one step |
| `decode.wait` | host blocked on a step's ticket (device time not hidden) |
| `decode.commit` | stop checks + channel parser |
| `decode.detok` / `decode.stop_match` / `decode.emit` | the host tail per token |
| `decode.gpu_gap` | device idle between consecutive steps (from GPU timestamps) |
| `decode.wasted_step` | the in-flight step whose token was discarded at stop |
| `emit.backpressure_wait` | time blocked on the consumer |

Counters: `decode.pipelined_iters`, `decode.drained_iters` (with the reason: grammar, sampler not in graph,
knob off), `decode.forced_tokens`, `detok.dropped_tail_bytes`, `stop.held_bytes_max`.

Rules:
- Leaves nested in another phase are carved out of it, not double-billed. Report accounted % of wall; over 100 % is
  an instrumentation bug.
- Device waits are billed to the phase that blocks (`decode.wait`), never to "sampling" or "detok".
- Every reported number carries its `n`. A missing measurement is printed as absent, never as 0.

TTFT ends at the first non-empty content delta (`t_first_emit`); TPOT = `(t_last_emit − t_first_emit) / (n_out − 1)`
(CLI Tool: Decode and the dashboard section). The previous version of this section defined TPOT on token timestamps;
the emit-based definition is the one every engine adapter uses. Self-reported engine stats use other points (mlx-lm's
`prompt_tps` covers prefill + first token; its `generation_tps` divides `n + 1` tokens by the post-first-token
window, i.e. counts one token too many), so only harness stamps are compared.

### 14. Tests

The catalogue of streaming / stop / interrupt tests (texts, vLLM and HF cases, pty SIGINT test) is in "General
guidelines for writing tests → Streaming, stop and interrupt tests". Loop-specific additions:

- **streamed == full decode** against an *independent* HF decode (`clean_up_tokenization_spaces=False`, same
  skip-special policy), never the stream against itself; plus a fuzz of the detokenizer with random id sequences
  rich in multi-byte pieces and byte-fallback ids. With `detok.partial_tail = replace`, exact equality; with `drop`,
  equality up to the dropped tail.
- **Stop strings:** match spanning 2–3 tokens; inside one token with text before it; ending inside a token; the
  `"ab"` over `a, a, b` case (§6); two patterns completing at different ends (earliest end wins) and at the same end;
  multi-byte pattern; match at the first token; `include_stop_str_in_output`; zero hold-back without stop strings;
  stop string + EOS in the same step; `min_tokens` suppression; a multi-token commit (forced run) containing a match
  stops at the first one.
- **EOS set per model:** a prompt known to end with each stop id gives `eos` and no stop-id text in content; gpt-oss
  `<|end|>` must *not* stop; the Qwen3.5 small-model override (248046) is present; `ignore_eos` runs to `max_tokens`;
  context full gives `context`.
- **pipelined == synchronous:** greedy ids bit-identical over ≥ 512 tokens; seeded sampling identical (counter RNG);
  with penalties on (catches a one-step penalty lag); with a forced reasoning close at a fixed token; `kv.ids` equal
  after stop. Also assert `decode.drained_iters == 0` in the pipelined run (no silent fallback).
- **Wasted-step accounting:** after an EOS stop in pipelined mode, `kv.ids` ends with the EOS id, the next turn's
  prefix match covers it (Llama 3, Qwen3.5), and for gpt-oss diverges exactly at that position.
- **interrupt-continue == fresh prefill:** interrupt at token k (injected by callback, never a timer), continue with a
  new user turn, compare against a fresh process that prefills the same rendered history: greedy ids identical,
  logits within the usual tolerance (top-k overlap check). Same for max_tokens stop then continue; stop-string stop
  then continue; reasoning-budget forced end. For Qwen3.5 (recurrent layers), repeat with `--interrupt drop` to
  exercise the snapshot restore.
- **Chunked prefill invariance:** chunk sizes {64, 512, 2048, whole} give identical greedy continuations (near-tie
  tolerance).
- **Error path:** inject a failure in step n+1; no buffer freed before the drain, `kv.ids` truncated to the last
  completed step, finish `error`, next request succeeds.
- **Stress:** Ctrl+C at random points (during prefill, during the wasted step, during a forced run); no leaked
  command buffers, no deadlock, invariant (§1) holds.

### 15. Benchmark and profiling notes

Tools and docs (start at "Profiling and optimization: tools and docs to use FIRST" at the top of this doc): runtime overhead / gaps between command buffers `prof-lokinfer overhead` (`--ab` for settings),
first-call latency after idle `prof-lokinfer idle-gap`, per-kernel table `prof-lokinfer run`, E2E scenarios
`bench/e2e/run.py` (`docs/benchmarking.md` "E2E Text LLM Results"), clocks `prof-lokinfer power -- <command>`.


- E2E dashboard scenarios use greedy, thinking off, warm process, fixed real prompts (guide). Report TTFT p50, TPOT
  p50, tok/s, `decode.gpu_gap` share, wasted-step time.
- **Pipelining A/B:** synchronous vs pipelined loop. Expect small Mac gains (STT measured 1–3 %), more on iPhone where
  per-commit idle is larger; validate there. Also measure the thermal effect over long decodes. If ICB replay is ever
  on, re-measure: replay and pipelining both attack host time, and their gains do not simply add.
- **Loop overhead budget:** on the Mac, host time per token outside `decode.wait` should be ≪ 100 µs. If
  `decode.gpu_gap` p50 is above ~50 µs with pipelining on, something on the host is still serialized.
- **References at the same measurement points:** in-process harness adapters per engine (dashboard section); never
  the engines' self-reported stats.

### Sources (Generation Loop)

- mlx-lm `generate.py` (`generate_step`: `async_eval` one-step-ahead, `prefill_step_size` 2048, `max_tokens` guard,
  `clear_cache` every 256 tokens; `stream_generate` EOS check and timing; `TextStateMachine`), `tokenizer_utils.py`:
  https://github.com/ml-explore/mlx-lm/tree/main/mlx_lm
- llama.cpp server (`tools/server/server-common.cpp` `validate_utf8`, partial stop hold-back; `ctx_shift` default
  off; EOG set in `src/llama-vocab.cpp`; `ignore_eos` as EOG bias): https://github.com/ggml-org/llama.cpp
- vLLM `vllm/v1/core/sched/utils.py` (`check_stop` order, `check_sequence_repetition`), `vllm/v1/engine/detokenizer.py`
  (`check_stop_strings`: earliest completion wins, ties by list order), `vllm/tokenizers/detokenizer_utils.py`;
  async scheduling PR #19970: https://github.com/vllm-project/vllm
- HF `tokenizers` `DecodeStream` (`tokenizers/tk-encode/src/tokenizer/pipeline/mod.rs`, read 2026-11-29):
  https://github.com/huggingface/tokenizers ; HF transformers `tokenization_utils_tokenizers.py` (BPE skips
  `clean_up_tokenization_spaces`), `generation/streamers.py`: https://github.com/huggingface/transformers
- SGLang overlap scheduler (future token ids): https://github.com/sgl-project/sglang
- OpenAI harmony stop tokens: https://raw.githubusercontent.com/openai/harmony/main/docs/format.md ;
  gpt-oss generation_config: https://huggingface.co/openai/gpt-oss-20b
- Qwen3 thinking budget: https://qwen.readthedocs.io/en/stable/getting_started/quickstart.html ; logit-forcing
  variant: https://muellerzr.github.io/til/end_thinking.html
- Book 1 ch. 1, 4.4, 9, 19 (loop structure, delta contract, MPS timings; demo bugs noted above); lokinfer
  `docs/runtime.md` (runAsync, early_commit, keep_alive, inflight), `docs/speech-to-text.md` (pipelined decode A/B,
  clock behavior), `include/lokinfer/speech/tokenizer.h` (`StreamDecoder` contract).

## Text Templates

### What the template is, where it lives, who owns which part

A chat model is a completion model fine-tuned on conversations rendered in one exact textual framing. The chat template
is that framing: a Jinja2 program shipped in the checkpoint.
- It lives in `chat_template.jinja` for Qwen3.5, gpt-oss, GLM and Gemma 4.
- It lives in the `chat_template` key of `tokenizer_config.json` for Llama 3.x and Qwen3-VL.

Off-by-one whitespace in a hand-written template measurably degrades instruct models. It is the most common cause of "my
local model is dumb".

The pipeline:
- **In:** `messages + options (add_generation_prompt, enable_thinking, reasoning_effort, tools, date)` -> template
  render -> prompt segments (template vs user, see the injection policy) -> tokenizer (no extra BOS) -> ids -> prefill.
- **Out:** ids -> output parser (reasoning vs content vs tool call, on ids) -> stream decoder -> user.
- **After the turn:** the assistant message is appended to `messages` for the next render, with content and reasoning
  stored separately, in the field the template reads (table below).

Requirements:
1. lokinfer's render of every supported option combination is byte-identical to HF
   `apply_chat_template(..., tokenize=False)`, and its ids are identical to `tok(rendered, add_special_tokens=False)`
   (or to the `sanitize_control_tokens=True` ids in chat mode).
2. The reference engines used for benchmarks render the same prompt: same date, same thinking flag, same system prompt.
3. Thinking formats are supported: open / close detection, display, history handling.
4. A raw mode exists.

### Per-model template facts (verified by rendering with HF transformers 5.20.2, 2026-11-29)

Rendered one-turn prompts for `[{"role":"user","content":"Hi"}]` with `add_generation_prompt=True`:

- **Llama 3.2:**
  `<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 29 Nov 2026\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n`
  - 36 ids. The system block is always emitted, even with no system message.
  - Message content goes through `| trim`.
  - Llama 3.1 renders `26 Jul 2024` (also 36 ids).
- **Qwen3.5-9B:** `<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n` (11 ids). With thinking off:
  `...assistant\n<think>\n\n</think>\n\n` (13 ids).
- **Qwen3-VL-8B-Instruct:** `<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n` (9 ids). **-Thinking:** the same
  plus `<think>\n` (11 ids), always: `enable_thinking` is ignored.
- **gpt-oss-20b:**
  `<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\nCurrent date: 2026-11-29\n\nReasoning: medium\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|><|start|>user<|message|>Hi<|end|><|start|>assistant`
  - 68 ids.
  - A caller's system message becomes a `developer` message `# Instructions\n\n...`.
- **GLM-4-9B-0414:** `[gMASK]<sop><|user|>\nHi<|assistant|>` (6 ids). **GLM-Z1-9B-0414:** the same plus `\n<think>` (10
  ids).
- **Gemma 4 E2B / E4B:** `<bos><|turn>user\nHi<turn|>\n<|turn>model\n` (10 ids). With thinking on (17 ids):
  `<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\n...`.
- **Gemma 4 26B-A4B / 31B:** with thinking off, the generation prompt additionally ends with an empty thought channel
  `<|channel>thought\n<channel|>` (14 ids). This is the only diff from the E2B template (verified). Google's
  prompt-formatting page: the larger models "may occasionally generate a thought channel even when thinking mode is
  explicitly turned off"; it recommends "adding an empty thinking token to the prompt".

| | Llama 3.x | Qwen3.5 | Qwen3-VL | gpt-oss | GLM-4 / Z1 | Gemma 4 |
|---|---|---|---|---|---|---|
| BOS from template | yes | none | none | none | `[gMASK]<sop>` prefix | `<bos>` |
| thinking default | n/a | **on for 4B / 9B / 27B / 35B-A3B, off for 0.8B / 2B** (two template variants, verified by md5 and diff: `is false` vs `is true` test) | Instruct: none. Thinking: always | always reasons; `reasoning_effort` low / medium / high, default medium | GLM-4: none. Z1: always (`<think>` forced) | off; `enable_thinking=True` adds `<|think|>` |
| thinking kwarg | none | `enable_thinking` | none | `reasoning_effort` | none | `enable_thinking`, `preserve_thinking` |
| reasoning field read from history | none (an inline `<think>` stays as text) | `reasoning_content` (or inline `<think>` in content, split off) | `reasoning_content` | `thinking` | GLM-4: none (inline stays). Z1: inline in `content`, split on `</think>` | `reasoning` or `reasoning_content` |
| reasoning markers in output | none | `<think>` 248068 / `</think>` 248069 (non-special, single tokens). The opening tag is in the prompt; the model emits only `</think>` | `<think>` / `</think>` 151667 / 151668 | `<|channel|>analysis<|message|>...<|end|>`, then `<|start|>assistant<|channel|>final<|message|>...` | Z1: plain-text `</think>` (3 tokens); the opener is in the prompt | `<|channel>thought\n ... <channel|>` (100, "thought" 45518, 107 = `\n`, ..., 101) |
| stop ids (use the union) | 128001, 128008, 128009 | 248046, 248044 | 151645, 151643 | 200002 `<|return|>`, 200012 `<|call|>`, 199999 (`<|end|>` 200007 is NOT a stop) | 151329, 151336 `<|user|>`, 151338 `<|observation|>` | 1 `<eos>`, 106 `<turn|>`, 50 `<|tool_response>` |
| date in prompt | 3.2: `strftime_now("%d %b %Y")` if that global exists, else `26 Jul 2024`. 3.1: `26 Jul 2024` unless `date_string` | none | none | `strftime_now("%Y-%m-%d")` | none | none |
| previous reasoning in history | n/a | dropped for assistant turns before the last real user query; kept (as `<think>\nR\n</think>\n\n`) after it (tool loops) | Thinking template: same rule | analysis dropped unless the turn ends in a tool call; a final message is rendered with `<|end|>` instead of the sampled `<|return|>` | Z1: `content.split('</think>')[-1].strip()` on every message | thoughts only for turns after the last user message (or with `preserve_thinking` and tool calls); `strip_thinking` on content |
| system message | optional, merged into the date block when first; a non-first one renders in place as its own turn | must be first (else `raise_exception("System message must be at the beginning.")`); a conversation without a user message raises too | optional; non-first renders in place | the first becomes `developer` | any position, all hoisted to the top | the first (`system` or `developer`) opens the conversation; a non-first renders in place as a `<|turn>system` turn |
| tool call format (rendered history) | (not covered) | `<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>`; results in a user turn wrapped in `<tool_response>` | as Qwen3 | `<|start|>assistant to=functions.NAME<|channel|>commentary json<|message|>{"k": "v"}<|call|>`; the result is `<|start|>functions.NAME to=assistant<|channel|>commentary<|message|>...<|end|>` | `<|observation|>` turn | `<|tool_call>call:NAME{k:<|"|>v<|"|>}<tool_call|><|tool_response>response:NAME{value:...}<tool_response|>`, all inside the same model turn |

Sampling presets shipped in `generation_config.json`. These are Sampler-section inputs; apply them per mode.
- Qwen3.5-27B: T=0.6, top_k 20, top_p 0.95. Qwen3.5-35B-A3B: T=1.0, same top_k / top_p.
- Qwen3-VL Instruct: T=0.7, top_p 0.8, top_k 20. Qwen3-VL Thinking: T=1.0, top_p 0.95.
- Gemma 4: T=1.0, top_k 64, top_p 0.95.
- gpt-oss and GLM ship none.

Stop-set rule. Implement it in the model loader, with a test per model:
`stop = generation_config.eos_token_id ∪ config.eos_token_id (or text_config) ∪ id(tokenizer_config.eos_token)`, plus
a per-family override table. Never trust a single source:
- Qwen3.5-0.8B..9B ship no `generation_config.json`, and their `config.json` says only 248044 (`<|endoftext|>`), while
  the chat end is 248046 (`<|im_end|>`).
- GLM-4's `tokenizer_config.eos_token` is `<|user|>`.
- Gemma 4's `config.json` omits 50 (`<|tool_response>`, the stop after a tool call). Google's page confirms that
  `<|tool_response>` "acts as an additional stop sequence".
- Llama checks that look only at 128009 run away when the model emits 128001.

These verified ids resolve the "[unverified]" markers in Generation Loop §3. Qwen3.5 is 248046 / 248044, not the Qwen3
ids 151645 / 151643 listed there.

### Reasoning / thinking formats in detail

**lokinfer's implementation (G31E.3, 2026-12-19).** `ReasoningSplitter` (`include/lokinfer/text/reasoning.h`) works on
ids, not text: the manifest names the two marker tokens and an optional label (Gemma 4: `<|channel>` / `<channel|>`,
label `thought\n`; Qwen3.x: `<think>` / `</think>`). The start state is read from the prompt (an open marker with no
close after it = the template forced reasoning open), so one rule covers Qwen's forced-open `<think>\n` and Gemma 4's
closed empty channel. Markers are consumed; the label is stripped with hold-back (text that only starts like the label
is released). Reasoning text has its own streaming decoder (a block end drops an incomplete trailing character) and
counts for TTFT. Gemma 4 trap: the markers are *special* tokens, so a plain decode with skip_special silently glues
"thought\n..." onto the answer; without the split, a chat history would re-send the thoughts as answer text.

**Generic technique: derive the parser's start state from the template, don't hard-code it.** Current llama.cpp
(`common/chat-auto-parser*`, `docs/autoparser.md`) replaced its older `thinking_forced_open` flag:
- It renders the conversation twice, with `add_generation_prompt=false` and `=true`. The suffix difference *is* the
  generation prompt.
- It prepends that string to the model output before parsing. So `<think>\n` in the prompt puts the parser in
  REASONING, and `<think>\n\n</think>\n\n` produces an empty, discarded reasoning block.
- It also seeds the reasoning-budget sampler's state, and the grammar sampler.

lokinfer should do the same with an id-level parser: feed the generation-prompt ids through the parser state machine
before the first sampled token.

- **Qwen3.5 / Qwen3-VL-Thinking (`<think>`).** The prompt ends with `<think>\n`, so the model's first output is reasoning
  text with no opening tag.
  - The parser starts in REASONING and switches to CONTENT on id 248069 (`</think>`, usually followed by `\n\n`).
  - With thinking off, the prompt contains the empty block and the parser starts in CONTENT.
  - The sampler defaults must follow the active mode (presets above, and the model cards' separate thinking /
    non-thinking presets).
- **GLM-Z1.** The prompt ends `<|assistant|>\n<think>`. The model writes reasoning, then the text `</think>` (ordinary
  tokens), then the answer, then stops on `<|user|>` or `<|endoftext|>`.
  - Parse on decoded text, holding back `len("</think>") - 1` characters so the marker is never streamed as content.
  - Model card: keep only the final visible reply in history (the template enforces it). Recommended T=0.6, top_p
    0.95, top_k 40, max_new_tokens 30000. For context > 8192 it suggests YaRN (factor 4).
- **Gemma 4 thought channel.** Thinking is enabled by `<|think|>` at the top of the (first) system turn; Google says
  thinking is enabled "at the conversation level". The output is `<|channel>thought\n...<channel|>`, then the answer,
  then `<turn|>`.
  - Parse on ids 100 / 101. They are special, so they are invisible after a skip-special decode.
  - Large models: either pre-fill the empty channel (the 31B template does) or be ready to parse an unsolicited
    channel.
  - Tool flow: a model turn may contain `<|tool_call>call:name{...}<tool_call|>`, after which the engine stops on
    `<|tool_response>` (id 50). The tool result is appended *inside the same model turn* (no new `<|turn>model`), and
    generation continues there. Thoughts within one tool-calling model turn must not be stripped.
  - String arguments are delimited by the special token `<|"|>`, and keys are unquoted.
  - `tokenizer_config.json` carries a machine-readable `response_template` (since 2026-07-20) that can drive a generic
    parser:
    - start anchors `<|turn>model\n` and `<tool_response|>`;
    - `thinking`: open `<|channel>thought\n`, close `<channel|>`;
    - `content`: closes on `<turn|>`, `<|tool_response>` or `<eos>`;
    - `tool_calls`: `open_pattern` `<\|tool_call>call:(?P<name>\w+)`, close `<tool_call|>`, JSON with `unquoted_keys`
      and `string_delims` `<|"|>`.
- **gpt-oss harmony.**
  - Tokens: `<|start|>` 200006, `<|end|>` 200007, `<|message|>` 200008, `<|channel|>` 200005, `<|constrain|>` 200003,
    `<|return|>` 200002, `<|call|>` 200012.
  - A message is `<|start|>{header}<|message|>{content}<|end|>`.
  - After the prompt's `<|start|>assistant`, the model typically emits
    `<|channel|>analysis<|message|>...<|end|><|start|>assistant<|channel|>final<|message|>...<|return|>`.
  - Generation must continue across `<|end|>`, which closes a message, not the turn. Stop on `<|return|>` or `<|call|>`
    (harmony's `stop_tokens_for_assistant_actions()`), and on 199999 from generation_config.
  - Tool calls: header `to=functions.NAME`, channel `commentary`, then a content type, then JSON args terminated by
    `<|call|>`. The harmony spec writes the content type as `<|constrain|>json`, while the HF template re-renders
    history as plain-text ` json` with no `<|constrain|>` token (verified). The parser must accept both.
  - String tool results are passed through `tojson`, so `{"t": 14}` renders as `"{\"t\": 14}"`.
  - Parse as a state machine on ids: role, channel, recipient, content type, body. OpenAI's `openai-harmony` library is
    the reference to diff against (Rust + Python; `StreamableParser`, `parse_messages_from_completion_tokens`,
    `render_conversation_for_completion`).
  - Show `final` to the user; show `analysis` only on request. OpenAI: it "does not meet the same safety standards".
  - History, per harmony: replace the trailing `<|return|>` by `<|end|>`; drop earlier `analysis` when the turn ended
    in `final`; keep it while tool calls are pending, rendering `<|call|>` as is. The HF template implements exactly
    that.
  - The template raises if `<|channel|>` tags are passed inside `content`, with a message telling the caller to use the
    `thinking` field.
  - "Thinking off" does not exist. For benchmarks, use `reasoning_effort=low` and document it.

### History rewriting and multi-turn KV reuse

Many templates re-render the past assistant turn differently from what was actually sampled. On turn N+1, the cached KV
(prompt N + the generated ids, minus the last sampled token, which never got a forward pass) diverges from the new
rendered prompt at a model-specific position.

Measured with HF 5.20.2: prompt N = one user turn (`P` ids). The sampled reply is the realistic id sequence. Turn N+1 is
rendered with the reply stored in the template's reasoning field. The table shows the LCP of the cached ids vs turn N+1,
and how many ids of turn N+1 must be prefilled.

| model / mode | first divergence (relative to the end of prompt N) | re-prefilled ids in the probe | cause |
|---|---|---|---|
| Llama 3.x | none: the whole cached reply is reused | 10 (stop + next turn) | `| trim` changes content with leading or trailing whitespace |
| Qwen3.5, thinking on | **P - 2** (`<think>`, `\n`) | 16 | history drops `<think>` |
| Qwen3.5, thinking off | **P - 4** (the empty think block) | 18 | history drops the empty block |
| Qwen3-VL-Thinking | **P - 2** | 16 | same |
| Qwen3-VL-Instruct | none | 11 | |
| gpt-oss | **P + 1** (after `<|start|>assistant<|channel|>`: `analysis` vs `final`) | 13 | analysis dropped |
| GLM-4 | none (the stop token `<|user|>` is the next turn's opener) | 4 | |
| GLM-Z1 | **P - 3** (`\n<think>`) | 11 | history keeps only the text after `</think>` |
| Gemma 4 E2B / E4B, thinking off | none | 11 | |
| Gemma 4, thinking on (all sizes) | **P - 0** (after `<|turn>model\n`) | 14 | thought channel stripped |
| Gemma 4 26B / 31B, thinking off | **P - 4** (the pre-filled empty channel) | 18 | history has no channel |

Two causes are independent of the template:
1. **Re-tokenization drift.** The model may sample a non-canonical split (e.g. `" pipe"` + `"line"`) that re-encodes as
   `" pipeline"`, so even Llama 3 can diverge inside the reply.
2. **Date rollover.** Llama 3.2 and gpt-oss put today's date in the system block, so crossing midnight invalidates the
   whole cache from position ~10.

Design for lokinfer: the cheap and robust prompt-cache approach of llama.cpp-server and mlx-lm.
- Keep the token ids that are actually in the KV cache.
- Each turn, render and encode the full new prompt; with the segment cache that is cheap.
- Compute the longest common prefix with the cached ids, truncate the KV to it, and prefill the rest.
- Never keep the sampled ids in place of the re-rendered history. The model was trained on the re-rendered form, and
  rendering it differently from the reference breaks parity with every other engine.
- The typical loss is the previous reply's tokens (re-prefilled). That is the price of the training format, and the
  multi-turn benchmark scenario should report it.

Hybrid and windowed models make truncation non-trivial. Qwen3.5's Gated-DeltaNet layers hold a recurrent state that
cannot be rolled back to an arbitrary position. Sliding-window layers (gpt-oss's alternating 128-token windows, Gemma 4's
local layers) evict old positions from a ring buffer.

So snapshot the recurrent / window state at the divergence point, and compute that point *before* generation:
- **Probe render (generic, exact).** Render `messages + [{"role":"assistant", "content": "\u0001", <reasoning field>:
  "\u0001"}]` with `add_generation_prompt=false`. Encode it, and take its LCP with prompt N's ids. The snapshot position
  is `min(LCP, P - 1)`. Cost: one extra render + encode, i.e. microseconds.
- **The table above as a fallback:** snapshot at P-2 for Qwen3.5 thinking on, P-4 for thinking off, P-3 for GLM-Z1,
  P-4 for Gemma 31B thinking off, P-1 otherwise.

This is how to compute the KV Cache section's snapshot point 1 ("the template's divergence point"). A snapshot at
`prompt_len − 1` alone is not enough: for Qwen3.5, Qwen3-VL-Thinking, GLM-Z1 and Gemma 26B / 31B the divergence falls
2-4 ids *before* the end of the prompt, so a P-1 snapshot would be past it and useless.

llama.cpp-server's equivalent, verified in source:
- `--ctx-checkpoints N` (alias `--swa-checkpoints`), default 32 per slot; `--checkpoint-min-step`, default 8192.
- Checkpoints are created before a user-message start and at `prompt_end - 4` and `prompt_end - (4 + n_ubatch)`
  (PR #20288). The fixed 4-token offset happens to cover every divergence in the table.

Test: a 5-turn conversation per model and mode, where LCP-based reuse produces the same greedy tokens as a cold full
prefill. Log `reused / prompt_tokens` per turn.

### The Jinja interpreter

Options:
- **(a) Render templates in C++ with a Jinja-subset interpreter.** Existing engines: llama.cpp's `common/jinja`, a
  from-scratch engine (PR #18462) that replaced the earlier `minja`; huggingface.js `@huggingface/jinja`; Swift
  `swift-jinja`.
- **(b) Hand-code each family's template in C++,** with the HF template as a test oracle. Fast, with no interpreter, but
  every template revision must be re-ported and re-tested. Gemma 4 had 5 revisions in 4 months.
- **(c) Hybrid:** an interpreter for fidelity, plus hand-coded fast paths.

Recommendation for lokinfer: a small C++ Jinja-subset interpreter as the default. It is generic, so it serves any text
LLM, as the guide wants for lokinfer-decode / lokinfer-chat. Check it byte-for-byte against HF on a golden matrix.

Render cost is not always irrelevant. jinja2 takes 10-70 µs for one turn, but 0.26-0.86 ms for an 81-message
conversation on Qwen3.5 / gpt-oss and **10 ms on Gemma 4**. Cache the rendered text per message where the template is
message-local. Otherwise, make sure the interpreter's string operations (split, concatenation in loops) are linear.

HF's environment must be reproduced exactly (`transformers/utils/chat_template_utils.py`, `_compile_jinja_template`):
- `ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[AssistantTracker,
  jinja2.ext.loopcontrols])`.
- Globals: `raise_exception(msg)` and `strftime_now(fmt)` (`datetime.now().strftime`).
- Filter `tojson`, overridden as `json.dumps(x, ensure_ascii=False, indent=indent, separators=separators,
  sort_keys=sort_keys)`. These are Python's defaults: `", "` / `": "` separators, insertion order kept, no HTML escaping.
  Jinja's built-in `tojson` HTML-escapes `<>&'` and sorts keys by default, which is wrong here.
- `{% generation %}` blocks (AssistantTracker) only record spans and render their body unchanged.
- Context: `messages`, `tools`, `documents`, `add_generation_prompt`, every special-token attribute (`bos_token`,
  `eos_token`, ...), and any extra kwarg: `enable_thinking`, `reasoning_effort`, `preserve_thinking`, `date_string`,
  `builtin_tools`, `model_identity`.
  - Different templates spell the same intent differently: `enable_thinking` vs `reasoning_effort`, and reasoning
    fields `reasoning_content` vs `thinking` vs `reasoning`. Map lokinfer's single `thinking` option and its stored
    reasoning onto each template's names, in the model's config.
- `trim_blocks` drops the first newline after a block tag. `lstrip_blocks` strips spaces and tabs before a block tag on
  its line. Both matter: GLM's template is written across lines and renders `[gMASK]<sop><|user|>\nHi<|assistant|>`
  only because of them.

Features used by the target templates, inventoried from the files:
- **Statements:**
  - `if` / `elif` / `else`;
  - `for`, with `loop.index`, `index0`, `first`, `last`, `previtem`, `nextitem`, and the inline `for x in xs if cond`
    filter;
  - `set`, and `set ... endset` block capture (Gemma);
  - `macro` with default and keyword args and recursion (Gemma `format_parameters` and `strip_thinking`, gpt-oss
    `render_typescript_type`);
  - `namespace()` with attribute assignment;
  - `continue` (loopcontrols);
  - whitespace control: `{%-`, `-%}`, `{{-`.
- **Expressions:**
  - `~` concatenation, `+` on strings;
  - slicing: `[1:]`, `[::-1]`, `loop_messages[loop.index:]`;
  - `in` / `not in` on strings, lists and dicts;
  - tests `is defined/undefined/none/string/mapping/iterable/sequence/boolean/false/true`.
- **Filters:** `trim`, `length`, `tojson` (with `indent`, `ensure_ascii`), `items`, `dictsort`, `default`, `upper`,
  `map`, `list`, `join`, `reject`, `string`, `safe`.
- **Python-style methods on values:** `str.split`, `strip`, `lstrip`, `rstrip`, `startswith`, `endswith`, `dict.get`,
  `dict.items()`. Also `range()`.
- **Undefined access:** an undefined attribute returns undefined (`message.reasoning_content is string` when the field
  is absent).

Error semantics: `raise_exception` must surface as a render error. Verified: Qwen3.5 raises "System message must be at
the beginning." and "No user query found in messages."; gpt-oss raises on `<|channel|>` inside content. A C++ engine that
silently renders instead diverges from the reference.

JSON value fidelity: integer vs float spelling, unicode not escaped, key order preserved. Tool schemas render in property
order, so keep the caller's JSON object order end to end (parse into an order-preserving map). Re-serialising with
sorted keys changes the prompt.

### Date pinning

Llama 3.2 and gpt-oss call `strftime_now`. Llama 3.1 uses `26 Jul 2024` unless `date_string` is passed. Llama 3.2's
template also falls back to `26 Jul 2024` when `strftime_now` is undefined. An engine whose Jinja lacks that global
silently renders a different date, and the token count changes.

Make the clock an input of the renderer: `TemplateOptions::now`, like llama.cpp's `common_chat_templates_inputs.now`.
- **Chat CLI:** the session start time, fixed for the whole session, so midnight does not invalidate the cache.
- **Tests, goldens and benchmarks:** a fixed date (e.g. 2024-07-26), passed identically to HF (`date_string` for Llama,
  or monkey-patch `strftime_now` in the oracle) and to the reference engines.

Token counts depend on the date digits, so an unpinned date makes the ISL differ between engines and between days.

### Raw / no-template mode and BOS

`--no-template` encodes the prompt text as is, with specials allowed (the user may write control tokens on purpose).

BOS: add the model's template preamble only if the user did not already include it.
- Llama 3: `<|begin_of_text|>`.
- Gemma 4: `<bos>`. HF does not add it on raw encode; llama.cpp does (PR #21500), because Gemma degrades without it.
- GLM: `[gMASK]<sop>`, from the template's constant prefix.
- None for Qwen and gpt-oss.

Expose `--bos auto|on|off`, and never add EOS. For base models (no chat template), default to raw mode. `--ignore-eos`
(benchmarks) disables the stop set but keeps `max-output-tokens`.

### Benchmark mode

Guide: thinking off in benchmark scenarios. Per model:
- **Qwen3.5:** `enable_thinking=False` (empty think block in the prompt). Note that 0.8B / 2B already default to off.
- **Gemma 4:** thinking off (26B / 31B: the empty channel is in the prompt).
- **Qwen3-VL-Thinking and GLM-Z1** cannot disable thinking. Use the Instruct / GLM-4 variants, or document it.
- **gpt-oss:** `reasoning_effort=low`.

Render the identical prompt for every engine: lokinfer, llama.cpp (`--jinja --chat-template-kwargs`), mlx-lm
(`chat_template_kwargs`). Pin the date, and verify before timing that every engine reports the same prompt token count.

### Testing templates against HF

1. **Goldens.** A Python script (repo `.venv`, pinned `transformers`) renders a matrix per model, and stores the prompt
   text + ids + HF revision sha + template sha256. The matrix covers:
   - conversations with 1, 2 and 5 turns; with and without a system message; a non-first system message;
   - empty content; content quoting special-token strings; unicode; leading and trailing whitespace (templates `trim`);
   - assistant turns carrying the reasoning field and / or an inline `<think>`;
   - `add_generation_prompt` true and false;
   - every thinking option (absent / True / False; Qwen3.5 0.8B vs 9B defaults); `reasoning_effort` low / medium /
     high;
   - tools, tool calls and tool results, where the CLI supports them (gpt-oss JSON-string results, Gemma in-turn tool
     responses);
   - error cases, expected as errors: a non-first system message for Qwen3.5, no user message.

   Store both the HF default ids and the `sanitize_control_tokens=True` ids.
2. **C++ test.** Render with lokinfer's interpreter, compare bytes, encode, compare ids. Fail on any template sha change.
   That is the drift guard: the Gemma 4 templates changed on 2026-04-10, 04-28, 05-18 and 07-15.
3. **Template-derived cases.** Derive extra cases from the template's control flow (every `if`, loop boundary and
   `raise_exception`), not only from generic lists.
   - llama.cpp's `tests/test-jinja.cpp` has a mode that re-renders each case through jinja2 with HF's environment.
   - `tests/test-chat.cpp`, `test-chat-auto-parser.cpp` and `test-chat-peg-parser.cpp` cover per-format output
     parsing.
4. **Output-parser tests on ids.** For each format:
   - the reasoning / content split, with streamed partial markers;
   - a max-tokens cut inside reasoning; empty reasoning;
   - a parser start state fed from the generation prompt (thinking on and off);
   - an unsolicited Gemma thought channel; an unknown special id (invisible, never leaked);
   - harmony analysis -> final -> `<|return|>`; harmony `<|call|>`, with and without `<|constrain|>`.
5. **Multi-turn E2E.**
   - A greedy 3-turn chat: compare lokinfer's prompt ids per turn with HF's render of the same messages (after lokinfer
     stores reasoning and content the way the template expects).
   - LCP reuse vs cold prefill equivalence.
   - The probe-render divergence point equals the measured one from the table above.

### iOS constraints

Everything above must run on device without Python.
- The interpreter, the tokenizer artifact and the Unicode tables are C++ in the lokinfer library.
- Templates and goldens ship in the model package (`models/*/package`, like the Qwen3-ASR data pack).
- No `std::regex`. No ICU and no CoreFoundation for normalization: CoreFoundation's tables differ from the reference's
  (verified above). Use the oracle-derived tables.
- Memory: mmap the tokenizer artifact (tens of MB for 250k-row vocabularies), so it does not count as dirty memory
  against the ~6.1 GB app limit.
- Run the golden tests on the iPhone through the existing Mac-server remote harness.

### Pitfalls (symptom -> cause)

- Quality drop on every prompt -> hand-written template whitespace, missing `trim_blocks` / `lstrip_blocks`, or the
  wrong `tojson` (HTML-escaped or sorted keys).
- Different prompt token counts between engines -> an unpinned date (or a missing `strftime_now` falling back to
  `26 Jul 2024`), a different thinking default (Qwen3.5 small vs large), or a different system prompt (gpt-oss injects
  its own).
- The model answers its own previous turn, or runs on -> an incomplete stop set; or, for gpt-oss, `<|end|>` treated as
  a stop (it stops after the analysis message) or not treated as a message boundary.
- Reasoning shown as the answer -> the parser starts in CONTENT although the prompt already opened `<think>` (derive the
  start state from the generation prompt).
- Second turn slow (full re-prefill) -> an exact-match cache instead of LCP; date rollover; history stored with
  reasoning that the template strips (or vice versa); reasoning stored in the wrong field name for that template.
- A hybrid model gives a different second-turn output with cache reuse -> the recurrent / SWA state was not snapshotted
  at the divergence point. P-1 is too late for Qwen3.5, GLM-Z1 and Gemma 31B.
- gpt-oss tool loop breaks after the first call -> the history `<|call|>` was replaced by `<|end|>`, or the tool result
  was not JSON-string-encoded the way `tojson` does it.

### Sources

- HF chat templating docs: https://huggingface.co/docs/transformers/main/en/chat_templating. Environment code:
  `transformers/utils/chat_template_utils.py` (`_compile_jinja_template`, `render_jinja_template`,
  `mark_control_tokens`). `sanitize_control_tokens` is in `tokenization_utils_base.py` (5.20.2).
- llama.cpp (https://github.com/ggml-org/llama.cpp):
  - Jinja engine: `common/jinja/README.md` (PR #18462, input marking);
  - `common/chat.h` (`common_chat_templates_inputs.now`, `common_chat_params.generation_prompt`, thinking tags);
  - auto-parser: `common/chat-auto-parser*.{h,cpp}` and `docs/autoparser.md` (generation-prompt diff, reasoning
    prefill);
  - context checkpoints: `common/arg.cpp` (`--ctx-checkpoints`, PR #15293) and `tools/server/server-context.cpp`
    (checkpoint placement, PR #20288);
  - tests: `test-jinja.cpp`, `test-chat.cpp`, `test-chat-template.cpp`.
- Harmony format: https://developers.openai.com/cookbook/articles/openai-harmony and https://github.com/openai/harmony.
  `stop_tokens_for_assistant_actions` is in the crate's `encoding.rs` (docs.rs/openai-harmony).
- Gemma 4 prompt formatting: https://gemma.ai/get-started/prompt-formatting/ (formerly
  ai.google.dev/gemma/docs/core/prompt-formatting-gemma4; 301 redirect).
- GLM-Z1 usage guide (model card): https://huggingface.co/zai-org/GLM-Z1-9B-0414
- mlx-lm `tokenizer_utils.py` (`_infer_thinking`: `<think>`, `<|channel>thought` / `<channel|>`, text-marker fallback)
  and `server.py` prompt cache: https://github.com/ml-explore/mlx-lm. vLLM stop strings: `check_stop_strings`.
- swift-jinja: https://github.com/huggingface/swift-jinja. Apple forum report on Gemma 4 + swift-jinja:
  https://developer.apple.com/forums/thread/822084 (one user report, April 2026, no diagnosis).
- Templates and configs rendered and parsed locally from the HF repos listed in the tokenizer section (2026-11-29).
  Divergence offsets measured with the same files.

## Speculative decoding

Deferred by the user ("keep it as a TODO… not implement it just yet"). This section maps the design space so the later
decision is quick. Nothing here is to be built now.

### Why it can work, and the acceptance math

- **Why.** Batch-1 decode is weight-bandwidth-bound. Verifying K drafted tokens in one forward reads the weights once
  instead of K times: speculation trades idle ALU for fewer weight reads.
- **Leviathan et al. (arXiv:2211.17192).** Acceptance `α = E[Σ_x min(p(x), q(x))]` (overlap mass of target p and draft
  q); expected tokens per verify `E = (1 − α^(K+1)) / (1 − α)`; with draft cost ratio `c = t_draft / t_target`, speedup
  `S = E / (K·c + 1)`; improvement needs roughly `α > c`. Example: α = 0.8, K = 5 → E = 3.69. Measured: T5-XXL with a
  T5-small draft, 3.4× at temperature 0.
- **Small targets (Mainardi, Sandikci, Vanschoren, "An Empirical Study of Speculative Decoding for Small Language
  Models", EACL 2026).** `Speedup ≈ (1 + E[accepted]) / (1 + C_draft / C_verify)`: for 1-2B targets drafting
  overhead, not draft quality, dominates. Table 1 (NVIDIA A5500, greedy, SpecBench, mean of 3 runs; checked in the
  paper):

  | Method | Qwen2.5-1.5B | SmolLM2-1.7B | Llama-3.2-1B | Vicuna-7B |
  |---|---|---|---|---|
  | Separate draft model (SpS) | 0.83× | 0.67× | N/A (no smaller sibling) | 1.69× |
  | Lookahead | 1.28× | 1.15× | 1.21× | 1.26× |
  | REST (retrieval, small datastore) | 1.19× | 1.17× | 1.01× | 1.35× |
  | Prompt lookup (PLD) | 1.52× | 1.34× | 1.25× | 1.61× |
  | Kangaroo (early exit) | 1.15× | 1.16× | 0.91× | 1.40× |
  | EAGLE-2 (trained head) | 1.70× | 1.81× | 1.44× | 2.32× |

  Their break-even example: a 0.5B draft for Qwen2.5-1.5B needs 77.5 % of 2 draft tokens accepted.
- **Apple-specific factor: the verify must cost ≈ one decode step.** That needs small-T kernels: GEMV-like "skinny
  GEMMs" for T = 2..8 that read each weight once, and decode attention with T query rows (llama.cpp's Metal vector
  attention takes up to 19 rows; MLX's up to 8).
  - lokinfer's T = 1 kernels are specialized and its prefill GEMMs are tiled for large T; neither is right for T = 4.
  - With quantized weights, dequant ALU work grows with T; on the iPhone GPU that can make T = 4 cost noticeably more
    than T = 1.
  - **Measure `t(T)/t(1)` for T = 1..16 per device and format first.** If `t(K+1) > ~1.3·t(1)` at K = 3,
    speculation is dead on that device / format.
  - A secondary source (an Apple Silicon study, unverified) reports a Q2_K self-draft of the same model only 1.35×
    faster than its F16 target, below break-even: net −25 %.

### Drafter options for the target families

| Drafter | Cost | Fit |
|---|---|---|
| **Prompt lookup / n-gram** (match the last n-gram of prompt + history, propose the following m tokens) | ~0 (host string match); no weights; no vocab issue | Wins when output copies input (summarization, RAG, code edits); ≈1.0× on open chat. Original PLD: max n-gram 3, 10 proposed tokens. llama.cpp (b12125) ships `ngram-simple` / `ngram-map-k` (n = 12, m = 48), `ngram-mod` (match 24, propose 48-64) and a static / dynamic `ngram-cache`. **Best first experiment**: needs only batched verify + truncate. |
| **In-checkpoint MTP head** (Qwen3.5 `mtp_num_hidden_layers: 1`, "trained with multi-steps") | One extra decoder layer + the shared embedding / LM head per draft step; one extra full-attention KV layer | Qwen3.5 model card: vLLM `{"method":"qwen3_next_mtp","num_speculative_tokens":2}`, SGLang `--speculative-algo NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4`. llama.cpp: `--mtp` (draft max default 3, uses `n_rs_seq` state planes). mlx-lm PR #990 (open, depth 1, M4 Pro, 4-bit): Qwen3.5-27B 1.57× at 85 % acceptance (greedy), Qwen3.6-27B 1.57× at 88 %, Qwen3.5-35B-A3B 1.04×; commenters report much lower acceptance with quantized MTP weights than bf16 ones (keep the MTP layer unquantized; unverified). DeepSeek-V3: 85-90 % acceptance of the 2nd token, 1.8× TPS. The target's GDN layers need recurrent rollback. |
| **Gemma 4 assistant** (`google/gemma-4-*-it-assistant`, `Gemma4AssistantForCausalLM`) | 4-layer drafter (3 SWA + 1 full) with `num_kv_shared_layers = 4`: owns no KV, reads the target's. Input = target's last-layer activations concatenated with the (shared) token embedding, down-projected. E2B / E4B drafters: clustered "efficient embedder" head (2048 centroids, top-32; `use_ordered_embeddings`); 31B drafter: plain head | Google: "up to 3x", identical output; no acceptance rates published. `generation_config.json`: `num_assistant_tokens` 6, schedule `constant` (docs suggest `heuristic`: +2 on full accept, −1 otherwise). Google's MTP doc: the 26B-A4B drafter "may not yield speedups" at batch 1 (verify rows load extra experts). Each draft step re-reads target KV. |
| **EAGLE-2 / EAGLE-3 head** (1-layer drafter on target hidden states) | Needs a trained head per target | Best small-target result (1.44× on Llama-3.2-1B); EAGLE-3 reports up to 6.5× on large targets. Trees need tree-attention masks; at batch 1 small targets prefer shallow trees. llama.cpp supports `--eagle3`. |
| **Separate draft model** (same tokenizer, smaller sibling) | Second model: weights, own KV, c ≈ 0.1-0.3 | Llama-3.1-8B ← Llama-3.2-1B is the only natural pair. Both must fit (iPhone ~6.1 GB). Likely a loss on the iPhone, marginal on the Mac. |
| **Medusa heads** | K extra heads; tree attention | Typical acceptance is lossy; only the rejection-sampling variant is lossless. Low priority. |
| **Lookahead (Jacobi)** | No drafter; extra compute per step | 1.2-1.3× on small targets (EACL); complex. Low priority. |

### Acceptance rules

- **Greedy (benchmarks: the guide mandates greedy).** Draft i is accepted iff it equals the target argmax at the
  position before it. Commit `accepted + 1` tokens: accepted drafts plus the target's token at the first mismatch (or
  the bonus token at position K).
- **Sampled (exact rejection sampling).** Accept draft x with probability `min(1, p(x)/q(x))`; on the first rejection
  resample from `normalize(max(0, p − q))`; if all K are accepted, sample a bonus from p at position K.
  - p is the *processed* target distribution (temperature / top-k / top-p at every verify position).
  - Test `reject iff coin·q ≥ p` (no division: q underflowing to 0 tends toward rejection, not a blow-up).
  - **Keyed RNG.** One draw per (request, position, purpose): accept coin, residual sample, bonus. Never share one
    stream across purposes; correlated draws silently bias the output.
  - For argmax drafters (MTP / EAGLE greedy drafts), the simpler equivalent: sample the target at all K + 1 positions
    and accept while `draft == sample`; the committed marginal is exactly p. This is llama.cpp's default
    (`probabilistic = false`: "argmax and match").
- **Losslessness in floating point.** Exact in exact arithmetic. In fp, the T = K + 1 verify reduces in a different
  order than T = 1 decode, so greedy can flip at near-ties (vLLM: "lossless up to the precision limits of hardware
  numerics"). bf16 recurrent state makes it much worse (keep fp32). **Test:** spec-on vs spec-off greedy over the E2E
  prompts matches token for token except at logged near-ties (top-2 logit gap < ~1e-3 relative); mlx-lm PR #990 runs
  the same identity check.

### Verify step, KV reserve, and rollback

- **Verify forward:** `T = K + 1` rows (last committed token + K drafts) at positions `pos..pos+K`,
  `logit_rows = last_k(K + 1)`: the "extend" shape of the forward-pass section.
- **KV reserve:** `K + 1` free positions beyond the live length, plus the drafter's reach (MTP: K − 1 rows in its
  layer; Gemma assistant: 0). With one-step-ahead pipelining, `2(K + 1)` (the next verify is encoded before the
  acceptance count is known; the GPU-side length must then advance by the device-side `accepted + 1`, not a fixed
  +1). Clamp `max_context` accordingly. Keep three quantities distinct: number of draft steps, draft width K, KV
  reserve. Confusing them is a classic bug.
- **Rollback:**
  - **Full-attention KV:** set the length to `pos + accepted + 1`; O(1), rejected rows are overwritten later
    (mlx-lm `trim()`, llama.cpp `seq_rm(pos_next, −1)`). mlx-lm refuses speculation when any cache is not trimmable
    (`can_trim_prompt_cache`: rotating caches after wrap, recurrent).
  - **SWA ring:** free if the ring has slack ≥ K + 1.
  - **Recurrent (Qwen3.5 GDN):** one of the three mechanisms of "Recurrent state" (KV section).
  - **Snapshots under speculation:** a verify step's end is its query width, not the depth the state consumed; take
    multi-turn snapshots only at committed depths (after the fold / plane selection).
- **Anchor bookkeeping.** After a verify, the committed bonus / correction token has no KV and no state update yet; it
  is the next verify's slot-0 input (the same "tokens known vs tokens in cache" off-by-one as multi-turn reuse).

### When it loses (decide with measurements, not hope)

- **Low acceptance:** open chat with an n-gram drafter, a drafter trained on another chat template, a greedy-trained
  drafter under sampling, quantized MTP weights.
- **Drafter too slow relative to target:** separate draft models on 1-4B targets (EACL: 0.67-0.83×), early exit on a
  16-layer 1B (0.91×), any drafter on the iPhone if `t(K+1)/t(1)` is high.
- **K past the knee:** acceptance falls with position, so the optimum K is usually 2-4. An adaptive controller picks K
  from running estimates (`rate(K) = (1 + p₁ + … + p_K) / t_verify(K)`, exponential moving averages, periodic probe at
  the maximum K, switch only if ≥ 2 % better) and disables speculation when mean accepted drafts per step falls below
  ~0.2 over a window.
- **MoE targets:** K + 1 verify rows route to different experts, reading up to (K + 1) × top-k experts' weights.
  gpt-oss (32 experts, top-4), Gemma 4 26B-A4B (128, top-8) and Qwen3.5-35B-A3B lose most of the amortization
  (Google's caveat; mlx-lm's 1.04× on the 35B-A3B).
- **Long context:** verify re-reads all KV once (as decode does), but drafters that read target KV (Gemma assistant)
  add KV reads per draft step.

### Open question for the user: is speculative decoding a "lossless benchmark knob"?

- **The guide:** "for each engine benchmarked pick the best lossless knobs" and "only engines that support the specific
  model variant, with identical weights / formats".
- **For:** greedy speculation commits the same tokens as plain greedy (up to fp near-ties); Qwen3.5's MTP head ships
  inside the same checkpoint.
- **Against:** a separate draft model or the Gemma 4 assistant (separate HF repo) adds weights; speedups depend on prompt
  *content* (PLD is large on summarization, nil on chat), so scenarios can be gamed; engines differ in drafter support.
- **Proposed rule (for the user to confirm):**
  1. The primary dashboard (the #1 criterion) runs **without speculation** for every engine.
  2. A separate "spec" row per model allows only drafters (a) inside the same checkpoint (MTP) or (b) model-free (n-gram
     / PLD), with the *same drafter and K* for every engine that supports it, acceptance reported next to TPOT.
  3. Separate draft models and assistant repos appear only as labeled experiments.

### Test and benchmark recipe (for when it is picked up)

1. **Microbench `t(T)/t(1)`** for T = 1..16 per model / format / device: decides feasibility in an hour.
2. **n-gram PLD** with greedy verify and length-pointer rollback: works on Llama and GLM immediately (full attention).
   Test: byte-identical greedy output vs spec-off on the E2E prompts; acceptance and TPOT on a summarization prompt
   and a chat prompt.
3. **Qwen3.5 MTP:** port the MTP layer (unquantized) and its KV layer, verify with T = K + 1, GDN rollback (start
   with per-token planes at K ≤ 3, or snapshot + replay). Compare against llama.cpp `--mtp --spec-draft-n-max 3` on
   identical GGUF weights and mlx-lm PR #990 where it runs.
4. **Gemma 4 assistant:** KV-shared drafter reading target KV, the activation-concat input, the clustered head on
   E2B / E4B. Correctness first against transformers' `assistant_model` path.
5. **Always log** mean accepted per step, acceptance by draft position, verify time vs decode time, and the
   auto-disable state.

**Sources (speculative decoding):**
- Leviathan et al., arXiv:2211.17192 ; Chen et al., arXiv:2302.01318
- Mainardi, Sandikci, Vanschoren, EACL 2026: https://aclanthology.org/2026.eacl-long.255/ (Table 1)
- Medusa arXiv:2401.10774 ; EAGLE arXiv:2401.15077 ; EAGLE-2 arXiv:2406.16858 ; EAGLE-3 arXiv:2503.01840
- DeepSeek-V3 MTP: arXiv:2412.19437 §2.2
- Prompt lookup decoding: https://github.com/apoorvumang/prompt-lookup-decoding
- Lookahead decoding: arXiv:2402.02057
- ReplaySSM (recurrent rollback by cached inputs): arXiv:2610.13778
- vLLM speculative decoding: https://docs.vllm.ai/en/latest/features/speculative_decoding/
- llama.cpp (b12125): common/common.h (speculative defaults), common/arg.cpp (`--mtp`, `--spec-draft-n-max`, n-gram flags), common/speculative.cpp, tools/server/server-context.cpp; docs/speculative.md
- mlx-lm `speculative_generate_step` (trim-based rewind, default 2 draft tokens): https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/generate.py ; Qwen3.5 MTP PR (open): https://github.com/ml-explore/mlx-lm/pull/990
- Gemma 4 assistant: https://huggingface.co/google/gemma-4-E4B-it-assistant (config.json, generation_config.json, model card) ; Gemma MTP docs: https://ai.google.dev/gemma/docs/mtp/mtp
- Qwen3.5 model card (MTP serving flags): https://huggingface.co/Qwen/Qwen3.5-4B

## E2E Pipeline Configurable

Everything the earlier sections offer (sampler variants, KV layout, prefix reuse, chunked prefill, sampler-in-graph,
pipelined decode, templates and thinking) becomes a named **E2E knob**. This section fixes how knobs are named and
scoped, where defaults come from, how layers override each other, how invalid combinations are refused, and how a
resolved configuration is identified in results. It extends lokinfer's runtime-options system
(`src/runtime/options.cpp`, `models/*/runtime_options.json`, docs/runtime.md "Runtime options"); it does not replace
it.

### Scope of a knob: load, session, request

Every knob has exactly one **scope**. The scope decides when a change takes effect and what the chat `/set` command may
touch.

| scope | takes effect | examples | changing it means |
|---|---|---|---|
| `load` | at pipeline creation | model, dtype variant, device, `ctx.size` (KV allocation), KV dtype / layout, prefill chunk size, sampler-in-graph, decode pipelining depth, prefix-cache enable, runtime options (`gpu.*`, `f16.*`) | rebuilding the pipeline. In chat, `/set` refuses with "load-scoped: restart with --x". |
| `session` | for one conversation (chat) or one invocation (decode) | system prompt, template kwargs (thinking on/off), context-overflow policy, `raw` (no template) | a re-render; the KV is reused up to the longest common prefix (Chat, "Warm-cache multi-turn") |
| `request` | per generate call | temperature, top-k/p, min-p, penalties, seed, max output tokens, stop strings, ignore-EOS, logit bias | nothing; the next request uses it |

Serving engines draw the same line. vLLM splits `EngineArgs` (load) from per-request `SamplingParams`. llama-server
takes sampling fields per request on `/completion` and `/v1/chat/completions`, while `-c`, `-ngl` and `-fa` are process
flags. Ollama's `/set parameter num_ctx` most likely reloads the model for the same reason (an inference from its
behaviour, not checked in its source).

### Defaults: built-in, then per model / device / mode

Two default layers sit below anything the user sets:

1. **Built-in default**: compiled into the knob registry; the value when nothing else applies.
2. **Model default**: `models/<model>/e2e_options.json`. It mirrors `runtime_options.json`: per-target sections, and
   `_why_<key>` justification strings **inside the section they justify** (the convention of
   `models/llama3/runtime_options.json`). Sections match from least to most specific; the most specific wins.

```json
{
 "_comment": "E2E defaults (docs/how-to-port-transformer-model-details.md 'E2E Pipeline Configurable').",
 "_generation_config": {"source": "hf:meta-llama/Llama-3.2-1B-Instruct@<rev>/generation_config.json",
                         "sha256": "…", "imported": {"temperature": 0.6, "top_p": 0.9,
                                                      "eos_token_id": [128001, 128008, 128009]}},
 "*":               {"sampler.temperature": 0.6, "sampler.top_p": 0.9, "ctx.size": 8192},
 "*/bench":         {"sampler.temperature": 0.0, "template.thinking": "off", "stop.ignore_eos": true},
 "iphone-gpu":      {"ctx.size": 4096,
                     "_why_ctx.size": "6.1 GB app limit: 1B f16 2.5 GB + 4096 x 32 KiB KV = 128 MiB + activations …"},
 "iphone-gpu/chat": {"kv.prefix_reuse": true}
}
```

Matching order: `*` < `*/<mode>` < `<device>` < `<device>/<mode>`. `<device>` is one of `mac-gpu`, `mac-cpu`,
`iphone-gpu`, `iphone-cpu`, the names `rt::runtimeDeviceKey()` returns and runtime_options.json uses.

**Importing `generation_config.json`.** Hugging Face's `generation_config.json` holds the model author's sampling
defaults. Import it once, at model conversion, into `_generation_config.imported`, then into the `*` section:

- Import `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `do_sample` and `eos_token_id` (int or list).
- `do_sample: false` means greedy: set `sampler.temperature = 0`.
- **Never import a missing `max_length` / `max_new_tokens` as a default.** The `GenerationConfig` class defaults
  `max_length` to 20; that must not leak in as an output cap. If the file sets `max_new_tokens`, store it as a model
  default marked "author cap".
- Stop set = union of all `eos_token_id`s, the tokenizer's EOS and the template's end-of-turn token. Llama 3.x lists
  128001, 128008 and 128009; checking only 128009 runs away when the model emits 128001.
- Record the source revision and sha256 so a changed upstream file is visible.

Prior art differs, so "default settings" in two engines are generally not the same sampler (one more reason the
benchmark forces greedy):

- **vLLM**: `--generation-config auto` (current default) loads the model's file; `--generation-config vllm` ignores it;
  `--override-generation-config` merges on top. Older versions ignored the file by default, so their results are not
  comparable.
- **llama.cpp** (verified in `common/common.cpp`, `common_init_sampler_from_model`): the converter can write
  `general.sampling.*` GGUF keys (`sequence`, `top_k`, `top_p`, `min_p`, `temp`, `penalty_last_n`, `penalty_repeat`,
  `xtc_*`, `mirostat*`), and at model load the runtime **does apply them** to every field the user did not set. "Set by
  the user" is tracked with a bitmask (`user_sampling_config`) that each sampling flag sets. That is the provenance
  idea below in miniature: an explicit `--temp 0.8` equal to the built-in default still counts as user-set. (Reports
  of built-in defaults, e.g. discussion 17088, predate the runtime part or used GGUFs without the keys.)
- **mlx_lm.generate**: fixed CLI defaults, model-independent: `--temp 0.0`, `--top-p 1.0`, `--top-k 0`, `--min-p 0`,
  `--max-tokens 100` (`mlx_lm.chat`: 256).

### Modes: chat, decode, bench

Tools and docs (start at "Profiling and optimization: tools and docs to use FIRST" at the top of this doc): the recorded E2E protocol is `bench/e2e/run.py` (+ `bench/e2e/README.md`); bench mode numbers
are diagnostics, the dashboard reads `perf/e2e-results.json`.


`mode` is a session-scoped knob. It picks the `*/<mode>` defaults section and adds **constraints**:

| mode | used by | sampling | thinking | ignore-EOS | output | constraints |
|---|---|---|---|---|---|---|
| `chat` | lokinfer-chat | model default | `auto` (template default) | forbidden (a turn must end) | streamed, per-turn stats line | `stop.ignore_eos=true` rejected |
| `decode` | lokinfer-decode | model default | `auto` | allowed | streamed text on stdout, stats on stderr / JSON | none extra |
| `bench` | dashboard harness, `lokinfer-decode --mode bench` | **forced greedy** | **forced off** | **forced on**, exact `max_output_tokens` | text to a memory sink, JSON stats mandatory | a user override of a forced knob is **rejected**, not silently overridden: `--temp 0.7 --mode bench` exits 2 |

The bench constraints encode user decisions (greedy, thinking off, forced output length), so an agent cannot record a
dashboard row with a stray sampled or thinking configuration.

### Precedence and the override warning

User decision, lowest to highest:

```
built-in  <  model default (e2e_options.json, most specific section)  <  config file (--config FILE)
          <  environment (LOKINFER_E2E_<KEY>)  <  CLI flag
```

This is exactly llama.cpp's current order (`common/arg.cpp`: system / user `config.ini` applied first, then
`LLAMA_ARG_*` env vars, then CLI flags, which print `warn: <ENV> environment variable is set, but will be overwritten
by command line argument <flag>`). Rules for lokinfer:

- **Env naming**: `LOKINFER_E2E_` + the key upper-cased, `.` → `_` (`sampler.top_p` → `LOKINFER_E2E_SAMPLER_TOP_P`).
  An empty value counts as unset, as in `RuntimeOptions::get`.
- **Warning on every override** of a value that a lower *non-built-in* layer set explicitly, one line on stderr:
  ```
  lokinfer: e2e option sampler.temperature = 0.2 (cli --temp) overrides 0.6 (env LOKINFER_E2E_SAMPLER_TEMPERATURE), which overrode 0.7 (config ./my.json)
  ```
  Overriding only the built-in default prints nothing. `--quiet` does not silence these warnings.
- **Runtime options through the CLI** (`--set gpu.early_commit=0`) follow the same order, so the CLI beats
  `LOKINFER_GPU_EARLY_COMMIT`. Today's runtime resolution is the opposite: `RuntimeOptions::get` returns the non-empty
  env var first, then `gpuReplay`, then the explicit setting, then the default (src/runtime/options.cpp). Implement
  provenance, not an ad hoc special case:
  - each resolved value carries a `source` enum (`builtin`, `model`, `file`, `env`, `cli`);
  - `RuntimeOptions` accepts explicit values tagged `cli`, which win over env;
  - untagged explicit settings (library / Python API) keep env > explicit, so existing `LOKINFER_*` A/B scripts keep
    working;
  - the same override warning is emitted.
- **Test the precedence, don't trust its documentation.** An argument library can apply env vars before or after a
  config file depending on where defaults are injected, and the documented and actual orders then differ silently.
  One unit test per pair of layers (5 layers, 10 pairs) asserts the winner and the warning text.

**Implemented in the Llama 3 port (2026-11-29; `include/lokinfer/text/options.h`, tests/python/test_text_config.py):**
- The override warning fires only when an *explicit user layer* (a config file or the environment) is overridden;
  overriding a model default is the ordinary use of a flag and prints nothing (otherwise every `--temp` would warn,
  because the model layer sets temperature from `generation_config.json`).
- Numbers imported from JSON are printed with the shortest decimal that round-trips (Python's `repr`): `0.6`, not
  `0.59999999999999998` (`%.17g`). Otherwise the resolved config, its printed form and its hash disagree with the file
  the user wrote.
- Bench-mode forced values are constraints, not a layer: a user value equal to the forced one is accepted (`--greedy` in
  bench mode), a different one exits 2 naming the knob and its source.
- The model layer comes from `e2e_options.json` in the model folder, generated at export from `generation_config.json`
  (Llama 3.x: temperature 0.6, top-p 0.9), with `_why_` lines for per-device values.

**Speech to text (Qwen3-ASR, S6, 2026-12-08; models/qwen3_asr/e2e_options.json, tests/python/test_transcribe_config.py):**
- The bench constraints belong to the model, not the binary: the text LLM bench forces ignore-EOS (a fixed output
  length), an ASR bench must run to EOS like its reference (the output length IS the transcript) and must turn the
  encoder-output cache off (a repeated clip would skip the encoder). `e2e_options.json` "_bench_forced" changes /
  extends the forced set.
- The ASR request knobs (language, context, the `128 + 8 s` output cap rule, pass split, repetition fix) live in the
  same registry; the pass split is tagged lossy (it changes the transcript), so a bench config with it is refused.
- One test per pair of layers (10) on one knob, plus a test that every registry key is in the docs table.

### The knob table format

All knobs live in one registry: C++ (`include/lokinfer/e2e/options.h`), mirrored in Python; a test checks that the two
agree (as `test_registry.py` does for ops). The docs table is generated from the registry so it cannot drift. Columns:

| column | meaning |
|---|---|
| `key` | dotted name, `group.name` |
| `cli` | flag spelling(s) |
| `env` | `LOKINFER_E2E_*` |
| `scope` | `load` / `session` / `request` (`ux` keys: no effect on tokens) |
| `type / range` | `float [0, 2]`, `int >= 0`, `enum{…}`, `string`, `json`, `rule` (tune rule) |
| `builtin` | registry default |
| `model default` | `generation_config` / `e2e_options.json` / `-` |
| `quality tag` | `exact` / `lossless` / `lossy` / `ux` (below) |
| `modes` | where allowed; `bench:forced=v` marks a forced value |
| `conflicts` | keys it cannot combine with (checked at resolve time) |
| `why` | one line, linking the measurement or diary entry |

**Quality tags** (what the knob does to the model function):

- `exact`: bit-identical logits and tokens. Pipelining depth, sampler-in-graph when the in-graph argmax matches, the
  prefix-reuse path.
- `lossless`: same math up to floating-point reassociation; greedy may flip on near-ties. Flash-decoding split count,
  chunked prefill size, GEMM tiling. Validate with the near-tie-tolerant token comparison and the KL / top-1 check of
  the testing section.
- `lossy`: changes the math on purpose. KV quantization, f16 accumulators (`f16.gemm_acc16`), lossy weight variants,
  sliding-window eviction on a full-attention model.
- `ux`: no effect on tokens. Color, verbosity, stats format.

"Best lossless knobs per engine" (user decision) means the benchmark may tune any `exact` / `lossless` knob per engine
and no `lossy` one. The harness refuses a bench config with a non-default `lossy` knob.

**Initial knob set** (a proposal: add knobs when a feature lands, never speculatively):

| key | cli | scope | type / range | builtin | tag | notes |
|---|---|---|---|---|---|---|
| `model.id` | `-m, --model` | load | string | - | - | registry id |
| `model.variant` | `--dtype` | load | per-model enum (`f16`, `4bit`, `8bit`, `q4_k_m`, …) | model's default | lossy vs reference | variants in docs/models/ |
| `device` | `-d, --device` | load | `mac-gpu, mac-cpu, iphone-gpu, iphone-cpu` | `mac-gpu` | - | |
| `ctx.size` | `-c, --ctx-size` | load | int, 0 = model max | model / device default | exact | checked against memory |
| `ctx.overflow` | `--on-overflow` | session | `stop, truncate-oldest, error` | decode `stop`, chat `truncate-oldest` | exact (stop) / lossy (truncate) | see Chat |
| `kv.dtype` | `--kv-dtype` | load | `f16, q8, …` | `f16` | f16 exact, else lossy | |
| `kv.prefix_reuse` | `--no-prefix-reuse` | load | bool | true | exact | warm multi-turn |
| `prefill.chunk` | `--prefill-chunk` | load | int, 0 = whole | model default | lossless | memory, not speed |
| `decode.pipeline_depth` | `--pipeline-depth` | load | 0 or 1 | model default | exact | launch step N+1 before reading N |
| `sampler.in_graph` | `--sampler-in-graph` | load | bool | false | exact for greedy | |
| `sampler.temperature` | `--temp` | request | float >= 0 | 1.0 | - | 0 = greedy |
| `sampler.top_k` | `--top-k` | request | int >= 0 (0 off) | 0 | - | |
| `sampler.top_p` | `--top-p` | request | (0, 1] | 1.0 | - | |
| `sampler.min_p` | `--min-p` | request | [0, 1) | 0 | - | |
| `sampler.repeat_penalty` | `--repeat-penalty` | request | float > 0 | 1.0 | - | |
| `sampler.repeat_last_n` | `--repeat-last-n` | request | int >= 0 | 64 | - | |
| `sampler.presence_penalty` / `frequency_penalty` | `--presence-penalty` / `--frequency-penalty` | request | float | 0 | - | OpenAI semantics |
| `sampler.seed` | `-s, --seed` | request | uint64, -1 random | -1 | - | printed when random |
| `sampler.logit_bias` | `--logit-bias ID(+/-)BIAS` | request | list | [] | - | |
| `gen.max_output_tokens` | `-n, --max-output-tokens` | request | int, -1 unlimited | -1 (decode), model default (chat) | - | always capped by the context |
| `stop.ignore_eos` | `--ignore-eos` | request | bool | false | - | bench: forced true |
| `stop.strings` | `--stop STR` (repeatable) | request | list | [] | - | matched on text, held back while a partial match |
| `template.mode` | `--raw` / `--template FILE` | session | `model, raw, file` | `model` | - | |
| `template.system` | `--system`, `--system-file` | session | string | template default | - | |
| `template.kwargs` | `--template-kwargs JSON` | session | json | `{}` | - | |
| `template.thinking` | `--think on/off/auto` (alias `-rea, --reasoning`) | session | enum | `auto` | - | mapped per model to its switch (`enable_thinking`, harmony effort…); llama.cpp now has the same `-rea on\|off\|auto` and deprecates `enable_thinking` via `--chat-template-kwargs` |
| `out.stream` | `--no-stream` | ux | bool | true | ux | |
| `out.show_thinking` | `--hide-thinking` | ux | bool | true | ux | |
| `stats.*` | `--dump-stats`, `--stats-json` | ux | - | - | ux | |

### Rejecting invalid combinations

Validation runs once, on the fully resolved config, before any model is loaded (never per layer). The error names every
conflicting key with its source:

```
lokinfer-decode: invalid configuration (exit 2):
  stop.ignore_eos = true (cli --ignore-eos) is not allowed in mode chat (binary default)
  ctx.size = 32768 (env LOKINFER_E2E_CTX_SIZE): KV 4.00 GiB + weights 2.30 GiB + activations 0.31 GiB + runtime 0.35 GiB
    = 6.96 GiB > iphone-gpu budget 5.60 GiB (os_proc_available_memory at load 6.10 GiB, 0.5 GiB margin)
```

Hard errors (exit 2):

- `--prompt` together with `--prompt-file`.
- `--raw` with `--system`, `--template-kwargs` or `--think on` (raw mode has no template to receive them).
- `--think on` for a model whose template has no thinking switch.
- `ctx.size` above the model's `max_position_embeddings`, unless a RoPE-scaling knob is set.
- `ctx.size` that does not fit the memory budget: weights + KV(ctx) + planned activation peak + a measured runtime
  overhead, compared with:
  - Mac: a fraction of `MTLDevice.recommendedMaxWorkingSetSize` (macOS 10.12+; also on iOS 16+, but on the phone it
    is not the binding limit);
  - iPhone: `os_proc_available_memory()` (iOS 13+, unavailable on macOS) read by the process that will run the pipeline
    (LokiHost), minus a margin. Per the SDK header it is "the current dirty memory limit minus the dirty memory
    footprint", i.e. `task_vm_info.limit_bytes_remaining`; clean file-backed pages (unlocked mmapped weights) are not in
    it. Never cache it: the limit can change during the app's life.
- A dtype variant not built for the device (list the ones that are).
- A bench-forced knob overridden by the user; a `lossy` knob in bench mode.
- Out-of-range values.

Warnings (not errors):

- A seed with greedy decoding (no effect); `top_k` / `top_p` / `min_p` with temperature 0 (ignored).
- `--ignore-eos` without `--max-output-tokens` in decode mode: it runs to the context limit; print the count.
- A stop string the tokenizer splits oddly, e.g. one ending with a space (llama.cpp's completion README warns that
  `-r` then fails).

### Print the resolved config and its hash

- **`--print-config`** prints the resolved config as JSON (value, source and quality tag per key) and exits 0.
  `--verbose` prints the same before loading.
- **Config hash**: sha256 of canonical JSON (sorted keys, normalized numbers, `ux` keys excluded) over:
  - every resolved non-`ux` E2E knob;
  - the resolved runtime options of every graph in the pipeline;
  - model id, variant, and the weights / tokenizer / chat-template file sha256;
  - lokinfer git commit plus a dirty flag;
  - device and device model (`Mac14,6`, `iPhone19,3`, …).

  Print the first 12 hex digits (`config 3f9a1c2e7b10`) on stderr at start and in every stats line; store the full hash
  in every stats JSON and dashboard row. Two rows with the same hash are comparable. A bench tool must refuse an A/B
  delta between rows whose canonical JSONs differ in more than the variable under test (diff them; allow exactly one
  differing key, or the engine field). That turns "the change under test is the only variable" from a habit into a
  check.
- **Pitfall**: hashing the *requested* config instead of the *resolved* one. Symptom: two runs with the same hash
  differ by 10 % because an env var differed. Hash after resolution, env included.

### Sources

- Hugging Face `GenerationConfig` (defaults incl. `max_length=20`): https://huggingface.co/docs/transformers/main_classes/text_generation
- vLLM engine args (`--generation-config`, `--override-generation-config`): https://docs.vllm.ai/en/latest/configuration/engine_args/
- llama.cpp: GGUF sampling defaults applied at load (`common_init_sampler_from_model`, `user_sampling_config`): https://raw.githubusercontent.com/ggml-org/llama.cpp/master/common/common.cpp ; key names `general.sampling.*`: https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-arch.cpp ; config.ini < env < CLI with warning, `-rea`, `--chat-template-kwargs` deprecation: https://raw.githubusercontent.com/ggml-org/llama.cpp/master/common/arg.cpp ; discussion 17088: https://github.com/ggml-org/llama.cpp/discussions/17088
- mlx-lm defaults: https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/generate.py , https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/chat.py
- Apple: `os_proc_available_memory` (iOS SDK `os/proc.h` header comment); `recommendedMaxWorkingSetSize` / `currentAllocatedSize` availability (SDK `Metal/MTLDevice.h`)
- lokinfer: src/runtime/options.cpp (`RuntimeOptions::get`), docs/runtime.md "Runtime options", models/llama3/runtime_options.json

## CLI Tool: Decode

`lokinfer-decode` runs one request: input text, template, tokenize, prefill, streamed decode, optional stats, exit.
Modeled on llama.cpp `llama-completion` / `llama-simple`, `mlx_lm.generate` and `lms chat -p`. It is generic: model,
tokenizer and template come from the model registry; the binary has no model-specific code.

### I/O contract

- **stdout carries only model text**, flushed per delta (`write` + `fflush`). Without the flush, block buffering turns
  a piped stream into 4-8 KB lumps.
- **Everything else goes to stderr**: banners, override warnings, the stats block. `lokinfer-decode -p "…" > out.txt`
  captures the answer and nothing else.
- **Thinking text**: with `--think on` and the default show-thinking, reasoning goes to stdout between the model's own
  markers (`<think>`…`</think>`), or to stderr with `--thinking-to-stderr`. `--hide-thinking` drops it but still counts
  its tokens. (Ollama: `--hidethinking`; llama.cpp splits it into `reasoning_content` via `--reasoning-format`.)
- **Input is read completely before the clock starts**: `--prompt-file -` reads stdin to EOF, then the request is
  submitted and `t_submit` stamped.
- **Exit codes**: 0 finished (any finish reason but `error`); 1 runtime error; 2 invalid arguments or configuration;
  130 interrupted by SIGINT (llama.cpp's convention, verified in `tools/cli/cli.cpp` and `tools/completion`).

### Flags

Flags the guide requires are marked **(guide)**. Short forms follow llama.cpp where they don't collide.

| flag | default | meaning |
|---|---|---|
| `-p, --prompt TEXT` **(guide)** | - | user message (templated unless `--raw`) |
| `-f, --prompt-file PATH\|-` **(guide)** | - | file or stdin (`-`); generation starts after EOF |
| `-n, --max-output-tokens N` **(guide)** | unlimited (still stops at the context limit, finish `context`) | cap on generated tokens |
| `-m, --model ID` **(guide)** | required | registry id; `--list-models` prints ids and variants per device |
| `--dtype VARIANT` **(guide)** | model's default variant | `f16`, `4bit`, `q4_k_m`, …; the error lists what the device has |
| `-v, --verbose` **(guide)** | off | resolved config, rendered prompt, load timings, per-phase timings |
| `--dump-stats` **(guide)** | off | stats block on stderr at exit |
| `--stats-json PATH\|-` | off | machine-readable stats (schema below); `-` = stderr |
| `-d, --device DEV` | `mac-gpu` | `mac-gpu`, `mac-cpu`, `iphone-gpu`, `iphone-cpu` (iPhone: the pipeline runs in LokiHost, see Benchmarking) |
| `--mode chat\|decode\|bench` | `decode` | defaults section and constraints |
| `--config FILE` | - | JSON config layer |
| `--set KEY=VAL` (repeatable) | - | runtime option (`gpu.*`, `f16.*`), CLI-tagged |
| `--opt KEY=VAL` (repeatable) | - | any E2E knob by registry key (escape hatch; every knob also has a flag) |
| `--print-config` | - | resolved config + sources + hash, exit |
| `-sys, --system TEXT` / `--system-file PATH` | template default | system message |
| `--raw` | off | no chat template: text tokenized as-is (BOS per tokenizer config; `--no-bos` to drop) |
| `--template FILE` | model's | override the Jinja chat template (parity tests against another engine's template) |
| `--template-kwargs JSON` | `{}` | passed to the template (llama.cpp `--chat-template-kwargs`, mlx-lm `--chat-template-config`) |
| `--think on\|off\|auto` (`-rea`) | `auto` | mapped per model to the right switch |
| `--ignore-eos` **(guide)** | off | do not stop on any EOS / end-of-turn id (semantics below) |
| `--stop STR` (repeatable) | none | stop strings; the matched text is not printed |
| `--temp F`, `--top-k N`, `--top-p F`, `--min-p F` | model default | sampling |
| `--greedy` | - | sugar for `--temp 0` |
| `--repeat-penalty F`, `--repeat-last-n N`, `--presence-penalty F`, `--frequency-penalty F` | 1.0, 64, 0, 0 | penalties |
| `-s, --seed N` | random (printed) | sampler RNG seed |
| `--logit-bias ID+B` / `ID-B` | - | per-token bias; `ID-inf` bans |
| `-c, --ctx-size N` | model / device default | KV capacity |
| `--on-overflow stop\|error` | `stop` | what happens when prompt + output hit the context |
| `--kv-dtype`, `--prefill-chunk N`, `--pipeline-depth 0\|1`, `--sampler-in-graph` | model default | pipeline knobs |
| `--no-stream` | off | print the text once at the end |
| `--show-prompt` | off | rendered prompt and token ids to stderr (llama.cpp `--verbose-prompt`) |
| `--dry-run` | off | render + tokenize only, print count and ids, exit (builds exact-length scenarios) |
| `--warmup N` | 0 (decode), harness-set (bench) | untimed warm-up requests on the same pipeline first |
| `--runs N` | 1 | repeat the timed request (bench mode prints per-run and median stats) |
| `--color auto\|on\|off` | auto | stderr coloring only; stdout is never colored |
| `--quiet` | off | no banner (warnings still print) |

**Not implemented, on purpose**: mlx-lm's `--prefill-response` and `--draft-model` (speculative decoding is deferred),
llama.cpp's `--in-prefix` / `--in-suffix` (they bypass the template).

### `--ignore-eos` semantics

Two semantics exist:

- **Don't stop**: vLLM's `ignore_eos`; `mlx_lm.benchmark` empties `tokenizer._eos_token_ids`. EOS can be generated,
  the model sees it, generation continues.
- **Ban**: llama.cpp's `--ignore-eos` "implies --logit-bias EOS-inf", applied to every end-of-generation id
  (`logit_bias_eog`, `common/common.cpp`). EOS is never sampled, so the greedy path differs from "don't stop" at the
  first position where EOS was the argmax. llama.cpp also refuses `--ignore-eos` with `--grammar` / `--json-schema`.

lokinfer uses **don't stop**: the token sequence equals the natural greedy output up to the natural end, which the
dashboard's token cross-check relies on. Timing is the same either way (one masked logit). Against a ban-only engine
the harness compares tokens only up to the first natural EOS.

### Context limit and overflow

- Before prefill: if `prompt_tokens > ctx.size`, fail (exit 2) with both numbers. Never silently truncate a single-shot
  prompt.
- During decode: stop when `prompt + generated == ctx.size`, `finish_reason = "context"`. llama.cpp also stops here by
  default (`--context-shift` is off by default).
- `--on-overflow error` turns a context stop into exit 1, for scripts that must notice.

### Stats: the measurement points

All timestamps come from one monotonic clock in the process that runs the pipeline:
`clock_gettime_nsec_np(CLOCK_UPTIME_RAW)` (the `mach_absolute_time` timebase, which Metal's `gpuStartTime` /
`gpuEndTime` and the runtime profiler also use). On iPhone they are taken in LokiHost, never on the Mac.

| stamp | taken at |
|---|---|
| `t_submit` | request fully in memory, before template rendering. TTFT starts here ("template, tokenizer and first sample included"). |
| `t_rendered` | after template render |
| `t_tokenized` | after tokenization and the KV prefix match |
| `t_prefill_done` | prefill logits (or the in-graph sample) available on the host |
| `t_first_token` | first token id sampled |
| `t_first_emit` | first **non-empty** text delta handed to the sink. TTFT ends here ("first text out"). A first token that is half a UTF-8 character waits for the delta that completes it. AIPerf does the same: its TTFT is the first response with non-empty content. |
| `t_emit[i]` | each delta (optional; ITL / smoothness) |
| `t_last_emit` | last text delta (or the last token, when the final token emits nothing) |

Derived:

- `ttft_ms = t_first_emit − t_submit`
- `tpot_ms = (t_last_emit − t_first_emit) / (n_out − 1)`, `n_out` = all generated tokens including the first, prompt
  excluded. `n_out <= 1` gives TPOT **null** (never 0 or NaN). This is the guide's `(E2E − TTFT)/(N − 1)`, vLLM's
  TPOT and AIPerf's ITL (`(request_latency − TTFT) / (OSL − 1)`, request latency ending at the last content response).
- `prefill_tok_s = prefilled_tokens / (t_prefill_done − t_tokenized)`; `decode_tok_s = 1000 / tpot_ms`.
- Token counts come from lokinfer's tokenizer, which is the same vocabulary as every compared engine (identical
  weights). AIPerf counts client-side by re-tokenizing the text, which can differ by a token or two; counting ids is
  exact.

Text block on stderr with `--dump-stats`:

```
[stats] model llama-3.2-1b-instruct f16 @ mac-gpu | config 3f9a1c2e7b10
[stats] prompt 812 tok (cached 0, prefilled 812) | TTFT 143.2 ms (template 0.4, tokenize 0.6, prefill 141.7, sample 0.3) | prefill 5731 tok/s
[stats] output 256 tok | TPOT 14.81 ms | decode 67.5 tok/s | E2E 3.92 s | finish length
[stats] KV 25.4 MiB used / 256.0 MiB allocated (32 KiB/tok) | phys_footprint 3.12 GiB (peak 3.20) | thermal nominal->nominal | LPM off, AC
```

JSON (`--stats-json`), stable names so the dashboard tooling can read it:

```json
{"schema": "lokinfer.e2e.stats/1", "config_hash": "3f9a1c2e7b10…", "config": {"…": "resolved, with sources"},
 "engine": "lokinfer", "engine_version": "<git sha>[+dirty]", "model": "llama-3.2-1b-instruct", "variant": "f16",
 "device": "mac-gpu", "device_model": "Mac14,6", "os": "macOS 27.0.1", "load_ms": 812.0, "sink": "memory",
 "request": {"mode": "decode", "prompt_tokens": 812, "cached_tokens": 0, "prefilled_tokens": 812,
             "input_ids_sha256": "…", "template": "model", "thinking": "off"},
 "timestamps_ns": {"submit": 0, "rendered": 410000, "tokenized": 1012000, "prefill_done": 142710000,
                   "first_token": 142990000, "first_emit": 143200000, "last_emit": 3920000000},
 "metrics": {"ttft_ms": 143.2, "tpot_ms": 14.81, "e2e_ms": 3920.0, "prefill_tok_s": 5731, "decode_tok_s": 67.5,
             "itl_ms": {"p50": 14.7, "p90": 15.3, "p99": 18.0, "max": 21.4, "n": 255}},
 "output": {"tokens": 256, "finish_reason": "length", "stop_string": null, "output_ids_sha256": "…",
            "thinking_tokens": 0},
 "memory": {"phys_footprint_bytes": 3350000000, "phys_footprint_peak_bytes": 3436000000, "available_bytes": null,
            "gpu_allocated_bytes": 2760000000, "kv_bytes_allocated": 268435456, "kv_bytes_used": 26607616,
            "weights_bytes": 2471628800, "weights_resident_bytes": 2471628800, "pageins_delta": 0},
 "state": {"thermal_start": "nominal", "thermal_end": "nominal", "low_power_mode": false, "power": "AC"}}
```

**`finish_reason`**: `eos` (an EOS / end-of-turn id), `stop` (a stop string), `length` (max output tokens), `context`
(context full), `interrupt` (SIGINT), `error`. For comparison: llama-server's `stop_type` is `eos` / `limit` / `word`;
mlx-lm uses `stop` / `length`. An OpenAI-style API maps `eos`+`stop` → `stop` and `length`+`context` → `length`.

**Memory** (the fields LokiHost's `MEMORY` message already returns, src/remote/server.cpp):

- `phys_footprint` / `phys_footprint_peak`: `task_info(TASK_VM_INFO)` (`phys_footprint`, `ledger_phys_footprint_peak`).
  It is what the iOS memory limit is enforced on (WWDC22 10106) and very likely what Xcode's gauge shows (Apple
  forum; not documented).
- `available_bytes`: `os_proc_available_memory()`, iOS only. LokiHost's MEMORY reports -1 on macOS; the stats JSON
  writes `null` there. 0 means "not an app, or over the limit".
- `gpu_allocated_bytes`: `MTLDevice.currentAllocatedSize` (`rt::gpuAllocatedBytes()`).
- `weights_resident_bytes` (mincore over the mapped weights) and `pageins_delta` (`task_events_info.pageins` around
  the timed region). Clean mmapped weight pages are not in `phys_footprint` (it counts dirty memory) unless locked;
  `PIN_MODEL` mode 3 wires them through Metal. A "small footprint" can therefore be weights paged out and re-read
  from flash; the symptom is a non-zero `pageins_delta` during the timed region.

**Ctrl+C in decode.** The first SIGINT stops at the next token boundary, prints what was generated and the stats
(finish `interrupt`), and exits 130. A second SIGINT exits at once (`_exit(130)` after restoring the terminal).

### Pitfalls

- **Stats or banners on stdout.** Symptom: tests that diff stdout break; piping into another tool includes noise.
- **TTFT from process start or including model load.** Symptom: TTFT of seconds that does not scale with the prompt.
  Load is `load_ms`, never in TTFT.
- **Terminal rendering in the timed path.** Writing each delta to a slow TTY or a terminal multiplexer can add
  milliseconds. Symptom: TPOT differs between `> /dev/null` and an interactive terminal. Bench mode writes to a
  memory sink; interactive numbers carry `"sink": "tty"`.
- **Mean of per-token rates instead of TPOT.** Averaging `1/gap` overweights fast gaps. Symptom: tok/s that disagrees
  with `n_out / decode time`. Always compute from the stamps.

### Sources

- llama.cpp flags (`--ignore-eos` = EOG logit bias, `--context-shift`, `--verbose-prompt`, `-rea`): https://raw.githubusercontent.com/ggml-org/llama.cpp/master/common/arg.cpp ; EOG ban: https://raw.githubusercontent.com/ggml-org/llama.cpp/master/common/common.cpp ; completion tool (SIGINT, `need_insert_eot`): https://github.com/ggml-org/llama.cpp/tree/master/tools/completion ; `examples/simple`: https://github.com/ggml-org/llama.cpp/tree/master/examples/simple
- llama-server `timings`, `stop_type`, `cache_n`: https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/server/README.md
- mlx_lm.generate (flags, `finish_reason`, stats): https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/generate.py
- LM Studio `lms chat` (`-p`, `--stats`): https://lmstudio.ai/docs/cli/local-models/chat
- Ollama `--verbose`, `--hidethinking`: https://raw.githubusercontent.com/ollama/ollama/main/cmd/cmd.go
- vLLM metric definitions: https://docs.vllm.ai/en/latest/design/metrics.html ; NVIDIA AIPerf metrics (TTFT, ITL, request latency, client-side token counting): https://docs.nvidia.com/aiperf/latest/reference/ai-perf-metrics-reference
- Apple: `os_proc_available_memory` https://developer.apple.com/documentation/os/os_proc_available_memory ; `mach_absolute_time` https://developer.apple.com/documentation/kernel/1462446-mach_absolute_time ; phys_footprint vs gauge https://developer.apple.com/forums/thread/105088 ; WWDC22 10106 https://developer.apple.com/videos/play/wwdc2022/10106/
- lokinfer: src/remote/server.cpp (`MEMORY`, `pressureJson`), include/lokinfer/remote/server.h

## CLI Tool: Chat

`lokinfer-chat` loads a model once, then loops: read a message, stream the answer, repeat. History and KV persist
across turns. It reuses `lokinfer-decode`'s config resolution and flags, except `--prompt-file`; `--prompt` is only an
optional first message. Modeled on the new `llama-cli`, `ollama run`, `mlx_lm.chat`, `lms chat` and MLX Swift
`llm-tool chat`.

### Extra flags (beyond decode's)

| flag | default | meaning |
|---|---|---|
| `-p, --prompt TEXT` | - | first user message, then interactive |
| `-st, --single-turn` | off | answer the first message and exit (llama.cpp `-st`) |
| `--max-turn-tokens N` | model default (else 4096) | per-answer cap. mlx_lm.chat uses 256, too small for thinking models. |
| `--on-overflow truncate-oldest\|stop\|error` | `truncate-oldest` | history policy when the next turn does not fit |
| `--keep-system` | on | never truncate the system message |
| `--stats / --no-stats` | on | one stats line per answer (llama-cli prints `[ Prompt: x t/s \| Generation: y t/s ]`) |
| `--history FILE` | - | load a transcript (JSON) at start; re-prefilled once |
| `--save FILE` | - | write the transcript at exit |
| `--multiline` | off | Enter inserts a newline; Ctrl+D or an empty line sends (llama.cpp `-mli`) |
| `--interrupt keep\|drop` | `keep` | what happens to an answer cut by Ctrl+C |

### In-chat commands

A line starting with `/` is a command; `//` escapes a literal leading slash. Names follow llama-cli (`/exit`, `/regen`,
`/clear`, `/read`, `/glob`) and Ollama (`/set`, `/show`, `/load`, `/save`, `/clear`, `/bye`, `/?`).

| command | action | notes |
|---|---|---|
| `/help`, `/?` | list commands | |
| `/exit`, `/quit`, `/bye` | exit 0 | Ctrl+D on an empty line too |
| `/clear` (alias `/reset`) | drop history and KV | system prompt kept |
| `/regen` | regenerate the last answer | KV truncated to before the answer; with temperature > 0 a new seed unless `/set seed` |
| `/undo` | drop the last user + assistant exchange | KV truncated to the longest common prefix |
| `/system TEXT` | replace the system message | invalidates the whole KV (the system message is the prefix) |
| `/set KEY VALUE` | change a request- or session-scoped knob (`temp`, `top_p`, `seed`, `max_tokens`, `stop`, `think`) | load-scoped keys refused with the restart flag to use; session keys re-render (prefill cost printed) |
| `/think on\|off` | thinking switch | the rendered history changes, so part of the KV may be re-prefilled |
| `/show config` | resolved config + hash | |
| `/show stats` | last turn's full stats | `/stats on\|off` toggles the per-turn line |
| `/show tokens` | context usage: `used / ctx`, cached vs history tokens, KV bytes, re-render misses | |
| `/show template` | rendered prompt of the last turn | debugging templates |
| `/read FILE` | prepend a file's text to the next message | llama-cli `/read` |
| `/save FILE`, `/load FILE` | transcript JSON out / in | load re-prefills |

### Input editing and multiline

- Line editing with history (libedit, part of macOS). Ctrl+L clears the screen.
- Multiline: `"""` opens and closes a block (Ollama); a trailing `\` continues the line (llama.cpp); bracketed paste
  (`ESC[200~ … ESC[201~`) inserts a paste verbatim so blank lines in it do not send early.
- Ctrl+D on an empty line exits; with text, it sends.
- Non-TTY stdin (`echo "hi" | lokinfer-chat`) reads one message per line (or `"""` blocks) and exits at EOF, without
  prompt decoration. This is the scriptable path for multi-turn tests.

### Ctrl+C semantics (the guide: one stops the answer, two exit)

What the tools do today (checked in their sources, 2026-11-29):

| tool | Ctrl+C during generation | Ctrl+C when idle |
|---|---|---|
| new `llama-cli` (`tools/cli`; a client of an in-process server over `/v1/chat/completions` SSE) | first sets an atomic `interrupted` flag that aborts the stream | a second press while the flag is set calls `std::exit(130)` from the handler |
| `llama-completion` (interactive) | stops and sets `need_insert_eot` (an end-of-turn is inserted before the next input) | `_exit(130)` |
| Ollama | "Stop the model from responding" | prints "Use Ctrl + d or /bye to exit." and stays |
| mlx_lm.chat | no handler (Python's KeyboardInterrupt ends the program) | same |

lokinfer-chat:

1. **The SIGINT handler only stores to atomics** (`interrupt_requested`, `sigint_count`): async-signal-safe, no
   allocation, no locks, no stdio. (llama-cli's handler calls `fprintf` and `std::exit`, which are not
   async-signal-safe; do not copy that.) The loop checks the flag between tokens.
2. **During generation, the first Ctrl+C** stops at the next token boundary. With pipelining depth 1 the queued step
   completes and its token is kept, so KV and history stay consistent. Latency: one or two decode steps. Print
   `[interrupted]` on stderr; finish `interrupt`.
3. **The partial answer** (`--interrupt keep`) stays in history as an assistant message. The template closes it with
   its end-of-turn token at the next render; the KV keeps its tokens, so the next turn prefills only the end-of-turn
   token plus the new user message (llama-completion's `need_insert_eot` does the same). `--interrupt drop` removes it
   and truncates the KV.
4. **A second Ctrl+C** exits 130 after restoring the terminal (cursor, colors, bracketed-paste mode off). It counts as
   second while the first is still being honoured, or at the prompt within 2 s of the first. A single Ctrl+C at an idle
   prompt clears the line and prints `(Ctrl+C again or Ctrl+D to exit)`.
5. **iPhone (`-d iphone-gpu`)**: generation runs in LokiHost; the first Ctrl+C sends `CANCEL(request_id)`, the phone
   stops at its next token boundary and returns the partial result with timestamps. This needs the streaming /
   concurrent-read design in Benchmarking ("The iPhone design"), because today's session loop handles one frame at a
   time and cannot read a CANCEL while a long request runs.

### Warm-cache multi-turn (the cache logic chat depends on)

On every turn:

1. Re-render the **full** conversation with the template.
2. Tokenize it. Do not concatenate per-turn token lists: the template owns whitespace and special tokens.
3. Compute the longest common prefix (LCP) with the token ids currently in the KV.
4. Truncate the KV to the LCP and prefill only the suffix.

The per-turn stats line shows `cached` and `prefilled`:

```
[turn 3 | prompt 1490 tok: cached 1302, prefilled 188 | TTFT 61.0 ms | 212 tok | TPOT 14.9 ms | 67.1 tok/s | ctx 1702/8192 | finish eos]
```

Why the LCP and not "append the new user message":

- Some templates re-render earlier turns differently. Qwen3-style templates strip `<think>…</think>` from previous
  assistant turns, so the KV (with thinking) no longer matches the re-rendered history (without it); the LCP ends
  inside the previous answer and the turn re-prefills from there. That is correct, and it is why the dashboard's warm
  scenario asserts the cache hit.
- Sampled tokens may not round-trip through text: the model's own ids for its answer can differ from
  `tokenize(detokenize(answer))`. Keep the generated ids in the KV and history and compare ids; when the re-render does
  not reproduce them, the LCP shows it. Count it in `/show tokens` as a "re-render miss".

This is what llama-server's prompt cache reports as `cache_n` and what mlx-lm's prompt cache and Core AI's
`reset(to:)` / `processedTokenCount` implement.

**Overflow** (`--on-overflow`):

- `truncate-oldest` (chat default): drop whole oldest user + assistant pairs (never the system message) until
  `prompt + max_turn_tokens` fits; re-prefill once (cost shown); print `[context: dropped 2 oldest turns]`. A proposal;
  Ollama also drops old context, exact policy not checked.
- `stop`: refuse the turn and suggest `/clear`.
- llama.cpp-style context shift (discard tokens after `--keep` without re-prefill) is **not** offered at first: it
  needs RoPE re-rotation of the kept keys or quality degrades silently; llama.cpp itself has it off by default.

### Pitfalls

- **Per-turn TTFT growing linearly with the turn number.** Symptom: turn 10 is as slow as a cold prompt of the same
  length; the cache is not engaged. Check `cached` in the stats line. Usual causes: the template injected a changing
  early token (a date, e.g. Llama 3.x's "Today Date" system preamble), or history was re-tokenized from text.
- **History and KV disagree after an interrupt or `/regen`.** Symptom: the model "remembers" a dropped answer, or
  output turns to garbage after `/undo`. Invariant to test after every command: `kv_ids == tokenize(render(history))`
  up to the KV length.
- **Signal handler doing I/O.** Symptom: rare deadlocks on Ctrl+C. Only atomics in the handler.

### Sources

- llama.cpp `tools/cli` (`cli.cpp` signal handler, `cli-context.cpp`: `/exit /regen /clear /read /glob`, `[ Prompt | Generation ]` line): https://github.com/ggml-org/llama.cpp/tree/master/tools/cli ; completion `sigint_handler` / `need_insert_eot`: https://github.com/ggml-org/llama.cpp/tree/master/tools/completion
- Ollama interactive mode (commands, `"""`, Ctrl+C): https://raw.githubusercontent.com/ollama/ollama/main/cmd/interactive.go
- mlx_lm.chat (`q` / `r` / `h`, `--max-tokens` 256): https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/chat.py
- LM Studio `lms chat`: https://github.com/lmstudio-ai/lms/tree/main/src/subcommands/chat
- MLX Swift llm-tool: https://github.com/ml-explore/mlx-swift-examples/tree/main/Tools/llm-tool
- Qwen3 "No thinking content in history": https://huggingface.co/Qwen/Qwen3-8B

## Serving: lokinfer-server (OpenAI-compatible, for coding agents)

User guide: `docs/server.md`; internals: `docs/server-architecture.md`; phase notes `docs/impl-notes/lokinfer-server-s*.md`.
A ported model is servable when its exported folder (`models/<family>/export_text.py`) has everything the C++ pipeline
needs, plus three things the server reads from the manifest:

1. **`tool_format`**: the native tool-call syntax (`gemma4`, `hermes_json`, `llama3_json`, `none`). A new syntax = a
   new parser in `src/text/output_parser.cpp` (`ToolFormat`, `toolFormatFromName`) with Catch2 goldens in
   `tests/unit/test_text_output_parser.cpp`, built from the model's chat template AND the reference servers' parsers
   (llama.cpp `common/parsers/`, vLLM `tool_parsers/`, mlx-lm `tool_parsers/`): checkpoints emit variants the template
   never shows (Gemma 4: `<|tool_call>:NAME{` without `call`, a call ended by `<turn|>` instead of `<tool_call|>`, a
   call opened inside an unclosed thought).
2. **`reasoning`** (`open`, `close`, `label`): the thinking markers, so thoughts go to `reasoning_content`; check what
   the template prefills when thinking is off (Gemma 4 prefills an empty thought block, except after a tool response).
3. **`decode_b<N>`** (optional): the decode step of N slots as one forward (`build_decode_batch`), used when several
   slots decode at once. Check whether it is batch-invariant (the 1B is; the Gemma 4 26B MoE is not) and that it is
   actually cheaper than N single steps (on the 26B MoE it costs ~2x one step).

Also: `stop_ids` must hold every end-of-turn id the model emits (the stop-set rule above), and the template's
generation prompt must re-render identically in history up to a short tail (the server's warm-slot rule allows
`warmTailIds` ids; Gemma 4 needs 4), otherwise every agent turn re-prefills its whole history.
Gates: `tests/python/test_server_real_model.py` with `LK_SERVER_REAL_MODEL=<id>` (prompt ids = the in-process pipeline
= the E2E goldens, greedy output ids through HTTP = the pipeline, stream = non-stream, warm = cold, tool round trip,
thinking, cancel, pi end to end). Lessons from the Gemma 4 26B: never let two processes hold a 15 GB model on a 32 GB
Mac (the server and an in-process reference: GPU timeout at warm-up); give every request a fresh sampling seed unless
it sends one (agents resend identical contexts).

Lessons from Mistral 5 Nano (2026-12-22):
- **Effort levels**: a template with its own reasoning levels and no thinking-off (MN5: low / high / max) needs a
  manifest `reasoning_effort_map` (OpenAI none / minimal / low / medium / high / xhigh -> the template's values), or the
  agent's thinking level does nothing (or the template raises). Tests that assume "thinking off by default" must branch.
- **Recommended sampling**: put the model card's sampling in `e2e_options.json` `*/chat` (MN5: temperature 1.0, top_p
  1.0, min_p 0.005) and benchmark the sampled decode against greedy: with a 262k vocabulary a full-vocab sort per token
  was 45 % of decode (fixed in the sampler: min_p filters on the logits first). A `top_k 1` control takes another code
  path and hides it.
- **Context size for agents**: measure speed at context DEPTH, not with long prompts (bench/server/depth.py; llama-bench
  `-d` convention): a 2k-token turn over 0..229k cached tokens. If decode slows with the configured context although
  decode reads only the filled rows, sample the process for `IOGPUCommandQueueSubmitCommandBuffers`: past ~13 GB wired,
  macOS 27 re-wires the queue's residency set before every command buffer; the fix is the manifest's
  `runtime_settings: {"gpu.detach_min_mb": 64}` (docs/big-models.md). The real cost of a big window is a cache miss
  (the whole conversation re-read: 133k tokens = 5.3 min on MN5).
- **Recurrent state**: cross-slot prefix copy can't work (copyPrefixFrom = 0); its server test skips such models.
- **Agent-level bench**: bench/server/pi_task.py (pi's real coding traffic against each server, solved + wall time).

## E2E Text Models results Dashboard

A new page, distinct from `perf/results.html`, with the same look and interaction. **Same design rule as the model
results page (user, 2026-11-30): strictly structured JSON results + a simple HTML viewer rendering everything
client-side, and the two pages kept as consistent as possible in structure, implementation and logic, reusing as much
code as possible; differences only where the data differs (scenarios instead of shapes, two metrics instead of one).**
Details and the checklist: docs/perf-dashboard.md "One design for both result pages". Lesson from the first build: a
page written from scratch "to the spec" drifted from the model results page in layout and logic and had to be redone;
start from results.html's code. Each card is one (model variant,
platform device) that is actually supported; empty cards are not allowed (user). The X axis is that card's scenario
list. Two charts per card, TTFT and TPOT, bars per engine. Most choices below are user decisions, listed so agents
implement them exactly.

### Scenarios

**Principles** (user): a handful of fixed ISL/OSL pairs, each chosen for what it stresses, not a grid; one multi-turn
warm-cache scenario, all others cold KV; real prompts stored in the repo, the same every run; per-device scenario
sets.

Proposed initial set (numbers adjustable per model; keep the roles):

| id | ISL / OSL (tokens) | stresses | devices |
|---|---|---|---|
| `chat-short` | 128 / 256 | latency floor: template, tokenize, small prefill; short-context decode | all |
| `answer-long` | 256 / 1024 | sustained decode, KV growth, thermal (phone) | all |
| `prompt-long` | 2048 / 128 | prefill throughput (TTFT dominated by prefill) | all where it fits |
| `prompt-xl` | 8192 / 128 | long-context prefill and attention; decode at a deep KV | Mac; phone only if memory allows |
| `balanced` | 1024 / 512 | middle of the distribution | all |
| `multiturn-warm` | turn 4 of a fixed 4-turn chat: ~1500 cached + ~200 new / 256 | prefix reuse: TTFT should scale with the *new* tokens | all |

These loosely mirror MLPerf Client's categories (content generation 128/256, creative writing 512/512, structured text
830/256, code analysis 1856/128, summarization 3906/128 and 7631/128).

Per-device sets come from a scenario file. An iPhone card omits `prompt-xl` when weights + KV(8192+128) + activations
exceed the app budget; the card's subtitle lists omitted scenarios and why.

**Building exact-length prompts from real text**:

1. A real document in the repo (`bench/e2e/prompts/<id>.txt`, license-compatible) and a fixed instruction
   ("Summarize the following …").
2. Binary-search the number of content tokens so that `len(tokenize(render(system?, user=instruction + content))) ==
   ISL`, with lokinfer's tokenizer and the model's template, thinking off.
3. Cut on a token boundary, decode the cut to text, re-render and re-tokenize; repeat until the round trip holds
   (detokenize / retokenize can merge across the cut; vLLM's random dataset hits the same problem and retries).
   - **Templates that trim the content** (Gemma 4: `message['content'] | trim`): a cut ending in whitespace renders
     shorter than its token count, so some ISLs have no cut at all (Gemma 4 31B, 8192 on long.txt: lengths jump 8190
     to 8193). Neither stepping back nor cutting on characters helps there. Fix: start the excerpt a few tokens later
     (`bench/e2e/scenarios.py _fit`, first start that fits).
4. Store the final text **and** the expected token ids (or their sha256) per model family in
   `bench/e2e/scenarios/<model>/<scenario>.json`; commit them; never regenerate them at bench time.
5. ISL counts the **full rendered prompt** (template tokens included): that is what the engine prefills.

**The multi-turn scenario**:

- Turns 1-3 use stored user messages **and stored assistant answers**, so every engine has an identical history and
  identical timed-turn input ids. Turn 4 is timed.
- Per run: flush the cache; prefill turns 1-3, untimed, **through the request path a chat would use**, so each
  engine's own reuse mechanism holds them; time turn 4.
- An engine with no in-process prefix reuse gets `warm: unsupported` and is measured cold.

### Exact TTFT/TPOT measurement points

TTFT and TPOT only (user decision), defined in "CLI Tool: Decode": `ttft = t_first_emit − t_submit`,
`tpot = (t_last_emit − t_first_emit) / (n_out − 1)`. Additional rules:

- One clock for every engine on a device: `CLOCK_UPTIME_RAW`, read by the harness inside the engine's token / text
  callback, in the engine's process (Mac) or app (iPhone).
- `t_submit` is stamped immediately before handing the **message list** to the engine's own render + tokenize +
  generate path, never after tokenization (the guide counts template and tokenizer in TTFT).
- `t_first_emit` / `t_last_emit` are stamped when the engine hands over the first / last **non-empty** decoded text.
  Each engine uses its own detokenizer.
- Excluded: model load, warm-ups, USB transport (iPhone), terminal rendering.

**Why the engines' self-reported stats cannot be used** (each reports a different interval):

| engine | self-report | what it actually measures |
|---|---|---|
| `mlx_lm` `stream_generate` | `prompt_tps` | clock starts after tokenization and template; stops when the first token is yielded (prefill + first sample) |
| `mlx_lm` | `generation_tps` | `(n + 1) / time since the first token`: counts the first token in the numerator but not its time |
| llama.cpp | `prompt eval time`, `eval time` (`llama_perf_context_data`) | libllama compute only: no tokenization, template or sampling |
| `llama-bench` | pp / tg | synthetic phases on random tokens; tg at a depth whose prefill is untimed; no TTFT |
| Ollama | `prompt_eval_duration` | only uncached tokens; adds HTTP / JSON layers |
| MLX Swift `llm-tool` | `promptTime` | includes the first token |
| ExecuTorch runner `Stats` | `first_token_ms − inference_start_ms` | the same TTFT shape as ours, but the runner takes an already formatted string (no template) |

The vLLM docs say it directly: compare "measurement points and formulas rather than the metric names alone". So every
engine gets an **in-process harness adapter** (user decision) that runs that engine's real pipeline and stamps the
clock at the same points.

### Harness adapters

**Process layout.** One engine per worker process on the Mac, one engine per app on the iPhone. Never several engines
in one process: lokinfer measured big-model rankings inverting when several variants shared one process
(docs/benchmarking.md, 2026-11-17), weights must never be held twice, and the phone holds one model at a time. A Mac
orchestrator (Python) starts workers, rotates them, collects JSON lines, and does nothing timed itself.

Common interface (Python worker on the Mac; Swift / C++ inside the app on the iPhone):

```
class Adapter:
    name, version (git sha / package version), supports(variant, device) -> bool
    load(model_files, knobs) -> None              # untimed; knobs = this engine's committed best lossless set
    render_and_tokenize(messages, kwargs) -> ids  # untimed; for the identical-ids assertion
    flush_cache() -> None                         # cold scenarios
    generate(messages, kwargs, max_tokens, ignore_eos, on_delta(text, n_tokens_so_far)) -> Result
        # the harness stamps t_submit before calling and stamps inside on_delta (non-empty text only)
    cache_stats() -> {cached_tokens, prefilled_tokens} | None   # warm-scenario engagement evidence
```

Per engine (API names checked against current sources on 2026-11-29; re-check when pinning a new version):

- **lokinfer**: the E2E pipeline's C++ API (nanobind on the Mac, direct inside LokiHost).
- **llama.cpp (Mac and iPhone)**: a small C++ shim against the pinned llama.cpp (`<baselines>/llama.cpp`,
  LOKINFER_PIN.txt): `ctypes` on the Mac, linked from the XCFramework in the iPhone harness app.
  - Inside the timed region: `common_chat_templates_apply` (model template passed explicitly) → `llama_tokenize` →
    `llama_decode` on the prompt (batch `-b` / `-ub` as tuned) → greedy sampler chain → `llama_token_to_piece` with
    UTF-8 hold-back → `on_delta`.
  - Cold: `llama_memory_clear`. Warm: keep the memory, `llama_memory_seq_rm` from the LCP, decode the suffix (what
    llama-server's prompt cache does; it reports `cache_n`).
  - Do not use llama-cpp-python (lags upstream, adds a layer). Do not use the new `llama-cli`: it is an HTTP / SSE
    client of an in-process server.
- **MLX (Mac, Python)**: `mlx_lm.stream_generate` in the worker.
  - `tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)` **inside** the timed
    region (stream_generate itself starts its clock after tokenizing).
  - Forced OSL: empty `tokenizer._eos_token_ids` (the `mlx_lm.benchmark` approach) and pass `max_tokens=OSL`.
  - `stream_generate` yields responses whose `text` can be empty (detokenizer hold-back): stamp only non-empty text.
    At `max_tokens` it breaks before yielding the last token's text, which arrives in the final response after
    `detokenizer.finalize()`: that response is `t_last_emit`. Count tokens with `generation_tokens`.
  - Warm: `make_prompt_cache(model)` reused across turns and `trim_prompt_cache` to the LCP; cold: a fresh cache.
- **MLX Swift (Mac CLI and iPhone app)**: `MLXLMCommon` from mlx-swift-lm: the model container's processor prepares
  `UserInput(chat:)` (template + tokenize, inside the timed region), then a `TokenIterator` / `generate` stream with
  `GenerateParameters(temperature: 0)`; a persistent KV cache array for warm. The existing
  `<baselines>/llama3-mlx-swift` harness is the starting point.
- **Core AI (Mac and iPhone)**: the `coreai-models` Swift package. Its `InferenceEngine.generate(with: [TokenId],
  samplingConfiguration:, inferenceOptions:)` takes **token ids**, so the adapter renders with the package's tokenizer
  loader + swift-jinja inside the timed region, then iterates the output sequence. Cold: `reset(to: 0)`; warm:
  `reset(to: lcp)` using `processedTokenCount`. Create with `EngineFactory.createEngine(bundle:options:)`; the
  pipelined engine is a lossless knob. Starting point: `<baselines>/llama3-coreai`.
- **ExecuTorch (only if it is in the top 3-4 for the device)**: `TextLLMRunner::generate(prompt, config, token_cb,
  stats_cb)`. It takes a formatted string, so the adapter renders the template itself inside the timed region. Set
  `GenerationConfig{echo = false` (default true: the prompt would come back through `token_cb`), `temperature = 0`
  (default 0.8), `ignore_eos = true`, `max_new_tokens = OSL}`. Cold: `reset()`; warm: keep the runner's position and
  prefill only the suffix (supported only when the suffix follows the kept prefix exactly).
- **Engine eligibility** (user): only identical weights or a lossless conversion. f16: lokinfer, llama.cpp F16 GGUF,
  MLX / MLX Swift fp16, Core AI exported with `--compression none --compute-precision float16`. Q4_K_M: llama.cpp (and
  lokinfer's q4_k_m). MLX 4-bit: MLX / MLX Swift (and lokinfer's 4bit, which mirrors that format). `supports()` encodes
  this; no row otherwise.
- **Best lossless knobs per engine** (user): each adapter has a committed knob file with `_why` lines. llama.cpp:
  `-ngl 99` (all layers), `-fa on` (or `auto`), `-b` / `-ub` tuned, f16 KV. MLX: `prefill_step_size` tuned, no
  `kv_bits`. Core AI: pipelined engine, prefix cache on only for the warm scenario. lokinfer: its tuned runtime options.
  Quantized KV is lossy and forbidden.

### Assertions (a row is recorded only if all pass)

1. **Identical input token ids.** Each engine's `render_and_tokenize(messages)` equals the stored scenario ids. On
   mismatch fix the configuration (usually pass the HF template explicitly, or fix BOS: a doubled BOS is the classic);
   do not record. Once per (engine, scenario) per session, untimed.
2. **Forced OSL**: `n_out == OSL` on every timed run. An engine that stopped early has a lower E2E and a TPOT over a
   shorter KV. Symptom when skipped: one engine's TPOT looks 10 % better on `answer-long`.
3. **Token sanity**: greedy output ids compared with lokinfer's up to the first natural EOS; store
   `first_divergence_index`. Not a gate (f16 reassociation flips near-ties), but divergence before token 5 means
   wrong weights or template, and the row is held for review.
4. **Cold means cold**: `flush_cache()` before each cold run, and `cached_tokens == 0` when the engine reports it.
   Never rely on "a different prompt": the harness reuses the same prompt on purpose. Symptom when broken: round-2
   TTFT of a cold scenario is a fraction of round 1's.
5. **Warm means warm**: the timed turn shows `cached_tokens == expected_cached` (± a template-defined slack of a few
   tokens) and `prefilled == ISL_turn4 − cached`. This is an engagement metric next to the outcome metric: a warm row
   whose cache never engaged measured nothing, and the harness refuses it. Symptom when broken: warm TTFT ≈ cold TTFT
   of the same total length.
6. **Thinking off** (user): the rendered prompt contains the model's thinking-off marker (Qwen3: the empty
   `<think>\n\n</think>` block with `enable_thinking=False`) and the output starts without a thinking block.

### Protocol per card

- **Warm process** (user): each worker loads once per block, then warm-up requests of the card's shortest scenario
  until ≥ 3 requests **and** ≥ 1 s of work (the dashboard's existing rule: DVFS needs time, not just a count), then
  the timed requests.
- **Rounds** (default R = 3, n = 3 timed requests per block). In each round every engine runs every scenario; the
  engine order rotates every round (A B C, B C A, C A B) so drift averages out instead of biasing whichever engine runs
  second.
- **Cool-downs and thermal**: "General guidelines for benchmarking", Thermal protocol.
- **Same session on the Mac.** All engines of a Mac card are measured in one interleaved session; a number from another
  session is not a baseline.
- **iPhone baselines are reused** (user protocol, docs/benchmarking.md 2026-11-28): baseline rows are measured with the
  full protocol and re-measured only when their build or model file changes; iteration runs measure lokinfer and
  compare with the recorded rows (their spread included). A `#1` verdict on a close bar (gap < 2 × the larger spread)
  needs one interleaved verdict session with the baseline apps on the same day.
- **The noise rule** (user-approved), per engine × scenario × metric:
  - median of each round's n runs; `value` = median of the R round medians; `spread` = max − min of the round
    medians;
  - two engines are **tied** when `|value_A − value_B| ≤ max(spread_A, spread_B)`; otherwise the lower value is
    **ahead** (both metrics are lower-is-better);
  - lokinfer is **#1** on a card when it is ahead or tied against every engine on every scenario and metric, with no
    clear loss (the verdict; the port's goal is stricter: a clear lead on every cell, a tie is not done). Verdicts: `#1 (ahead everywhere)`, `#1 (ties: <list>)`, `not #1 (loses: <list>)`;
  - when `spread / value > 10 %` for a bar, show "unresolved: re-run" (add rounds up to R = 5, then report as is). A tie
    decided by a huge spread carries no information. This is the same 10 % rule as the E7 ladder (Overall planning).

### Result schema

The E2E page has its own store, `perf/e2e-results.json`, written by a small `bench/e2e_perfdb.py` that reuses
`bench/perfdb.py`'s machinery: the flock on `/tmp/lokinfer-perfdb.lock`, the atomic temp-file + `os.replace` write, the
key `(section, model, device, case, impl)` with `section = "e2e"`, `case = scenario id`, device names `Mac GPU` /
`iPhone GPU`, and the no-replace rules (a measurement never replaces a faster one taken hotter, in Low Power Mode or on
battery). It differs in holding two metrics per entry, which perfdb's single `value` cannot. One entry:

```json
{"section": "e2e", "model": "Llama-3.2-1B-Instruct f16", "device": "iPhone GPU", "case": "chat-short",
 "impl": "lokinfer", "unit": "ms",
 "ttft": {"value": 61.2, "spread": 1.4, "round_medians": [60.9, 61.2, 62.3], "p10": 60.4, "p90": 63.0, "n": 9, "outliers": 0},
 "tpot": {"value": 21.70, "spread": 0.21, "round_medians": [21.62, 21.70, 21.83], "p10": 21.5, "p90": 22.1, "n": 9, "outliers": 0},
 "isl": 128, "osl": 256, "n_out_all_equal_osl": true, "cached_tokens": 0, "input_ids_sha256": "…",
 "first_divergence_index": null, "engine_version": "lokinfer <sha>", "knobs": {"…": "best lossless set"},
 "config_hash": "…", "rounds": 3, "repeats": 3, "order": "rotated", "session": "2026-12-01T10-32-00",
 "state": {"thermal_runs": {"nominal": 7, "fair": 2}, "low_power_mode": false, "power": "AC"},
 "measured_at": "2026-12-01T10:32:00", "raw": "perf/e2e-raw/2026-12-01T10-32-00.jsonl",
 "notes": "cool 60 s per model; LokiHost GENERATE v1"}
```

A metric with no samples is `null` (never NaN or 0). Every per-run raw record (all timestamps, id hashes, thermal,
memory) goes to the append-only `perf/e2e-raw/*.jsonl`: the artifact behind each number, and the history that "beat
yourself" needs.

### Sources

- vLLM bench client timing and TPOT, `--ignore-eos`, random-dataset retokenize retries: https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/serve.py ; https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/lib/endpoint_request_func.py ; https://docs.vllm.ai/en/latest/design/metrics.html
- NVIDIA AIPerf metric reference (TTFT skips non-content responses, ITL formula, client-side counting): https://docs.nvidia.com/aiperf/latest/reference/ai-perf-metrics-reference ; "LLM Inference Benchmarking: Fundamental Concepts": https://developer.nvidia.com/blog/llm-benchmarking-fundamental-concepts/
- MLPerf Client (ISL/OSL categories): https://mlcommons.org/benchmarks/client/ ; https://github.com/mlcommons/mlperf_client
- MLPerf Inference rules (TTFT / TPOT): https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc
- mlx-lm `stream_generate` timing and `benchmark.py` (EOS emptied): https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/generate.py , https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/benchmark.py
- llama-bench: https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/llama-bench/README.md ; llama.h memory API: https://raw.githubusercontent.com/ggml-org/llama.cpp/master/include/llama.h
- ExecuTorch `GenerationConfig` (`echo`, `ignore_eos`, `temperature` defaults): https://raw.githubusercontent.com/pytorch/executorch/main/extension/llm/runner/irunner.h ; `text_llm_runner.h`
- Core AI LLM package (`InferenceEngine`, `EngineFactory`): https://github.com/apple/coreai-models (`swift/Sources/CoreAILanguageModels/InferenceEngines/`)
- Qwen3 thinking switch: https://huggingface.co/Qwen/Qwen3-8B
- lokinfer: bench/perfdb.py, docs/benchmarking.md, docs/baselines.md §4 (iPhone harness apps)

## General guidelines for writing tests

The forward pass already has its rules: docs/correctness-testing.md covers the float64 goldens, the f16 bounds measured
against torch f16's own error, the near-tie rule and the three tiers. This section is the **cross-cutting framework**
for the rest of the pipeline: text -> template -> tokens -> prefill / decode on a KV cache -> sampler -> streamed text,
plus the loop's control (stop, interrupt, multi-turn). It covers the tiers, the oracles, the golden formats, the file
layout, the quality gates and the time budget.

Component-level test lists live with their components and are not repeated here:
- Tokenizer "Tests (oracles, corpora, edge cases)";
- KV Cache "Unit and correctness tests";
- Sampler "8. Tests";
- Generation Loop tests;
- Text Templates "Testing templates against HF".

This section only adds what those lists lack. Every recipe names its **oracle** (what "correct" means), its
**tolerance** (fixed before the first run) and its **tier**.

### The three kinds, mapped onto lokinfer's tiers

| kind (guide) | what it covers here | tier | runs on |
|---|---|---|---|
| unit | tokenizer / template goldens, sampler on toy distributions, KV ops on tiny tensors, streaming detokenizer on fixed id lists, stop matcher, config parsing | default (seconds) | Mac (Catch2 + pytest), phone (C++ suite via `scripts/ios_deploy.sh`) |
| small correctness | tokenizer fuzz vs HF (seeded slice), sampler chi-square, the tiny-model pipeline tests (reuse == recompute, chunking, rollback, interrupt), prefill-vs-decode self-consistency on the tiny model | default (a small slice) + slow (the full slice) | Mac; phone for the C++ parts and the tiny model |
| E2E correctness | greedy golden vs the reference, equivalent paths on the real model, teacher-forced KL on a fixed corpus, self-consistency on the real model, Mac vs iPhone, optional lm-eval | default: ONE short greedy case on the smallest model of the family; slow: other greedy cases + equivalent paths + a teacher-forced slice; long: the full corpus (+ lm-eval when the variant is lossy) | Mac and phone (the on-device pipeline command) |

The forward-pass placement rule applies: **new code paths go in the default tier, longer inputs go in slow / long**.
- A test that only adds length (a 4k prompt instead of 512) never goes in default.
- A test must go in default when it exercises a path nothing else reaches: a chunk boundary, the KV growth step, a stop
  string spanning two tokens.

**Tiny-model trick (default tier).** Pipeline-logic tests (cache reuse, chunking, rollback, interrupts, stop handling)
do not need real weights.
- Build a 2-layer model of the same architecture: `AutoModelForCausalLM.from_config` with the real config shrunk to
  hidden 64-128 and 2 layers, keeping the same head_dim, GQA ratio, RoPE type and sliding-window layout, with the real
  vocab or a truncated one.
- Seed the weights and save them once in the test cache. The model loads in milliseconds and runs every path.
- mlx-lm's cache tests work the same way: generate with and without a prompt cache, require identical tokens and
  `allclose` logits.
- Pitfall: random weights give flat distributions, so near-ties are everywhere. Scale the LM head (x 5-10) so the top-2
  gaps are large, and still apply the near-tie rule.

Real-model tests then only have to prove the numerics, not the plumbing.

**Llama 3 port (2026-11-29): the tiny model was not needed.** The family's smallest real model (Llama 3.2 1B) runs every
pipeline-logic test (prefix reuse, pipelined vs synchronous, stops, context limit, chat mode, sampling seeds, teacher
forcing) in 3-15 s on the Mac and 15 s on the phone, with real (peaked) distributions, so no near-tie handling for
random weights. Build the tiny model only when the family's smallest model is too slow for the default tier (> ~30 s)
or does not fit the phone.

### Proposed file layout and golden formats

| what | where | notes |
|---|---|---|
| C++ unit (tokenizer, template engine, sampler, KV ops, detokenizer, stop matcher, tiny pipeline) | `tests/unit/test_text_*.cpp` (Catch2, tag `[text]`) | runs in the phone suite unchanged |
| Python vs-HF tests (tokenizer, templates, fuzz, chi-square) | `tests/python/test_text_*.py` | reference imports are confined to fixtures, as `test_speech_tokenizer.py` already does |
| model E2E (greedy golden, equivalent paths, teacher-forced, self-consistency) | `tests/models/test_<family>_e2e.py` | markers `slow` / `long`; `--device=iphone` routes through the pipeline command |
| CLI tests (`lokinfer-decode`, `lokinfer-chat` in a pty) | `tests/python/test_text_cli.py` | tiny model, no GUI, no audio |
| small committed goldens | `tests/data/text/<model>/{tokenizer,template}.json` | < ~1 MB each, reviewed in diffs |
| generated / large references | `~/.cache/lokinfer/<model>/ref/` (existing convention) | regenerated by `models/<family>/pipeline_reference.py` |

Golden formats. Every file carries a `manifest` object, which tests verify against the files they load:
- `repo`, `revision` (sha);
- the sha256 of `tokenizer.json`, the chat template and `generation_config.json`;
- the `torch`, `transformers` and `tokenizers` versions;
- the generating script and its git commit;
- the template kwargs (`date_string`, `enable_thinking`, ...);
- the date.

The goldens themselves:
- `tokenizer.json` (golden):
  `{"manifest": ..., "cases": [{"text", "parse_special": bool, "add_special": bool, "ids": [...]}]}`.
- `template.json`:
  `{"manifest": ..., "cases": [{"name", "messages", "kwargs", "add_generation_prompt", "text", "ids"}]}`.
- Fuzz blob `tok_fuzz_<seed>.bin`, written once on the Mac so the phone needs no Python. It is a little-endian
  header (`magic`, `n_cases`, `seed`, generator id) followed by records `u32 n_bytes, bytes, u32 n_ids, i32 ids[]`.
  It is shipped as a content-addressed blob (RUN2 `put_tensor`, uploaded once).
- Greedy goldens: reuse the forward-pass goldens (`models/<family>/goldens.py`, `.npz`):
  - the torch-f16 greedy tokens, which are the teacher-forcing sequence;
  - the f64 argmax and top-2 gap at every decode row (G-true / G-f16w).

  Add a text-level JSON next to them: `{messages, kwargs, rendered_text, prompt_ids, gen_ids, gen_text}`.
- Teacher-forced reference `tf_<corpus>_c<ctx>.npz`, where N = corpus tokens and M = scored positions:

  | array | shape |
  |---|---|
  | `tokens` | i32[N] |
  | `scored` | i32[M] |
  | `topk_ids` | i32[M, 64] |
  | `topk_logp` | f32[M, 64] |
  | `tok_logp` | f32[M] |
  | `tail_mass` | f32[M] |
  | `gap_f64` | f32[M] |
  | `argmax` | i32[M] |

  Store the same per-position statistics for torch f16 against the same truth, so the gate's reference error is
  computed once, not on every run.

### What the component lists lack (cross-cutting additions)

**Tokenizer.** The oracle is the HF tokenizer of the pinned revision. Tolerance: none, ids must be identical.
- **Seed strings.** Start from llama.cpp's `CHK_TXT` (`convert_hf_to_gguf_update.py`; it is also the string whose hash
  picks the pre-tokenizer):
  - whitespace runs mixing `\n`, `\t` and spaces;
  - `🚀 (normal) 😶‍🌫️ (multiple emojis concatenated) ✅ 🦙🦙`;
  - the digit runs `3 33 ... 33333333`, `3.3 3..3 3...3`;
  - Khmer;
  - `?我想在apple工作1314151天～`;
  - `------=======`, `нещо на Български`;
  - quote / backtick / dot / `!` / `?` runs;
  - the contractions line (`I've been 'told he's there, 'RE you sure? 'M not sure I'll make it, 'D you like some tea?
    We'Ve a'lL`).

  Add:
  - `"\r\n"`, U+00A0, U+2029;
  - a BOM;
  - NUL inside text;
  - combining marks;
  - Devanagari / Thai / Burmese;
  - a 4-byte codepoint;
  - code with tabs, JSON;
  - one paragraph per language of the benchmark prompts.
- **Both special-token modes.** Encode the same strings with special-token parsing off (user text) and on (template
  text).
  - User text containing `<|im_end|>` or `<|eot_id|>` must tokenize as ordinary text, otherwise a user can end their
    own turn. This is llama.cpp's `parse_special` and HF's `split_special_tokens`.
  - Add `"<s>a"`, `"a </s> b"`, and special tokens with every whitespace neighbour (llama.cpp's `generator_added_lr_strip`).
- **BOS policy.** The rendered template already contains BOS, so it is encoded with `add_special_tokens=False`.
  Assert exactly one BOS in the prompt ids (the double-BOS trap).
- **Fuzz vs HF.** Port the generators of llama.cpp `tests/test-tokenizer-random.py`. Each of them generates 100 cases
  by default upstream:
  - `generator_custom_text`, `..._edge_cases`;
  - `vocab_words`, `ascii_lr_strip`, `apostrophe`, `added_lr_strip`;
  - `random_added_tokens`, `random_chars`, `unicodes`, `random_unicodes`;
  - `random_vocab_chars`, `random_vocab_words`.

  Seeded. Default tier: 200 cases per generator; slow: 10 000. On a mismatch, print the first differing index with a
  -2..+5 token window and the hex codepoints. The first mismatch is what explains a pre-tokenizer regex bug.
- **Whole-file compare (slow).** One id per line, diffed, with both sides' timings (llama.cpp `test-tokenizer-0.sh`,
  which runs `test-tokenizer-0.py` with AutoTokenizer against the C++ side). Corpora:
  - wikitext-2 raw test (the KL corpus, so its tokenization is itself tested);
  - a few FLORES-200 languages;
  - code;
  - the benchmark prompts.

**Chat templates.** The oracle is `apply_chat_template(..., tokenize=False)`, then `tokenize=True`, at the pinned
revision. Tolerance: byte-identical text AND identical ids.
- **Model variables, pinned.** Llama 3.1's `date_string` defaults to today, so pin it in goldens and config, or every
  golden breaks tomorrow. Qwen3: `enable_thinking`. gpt-oss: harmony, rendered with `openai-harmony` when the HF
  template differs.
- **Engine oracle.** llama.cpp `tests/test-jinja.cpp -py` renders each case with Python `jinja2` as the expected output.
  Copy the idea: every template feature a supported model uses gets one case, rendered by lokinfer's C++ engine and by
  `jinja2` (HF uses `ImmutableSandboxedEnvironment`).
- **Multi-turn prefix property** (critical for KV reuse). Check whether `ids(render(conv[:n]) + generated_n)` is a
  prefix of `ids(render(conv[:n+1]))`.
  - It is false for templates that rewrite history: Qwen3 drops old thinking, and some templates re-render the system
    block.
  - The test records the property per model rather than demanding it. The pipeline reuses the KV only up to the longest
    common prefix (LCP), and warm == cold (below) proves it.
- **Stop set.** It comes from `generation_config.json`. Llama 3: {128001, 128008, 128009}; checking only `<|eot_id|>`
  runs away when the model emits the base EOS.

**Sampler.** Additions to the Sampler section's list:
- **llama.cpp toy table** (`tests/test-sampling.cpp`, on p = {0.1, 0.2, 0.3, 0.4}, tolerance 1e-5 after
  renormalization):

  | sampler | expected |
  |---|---|
  | top-k 3 | {0.44444, 0.33333, 0.22222} |
  | top-k 0 | no-op |
  | top-p 0.7 | {0.571429, 0.428571} |
  | top-p 0.8 | the top-3 renormalized |
  | min-p 0.26 / 0.49 | {.2, .3, .4} / 0.9 |
  | min-p 0.51 / 0.74 | {.3, .4} / 0.7 |
  | min-p >= 0.76 | {1} |
  | temperature 0 | one-hot |
  | top-n-sigma 1 | {0, 0, 0.428571, 0.571429} |
  | top-n-sigma 0 | **no-op** (changed by their PR #13345; it used to mean greedy) |
- **HF `test_logits_process.py` cases:**
  - top-p 0.8 on [0.3, 0.1, 0.1, 0.5] keeps {0.3, 0.5};
  - repetition penalty divides positive logits and multiplies negative ones;
  - `min_tokens_to_keep` overrides k / p;
  - processors never modify their input in place.
- **Order of operations.** The engines differ:
  - HF warpers: Temperature -> TopK -> TopP -> MinP -> Typical -> Epsilon / Eta.
  - llama.cpp's default chain: penalties -> dry -> top_n_sigma -> top_k -> typical -> top_p -> min_p -> xtc ->
    temperature.

  With temperature first, the nucleus widens with T; with temperature last, it does not. lokinfer documents its order
  per preset and tests it. A sampler compared with an engine uses that engine's order.
- **Distribution.**
  - The Sampler section's chi-square, rejecting at p < 1e-4 with fixed seeds, is lokinfer's rule.
  - vLLM's `TestFlashInferDistributionMatch` is a cheaper model: vocab 32, N = 50 000 draws, seeded, a hard check of
    zero draws outside the support, and chi-square on the in-support bins.
  - Run it once per sampling implementation: CPU multinomial, GPU inverse-CDF, Gumbel-max. Each has its own failure: a
    wrong cumulative sum, a uniform drawn in [0,1] instead of (0,1), `log(0)` in the noise.
- **GPU vs CPU masks.** Masks are identical except for tokens tied with the cut value. vLLM's top-k/top-p test accepts
  <= 3 kept tokens on rows built to tie.
- **Triage rule.** A sampler bug looks like a model bug (temperature applied twice, no renormalization after a cut).
  Rerun greedy: if the greedy output is right, the bug is in the sampler.

**KV cache.** Additions to the KV section's list:
- **Poison memory, designed to fail.** Fill the unused slots, the padding and the slots past a rollback point with
  NaN / 1e4 sentinels. A mask or length bug then fails loudly instead of reading zeros (vLLM issue #641: uninitialized
  cache slots holding NaN).
- **Extend kernel.** A multi-token prefill on an existing cache (SGLang's "extend": q_len > 1 with k_len > q_len) is
  the shape that plain prefill and plain decode kernels both miss. Cover B = 1, B crossing a chunk boundary, and B
  ending exactly on a boundary.
- **Trim.** mlx-lm `test_trim_cache`:
  - trimming more tokens than remain returns what was left;
  - a rotating cache that has wrapped past `max_size` cannot be trimmed (returns 0);
  - quantized caches trim like plain ones.

  The pipeline must handle a refused trim by recomputing.
- **Stale-hit control.** A cache that should miss must miss: change the system prompt, the template sha or the date,
  and assert reused tokens == the LCP, never more. Production cache tests pair a "must hit 100 %" working set with a
  "must hit 0 %" over-capacity set. A hit where the cache should refuse is a correctness bug, not a speed-up.

**Streaming, stop, interrupt.** Additions to the Generation Loop list:
- **Streaming == full decode.** Feed recorded id lists one id at a time and assert:
  - `"".join(deltas) == decode(all_ids)`;
  - every delta is valid UTF-8, with no U+FFFD unless the full decode has one.

  Texts:
  - CJK (`我很感谢你的热情`, `こんにちは！私の名前はAI`);
  - emoji ZWJ sequences, flags, skin tones;
  - Burmese (incomplete UTF-8 across tokens, vLLM PR #9625);
  - byte-fallback `<0xE2>` tokens;
  - `"a ,b"`, `"3 3"`, JSON (mlx-lm `test_tokenizers.py`);
  - adjacent special tokens.

  Each one with and without a prompt prefix (the offsets start mid-sequence), and with `skip_special_tokens` on and off.
- **Stop strings.**
  - Several stop strings: the one that completes first wins, ties broken by list order (vLLM
    `tests/detokenizer/test_check_stop_strings.py`).
  - A stop string ending inside a token truncates that token's text.
  - The stream never emits a held-back prefix that later completes, and does emit it when it does not.
  - Negative cases from HF `test_stopping_criteria.py`: `"<|im_end|"` (partial) and `"en d"` must not stop.
  - Each case asserts the finish reason.
- **Interrupt.** Inject it at step n through a callback (deterministic, never a timer). Then check:
  - no partial UTF-8 was emitted;
  - KV length == committed tokens: with `--interrupt keep` (the default, CLI Tool: Chat) the in-flight pipelined step
    completes and its token is kept; with `--interrupt drop` the partial answer is removed and the KV truncated;
  - the next turn equals a cold run with the truncated history.

  CLI check: `lokinfer-chat` on the tiny model in a pty, one SIGINT -> the prompt returns; two -> clean exit.

### The oracles (exact algorithms)

**O1. Greedy golden with near-tie continuation (lokinfer vs reference).** The guide's minimum test.
- Golden: HF tokenizer + `apply_chat_template` + the reference forward, greedy, pinned revision. The forward-pass
  goldens give the f64 argmax and top-2 gap at every generated row.
- Rule:
  1. Walk the positions; while `ids == golden`, continue.
  2. At the first difference, require `gap_f64 < tau`. tau = 0.05 for f16 (correctness-testing.md); set it per
     precision class.
  3. From there, **teacher-force** the golden ids for the remaining positions and require argmax == f64 argmax, or a
     near-tie, at every one. Do not stop at the first flip as vLLM does.
  4. When all ids match, also assert the decoded text == the golden text (catches detokenizer bugs).
  - **Pitfall (G26E.7, 2026-12-19, Gemma 4 26B-A4B): the golden sequence is the one the reference rows were
    teacher-forced on, not the f64 argmax per row.** The goldens' greedy run is torch f16; on an MoE model it can
    leave the f64 argmax at a router near-tie (26B long case: positions 17 and 22, gaps 0.15). Using the per-row f64
    argmax as "the golden ids" makes an inconsistent sequence: every row after the split is then compared on the
    wrong context (KL 0.96 instead of 9e-4). Keep both: `gen_ids` = the teacher-forced sequence, `argmax_f64` apart.
    At the first difference also accept our token == the f64 argmax: there the golden itself left the f64 path.
  - MoE near-ties have a second source: the router (8th vs 9th expert logit). Store the f64 router gap per row and
    treat a row with a tiny router gap as a near-tie too.
  - The injected-fault check must assert the real gate (KL > 4 × torch f16 + 1e-5), not a fixed number: the 26B shrugs
    off a one-position RoPE shift on 16 greedy tokens (no O1 divergence), while its KL rises 36× past the gate.
- Cases:
  - default: one chat prompt, 32 tokens, the smallest model of the family;
  - slow: 3-4 cases (short chat, a prompt crossing a prefill chunk boundary, a 2k prompt, one multi-turn), 64-128
    tokens each, thinking off and on for reasoning models.

This resolves a contradiction with the Generation Loop's "exact text per model". Exact equality is the expectation; a
first difference is allowed only at an f64 near-tie, and checking then continues teacher-forced.

**O2. Equivalent paths (lokinfer vs lokinfer).** Decide the class before the run.

| pair | class | why |
|---|---|---|
| pipelined vs synchronous loop; streaming vs not; same run twice; same seed twice; greedy argmax in the graph vs on the CPU | **bit-exact** (ids, and logits bytes where both expose them) | same kernels, only the scheduling differs; a difference is a race (stale buffer, wrong in-flight token). Matches the config section's `exact` tag |
| chunked vs single prefill; warm (cached) vs cold multi-turn; extend vs full prefill; split-K vs not | **near-tie** | different GEMM / attention regimes reorder floating point (`lossless` tag) |
| Mac vs iPhone | **near-tie** + logits RMS bound | different kernels and summation order |

Near-tie algorithm without a float64 golden:
1. At the first divergence, each path's token must be in the other path's top-2, and both paths' own top-2 gaps must be
   < tau.
2. Continue teacher-forced: feed path A's ids into path B, and require argmax agreement or a near-tie at every
   remaining position.
3. Require a per-row logits RMS difference <= c x the torch-f16-vs-f64 RMS of that model, with c = 2-4 as in the
   forward-pass rules.

Warm vs cold: turn 2 is computed (a) on turn 1's cache, prefilling only the new ids, and (b) as a cold prefill of the
fully re-rendered conversation. Run it on a history-rewriting template (Qwen3 thinking).

Silent-failure properties (pipelined loop, stale buffers, rollback of the in-flight token) get **redundant** checks:
several prompts, several lengths, Mac and phone. A single green run proves little when the failure produces plausible
text.

**O3. Prefill-vs-decode self-consistency (no reference needed; runs entirely on the phone).** This is SGLang's KL
consistency test (`python/sglang/test/kl_test_utils.py`).
1. Generate n tokens greedily with `ignore_eos`, recording the chosen token's log-prob at every decode step.
2. Flush the cache, prefill prompt + output in one pass, and read the input-token log-probs of the same positions.
3. Per position, with `log r = lp_prefill - lp_decode`, compute `k3 = (r - 1) - log r`. Report the mean and also the
   tail (max, fraction above a threshold): k3 is carried by a few tokens. SGLang measured a 3x spread at 4 samples, and
   its default is 32 samples x 512 tokens.
4. Run three variants:
   - `match`: no cache on either side;
   - `prefill_cache_hit`: the prompt was cached first;
   - `decode_cache_hit`: the decode runs on a warm cache.

What it catches is **state**, not quality: a cached prefix that does not reproduce a fresh prefill, a ring that evicted
something still needed, a wrong position after a rollback.
- Engines with batch-invariant kernels gate this at ~1e-9 (bit-exact).
- lokinfer's prefill GEMM and decode GEMV are not batch-invariant, so `match` measures the numerical floor. The gate is
  that `prefill_cache_hit` and `decode_cache_hit` stay within ~1.5x of `match` on the same prompts. Arithmetic noise
  cannot choose a code path, so a variant-specific excess is a logic bug.

Tier:
- default: the tiny model, 2 x 64;
- slow: the real model, 8 x 256;
- long: 32 x 512 (inside the budget).

For sliding-window models, generate past the window.

**O4. Logprob closeness (vLLM style).** What it really does, and what it lacks.
- `vllm/tests/models/utils.py::check_logprobs_close(..., num_outputs_0_skip_tokens=0, warn_on_mismatch=True,
  always_check_logprobs=False, near_tie_tol=0.0)`. Each output is (ids, text, per-step top-k {id: logprob}).
  1. Walk the positions. At the first id mismatch (or at position 0 when `always_check_logprobs`), each side's token
     must be in the other side's top-k. With `near_tie_tol > 0`, it may instead be within the tol of the other side's
     lowest included logprob.
  2. Then `break`.

  The model tests (`tests/models/language/generation/test_common.py`) use 32 tokens, 5 logprobs, the 8 prompts of
  `tests/prompts/example.txt`, and `near_tie_tol=0.1` for HF vs vLLM ("bf16 numerics can reorder nearly tied
  candidates").
- **Correction to earlier drafts:** `warn_on_mismatch` does **not** turn a failure into a warning. The membership
  asserts run first; the warning is only emitted for a mismatch that passed them.
- `check_outputs_equal`: text and ids exactly equal.
- `check_logprobs_shift(..., num_logprobs, max_mean_shift, max_shift)` (newer). Per position, it computes the mean
  `|lp_0 - lp_1|` over the union of both top-k sets; a token present on only one side scores its distance above the
  other side's lowest top-k logprob, a lower bound. It covers all prompt positions (when prompt logprobs are given)
  and the generated positions up to and including the first mismatch. Calibration data
  (`tests/models/quantization/test_per_token_kv_cache.py`, Llama-3.2-1B, top-8, vs a bf16 KV cache):

  | KV cache | measured mean | measured max | bounds (mean, max) |
  |---|---|---|---|
  | int8 per-token-head | 0.04-0.05 | <= 0.33 | (0.065, 0.45) |
  | fp8 | 0.07-0.08 | <= 0.70 | (0.105, 1.0) |
  | int4 | 0.21-0.24 | <= 1.51 | (0.3, 2.0) |
- The weaknesses not to copy:
  - it stops at the first divergence;
  - it checks top-k membership, not values;
  - with 5 logprobs a bad distribution can still contain the token.
- HF has the same blind spot: `assert_similar_generate_outputs` compares scores only around the first mismatch.
  `test_cached_decode_matches_cacheless` adds a per-step `assert_close(logits, rtol=atol=1e-2)` because "the id-first
  check cannot see a cache bug that moves the logits without flipping the argmax".
- SGLang's model test compares the sorted top-5 logprob values within 5e-2 (prefill) / 6e-2 (decode) and requires
  ROUGE-L = 1 on 32 tokens.

lokinfer's version, used for the Mac-vs-iPhone and lokinfer-vs-baseline-engine checks:
1. Per position, the top-8 id sets agree (>= 7 common unless near-tie, vLLM's `near_tie_tol` = 0.1 rule).
2. `check_logprobs_shift`'s mean and max are bounded.
3. On a divergence, switch to teacher forcing instead of stopping.

**O5. Teacher-forced comparison: the main quality gate.** Free-running comparisons follow one path. Teacher forcing
evaluates **every** position of a fixed token sequence with both engines, so a divergence never ends the test.
Free-running step-by-step KL comparisons inflate after the first flip (contexts differ). Production logit-verification
suites that compare free-running steps therefore carry max-KL thresholds orders of magnitude looser than teacher-forced
ones. That is why lokinfer teacher-forces. This is the gate for quantized variants, KV quantization, fused samplers and
every `lossless` knob.

llama.cpp `--kl-divergence` (`tools/perplexity/perplexity.cpp`), as the code does it:
1. Base: `llama-perplexity -m base.gguf -f wiki.test.raw --kl-divergence-base base.kld` (alias `--save-all-logits`).
   Candidate: `llama-perplexity -m q.gguf --kl-divergence-base base.kld --kl-divergence`; its tokens come from the file.
2. `n_ctx` defaults to 512 in the tool. Each chunk starts from a cleared cache. **Only the second half of each chunk is
   scored** (`first = n_ctx/2`), and BOS replaces the chunk's first token when the vocab adds one.
3. The file: an `_logits_` header, n_ctx, n_vocab, n_chunk and the tokens. Then per scored token, two floats
   (`scale`, `min_log_prob`) and n_vocab uint16 values. The base log-probs are clamped to `[max - 16, max]` nats and
   quantized over 65535 steps. That is ~256 KB per token for a 128k vocab, 37 GiB for Llama 3 on wikitext-2.
4. KL per token = `sum_i p_base,i (log p_base,i - log q_i)`, **skipping base log-probs <= -16**. It is itself a
   truncated KL. "Same top p" compares the base argmax with the candidate argmax.
5. Reported:
   - PPL(Q), PPL(base), their correlation, ln ratio, ratio and difference;
   - mean KLD +- sigma, with max / 99.9 / 99 / 95 / 90 / median / 10 / 5 / 1 / 0.1 / min percentiles;
   - Δp (probability of the correct token) mean, percentiles and RMS;
   - same-top +- binomial sigma.

   Symmetric Δp percentiles mean noise; negative skew means the model got worse.

**Calibration anchors** (llama.cpp `tools/perplexity/README.md`, Llama 3 8B, wikitext-2, against the stored FP16 base):

| comparison | mean KLD | same top | RMS Δp | note |
|---|---|---|---|---|
| BF16 base vs FP16 model (CPU) | 2.5e-5 | 99.74 % | 0.15 % | a weight-format change only |
| "f16" row (CUDA f16 vs its own uint16-stored base) | 5.5e-4 | — | 0.79 % | storage floor of their file format + backend; not comparable to a float64 truth |
| Q8_0 | 1.36e-3 | 97.67 % | 1.20 % | |
| Q6_K | 5.45e-3 | 96.03 % | 2.30 % | |
| Q4_K_M | 3.13e-2 (2.82e-2 with imatrix) | 91.90 % | 5.52 % | |
| Q2_K | 0.445 | 71.14 % | 21.4 % | |

What the anchors imply for lokinfer:
- An **f16 port** measured against float64 truth should land well below the bf16->fp16 weight-change row (KLD
  ~2.5e-5, same-top 99.74 %). A port whose numerics cost more than a weight-format change is suspect.
  This is an expectation (UNVERIFIED until the first measurement), not the gate.
- Never compare a lokinfer-vs-f64 KLD with llama.cpp's "f16" row: that row measures their uint16 storage and backend.
- A **quantized variant** is measured against f64 on its own dequantized weights (its true model, as
  correctness-testing.md does for q8 / q4). Its cost vs the f16 model is reported against the table above.

**lokinfer recipe** (stores the top-K and the tail, not all logits):
- **Reference side** (Mac, once per golden set):
  - Teacher-force the corpus in chunks of c tokens: 512, plus 4096 for a long-context check.
  - Score positions >= c/2, as llama.cpp does.
  - Truth = f64 on the variant's exact weights (G-f16w for an f16 port).
  - Also run torch f16 over the same chunks and store its statistics against the same truth.
  - Per scored position, ~0.5 KB instead of 256 KB: the top-64 ids and log-probs, the token's log-prob, the tail mass
    `1 - sum(top-64 p)`, the f64 gap and the argmax.
- **Candidate side** (on the device, phone included): a full log-softmax per position, then
  `KL_K = sum_{i in topK} p_i (log p_i - log q_i) + p_tail log(p_tail / q_tail)`, where `q_tail` is the candidate's mass
  outside the reference's top-K ids.
  - Merging the tail into one bucket can only lower KL (data-processing inequality), so this is a **lower bound** of
    the true KL, tight when the tail is small. Report the tail mass with it.
  - Also report: same-top, NLL of the actual token (gives PPL), Δp, and the top-8 logprob shift (O4).
  - Only per-position numbers cross the cable: references are uploaded once as blobs and statistics are computed on the
    device (the RUN2 pattern). This matters: an earlier phone `--run-long` session moved 50+ GB over USB.
- **Corpora:**
  - wikitext-2 raw test (comparable with published numbers);
  - **chat-formatted transcripts**: reference-generated conversations rendered with the template. Raw text never
    exercises the special-token rows, and template bugs live there;
  - a code sample.
- **Gates**, pre-registered per precision class (f16 port vs truth, with torch f16 vs the same truth as the reference
  error):
  - mean KLD <= 2 x torch's + 1e-6 floor;
  - 99.9th percentile <= 4 x torch's;
  - max reported, and gated at 10 x torch's max. Production suites gate the max per-step KL, not only the mean.
  - Same-top: a **paired** McNemar test on the positions where exactly one of (lokinfer, torch) disagrees with the f64
    argmax. It fails if lokinfer is worse at one-sided alpha = 0.01. The binomial sigma of one arm
    (`sqrt(p(1-p)/n)` = 0.055 pp at n = 10 000, p = 0.997) is context, not the test.
  - **Lossy knobs** (KV quantization) have no truth to match. Pre-register a bound from the first measurement with
    <= 1.5x headroom, and sanity-check it against the vLLM shift table above.

**O6. Optional: lm-eval-harness subsets.** Only for variants that change the distribution (quantization, KV
quantization), and as an end-to-end template check. Not needed for an f16 port that passes O5.
- Integration: a Python `LM` subclass registered with `@register_model("lokinfer")`, implementing three methods.
  - `loglikelihood`: needs prompt log-probs; mind the off-by-one, lm-eval issue #942.
  - `loglikelihood_rolling`: perplexity.
  - `generate_until`: chat template + stop strings.

  mlx-lm's `mlx_lm/evaluate.py` (`@register_model("mlxlm") class MLXLM`) is a compact model to copy. lm-eval's `gguf`
  backend (`lm_eval/models/gguf.py`) drives a llama.cpp server and needs `logprobs.content` (llama.cpp PR #10783).
- Tasks:
  - arc_easy, hellaswag (loglikelihood);
  - gsm8k (generation with the chat template: catches template bugs);
  - wikitext.

  Run with `--limit 200-500`, `--log_samples` and a fixed seed. Mac only, long tier only.
- **Statistics.**
  - lm-eval reports the stderr. Its `scripts/model_comparator.py` uses an **unpaired** two-tailed z-test,
    `(acc1 - acc2) / sqrt(se1^2 + se2^2)`. Prefer a **paired** test on the same items (McNemar on the disagreements),
    which is far more powerful.
  - TensorRT-LLM's accuracy tests (`tests/integration/defs/accuracy/accuracy_core.py` `compute_theta` /
    `compute_threshold`) size n and the threshold by a one-sided hypothesis test:
    `threshold = ref + z_alpha sqrt(2 sigma^2 / n)`, with alpha = 0.05, beta = 0.2 and sigma = 50 for 0-100 Bernoulli
    scores. n = 1024 detects a 5.5-point drop and n = 4096 a 2.75-point drop. The README's default minimum detectable
    effect is 3 points.
  - If the CI of the delta includes zero, the verdict is "no detectable difference", never "win".
  - Only pre-registered comparisons count. Anything else the run surfaces needs replication (multiple comparisons).
  - The suite must exercise the lever's risk: a KV-format change gated only by short-context tasks certifies nothing
    about long-context attention.

### Break it on purpose

A gate that cannot fail certifies nothing. For each gate, inject the plausible bugs once, record that the gate fails,
and keep the record in the test docstring. lokinfer already did this for Qwen: RoPE theta off by 1 % fails the logit
rule at 300 s, while one-ulp weight noise passes.

Fault list for the pipeline, with the gate expected to catch each:

| fault | expected gate |
|---|---|
| double BOS / missing BOS | tokenizer + O1 |
| a missing EOS id in the stop set | stop tests |
| `date_string` unpinned | template golden |
| user text parsed for special tokens | tokenizer |
| RoPE position off by one after prefill | O1 / O3 on the long case |
| KV written one slot late at a chunk boundary | O2 / O3 |
| stale in-flight token in the pipelined loop | O2 bit-exact |
| a cached prefix kept past an LCP change | O3 `prefill_cache_hit` + the stale-hit control |
| temperature applied twice; top-p without renormalization | sampler |
| detokenizer decoding token by token | streaming |
| stop string checked on the token instead of the text | stop tests |
| a top-K-only KL that silently drops the tail | O5 (tail-mass report) |

Keep a **control**: a quantity that must not move under the fault (the prompt token count, the first prefill row's
logits). A moved control flags a broken harness, not a broken model. Short inputs often pass position faults, so inject
on the long case.

**Measured in the Llama 3 port (2026-11-29, tests/models/test_llama3_e2e.py):**
- O5 without a new graph: each teacher-forced position is a one-token extension on the cached prefix (the real
  pipeline path), returning that position's top-64 log-probs + logsumexp (`top_logprobs`); the reference is the
  forward-pass goldens' f64 logits at every decode row. KL(f64 || ours) on our top-64 + a lumped tail: 1B 1.1e-6
  (short) / 2.0e-6 (medium), 8B 1.6e-6, i.e. ~4x *below* torch f16's own KL vs f64 (4.8e-6 / 7.2e-6 / 5.5e-6); 0 top-1
  flips outside near-ties. Gate: mean <= 4 x torch f16's + 1e-5.
- Break it on purpose: prefill RoPE positions shifted by one (`LOKINFER_TEXT_FAULT=pos+1`, test-only hook). The output
  stays fluent; O1 first diverges only at **token 12** (at a non-tie), while the KL gate reads 3.8e-3 (~3000x the clean
  value) from the first position. Position bugs hide from short greedy checks; the distribution gate is the sharp one.

### Tolerance discipline, goldens, flakes

- **Write tolerances first.** Each tolerance is written in the test, with the measurement it comes from and the date,
  before the candidate first runs.
  - Derive it from the reference's own error against float64, or from measured legitimate-reordering noise, with
    headroom, and far below what a real bug produces.
  - A failure is fixed in the code or documented as a numerical difference, never by nudging the number ("never
    silently widen a tolerance").
- **Deliberate widening.** When a deliberate change (a new kernel) legitimately moves a value, the production practice
  is: re-measure on every device and set the bound to ~1.5x the new worst measured value. A measured value more than
  ~5-10x the old bound is treated as a regression, never as drift. Record the old value, the new value and the reason.
- **Goldens.**
  - Regenerate only on a deliberate reference change (a new revision, or a new transformers that changes a template),
    with the diff printed (which ids changed, where) and reviewed. Never regenerate to make a red test green.
  - Tests verify the manifest against the files they load.
- **Flakes.** A failure is re-run once on the same build. If it passes, it is classified as a flake and logged, not
  ignored: a deterministic pipeline should have none. GPU-side races are the usual cause (see O2's redundancy rule).

### Where tests run, and the time budget

**Mac:** everything, including reference generation, fuzz vs HF and lm-eval.

**iPhone:**
- the C++ unit suite: tokenizer goldens + fuzz blob, template goldens, sampler, KV ops, detokenizer, stop matcher,
  tiny pipeline;
- E2E through the on-device pipeline command. The Mac sends text + options; the phone runs template -> tokenizer ->
  loop -> detokenizer and returns ids, text, per-step top-K log-probs and device timings;
- teacher-forced and self-consistency statistics, computed on the device from uploaded reference blobs.

The phone capacity rule (correctness-testing.md `MAX_CAP["iphone"]`) applies: long contexts skip there.

**Release tier (`--run-long`): <= 30 min on EACH device, per model** (user rule). Indicative per-device budget, to be
replaced by measurements in docs/time-accounting.md:

| item | Mac | iPhone |
|---|---|---|
| tokenizer: full vocab + all codepoints + 10k fuzz per generator | 2-4 min | 3-5 min |
| greedy E2E cases (O1) | ~2 min | ~3 min |
| equivalent paths (O2) | ~3 min | ~4 min |
| self-consistency 32 x 512 (O3) | ~3 min | ~6 min |
| teacher-forced: wikitext 20k scored positions + chat transcripts (O5) | 5-8 min | a 5k subset, ~6 min |
| lm-eval subsets (only lossy variants) | ~10 min | — |

Shrink the corpora rather than exceed the budget. Never run another big model's long suite during a port.

### Sources

- lokinfer: docs/correctness-testing.md, docs/how-to-port-model-details.md (steps 5, 8), models/llama3/goldens.py,
  tests/models/test_llama3.py, tests/python/test_speech_tokenizer.py, tests/conftest.py.
- vLLM:
  - `tests/models/utils.py` (`check_outputs_equal`, `check_logprobs_close`, `check_logprobs_shift`):
    https://github.com/vllm-project/vllm/blob/main/tests/models/utils.py
  - `tests/models/language/generation/test_common.py`;
  - `tests/models/quantization/test_per_token_kv_cache.py`;
  - `tests/tokenizers_/test_detokenize.py`;
  - `tests/detokenizer/test_check_stop_strings.py`;
  - `tests/v1/sample/test_topk_topp_sampler.py`;
  - `tests/v1/determinism/test_batch_invariance.py`, `docs/features/batch_invariance.md`.
- Batch invariance: https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/
- SGLang:
  - `python/sglang/test/kl_test_utils.py`, `kl_multiturn_utils.py`, `kits/kl_divergence_kit.py`;
  - `.agents/skills/kl-consistency-test/SKILL.md` (prefill-vs-decode KL, the k3 estimator, the cache-hit variants,
    thresholds);
  - `test/registered/e2e/models/test_generation_models.py`.
- llama.cpp:
  - `tools/perplexity/README.md` and `perplexity.cpp`;
  - `tests/test-tokenizer-0.{cpp,py,sh}`, `test-tokenizer-random.py`, `test-tokenizer-1-bpe.cpp`;
  - `convert_hf_to_gguf_update.py` (`CHK_TXT`);
  - `tests/test-chat-template.cpp`, `test-chat.cpp`, `test-jinja.cpp` (`-py`);
  - `tests/test-sampling.cpp`, `test-backend-sampler.cpp`;
  - `tests/test-backend-ops.cpp` (NMSE vs CPU, default `max_nmse_err` 1e-7);
  - `tools/server/tests/unit/`.
- HF transformers: `tests/generation/test_utils.py` (`test_cached_decode_matches_cacheless`,
  `assert_similar_generate_outputs`), `test_logits_process.py`, `test_streamers.py`, `test_stopping_criteria.py`.
- mlx-lm: `tests/test_prompt_cache.py` (`test_cache_with_generate`, `test_trim_cache`, `test_trim_cache_with_generate`),
  `test_tokenizers.py`, `test_sample_utils.py`; `mlx_lm/evaluate.py`, `mlx_lm/perplexity.py`.
- lm-evaluation-harness: `docs/model_guide.md`, `lm_eval/models/gguf.py`, `scripts/model_comparator.py`.
- TensorRT-LLM: `tests/integration/defs/accuracy/README.md`, `accuracy_core.py`.
- Book 1 ch. 3.9 and 25.8 (leads only). General verification-ladder practice as used by production serving stacks:
  - bit-exact contracts, then logits, then evals;
  - pre-registered tolerances;
  - max-KL gating;
  - bounded, documented threshold bumps;
  - flake classification;
  - stale-hit controls;
  - delta CIs.

---

## General guidelines for profiling

First: the section "Profiling and optimization: tools and docs to use FIRST" at the top of this doc (the docs to open
and the tool for each job), before any measurement.

The guide's order applies: profile the parts first (tokenizer, template render, sampler, detokenizer, KV ops), then
E2E. docs/profiling.md and prof-lokinfer already cover kernels; this section adds what is specific to the pipeline.

### One phase vocabulary, three surfaces

Use the phase names of "The Generation Loop" §11 (`e2e.render`, `e2e.tokenize`, `e2e.prefix_match`, `e2e.prefill` /
`e2e.prefill.chunk[i]`, `e2e.first_token`, `e2e.first_text`, `decode.launch`, `decode.wait`, `decode.commit`,
`decode.detok`, `decode.stop_match`, `decode.emit`, `decode.gpu_gap`, `decode.wasted_step`,
`emit.backpressure_wait`) in all three surfaces: the stats JSON (`--profile-phases`), the signpost intervals, and the
prof-lokinfer timeline. A phase in one surface is then the same interval in the others. Additions for this section:
`e2e.request` (`t_submit` → `t_last_emit`), `e2e.kv.truncate` / `e2e.kv.grow` / `e2e.kv.flush`, and `e2e.idle` (gaps in
which the loop waits on nothing; should be ~0).

### Signposts and Instruments (Mac and iPhone)

- **Log handle**: `os_log_create("org.lokinfer.e2e", OS_LOG_CATEGORY_DYNAMIC_TRACING)`. Per the SDK header, signposts
  on a dynamic-tracing handle are disabled by default and `os_signpost_enabled()` returns true only while a tool like
  Instruments is recording; the cost when not recording is one cheap check. Use `OS_LOG_CATEGORY_POINTS_OF_INTEREST`
  only for a handful of request-level events (shown by default in Instruments). In Swift: `OSSignposter(subsystem:
  category: .dynamicTracing)`, `beginInterval` / `endInterval`.
- **Cost when recording**: Apple gives no figure. One public measurement found ~1.4 µs per call in a tight loop on an
  Intel iMac Pro (eclecticlight.co, 2020); A-series and M-series costs are unknown here, so measure it (time 10⁵
  begin/end pairs recording vs not) before trusting a per-token trace. Per-token signposts are fine in a profiling run
  and absent from a benchmark run (nobody records then).
- **Recording** (instruments verified present with `xcrun xctrace list instruments`: `os_signpost`, `Points of
  Interest`, `Thermal State`, `Metal Application`, `GPU`, `Power Profiler`, `VM Tracker`):
  ```
  xcrun xctrace record --template 'Metal System Trace' --instrument os_signpost --instrument 'Thermal State' \
       [--device <udid>] --attach <pid> --time-limit 5s --output e2e.trace
  xcrun xctrace export --input e2e.trace --toc            # find the signpost table's schema name
  xcrun xctrace export --input e2e.trace --xpath '/trace-toc/run/data/table[@schema="os-signpost-interval"]'
  ```
  (the schema name is the usual one; confirm it in the toc). On the iPhone, the pid comes from `devicectl device info
  processes` (xctrace cannot find device processes by name; docs/profiling.md "xctrace details").
- **Integrate, don't hand-run**: extend `prof-lokinfer trace` with an E2E workload: the existing `_workload` pattern
  (build, warm up ~1 s, print `ready`, then an open-ended loop until killed) running a scenario through the pipeline
  (Mac) or through `GENERATE` in LokiHost (iPhone), plus a summarizer for the signpost table aligned with the GPU
  intervals and `device-thermal-state-intervals` it already exports.
- Other templates in the current Xcode worth knowing for E2E: Time Profiler and CPU Counters (host loop), Processor Trace
  (exact host paths of the per-token tail), Power Profiler (energy per token), Allocations / VM Tracker (KV growth,
  footprint), and Apple's own `Core AI` template when profiling that baseline.
- **Without Instruments**: `--profile-phases` records every phase interval per token into the stats JSON, and
  `GENERATE` with `record: ["phases"]` does the same on the phone. That is enough for a per-token waterfall; keep
  traces for questions the waterfall cannot answer. Keep traces short (seconds): they are large.

### Host vs GPU: find the gaps

Per decode step compare:

1. **Wall step time**: `decode.launch` + `decode.wait` + the host tail, i.e. step to step.
2. **GPU busy time**: the union of command-buffer `gpuStartTime`…`gpuEndTime` intervals (`CB_TIMES` /
   `RemoteDevice.cb_times`, or the runtime profiler's counter-heap timestamps, already on the host clock).
3. **Host-only time**: sample + detok + stop match + emit + bookkeeping.

`wall − GPU busy` is the gap budget (`decode.gpu_gap`). Known sources:

- **Per-token GPU→CPU sync** with a CPU sampler. Pipelining depth 1 and sampler-in-graph exist to remove it.
- **Encode / commit structure.** The first command-buffer segment size matters (`gpu.early_commit`: a 2.4-3.4 ms idle
  gap per iPhone decode step), and early commit can hurt big models (`_why_gpu.early_commit` in
  models/llama3/runtime_options.json: bimodal 41 vs 180-210 ms steps on the 8B).
- **Idle between requests.** A chat user pauses for seconds; the first step after the pause pays a dropped GPU clock and
  unwired residency (macOS unwires an idle residency set after ~1 s; Qwen decode 96 → 48 ms with
  `gpu.keep_alive_s`, docs/runtime.md) and a CPU at idle clock (`gpu.wait_spin_ms`). Profile it with a scripted 5 s
  pause between turns; chat TTFT after a pause is a real user metric.
- **Detokenizer and stop-string scanning**: usually microseconds; a stop scan that rescans the whole output each token
  is O(n²). Symptom: TPOT rising with output length while the GPU step stays flat.
- **Python in the loop** (Mac harness / bindings): GIL and callback cost per token. Keep the loop in C++ and call back
  once per delta.

The harness-parity lesson from lokinfer's iPhone work applies directly: "their e2e loops on the device; ours made one RPC
per token … +4 ms per token. Check the loop, not only the kernels." (docs/impl-notes/beating-llama-cpp.md §5.)

### Profiling the small parts first

Tools and docs (start at "Profiling and optimization: tools and docs to use FIRST" at the top of this doc): component bench `bench/components/` (e.g. `asr_frontend.py`), kernel harness
`bench/harness/kbench.py` + `bench/kernels/bench_f16_fused_gpu.py` cases (also the input of `prof-lokinfer counters`).


- **Tokenizer / template / detokenizer**: microbenchmarks on the dashboard's real scenario prompts; µs per call and per
  1k tokens, compared with HF `tokenizers` (Rust) and llama.cpp's tokenizer on the same text.
- **Sampler**: µs per call at the real vocabulary size (128k for Llama 3) for each sampler chain, compared with
  llama.cpp's `llama_sampler_*` chain and MLX's sampler on the same logits.
- **KV ops** (truncate to LCP, grow, flush) at the scenarios' context sizes.

Read each against its share of TTFT / TPOT: a 50 µs tokenizer inside a 60 ms TTFT is not a bottleneck; correctness
first (the guide).

### Measurement artifacts to recognise

| symptom | likely artifact | check |
|---|---|---|
| first measured request slower, rest stable | DVFS ramp / shader compile / residency | time-based warm-up ≥ 1 s; Metal System Trace "GPU performance state" |
| profiled run much slower than unprofiled | serialized per-op timing / per-op sync | stream-mode timestamps; never quote a profiled total |
| phases sum to more than wall | overlapping CPU and GPU intervals counted twice | interval unions; accounted % of wall > 100 % is a bug (§11 rule) |
| bimodal step times, identical kernel times | command-buffer gaps / GPU clock dropping in gaps | `cb_times`, gap budget |
| per-kernel times fine, E2E slow | host loop (sync, detok, Python, RPC per token) | phase waterfall |
| iPhone numbers drift down within a session | thermal | per-run thermal state (Benchmarking) |
| memory "low" but slow | weights paged out and re-read from flash | `pageins` delta, `memory_check()` |
| times that are multiples of one period | timing the launch / sync pipe, not the work | more work per timed region |

### Sources

- SDK `os/signpost.h` (`OS_LOG_CATEGORY_DYNAMIC_TRACING`, `OS_LOG_CATEGORY_POINTS_OF_INTEREST`); OSSignposter: https://developer.apple.com/documentation/os/ossignposter ; recording performance data: https://developer.apple.com/documentation/os/recording-performance-data ; WWDC19 414 "Getting Started with Instruments": https://developer.apple.com/videos/play/wwdc2019/414/
- Signpost cost measurement (Intel, 2020): https://eclecticlight.co/2020/09/10/how-quickly-can-apps-and-scripts-write-to-the-log/
- Metal command-buffer timestamps: https://developer.apple.com/documentation/metal/mtlcommandbuffer/gpustarttime ; GPU→CPU timestamps: https://developer.apple.com/documentation/metal/converting-gpu-timestamps-into-cpu-time ; Metal System Trace: https://developer.apple.com/documentation/xcode/analyzing-the-performance-of-your-metal-app
- `xctrace record` / `export` (`xcrun xctrace help record`, `list templates`, `list instruments`)
- lokinfer: docs/profiling.md ("xctrace details"), docs/runtime.md (keep-alive, wait spin, early commit), docs/impl-notes/beating-llama-cpp.md

## General guidelines for benchmarking

Tools and docs (start at "Profiling and optimization: tools and docs to use FIRST" at the top of this doc): `docs/benchmarking.md` (protocols, locks, long runs), Level 1 `bench/external/ab_gpu_time.py`,
Level 2 `bench/models/bench_<model>.py` (balanced on / off / off / on, `scripts/mac_wait_cool.py`), Level 3
`bench/e2e/run.py`; settings A/B `prof-lokinfer overhead --ab` / `tune` / `autotune`; iPhone
`bench/llama_compare/iphone_setting_ab.py`, `bench/external/iphone_kernel_race.py`, `scripts/ios_run_app.py`.

The guide's order: benchmark and beat the references on single parts first (tokenizer, sampler, detokenizer, KV ops),
then E2E. The dashboard is the E2E instrument. This section covers the iPhone design, the thermal protocol and the
statistics every E2E number goes through.

**Big models on the Mac: time the sustained state (2026-12-18, Qwen3.8 27B, 20 GB of weights on the 32 GB M2 Max).**
About 1 s into back-to-back decode steps the GPU drops from 1398 MHz to ~700-800 MHz, for every engine. A short warm-up
(1 s) followed by a 2 s timing window straddles the drop and one engine's median moves +-10 % per run. Use the same
long warm-up for every engine (`LOKINFER_BENCH_WARM_S=6` in both Level 2 timers; +-2 % afterwards) and record both
engines in one session (`bench/l2/qwen38_fwd.py --record`). Report which state a number was taken in: Level 1 races run
at the full clock, and a change must win in both states (8-row GEMVs: +1-3 % sustained, -9 % at the full clock).

### The iPhone design: the whole pipeline on the phone

User requirement: the phone runs the entire pipeline; the Mac only sends requests and collects device-side timings.

**Today's protocol** (include/lokinfer/remote/server.h, src/remote/server.cpp): binary frames with a 24-byte header
`{u32 magic "LOKI", u16 version (1), u16 type, u32 requestId, u32 flags (bit 0 = error reply), u64 payloadLen}`;
message types 1-23 (`HELLO` … `GREEDY_TOK`); optional ones advertised in HELLO's `features` list. Each connection is
strictly one request → one reply, handled synchronously in the session thread. A new client ends the current session
(the acceptor shuts the old socket down); TCP keepalive (10 s idle, 3 probes 5 s apart) finds a vanished peer in
~25 s. `GREEDY` / `GREEDY_TOK` already run device-side greedy loops and return one loop time.

**Extension** (new types, feature `pipeline`; JSON payloads since they are control messages, ids as JSON arrays):

| type | payload → reply |
|---|---|
| `LOAD_PIPELINE` (24) | `{model, variant, knobs, files: [blob sha…]}` → `{pipeline_id, load_ms, memory}`. Tokenizer, template and graphs loaded once and kept warm; weights and tokenizer come from the content-addressed blob store (sent over USB once, kept across sessions). |
| `GENERATE` (25) | `{pipeline_id, request_id, messages \| raw_text \| token_ids, template_kwargs, sampler, max_tokens, ignore_eos, stop, cache: "flush"\|"keep", warmup: n, repeats: n, stream: bool, record: ["phases", "per_token"]}` → per repeat: `{timestamps_ns (Decode's stamps, CLOCK_UPTIME_RAW on the phone), n_out, output_ids, text, finish_reason, cached_tokens, prefilled_tokens, input_ids_sha256, memory: {phys_footprint, peak, available, pageins_delta, weights_resident}, thermal_start, thermal_end}` |
| `DELTA` (reply frames of a streaming `GENERATE`, feature `pipeline_stream`) | same `requestId`, flags bit 1 = "partial, more frames follow"; payload `{text, t_ns}`. For `lokinfer-chat -d iphone-gpu`. Timing stays device-side; USB latency never enters the stats. |
| `CANCEL` (26) | `{request_id}`: stop at the next token boundary; the GENERATE reply carries the partial result |
| `RESULT` (27) | `{request_id}` → the stored result (the last K kept in memory), so a run survives a dropped tunnel and the Mac re-fetches it after reconnecting |
| `FREE_PIPELINE` (28) | release now, not at disconnect (as `FREE_MODEL`) |

Design rules:

- **Concurrency**: `GENERATE` runs on a worker thread; the session thread keeps reading frames (to accept `CANCEL`) and
  replies go through a write mutex. Today's synchronous `handle()` cannot do this.
- **Cancel on disconnect**: the worker checks a session-alive flag between tokens, cleared when `recv` returns 0, when
  keepalive fails, or when a new client preempts the session. Today a killed client's request keeps running (noted in
  scripts/iphone_wait_nominal.py), leaving the phone busy and heating.
- **`warmup` and `repeats` run inside one GENERATE**: warm-up, timed repeats and cache flushes back-to-back with no Mac
  round-trip. Interleaving across engines happens at the Mac level, one GENERATE per engine × scenario block.
- **Reference engines on the phone**: each baseline is its own harness app in `<baselines>` (llama.cpp XCFramework, MLX
  Swift, Core AI), signed with LokiHost's bundle id as today (docs/baselines.md §4), so lokinfer depends on none of
  them. To get the same measurement points, each app compiles the same small timing + protocol source (the stamp
  points, the stats JSON, the `GENERATE` subset) copied from lokinfer, and the Mac drives every app with the same
  scenario messages. Switching engine = installing another app (seconds with `LOKINFER_DEPLOY_FAST=1
  scripts/ios_deploy.sh` for LokiHost); this is why phone baselines are reused across sessions (Dashboard, Protocol).
- **Thermal per run, device-side**: `ProcessInfo.processInfo.thermalState` at the start and end of each repeat, plus a
  count of `thermalStateDidChangeNotification`s during it.
- **Memory per run**: the MEMORY fields (`phys_footprint`, peak, `os_proc_available_memory()`, `pageins`,
  `weights_resident`): proof that the 6.1 GB limit held and no weights were re-read from flash.
- **Session hygiene** (existing rules): keep one `devicectl device process launch --console` session of LokiHost alive
  for the whole phone session (CoreDevice cancels the USB tunnel ~10-15 s after the last usage assertion ends), never
  signal it, serialize with `scripts/lk-lock` (lock order phone → bigmodel → macbench → build), and no > ~10 GB Mac job
  during a phone run.
- **Also for correctness and profiling**: the same GENERATE runs the E2E correctness tests on the phone (expected greedy
  output), and `record: ["phases"]` gives the per-phase waterfall without xctrace.

**Found in the Llama 3 port (2026-11-29):** LokiHost keeps only the newest client (the stuck-session fix). Any helper
that talks to it, such as `scripts/iphone_wait_nominal.py` reading the thermal state between rounds, silently ends
the harness's connection, and the next call fails with "connection closed". Reconnect after every helper (bench/e2e/run.py
does), and give every phone-touching step (device builds, app installs and launches) the phone lock: launching
another app backgrounds LokiHost, which drops its socket too.

**Mac background load (found 2026-11-29):** macOS's Photos analysis (`mediaanalysisd`, `photoanalysisd`) runs ML on the
GPU for hours after photos sync; during the Llama 3 port it ran at the same time as an 8B timing run and TPOT read
44-54 ms instead of 39.4. bench/e2e/run.py SIGSTOPs those daemons (the user's own processes) for a Mac session and
always resumes them in a `finally`; every engine of a session then runs under the same condition. Check GPU
utilization (`ioreg -c IOAccelerator`, "Device Utilization %") before a session: it should be 0 when idle.

**A sleeping Mac (found 2026-11-29, user away):** on AC with nobody at the keyboard the Mac went to system sleep and
woke only for 1-2 min maintenance "DarkWake"s; work started in them tripped "Dark Wake Thermal Emergency" and it slept
again for ~15 min. Every symptom looked like something else: Mac jobs crawling (an 8B quick run took 40 min), iPhone
connections timing out mid-request ("No route to host", ETIMEDOUT), the phone tunnel dropping. `caffeinate -i` cannot
fix a Mac that is already asleep. Unattended sessions run `caffeinate -u -t 5` (wake) and keep `caffeinate -dimsu`
alive; when jobs stall or phone links drop, read `pmset -g log` before anything else. Numbers measured within minutes
of a thermal-emergency sleep are not results.

**Shared phone, several agents:** every step that touches the phone (device builds, app install / launch, harness
runs, LokiHost deploys) holds the phone lock; an Xcode build that waits on the network or signing must not hold the
Mac bench lock (one hung build blocked every Mac timing job for 34 min). A run should relaunch LokiHost itself at
session start (the fast deploy), because another user may have backgrounded it or replaced its console session (the
CoreDevice tunnel then drops: "nodename nor servname provided").

**Hung name lookup (2026-12-11):** `getaddrinfo` on `<udid>.coredevice.local` can block forever inside mDNS
(`_mdns_search_ex` in a `sample <pid>` stack) while a fresh lookup answers at once; no socket timeout covers it.
`RemoteDevice.connect` therefore resolves in a thread with a 10 s limit (a timeout counts as an unresolved name and
takes the normal retry path). A harness chunk that runs 3x its usual time: `sample` the process before waiting more.
2026-12-14: one E2E record process timed out on EVERY lookup for 12 min after a thermal wait (a new
`Thread-N (run)` in each `sample`, no socket on port 47800) while other processes resolved the name; even a fresh lookup
takes 5 s (the tunnel has no A record). A second record failed the same way (lookups erroring, not only hanging), and
the wait script, killed by run.py's 300 s limit mid-poll, left a LokiHost that refused connections. Now `_resolve` asks
CoreDevice FIRST for a `.coredevice.local` name (`devicectl device info details --json-output`,
`connectionProperties.tunnelIPAddress`, ~0.2 s; getaddrinfo only as the fallback): connect 0.22 s instead of 5+ s.
run.py relaunches the host (fast deploy) when the reconnect after a cool-down fails. Root cause of the refusals
(the kept `build/ios-console.prev.log`): "App terminated due to signal 15": `timeout 300` signals the wait script's
whole process group, including the `devicectl --console` session that keeps LokiHost alive. The script's own deadline
(`LOKINFER_WAIT_MAX_S`) must end the wait first with room for one 30 s poll sleep: 240 s (280 s still lost the race).
Never edit `python/lokinfer/remote.py` (or anything the harness imports) while phone jobs are queued: a job that starts
between two edits imports the half-edited module and loops on the error for its whole run.

### Thermal protocol

- **Mac**: an idle cool-down before each engine × scenario block (`LOKINFER_BENCH_COOL_S`: 8 s; 30 s after a multi-GB
  job), and thermal state / Low Power Mode / power source recorded per run (`perfdb.machine_state()`; plus
  `ProcessInfo.thermalState`, which macOS also provides). The M2 Max GPU slows 15-40 % within seconds of sustained load
  and recovers after ~8 s idle (docs/benchmarking.md).
- **iPhone** (user decision): wait for nominal once at the start (`scripts/iphone_wait_nominal.py`, capped), then one
  ≤ 60 s cool-down per model only, never per case. Do not try to fix throttling with cool-downs; make it **visible and
  symmetric**: interleave engines, record thermal per run, show each bar's thermal mix, and flag a card when one engine
  ran mostly `fair` / `serious` and another mostly `nominal` (rotation should prevent it; its presence means a bug or a
  too-long block).
- **iPhone, run.py (lokinfer engines, e.g. the megakernel card), 2026-12-14**: the same capped (`timeout 300`) wait to
  nominal before EVERY engine block as `bench/e2e/iphone_baselines.py` (it waited once per round: the round's second
  engine ran throttled, identical prefill 13-57 % slower, which swamps a ~0.5 % megakernel-vs-graph gap; one round 2
  ran the megakernel at 25-28 ms TPOT vs 19.7 cool), and every timed run stores `state.thermal` (row: worst state +
  `thermal_mix`; e2e.html shows a non-nominal state as a caveat).
  Still not enough for a ~0.5 % comparison: after ~1.5 h of runs the phone reached `serious` within minutes of every
  wait (record #4: megakernel block 23.8-27.9 ms TPOT vs the graph block's 21-22.7). Engines that both run in LokiHost
  (lokinfer + lokinfer-megakernel) are therefore run PAIRED: both pipelines loaded at once (identical blob files,
  mmapped, so no second weight copy), every timed request an A/B pair, the pair order alternating per repeat and
  round (paired interleaving: each pair sees the same heat; cf. Google Benchmark random interleaving, zenbench).
- Phone heat is fast: back-to-back runs reach `fair` / `serious` within ~5 min (docs/benchmarking.md). A public MLX
  Swift study on an iPhone 16 Pro (Qwen 2.5 1.5B 4-bit, 258-token prompt, 20 iterations) reported thermal states
  "Normal" for iterations 1-2, "Warm" for 3-16 and "Hot" for 17-20 (its labels for `thermalState`), with throughput falling from a 40.5 tok/s peak to a 23.7
  tok/s plateau (−41.5 %). So keep phone blocks short: `answer-long` (1024 tokens) is ~20-30 s of decode per run, and
  3 repeats already a minute of load.
- Never run anything else on the phone or the Mac GPU during a sweep (`scripts/lk-lock`). Phone plugged in, Low Power
  Mode off, Auto-Lock off (existing setup). perfdb's rule holds for E2E rows too: a hotter / LPM / battery measurement
  never replaces a faster cooler one.
- **Peak vs sustained**: the dashboard number is the interleaved steady-state protocol above. Do not mix a fresh-phone
  peak into the same card; the study above argues the plateau, not the peak, is what an always-on workload gets. If a
  peak number is wanted, it is a separate, labelled row.

### Statistics

- **The unit of repetition is the round**, not the request. Consecutive requests in one process are not independent
  (thermal, DVFS and cache state carry over); Kalibera & Jones found most benchmarks never reach i.i.d. steady state,
  and recommend spending repetitions at the outermost affordable level. Hence round medians in the noise rule.
- **Median, not mean**, inside a round. Report p10 / p90 of all runs with `n`, and the coefficient of variation of the
  round medians (`σ/μ`) as a quality figure: a public study of LLM serving benchmarks took the CV of 5
  repetition-median TTFTs from 15.2 % (uncontrolled) to 2.2 % (sequential runs, warm-up, spacing, restarts) and used
  3 % as its reproducibility line (arXiv 2610.09778). Lokinfer's Mac protocol reached ~1-4 % (docs/benchmarking.md).
- **Outliers**: flag runs whose modified z-score `|0.6745 (x − median) / MAD| > 3.5` (Iglewicz & Hoaglin's
  recommendation) and count them in the row (`outliers`), but keep them in the raw file and in the medians; never drop
  silently. (hyperfine uses the same score with a much looser threshold, `|x − median| / MAD > 14.826`, only to print a
  warning.) A run with several outliers is a re-run, not a cleanup.
- **Never average rates.** Per-request TPOT is `(t_last − t_first)/(n_out − 1)`; aggregate per-request TPOTs, never
  per-step rates or tok/s values (a mean of rates is biased toward the fast samples).
- **Rotate the order** across engines and variants. A fixed order turns monotone drift (heat, clock decay) into a bias
  against whichever arm runs second; rotation turns it into visible spread. Google Benchmark reports ~40 % lower
  run-to-run variance from random interleaving.
- **Spread before deltas.** A delta smaller than the measured round spread is a tie (the user's noise rule). With
  R = 3, a 2 % win can be claimed only when the round medians spread less than 2 %. A large spread means more rounds,
  not an explanation.
- **Never add percentages across levers.** A −8 % and B −5 %, each against the same baseline, do not make −13 %;
  measure A+B. Keep the ladder: baseline, +A, +A+B, each measured.
- **Same session, one variable**, enforced by the config-hash diff ("E2E Pipeline Configurable").
- **Pre-register the tolerance**: the tie / accept threshold and the quality gate for a `lossless` knob (KL / top-1
  agreement) are written down before looking at the result.
- **Environment bias exists even with perfect statistics.** Mytkowicz et al. showed UNIX environment size and link
  order bias timings. When a small win depends on one build, rebuild with a trivially different layout and re-measure
  before claiming it.
- **Wall-time estimate first** (project rule). Before a sweep, compute `Σ_scenarios Σ_engines R × (warm-up + n) ×
  (TTFT + OSL × TPOT) + cool-downs + loads`. Example: 6 scenarios × 3 engines × 3 rounds × 4 requests × ~8 s ≈ 29 min
  plus cool-downs. Above ~20-30 min, shrink R, n or the scenario set for iteration runs and keep the full protocol
  for recorded rows. While it runs, check at least every 5 minutes (progress log, lock holders, phone reachable,
  swap) and never sit idle waiting.

### Beating yourself, not just the references

The guide asks for continual self-improvement, not just "#1":

- Every recorded lokinfer row has a `config_hash` and a raw-runs file; a row with a new hash states which lever
  changed. The append-only raw log is the ladder history.
- Keep a per-card "lokinfer best so far", so a regression shows even while lokinfer is still #1: a shortcut that beats
  llama.cpp but loses 5 % to last week's lokinfer is a regression.
- Use the floor as a stop signal per scenario: TPOT floor ≈ (weights + KV bytes per token) / measured bandwidth; TTFT
  floor ≈ prefill FLOPs / measured TFLOP/s + template + tokenize. Write both next to the numbers (checklist 1c in
  beating-llama-cpp.md). A phase near its floor is a reason to move on.
- E2E levers the forward-pass benchmarks cannot see, each tested by the same protocol: pipelined decode; sampler in
  graph; prefix reuse (warm scenario); prefill chunk size vs TTFT; keep-alive across chat pauses; detokenizing token N
  while step N+1 runs.

### The three levels done right: lessons of the Llama 3 port (2026-12-01; Mac 8B marked complete by the user)

The goal ("explode the references") is a lead on kernels, forward pass and E2E, worked in that order, plus being near
the measured ceilings. What the Llama 3 port learned the hard way:

1. **Derive the kernel and forward-pass scorecards from the E2E scenarios: every shape, never hand-picked** (user:
   "what's the point of ignoring E2E shape for kernel benchmark"). From each scenario list every op shape it runs on
   that device:
   - every prefill chunk with its row count AND its cached-key position (prompt-xl = 2048-row chunks at keys 0 / 2048 /
     4096 / 6144; multiturn = the new tokens over the cached prefix, e.g. 48 @ 1199);
   - every decode position up to isl + osl;
   - every op of the layer (qkv, attention, o, gate|up + SwiGLU, down, norms, LM head, sampling);
   - the reference's own chunking (MLX Swift prefills in 512-token steps on the phone; mlx-lm in 2048).
   The Llama scorecards had raced prefill attention only at position 0 and the forward pass only up to 2048 tokens
   from an empty cache: "all kernels ahead" while the Mac long prompts tied and iPhone prompt-xl led by x1.05. The
   forward-pass bench now has a `prefill T@P` case (bench_llama3.py, bench_llama3_iphone.py and the three reference
   apps) and bench/perfdb.py's case lists hold every E2E shape.
2. **Measure the standard way: warm-up, then steady state.** No exotic benchmark states (a "post-decode" kernel bench
   was rejected: "no one does that"), no E2E protocol tweaks (think time) and no lossy shortcuts to win a cell ("a
   normal way to fix it, not a loophole"). The target is time per op; energy readings are diagnostics only.
3. **A slow E2E cell sends you back to its shapes at kernel level first**, then the forward pass at those shapes, then
   the E2E re-record. Example: the Mac balanced cell tied MLX; at kernel level gate|up / down at 1024 rows lost 3 %:
   f16.steel_big_min_rows 1536 had sent the 1024-row chunk to the 32x32 tile. Threshold 256 -> ahead 6-14 % ->
   forward pass 19 / 19 -> balanced x0.99 -> x1.09.
4. **Check the pipeline before blaming kernels or after: command-buffer gaps.** prompt-xl through the real Session:
   117 command buffers, 13-29 ms of gaps in total -> the pipeline adds nothing, TTFT = GPU busy time.
5. **Prove a ceiling before accepting a thin lead.** For the Mac prefill GEMMs: tile autotune (64x64x32 2x2 best of
   five shapes incl. MFA's 48x48x32), Apple MPS (= ours within +-3 %), a direct device-to-register GEMM
   (ThunderMittens / MFA no-async style: -16 % on M2) and MLX steel all land at ~9.0-9.4 TF/s: at the ceiling, so the
   long-prompt margins come from attention and fusion. Write the evidence next to the number.
6. **Heat makes losers that aren't.** A block of one engine run after another without a cool-down made MLX's attention
   look slower and lokinfer's 6144-key chunk look like a 2 % loss; cooled and alternating per shape it was a 5 % win.
   Alternate engines per shape, or cool down before each.
7. **Never ship a reference framework's kernel** (the user's rule, 2026-12-01: "you won't be able to use an MLX kernel
   ... for experimenting it's fine ... replicate or even improve on it ... do better than it"). Compiling the
   reference's kernel into lokinfer behind an opt-in setting is a legitimate *experiment* (it separates "kernel code"
   from "runtime"), never a default. Every default that came from MLX (Mac steel GEMM / attention, iPhone
   attention_nax, Kokoro steel conv) is replaced by lokinfer's own kernel that beats it (todo L8.23). Importing another
   project's code is the user's decision, never the porter's. Ported earlier (now to be replaced): MLX
   steel_attention on the Mac (+15 % per prompt-xl layer), MLX attention_nax on the iPhone (-4..-12 %).
   How the own Mac GEMM reached and passed steel (bit-identical outputs): padded row-major threadgroup tiles with
   per-lane fragment element reads (not simdgroup_load from 8x8 blocks: 8.2 -> 9.15 TF/s), float fragments, 16-byte
   loads, interleaved fragment ownership, simdgroup fences around the fragment reads, and a one-loop SwiGLU (32 gate +
   32 up rows in one weight tile, A staged once per K step: 0.97-0.98 of steel's two-pass time).
8. **iPhone tooling: one runner, tested, one job at a time.** Reference apps run only through
   scripts/ios_run_app.py: phone lock, install, 30 s settle before the first console launch (a console launch soon
   after an install fails with CoreDeviceError 10002 "Invalid argument" and keeps failing for minutes), console
   streamed live to a log, retries, LokiHost reinstalled at the end without ios_deploy.sh's watchdog (the watchdog
   relaunched the shared bundle id and raced every launch). scripts/lk-lock is re-entrant, so wrapping a tool that
   locks itself no longer deadlocks. Long case lists go in several launches (one 20-case MLX launch was jetsam-killed).
   Plain launches (no console) do not keep the USB tunnel: the remote executor's connection breaks.
9. **A per-op A/B never decides a tile size.** An isolated op run back to back keeps its operands in the system-level
   cache, so a smaller tile's extra operand re-reads cost nothing there and the in-process A/B says "win" (own 32x32
   vs steel 64x64: 0.92-0.99 at 256-2048 rows on the Mac), while the 8B forward pass lost 3.5 % at 1024-2048 rows.
   Per-op A/Bs pick kernel code at a fixed tile; tile rules are chosen at forward-pass level.
10. **Before optimizing a kernel that "loses" a per-call race, split the call.** cb_times gives the GPU busy time and
    the host window per call: on the iPhone qkv 2048 lokinfer's GPU time (2.59 ms) was already below MLX Swift's whole
    call (2.75); lokinfer's call added 0.195 ms launch + 0.149 ms wake-up. MLX's own kernel compiled into lokinfer ran
    at lokinfer's speed (2.856 vs 2.858 ms), and MLX's attention_nax port showed the same ~0.27 ms gap: the remaining
    iPhone kernel-level "losers" are per-call overhead, not kernels. Measured: lokinfer's shared-event wait is already
    the fastest blocking wait (Mac probe: waitUntilCompleted 0.159 ms, event wait 0.100, listener 0.142, completed
    handler 0.157, spin 0.03); the per-buffer sentinel costs ~4 us; a predicted-completion sleep made calls slower.
    Root cause, found by splitting at two spin settings: GPU busy time is identical, but a wait that blocks lets the
    waiting core idle down, so the NEXT call's encode + commit runs on a slow core (launch 0.24 vs 0.09 ms) on top of
    the blocking wake-up (0.12 vs 0.03). Keeping the core busy (gpu.wait_spin_ms 10) made qkv 2.72 ms vs MLX Swift's
    2.70-2.80. Spinning costs a core, so the default is the user's call.
    But a chained measurement (N independent ops per call, both engines) is needed too before blaming per-call cost:
    chained, MLX still ran the same qkv GEMM ~6 % faster on the GPU; buffer allocation (Metal-allocated vs wrapped),
    the queue type (classic queue: slower) and app configuration were ruled out; the cause stayed unexplained.
11. **A reference's numbers drift too.** MLX Swift's qkv 2048 on the phone read 2.70-2.96 ms across launches the same
    day (thermal state, run length): compare only interleaved, cooled, same-protocol runs.
12. **Few-row (prefill chunk) GEMMs: read each weight once, then cut passes, not FLOPs.** At 48 rows (Llama 3.2 1B
    multiturn chunk, iPhone A20) the thin tensor-API GEMM with 32-row blocks runs two overlapping m tiles (MLX's
    `steel_gemm_thin_nax` does too), so every weight is read twice through L2. A 48-row block (48x32, K split 4) read each
    weight once: -1.5 % on the forward pass. Fusing gate + up + SwiGLU into one dispatch (two 32x32 destinations per
    simdgroup sharing each activation chunk, SwiGLU in the epilogue; cuDNN gemm_swiglu, llama.cpp CUDA #29948) removed
    the [48 x 2I] float round trip and a dispatch per layer: -6 %. Two 48x32 destinations per simdgroup were slower
    (+10 %, register pressure): fused tiles must stay small. 2026-12-02.
13. **Phone noise: compare arms only inside one run, rotated order.** The same configuration read 26.9-28.2 ms (prefill
    48 @ 1199) across runs of the same afternoon; an arm's win counts only against arms of the same run, both rounds,
    order reversed in round 2.
14. **Register-bound attention: freeing registers does not buy accumulators.** Own Mac attention (hd 128, 8 rows per
    simdgroup, ~102 GPRs): Q re-read from threadgroup memory (as MLX steel does), shared K / V tile buffer (half the
    threadgroup memory), fences around single fragment loads, and 2 O / 4 S accumulator sets were all slower (1.09-1.79x
    of v1). The compiler spills as soon as the live set grows; try a structurally different loop, not more of the same
    one. 2026-12-02.
15. **Profile the reference kernel with the same counters before redesigning yours.** Run the other engine's kernel in
    its own process (`prof-lokinfer trace ext:mlx_sdpa:... -t gpu-counters`; never inside lokinfer) and compare counter
    by counter with yours (`prof-lokinfer counters`). Own Mac attention vs MLX steel (2026-12-03): same ALU total, same
    occupancy, but ~8 % of ours is non-math ALU -> the gap is instruction overhead, not registers; a day of
    register-freeing redesigns had been aimed at the wrong cause. `prof-lokinfer lines` counts are static (a 300-
    instruction line outside the loop costs nothing).
16. **One explicit autotune run beats a chain of hand races.** `prof-lokinfer autotune <workload> --setting S --choices
    a,b,c --sweep pos=...` measures all candidates alternating, in one process, under a stated budget
    (docs/autotuning.md); workloads llama1b_attn_prefill / llama8b_attn_prefill exist for attention (2026-12-03).
17. **Hard kernel vs a reference: measurement first, one item, parity then beat.** Full playbook in
    docs/model-inference-optimization-guide-details.txt ("Closing a gap to a reference kernel on a HARD kernel"). In
    short: compare against the reference engine IN THE SAME PROCESS (bench/external/ab_vs_mlx_attention.py; separate
    processes drifted +-15 %); name the reference's exact kernel from a trace; counters side by side
    (`prof-lokinfer trace ext:mlx_*`); per-phase ablations; native-loop instruction classes (`lines --out`); confirm a
    cause with a removing variant before building on it. 2026-12-03.
18. **Single features of a reference kernel rarely transfer into a different kernel design.** Five transposed-K
    stagings, Q in threadgroup memory, fences, P V order and 4-simdgroup threadgroups each lost or tied inside our
    GQA-packed attention; replicate the reference's WHOLE structure (own code) and bisect instead. 2026-12-03.
19. **Metal codegen traps that cost 1.3-3x (found writing a replica):** a loop that indexes a register array
    (simdgroup_matrix fragments) must be fully unrolled or the array goes to memory; copy loops need compile-time trip
    counts (`for (i = 0; i < SLOTS / THREADS; i++)`, not `for (s = tid; s < SLOTS; s += THREADS)`); advance source
    pointers per block instead of computing 64-bit `row * stride` products per block. 2026-12-03.
    Two more found the same day: reading the halves of a uint4 through `(const thread half*)&v` puts it on the STACK
    (4 `stack_load`s per block in the disassembly; use `as_type<half4>(v.xy)`), and per-lane fragment reads
    (`*(half2*)(base + lane_offset + const)`) cost ~3 integer ops each, while the hardware `simdgroup_load` from
    threadgroup memory needs none (load half, widen to float in registers if the math is float). These fixes took our
    own steel-structure attention from 1.43x to parity with MLX (1.007 at 2048 @ 6144).
21. **After parity, check the cheap failure signatures before believing an idea failed:** `stack_load` / `stack_store`
    in the disassembly (register spills: two hd-128 float accumulator sets, pointer casts of vectors), and whether the
    variant changed the number of barriers per block (an extra barrier cost 13 % in one try). A clean variant that is
    still slower says the idea itself does not pay on this GPU (device-memory fragment loads: +80-94 % on the M2).
    Different own kernels can win different shapes: select per call with a shape rule. 2026-12-03.
22. **Own code means own code, verified by audit (2026-12-03, MLX removal):** a kernel that includes another project's
    headers, or a file with an `lk_` name whose body is that project's code with a few edits, is NOT lokinfer's kernel,
    and every "lokinfer beats X" claim built on it is void. Before calling a kernel ours, line-match it against the
    reference sources (comments stripped, whitespace collapsed, lines >= ~25 chars; boilerplate like barriers excluded)
    and scan for the reference's own identifiers (llama.cpp: `tiitg`, `sgitg`, `NL0`, `il0`, `loop_k`; MLX: `k_group`,
    `Dacc`, `BaseMMAFrag`). A shared design is fine; shared code or names is a port. Method + results:
    docs/impl-notes/mlx-removal.md. The build refuses MLX includes (cmake/LokiMetal.cmake).
23. **Removing or retuning a runtime option invalidates saved models (2026-12-03):** .lkm files and exported text
    packages store every device's runtime options at save time. After editing runtime_options.json or deleting an
    option, re-export the packages (`models.llama3.export_text 1b|8b`: seconds, blobs are reused) and re-push them to
    the phone; otherwise old files fail to load ("unknown runtime setting", now skipped with a note) or silently run
    yesterday's routes (the 8B package from 12-01 lacked f16.attn_own and would have run flash2).
25. **Compare kernels by interleaved GPU time; then registers before loops (2026-12-03):** wall time per call hides
    ~0.1 ms of host overhead, N independent calls let the reference overlap kernels, separate runs drift with the GPU
    clock (+-15 %): bench/external/ab_gpu_time.py (one process, alternating blocks, our command-buffer times, the
    reference's Metal System Trace intervals; self-check 1.000). When a fused kernel loses to an unfused reference,
    `prof-lokinfer metal regs` first: the fused SwiGLU's two accumulator sets (101 GPRs) cost the race, not its loop;
    interleaving gate / up rows in the B loader (one accumulator set) turned 1.013-1.043 into 0.958-0.967.
25. **Compare kernels by interleaved GPU time; then registers before loops (2026-12-03):** wall time per call hides
    ~0.1 ms of host overhead, N independent calls let the reference overlap kernels, separate runs drift with the GPU
    clock (+-15 %): bench/external/ab_gpu_time.py (one process, alternating blocks, our command-buffer times, the
    reference's Metal System Trace intervals; self-check 1.000). When a fused kernel loses to an unfused reference,
    `prof-lokinfer metal regs` first: the fused SwiGLU's two accumulator sets (101 GPRs) cost the race, not its loop;
    interleaving gate / up rows in the B loader (one accumulator set) turned 1.013-1.043 into 0.958-0.967.
26. **Threadgroup offsets must be 16-bit (`short`) to fold (2026-12-03):** threadgroup addresses are 16-bit on Apple
    GPUs; with `int` lane offsets (or the simdgroup_load intrinsic, which re-derives lane addresses per call) the
    compiler cannot fold compile-time fragment offsets into the load immediates and spends an iadd per load
    (attention: 106 iadd / 51 base registers per key block vs MLX's 34 / 18). `short` lane offsets + `short(constant)`
    indices: 32 / 18, and the kernel went from 1.004-1.010 to 0.977-0.978 vs MLX. Check: count `threadgroup_load` base
    registers and immediates in `prof-lokinfer lines` output.
    2026-12-18 refinement (Qwen3.8 G 6 flash prefill, compile-only probes): `short` terms are not enough when the
    base sums two runtime terms (lane + simdgroup slice: C++ promotes the sum to `int`): 290 iadd per 128 MMA. Compute
    each per-lane index as ONE `ushort` variable (or an OR of disjoint bit fields), then `tile + idx`: 159, and the
    2048-row cell went 1.035 -> 0.978. Loops must be fully unrolled for the offsets to be compile-time at all.
27. **Size screening caps from a hard real input (2026-12-04):** the certified LM head's 256-survivor cap was tuned on
    Qwen3-ASR; on Llama 8B a hard real token (BOS, top-2 gap 0.72) leaves ~8k rows inside the 6-bit bound, so every
    token with a small margin paid screen + all-rows fallback (4.73 ms, slower than dense). Model the bound in numpy on
    real hidden states first (a BOS hidden is cheap: attention over one key = V), then set the cap: 32768 -> 0.704 vs MLX.
28. **One Metal System Trace at a time, and read the self-check (2026-12-09):** a race process that dies mid-recording
    leaves its `xctrace record` running (attached to a dead pid); every later race then runs next to a second
    system-wide GPU trace and its command buffers read 5-80x their own kernel time. ab_gpu_time.py refuses to start
    next to another recording and stops its own in `finally`. Never score a row whose trace/ours-cb is not ~1.000, and
    check the reference's number for plausibility against its own neighbours (e.g. down slower than gate|up = wrong).
    Never time the attach either: xctrace's attach latency went from < 4 s to 18.8 s in one afternoon and a fixed sleep
    traced only other processes for three arms ("0 blocks"); wait for its "Ctrl-C to stop" line. Long command buffers
    can read above their own trace intervals (trace/cb 0.5-0.8 on big rows only): the script also prints trace/trace
    (both engines by trace intervals, the symmetric ratio), but a row counts only after a clean rerun.
    Keep recordings short (<= 16 rows): a long recording drifts (later rows ~2x slower for both engines, self-check
    1.00 -> 0.27 in an 84-row trace); race option arms row-major so a row's arms share the same moment (2026-12-09).
29. **A declared workspace serializes independent kernels (2026-12-18):** when per-call time stays flat as a chain of
    independent ops grows (ours 18 / 10 / 8.4 us at 1 / 8 / 48 calls, the reference 41 / 5.7 / 1.6), count barriers
    first (`lokinfer._lokinfer.gpu_counts()` around one call), not kernel shapes. A `scratch` out that the planner
    reuses at the same arena offset reads as a write-after-write for the hazard tracker, so every pair of independent
    ops got a barrier, even when the call never touched its scratch (M = 1 GEMV). Fix: `KernelEntry::scratchIdle`.
    Keep it conservative: a kernel that also writes a buffer the tracker cannot see (a shared split-K partials buffer)
    must keep reporting its scratch as used. Drifting arms: with a ~1 GB weight the 2nd / 3rd arm of one run read
    10-40 % slower for BOTH engines; race each candidate as the first arm when the arms are that close.
30. **Small ops are a level-1 cell too, and vector width is per size (2026-12-18):** norms, RoPE, gates, KV writes
    and the embedding gather each need their own L1 case (bench/external/ab_gpu_time.py `q38s:OP`): the port's
    one-element-per-thread kernels lost 1.5-2.8x at prefill sizes (a 256-wide head norm on a whole threadgroup, an
    embedding that re-decoded the K-quant scale per value, 2-byte copies). The fixes (one simdgroup per head with
    simd_sum; 8 values per thread with one scale decode; 16-byte copies; the head norm fused with RoPE) won 2-4x.
    But a vectorized elementwise kernel LOST at 1-128 rows (fewer threadgroups on a launch-bound op: 5.7 -> 8.8 us),
    so race every width at every row count and pick by size in the run function.
31. **A tiny-kernel cell that loses 1.5-2x: count command buffers before touching the kernel (2026-12-18).**
    `gpu_counts()` around one call showed 4 commits for 48 independent GEMVs: the early commit cut the chain into 4
    command buffers and the GPU idled while the CPU encoded each next one (2.9 -> 1.9 us per call in one buffer, same
    kernels). Race GPU time with the reference's command-buffer layout (docs/benchmarking.md). What was left was
    dispatch-rate bound (~1.6 us per dispatch for both engines), so the fix was one dispatch fewer: two small projections
    of the same input packed into one GEMM (beta | alpha, as vLLM's in_proj_ba) plus a GEMV shape picked for small N.
32. **Same kernel, same grid, still slower than the reference: count BARRIERS too (2026-12-18).** A q8_0 GEMM cell of
    independent calls lost 1.7 % after ten kernel variants; our 32x32 loop disassembled shorter than the reference's.
    `gpu_counts()`: 8 dispatches, 7 barriers. Every q8 GEMM op declared an f16 scratch buffer for a path it was not
    taking, all at one arena range, so the hazard tracker serialized independent GEMMs; the reference overlaps them and
    fills each kernel's last wave. Declaring the scratch idle when the call cannot touch it (KernelEntry::scratchIdle)
    flipped the cell (1.018 -> 0.973) and helps the forward pass (q / k / v and gate / up are independent). Any op
    with scratch or a shared side buffer: check it is not a fake dependency. Also: profile a saved race arm with its
    own options (they must travel in the .lkm), not the defaults.
33. **Big model on a small machine: watch memory and the GPU clock, not just kernel time (2026-12-18, 27B on 32 GB).**
    (a) Sample `vm_stat` (free / wired / compressor) every 2 s during a load: fresh host copies of 20 GB of weights sat
    unwired until the build and the memory compressor packed 18 GB of them (desktop frozen); committing + requesting
    residency every 1 GB while creating the buffers (gpu.resident_chunk_mb) keeps pressure normal. (b) Run decode back to
    back with `powermetrics --samplers gpu_power`: after ~1 s at full load the GPU fell from 1398 to ~680 MHz (~13 W)
    and stayed there, the reference too; short series broken by any ~20 % idle (sensor reads!) never see it. Sustained
    decode time is then set by energy per token: compare kernels at the capped clock as well, and never trust a
    "fast" series that had idle in it. (c) After a reboot, check PATH (cmake) before trusting an empty result table.
34. **Out-of-core model: GPU time per token far below wall time -> check the submit cost before the kernels
    (2026-12-20, MN5).** Decode was 1064 ms per token with 78 ms of kernels: past ~12.5 GB of GPU allocation each
    command-buffer submit cost ~7 ms in the driver (docs/big-models.md "GPU submit cliff"), and 70 separately compiled
    graphs held 3.9 GB of private arenas. One `compile_multi` model + an expert pool sized to the measured budget:
    190 ms per token. Tools: `gpu_record_cb_times` (busy vs span), `gpu_counts` (buffers / residency commits per
    token), `sample PID`.
35. **Projections that share an input: pack them, and pad the packed N to the GEMM's aligned tile (2026-12-21,
    MN5).** GDP layers' [qkv | beta | alpha | gate] and DSA layers' [q | k | v | indexer k] each became one Q8_0 GEMM
    (vLLM's in_proj_qkvz / fused_qkv_a_proj idea); each consumer reads its columns through a row stride + column offset
    (no copy, bit-identical). Unpadded N 18528 missed the 64-aligned path and was 5 % SLOWER than the separate GEMMs;
    32 zero rows (N 18560) made it 1 % faster. The DSA pack paid most at decode (-12 %: one GEMV launch instead of two).
36. **Activation epilogues must be cheap (2026-12-21, MN5).** The clamped squared ReLU fused into the GEMM tile's
    epilogue with precise::tanh was slower (+1.3 %) than the separate memory-bound pass it removed (the epilogue runs
    at the tile's tail, nothing overlaps it); the exact one-exp form (only y > 0 matters after the clamp) won 1.2-1.7 %.
    In a split-K reduce or a GEMV's final store the activation is ~free (decode GEMV: -10.6 %).
37. **Per-op timers need time-based warm-up, and ratios against a stored reference need the same machine state
    (2026-12-21, MN5).** 3 warm-up calls + 9 runs (~10 ms of GPU work at decode size) gave bimodal decode cells (17.4 vs
    22.4 us across processes); >= 1 s warm-up + >= 2 s measured fixed it. After ~5 h of GPU work the Mac reached
    thermal pressure 1-2 (GPU ~1000 MHz busy) within minutes of a full-table run, and rows recorded while the flag
    still read 0 were already 1.3-1.4x slow: record the pressure per row, check the clock (prof-lokinfer power) before
    a record, and trust interleaved A/Bs over ratios to an export taken on a cool machine.
38. **A per-op timer must keep the GPU busy, or decode cells lose to the clock governor (2026-12-21, MN5).** Our
    Level 1 tool capped repeats at 64 (~0.4 ms of GPU work per decode call), then synced: the GPU idled between calls
    and ran at 979 MHz, while llama.cpp's test-backend-ops (~1 s of back-to-back repeats) held 1327 MHz. Two decode
    GEMVs read 1.57x / 1.15x slower than llama.cpp and an hour went into kernel variants. With ~4 ms per call the
    unchanged kernels read 0.58x / 0.57x. Measure the clock (prof-lokinfer power) under both tools first.
24. **A phone test run that sits in `sock_recv` with ~0 CPU: FIRST check the transport** (`xcrun devicectl device info
    details --device UDID | grep 'Transport Type'`): `localNetwork` = Wi-Fi only, no USB cable -> plug it in (2026-12-03: an
    hour of server debugging; scripts/ios_deploy.sh now refuses wireless). Then it is a server-side stall: check the phone
    console for "client connected" (absent = the session thread never served the handshake), probe with a fresh
    `RemoteDevice.connect` (reset by peer = the acceptor is alive, the session thread is stuck), then restart the host
    (`scripts/ios_stop_host.sh` + `scripts/ios_deploy.sh`). Restarting CoreDeviceService moves the tunnel to a new
    address and kills the console stream: redeploy afterwards to get the console back. Always pass `--device=iphone`
    (LOKINFER_IPHONE alone only names the phone; the tests then silently run on the Mac).
20. **Keep the tools in the repo, not the scratchpad.** Comparison scripts that decide a gap belong under bench/
    (bench/external/ for other engines, bench/kernels/ for own-vs-own) with their setup in the docstring; a session's
    scratchpad is wiped. 2026-12-03.

### Re-earning the three levels after replacing borrowed kernels (Llama 3 8B, Mac, 2026-12-03..06)
After every MLX-derived kernel was removed, the levels were redone in order: Level 1 kernel scorecard at every E2E
shape (interleaved GPU time vs MLX), Level 2 forward pass at 19 shapes vs MLX + llama.cpp, Level 3 E2E 12 cells; all
three led again (user-accepted). What it took: an own GEMM core with occupancy-aware edge handling (peak registers set
the class before Apple family 9), per-shape attention rules, a regression A/B of every other model against the
pre-removal commit, and measurement hygiene (AC + no sleep, own-pid trace filtering, balanced in-process A/Bs). Time:
~3.5 days of wall time, of which ~1 day was lost to measurement artefacts (sleep, drift, trace pollution, disk).

### Pitfalls (symptom → cause)

- **lokinfer "wins" `answer-long` by 10 % but `n_out` differs between engines** → forced OSL not enforced
  (assertion 2).
- **Warm TTFT ≈ cold** → the cache did not engage (template re-render, or the adapter re-tokenized from text);
  assertion 5.
- **Cold scenario faster in rounds 2-3** → cache not flushed (assertion 4), or the harness replayed a cached result.
  Reusing compiled artifacts between runs is fine; reusing timings never is: every number must come from a run in
  this session's raw file.
- **The iPhone llama.cpp row is 30 % slower than llama.cpp's own app reports** → different measurement points (its
  pp / tg vs our TTFT / TPOT), or its knobs are not its best lossless set. Compare definitions, then the knob file.
- **Big swing between processes, steady within one** → runtime state (command-buffer gaps, residency), not heat:
  `LOKINFER_BENCH_DIST=1` and `cb_times` (docs/benchmarking.md).
- **Several engines in one process rank differently than one per process** → shared GPU / allocator state; one
  engine per process (Harness adapters).
- **A reference engine's row is 100-10,000x too slow on some cases only** (llama.cpp prefill 512 = 184 s, 2048@P =
  10 min, 2026-12-04) → the Mac slept mid-rep: on battery with the lid closed it sleeps every 5-17 min even under
  `caffeinate` (idle sleep only). Gate every timed run on `pmset -g batt` = AC and no Sleep entries in `pmset -g log`
  during the run; drop rows measured otherwise (`perfdb._write_json` keeps the file's format when removing rows).
- **A decode A/B shows +2-3 % "regression" that vanishes warm** → decode was timed right after a prefill case in the
  same process: the GPU's post-prefill clock / power state, not the kernels (8B 8-bit: 29-30 ms there vs 22.6 ms warm).
  Race decode on its own, warm, under `prof-lokinfer power` (clock + W per run), balanced order (new old old new).
- **Separate-run numbers drift 5-10 % for the same code** (8B prefill 2048@6144: 4350-4820 ms across four runs on
  one afternoon; display awake, `duetexpertd` busy) → for an own change, A/B it in-process or with a balanced env
  toggle (`LOKINFER_F16_GEMM_ALIGNED=1/0`, new old old new); separate engine runs only rank engines, and a thin cell
  (x1.01) is within that drift.
- **A trace-based GPU-time A/B prints nonsense (reference 1 µs, self-check 0.04-0.5)** → Metal System Trace's
  `metal-gpu-intervals` table is system-wide: with the display awake WindowServer's vertex / fragment intervals fill
  the idle gaps the block split relies on. Keep only the bench process's intervals (filter by pid; both engines run
  in it); the self-check (trace / command-buffer time = 1.000) is what catches it.
- **The disk fills overnight** → every `xctrace record --attach` leaves its raw buffer (`instruments*.ktrace`, ~2 GB)
  in the user temp dir (158 = 69 GB) and `prof-lokinfer metal regs` leaves its disassembly dir: delete them after the
  export / per chunk; check `df` before long runs.
- **A bench "ran the old code" or crashed halfway** → the editable package rebuilds on import: editing a kernel while
  a multi-run A/B is going hands the next run half-edited code. No source edits while a bench sequence runs.
- **A reference's correctness check says MISMATCH** → read the full output before blaming the harness: llama.cpp's
  f16 greedy text diverges from the reference after ~12 words (summation order), while the captured head was only its
  loading banner; a numeric divergence is not a harness bug.
- **One reference's small cases look slow only in the sweep** (llama.cpp prefill 256: 499 ms in the L2 sweep, 415 ms
  alone) → its harness ran every size in one process call with no idle, so the case after the hot 2048 one inherited
  the heat; every engine needs the same idle before every case (llama-bench --delay) and the same statistic (median,
  not llama-bench's mean avg_ns).
- **The benchmark flatters the code** → the scenarios miss a slow path (an unaligned length, a long history, a pause
  between turns, a chunk boundary). Lengths that happen to align with a block or chunk size can hide a loss that
  unaligned lengths show; add a scenario when a real chat pattern has no case. A workload without a case is not
  protected.

### Sources

- Kalibera & Jones, "Rigorous Benchmarking in Reasonable Time" (ISMM 2013): https://kar.kent.ac.uk/33611/
- Mytkowicz et al., "Producing Wrong Data Without Doing Anything Obviously Wrong!" (ASPLOS 2009): https://doi.org/10.1145/1508244.1508275
- Olympio et al., "Reproducible LLM Inference Benchmarking: A Sequential Isolation Protocol for Regression Testing" (CV 15.2 % → 2.2 %): https://arxiv.org/abs/2610.09778
- Iglewicz & Hoaglin modified z-score; hyperfine's threshold: https://github.com/sharkdp/hyperfine/blob/master/src/outlier_detection.rs
- Google Benchmark random interleaving (~40 %): https://github.com/google/benchmark/blob/main/docs/random_interleaving.md ; https://github.com/google/benchmark/blob/main/docs/reducing_variance.md
- On-device LLM measurements: iPhone 16 Pro MLX Swift sustained load (peak 40.49 → plateau 23.67 tok/s, thermal states per iteration): https://arxiv.org/abs/2603.23640 ; Xiao et al. (thermal stabilization, rest between rounds): https://arxiv.org/abs/2410.03613 ; MELT, Laskaridis et al. (MobiCom'24): https://arxiv.org/abs/2403.12844
- Apple `ProcessInfo.ThermalState`: https://developer.apple.com/documentation/foundation/processinfo/thermalstate-swift.enum ; increased-memory-limit entitlement: https://developer.apple.com/documentation/bundleresources/entitlements/com.apple.developer.kernel.increased-memory-limit
- On-device benchmark apps: ExecuTorch Apple benchmark (XCTest, first iteration as warm-up): https://github.com/pytorch/executorch/tree/main/extension/benchmark/apple/Benchmark ; llama.swiftui bench: https://github.com/ggml-org/llama.cpp/tree/master/examples/llama.swiftui
- lokinfer: include/lokinfer/remote/server.h, src/remote/server.cpp (frames, features, keepalive, MEMORY), python/lokinfer/remote.py, docs/benchmarking.md (cool-downs, iPhone protocol, tunnel rule, locks), docs/baselines.md §4, scripts/iphone_wait_nominal.py, bench/perfdb.py


**Measure energy per token, not only time (2026-11-30, Llama 3.1 8B decode on an M2 Max):** a recorded E2E session
put lokinfer's TPOT behind MLX on 4 / 6 scenarios with a 10x wider spread, although the forward-pass bench had it
ahead (40.3 vs 44.2 ms). Under `prof-lokinfer power` both engines ran at ~480-500 MHz (the Mac was heat-throttled
after hours of load) and lokinfer drew ~50 % more GPU power for the same 16 GB per token: under a thermal / power cap
the GPU clock follows energy per token, so the kernel with the lower J per token wins sustained decode even if it
loses at full clock. Here the K-split GEMV (32 B of one row per lane, a reduction + barrier per row) won at full clock
by 5-8 % but lost by 9-15 % hot; an MLX-like shape (rows per simdgroup, x in registers) used 23-30 % less GPU power.
Rules: (1) record GPU W next to TPOT for every decode kernel choice and compare J per token at equal clock; (2) pick
decode defaults on both a cool and a sustained (hot) run, not one cool burst; (3) a laptop's recorded E2E session is a
sustained run: tune for it. Research: docs/impl-notes/llama3-mac-decode-energy-research.md.

**Decode energy also sets the NEXT prefill's speed (2026-11-30, same model):** in an E2E session every timed prefill
follows the previous request's decode. A Metal System Trace (`gpu-performance-state-intervals`) showed the 1k prefill
right after a 512-token decode running in the Minimum / Medium GPU performance state, never Maximum, although the GPU
was 99.4 % busy with no submission gaps; the same prefill after 5 s idle ran 92 % in Maximum (1580 vs 1950-2000 ms).
Die temperature was the same in both cases: the firmware's power controller (a PI loop over averaged power, Asahi
t6021.dtsi) is wound down by the decode's power and needs seconds to recover. Rules: (1) look at the GPU performance
state, not temperature (powermetrics' thermal pressure stays "Nominal"); (2) energy per decode token is a TTFT lever,
not only a TPOT one; (3) a session harness must give every engine the same thermal start (cool-down per engine block,
rounds = a multiple of the engine count), or position in the order decides the ranking.

**A model package freezes its runtime options: re-export after every tuning change (2026-11-30, Llama 3.1 8B):** the
E2E text model (`models/<family>/export_text.py` -> ~/.cache/lokinfer/models/<id>/*.skel) bakes each target's
runtime_options.json into the graph skeletons at export time; TextModel::load does NOT read the repo's
runtime_options.json. Two new defaults (a GEMV shape and a ported attention kernel) were committed to the options file,
two recorded E2E sessions and a bisect then ran the OLD package: every arm looked identical and a real 0.6-0.8 s
prompt-xl win was invisible. Only env overrides (LOKINFER_*) and explicit load-time settings reached the model. Rules:
(1) after any runtime_options.json change, re-export the package before an E2E run; (2) prove the in-model dispatch
(a one-off log of the chosen kernel, or a value that must fail) before trusting an "no effect" A/B; (3) the forward-
pass bench builds graphs from the repo and the E2E pipeline from the package: they can disagree. (2026-12-20: happened a
third time on the Gemma 4 26B, 6 of 23 options baked; `bench/e2e/package.py` now re-exports before every lokinfer
E2E run on the Mac and the iPhone, so a record always runs the current options.)

**Race the reference kernel before calling anything a bound (2026-11-30, Llama 3.1 8B prefill attention, M2 Max):**
an earlier phase closed "beat MLX's attention" as "bounded" from counters and a roofline argument; a direct,
GPU-resident race of the same shapes later showed MLX's steel_attention 7-30 % ahead. What closed the gap: (1) port the
reference kernel itself (vendored, unmodified building blocks + the kernel body specialized to our layout, with
attribution) instead of re-deriving its tricks one by one (our "MLX-like" flash2 had the same tiles and stayed 18 %
behind); (2) compile-time specialization: MLX's function constants (align_Q / align_K) remove the safe-load and
length-mask branches; as runtime flags the port was still ~5-10 % behind, as template parameters (an `_a` kernel the
host picks when the chunk is aligned) it tied or won; (3) check the race inputs: a raw lk.compile does not load the
model's runtime options (pass them explicitly), and the reference's layout may differ (we tested a contiguous-rows
case to rule it out). Then improve on parity.

**Race kernels in dependent chains, not as independent batches (2026-12-01):** a microbench that issues N
independent kernels per call lets a framework with concurrent encoders (MLX: DispatchTypeConcurrent, barriers only on
data dependencies) overlap them, while a serial encoder runs them back to back; the "kernel race" then measures
dispatch concurrency, not the kernel. In a decode step the ops depend on each other, so build the race as a chain
(each GEMV's input = the previous output; e.g. rms + gate|up + SwiGLU -> down + residual) for both frameworks. The
lokinfer Llama decode GEMVs "lost" 3-5 % to MLX as an independent batch and tied / won as chains.

**GEMV instruction overhead (same day, decode):** counters showed lokinfer's decode GEMV with 2.5x the load-unit
utilization and 40 vs 57 % occupancy of MLX's at equal bandwidth; native disassembly (lokinfer.prof.metal.native_regs)
explained it: the K split left ONE K step per thread at K = 4096 (~4 instructions per MAC, 35-106 GPRs). Halving the
per-step width (8 halves per lane, `ks..v8`) cut registers to 22-39 and GPU energy 10-15 % at equal speed. Look at
instructions per MAC and registers, not only bytes per load, when a memory-bound kernel burns more power.

**Prove the arms differ (2026-11-30):** an A/B harness that silently drops the knob produces "no effect" and "too
noisy to call" verdicts that look like real results (run.py parsed `--lk-settings` and never applied it: three
experiments were void before an in-model check that *had* to differ came out identical). Print the effective
settings of each arm in the log, and include one arm with a known large effect (or a known-different output) before
trusting a null result.

**Two-device scheduling (Llama 3 port, 2026-11-29):** a phone job is not "free" for the Mac. The phone's kernel tests
compute their float64 references on the Mac CPU (275 % CPU for minutes at Llama prefill shapes), and a LokiHost
deploy compiles with xcodebuild; either one under a recorded Mac session contaminates it. Run Mac recordings only
next to the phone's light steps (benches, E2E sessions: the Mac side only waits), and hold the build lock during a
recording so no build of your own overlaps. A harness that pauses background daemons (mediaanalysisd,
photoanalysisd) must resume them on SIGTERM too, not only in `finally` (a killed session left them stopped).
## The reference LLM inference engines

Use them for three things:
- **ideas**: how each pipeline component is built;
- **oracles**: HF for correctness;
- **baselines**: the fastest few per device.

The rule of docs/how-to-port-model-details.md step 6 holds for E2E too: time the 3-4 likely-fastest engines per
device, with Core AI expected first on Apple GPUs; never skip one of those; ignore the slow tail. Only engines that run
the identical weights or a lossless conversion get a row (user decision).

### Overview

| engine | Mac GPU | iPhone | elsewhere | role for lokinfer E2E |
|---|---|---|---|---|
| llama.cpp | Metal | Metal (XCFramework) | CUDA / HIP / Vulkan / CPU | top baseline on both devices; tokenizer / template / sampler tests to copy |
| MLX / mlx-lm / mlx-swift-lm | yes | Swift | CUDA backend of MLX | top baseline on both devices; one-step-ahead loop; KV cache classes |
| Core AI (Apple, WWDC26) | GPU (ANE and CPU possible) | GPU / ANE | — | expected-strongest Apple baseline; pipelined engine design |
| BaseRT | Metal (M1+) | not supported | NVIDIA GB10, AMD Strix (Linux) | Mac baseline only where its own format is a lossless match; proprietary engine binary |
| ExecuTorch | Core ML; MLX and Metal backends experimental | Core ML / XNNPACK | CUDA etc. | runner and stats structure; secondary baseline |
| HF Transformers | MPS, eager | no | yes | **the oracle** (tokenizer, template, greedy, logits); slow baseline |
| vLLM | CPU upstream; `vllm-metal` plugin (MLX-based) | no | primary | tests, detokenizer, bench definitions |
| SGLang | opt-in MLX backend | no | primary | overlap scheduler, radix cache, extend kernel, KL consistency tests |
| TensorRT-LLM | no | no | NVIDIA only | accuracy methodology, overlap executor |
| LMDeploy | no (none found) | no | NVIDIA, Ascend, ... | KV quantization policy, template registry |

Source paths below were re-checked on GitHub `main` / `master` (or the pinned local checkouts) on 2026-11-29. Paths move
often, so re-check before quoting.

### llama.cpp

C/C++ engine on GGUF files with ggml backends; Mac and iPhone via Metal. iOS build: `build-xcframework.sh` ->
`build-apple/llama.xcframework`; the example app is `examples/llama.swiftui`.

- **Tokenizer:** `src/llama-vocab.cpp` (`llama_tokenize`, `llama_token_to_piece`, `llama_detokenize`). The
  pre-tokenizer regex is chosen by the `chkhsh` of `CHK_TXT` in `convert_hf_to_gguf_update.py`.
- **Templates:**
  - `common/chat.{h,cpp}` (`common_chat_templates_init`, `common_chat_templates_apply`);
  - its own Jinja engine `common/jinja/{lexer,parser,runtime,value,caps,string}.cpp` (minja removed);
  - the legacy built-ins `src/llama-chat.cpp`;
  - output parsing `common/chat-peg-parser.cpp`, `chat-auto-parser*.cpp`.
- **KV:** `src/llama-kv-cache.cpp`, plus `-iswa`; there are DSA / DSv4 / MSA variants too. `-ctk / -ctv` quantize the
  KV; `src/llama-context.cpp`.
- **Sampler:**
  - `src/llama-sampler.cpp`: the chain API `llama_sampler_chain_init`, `llama_sampler_init_*`;
  - `common/sampling.cpp`;
  - default order penalties -> dry -> top_n_sigma -> top_k -> typical -> top_p -> min_p -> xtc -> temperature.
  - **Backend (in-graph) sampling** exists now: samplers with a `backend_apply`, `llama_get_sampled_token_ith`, the
    `-bs/--backend-sampling` flag, tested by `tests/test-backend-sampler.cpp`. It is the reference design for the
    guide's "sampler as the final layer of the graph".
- **Loop / CLI:**
  - `tools/cli` (llama-cli), `tools/completion` (the old main);
  - `tools/server` (slot prompt cache: `cache_prompt`, `cache_n`);
  - speculative decoding in `common/speculative.cpp`.
- **Benchmarking:** `tools/llama-bench` (`-p 512 -n 128 -r 5 -d <depth> -o json`).
  - It feeds **random tokens, with no sampling and no tokenization**, calls `llama_synchronize` per step, and does not
    time the depth prefill.
  - It measures pp / tg throughput, not TTFT.
  - In-process counters: `llama_perf_context_data` (`t_p_eval_ms`, `t_eval_ms`, `n_p_eval`, `n_eval`).
- **Setup notes:**
  - Mac: pin a build (lokinfer uses b12125 with patches in the baselines checkout). Convert with
    `convert_hf_to_gguf.py --outtype f16` (lossless for f16; Q8_0 / Q4_0 only match their own formats).
  - The E2E adapter is a small C++ shim on the C API (dashboard "Harness adapters"). Do not use llama-cpp-python: it
    lags upstream.
  - iPhone: the same shim in the llama.cpp harness app (XCFramework, Metal), built on the existing `llamacpp-ios`
    harness, with the shared device-side timing shim (see the dashboard's "Harness adapters").
  - Knobs: `-ngl` all, flash attention on (lossless reassociation), `-b / -ub` tuned, KV f16.
  - Thinking off: `--jinja --chat-template-kwargs '{"enable_thinking": false}'`, or the shim passes the kwargs.
- **Learn from it:**
  - test-suite design: tokenizer goldens + random fuzz, Jinja vs `jinja2`, sampler toy table, backend-ops NMSE;
  - quant formats;
  - the KLD tool.

### MLX / mlx-lm / mlx-swift-lm

Apple's array framework (lazy evaluation, unified memory, Metal). `mlx-lm` is the Python package; `mlx-swift-lm`
(`MLXLMCommon`) is the Swift one.

- **Loop:** `mlx_lm/generate.py` `generate_step`.
  - Chunked prefill with `prefill_step_size=2048` (512 in `speculative_generate_step`).
  - `mx.async_eval(next_y, next_logprobs)` before yielding `y`: the GPU computes token n+1 while the CPU handles n.
  - `mx.clear_cache()` every 256 tokens.
  - `kv_bits`; `quantized_kv_start` = 5000 (`DEFAULT_QUANTIZED_KV_START`).
  - `stream_generate`, and batching in `BatchGenerator` / `batch_generate`.
- **KV:** `mlx_lm/models/cache.py`.
  - `KVCache` preallocates in 256-token steps.
  - `RotatingKVCache` keeps a fixed number of tokens at the front.
  - Also `QuantizedKVCache`, `ChunkedKVCache`, `ArraysCache` (recurrent state), and the batch variants.
  - `trim_prompt_cache`, `save_prompt_cache` / `load_prompt_cache`, `LRUPromptCache`.
- **Sampler:** `mlx_lm/sample_utils.py` (`make_sampler`, `apply_top_k / top_p / min_p / xtc`, penalties).
- **Streaming detok:** `mlx_lm/tokenizer_utils.py`.
  - `NaiveStreamingDetokenizer`, `SPMStreamingDetokenizer`, `BPEStreamingDetokenizer`; the one used is picked from
    tokenizer.json's decoder.
  - Text is held back on a trailing U+FFFD.
- **Swift:**
  - `Libraries/MLXLMCommon/Evaluate.swift`: `TokenIterator` with `asyncEval`, `GenerateParameters`;
  - `ChatSession.swift`, the KV cache classes;
  - tokenizer and templates via swift-transformers + swift-jinja.
- **Benchmarking:** `mlx_lm.benchmark` (`-p 512 -g 1024 -n 5`, random prompt, EOS disabled). `stream_generate`'s timing:
  - tokenization happens **before** the timer;
  - `prompt_tps = prompt_tokens / time to first token`, which includes the first sample;
  - `generation_tps` is measured from the first token.

  For lokinfer's definitions, the adapter starts the clock before `apply_chat_template`.
- **Setup notes:**
  - Mac: a separate venv; convert to fp16 for the f16 rows, or use the mlx-community 8 / 4-bit checkpoints, which are
    lossless only against lokinfer's MLX-format variants.
  - iPhone: mlx-swift-lm in its harness app (the existing `llama3-mlx-swift` harness), with the shared timing shim. It needs the
    `com.apple.developer.kernel.increased-memory-limit` entitlement (~6.1 GB available). The 3B 8-bit died at decode
    C = 8192 on the phone (docs/baselines.md 9b).
  - Pass `enable_thinking=False` through `chat_template_kwargs`.

### Core AI (Apple)

A new OS framework (WWDC26 sessions 324 "Meet Core AI", 325 authoring and optimization, 326 app integration, 330 Metal
tensors). It is a Swift API to load, specialize per device (optionally ahead of time with `xcrun coreai-build compile
--platform macOS|iOS --preferred-compute gpu`) and run `.aimodel` models. Requires macOS / iOS 27+. Verified sources:
https://developer.apple.com/documentation/coreai , https://developer.apple.com/wwdc26/guides/machine-learning/ , and
lokinfer's own measured notes `docs/impl-notes/research-core-ai.md`.

- **Toolchain:** `coreai-torch` (torch.export -> Core AI), `coreai-core`, `coreai-opt` (compression). Apple's LLM repo
  pins torch 2.9.0 and transformers 5.12.1.
- **LLM stack:** https://github.com/apple/coreai-models.
  - Export: `coreai.llm.export <hf id> --platform macOS|iOS --compression <preset> --compute-precision float16`.
  - The macOS default compression is 4-bit, so f16 needs `--compression none`.
  - Presets in `python/src/coreai_models/export/presets.py`: `4bit`, `4bit_weights_8bit_kv_cache`,
    `fp4_weights_fp8_activations_fp8_kv_cache`, FP8 variants. No int8 weight preset.
  - Exporters: `export/macos.py` (dynamic `main` + optional `prefill`) and `export/ios.py` (static-shape entry points).
- **Swift package `CoreAILanguageModels`** (plus `CoreAILMCommon`), under `swift/Sources/CoreAILanguageModels/`:
  - tokenizer: `Session/TokenizerLoader.swift`, `Bundle/Tokenizer+StopTokens.swift`; templates via swift-jinja;
  - KV: `InferenceEngines/KVCache+CoreAI.swift`;
  - samplers: `Samplers/SamplingConfiguration.swift`, `Samplers/MPSGraphSamplers.swift` (GPU sampling);
  - loop: `InferenceEngines/DecodeLoop.swift`, `CoreAISequentialEngine.swift`, `CoreAIPipelinedEngine.swift`
    (non-blocking encode, GPU sampling, buffers rotated to the pipeline depth), `CoreAIStaticShapeEngine.swift`,
    `ChunkedPrefill.swift`;
  - streaming: `StreamingMarkerMatcher.swift`, `LanguageModel/ThinkTagParser.swift`;
  - `SpeculativeDecoding/`.
- **CLIs** (`swift/Sources/Tools/`): `llm-runner`, `llm-server`, `benchmark` (`llm-benchmark -p 512 -g 1024 -n 5`,
  with `--inference-engine-variant coreai-sequential|coreai-pipelined`).
- **Setup notes** (measured by lokinfer, docs/baselines.md section 9):
  - There is no Llama module: export Llama through the Mistral classes with Llama 3's RoPE frequency table (the Mistral
    path silently drops `rope_scaling`).
  - Core AI keeps one weight copy per entry point, so use a single `main` entry (`LLAMA3_SINGLE_ENTRY=1`) to avoid
    double weights.
  - The **iOS export puts int8 embeddings in even with `--compression none`**, so it is not lossless. The phone runs
    the dynamic macOS-style export, specialized on the device.
  - Specialization is per new shape unless `expectFrequentReshapes` is set. The 8B specialization was a 31 GB
    MPSGraph package and some cases paged.
  - Prefill as ONE `main` call was much faster on the phone than 2048-token chunk loops.
  - The E2E adapter (Swift) is `EngineFactory.createEngine(...)` then `engine.generate(...)`, an async stream, on the
    Mac CLI and in LokiHost.
- **Placement:** "preferred GPU" is not a hard switch. Verify per export with `xctrace` (Core AI template, Neural
  Engine instrument: zero ANE intervals).
- **UNVERIFIED:**
  - whether the iOS static-shape export targets the Neural Engine by default. Apple's authoring skill maps
    iOS / battery to the ANE and its rules (static shapes, BC1S layout) match the iOS exporter;
  - the exact semantics of the FP8 / FP4 presets;
  - Apple's open issue #124 (iOS GPU-pipelined KV >= 2048 gives corrupt output) is noted in research-core-ai.md.
- **Gap in the dashboard section:** its harness-adapter list names llama.cpp and MLX but not Core AI, while the
  baseline rule expects Core AI first. Add a Core AI adapter on both devices.

### BaseRT

From Base Compute. Blog https://huggingface.co/blog/basecompute/basert-release (2026-07-01); papers arXiv:2607.00501
("BaseRT: Best-in-Class LLM Inference on Apple Silicon via Native Metal") and arXiv:2607.19438 (Apple M5 neural
accelerators); repo https://github.com/basecompute/baseRT.

- **What it is:**
  - a C++ runtime written directly against Metal (no MLX / PyTorch / Core ML) with a stable C API;
  - bindings for Python, Node, Rust and Swift;
  - its own `.base` format (`basert pull`);
  - families: Llama, Qwen3, Gemma, Whisper, BERT.
- **License:** the repo (wrappers, tools) is Apache-2.0; the **engine ships as a proprietary prebuilt binary**, so its
  kernels cannot be read.
- **Devices:** Apple silicon Macs (kernel tuning M1-M5; blog benchmarks on M4 Pro and M3); since then also NVIDIA GB10
  and AMD Strix Halo / Point on Linux. No iPhone.
- **Claims** (theirs, unverified by us):
  - decode tg128 up to 1.56x llama.cpp and 1.35x MLX (Qwen3 0.6B Q4 on M4 Pro: 464.5 vs 297.4 vs 343.6 tok/s);
  - prefill up to 1.81x / 1.78x on short prompts, narrowing with length;
  - compared with uzu (another Apple-silicon engine): BaseRT leads decode 5 of 6 configurations, uzu leads most prefill
    configurations on Qwen3-0.6B.
  - **No TTFT reported.**
- **Ideas:**
  - a zero-allocation decode loop (everything allocated at load);
  - architecture descriptors so the hot path never branches on the model type;
  - separate GEMV / GEMM kernels;
  - per-chip kernel selection.
- **Baseline use:** Mac only. Its benchmarks use Q4 / Q8 of its own format, so a row exists only where its
  conversion of our exact weights is lossless; check f16 support per model. Bench with `basert bench <model>`, or
  in-process via the C API for TTFT. uzu is a candidate to check under the same rule (UNVERIFIED whether it is fast
  enough to be top-4).

### ExecuTorch

PyTorch's on-device runtime: `.pte` files via `torch.export`, with delegates.
- **Apple backends:**
  - `backends/apple/coreml`: the recommended GPU / ANE path;
  - XNNPACK (CPU);
  - `backends/mlx` (experimental);
  - `backends/apple/metal` (experimental);
  - `backends/apple/coreai` ("Under construction, not for use");
  - the MPS backend is gone.
- **Runner** (`extension/llm/runner/`):
  - `text_llm_runner.{h,cpp}`: `generate(prompt, config, token_cb, stats_cb)`, `warmup(prompt, max_new_tokens)`;
  - `text_prefiller`, `text_token_generator.h`, `stats.h`;
  - sampler in `extension/llm/sampler/`;
  - tokenizers from https://github.com/meta-pytorch/tokenizers (C++ tiktoken, HF tokenizer.json, sentencepiece);
  - the caller formats the chat template (no template engine found in the runner).
- **Stats:** `inference_start_ms`, `prompt_eval_end_ms`, `first_token_ms`, `inference_end_ms`. TTFT =
  `first_token_ms - inference_start_ms`; decode rate = (n-1) / (`inference_end_ms - first_token_ms`). These are already
  our definitions.
- **Bench:** the app `extension/benchmark/apple/Benchmark` (XCTest; the first iteration is warm-up); the CLI
  `examples/models/llama/main.cpp` (`--warmup`, `--ignore_eos`).
- On Apple GPUs it is usually behind llama.cpp / MLX / Core AI: measure it once per family and keep it only if it is in
  the top 3-4. lokinfer already builds ExecuTorch 1.5.1 xcframeworks (docs/baselines.md 3.5).

### HuggingFace Transformers

The reference implementation, and therefore **the oracle**:
- `apply_chat_template`: Jinja in `ImmutableSandboxedEnvironment`; `add_generation_prompt`, `continue_final_message`;
  extra kwargs like `enable_thinking` reach the template;
- tokenizers;
- `generate` (greedy).

Code:
- `generation/utils.py` (`generate`, `_sample`);
- `generation/logits_process.py` (temperature before top-k / top-p / min-p);
- `cache_utils.py` (layer-based: `DynamicLayer`, `StaticLayer`, sliding-window layers, `QuantizedLayer`);
- `generation/streamers.py` (`TextStreamer.put`: flush on newline, CJK immediately, else up to the last space);
- tests in `tests/generation/` (incl. `test_flash_attention_parity.py`, `test_continuous_batching.py`).

On MPS it runs eager (no auto-compile). It is a slow baseline (time it since it exists), never the one to beat. There
is no iPhone version; swift-transformers (https://github.com/huggingface/swift-transformers, `Sources/Tokenizers/`,
`applyChatTemplate`) is the Swift counterpart for tokenizers and templates. Oracle discipline:
- pin `transformers` and `tokenizers` in the repo `.venv`;
- record their versions in every manifest;
- a version bump that changes ids or templates is a deliberate golden regeneration.

### vLLM

A server engine: PagedAttention, continuous batching, prefix caching. On the Mac, upstream is CPU only; GPU goes
through the community `vllm-metal` plugin (MLX-based). No iPhone. Not a primary baseline on our devices. Learn from:
- **Tests:** `tests/models/utils.py` (O4 above), `tests/tokenizers_/test_detokenize.py`, `tests/detokenizer/`,
  `tests/v1/sample/`, `tests/v1/determinism/`.
- **Detokenizer:** `vllm/v1/engine/detokenizer.py` (`FastIncrementalDetokenizer` on `tokenizers.decoders.DecodeStream`).
- **Sampler:** `vllm/v1/worker/gpu/sample/`, `vllm/v1/sample/ops/topk_topp_sampler.py`.
- **KV / prefix cache:** `vllm/v1/core/kv_cache_manager.py`, `block_pool.py` (chained block hashes).
- **Chat templates:** `vllm/renderers/`.
- **Bench:** `vllm bench serve|latency|throughput`. TTFT = the first streamed chunk minus the request start; ITL = the
  gaps between chunks; TPOT = (latency - TTFT) / (output_len - 1), the same TPOT as the guide.

### SGLang

A server runtime. Pieces to learn from:
- RadixAttention: `python/sglang/srt/mem_cache/radix_cache.py`.
- The overlap scheduler (`managers/scheduler.py`, `managers/overlap_utils.py`): the CPU schedules batch n+1 while the
  GPU runs n.
- The detokenizer manager, and sampling in `srt/sampling/`.
- The extend attention kernel. Reusing a prefix is a kernel problem: q_len > 1 on a cached KV.

On Apple: an opt-in MLX backend (`SGLANG_USE_MLX=1`), else torch MPS. No iPhone.

Its test kit is the most relevant to lokinfer's needs (`python/sglang/test/`):
- `kl_test_utils.py`: prefill-vs-decode KL with the cache-hit variants (O3);
- `test_deterministic.py`, `cache_consistency_jitter.py`;
- `logprob_test_utils.py`;
- the model test (top-5 logprob tolerance 5e-2 / 6e-2, ROUGE-L).

Benchmarks: `python -m sglang.benchmark.one_batch | serving | offline_throughput` (moved from the old `sglang.bench_*`
modules; re-check).

### TensorRT-LLM

NVIDIA only; nothing to run here. Learn from:
- executor overlap: `tensorrt_llm/_torch/pyexecutor/py_executor.py`;
- the sampler: `pyexecutor/sampler/`;
- the KV manager: `cpp/tensorrt_llm/batch_manager/kvCacheManager.cpp`;
- speculative methods: `tensorrt_llm/_torch/speculative/`;
- above all, the hypothesis-test accuracy methodology (`tests/integration/defs/accuracy/README.md`, `accuracy_core.py`,
  reference YAMLs in `references/`; O6 above).

Bench: `trtllm-bench throughput|latency`.

### LMDeploy

InternLM's toolkit: TurboMind (C++ / CUDA) and a PyTorch engine (CUDA, Ascend, ...). No Apple support found (UNVERIFIED
negative). Learn from:
- online int8 / int4 KV quantization (`quant_policy`);
- the template registry with HF fallback (`lmdeploy/model.py`);
- TurboMind generation (`src/turbomind/generation/`: sampling, stop criteria);
- split-K flash decoding.

Benchmarks are in `benchmark/` (`profile_throughput.py`, `benchmark_decode.py`, `benchmark_serving.py`, ...).

### Engine status found by the Llama 3 port research (2026-11-29)

- **llama.cpp moved ~720 commits past lokinfer's pin (b12125)**: v1.1.0 (b12845, 2026-11-26) deprecates
  `llama_batch_get_one` / `llama_decode` for `llama_batch_ext_*` + `llama_process`; PR #32947 (2026-11-25) commits the
  Metal graph in 256-node chunks (+5.5 % tg on a 0.8B). Re-pin before E2E comparisons.
- **The iPhone llama.cpp XCFramework has no Jinja engine** (`build-xcframework.sh` builds with `LLAMA_BUILD_COMMON=OFF`);
  the fallback `llama_chat_apply_template` misses Llama 3.x's system header, so input ids differ. Compile `common/`
  (chat + jinja) into the harness app.
- **Core AI**: two open bugs matter on the phone: #124 (pipelined engine output corrupt once the KV reaches 2048
  tokens) and #312 (GPU failures ignored, `<pad>` streamed). Verify output tokens on every Core AI row; fall back to
  the sequential engine per scenario and label it. Foundation Models (`LanguageModelSession(model:
  CoreAILanguageModel)`) is a text-in / text-out path but cannot force the output length: use the lower engine layer
  for the dashboard.
- **MLX Swift stops on the tokenizer's EOS even with an empty EOS list**: drive `TokenIterator` directly for fixed
  OSL. Its default prefill chunk is 512 (Python: 2048): tune it. **mlx_lm sets the wired limit inside every
  `stream_generate` call**, which lands inside TTFT: set it once at load (same results, fair TTFT).
- **mlx_lm.chat is not a fair multi-turn baseline**: it renders only the new user message each turn (re-inserting BOS
  and Llama's system header). Use `mlx_lm.server` (token trie + LCP; note it deep-copies the KV on every fetch) or an
  explicit LCP harness around `stream_generate`; MLX Swift `ChatSession` keeps an exact token record.
- **bf16 -> f16 is not exactly lossless**: 0.02 % (1B) / 0.05 % (8B) of the values change (all below ~6e-5, error <=
  3e-8; no overflow). Every engine must therefore run the *same* f16 file (an untimed weight-hash check per engine).
- **Warm-up must cover every scenario's prompt length**: Core AI and MLX compile per input shape.
- **ExecuTorch**'s Apple GPU path is now an experimental MLX delegate (Mac only, no iPhone GPU numbers anywhere): not a
  top-4 f16 GPU engine on either device. **BaseRT** (v0.5.5) has an f16 Llama path on the Mac only (closed engine,
  auto-update on by default: turn it off). **uzu** (0.7.5) claims iPhone wins but has no f16 Llama evidence: screen
  once.

### Engine facts found while building the harnesses (Llama 3 port, 2026-11-29, verified by running them)

- **llama.cpp (b12845):** its chat path strips the template's BOS when the vocab adds one, so tokenize with
  `add_special = true` to match the reference ids (not the other way round). `llama_batch_ext_init(ctx)` holds at most `n_batch` tokens and `add_token` leaves the position undefined: set every position (`llama_batch_ext_set_pos`) and chunk prompts yourself; `llama_model_params.use_mmap` became `load_mode`; `chat_template_kwargs` values must be JSON-encoded strings; the server's prefix rule is the common prefix minus 1 when the whole prompt is cached; FA off costs 15-20 % (keep it on); a GGUF's `general.name` records the HF revision it was converted from (a cheap provenance check). The latest release tag (b12845) is not v1.1.0 (`1715275`).
  On the iPhone the best `n_ubatch` is 512 (prompt-xl 3573 vs 3731 ms at 2048); on the Mac 2048. The iOS build needs
  `llama-common` (chat + Jinja) linked in: the XCFramework lacks it.
- **MLX (mlx 0.32.5, mlx-lm 0.32.2):** `stream_generate` re-sets the wired limit and walks every parameter on each call
  (set it once at load); with `max_tokens = OSL` it yields exactly OSL responses, the last after `finalize()`;
  `generate_step` queues one step past the last token, so the cache holds prompt + OSL; a warm prime can make the LCP one
  token longer than the history (the primed token equals the next template token). `prefill_step_size` 2048 is best for
  the 1B; the 8B prompt-xl needs an interleaved re-check (512 vs 2048). Sweeping a knob in ascending order drifted
  +5-20 % with run order on the M2 Max: always sweep interleaved.
- **MLX Swift (mlx-swift-lm 3.33.0, swift-transformers 1.4.0):** prefill step 512 (the default) is best on the phone;
  8192 gets the app killed (memory) on an 8k prompt. Drive `TokenIterator` for fixed OSL.
- **Core AI (coreai-models ca2aecf):** the engine layer never stops on EOS (`.extend(maxTokens: N)` gives N tokens);
  `lastPrefixHitCount` reads 0 after `reset(to: lcp)` (use `processedTokenCount`); without an explicit `reset(to:)` after
  a prime, `generate()` resets fully and replays (#505). The pipelined engine crashes on last-row-logits exports
  ("Shape at dimension 1 of 128 is not a valid substitution for source shape 1"), so exports must return logits for all
  rows: the LM head then runs over every prompt row and is part of Core AI's TTFT. Specialization costs 2.0-2.7x the
  weight size (8B f16: ~31-43 GB: does not fit a 32 GB Mac); bug #124 did not reproduce at 8192 + 128 on iOS 27.2.1.
- **All engines:** the warm scenario needs its own warm-up (a prime + the warm suffix), or the first timed warm run pays
  the suffix shape's compile (MLX Swift 311 vs 51 ms, Core AI 410 vs 50 ms). Harness apps must write results to a file
  on the device and write the console non-blockingly: `devicectl` console sessions drop mid-run (a blocking console write
  once hung an app for 17 min).

- **mlx-lm (0.32.2 / mlx 0.32.5), from the E2E worker:**
  - `stream_generate`'s `wired_limit()` sets the recommended wired limit on entry and restores it on exit; a worker that
    sets it once at load gains nothing from the per-call set, but every call still pays an `mx.synchronize` and a walk
    over all parameters.
  - `generate_step` computes one step past the last emitted token, so the KV cache holds prompt + all outputs; a worker
    tracking cached ids must follow `cache[0].offset`, not its own count.
  - A warm cache can exceed the stored history by 1-4 tokens: the prime's generated token can equal the next template
    token (shared prefix 1200 on the 1B, 1203 on the 8B for 1199 expected). Assert `cached >= expected`, not `==`.
  - `mlx_lm.server` deep-copies the KV before trimming; a worker trimming in place is the lighter form of the same reuse.
  - `prefill_step_size` 2048 (the default) won every alternating pair on the 8B (prompt-xl 4-7 % over 512); an earlier
    ascending-order sweep "found" 512 better: heat drift of 5-20 % with run order. **Knob sweeps must alternate values.**
  - Back-to-back prefills run faster (1B prompt-long ~470 ms repeated vs 666-1000 ms after decode-heavy scenarios, for
    lokinfer too): only rotated multi-round sessions rank engines; a `--quick` run (one round, no rotation) is a
    correctness check, and the engine that runs second after ~35 min of 8B load reads 20-40 % slow.
### Fair E2E timing across engines

The measurement points, adapters and knob files are defined once in "E2E Text Models results Dashboard" (exact
TTFT/TPOT points, harness adapters) and "General guidelines for benchmarking" (the on-phone `GENERATE` command). The
engine-specific facts that make the adapters necessary:
- **llama.cpp:** `llama-bench` excludes tokenization and sampling.
- **mlx-lm:** starts its clock after tokenization.
- **Core AI and MLX:** count the first sample in "prompt tok/s".
- **ExecuTorch:** its stats already match our definitions.
- **BaseRT:** reports no TTFT.

Before timing, every adapter verifies that its prompt ids equal the oracle's and that its greedy output matches the
golden prompt (how-to-port-model-details step 6).

**iPhone baselines (decided 2026-11-29):** each reference engine runs on the phone in its own harness app (as for the
forward-pass baselines, docs/baselines.md), not linked into LokiHost: linking llama.cpp, MLX and Core AI into one app
risks symbol clashes and a heavy build. Fairness comes from a shared timing shim compiled into every harness app and into
LokiHost's `GENERATE`: the same device-side clock, the same timestamp points (text in, each text emit), the same result
record. lokinfer itself runs in LokiHost.

### Sources

https://github.com/ggml-org/llama.cpp ; https://github.com/ml-explore/mlx-lm ; https://github.com/ml-explore/mlx-swift-lm ;
https://developer.apple.com/documentation/coreai ; https://developer.apple.com/wwdc26/guides/machine-learning/ ;
https://github.com/apple/coreai-models ; https://huggingface.co/blog/basecompute/basert-release ;
https://arxiv.org/abs/2607.00501 ; https://arxiv.org/abs/2607.19438 ; https://github.com/basecompute/baseRT ;
https://github.com/pytorch/executorch ; https://github.com/meta-pytorch/tokenizers ;
https://github.com/huggingface/transformers ; https://github.com/huggingface/swift-transformers ;
https://github.com/vllm-project/vllm ; https://github.com/vllm-project/vllm-metal ; https://github.com/sgl-project/sglang ;
https://docs.sglang.io/docs/hardware-platforms/apple_metal ; https://github.com/NVIDIA/TensorRT-LLM ;
https://github.com/InternLM/lmdeploy ; https://github.com/EleutherAI/lm-evaluation-harness . Book 1 ch. 18-22 (leads
only). lokinfer: docs/baselines.md (sections 4, 9-9d), docs/impl-notes/research-core-ai.md, docs/how-to-port-model-details.md
step 6.

---

## Audio input models (speech to text, audio LLMs)

Added 2026-12-08 for the Qwen3-ASR E2E port (plan: docs/impl-notes/qwen3-asr-e2e-plan.md; the four research reports
with all sources: docs/impl-notes/research-asr-e2e/). The guide was written for text models; everything above still
applies once the audio has become prompt embeddings. This section is what differs. Update it during every audio port.

### The three levels apply to every transformer, audio included

Level 1 kernels at every E2E shape -> Level 2 forward pass at every shape -> Level 3 E2E, in that order, per device
(sections "The three levels done right" and the user decisions at the top). For an audio model the shape list is
derived from the audio scenarios: the encoder at every clip length (conv stem + GEMMs + window attention), the LM
prefill at audio tokens + prompt (+ context) rows, every decode position up to prefill + output, and, for real time,
the per-update tail prefills on a cached KV and the per-update encoder window. Streaming shapes are part of every level.

Get that list from a trace, not by hand: run every scenario once through the real E2E worker with the runtime's
per-kernel profile keyed by shape (lokinfer: `LOKINFER_PROFILE=2` prints one row per kernel name + int args per exec
call) and sum the rows per scenario, keeping call counts as weights (bench/e2e/asr_shapes.py ->
perf/qwen3-asr-shapes.json). Hand-derived lists miss the encoder windowing, chunked prefills and the live tail
prefills; a trace cannot. Live scenarios can be traced without 1x pacing when each push computes its update
synchronously (same chunk schedule, minutes instead of the clip length).

Level 2 on the phone (Qwen3-ASR S11 iPhone, 2026-12-12, 38 / 38 won in ~45 min of phone time):
- Order (user): 1) list the important shapes (reuse the Mac list: bench/l2/qwen_fwd.py cells(), minus shapes past
  the phone's caps), 2) measure lokinfer vs the references and give the table, 3) optimize. No measurement first.
- Race every cell against the FASTEST reference for that cell, not one engine: pick candidates from the recorded
  dashboard rows per case (perf/results.json), race the top 2-3 where they are within ~10 %. Here the records said
  Core ML / Core AI led long prefills, the race showed MLX Swift ahead of both: old rows only pick candidates.
- One launch per engine per block (clip), engines rotated per block, the same 30 s settle before each launch,
  thermal recorded, no cool-down waits (LOKINFER_WAIT_ACCEPT=nominal,fair for LokiHost restarts). Blocks of
  ~1-4 min; 4 runs of 6-15 min instead of one long run. Tool: bench/l2/qwen_iphone_fwd.py (--score).
- Cells a reference harness cannot express exactly: race the same work (a ctx decode at C = the clip's decode at C;
  a tail of R rows at position P vs a prefill of R rows: the cheaper work for the reference).
- Check the phone's free disk before reference runs: Core AI specializes models on the device (~9 GB scratch for a
  3.2 GB model) and a full disk also breaks the LokiHost reinstall (docs/big-models.md).

Level 3 on the phone (Qwen3-ASR S12 iPhone, 2026-12-12, 11 / 11 #1 in a 47 min record):
- Re-export the model package and rebuild LokiHost before the record. Tuned kernel options ride in the export's .skel
  metadata, so rules added after the last export never reach the E2E run (bench/e2e/iphone_baselines.py re-exports).
- Re-record when the page's rows predate the kernel work: the 12-08 rows understated short-card TTFT by up to 1.8x
  (clip-5s 94 -> 51 ms).
- A whole-session record runs warm on the phone (fair / serious). Rounds alternate engines, so the ranking holds, but
  our own long-card times can come out above an earlier cool session.
- When the record lands, report it and move to the next step at once. Don't wait for the verdict.

Racing that list against the reference (Qwen3-ASR S10, 2026-12-09):
- Write the reference side of each race from the reference engine's own model code, not from a generic matmul: e.g.
  mlx-qwen3-asr runs the encoder's q / k / v as three separate biased Linears (addmm), erf GELU, fc2 + residual + an
  f16 clip, and runs ALL windows in one dense block-masked call below 20 windows but per-window segments above. Our
  fused / batched kernels race that exact work at our traced M.
- Score by GPU time, not wall time: both engines interleaved in one process, ours from command-buffer timestamps, the
  reference's from a Metal System Trace of the same process (bench/external/ab_gpu_time.py; self-check: our blocks in
  the trace / our own timestamps = 1.000). Wall time carries ~0.1 ms of host overhead per call, and N independent calls
  per evaluation let MLX overlap kernels: both bias short calls (qkv at 50 rows read 1.08 by wall time with 8
  independent calls, 0.85 by GPU time). Decode-size calls: CHAIN dependent calls in one graph.
- Short calls (< ~0.5 ms) must be chained (16 dependent calls in one graph / one evaluation): with a sync after every
  call the GPU never leaves its low clock state and the time stops scaling with the work (Qwen3-ASR encoder qkv: 306 us
  at 104 rows, 316 us at 383; "losing" x1.31 single, winning 0.66 chained). Check: time ~ work across rows, per-pair
  spread < ~5 %; else chain. Dependencies without shape tricks: residual ops chain through the residual input, others
  through a zero-cost view of the output's first M x K elements (both engines the same way).
- Before writing a new race tool, open the previous model's scorecard doc (e.g. llama3-8b-mac-l1-scorecard.md) and
  reuse its tool and method section; generalize the tool (MODEL env) instead of starting over.
- Model runtime options can be scoped per graph ("encoder:f16.x"); a single-op race compiles one graph, so drop the
  scoped keys (or apply the matching scope) before passing the options.

### Pipeline shape

```
PCM (any rate / channels) -> condition (downmix, gain) -> resample (16 kHz) -> features (log-mel | fbank | raw)
  -> length / padding rule + token count -> audio encoder (graph, per window) -> embeddings
  -> spliced at the audio placeholders of the templated prompt -> LM prefill -> the text generation loop
  -> model-specific output parsing (e.g. Qwen3-ASR's "language X<asr_text>" prefix, repetition clean-up)
```

- Build the prompt (and its placeholder count) **before** the encoder runs: the token count is a closed formula of the
  sample count (Qwen3-ASR: 13 tokens per 100-frame chunk + c(c(c(r))) for the remainder, c(x) = (x - 1) // 2 + 1).
  vLLM's multimodal processors and llama.cpp's mtmd both do this (placeholder ranges, then splice).
- Everything after the splice is the text pipeline: tokenizer, template, sampler, stop set, streaming detokenizer, KV,
  stats, the phone's GENERATE. Do not write a second generation loop per modality.
- Optional text input of an ASR model is its **context** (Qwen3-ASR: the system message; Whisper: the previous-text
  prompt, last 224 tokens). The language can be forced (Qwen3-ASR appends `language English<asr_text>` to the
  assistant prefix, so the first generated token is transcript text) or detected (the model emits the tag first: TTFT
  should then be reported to the first transcript token too).
- **How lokinfer does it** (S3, 2026-12-08; docs/text-pipeline.md "Media input"): the model folder's manifest declares
  `inputs.audio` (the front-end recipe) + `inputs.audio_encoder` (graph, placeholder id, row width) and lists the
  prefill graph's inputs (`ids, media, pos, kv`); the chat template (the model's own, rendered by our Jinja engine
  identically to HF) emits one placeholder per `{"type": "audio"}` part; the pipeline expands each to its N, runs the
  front end + encoder, and passes each prefill chunk the rows its placeholders take (the splice is inside the graph).
  One loop for text and audio models; the speech API (`SpeechToText`) is a thin client of it.
- Checks the reference stacks also make: N == 0 rejected (too short); encoder rows == N before the prefill
  ("Audio features and audio tokens do not match" in HF, "Attempted to assign ... placeholders" in vLLM).
- **Prefix (KV) reuse must be keyed by the media content**, not by the placeholder ids (every audio of the same length
  has the same ids): keep a media key per cached position and compare it in the longest-common-prefix (vLLM hashes
  `("mm", hash, offset)` into each KV block; llama.cpp's server matches whole media chunks by id). Unkeyed reuse
  reproduces the previous transcript (vLLM #51374 / #51376, realtime Qwen3-ASR).
- An encoder-output cache keyed by the same content key skips the encoder for a repeated clip (and the real-time
  re-feeds of S8); benchmarks that repeat one clip must turn it off (lokinfer: `GenerateRequest::mediaCache`).
- **On-device runs send the audio, not features or rows** (S4, 2026-12-08): the remote request carries the PCM as a
  content-addressed blob + rate / channels, and the device runs the whole pipeline (front end, encoder, prefill,
  decode, post-processing) on the same model folder the Mac uses. One code path on both devices; the old hybrid
  (graphs on the phone, loop / features / detokenizer on the Mac) tested less than ships. Check memory after the load:
  weights must be mapped once (lokinfer iPhone: GPU +4.1 GB, process footprint +3 MB).
- A CLI for an ASR model follows whisper-cli / OpenAI conventions (research-asr-e2e/s4-transcribe-cli.md): any audio
  format in, `--language auto|NAME`, `--context`, `txt | json | verbose_json` (OpenAI's `{task, language, duration,
  text, segments}`), machine stats (TTFT / TPOT / RTFx) to a separate file or stream, transcripts alone on stdout.
- Qwen3-ASR's thinker declares 3-D interleaved mrope, but its position rows are identical (`cumsum(mask) - 1` on all
  three): plain 1-D RoPE positions over text + audio rows, no rope delta.

### Front end (features)

- The model-specific recipe is a small parameter set; a JSON spec covers HF (Whisper, Qwen3-ASR, Parakeet, Gemma 3n,
  Phi-4), NeMo and Kaldi fbank: sample rate, downmix, gain / peak limit, dither, DC removal, pre-emphasis, n_fft /
  win / hop, window (hann / hamming / povey, periodic or symmetric), framing (center + reflect | snip_edges), power vs
  magnitude, mel (n, f range, slaney / htk / kaldi scale, slaney norm), log (base, floor clamp vs add), normalization
  (whisper max-clamp | per-feature CMVN | fixed stats), length rules (min samples, pad to a frame multiple, pad value),
  the token formula. Some models take raw waveform (Moonshine, Mimi).
- Validate every recipe against the HF feature extractor (<= 3e-5) on real clips and edge lengths (shorter than the
  minimum, exactly one window, one frame past a window).
- Keep it on the CPU on Apple: n_fft = 400 is not a power of two (vDSP's FFT rejects it); the DFT as one GEMM
  (window folded into the basis) on Accelerate is exact and ~1.5 ms per 30 s on an M2 Max (~0.1-0.4 % of E2E). Write
  the output into a shared MTLBuffer (no copy). A GPU mel elsewhere (whisper.cpp CUDA) broke on long audio and was
  disabled. Revisit only if a profile shows the front end on the critical path.
- **Whisper-style normalization is global**: `max(L, max(L) - 8)` uses the max over the whole input, so features of
  old frames change when a louder frame arrives. For streaming, cache the raw log-mel and apply the clamp lazily; a
  cached encoder window stays valid while the clamp floor does not cross any of its values (else recompute it).
  Per-utterance CMVN models cannot stream this way (fixed stats or no incremental mode).
- Resampling differs by stack (qwen-asr / librosa: soxr HQ; HF pipeline / vLLM: torchaudio defaults; ffmpeg swr;
  lokinfer: torchaudio kaiser_best). Differences are ~-100 dB; feed 16 kHz in parity tests and say which resampler a
  baseline used.
- File decoding: ExtAudioFile (AudioToolbox, callable from C++) decodes m4a / mp3 / flac / wav to float on Mac and
  iPhone. Microphone capture stays in the app (AVAudioEngine tap ~100 ms floor; RemoteIO / AUHAL for less); the
  library takes PCM pushes at any rate.
- **Streaming features equal to batch, bit for bit** (lokinfer S2, 2026-12-08: `StreamingLogMel`, `ResamplerStream`;
  tests/unit/test_audio.cpp runs it on Mac and iPhone): (1) a frame is final once its whole window lies inside the
  samples so far *and* the input is past the minimum-length pad: `f * hop + n_fft - n_fft/2 <= n` and
  `n >= min_samples` (the center reflect pad of the right edge changes the last frames; the zero pad to min_samples
  changes all of them). Cache those raw rows, recompute only the edge rows per update, apply the max clamp last.
  (2) The per-frame DFT and mel GEMMs must give the same bits for a row whatever call it is in. Accelerate's sgemm
  did on the M2 Max, **not on the iPhone** (same row, different M -> different bits; caught by the on-device unit
  test). Robust on any BLAS: run every GEMM at one fixed shape (64-row blocks aligned to absolute frame indices,
  unused rows zero) and the elementwise vForce log on the whole block; costs +5..19 % on a ~2 ms step. (3) A polyphase resampler stream equals one-shot only if each output's dot product has a fixed summation
  order (no vectorized reduction whose split depends on the call's length): lokinfer sums 4 interleaved double
  accumulators `(a0 + a1) + (a2 + a3)`, which also keeps the error vs torchaudio under 2e-7 (a fixed-order float sum gave 2.2e-7). Emit an output
  once all its taps have arrived; keep only the input still needed.
- Decoder gotchas (ExtAudioFile vs ffmpeg PCM): mp3 written by LAME / ffmpeg carries its encoder delay and padding in
  the LAME / "Lavc" Xing tag (12-bit delay + 12-bit padding, 21 bytes after the tag); Core Audio ignores it for these
  files (PacketTableInfo fails), so parse it and trim, else the PCM is shifted by the encoder delay (typically 1105 samples). ffmpeg's AAC encoder
  uses perceptual noise substitution by default: decoders fill those bands with different random noise, so ffmpeg-
  encoded m4a never matches across decoders (encode test files with `-aac_pns 0`, or with afconvert); the first
  ~0.4 s also differs (priming handling). With those, wav / flac match ffmpeg exactly, m4a <= 1e-6, mp3 <= 1e-4.
- **Reading streaming features must cost O(new rows), not O(take)** (lokinfer S10, 2026-12-09): returning a fresh
  normalized copy of every row on each read makes a take O(n^2) (20 min take read every 2 s: 3.64 s of mel work vs
  80 ms batch). Keep the normalized buffer, renormalize only from the last stable row unless the global max rose (then
  all rows: the clamp floor moved), and hand out a const reference. Result: 20 min 3.64 s -> 138 ms, 5 min 178 -> 35 ms,
  still bit-equal to batch. Benchmark the streaming path at the longest take you support, not only at 2-30 s: the
  quadratic term is invisible on short clips.

### Encoder

- Audio encoders often attend in windows (Qwen3-ASR: 1 s conv chunks of 13 tokens, block-diagonal attention over 8 s =
  104-token windows). Engines differ: llama.cpp encodes per window, mlx-audio-swift batches windows without a mask,
  mlx-audio / CrispASR use a dense block mask, transcribe.cpp uses full attention (different math). The official
  qwen-asr package does not apply the window mask on sdpa / eager attention (issue #213): check which semantics a
  reference has before comparing ids.
- Finished windows never change: the basis of exact streaming (cache them).

### Per-component E2E gate (user, 2026-12-21)

Winning the E2E total is not enough. The Level 2 margin can shrink at Level 3 because some E2E components are faster in
the reference, or the total can hold while some components lose and others win. So every Level 3 record carries a
per-component table, both engines, every scenario, each component's share of E2E time:

| component | ours (how) | reference (how) |
|---|---|---|
| template + tokenize | pipeline stamps (rendered / tokenized) | worker stamps |
| prefill compute | GPU busy per chunk (gpu_record_cb_times) | Metal System Trace, llama_perf_context |
| expert I/O (out-of-core MoE) | ExpertCache hits / misses / host hits / read wait / prefetch use | llama_moe_cache stats, direct I/O MB |
| GPU idle, host round trips | command-buffer busy vs span (lokinfer.prof.overhead) | Metal System Trace |
| decode compute | GPU busy per token | Metal System Trace |
| sampling, detokenize, per-token host work | pipeline stamps | worker stamps |

Any component where ours is slower than the reference and that is a non-negligible share of the E2E time is an open
item, investigated, benchmarked, profiled and optimized like a Level 1 kernel loser. Negligible components (a share
of the total near zero) are listed, not chased. For out-of-core MoE models the expert cache comes first
(docs/big-models.md "Out-of-core MoE").

How it was done for MN5 (2026-12-21, bench/models/mn5_components.py; the table is in docs/big-models.md):
- One SESSION per engine, not one request: load -> a cold request -> a multiturn-warm turn (prime the history, then
  the warm turn: prefix reuse) -> the cold request again with a warm cache (carry-over between requests). Fresh
  process each, engines alternated by round, medians of >= 2 rounds, identical requests (same ids).
- Ours: wrap the driver's own functions with timers (template render, prefill, forward, snapshot / restore / reset,
  cache begin / finish / prefetch, every graph call, reader-thread jobs by kind), and subtract the prefill share from
  the decode timers (prefill calls the same functions). Reference: stamps in its worker around render, prefix reuse,
  prefill, each decode call, sampling, detokenize.
- Async engines: llama_decode returns before the GPU is done; time llama_synchronize separately, or the GPU wait shows
  up as "sampling" (8 ms / token on MN5).
- GPU busy / idle per token from a Metal System Trace of each engine (busy ms / tokens in the trace span).
- Columns: ours, reference, winner, by how much, why, share of TTFT / TPOT (what a fix could gain). The user picks
  which losers to fix; a fix is accepted only if no other component or scenario gets worse (user, 2026-12-21).
- Measure the background work too: thread time by job kind found MN5's host-level copies taking ~20 % of the SSD
  reader threads, which no per-request stamp showed.

### Correctness end to end (S5, 2026-12-08; research-asr-e2e/s5-tests.md)

- Compare generated ids, not only text: equal, or the first difference at a reference near-tie (top-1 - top-2 logit
  < 0.05), continuation free after it (a stricter form of vLLM's `check_logprobs_close` first-divergence rule). The
  reference must record its margins per step (models/qwen3_asr/pipeline_reference.py).
- Text gates on top: corpus WER (total errors / total reference words, Whisper's EnglishTextNormalizer) vs the
  reference, judged against a bf16 run of the reference (the legitimate-noise yardstick), and vs the original text
  (TTS texts, LibriSpeech transcripts) no worse than the reference.
- Inputs: TTS texts (known text), real speech of every scenario length, edge clips (padding, window boundaries,
  silence / noise / tone: no runaway output), and the request variants the product sends (context, detected language).
- Every device runs the whole shipped pipeline; a gate that was never seen failing is not a gate: inject one fault per
  gate (`compare.py --inject`) and keep a test of the checks themselves on a synthetic run.
- Equivalent paths must give the same ids: encoder cache hit / off, KV prefix reuse, a forced split vs each segment
  alone, pipelined vs synchronous decode.

### Benchmark: scenarios and metrics for audio input

Tools and docs (start at "Profiling and optimization: tools and docs to use FIRST" at the top of this doc): E2E `bench/e2e/run.py` + `bench/e2e/scenarios/`, live `bench/e2e/live.py`, the shape list
`bench/e2e/asr_shapes.py` -> `perf/qwen3-asr-shapes.json`, components `bench/components/asr_frontend.py`, model
bench `bench/models/bench_qwen3asr.py` (+ `_iphone`, `_baselines`), scorecard `docs/impl-notes/qwen3-asr-mac-l1-scorecard.md`.


- Inputs: real audio stored in the repo (open licenses: LibriSpeech test-clean CC BY 4.0, Common Voice / VoxPopuli CC0,
  FLEURS / AMI CC BY 4.0, Earnings-21/22 CC BY-SA for long form; avoid TED-LIUM / CORAAL: non-commercial). Lengths
  bucketed for what they stress: 2-10 s (dictation), 30 s, 2 min, 5-10 min, 20 min (file
  transcription, ranked on RTFx); plus context variants (~100 and ~1000 tokens) and a detected-language variant.
- Output length is not fixed: natural EOS with a generous cap identical for every engine (Qwen3-ASR's reference rule:
  128 + 8 tokens per second), output ids compared with the reference (near-tie rule).
- Ranked metrics: TTFT (PCM in memory -> first text out: features + encoder + prefill + first token) and TPOT, the
  guide's two, nothing else (user, 2026-12-09). Single stream with identical output ids makes E2E latency exactly
  TTFT + TPOT x (n - 1): a "Final" chart added on an agent's initiative only repeated them and was removed. Keep in the
  raw records / tooltips: stage sub-times, RTFx, n_out, WER gate, peak memory. File decoding / resampling is reported
  once, separately (not in TTFT).
- Prune the reference set from the recorded cells: keep every engine that is the best reference on at least one
  cell nobody else covers as well (capability holes matter: an engine that cannot run long clips or a context
  scenario leaves those cells to weaker ones), drop engines that are never best or only tie. Qwen3-ASR Mac
  (2026-12-09, user-approved): 7 -> 5 (transformers kept as the correctness oracle only, CrispASR dropped).
- **Never add a metric, chart or benchmark set the user did not ask for** (user, 2026-12-09). Propose it in one line
  and wait; until then it lives in raw files, profiling scripts or docs, never on the results page.
- Live-like pattern on the ranked page: a growing take (`dictation-growing`: prefixes of one dictation re-sent as cold
  requests, each with its own reference; median step TTFT / TPOT). Live streaming itself (1x pacing, update latency)
  is a separate profiling script, not a results card.
- Live profiling script only (not ranked): per-update latency (chunk in -> text out, p50 / p90), finalization latency (end of audio -> final text),
  real-time margin (every update shorter than the chunk), first-partial latency, flicker (normalized erasure: suffix
  deleted per revision / final tokens; UPWR), streaming WER vs offline. Push audio at 1x for latency, as fast as
  possible for throughput.
- **Back-to-back cold requests drift on Apple GPUs** (lokinfer S7, 2026-12-09): a growing-take scenario sends 9
  requests in a burst; later requests got +30..70 % TTFT because a hot prefill (~38 W) plus the firmware's ~300 ms
  power filter lowers the clock for what follows. It is real (it shows on a quiet machine), so it belongs in the
  number, but anything else on the machine amplifies it: a video call (zoom.us ~47 % CPU + WindowServer) inflated our
  rows by ~50 %. Before a recorded run check `ps` for calls / browsers playing video; after it, compare the run's
  window with the user's activity only from facts (process list), never by guessing.
- **Sustained-load power cap (Apple GPU, measured on an M2 Max laptop, 2026-12-09)**: after ~3 s of near-100 % GPU
  activity at ~25 W, the firmware caps GPU power (~19 W, ~1065 MHz avg) and work runs ~2x slower (more than the clock
  ratio: memory / fabric slow too) until the GPU idles ~1 s. A faster but hungrier engine hits it in a long benchmark
  sequence while a slower, cooler one (13.6 W) never does, and the ranking flips. Diagnose with a burst of identical
  cold requests in one process, printing per-request stage times, vs the same with 1 s pauses; run it under
  powermetrics. The fix is energy per request (J), not speed; never insert pauses into the benchmark protocol.
- A noisy cell ('?' = spread > 10 % of the value) with a clear lead (gap larger than both spreads, our slowest round
  faster than the reference's fastest round) does not need a re-run; a re-run will not fix drift-driven spread. When a
  record overlapped noise, re-record only the closest competitor pair; engines that lose by > 2x cannot change rank.

### Real time (streaming input)

- Families: (1) re-decode everything and wait for agreement (whisper_streaming LocalAgreement, Qwen3-ASR's official
  mode), (2) emit without revision (cache-aware streaming encoders: NeMo, Kyutai, Voxtral Realtime, R2T2), (3) draft
  and verify (DEVL: the previous hypothesis checked in one pass; lossless; deferred by the user 2026-12-08).
- Qwen3-ASR official (`qwen_asr` `streaming_transcribe`, vLLM only): every 2 s chunk re-feeds all audio; prefix =
  previous text minus its last 5 tokens (an extra token dropped while the cut splits a UTF-8 character), none for the
  first 2 chunks; greedy, max 32 new tokens; the last update is the final text. Streaming WER 3.33 vs 2.69 offline
  (report); it collapses below ~1 s chunks.
- Verified in the qwen-asr 0.0.6 source (S1, 2026-12-08): the prefix is the previous *raw* output (with the
  `language X<asr_text>` tag when the language is detected) re-encoded and decoded with special tokens kept; the
  per-chunk rollback grows k while the cut leaves U+FFFD; `finish` keeps >= 1 token and has no UTF-8 loop, and runs
  only when a tail shorter than one chunk is left (audio of exactly N chunks: the last per-chunk update is final);
  the library's streaming cap is vLLM `max_tokens` 4096 (the browser demo: 32, 1 s chunks, 4 unfixed chunks). The
  result depends only on the audio and the chunk size, never on how pushes are cut. A transformers port of the loop
  (lokinfer `models/qwen3_asr/pipeline_reference.py`) is the reference where vLLM does not run (Apple GPUs).
- Make the reference algorithm incremental without changing its output: incremental mel + lazy clamp, encoder window
  cache, KV reuse of prompt head + finished windows' audio tokens (prefix cache by token LCP), prefill only the tail
  (current window + suffix + fixed prefix text), decode only the new tokens. Every update must still equal the
  reference's update (tested trace by trace).
- API shape that apps already know (Apple SpeechAnalyzer): push audio, receive `final` (append) and `volatile`
  (replace the tail) results, `finish()` returns the final text, `cancel()`.
- VAD / endpointing (Silero-class, ~2 MB, 32 ms windows, < 1 ms on a CPU thread; 300-800 ms silence to end a turn)
  matters for hands-free apps; push-to-talk apps can skip it.

### Testing with a real microphone, system speech APIs and apps (any audio / speech-to-text model)

The rule first (user, 2026-12-09, after an agent lost hours waiting): **the agent tests audio input on its own and
never stops for the user's permission or feedback.** Using the microphone, playing sound through the speakers,
running system speech recognizers (Apple SpeechAnalyzer / SFSpeechRecognizer, Windows / Android equivalents) and
accepting the OS permission prompts they raise are all allowed without asking. A "user test" of an app is never
a gate: record it as pending in the todo, start the next item at once, and never leave a phase idle on it. When a
step does need the user's own hands (a hotkey press under an OS privacy block, a physical device in their pocket),
say so in one line and continue with everything else.

A ladder of strategies, cheapest and most deterministic first. Each rung catches bugs the rung below cannot.

1. **Replay files at 1x through the streaming API** (no hardware). Push a stored clip in fixed blocks (100 ms) on
   a real-time clock, record every update, and compare each update with the reference streaming algorithm run
   offline on the same audio (trace by trace). It is deterministic and runs in CI on every device, so it is the
   regression gate and the live benchmark (lokinfer: `bench/e2e/run.py` live scenarios, S1 traces). Also push as
   fast as possible for throughput, and with jittered block sizes: the result must not depend on how pushes are cut.
2. **Synthesize the speech you need.** A local TTS (Kokoro, the platform's `say`) produces dictation-style
   paragraphs in the app's own voice with a known transcript. That gives a WER gate without licensing questions.
   Keep the generated file in the repo, so every engine and run uses the same bytes.
3. **Speaker -> microphone loopback** (real capture path, no person needed). Play the clip with the system player
   (`afplay` on macOS) while the CLI captures from the default input, then score the transcript against the known
   text and time the final result from the end of playback. This is the only rung that exercises the real
   capture stack: device sample rate (44.1 / 48 kHz -> resampler), buffer sizes, route changes. Starting playback
   itself is a route / configuration change: in lokinfer it stopped AVAudioEngine after 2.3 s
   (AVAudioEngineConfigurationChangeNotification), which only this rung found. The fix (re-install the tap and
   restart on that notification) is now in `tools/mic_capture.mm`.
4. **System recognizers as live baselines.** Drive the OS recognizer from a small CLI (lokinfer:
   `<baselines>/speechanalyzer-live` + `bench/e2e/speechanalyzer_live.py`) with the same 1x pushes. Report first
   result, finalization latency and WER as information only: it is a different model, so it is never ranked. The
   first run may download speech assets and raise a Speech Recognition prompt. Accept it and keep going; do not
   wait for the user to "OK" it.
5. **The app itself, headless.** Give the app a self-test entry point (`--self-test-file <wav>`) that runs its
   real pipeline (recorder -> engine -> text insertion) from a file and prints the stop -> text latency. It covers
   the app's code without a person or a GUI driver.
6. **The app with a person** (last, and never blocking). Global hotkeys and synthetic keystrokes need an
   Accessibility grant (macOS TCC refuses them otherwise, error 1002). Ask for that grant once, or leave the one
   real take to the user, and keep working meanwhile.

Practical points that cost hours when missed:

- CLI microphone access on macOS goes to the *responsible process* (the terminal / IDE). Embed an Info.plist
  with `NSMicrophoneUsageDescription` in the binary (`-sectcreate __TEXT __info_plist`), or the capture silently
  returns zeros instead of prompting.
- Always log the captured duration and peak level next to the transcript. "Empty transcript" is usually "no
  audio" (permission, wrong device, an engine stopped by a route change), not a model bug.
- Score loopback runs with WER, not exact ids: the room, speaker and mic change the audio, so ids against a
  golden only apply to rungs 1, 2 and 5.
- Keep live / mic measurements in their own script and output file, separate from the ranked TTFT / TPOT results
  page (user decision, 2026-12-09). The page ranks engines on identical requests. Live runs depend on pacing and
  hardware and are profiling tools: lokinfer `bench/e2e/live.py` (see bench/e2e/README.md).
- Quiet machine for any timed rung; loopback runs play sound, so don't run them while another job is timed.

### Pitfalls (symptom -> cause)

- Ids differ from a baseline from the first token -> different prompt mode (forced vs detected language) or the
  context dropped by the engine (mlx-audio ignores `--context`).
- Ids differ mid-transcript on one engine only -> different encoder attention (full vs windowed) or a resampler
  difference on non-16 kHz input.
- Streaming output drifts from the reference after a loud word -> the global max clamp moved and cached features /
  windows were not invalidated.
- A reference run on a Mac transcribes with or without the encoder windows depending on the stack: transformers'
  native Qwen3-ASR splits attention by window on every path (sdpa / eager / flash), qwen-asr's bundled model only on
  flash attention (issue #213): use the transformers model as the reference on Apple machines.
- Long audio hangs in a baseline -> its default chunking (mlx-audio-swift 1200 s: issue #249; use 60 s).
- "tok/s" from a baseline is total-time based (mlx-audio), not a decode rate: time it with our own stamps.
- Streaming features differ from batch only in the last few frames -> a frame was cached before its window (or the
  min-length pad) was complete. Differ by 1 ulp at random rows, on one device only -> the BLAS or the resampler
  reduction order depends on the call's shape (iPhone Accelerate sgemm: yes; M2 Max: no).
- A decoded mp3 is shifted by about a thousand samples vs ffmpeg -> the LAME gapless tag was ignored. m4a differs everywhere
  between decoders -> the file was encoded with ffmpeg's default PNS.
- An iOS harness app dies at launch with signal 9 and no crash report after adding a weights hash -> Swift `Data`
  chunks read in a loop are autoreleased only at the end of the loop: 4 GB of weights stay live and jetsam kills the
  app. Wrap each read in `autoreleasepool { }` (16 MB chunks: flat memory, ~2 s for 4 GB on an iPhone).
- A phone record stalls for an hour with the app idle -> the launcher fell back to a plain launch (no plan arguments)
  after repeated CoreDeviceError 10002 console launches and then waited for results. Fail loudly instead: stop the
  bundle's process and raise, so the retry logic or a human sees it at once.
- A macOS dictation / helper app transcribes but never pastes after the user granted Accessibility -> the running
  process keeps its old event-posting state (`CGPreflightPostEventAccess` false until relaunch): relaunch the app
  after the grant, and log the paste outcome per take (posted to <app> / clipboard only) so it is visible at once.
- A baseline row is silently missing the weights-identity check -> the harness app never sent its hash; make the bench
  reject a baseline without a hash rather than skip the assertion.
- CTC encoder (wav2vec2-base) log-probs differ from the reference on quiet clips -> the waveform was
  normalized twice (once by the caller, once by the feature extractor) or with the biased variance; normalize exactly
  once per waveform with the population variance (`(x - mean) / sqrt(var + 1e-7)`).
- Positional conv output off by a few percent with f16 weights -> the weight-norm was folded into a rounded f16 weight.
  Keep `v` (f16-exact in the checkpoint) and apply the per-tap scale `g[k] / ||v[:, :, k]||` in f32 inside the kernel.
- A "lossless" f16 weight store changes the logits -> check every tensor round-trips through f16 bit-exactly before
  choosing it (wav2vec2-base-960h: all do; a fine-tuned copy may not).
- A frame count off by one vs the reference -> the conv stack length formula was applied on padded input; use
  `floor((L - k) / s) + 1` per layer on the valid samples only (1 s -> 49 frames, 30 s -> 1499).
- A small kernel runs at a few percent of its speed of light for no visible reason -> a thread-local array indexed
  with a runtime bound (`w[k]`, `k < p.k`) compiles to a select chain per access; read the instruction histogram of the
  disassembly (`prof-lokinfer metal regs` prints its path) and give the kernel compile-time sizes per real shape
  (wav2vec2 conv0 statistics: 2.6 -> 0.76 ms of a 53 ms forward pass).
- An attention kernel loses at long T although its tile math matches the reference's -> integer address arithmetic
  per key tile (integer adds share the FP32 pipes): hoist base pointers with constant offsets and peel the tail tile
  so the main loop has no bounds checks (`prof-lokinfer metal regs` / `lines` show the iadd count).
- Race ratios swing 10-15 % between two runs of the same code -> thermal pressure (`notifyutil -g
  com.apple.system.thermalpressurelevel` > 0); GPU time can triple. Only record at level 0.

## Overall planning / implementation process

### Principles

**What "explode the references" means (user, revised 2026-12-01)** - (1) lead the fastest references on all three levels independently: kernels, forward pass, E2E pipeline (the leads compound into a faster E2E); (2) have tried really hard to beat ourselves, not only the references, and be close to the hardware ceilings (measured: bandwidth floor for decode, compute peak for prefill). A tie is acceptable only at a proven ceiling (see below).
Earlier wording (2026-11-30, superseded by the above): **What "explode the references" means (user, 2026-11-30)** - a port beats the fastest reference frameworks at all three levels, each by its own margin, so the wins compound into a much larger overall lead:
1. kernel level: every kernel beats the references' kernels at every shape the scenarios use (prefill rows, KV lengths, decode), measured sustained (under the device's power cap), not only on a cool first run;
2. forward-pass level: the whole forward pass (prefill chunk, decode step) beats the references' forward pass at every shape of the scenarios;
3. E2E pipeline level: the recorded E2E scenarios beat the references' pipelines on every scenario (TTFT and TPOT).
Winning (3) alone is possible without (1) and (2), but is not the goal: a win on each level is required. A tie at any level is not done; the recorded result pages decide.
**Work the levels in order (user, 2026-12-01: "kernels first to finish, then forward pass, then E2E; do things in order to go faster"):** finish the kernel scorecard (every kernel ahead at every scenario shape), then the forward-pass scorecard, then the E2E scorecard. E2E sessions are long and noisy; a kernel or forward-pass loss shows up there anyway and is far cheaper to find and fix at its own level. Re-record E2E only once levels 1 and 2 are won.
**A tie is acceptable only at a proven hardware ceiling (user, 2026-12-01):** when a kernel is bound by a hardware limit that the references hit too (e.g. Llama 8B decode gate|up / down GEMVs: every engine streams f16 weights at ~338 GB/s vs a ~357 GB/s pure-read ceiling on the M2 Max), a tie at that level is accepted, but only when it is proven: the limit measured directly (a pure read / pure FMA kernel), the references measured at the same limit, and the best attempts (several structurally different kernels, fusions) giving no improvement beyond ~1 % (which could be noise). Otherwise a tie is not done.


**Done means the recorded results meet the goal on every card.** A phase or perf item is complete only when the recorded result pages (perf/e2e.html, perf/results.html) show the goal met on every cell (for a "beat the references" goal: lokinfer #1 on every scenario / case, by a clear margin). Before marking anything done, open the page, quote its #1 counts and compare them with the goal. Side measurements, roofline or "hardware limit" arguments and "no levers left" never substitute; if blocked, say so and ask. (2026-11-30: the Llama 3 E2E phase was closed while perf/e2e.html showed the Mac card at 2 / 6, and had to be reopened.)


1. **Vertical slice first.** One model, one device (Mac GPU), greedy, `lokinfer-decode` printing the same text as the
   reference. Every later feature is added to a pipeline that already works end to end and is tested.
2. **Reference artifacts before lokinfer code.** The goldens (tokenizer, template, greedy ids, teacher-forced top-K)
   exist before the first lokinfer line, as in the forward-pass port. So do the baseline adapters, reproducing the
   reference output.
3. **Correct, then easy wins, then (only when asked) beat everything** (the guide's three steps). Step 2 is time-boxed.
   Step 3 only starts on the user's request, and then does not stop at #1 (benchmarking: "beating yourself").
4. **One lever at a time, with a measurement after each.** Keep the lever order fixed, the same workload and the same
   devices, and re-measure the E2E metrics after every addition. Never add percentages from separate experiments: the
   composition is unknown until A+B is measured.
5. **Online research before every item** (CLAUDE.md rule). Each todo item carries a specific `Search online first:`
   line.
6. **Reuse before writing.** Several pieces already exist and become the text layer, not new code:
   - the byte-level BPE tokenizer (`src/speech/tokenizer*`, Tokenizer section: promote it to `src/text/`);
   - the f16 / q8 / q4 forward passes and their goldens (`models/llama3/`);
   - the remote protocol (RUN2 blobs, `GREEDY_TOK`);
   - the phone deploy path.

### Choosing the first family

Recommendation, to confirm in E0: **Llama 3** first.
- Its forward pass is ported on both devices (1B / 3B on the phone, 8B on the Mac) and its goldens exist.
- Its template is simple (pinned `date_string`).

Then a **Qwen3-family** model as the second family. It exercises what Llama 3 does not:
- thinking on / off;
- a history-rewriting template (the LCP rule);
- a byte-level BPE whose regex lokinfer already implements.

Each family goes through the same phases. The second one mostly adds template / tokenizer cases and re-runs the gates.

### Phased plan template

Ids are examples (`E` for the E2E port of a family). Each item goes through implementation-instructions.txt's 7 steps.

| phase | items | exit criteria (all required) |
|---|---|---|
| E0 plan | Read the guide + this doc + how-to-port-model-details. One online pass per section. todo.md section + perf/todo.json. Plan doc `docs/impl-notes/<family>-e2e-plan.md`: architecture, file-by-file plan, decisions, status table, one sub-item per baseline x device. Wall-time estimate per phase. | the plan is verified against the code (step 3); the todo lists are in sync (curl of the served todo.json) |
| E1 reference artifacts | Pin revisions. `models/<family>/pipeline_reference.py` (HF tokenizer + template + greedy `generate`, no lokinfer import). Goldens in the formats above: tokenizer JSON + fuzz blob, template JSON, greedy text JSON next to the existing `.npz`, teacher-forced `tf_*.npz` incl. torch f16's statistics. Manifest. | the reference reproduces HF `generate` token for token on every case; every golden verifies its manifest; the torch-f16-vs-truth KL / same-top numbers are recorded (they become the gate) |
| E2 vertical slice (Mac GPU) | The text-layer tokenizer (encode / decode), the template engine (Jinja subset), a pipeline object owning the KV cache, greedy sampler, synchronous loop, incremental detokenizer, EOS stop set, `lokinfer-decode --prompt --max-output-tokens --dump-stats`. | default tier green; O1 (default case) passes; the decoded text equals HF's |
| E3 correctness breadth | Full sampler set + chi-square. Stop strings. Interrupt + rollback. Multi-turn with KV reuse (LCP). `lokinfer-chat` (Ctrl+C once / twice). O2 equivalent paths, O3 self-consistency, O5 teacher-forced gate. Break-it-on-purpose records. | slow tier green on the Mac; every gate has a recorded injected-fault failure; O5 within the gates |
| E4 iPhone on-device pipeline | The `LOAD_PIPELINE` / `GENERATE` / `CANCEL` / `RESULT` commands (benchmarking section). C++ text suite on the phone. O1 / O3 / O5 computed on the device. Mac vs iPhone (O2 + O4). | the same tests green on the phone; the default tier stays under its time; no weights held twice (memory check) |
| E5 configuration | Pipeline config entries with per-model / per-device defaults, quality tags, conflicts (E2E Pipeline Configurable section), settable from Python, C++, files and CLI. | config tests green; defaults documented; the bench mode rejects lossy knobs |
| E6 benchmarking | Scenarios with prompts stored in the repo. lokinfer adapter. Baseline adapters per engine x device: llama.cpp, MLX / MLX Swift, **Core AI**, plus BaseRT / ExecuTorch only if eligible and top-4. Each verifies ids + golden output before timing. Component benches (tokenizer, sampler, detokenizer) vs the libraries. | E2E dashboard page with every supported section filled; the wall-time estimate of a full sweep is recorded |
| E7 easy wins | Profile components then E2E. One lever per item (one-step-ahead loop, in-graph greedy, top-k copy-back, chunk size, KV preallocation, keep-alive across pauses). Each is A/B measured and its correctness gate (O2 class / O5) rerun. | each lever recorded with before / after and its gate result; time-box respected |
| E8 (only when asked) beat the references | E2E profiles, per-component races, the floors (TPOT bandwidth floor, TTFT compute floor). Repeat until lokinfer leads every metric on every case by a clear margin (ties are NOT enough: the goal is to explode the references), then keep improving on itself. | every dashboard case #1 or tied; the "best so far" ladder recorded |
| E9 release + doc sweep | `--run-long` on both devices (<= 30 min each). This doc, docs/models/, correctness-testing.md (a pipeline section), benchmarking.md, the plan doc closed, diaries, how-to-port-model-details.md if the forward pass changed. | step 7 of implementation-instructions; all three tiers green |

Notes per phase:
- **E1:** pick the smallest model of the family for the default tier. For a reasoning model, record goldens with
  thinking on and off. Run the reference generation one model in memory at a time (big-models.md).
- **E2:** library vs reimplementation of the tokenizer is decided here (guide: reimplement the famous ones). Keep a
  `--tokenizer=hf` debug switch in the Python path to bisect tokenizer bugs against HF.
- **E3:** the tiny model (tests section) is built here. Most E3 tests run on it, so the slow tier stays short.
- **E4:** follows big-models.md and the phone rules: one model in memory, never hold the weights twice, KV capacity
  bounds. If the phone is unavailable, note it in one line, keep doing Mac work and retry periodically. Never stall the
  plan on it.
- **E6 before E7:** no optimization without a baseline row. The component benches come first (the guide's profiling
  advice: small parts before E2E).
- **E7 ladder bookkeeping:** a table in the plan doc, one row per rung:
  - lever, baseline row id, scenario, device;
  - protocol: paired, alternated, n rounds;
  - TTFT / TPOT before -> after;
  - correctness gate result;
  - artifact (raw JSON).

  Run paired A/B in one process, arms alternated every round, >= 3 rounds. If (max ratio - min ratio) / median ratio
  > 10 %, the result is unresolved: rerun, do not average it away.

### Keep this doc and the optimization diaries alive (the user's rule, 2026-11-29)

The first ports (Llama 3.1 8B f16 Mac GPU, Llama 3.2 1B f16 iPhone GPU) are also the test of this doc. Every port
leaves the doc better than it found it.

**This doc, during the port (not at the end):**
- Each time something new / useful is learned (a fact verified or refuted, an advice, a trick, an idea worth trying, a
  pitfall hit, a measurement that changes a recommendation), edit the matching section in the same work session. A
  wrong claim is corrected in place (with the evidence), not left with a footnote.
- UNVERIFIED leads that got checked lose the tag or are removed. New ideas not yet tried go in as ideas, marked as such.
- Numbers come with device, model, scenario and date. Keep it vendor-neutral; cite public sources.
- A section with nothing new after a phase is fine; a phase with nothing new in any section is suspicious: re-read.

**Optimization diaries (docs/optimization-diaries/, format in its README), for the pipeline too:**
- One diary per model x dtype x device for the E2E pipeline: `<model>-e2e-<dtype>-<device>.md` (e.g.
  `llama3-8b-e2e-f16-mac-gpu.md`). It holds whole-pipeline experiments: loop pipelining, in-graph sampling, KV
  policy, chunk sizes, warm-up, scenario A/Bs, ladder rungs.
- One diary per pipeline component, shared across models: `pipeline-<component>.md` (`pipeline-tokenizer.md`,
  `pipeline-sampler.md`, `pipeline-kv-cache.md`, `pipeline-generation-loop.md`, `pipeline-detokenizer.md`).
- Forward-pass changes made for E2E reasons still go in the existing model / kernel diaries, with a pointer from the
  E2E diary.
- An entry after every experiment that reached a decision, wins and failures alike (numbers, method, decision,
  "retry only if ..."). Read the subject's diaries before starting any optimization step.

**Also kept current during the port:** docs/todo.md + perf/todo.json (same turn), the worklog with wall times,
docs/time-accounting.md, the plan doc's ladder table, and model-inference-optimization-guide-details.txt when a perf step
finishes.

### Time and wall-clock discipline

- Estimate each phase's wall time in E0 and each long job (reference generation, a sweep, `--run-long`) before
  launching it. Shrink anything over ~20-30 min. Check running jobs at least every 5 minutes. Keep working on unblocked
  items meanwhile (project rule).
- Log every step with its wall time in the worklog. docs/time-accounting.md holds the reference durations (Mac vs
  iPhone) that the next family's estimates come from.

### How it maps to implementation-instructions.txt

**The cycle runs per feature / sub-part, never once for the whole plan** (user, 2026-12-08, said twice: "it's
something you do for every feature / subpart of the big plan you implement ... please don't forget that"). Writing
the plan is planning; each item and sub-item of the plan (e.g. "incremental mel", "encoder window cache", "the
CLI") then gets its own full cycle below, reported per item ("S2 step 3: verified against the code").

**Online research at every step of the cycle, during implementation too** (user, 2026-12-08: "at every step of the
way ... also during implem at each step"): the upfront research pass of the plan does not cover the build steps.
Step 1 of every item is a fresh targeted search (source code, issues, papers) for that item, and a new sub-problem
met mid-implementation gets its own search before more local trial and error. Every plan step names what to read.

The 7 steps:
1. read the guide section + sources;
2. a plan with file-by-file detail and the todo items;
3. verify the plan against the code;
4. implement, with the tests of the tier the item belongs to;
5. re-read;
6. run the new tests + the impacted ones (tier rules: default always, slow at milestones, long before a tag);
7. doc sweep and tick.

Perf items (E7 / E8) add:
- online research first;
- an optimization diary entry per experiment (wins and failures), in the E2E or component diary (section above);
- docs/model-inference-optimization-guide-details.txt when a step finishes.

### What goes into the todo files

- **`docs/todo.md`:** a section per E2E port, with items `E0`..`E9` and sub-items (per component, per baseline x
  device, per scenario). Each item has:
  - an indented `- Search online first:` line naming exact sources (e.g. "llama.cpp tests/test-tokenizer-random.py,
    mlx-lm tokenizer_utils.py BPEStreamingDetokenizer, vLLM tests/tokenizers_/test_detokenize.py");
  - its tolerances / gates once fixed, ETAs, and blockers in one line.

  `[x]` = tested.
- **`perf/todo.json`:** the same items, one line each (<= ~40 characters), with statuses, `eta_hours` and `research`.
  Progress is recounted from todo.md's current-phase checkboxes. Update it in the same turn as todo.md and verify with
  `curl -s http://127.0.0.1:8766/todo.json`.
- **Plan doc:** the pipeline architecture, decisions with reasons (reimplement vs library, sampler order, KV policy,
  gate values), the ladder table, per-device status.

### Pitfalls

- Optimizing before the E2E greedy test exists, or before the baselines are on the dashboard.
- Measuring TTFT with an engine's own tool (different start / stop points) and calling it a comparison.
- Leaving Core AI out of the baselines because no adapter exists yet. It is the expected-strongest Apple baseline.
- Testing warm multi-turn only on templates that keep the history intact.
- Letting a near-tie flip end a comparison (teacher-force instead).
- A gate pre-registered after seeing the numbers, or one that was never shown to fail.
- A benchmark workload that never hits the optimized path (unaligned lengths, chunk boundaries, the warm scenario). A
  path without a benchmark case is not protected.
- Quoting a warm-cache number as cold.
- Letting `--run-long` creep past 30 min on a device: shrink the corpora, never skip a gate.
- Re-scoring only the model you are working on after a shared-kernel change. Removing or replacing a kernel family
  (e.g. 2026-12-07, after the vendored-kernel removal) touches every model that uses it: re-race each variant (f16,
  8-bit, 4-bit) against the references with the same fair protocol, and pick the faster reference PER CELL -- for the
  8B 8-bit model llama.cpp is stronger at short / mid prefill, MLX at long-context decode.
- Deciding a ~1 % decode gap from one run per engine, either way. Re-measure with alternating rounds in separate
  processes (order flipped each round, cooled before each engine), time the step that matches the reference's loop
  (token in -> token out), and record the medians (2026-12-07: a single 4-bit run read -1 %, the rounds +1-4 %).
- Fixed iteration counts in a device race tool. Small counts never clock the GPU up (iPhone 2026-12-07: 20 + 4 calls
  made a 0.58 ms attention read 1.27 ms, half the "losses" of the day). Probe, then warm up >= 1 s and time >= max(30
  runs, 2 s) -- and cool the phone to nominal before EACH case, or the long loops throttle it (thermal serious).
- Grep-filtered pipes in tracked background jobs: `grep` without --line-buffered holds the output until the job
  ends, so a live log / stall alarm sees nothing. Always --line-buffered (and PYTHONUNBUFFERED=1).

### Sources

lokinfer docs/how-to-port-transformer-model.txt, how-to-port-model.txt / -details.md, implementation-instructions.txt,
correctness-testing.md, benchmarking.md, baselines.md, big-models.md, time-accounting.md. Book 1 ch. 24-25 (the
optimization ladder; the measurement checklist: "can this gate actually fail?", control metrics, never sum measurements
across sessions). The vLLM / MLX / llama.cpp benchmark protocols cited above. General production practice for
cumulative measurement: fixed lever order, a measurement after each addition, paired alternated A/B rounds with a spread
rule.

**Level 2 at E2E shapes = llama-bench's depth mode (2026-12-19, Gemma 4 26B G26X.6).** A prefill chunk is "T@P": T new
tokens over P cached ones (`llama-bench -p T -d P`); MLX and ours fill the cache to P untimed and restore it to P after
every timed call. Single runs of one engine move by tens of percent with the previous case's GPU clock state (26B
prefill 128@0: 167 / 213 / 286 ms in three runs), so every doubtful cell goes through balanced rounds
(bench/l2/qwen38_fwd.py --model ..., ours / REF / REF / ours) with LOKINFER_BENCH_WARM_S=6 before it counts.
**Match the time under load, not only the warm-up flag (2026-12-19).** The M2 Max GPU keeps its fast state for ~4-6 s of
sustained work, then every engine slows ~20 % (Metal System Trace of each engine's own benchmark process, 26B prefill
128@0, GPU busy per call: llama.cpp 167 ms for 36 reps then 195-203; ours 146 for 30 calls then 175-183). Our timeit
and MLX's waited 6 s before timing; llama-bench -r 5 timed its first second: a 1.063 "loser" that was really 0.87
(fast vs fast) / 0.89 (sustained vs sustained). Every engine's runner must apply the same rule (bench_gemma4_baselines:
llama-bench reps sized so samples count only after W s of back-to-back reps). When a forward pass loses while every
kernel of it wins at L1, trace per-call GPU time of both processes before touching a kernel.

**Chain length for tiny decode kernels (2026-12-20).** A 12-40 us call chained 16 times is ~0.5 ms of GPU work: the
clock never ramps, and the same arm read 19.7 then 26.3 us in one recording (decode attention, Gemma 4 26B); split-key
"wins" at CHAIN 16 were noise. CHAIN 96 (~1-4 ms per sample) gave cells within ~1 %. Size CHAIN so one sample is
>= ~1 ms of GPU time. Also: an in-forward per-kernel profile (LOKINFER_PROFILE) inflates tiny kernels (8-10 us for
a one-row norm), so take per-op costs of small kernels from long-chain L1 cells, not from the profile table.
