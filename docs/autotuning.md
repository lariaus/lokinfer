# Autotuning [built 2026-11-11]

> **Before any kernel work, read [how-to-optimize-kernels.txt](how-to-optimize-kernels.txt)** (the user's kernel optimization checklist).

> Profiling tools: `tools/prof-lokinfer` (Rust) is the profiler; `tools/prof-lokinfer-legacy` is the Python tool it replaced (the same commands and run format, kept as the reference of the parity tests); see [docs/profiling.md](profiling.md) "Two profilers".

Kernels expose their choices as **runtime settings** (docs/runtime.md "Runtime options": tiles, split sizes, kernel
paths, thresholds). The autotuner measures those settings on real workloads and writes the winners back as per-model,
per-device tuned settings (`models/<model>/runtime_options.json`), which the benches, the profiler and the model
builders load. Package: `python/lokinfer/tune/`; CLI: `prof-lokinfer autotune`; results log:
`perf/tuning/<device>.jsonl`.

## Choosing the mode (read this first)

Autotuning can take minutes or hours. It is sometimes the right call and sometimes not; a thorough search on every
question would turn days of work into months. Before tuning, decide what the question is worth and pick the mode and
the budget accordingly, and say the budget out loud:

1. **Explicit set** (`--strategy explicit`, the common case): you already know which candidates matter: the 2–5
   configs that a design decision, a profile or a kernel change points at. Write them down and run them **once,
   together**, instead of "try this param, then that param, then that one" in separate runs. One explicit run with
   alternating measurement is faster and more reliable than a chain of A/Bs, and it records every candidate.
   Typical budget: 1–5 min.
2. **Local refinement** (`--strategy local` or a small `--strategy grid`): a few params already have good values and
   you want to know whether nearby values are better (tiles one step up / down, a threshold +- one bucket). The local
   strategy moves one param one step at a time while it helps; a limited grid covers 2–3 params with 2–3 values
   each. Typical budget: 5–20 min.
3. **Thorough search** (`--strategy random` with a polish, or a full `grid`): new hardware, a new kernel family, a
   default that will ship to every user, or a top kernel where a few % matter. Hours are acceptable here, but run it
   in the background (CLAUDE.md long-job rules: estimate, watch every 5 min, keep working on other things).
4. **Per-shape sweep** (`--sweep var=v1,...,vn --setting S --choices a,b,c`): when the best choice depends on a shape
   (prompt length, context length, N, K). The same explicit candidate set at every shape value; the winners collapse
   into a **rule** the runtime evaluates per call (below). Pick the shape values from real usage (the dashboard's
   clips, the model's actual T / C), denser where the winner may change.

Rules of thumb: tune the op-level workload when the setting only affects a few ops (fast, precise); confirm on the
whole model (`model:<target>`) before shipping a default; never tune on a busy / hot / on-battery machine (results
are relative, but noise widens the margin and pruning gets conservative); and don't tune what doesn't matter E2E
(the guide's rule: % of the time x the realistic gain).

## Rules: settings that depend on a shape

A setting's value may be a **tune rule** (`include/lokinfer/runtime/tune_rule.h`):

    unpack                                         always "unpack"
    rows<=16:direct; rows<=112:tensor; *:unpack    by the call's row count

Steps are tried in order, the first whose bound holds wins, `*` is the fallback; one variable per rule. Rule-capable
settings so far: `f16.w12_path` (rows), `f16.attn_keys_per_split` (keys) and `f16.attn_flash2` (keys = pos + T). A kernel
parses the rule once (prepare) and picks per call with the value it knows then (`TuneRule::pick`). The first rule
setting is `f16.w12_path` (the w12 GEMM path for M > 1: `direct` steel 12-bit tiles, `tensor` Apple10+ 12-bit
fragments, `shared` Apple10+ shared unpacked B tile, `unpack` + f16 GEMM; a choice that doesn't apply to the shape
falls back to unpack). `lokinfer.tune.synthesize` turns per-shape winners into the fewest steps, keeping the incumbent (the
sweep's first choice) at every shape where nothing beats it by more than 2 %.

## Measurement

- **Runners** (`tune/runners.py`): Mac = in-process, one executable per config (copies of the model sharing its
  weights; `set_options`), host wall time of synchronous calls; iPhone = the remote executor, one loaded model per
  config, on-device times (RUN2), big inputs held as device tensors. Configs **alternate within every round**, so heat
  and background load hit them equally (the lesson of every A/B in phase 2).
- **Successive halving** (`tune/search.py` `measure`): after 2 rounds, configs slower than the best by more than
  max(2 %, 3 x the observed round-to-round noise) are dropped; the remaining rounds go to the contenders. A sweep of
  11 shapes x 4 choices on the iPhone took 2 minutes.
- **Budget** (`fit_budget`): a probe call sizes the plan; calls, then rounds shrink until the unpruned estimate fits
  `--budget-min`; a warning says when fewer configs are needed.

Pitfalls found in the first runs (2026-11-11, fixed in the code; keep them in mind when reading results):
- **Pruned configs rank after survivors.** A config dropped at round 2 keeps a median from early rounds only; if the
  machine slows down later (heat), that early median looks better than the survivors'. Medians over different rounds
  are not comparable.
- **Rules keep the incumbent unless the data is clear.** In a sweep, `choices[0]` is the incumbent (today's
  default); at each shape another choice replaces it only when faster by more than max(2 %, 3 x that shape's measured
  round-to-round noise) (whole-model workloads are noisier than op workloads: an iPhone prefill sweep showed a 3.6 %
  "win" inside +-2 % rounds). Nominal winners inside the noise
  otherwise produce chaotic rules (one iPhone sweep gave `C<=480:1024; C<=1024:512; ...` before this fix).
- **A local walk moves only on a clear win, and its ranking comes from one final run.** Each step's candidates are
  measured together, but steps run minutes apart: a walk that follows nominal winners chases noise (a 2026-11-11 Mac
  decode search moved 7 times on 1-3 % "wins" while the machine drifted ~20 % slower). The walk now moves only when
  a neighbour beats the current config by more than the margin, and ends with one alternating run of the base, the
  final config and the best few; that run is the returned ranking.
- **Confirm a winner before quoting its size.** A sweep's margins are for ranking; re-measure the chosen rule against
  the incumbent with a dedicated alternating A/B (the iPhone split rule: −3.4 % in the sweep, −0.9 % confirmed).

## Measurement on the Mac: GPU time (2026-12-03)

The Mac runner times each call by its command buffers' GPU busy time (cb times) whenever the GPU ran any, else by host
wall time (CPU workloads). Before, host wall time of a GPU op included its input / output copies: the
`llama8b_attn_prefill` workload (then copying 48 MB in and 16 MB out per call) ranked three kernels within 1 % of each
other at +-5-9 % in random order. GPU workloads keep their inputs on the GPU (`lk.from_numpy(..., device="gpu")`) and
return GPU tensors. Validated: sg8_lz / sg8 / sg8_lzpi 14.197 / 14.237 / 14.316 ms = the in-process A/B's order.

**No MLX kernel in any arm (user rule):** the implicit `{}` arm is the current defaults; where a default still routes
to a vendored MLX kernel (Mac steel GEMM / attention, iPhone attn_nax), pass `--base` with our own kernel so the
baseline arm is ours. MLX's own kernels are measured only outside lokinfer (`prof-lokinfer trace ext:...`).

## Workloads

`tune/workloads.py`: `model:<target>` (any `prof-lokinfer` target and `--shape case=...`: the real thing, slow) and
op-level workloads registered with `@workload("name")`, e.g. `qwen3asr_w12_layer` (`--shape rows=T`: one LM layer's
four w12 GEMM ops on the real layer-0 planes; the prefill GEMM path at any prompt length in ~2 ms per call) and
`qwen3asr_attn_prefill` (`--shape t=T --shape pos=P`: the LM's causal GQA prefill attention alone) and
`qwen3asr_w12_op` (`--shape op=qkv|o|gateup|down --shape rows=T`: one w12 op; 2026-11-11: no op prefers the direct
GEMM at 83+ rows, so the path rule stays per row count only). A `--sweep` keeps
the other `--shape` parameters fixed (`--shape pos=0 --sweep t=128,401,...`), and `--base k=v,...` fixes settings
for every candidate of a sweep. Add one
when a question concerns a few ops: it is 10-100x faster to sweep than the whole model.

## Examples

    # explicit: the three candidates a change points at, once
    prof-lokinfer autotune model:qwen3asr_decode -d mac-gpu --shape "case=decode C=480" \
        --config f16.gemv_nk=4x2 --config f16.gemv_nk=8x2 --config f16.gemv_nk=4x4 --budget-min 3
    # local refinement around today's tiles
    prof-lokinfer autotune model:qwen3asr_enc -d mac-gpu --strategy local --base f16.steel_small=32x32x32_2x2 \
        --space f16.steel_small=32x32x16_2x2,32x32x32_2x2,32x64x32_2x2 --space f16.cnn_batch=4,8,16 --budget-min 15
    # per-shape rule, written into the model's tuned settings
    prof-lokinfer autotune qwen3asr_w12_layer -d iphone-gpu --sweep rows=16,33,48,64,90,112,149,256,401,1024,2048 \
        --setting f16.w12_path --choices tensor,direct,shared,unpack --budget-min 15 --apply qwen3_asr

## Results so far

- 2026-11-11, `f16.w12_path`, Qwen3-ASR LM layer (op workload):
  - iPhone: direct <= 16 rows, tensor 33-112 (55-60 % faster than unpack at 33-64), unpack >= 149; the shared-tile
    kernel never wins (+12 to +136 %) -> `rows<=16:direct; rows<=112:tensor; *:unpack` (iphone-gpu tuned settings).
  - Mac: `rows<=24:direct; *:unpack` (the built-in rows<=32 already matches in practice: prompts are >= 50 rows).
- 2026-11-11, `f16.tensor_tile` (iPhone prefill 5..300 s, whole model): the auto rule within noise -> no change.
- 2026-11-11, `f16.attn_keys_per_split` (decode, whole model): Mac 480..15600 keys: auto within ~2 % everywhere (no
  change); iPhone 480..6000: auto up to 4096, 512 keys per split above -> `keys<=4096:0; *:512` (confirmed −0.9 % at
  6000).
- 2026-11-11, decode settings (Mac, whole model): thorough local search over 7 settings, then an explicit confirm at
  C = 480 / 4000: today's defaults win -> no change.
- 2026-11-11, `f16.attn_flash2` (Mac): op sweeps favour 16-key tiles at long context only; whole model within +-1 %
  -> stays off. LM-layer GEMM path / tile at 44..401 rows (Mac, explicit, 7-8 candidates per shape): unpack +
  32x32x32_2x2 wins everywhere -> no change.
- 2026-11-11, `f16.attn_flash2` past 2048 keys (Mac): prefill 1200 s, alternating processes (the dashboard case;
  the model workloads only run one chunk at pos 0), 4 pairs all faster (−0.3 to −4.8 %) -> `keys<=2048:off;
  *:bk16_q0_f0` in mac-gpu tuned settings.
- 2026-11-11, `f16.w12_path` with the corrections-after direct GEMM (Mac; `--sweep ... --base` now fixes settings for
  every candidate): crossover ~50-64 rows; confirm runs at 33 / 50 rows −9.2 / −6.6 %; whole model prefill 2 s GPU
  busy −10.5 % (`overhead --ab`; the wall-time explicit run was drift-dominated at load 3.4) -> `rows<=50:direct;
  *:unpack` + `f16.w12_corr_after` 1 + `f16.w12_bk` 64 in mac-gpu tuned settings.
- 2026-11-11, `gemm.*` (the generic f32 GEMM's knobs, settings since today), Mac GPU, local search around the
  defaults (5 knobs, load 2.6-3.9): Kokoro app59f, GPT-2 prefill T=128 and decode P=512: no neighbour wins clearly
  (all within ~1-3 %) -> defaults stay. iPhone: pending (the MNIST-era iPhone defaults were tuned on MNIST only).
- 2026-11-11, `f16.steel_small` on the Mac encoder (enc 30 s, GPU busy, `overhead --ab`, 6 tiles incl. the new
  small-M ones): default 32x32x32_2x2 55.1 ms, 64x32x32 54.7 (noise), the rest +1 to +4.5 % -> no change.
- 2026-11-11, iPhone: `f16.w12_corr_after` 1 + `f16.w12_bk` 64 on its direct path (<= 16 rows): −8.5 / −10.2 % at 8 /
  16 rows (LM layer; on-device outputs within one f16 rounding of the default) -> iphone-gpu tuned settings. Kokoro
  `gemm.*` local search on the iPhone: defaults within 0.5 % -> no change. Mac 64x32 direct tile: slower everywhere.
