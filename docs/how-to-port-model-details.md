# How to port a model: details

> **Before any kernel work, read [how-to-optimize-kernels.txt](how-to-optimize-kernels.txt)** (the user's kernel optimization checklist).

> Profiling tools: `tools/prof-lokinfer` (Rust) is the profiler; `tools/prof-lokinfer-legacy` is the Python tool it replaced (the same commands and run format, kept as the reference of the parity tests); see [docs/profiling.md](profiling.md) "Two profilers".

The detailed companion of [how-to-port-model.txt](how-to-port-model.txt): the same steps, in the same order, each
with the concrete method (commands, files, conventions), the decisions to take and why, and the pitfalls. Generic: it
applies to any model ported to lokinfer. Each step ends with an **Example** from a real port, the Llama 3 f16 port
(2026-11: Mac `meta-llama/Llama-3.1-8B-Instruct`, iPhone `meta-llama/Llama-3.2-1B-Instruct`; its plan and status:
[impl-notes/llama3-f16-port-plan.md](impl-notes/llama3-f16-port-plan.md)), plus lessons from the earlier ports
(Qwen3-ASR-1.7B: [impl-notes/qwen3-asr-port-plan.md](impl-notes/qwen3-asr-port-plan.md); Kokoro-82M:
[impl-notes/kokoro-port-plan.md](impl-notes/kokoro-port-plan.md)). Refined during and after every port.

---

## Step 0: Build a TODO list

1. Read how-to-port-model.txt end to end, then [implementation-instructions.txt](implementation-instructions.txt):
   every todo item goes through its 7 steps (read, plan, verify the plan, implement + tests, re-read the code, run
   the tests, doc sweep).
2. Add a section to [todo.md](todo.md) with one item per step, short ids (`L0`, `L1`, ...). Under each item an
   indented `- Search online first:` line naming exactly what to read (projects, source files, issues, papers): a
   standing rule ([CLAUDE.md](../CLAUDE.md)), online research before every perf step, never one big search at the
   start only.
3. Mirror it on the dashboard, `perf/todo.json` (the TODO column of http://127.0.0.1:8766/): one line per item
   (<= ~40 characters, it must not overflow the column), status `todo` / `doing` / `done`, `eta_hours` on open items,
   a `progress` entry counting the section's checkboxes. Only the current work is on the page: a finished phase goes
   to `perf/todo-<phase>-archive.json`.
4. Start the plan doc `docs/impl-notes/<model>-port-plan.md` with a status table; it grows with every step.
5. Under the baselines item (step 6), one sub-item per top candidate x device (step 6's list: Core AI, llama.cpp,
   MLX / MLX Swift, ...): each ends as "recorded" or "not supported: <reason>", never silently absent.

Pitfalls: every todo.md change is mirrored in todo.json in the same turn and checked on the served page
(`curl -s http://127.0.0.1:8766/todo.json`); forgetting it is the most repeated complaint. `[x]` means tested, not
written. A goal added mid-way goes into both lists at once.

Enforcement: lokinfer's `config.forgetmenot.json` (the user's forgetmenot tool) has a `todo-sync` rule: both files
must have been updated in the last 10 minutes, and its message spells out the sync rule. Its gate blocks `python`,
`python3`, `lk-lock`, `prof-lokinfer`, `xcrun`, `xcodebuild` and `git` (called by bare name, from the repo) while
the rule fails. Update both files on every status change, and during long waits too. Once blocked, edit them with
the editor: `python` is blocked as well.

**Example.** The Llama section has L0-L16. The user's mid-way goal ("beat the fastest reference frameworks") turned the
optional steps 14-15 into L14 / L15 the same turn.

---

## Step 1: Study a bit the model

Read the model card and `config.json` of every target at a **pinned revision** (`HfApi().model_info(repo).sha`), and
the reference implementation's source in the installed library (`transformers/models/<arch>/modeling_<arch>.py`, the
RoPE / norm helpers it calls). Read code, not docs: the norm order, the rounding points and the buffer dtypes only show
there. Write an architecture table in the plan doc: dimensions, heads / KV heads / head_dim, vocab and whether the head
is tied, positional encoding and its exact formula, norm and eps, biases, activation, special tokens, the shipped dtype.
For each, note how the reference computes it numerically (dtype per step, where it rounds).

**Example.** Llama 3: RMSNorm statistics in f32 with the normalized value rounded before the gain; RoPE frequencies
computed in f32 then rescaled by the llama3 rule (factor 8 for 3.1-8B, 32 for 3.2-1B); eager attention with an f32
softmax; GQA 4:1; head_dim 128 (8B) / 64 (1B); untied head on the 8B.

---

## Step 2: Reproduce the model on PyTorch or other frameworks

`models/<model>/reference.py` (imports no lokinfer):
- `load_model(..., dtype, device, weights)`: `weights="true"` = the checkpoint as shipped, `"f16w"` = rounded to f16
  (separates compute error from weight rounding). Store weights in their 2-byte dtype; f32 / f64 runs (CPU) upcast one
  leaf module at a time (`_streamed_upcast`: forward pre-hook upcasts its parameters, post-hook restores them). A
  whole-model f64 copy is 8 bytes per parameter: impossible for multi-billion models on a 32 GB Mac.
- Keep float buffers exact (RoPE inv_freq, positional tables): `module.to(f16)` rounds them too, and rounded RoPE
  frequencies move long-context angles by radians (measured on Qwen).
- Pin the attention implementation to the eager one: the reference is the arithmetic we port, not a fused path.
- The caller contract as plain functions (chunked prefill on a KV cache, greedy decode, the EOS ids).

**The reference must be the exact implementation and settings the real use runs.** Qwen's was the app's transformers
MPS f16 path, not the official package, which differs in small ways; every golden, test and speed comparison inherits
this choice.

**Check:** the reference loop reproduces the library's own `generate` exactly (greedy, same tokens). It proves the
caller contract (chunking, positions, cache, EOS) before any lokinfer code.

**Example.** Llama: 1B 80 / 80 and 8B 60 / 60 greedy tokens equal to `generate` (f16, MPS).

---

## Step 3: Study the model (for the port)

List every operation with its shapes and map it to lokinfer: reuse as is, reuse with a parameter, or new. Where to
look: `python/lokinfer/ops/f16.py` (CPU), `ops/f16_gpu.py` (GPU), kernels in `kernels/cpu`, `kernels/gpu`, op contracts
in `docs/impl-notes/*-kernels.md`. Read the kernels' host code for hidden assumptions (head_dim, head ratios, static
sizes, alignment). Search online for how the fastest engines run this architecture (llama.cpp `src/llama-model.cpp`
and `ggml/src/ggml-metal`, MLX `mlx-lm/models/<arch>.py`, MLX Swift).

**Example.** Llama reused embedding, rmsnorm, GEMM / GEMV, SwiGLU, KV write, causal GQA attention (head_dim 64 or 128,
head counts as parameters) and the LM head; one new op, `rope_tab` (RoPE from a precomputed f32 frequency table, same
angle / cos / sin arithmetic as `rope`, bit-identical to it given rope's own table). The fused Qwen attention bundles
QK-norm and a theta RoPE, so the optimized path needs a variant.

---

## Step 4: List all important input shapes for the model

Shapes come from real use: prompt lengths and the context a session reaches on that device, plus the community's
standard cases so numbers compare with published ones (llama-bench: pp512 prefill, tg128 decode). For an LLM, separate
prefill T (a T-token prompt at position 0, last-row logits) and decode C (one token at context C). For other models,
the input sizes the app produces (audio length, image size, text length). Put them in `bench/perfdb.py`
DEFAULT_META with a description of what each case is.

**Example.** Llama 8B (Mac GPU): prefill 16 / 128 / 512 / 2048, decode C = 128 / 1024 / 4096 / 16384. 1B (iPhone GPU):
prefill 16 / 128 / 512 / 2048, decode C = 128 / 1024 / 4096 / 8192.

---

## Step 5: Extract golden data

**First decide the precision and the correctness rule** ([correctness-testing.md](correctness-testing.md)); the golden
data must hold what the rule needs.
- f32 models: compare with the reference within f32 tolerances.
- f16 / bf16 models (Qwen's rule): lokinfer's error against float64 on the f16-rounded weights (G-f16w) is bounded by
  torch f16's own error on the same quantity (RMS <= 2x, max <= 4x, an absolute floor for tiny cases); generated
  tokens equal the reference sequence or first differ where the float64 top-2 gap (G-true, true weights) is < 0.05.
  Element-wise equality with torch f16 is the wrong test: it fails correct implementations and passes wrong ones.

**Method (scales to multi-billion models).** `models/<model>/goldens.py`:
1. The fast reference (torch f16 on MPS) produces each case's output sequence.
2. Teacher-forced passes over the whole sequence, chunked like the caller contract: torch f16, float64 true weights,
   float64 f16-rounded weights (CPU, streamed upcast). One f64 pass per case, not one per generated token.
3. Save at sampled rows (spread over the prompt, its last row, every generated row): final hidden state, logits,
   G-true argmax and top-2 gap at decode positions, in `~/.cache/lokinfer/<model>/ref/`.
4. One model in memory at a time (the bigmodel lock), freeing between phases.
5. A quantized checkpoint near the machine's free RAM (Qwen3.8 27B: 19.6 GB of GGUF on a 32 GB Mac whose WindowServer
   parks ~16 GB in swap): the reference keeps the raw weights as CPU views of the file mmap and copies only the rows a
   matmul needs to the device per call, dequantizing a bounded slice (2048 rows) at a time. Moving the whole checkpoint
   to MPS, or dequantizing whole matrices, swapped at ~200-280 MB/s and made both runs useless. Watch the swap-in
   RATE (vm_stat Swapins over 10 s), not swap used.
Cases cover short, medium, one-chunk-boundary and multi-chunk inputs, built from real or public data.

**Example.** Llama 1B: 4 cases (prompts 46 / 515 / 2089 / 8169 tokens), 3.2 min; f16 tokens vs f64 argmax differ at 1
position, a 0.007 near-tie (exactly what the near-tie rule is for). f64 throughput: 127 tokens/s for the 1B on 12 CPU
threads, about 6.5x slower for the 8B.

---

## Step 6: Reproduce the model with reference performance frameworks

Same weights, dtype, device and shapes. Converted copies live in `<baselines>/models/<model>/` (`baselines_dir` of lokinfer.local.json, outside
the repo).

**Baselines = the fastest frameworks, not all of them.** The goal is to beat the fastest, so measure the few
frameworks likely to be fastest on each device (the list below), and never skip one of those because it is more work
to set up; a top candidate is left out only when it does not support the model / dtype / device, with the reason
written in the todo and in docs/baselines.md. Don't spend time on the slow tail (it proves nothing); the torch
reference is timed anyway since it exists. Put one todo sub-item per top candidate and device at step 0, so a
missing one is visible.

Usually fastest to slowest (a rough prior that changes per model and case: measure the top 3-4 of each device):
- GPU (Mac and iPhone): Core AI (Apple's own stack, expected strongest), llama.cpp, Core ML, MLX / MLX Swift,
  torch.compile MPS, torch MPS eager. Exception measured so far: on Qwen3-ASR, MLX and llama.cpp beat Core AI on the
  Mac; Core AI was the strongest baseline on the longest iPhone prefill.
- CPU: llama.cpp, torch.compile / tuned torch eager, ExecuTorch (XNNPACK), torch eager.

**Example (the mistake this rule comes from).** The Llama 3 port first measured llama.cpp, MLX / MLX Swift and torch
MPS and declared lokinfer ahead everywhere, while Core AI, the expected fastest on Apple devices, which supports
Llama 3 on both, had been skipped as "others when relevant".

Per framework:
- llama.cpp: `convert_hf_to_gguf.py <snapshot> --outtype f16` run with `.venv-llamacpp` (the converter imports
  sentencepiece even for BPE models), then `llama-bench -m <gguf> -p <T list> -n 0` (prefill) and
  `-p 0 -n 16 -d <C list>` (decode at depth), `-o json`.
- MLX: `python -m mlx_lm convert --hf-path <snapshot> --dtype float16` in `.venv-mlx` (no pip inside: install with
  `uv pip install --python .venv-mlx/bin/python mlx-lm`); timing via its harness or `python -m mlx_lm benchmark`.
- torch MPS: the reference itself (SDPA, `inference_mode`).
- Core AI: Apple's coreai-models exporter (`coreai.llm.export ... --compression none --compute-precision float16`),
  timed with Apple's `llm-benchmark` and our Swift harness (setup, pins and pitfalls:
  [impl-notes/research-core-ai.md](impl-notes/research-core-ai.md)). Points that cost time on Llama 3:
  - an architecture without its own exporter module may run on a sibling one (Llama on the Mistral path) but check
    what the sibling ignores: the Mistral path silently drops `rope_scaling` (a wrapper put Llama 3's frequency table
    in, `lokinfer-baselines/coreai-llama3/export_llama3.py`); verify tokens on long prompts, not only short ones;
  - one weight copy per entry point (`main` + `prefill`): export a single `main` when two copies don't fit, and make
    it return last-row logits (a pre-hook on `lm_head`), or prefill pays a T x vocab head the other engines don't;
  - `--platform iOS` produces Apple's static-shape engine (fixed-shape functions, int8 embeddings even with
    `--compression none`); for an f16 comparison run the dynamic (macOS-platform) export on the phone, specialized
    on the device;
  - each new input shape is a new specialization (cached under `~/Library/Caches/coreai-cache`): a greedy verify
    with a growing `position_ids` specializes per step (slow, and 16 GB each for an 8B): verify on the small model or
    on a few tokens.
- Core ML: Apple's stateful recipe (KV cache as states, fused SDPA), `CPU_AND_GPU` (same doc, section 7).
- ExecuTorch: the MPS / Metal backend export where the model is supported.
- iPhone: llama.cpp (`lokinfer-baselines/llamacpp-ios`), Core AI / Core ML (the `qwen3asr-coreai` harness pattern),
  ExecuTorch, MLX Swift (one small app per model family, e.g.
  `lokinfer-baselines/llama3-mlx-swift`, generated with xcodegen). Practical points:
  - build the harness with the same bundle id as LokiHost so it shares its Documents container (weights and token
    files copied once with `devicectl device copy to --domain-type appDataContainer`), then redeploy LokiHost after;
  - feed pre-tokenized ids from the Mac (no tokenizer on the phone: mlx-swift-lm's loader takes a stub
    `TokenizerLoader`, `loadContainer(from: dir, using: loader)` in 3.x);
  - pin the package version (`exactVersion`), and build in Swift 5 language mode if Swift 6 strict concurrency
    rejects benchmark code that mutates captured state;
  - print one machine-readable line per case (`RESULT {...}` with the device's thermal state before / after) and run
    the verify case first.
Verify each baseline reproduces the reference's output on a golden input before timing it. Timing: the protocol in
[benchmarking.md](benchmarking.md) (warm-up, >= 30 runs or >= 2 s, median, locks; the Mac GPU clock drops after a
few seconds of sustained load: idle between cases, interleave A/Bs in one process). Record with `perfdb.record(...)`.

Pitfalls (big models):
- Never hold the weights twice (Mac or iPhone): it thrashes and every number becomes noise. The ways it happens and how
  to watch for it (page-out rate, RSS): [big-models.md](big-models.md) "Never hold the weights twice". Example: Core AI
  keeps one weight copy per entry point; the Llama 8B with `main` + `prefill` needed 32 GB on a 32 GB Mac.
- Disk: every framework wants its own copy of the weights (~16 GB each for an 8B f16). Check `df -h ~` first; only
  2-4 models are worked on at a time, so delete old models' files when the disk is full and re-download / regenerate
  them later ([big-models.md](big-models.md)).
- One model in memory at a time. A multi-GB model plus anything else large (a second weight copy, a baseline's
  attention buffers at long context) pushes the machine into swap and every number becomes noise: check
  `sysctl vm.swapusage` before and after each run, and free caches between cases (MLX: `mx.clear_cache()`; torch:
  `torch.mps.empty_cache()`, `inference_mode`).
- Case order changes results: seconds of prefill before the decode cases leave the GPU at a lower clock. Use the same
  cool-down for every engine (`LOKINFER_BENCH_COOL_S=8`, honored by the lokinfer and baseline harnesses). For close
  results on ~1 s cases, 8 s isn't enough: alternate the engines in rounds with 30 s idle and record the median of the
  rounds ([benchmarking.md](benchmarking.md); a single run once showed lokinfer behind at a case it wins by 9 %).
- Give each baseline its fastest settings (torch: SDPA, not the eager reference; MLX: the faster of its generate loop
  and one pass), and check it reproduces the reference's output first.

**Example.** Llama 3.1 8B: MLX's decode at 16k context read 82-368 ms after other cases in the same process (swap)
and 51.6 ms alone; torch MPS ran out of GPU memory at prefill 2048 until the prefill ran under `inference_mode`.

---

**Quantized file formats (GGUF Q8_0 port, 2026-11-19).** When the model is someone else's file format (a GGUF):
- First compare its tensors with any file already benchmarked (the bartowski Q8_0 GGUFs were byte-identical to the
  ones converted for an earlier port's llama.cpp rows: those rows were reusable as they were).
- The format's own engine (llama.cpp) is a baseline on the file itself; for other engines write an exact conversion
  (`bench/models/gguf_q80_to_mlx.py`: Q8_0 = MLX affine 8-bit group 32, bias -128 d) and check it by greedy text
  against the native engine before timing.
- Weights stored for another engine's RoPE convention (convert_hf_to_gguf's Q / K row permutation) are undone at
  fold time: row permutations are exact on quantized rows (blocks run along K).
- Mixed-format files (GGUF Q4_K_M, 2026-11-19 / 28): a per-matrix format map written at fold time (formats.json)
  and ops that take the format as an argument; fuse matrices only when they share a format (q|k + v otherwise).
- Repack for the kernels, not for the file: the planar repack can also re-encode metadata losslessly. Q4_K's packed
  6-bit scales cost a third of the decode step until the fold unpacked them into bytes (+2.8 % weight bytes). Time a
  stub of the metadata decode early (one build + one profile) to see whether the format's packing is the bottleneck.
- Formats only one engine runs (MLX MXFP8): the engine's own numerics may not match the exact reference (MLX computes
  in bf16 and departed from the float64 argmax at a 0.17-logit near-tie); check its text against the float64 goldens,
  not against our f16 run. When a second engine can run the same values through a lossless repack (llama.cpp MXFP4:
  bench/models/mx_to_gguf_mxfp4.py), verify every tensor bit for bit before timing it.
- The baseline engine's own app may need re-signing on the phone (a provisioning profile expires after ~a week:
  "0xe8008011"): rebuild it with -allowProvisioningUpdates before blaming the app.

## Step 7: Do a basic model implementation

`models/<model>/model.py`: `fold_weights` (checkpoint -> the f16 arrays lokinfer's kernels take, e.g. Linear weights
as [K, N]), `build_*(sd, device, variant="basic")` graphs from the basic ops one by one, no fusion. State such as a KV
cache is a caller-owned mutable input; ids / positions are CPU inputs read at encode time. Every new op gets op tests
against a float64 torch composition over very different shapes, with tolerances from f16's unit roundoff plus an
op-specific float term (tests/kernels/test_f16_basic_gpu.py documents each). Op tests also run on the iPhone
(`pytest --device=iphone`).

**Quantized checkpoints: dequantize per call, never hoisted.** The compiler's hoist-init pass moves every kernel whose
operands are all constants into init, so a basic graph's "dequant the matrix, then f16 GEMM" materializes every weight
in f16 at load. Qwen3.8 27B (19.6 GB quantized, 32 GB Mac, GPU working-set limit 26.8 GB): the build failed at 26.79 GB
(the f16 weights would be ~52 GB). Declare the basic dequant ops `nohoist=True` (`kernel_op(..., nohoist=True)`), or
pass `_nohoist=True` at the call for a shared op whose other users want it hoisted (`dequant_q80_f16_gpu(...,
nohoist=True)`, `dequant_qk_f16_gpu(..., nohoist=True)`). Gemma 4's `dequant_q40` was the first.

---

## Step 8: Setup end to end model testing

`tests/models/test_<model>.py`: per golden case, run lokinfer through the caller contract and apply the step-5 rule
(hidden states / logits: calibrated bounds; tokens: near-tie rule). Big models: model-level tests on the optimized
variant only (basic kernels are proven by op tests). The iPhone runs the same tests through the remote executor;
state tensors (KV caches) live on the device, capacity bounded by its memory.

Two levels, both worth having:
- tokens (greedy) on a few cases, short and long: catches structural bugs (masking, positions, cache offsets);
- logits (or hidden states) at every golden row against the float64 truth, bounded by a multiple of the reference
  framework's own f16 error at that row (e.g. RMS <= 4x torch f16's), plus the argmax unless the f64 top-2 gap is a
  near-tie. Prompt rows: a fresh prefill of the prefix; generated rows: teacher-forced decode steps on the reference
  tokens. This also exercises every prefill length from 1 up, i.e. every GEMM regime (1 row, few rows, many).

Pitfalls when writing these tests:
- An output may be a view of a buffer the next call reuses: copy it (`np.array(x, copy=True)`) before calling again.
- Some rows are f16 effects, not bugs: an attention-sink row (e.g. the first token alone) can take another argmax in
  every f16 implementation than in float64. Accept the reference framework's own f16 argmax there, and only there.
- Feed exactly the prefix you mean: slicing `seq[s:s + chunk]` of prompt + generated tokens runs past the prompt.

**Example.** Llama 3: worst logits RMS / torch f16's = 2.1 (1B opt), 1.5 (8B); the BOS row's argmax is 2 in torch
f16 and lokinfer, 16309 in float64.

Beyond tensors, when the model feeds a downstream algorithm (an aligner, a sampler), add a task-level E2E test that
runs that algorithm on both outputs and compares what the user sees, not just the tensors. Choose its noise floor
before judging: the same framework at the precision lokinfer is held to (fp16 / bf16), not the same f32 model on
another device, which is far tighter than any accepted f16 path. Threshold rules (e.g. "score below -5") flip on
items sitting on the threshold under any numeric change: count a flip only beyond the floor's envelope. Use test
audio / text that cannot disappear: public datasets fetched on demand (with independent reference annotations, e.g.
forced-alignment timings), regenerated synthetic data (TTS with its own word timings), computed edge cases.

**Example.** wav2vec2 (docs/wav2vec2-align-e2e-test.md): the app's CTC aligner ported to the test, checked identical
against the app's C++ on 6 cases; 80 items / 2777 words, 99.96 % of word boundaries within 1 frame of PyTorch's.

---

## Step 9: Use optimized fused kernels for better performance

Count dispatches per call (per decode step and per prefill chunk for an LLM), then fix fusion boundaries from what the
fastest engines do. The transformer pattern lokinfer already has (Qwen's LM): rmsnorm fused into the next GEMM, one
QKV GEMM, RoPE + KV write + attention fused, the residual add fused into output GEMMs, gate|up as one GEMM with the
activation, decode GEMV weights in [N, K]. Kernels may differ per model, device, phase and shape: lokinfer prefers
specialized kernels over generic ones.

---

## Step 10: Implement these new fused kernels

Each fused kernel: a basic implementation first, its op test against the unfused composition (or float64), then the
model test again.

---

## Step 11: Optimize each fused kernel

Profile with `tools/prof-lokinfer` ([profiling.md](profiling.md)), compare each kernel's time to its memory / compute
bound, fix the worst first. Short first pass.

---

## Step 12: Optimize the model

Model-level profile: dispatch gaps, syncs, copies, runtime overhead; then per-device tuning of kernel settings
([autotuning.md](autotuning.md)), written into the model file at export (`models/<model>/runtime_options.json`).

Tools for finding where a call's time goes: `_lokinfer.gpu_record_cb_times` / `gpu_take_cb_times` (each command
buffer's GPU start / end on the host clock: GPU busy vs span shows idle gaps), `gpu_counts` (commits, residency
commits, dispatches), the executable's profile (`_exe.set_profile(1)`: per-kernel CPU encode times and waits),
`powermetrics` (GPU frequency; note that sampling it keeps the GPU awake and can hide clock problems).
`prof-lokinfer run` (per-kernel timestamps) inserts small gaps that let the GPU clock recover: its "GPU idle" and its
kernel times are not the full-speed picture. Take the real timeline from `prof-lokinfer overhead` (command-buffer
times at full speed; `--ab k=v` alternates variants). For a "we throttle more" question, measure power and clock per
engine with `sudo -n /usr/bin/powermetrics --samplers gpu_power -i 1000` during 20 s of back-to-back calls (energy
per call = W x time).

Settings to revisit per model, not copy blindly: `gpu.early_commit` helps short calls (the GPU starts while the CPU
encodes) and hurts long ones (the CPU waits for a free command-buffer slot, the GPU idles and drops its clock);
without it, `gpu.work_budget_gflop` must split long prefills (the GPU watchdog kills a command buffer of several
seconds). Before trusting any A/B on a big model (mmapped vs copied weights, option A vs B), check swap and the
file cache: with the machine swapping, a 16 GB mmapped model looked 25-50 % slower than GPU-allocated copies and
seemed to ignore its stored options; re-measured on a clean machine both were the same speed and the options applied.

**Example.** Llama 3.1 8B decode: early commit on = 40-60 % of steps at 180-210 ms (the GPU busy only 41 ms of them);
off = 41 ms, every step.

---

## Step 13: Complete the model optimization / benchmark

All op and model tests green on every target device; every case of DEFAULT_META recorded for lokinfer and the
baselines (results.html); the main page shows a varied subset (<= 15 cases per device class, <= 30 total).

---

## Step 14: Optimize each kernel to reach optimal performance

**Measure the baselines and lokinfer on a quiet Mac, and keep the phone's Mac-side work out of Mac timings**
(2026-11-19): an iPhone bench builds graphs and uploads GBs of weights from the Mac, and a checkpoint scan in numpy
pulls GBs through memory; either next to a Mac run moved decode 23.9 -> 31.6 ms and prefill 2048 3.9 -> 4.9 s. Both
now take the macbench lock (docs/benchmarking.md).

Only when asked. Per kernel: online research first (llama.cpp Metal, MLX, metal-flash-attention, Apple's MPS), then
the [optimization guide](model-inference-optimization-guide.txt), an entry per experiment in the
[optimization diaries](optimization-diaries/README.md) (wins and failures).

Think in shape regimes, not in kernels: the same GEMM is a different problem at 1 row (pure weight streaming:
GEMV), a few rows (2-16: still weight-bound, but a GEMV's cost grows per row and a big-tile GEMM wastes most of its
M tile), and many rows (compute-bound tiles). Each regime usually needs its own kernel; check what the fastest engine
dispatches per regime (llama.cpp's Metal backend has a separate path for each) and look at the bandwidth each case
reaches (bytes of weights / time vs the device's peak), which shows which regime is the weak one.

**Example.** Llama 3.1 8B prefill 16 ran at ~230 GB/s of ~400 on steel 32x32 tiles; llama.cpp's few-row kernel
(8x8 simdgroup MMA, weights straight into registers, K split across simdgroups) ported as a new kernel: 69 -> 45.5 ms.

Regimes also differ per device: a kernel tuned on the Mac can be the wrong one on the iPhone, whose GPU has tensor
units (Apple10+) that the Mac's lacks. **Example.** The 8-bit port's Mac GEMM (steel + an int8-dequantizing loader)
ran the iPhone 3B prefill 128 in 287 ms vs llama.cpp's 122; the same int8 loader in the tensor-op kernel: 107 ms.

Quantized weights: decode is pure weight streaming at fewer bytes, so the int8 GEMV must reach ~90 % of bandwidth
(it is ALU-heavier than f16: byte converts, an extra fma per group; fusions that add per-element math, like folding the
rmsnorm into it, can lose); for M > 1, dequantize in the GEMM's loader up to ~1 k rows and dequantize to f16 once
above (the scratch's traffic amortizes). Keep one rounding rule for every M > 1 path (here `half(s * q + b)`), so one
reference and one bound cover them all.

Narrower weights shift the balance again (the 4-bit port, 2026-11-18): the same GEMV structure that streamed 8-bit
weights near bandwidth read 4-bit ones at 110-171 GB/s, because each lane now had only 8 bytes per row in flight;
reading 4 rows per threadgroup (MLX / llama.cpp read 4 rows x 8 B per lane) and then 16 bytes per lane per row doubled
it. Re-tune bytes in flight per lane whenever the bits per weight change, and give fused variants with more live rows
(SwiGLU's gate + up) their own shape: the shape that wins for one spills registers for the other. Re-check every
"smaller bytes" trick against the new weight size too: a certified LM head that screens with 6-bit tables saves bytes
over an 8-bit head but reads MORE than a 4-bit head (the dense head + argmax won by 4.5 % on the iPhone decode).

Look at the instruction mix, not only the limiter (Gemma 4 31B Q4_0, 2026-12-15): the decode GEMVs read at the
DRAM peak at full clock, but `prof-lokinfer lines` showed the nibble decode (mask -> int-to-float convert -> fma) at
68 % of the kernel, ~3.3 instructions per weight, and the conversions run on the GPU's quarter-rate pipe. Under the
sustained decode clock (below) such a kernel turns issue-bound. Decoding two nibbles per AND + OR into exact halves
(`(w & 0x000F000F) | 0x64006400` = 1024 + q, a 32-bit fma reads the half for free) cut it to 2.1 per weight: 1-2.5 %
per kernel in a hot chain, -7 % on the sustained decode C=1024. Check the precision bound of every output type: the
1024 * sum(x) offset cancellation passed every f16-output test and failed the f32 LM head's.

When the machine is shared (other apps on the GPU), whole-model timings go bimodal (the same config 15 or 25 ms) and
cannot rank 2-5 % kernel variants: rank kernels on a microbench of the op alone (several distinct weights per call so
nothing stays in the system cache, many alternating calls, p10), use the profile's p10 (the fast-mode floor) for
in-model A/Bs, and record final numbers from interleaved rounds with the baselines.

Mixture-of-experts models (Gemma 4 26B-A4B, 2026-12-19): plan three regimes for the expert matmuls and pick per
token count inside the op (the graph is compiled once for every T): one GEMV per (token, expert) slot at T = 1 and
small prefills (fold the routing weight into the down GEMV's block scale and sum the k experts in the same
simdgroup: no separate combine), a routing map + grouped tiled GEMMs (tiles never straddle experts, BM 16, skip
empty row fragments) from ~40 tokens, and a weighted sum. Race the router against a reference that uses the same
convention (Gemma's router runs on the residual, not the normed input) and keep near-tie rules in the model test:
two experts' logits can tie within float rounding, so a correct kernel may pick the other expert. The decode MLP
fusions (dense MLP inside the experts' grids) only paid once the GEMVs' instruction count came down (sustained
decode is clock-bound): see the guide details doc, "Sustained decode is clock-bound".

---

## Step 15: Optimize the model to reach optimal performance

Only when asked. Until lokinfer beats the fastest baseline on every case: E2E profiles, fusion, runtime, kernels.
Before treating a case as lost, re-measure it fairly: the engines alternating in rounds with long idles, the median of
the rounds. **Example.** Llama 8B prefill 512 looked lost (single runs 780-1270 ms, a 4-round series with lokinfer
last); interleaved with 30 s idles it was 778 vs MLX 857 ms, and powermetrics showed lokinfer faster and more
energy-efficient under sustained load. ~1.3 h of tile and scheduling A/Bs had been spent on a non-problem.
Check the model's head counts against every kernel's assumptions: a GQA kernel written for even groups (G = 2) ran the
Llama 3.2 3B's 3-head groups with G = 1, reading every K / V row 3 times (iPhone decode C=8192 47.2 vs llama.cpp
40.8 ms; the whole group per threadgroup: 40.2). A profile showing one op far below the bandwidth of its neighbours
(attention at 60 GB/s next to GEMVs at 110) points at such a structural mismatch, not at tuning.
Decode measured right after a long prefill runs at a lower GPU clock (Gemma 4 31B on the M2 Max: 885-1040 MHz after a
4096-token prefill vs 1398 MHz; per-token decode drifts 62 -> 75 ms over 20 calls), so the same decode card read
64.8 or 78.2 ms on two "cool" runs and a hot record made a reference look faster than us. Record decode cards one per
session after scripts/mac_wait_cool.py, alternate engines (A B A B), and read the clock (powermetrics) before blaming
a kernel: an apparent "C=1024 slower than C=16384" defect was this drift. Re-check suspicious reference rows the same
way (MLX's decode C=4096 67.7 ms was an outlier; cool A B A B: 95.8 / 96.7).
Cross-session ratio changes of 2-3 % are noise: a tile variant that looked 2-4 % better on some cells against an
earlier table was flat in a back-to-back A B A B. Confirm every small win in one session before adding a rule.
A measurement trap: an in-process tune of several big graphs can slow every variant and invert the ranking (8B
decode: 6 variants at ~30 ms vs 23 ms for one graph; separate processes reversed the winner): confirm decode choices
with one process per variant.
Before attacking a slow op, find its roof and fit its cost: a decode attention kernel's times across contexts fit
a fixed cost + a per-key cost (Gemma 4 global layers: ~27 us + 23.4 ns per key); the per-key part compared with the
bytes read per key says whether the loop is at the DRAM roof (it was, at ~350 GB/s, after the head-folded MMA kernel)
or the fixed part is what is left. The same for GEMMs: compare a quantized GEMM's counters with a plain f16 GEMM of
the same shape (Gemma 4 prefill 128 rows: 86.6 vs 87.2 % MMA utilization = at the roof, stop tuning tiles).
Models near the memory limit run in two clock states. Qwen3.8 27B (20 GB of weights on the 32 GB M2 Max) runs
decode at 1398 MHz for about 1 s of back-to-back steps, then at ~700-800 MHz for every engine. A timer with a 1 s
warm-up and a 2 s window straddles the drop: our C=16384 decode read 1.015 vs MLX in one round and 0.80 once both
engines warmed for 6 s (LOKINFER_BENCH_WARM_S=6, the same warm-up for both, +-2 %). Time sustained cases in the
sustained state, with the same protocol for every engine, and record both engines in one session (a reference row
recorded on another day at the other clock is not comparable). Judge kernel changes in both states: 8-row GEMVs won
1-3 % at the low clock (issue-bound there) and lost 9 % at the full clock (L1); they were dropped. A change that cuts
instructions per weight without lowering occupancy wins in both states: 32 values per lane (one whole sub-block) with
NSG = K / 1024 simdgroups, so every lane takes one step, gave -3..-4 % at L1 and -3.2 % on the sustained decode.
On the same model, 6 command buffers per decode step left ~5 ms of GPU idle each (gpu.early_commit 0: one per step,
decode -35 %), and loading 20 GB into GPU buffers without residency chunks and uncached reads pushed 18 GB into
compressed memory and froze the desktop. Watch memory pressure while a big model loads.
Method and history: [impl-notes/beating-llama-cpp.md](impl-notes/beating-llama-cpp.md),
[impl-notes/beating-apple-gpu-stack.md](impl-notes/beating-apple-gpu-stack.md).

---

## Step 16: Final doc sweep

A model meant to ship ends with a runtime package and an entry point that need no Python: export the optimized graph
as a split model (skeleton + content-addressed blobs, a manifest with the input contract, a `.complete` marker written
last), load it in C++ with `readModelSplit` + `rt::Executable`, and a CLI that loads once and runs many inputs (a
manifest of windows, one JSON line + one output file per input). Test it bit-identical to the Python model on the same
samples. Example: wav2vec2 (`models/wav2vec2/export.py`, `lk::speech::Wav2Vec2Ctc`, `lokinfer-wav2vec2`).

`docs/models/<model>.md` (the model in depth), this file refined with what the port taught, the plan doc closed, the
diaries, the todo lists, then the **normal** test suite (`scripts/test.sh`: unit + lit + default pytest; split pytest
into 2-3 processes by file to cut the wall time). Not the long / optional tiers (`--run-slow`, `--run-long`,
megakernels): those run only in a pre-tag full test or when the user asks ([correctness-testing.md](correctness-testing.md)).

Size the pytest workers to memory, not to cores: pytest workers keep what their test files allocate (GPU buffers,
cached graphs) and grow to 6-9 GB each through the kernel files. On a 32 GB Mac two 6-worker runs at once (12
workers) pushed swap to 19 GB and the disk to 0.7 GB free, because swap files live on the system disk. One run at a
time with 6 workers is fine; the kernel tests are safest alone with 4. Watch disk free space and swap while it runs.
