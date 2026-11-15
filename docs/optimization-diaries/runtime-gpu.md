# Runtime: GPU encode, commit strategy, replay, residency (src/runtime/gpu*.cpp)

Current state (2026-11-14): early commit (first command buffer: 2 kernels on macOS, 16 on the iPhone since
I4.50) + commit growth 4 (macOS; off on iOS), 2 command buffers in flight, small
inputs (<= 64 KiB) copied instead of wrapped, residency keep-alive heartbeat (`gpu.keep_alive_s` 180), replay opt-in
only (and wrong for Qwen decode: I4.51). Encode 1.1-1.5 us per lokinfer kernel, MPS GEMMs 8-11 us.

## 2026-11-09 · replay (ICB) on decode · opt-in, off
- Result: Qwen decode C = 480 15.66 ms with replay vs 14.64 default; each indirect command ~1 us more GPU time (P4).

## 2026-11-09 · commit growth · kept (macOS)
- Result: Qwen decode idle 1.08 -> 0.67 ms (e2e -2.8 %), GPT-2 decode 2.25 -> 2.18; iPhone 33.56 vs 33.58 (off).

## 2026-11-12 · replay with cubecl's private-ICB copy (`gpu.replay=2`) · opt-in, off
- Result: bit-identical; decode C = 480 direct 9.3-9.5, replay 9.6-10.7, replay + copy 9.5-10.9 ms (I4.16).

## 2026-11-12 · residency keep-alive heartbeat (llama.cpp's) · kept
- Result: first decode call after a 5 s pause 96 -> 40-48 ms (the rest ~35 ms is GPU wake-up). No steady-state cost
  (GPT-2 decode 2.03 ms either way, 2026-11-13). Refs: I4.22.

## 2026-11-13 · encode-time audit across models · no change
- Result (Mac GPU): Qwen decode 0.256 ms per call (1.49 us per kernel), prefill 0.234, encoder 0.229; GPT-2 3.12 us per
  kernel, Kokoro 2.77 (MPS GEMMs 8.7-11.1 us each), ResNet-18 1.09; CPU sample of a decode loop: the main thread sits
  in the GPU waits. <= 2 % of every call and overlapped -> no rewrite; replace MPS GEMMs first if a model ever becomes
  encode-bound. Refs: I4.26.

## 2026-11-13 · where init time goes (load vs first call) + residency at load (`gpu.resident_at_load`) · kept (default on)
- Idea: guide "General init time optimization": work that belongs in init but runs in exec.
- Method: scratch init/measure_init.py (fresh processes: lk.load of a bake_init .lkm, first call, second call),
  CPU `sample` of an open-ended load + first-call loop, a Swift bench of residency commits on the mapped .lkm.
- Result before: load + create 45-68 ms, first call Qwen decode 285-314 ms (steady 9.5), GPT-2 decode 114-126 (3.7),
  Kokoro 138-144 (52.5). The sample: ~73 % of Qwen's first call is the residency-set commit of the wrapped weights.
  Swift bench over the 2.6 GB file: 1 / 8 / 64 / 400 buffers -> requestResidency 238-243 ms each: per byte (~10.8 GB/s
  wiring), not per buffer -> fewer / bigger wraps would not help.
- Change: `GpuContext::makeResident()` (commit the set + requestResidency + start the keep-alive window) at the end of
  `Executable::create`; setting `gpu.resident_at_load` (1 default, 0 = old behaviour).
- Result after (A B A B): Qwen load 304-318 ms / first call 48-49 ms (sum unchanged ~355), GPT-2 106 / 51-52 (sum
  ~158 vs ~170), Kokoro 91 / 92 (183 vs 190). The first call is now cheap; an app can load ahead of time.
- Remaining first-call cost (Qwen ~38 ms over steady): ~11 ms GPU wake (a tiny MNIST call first removes it), ~27 ms
  Qwen-specific once per process (later loads in the same process: 12-19 ms) -> likely JIT GPU-binary generation of its
  pipelines on first use (WWDC22 10102). Next: MTLBinaryArchive / Metal 4 archive for the pipelines.
- Refs: I4.37, src/runtime/gpu.cpp makeResident, docs/runtime.md settings table.

## 2026-11-13 · scratch / arena memory audit (I4.33) · kept: 3 fixes
- Method: per-model profile memory tables (plans, arena pools, allocations), all 11 models, Mac GPU.
- Found: (1) profiler: `memory_summary` summed plans sharing an arena pool (Kokoro reported 252 MB of arenas for 126 MB
  held) -> per pool max; (2) the 12-bit ops planned their f16 [N, K] unpack scratch (48 MB) in every decode call
  (M = 1 never unpacks) -> scratch shape `[dmin(M - 1, 1) * N, K]`: Qwen decode plan 48 -> 0.27 MiB, arena 80 -> 0.4 MB
  (decode-only processes; after a prefill the arena keeps prefill's size: it never shrinks); (3) arena 1.5x slack on
  the first allocation -> exact on the first allocation and the first regrowth, 1.5x only from the second regrowth.
- Result (arena held, MB): Qwen prefill 88 -> 56, Kokoro 126 -> 86, ResNet-18 18 -> 11, GPT-2 6.6 -> 4.2; e2e unchanged
  (Kokoro 48.9, Qwen prefill 155, ResNet 1.44, GPT-2 4.67 ms). Varying Kokoro lengths in one process: one-off
  regrowth spikes in the first pass (s28f 281 vs 262 ms once), identical afterwards.
- No kernel-internal allocations left on the hot paths: every model's only runtime alloc is its output.
- Refs: I4.33, src/runtime/executable.cpp (ArenaPool::grows), python/lokinfer/ops/f16_gpu.py `_w12_scratch`,
  python/lokinfer/prof/analysis.py memory_summary.

## 2026-11-13 · device-memory row-stride padding (I4.34) · bounded, not built
- Idea: power-of-two row strides (2048 / 4096 / 12288 halves) can make accesses collide (bank / channel conflicts);
  padding the leading dimension is the classic fix (CUDA / ROCm write-ups).
- Method: the real prefill GEMM `lk_f16o_gemm_{64x64,32x32}_nt` timed with lda = ldb = K + pad, ldd = N + pad, pad
  0 / 8 / 32 / 64 halves, 4 Qwen shapes x M = 401 / 2048, alternating x6 (scratch mg/padbench.swift).
- Result: pad 8 (16 B) +0.5 to +4 % everywhere; pad 32 / 64 within -0.3 / +0.4 % on 64x64, up to +2.3 % on 32x32
  (gate|up). No case faster than unpadded.
- Decision: no padding / alignment API. Retry only for a model with odd K (I2.7: misaligned K costs +3.5-8.7 %).

## 2026-11-13 · the ~27 ms once-per-process first-call cost (I4.39) · partly explained (closed below)
- After `gpu.resident_at_load`: Qwen decode first call 44-55 ms in a fresh process vs ~10 steady; a second model in
  the same process (same wrapped weights): 12-19 ms.
- Ruled out by measurement:
  - pipeline creation: 44 pipelines at load take 3.8 ms in total (temporary LOKINFER_DEBUG_PSO timing, reverted);
  - JIT / binary archive: Swift test on 4 Qwen kernels, fresh processes: an MTLBinaryArchive cuts creation 1.2-2.0 ->
    0.5 ms, but the first dispatch costs ~2 ms either way (first command buffer, not compilation);
  - GPU first touch of the resident weights: streaming the whole mapped 2.6 GB .lkm with the real GEMV: pass 1
    8.0-9.2 ms vs 6.8 ms after (+1.2-2.4 ms only);
  - the KV cache wrap: first call at C = 8 / 480 / 4096 (0.9 / 55 / 470 MB): 44-52 / 47-48 / 55 ms (no trend).
- Explained: ~11 ms GPU wake (a tiny MNIST call before it removes it) + ~2 ms first command buffer.
- Open: ~20-25 ms. Next: Instruments Metal System Trace of one fresh-process first call (GPU-side intervals: wake,
  residency, driver work), then decide. Scratch: init/firstuse, firsttouch, kvsize.

## 2026-11-13 · first-call cost found: driver wiring on first use (I4.39) · fix = warm-up call (phase 3)
- Method: `xcrun xctrace record --template "Metal System Trace" --launch -- python first_call_once.py` (load, 0.4 s
  idle, 4 calls 0.4 s apart), tables exported with `xctrace export --xpath` (metal-gpu-intervals,
  metal-driver-event-intervals, metal-application-command-buffer-submissions, metal-current-allocated-size). Note
  `prof-lokinfer trace` attaches after a warm-up, so it can't see a first call.
- Result: first call = the same 5 command buffers as later calls, GPU busy 18 ms (10 steady), but each waits 8-66 ms
  between commit and GPU start: driver "Wire Memory" at submit, 92 / 364 / 364 / 272 MiB (26-57 ms each), one chunk
  per command buffer. Not our allocations: allocated size stays 2.54 GiB through the call, and with
  resident_at_load = 0 the trace shows the weights' own wiring (~2.59 GB in 2-24 MiB pieces, at load time once
  resident_at_load = 1) plus the same four chunks.
- Tried, none moved the chunks (all reverted): 1 and 5 empty submits after requestResidency at load (each carries the
  sentinel dispatch; wired 12 MiB); weights read into anonymous memory instead of the file mmap; gpu.replay 0 / 1;
  weights in their own size-capped residency sets (5 % of recommendedMaxWorkingSetSize, MLX PR 4211 / slipstream PR 1:
  macOS 27 decides residency per set, and the first call's arena allocation commits the set mid-call; traced: same
  four chunks); a prior GPT-2 call in the process (Qwen first call 57-71 vs 66-73 ms).
- What works: one throwaway call on a C = 1 KV cache right after load (48-53 ms) -> the first real call 66-70 -> 12 ms
  (= any call after 0.4 s idle; steady back-to-back 9.3 ms). The cost belongs to the model's first use, not to its
  inputs.
- Decision: no generic runtime warm-up (it can't pick valid inputs: Kokoro's predicted-duration dim.read, index
  inputs); the phase-3 SpeechToText load makes the throwaway call (todo phase 3). Also seen: after 0.4 s idle any
  call is 12-17 ms, not 9.3 (GPU clock ramp; the keep-alive heartbeat only keeps residency).
- Retry only if: a Metal API / driver note explains the driver-internal wiring (ebiten issue 3866 saw ~443 MiB of
  driver-internal wiring for 256 MiB of textures on first use after idle), or the warm-up's load cost matters.
- Refs: I4.39; scratch init/first_call_once.py, first_call_dummy.py, xparse.py, fc*.trace, constsets/ (the reverted
  residency-set split); https://github.com/hajimehoshi/ebiten/issues/3866 , https://github.com/ml-explore/mlx/pull/4211 ,
  https://github.com/mzinner/slipstream/pull/1 , https://github.com/nace-ai/kapitsa/pull/206
- iPhone (I4.40, same day): no such cost; first call 34-52 ms vs 33-34 after any 0.4 s idle, and the warm-up makes the
  first real call slower (40.7 ms). The warm-up is macOS-only. Details: qwen3-asr-f16-iphone-gpu.md.

## 2026-11-14 · iPhone early-commit size (gpu.early_commit) · kept: 16 on iphone-gpu
- Idea: iPhone Qwen decode 30 s was 32.7 or 35.7 ms depending on the process, per-kernel GPU times identical.
  CB_TIMES (per-call command-buffer timestamps) showed a 2.4-3.4 ms GPU idle gap after the 2-kernel first buffer while
  the CPU encoded the remaining ~200 dispatches (encode ~2x slower in the slow processes). llama.cpp commits its first
  max(64, 10 % of nodes) nodes (ggml-metal-context.m:485).
- Method: bench/llama_compare/iphone_setting_ab.py, one process per variant, cooled 8 s per case, 2 rounds.
- Result: early 2 -> 0: decode 2 / 30 / 111 / 300 s -0.8 / -4.3 / -8.0 / -0.4 %, prefill 30 s -2.3 %; 0 -> 16 a further
  -0.9..-1.8 %; 8 shows the gap again, 32 / 64 slightly worse than 16. Mac (early 16 vs 2): within noise.
- Decision: iphone-gpu gpu.early_commit = 16; mac-gpu unchanged. Retry only if the dispatch count per step changes a
  lot (a new fusion level) or CB_TIMES shows a gap again.
- Refs: I4.50; runtime_options.json `_why_`; qwen3-asr-f16-iphone-gpu.md; beating-llama-cpp.md section 5.

## 2026-11-14 · replay (ICB) on the iPhone Qwen decode · rejected, bug I4.51
- Result: replay 1 decode -0.9 / -6.7 / -8.5 / -0.6 % (2 / 30 / 111 / 300 s) and e2e -51 %, but the greedy transcript
  diverged at token 2: the attention's host code reads pos (split sizing) at encode time; replay re-runs the recorded
  value. Replay eligibility must exclude graphs whose encode reads input values (I4.51, todo).
- Decision: replay stays off; any runtime A/B checks the transcript in the same run.

## 2026-11-14 · I4.54 replay done properly: replay-safe decode attention, then A/B · correct now, still slower
- Fix: `f16.attn_decode_pos_free` = 1: the decode attention's split count comes from the cache capacity and each split's
  size is computed on the GPU from pos (chunk = 0 in the params), so nothing encoded depends on pos. Tests: decode
  attention + qkv-opt variants (108 passed). Mac: replay = 1 + pos-free decodes the same greedy tokens as direct
  encoding (6 / 6 runs); replay without it diverges at the first replayed step; replay = 2 (private ICB copy) still
  diverges with it (separate bug, open, not needed).
- A/B (one process per variant, cooled): pos-free alone -0.4..+0.3 % (neutral, Mac and iPhone). Replay + pos-free:
  Mac decode +2.7..+4.7 %, iPhone decode +0.6..+1.3 %, iPhone e2e 5 / 30 s +0.7 / +0.5 %.
- Decision: replay stays off; pos-free stays an opt-in setting. With early commit 16 (iPhone) / commit growth (Mac)
  the CPU encode is already hidden, so replay only adds its ~1 us per command of indirect-execution GPU cost (P4).
  Retry only if a model becomes encode-bound (many tiny kernels) or Apple's ICB execution cost drops.
- Lesson: before debugging a "flaky" result, confirm the installed Python package was rebuilt after the C++ change
  (15 min lost to a stale install).

## 2026-11-15 · P1: weight blobs mapped MAP_SHARED instead of MAP_PRIVATE (load time) · kept
- Why: phase 3 perf audit (docs/impl-notes/phase3-perf-ideas.md P1). Research probe on this Mac: Metal's residency
  request over a 512 MiB real blob took 57-69 ms on a MAP_PRIVATE file mapping vs ~5 ms on MAP_SHARED. Online search
  found no published comparison of the two flags; closest data point: wired growth of a bytesNoCopy buffer over a whole
  model mmap (antirez/ds4 issue 638). Sources: geistlib issue 541, llama.cpp src/llama-mmap.cpp.
- Change: src/ir/binary.cpp mapFile: `MAP_SHARED` (still PROT_READ; blobs are replaced by atomic rename = a new inode,
  so a shared mapping never sees a file change).
- A/B (Mac M2 Max, Qwen3-ASR SpeechToText.load on the model folder, fresh process each, page cache warm, 8 runs each,
  under the bigmodel + macbench locks): load median 551.0 -> 214.1 ms (-61 %, includes the macOS warm-up pass); the
  first 2 s transcription after load unchanged (58.0 / 58.1 ms); process footprint unchanged (221-222 MB).
- iPhone: not measured yet (the user has the phone); to do when it is back.
