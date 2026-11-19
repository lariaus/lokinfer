# Research: register count, spills, occupancy and max threads per threadgroup (2026-11-11, I4.19 / I4.20)

> Profiling tools: `tools/prof-lokinfer` (Rust) is the profiler; `tools/prof-lokinfer-legacy` is the Python tool it replaced (the same commands and run format, kept as the reference of the parity tests); see [docs/profiling.md](../profiling.md) "Two profilers".

## Native AGX code from the command line (verified on the M2 Max, `applegpu_g14s`, Metal toolchain 27.2)

1. `xcrun metal -c k.metal -o k.air && xcrun metallib k.air -o k.metallib`
2. A pipeline script `p.mtlp-json` (`label` is required):
   `{"libraries":{"paths":[{"label":"lib","path":"k.metallib"}]},"pipelines":{"compute_pipelines":[{"compute_function":"alias:lib#KERNEL"}]}}`
3. `$(dirname $(xcrun -f metal))/metal-tt -arch applegpu_g14s -platform_version macos 27.0 27.0 k.metallib p.mtlp-json -o k.bin`
   (`-platform_version` is required, else "AIR version 2.9 is bigger than the target's 2.6"; `applegpu-nt -archs`
   lists every target incl. the iPhone ones; the device's name is `MTLDevice.architecture.name`).
4. `metal-source --extract=raw --flatbuffers=json -o=ext k.bin`: one Mach-O per pipeline (`__TEXT,__text` = native
   code, plus `__GPU_METADATA` / `__GPU_STATS_MD` / `__GPU_REMARKS_MD`, undocumented flatbuffers) and a `.airp-json`
   with `max_total_threads_per_threadgroup`. `metal-objdump -d` has no AGX printer.
5. Disassemble with [dougallj/applegpu](https://github.com/dougallj/applegpu) (`compiler_explorer.py k.bin` reads
   metal-tt output directly).
6. Registers = highest `rN` + 1 (32-bit; `rNl` / `rNh` halves; max r127); spills = `stack_store` / `stack_load`.

Runtime: `MTLComputePipelineState.maxTotalThreadsPerThreadgroup` is a register-use proxy on Apple 7 / 8 (the default
limit derives from registers). Counter sets on the M2 Max expose only timestamps; occupancy / limiters come from
`xctrace record --instrument "Metal GPU Counters"` (Compute Occupancy, ALU / Buffer / LLC limiters, bandwidth;
export the `gpu-counter-value` table with a narrow filter: a 4 s run exported in full exceeded 1 GB).

## Numbers

Half-registers vs max threads per threadgroup ([Rosenzweig, M1](https://alyssarosenzweig.ca/blog/asahi-gpu-part-3.html)),
matched exactly on the M2 Max: <= 104 -> 1024, 112 -> 896, 120-128 -> 832, 136 -> 768, 144 -> 704, 152-160 -> 640,
168-184 -> 576, 192-208 -> 512, 216-232 -> 448, 240-256 -> 384.
Measured: a kernel with 64 live floats compiles to r86 (174 halves, 0 spills, max 576 threads); with
`[[max_total_threads_per_threadgroup(1024)]]` r51 (104 halves) and 166 spill ops. 128 live floats: r127 + 136 spill
ops at the default (384), 455 at 1024.
Apple family 9+ (M3, A17 and later, so our Apple10 iPhone) allocates registers dynamically
([tech talk 111375](https://developer.apple.com/videos/play/tech-talks/111375)): the table applies to the M2 Max
only; on the iPhone Compute Occupancy is the signal.

## maxTotalThreadsPerThreadgroup as a knob

It is the register budget: a lower maximum lets the compiler use more registers per thread
([Metal.jl 1007](https://github.com/JuliaGPU/Metal.jl/pull/1007); Apple: attribute and descriptor value must match,
[docs](https://developer.apple.com/documentation/metal/mtlcomputepipelinedescriptor/maxtotalthreadsperthreadgroup)).
MLX sets the attribute to exactly its launch size (`WM*WN*32` in steel GEMM / attention / conv, `BM*BN*32` in gemv,
e.g. [steel_gemm_fused.h](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_fused.h)).
Correctness: a pipeline can compile to a lower limit than the launch size ([omlx 4063](https://github.com/jundot/omlx/pull/4063):
896 vs 1024 launched -> wrong output on M1 Max).

## To build (ranked)

1. Static per-kernel report in prof-lokinfer: metal-tt -> metal-source -> applegpu: registers, spill ops, instruction
   count; the pipeline's max threads vs our launch size (error when below).
2. `max_total_threads_per_threadgroup` as a tune axis tied to the launch size ({launch, 2x, 1024}), keep spill-free
   variants or rank by time.
3. xctrace counter capture (occupancy, limiters) per case: the main occupancy signal on the iPhone.
