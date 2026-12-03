// Conv proof benchmarks (M2) shared by the Mac CLI (lokinfer-bench-conv) and
// the iOS test host (`--bench conv`). Kokoro rand510 generator shapes.
#pragma once

#include <string>

namespace lk::bench {

// CPU: time-tiled im2col over N single-threaded Accelerate streams (the M2 CPU winner).
// GPU: none since 2026-12-03 (the vendored MLX conv was removed; lokinfer's own conv is
// timed through prof-lokinfer). Prints one line per case and checks every result against
// a direct computation. `metallib`: path of the bench metallib.
void runConvBench(const std::string& metallib, bool cpu, bool gpu);

// CPU tuning sweep: tile x streams (raw threads) and the runtime thread pool.
void runConvTune();

}  // namespace lk::bench
