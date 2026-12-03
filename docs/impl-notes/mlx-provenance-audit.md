# MLX-derived code in lokinfer: audit (2026-12-03)

User rule (2026-12-01, tightened 2026-12-03): lokinfer ships NO vendored / ported / copied MLX code and runs none, not
even in experiments or as an in-process baseline. Own code that uses MLX's techniques is allowed and wanted (user,
2026-12-03: "taking inspiration from MLX is ok, that's exactly what I want you to do"; "What I don't want is you calling
MLX kernels directly"). Forbidden = MLX's own kernel code (vendored headers / copied bodies) called by lokinfer. Our own kernels must replace each one AND beat the reference engines (MLX
Swift / mlx-lm / llama.cpp / Core AI, measured as external processes). Nothing below counts as done while it is the
default anywhere.

Found by `grep -iE "ported from mlx|vendored|steel|MIT"` over kernels/gpu (2026-12-03):

| File | What | Where it is a default |
|---|---|---|
| kernels/gpu/gemm_steel.metal, lk_steel_mix.h, third_party/mlx_steel | GEMMs on vendored MLX steel BlockLoader / BlockMMA | Mac f16 GEMMs (Llama 8B prefill) |
| kernels/gpu/f16_attn_steel.metal | vendored MLX steel `attention` | Mac prefill attention |
| kernels/gpu/f16_tensor.metal (head) | OWN tensor-op GEMMs, structure inspired by MLX's NAX GEMM: ALLOWED (verify no copied code) | every iPhone prefill GEMM |
| kernels/gpu/f16_tensor.metal (thin, ~L2520) | OWN code re-implementing MLX steel_gemm_thin_nax's design: ALLOWED | iPhone GEMMs with <= 128 rows |
| kernels/gpu/f16_attn_nax.metal | vendored MLX `attention_nax` | iPhone long-chunk attention (f16.attn_nax 1) |
| kernels/gpu/f16_gemm_mlxnax.metal | vendored MLX NAX GEMM | experiment only (opt-in) -> delete |
| kernels/gpu/kokoro_lc.metal | MLX steel_conv body | Kokoro conv (not Llama) |
| kernels/gpu/f16_fused.metal (~L4714) | steel GEMMs with an int8 loader | Llama 8-bit ports |

Own replacements so far (2026-12-03): Mac own GEMM set (f16_gemm_own.metal) = parity with steel at the forward pass,
plain 64x64 1-4 % behind per op; Mac own attention v1 (f16_attn_own.metal) 6-8 % behind; iPhone own 4-head-packed short
attention (xpack, chunks <= 128) is the default for short chunks. Everything else above: no own replacement yet.

Forbidden (MLX kernel code called directly) -> must be replaced by own kernels that beat the references: gemm_steel.metal +
lk_steel_mix.h + third_party/mlx_steel (Mac GEMMs), f16_attn_steel.metal (Mac attention), f16_attn_nax.metal (iPhone
long-chunk attention), f16_gemm_mlxnax.metal (experiment; delete), kokoro_lc.metal steel_conv body, 8-bit steel GEMMs.
