# GPU kernel files (kernels/gpu/<name>.metal) each model needs: the metallib of a LOKINFER_MODELS build holds only
# these. One list per model; a model missing here can't be selected (LOKINFER_MODELS=all builds every file).
# How a list is checked: build the subset metallib, run the model's GPU tests on it (LOKINFER_METALLIB=<subset>):
# a missing kernel fails with "missing GPU kernel function <name>"; then the output must be byte-identical to the
# all-models build (tests/python/test_models_subset.py).

# Kokoro-82M (Mac + iPhone GPU; checked 2026-12-08: 1.8 MB metallib vs 28.4 MB for all models).
set(LOKINFER_KERNELS_kokoro kokoro_tok kokoro_lc winograd gemm gemm_steel elementwise transpose vision)

# wav2vec2-base-960h CTC (Mac GPU; W2V port: list grows with the optimized kernels, subset check pending W2V.13).
set(LOKINFER_KERNELS_wav2vec2 wav2vec2_basic wav2vec2_opt gemm_steel kokoro_tok kokoro_lc elementwise)
