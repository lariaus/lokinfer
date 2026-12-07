"""Llama 3 Q8_0 GGUF port (docs/impl-notes/llama3-gguf-port-plan.md): bartowski's Meta-Llama-3.1-8B-Instruct-Q8_0.gguf
on the Mac GPU (8B), goldens from `python -m models.llama3.goldens 8b --format q8_0` (float64 on the exact dequantized
weights; torch f16 on the f16-rounded dequant). The 8-bit port's rules and checks (tests/models/test_llama3.py), in its
own module so two 8B weight sets are never alive together (module-scoped fixtures). Basic variant: every weight
through dequant_q80; opt: the fused *_q80_opt ops on the folded file; the token-io decode graph (certified head)."""
import pytest

from test_llama3 import GPU_TARGET, M, _check_logit_bounds, _check_tokens, _golden, slow

# the 8B is the Mac target (the phone holds the 1B; 2026-12-07 phone release tier: TestF16_8B hit the GPU watchdog)
pytestmark = pytest.mark.local_only

SIZE = "8b-q8_0"


@pytest.fixture(scope="class")
def gen_basic():
    # class scope: freed before the opt fixtures exist (one weight set at a time; docs/todo.md: an opt graph built
    # while a basic one is alive returned all-zero logits on the 8-bit port, 2026-11-17, open)
    try:
        sd = M.load_weights_gguf(SIZE)
    except Exception as e:  # no checkpoint in the HF cache
        pytest.skip(f"no Q8_0 GGUF fold: {e}")
    gen = M.build_generate(sd, SIZE, "gpu", "basic", options=M.runtime_options(GPU_TARGET))
    yield gen
    del gen, sd
    import gc
    gc.collect()


@pytest.mark.own_process
class TestQ80Basic:
    @pytest.mark.parametrize("case", [pytest.param(c, marks=slow) for c in ("short", "medium")])
    def test_8b_q80_basic_greedy(self, gen_basic, case):
        g = _golden(SIZE, case)
        ids = g["prompt"]
        toks = M.greedy(gen_basic, ids, len(g["tokens"]), kv=M.kv_cache(SIZE, len(ids) + len(g["tokens"]), "gpu"))
        _check_tokens(toks, g, f"{SIZE} basic {case}")

    @pytest.mark.parametrize("case", [pytest.param("short", marks=slow)])
    def test_8b_q80_basic_logit_bounds(self, gen_basic, case):
        _check_logit_bounds(gen_basic, SIZE, case)


@pytest.fixture(scope="module")
def sd_opt():
    try:  # ONE load per module: graphs built from the same arrays share one GPU copy of the weights
        return M.load_weights_gguf(SIZE)
    except Exception as e:
        pytest.skip(f"no Q8_0 GGUF fold: {e}")


@pytest.fixture(scope="module")
def gen_opt(sd_opt):
    return M.build_generate(sd_opt, SIZE, "gpu", "opt", options=M.runtime_options(GPU_TARGET))


@pytest.fixture(scope="module")
def dec_opt(sd_opt):
    return M.build_generate(sd_opt, SIZE, "gpu", "opt", options=M.runtime_options(GPU_TARGET), token_io=True)


@pytest.mark.own_process
@pytest.mark.parametrize("case", [pytest.param(c, marks=slow) for c in ("short", "medium")])
def test_8b_q80_opt_greedy(gen_opt, case):
    g = _golden(SIZE, case)
    ids = g["prompt"]
    toks = M.greedy(gen_opt, ids, len(g["tokens"]), kv=M.kv_cache(SIZE, len(ids) + len(g["tokens"]), "gpu"))
    _check_tokens(toks, g, f"{SIZE} opt {case}")


@pytest.mark.own_process
@pytest.mark.parametrize("case", [pytest.param("short", marks=slow)])
def test_8b_q80_opt_logit_bounds(gen_opt, case):
    _check_logit_bounds(gen_opt, SIZE, case)


@pytest.mark.own_process
@pytest.mark.parametrize("case", [pytest.param(c, marks=slow) for c in ("short", "medium")])
def test_8b_q80_token_io_decode(gen_opt, dec_opt, case):
    # the token-in / token-out decode graph: dense Q8_0 head + argmax (LLAMA3_Q80_CERT_HEAD=1: the certified head)
    g = _golden(SIZE, case)
    ids = g["prompt"]
    toks = M.greedy_dec(gen_opt, dec_opt, ids, len(g["tokens"]), kv=M.kv_cache(SIZE, len(ids) + len(g["tokens"]), "gpu"))
    _check_tokens(toks, g, f"{SIZE} token-io {case}")
