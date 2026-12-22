"""Text-layer sampler + stop strings (details doc "The Sampler" §8, "General guidelines for writing tests" -> Sampler,
Streaming / stop tests). Exact unit cases (llama.cpp's toy table, HF's warper cases), a chi-square of the draws against
the chain's exact distribution, seed determinism, and the stop matcher's edge cases. The model-level sampled / stop
runs are in tests/models/test_llama3_e2e.py."""
import math

import numpy as np
import pytest

P4 = [0.1, 0.2, 0.3, 0.4]


def _C():
    from lokinfer import _lokinfer as C
    return C.text


def _dist(logits, **kw):
    return dict(_C().sampling_distribution([float(x) for x in logits], **kw))


def _logp(p):
    return [math.log(x) for x in p]


@pytest.mark.parametrize("kw, want", [
    ({"top_k": 3}, {1: 2 / 9, 2: 3 / 9, 3: 4 / 9}),                     # llama.cpp: {0.44444, 0.33333, 0.22222}
    ({"top_k": 0}, {0: 0.1, 1: 0.2, 2: 0.3, 3: 0.4}),                  # top-k 0: off
    ({"top_p": 0.7}, {2: 3 / 7, 3: 4 / 7}),                           # {0.571429, 0.428571}: the crossing token kept
    ({"top_p": 0.8}, {1: 2 / 9, 2: 3 / 9, 3: 4 / 9}),
    ({"min_p": 0.26}, {1: 2 / 9, 2: 3 / 9, 3: 4 / 9}),
    ({"min_p": 0.49}, {1: 2 / 9, 2: 3 / 9, 3: 4 / 9}),
    ({"min_p": 0.51}, {2: 3 / 7, 3: 4 / 7}),
    ({"min_p": 0.74}, {2: 3 / 7, 3: 4 / 7}),
    ({"min_p": 0.76}, {3: 1.0}),
])
def test_llama_cpp_toy_table(kw, want):
    got = _dist(_logp(P4), temperature=1.0, **kw)
    assert got.keys() == want.keys()
    for k in want:
        assert abs(got[k] - want[k]) < 1e-5


def test_greedy_is_first_argmax():
    assert _C().sample_token([1.0, 3.0, 3.0, 2.0], temperature=0.0) == 1
    assert _dist([1.0, 3.0, 3.0, 2.0], temperature=0.0) == {1: 1.0}


def test_hf_top_p_case():
    got = _dist(_logp([0.3, 0.1, 0.1, 0.5]), temperature=1.0, top_p=0.8)  # HF test_logits_process: keeps {0.3, 0.5}
    assert set(got) == {0, 3}


def test_temperature_first():
    """Temperature before top-p (HF / vLLM order): a hotter distribution widens the nucleus."""
    cold = _dist(_logp(P4), temperature=0.5, top_p=0.7)
    hot = _dist(_logp(P4), temperature=2.0, top_p=0.7)
    assert len(hot) > len(cold)


def test_repetition_penalty_sign_aware():
    """CTRL / HF: positive logits divided, negative multiplied, once per distinct token of the history."""
    logits = [2.0, -2.0, 0.5, 0.0]
    base = _dist(logits, temperature=1.0)
    pen = _dist(logits, temperature=1.0, repetition_penalty=2.0, history=[0, 1, 0])
    # token 0: 2.0 -> 1.0, token 1: -2.0 -> -4.0
    z = math.exp(1.0) + math.exp(-4.0) + math.exp(0.5) + 1.0
    assert abs(pen[0] - math.exp(1.0) / z) < 1e-9 and abs(pen[1] - math.exp(-4.0) / z) < 1e-9
    assert pen[0] < base[0] and pen[1] < base[1]


def test_banned_tokens_never_sampled():
    logits = [0.0, -math.inf, 0.0, -math.inf]
    seen = {_C().sample_token(logits, temperature=1.0, seed=7, position=p) for p in range(200)}
    assert seen == {0, 2}


def test_seed_determinism():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=500).astype(np.float32).tolist()
    a = [_C().sample_token(logits, temperature=1.0, top_p=0.95, seed=42, position=p) for p in range(64)]
    b = [_C().sample_token(logits, temperature=1.0, top_p=0.95, seed=42, position=p) for p in range(64)]
    c = [_C().sample_token(logits, temperature=1.0, top_p=0.95, seed=43, position=p) for p in range(64)]
    assert a == b and a != c
    assert len(set(a)) > 10, "noise must vary with the position (not the same u at every step)"


@pytest.mark.parametrize("kw", [{"temperature": 1.0}, {"temperature": 0.7, "top_k": 12}, {"temperature": 1.3, "top_p": 0.9},
                                {"temperature": 1.0, "min_p": 0.1}])
def test_distribution_chi_square(kw):
    """Draws (seeded, positions 0..N-1) vs the chain's exact distribution: chi-square p > 1e-4, and zero draws outside
    the support. N = 40000 resolves ~0.5-point shifts on mid-probability bins."""
    from scipy.stats import chisquare
    rng = np.random.default_rng(1)
    logits = (rng.normal(size=32) * 1.5).astype(np.float32).tolist()
    want = _dist(logits, **kw)
    n = 40000
    counts = {}
    for p in range(n):
        t = _C().sample_token(logits, seed=1234, position=p, **kw)
        counts[t] = counts.get(t, 0) + 1
    assert set(counts) <= set(want), "a token outside the support was drawn"
    ids = sorted(want)
    obs = np.array([counts.get(i, 0) for i in ids], float)
    exp = np.array([want[i] * n for i in ids])
    assert chisquare(obs, exp).pvalue > 1e-4


@pytest.mark.parametrize("pats, chunks, want_out, want_match", [
    (["ab"], ["a", "a", "b"], "a", 0),                  # held 'a' released when ruled out; cut before the 2nd 'a'
    (["stop"], ["hello st", "op world"], "hello ", 0),  # match spanning two chunks
    (["END"], ["no match here"], "no match here", -1),
    ([], ["anything"], "anything", -1),                 # no pattern: no hold-back at all
    (["xyz", "yz"], ["axyz"], "a", 0),                  # same end: the earliest start (longest) wins
    (["bc", "abcd"], ["abc"], "a", 0),                  # the match completing first wins
    (["é!"], ["caf", "é!", "x"], "caf", 0),             # multi-byte pattern
])
def test_stop_matcher(pats, chunks, want_out, want_match):
    out, m = _C().stop_match(pats, chunks)
    assert "".join(out) == want_out and m == want_match


def test_stop_matcher_no_holdback_without_patterns():
    out, _ = _C().stop_match([], ["a", "b", "c"])
    assert out[:3] == ["a", "b", "c"]


def test_stop_matcher_include_match():
    out, m = _C().stop_match(["</s>"], ["x</", "s>y"], True)
    assert "".join(out) == "x</s>" and m == 0


@pytest.mark.parametrize("temperature", [1.0, 0.6])
def test_min_p_large_vocab_support_matches_numpy(temperature):
    """min_p without top_p over a model-size vocabulary (the logit pre-filter path, 12-22): the support is exactly the
    tokens with p_i >= min_p * p_max (numpy, fp64), and every draw lands in it."""
    rng = np.random.default_rng(1)
    logits = (rng.normal(size=262144) * 3).astype(np.float32)
    logits[7] = 25.0  # a clear top token, as a model's
    logits[11:40] = 24.0 - np.arange(29, dtype=np.float32) * 0.25  # a spread of near candidates around the cut
    l = logits.astype(np.float64) / temperature
    pr = np.exp(l - l.max())
    want = set(np.nonzero(pr >= 0.005 * pr.max())[0].tolist())
    got = _dist(logits.tolist(), temperature=temperature, min_p=0.005)
    assert set(got) == want
    draws = {_C().sample_token(logits.tolist(), temperature=temperature, min_p=0.005, seed=5, position=p)
             for p in range(300)}
    assert draws <= want and len(draws) > 1
