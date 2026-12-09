"""Decoding: greedy, temperature, top-k, top-p."""

import math

import pytest
import torch

from tfs.gpt.sampling import sample_next, top_k_filter, top_p_filter

PROBS = torch.tensor([[0.5, 0.3, 0.15, 0.05]])
LOGITS = PROBS.log()


def kept(filtered: torch.Tensor) -> list[int]:
    return torch.isfinite(filtered[0]).nonzero().flatten().tolist()


def test_greedy_is_argmax():
    assert sample_next(LOGITS, greedy=True).tolist() == [[0]]
    shuffled = LOGITS[:, [2, 0, 3, 1]]
    assert sample_next(shuffled, greedy=True).tolist() == [[1]]


def test_top_k_keeps_exactly_k():
    assert kept(top_k_filter(LOGITS, 2)) == [0, 1]
    assert kept(top_k_filter(LOGITS, 1)) == [0]
    assert kept(top_k_filter(LOGITS, 99)) == [0, 1, 2, 3]


def test_top_p_keeps_the_smallest_sufficient_set():
    assert kept(top_p_filter(LOGITS, 0.5)) == [0]              # 0.5 alone reaches 0.5
    assert kept(top_p_filter(LOGITS, 0.6)) == [0, 1]           # need 0.5 + 0.3
    assert kept(top_p_filter(LOGITS, 0.8)) == [0, 1]           # exactly 0.8
    assert kept(top_p_filter(LOGITS, 0.9)) == [0, 1, 2]
    assert kept(top_p_filter(LOGITS, 1.0)) == [0, 1, 2, 3]
    assert kept(top_p_filter(LOGITS, 1e-9)) == [0]             # never empty
    assert kept(top_p_filter(LOGITS[:, [3, 2, 1, 0]], 0.6)) == [2, 3]   # works in any vocabulary order


def test_temperature_reshapes_the_distribution():
    for T in (0.5, 1.0, 2.0):
        p = torch.softmax(LOGITS / T, dim=-1)[0]
        expected = PROBS[0] ** (1 / T) / (PROBS[0] ** (1 / T)).sum()     # p_i^(1/T), renormalised
        assert torch.allclose(p, expected, atol=1e-6)
    entropy = lambda p: -(p * p.log()).sum().item()
    assert entropy(torch.softmax(LOGITS / 0.5, -1)[0]) < entropy(PROBS[0]) < entropy(torch.softmax(LOGITS / 2.0, -1)[0])


def test_sampling_follows_the_probabilities():
    g = torch.Generator().manual_seed(0)
    n = 20000
    draws = sample_next(LOGITS.expand(n, -1), generator=g).flatten()
    freq = torch.bincount(draws, minlength=4).float() / n
    assert torch.allclose(freq, PROBS[0], atol=0.015)
    # with top_k = 2 only tokens 0 and 1 appear, in ratio 0.5 : 0.3
    draws = sample_next(LOGITS.expand(n, -1), top_k=2, generator=g).flatten()
    assert set(draws.tolist()) == {0, 1}
    assert (draws == 0).float().mean().item() == pytest.approx(0.5 / 0.8, abs=0.015)


def test_low_temperature_approaches_greedy():
    g = torch.Generator().manual_seed(0)
    draws = sample_next(LOGITS.expand(500, -1), temperature=0.05, generator=g)
    assert (draws == 0).all()
    assert math.isclose(torch.softmax(LOGITS / 0.05, -1)[0, 0].item(), 1.0, abs_tol=1e-4)
