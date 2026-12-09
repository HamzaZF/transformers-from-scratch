"""Decoding strategies: how to turn a row of logits into the next token."""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor


# region: filters
def top_k_filter(logits: Tensor, k: int) -> Tensor:
    """Keep the k largest logits per row; set the rest to -inf.  logits: (B, V)"""
    k = min(k, logits.size(-1))
    kth_largest = torch.topk(logits, k, dim=-1).values[..., -1, None]    # (B, 1)
    return logits.masked_fill(logits < kth_largest, float("-inf"))


def top_p_filter(logits: Tensor, p: float) -> Tensor:
    """Nucleus sampling: keep the smallest set of tokens whose total probability
    is at least p (always at least one token); set the rest to -inf."""
    sorted_logits, order = torch.sort(logits, dim=-1, descending=True)
    probs = torch.softmax(sorted_logits, dim=-1)
    mass_before = probs.cumsum(dim=-1) - probs          # probability of all tokens ranked above this one
    remove_sorted = mass_before >= p                    # the nucleus is already full before this token
    remove = torch.zeros_like(remove_sorted).scatter(-1, order, remove_sorted)   # back to vocabulary order
    return logits.masked_fill(remove, float("-inf"))
# endregion: filters


# region: sample_next
def sample_next(logits: Tensor, *, temperature: float = 1.0, top_k: Optional[int] = None, top_p: Optional[float] = None,
                greedy: bool = False, generator: Optional[torch.Generator] = None) -> Tensor:
    """logits: (B, V) raw scores for the next token. Returns (B, 1) token ids.

    greedy       argmax: deterministic, the limit of temperature -> 0
    temperature  divide the logits by T before the softmax: T < 1 sharpens, T > 1 flattens
    top_k        sample only among the k most likely tokens
    top_p        sample only among the smallest set of tokens with total probability >= p
    """
    if greedy:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k is not None:
        logits = top_k_filter(logits, top_k)
    if top_p is not None:
        logits = top_p_filter(logits, top_p)
    probs = torch.softmax(logits, dim=-1)               # -inf logits become probability 0
    return torch.multinomial(probs, num_samples=1, generator=generator)
# endregion: sample_next
