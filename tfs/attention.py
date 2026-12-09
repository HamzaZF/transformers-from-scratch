"""Attention, written out explicitly (Vaswani et al. 2017, section 3.2).

Mask convention used everywhere in this project: a boolean tensor where
``True`` means "this query MAY attend to this key". That is the same
convention as ``torch.nn.functional.scaled_dot_product_attention`` and the
opposite of ``nn.MultiheadAttention``'s ``attn_mask``.
"""

from __future__ import annotations

import math
from typing import NamedTuple, Optional

import torch
import torch.nn as nn
from torch import Tensor


class AttentionSteps(NamedTuple):
    """Every intermediate tensor of one scaled dot-product attention call."""

    raw: Tensor      # Q K^T                      (..., T_q, T_k)
    scaled: Tensor   # Q K^T / sqrt(d_k)          (..., T_q, T_k)
    masked: Tensor   # scaled, -inf where masked  (..., T_q, T_k)
    weights: Tensor  # softmax over keys          (..., T_q, T_k)
    output: Tensor   # weights @ V                (..., T_q, d_v)


# region: sdpa
def scaled_dot_product_attention(
    q: Tensor, k: Tensor, v: Tensor, mask: Optional[Tensor] = None
) -> AttentionSteps:
    """Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V     (paper eq. 1)

    q:    (..., T_q, d_k)   one query vector per output position
    k:    (..., T_k, d_k)   one key vector per input position
    v:    (..., T_k, d_v)   one value vector per input position
    mask: broadcastable to (..., T_q, T_k), True = may attend
    """
    d_k = q.size(-1)
    raw = q @ k.transpose(-2, -1)            # (..., T_q, T_k): entry [i, j] = q_i . k_j
    scaled = raw / math.sqrt(d_k)            # keep the variance of the scores near 1
    masked = scaled if mask is None else scaled.masked_fill(~mask, float("-inf"))
    weights = torch.softmax(masked, dim=-1)  # normalise over KEYS: every row sums to 1
    output = weights @ v                     # (..., T_q, d_v): row i = sum_j w_ij * v_j
    return AttentionSteps(raw, scaled, masked, weights, output)
# endregion: sdpa


# region: mha
class MultiHeadAttention(nn.Module):
    """Multi-head attention (paper section 3.2.2).

    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O
    head_i             = Attention(Q W_i^Q, K W_i^K, V W_i^V)

    The h per-head projection matrices W_i^Q (each d_model x d_k) are stored
    side by side as the columns of ONE d_model x d_model matrix, so a single
    matrix product computes all heads at once; ``view`` + ``transpose`` then
    cuts the result into heads.
    """

    def __init__(self, d_model: int, n_heads: int, bias: bool = False):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads            # d_k = d_v = d_model / h
        self.w_q = nn.Linear(d_model, d_model, bias=bias)
        self.w_k = nn.Linear(d_model, d_model, bias=bias)
        self.w_v = nn.Linear(d_model, d_model, bias=bias)
        self.w_o = nn.Linear(d_model, d_model, bias=bias)

    def split_heads(self, x: Tensor) -> Tensor:
        """(B, T, d_model) -> (B, h, T, d_k)"""
        B, T, _ = x.shape
        return x.view(B, T, self.n_heads, self.d_k).transpose(1, 2)

    def merge_heads(self, x: Tensor) -> Tensor:
        """(B, h, T, d_k) -> (B, T, d_model)"""
        B, _, T, _ = x.shape
        return x.transpose(1, 2).contiguous().view(B, T, self.d_model)

    def forward(
        self, query: Tensor, key: Tensor, value: Tensor, mask: Optional[Tensor] = None
    ) -> tuple[Tensor, Tensor]:
        """query: (B, T_q, d_model); key, value: (B, T_k, d_model)
        mask: broadcastable to (B, h, T_q, T_k), True = may attend
        returns (output (B, T_q, d_model), weights (B, h, T_q, T_k))
        """
        q = self.split_heads(self.w_q(query))    # (B, h, T_q, d_k)
        k = self.split_heads(self.w_k(key))      # (B, h, T_k, d_k)
        v = self.split_heads(self.w_v(value))    # (B, h, T_k, d_k)
        steps = scaled_dot_product_attention(q, k, v, mask)   # output: (B, h, T_q, d_k)
        out = self.w_o(self.merge_heads(steps.output))        # (B, T_q, d_model)
        return out, steps.weights
# endregion: mha
