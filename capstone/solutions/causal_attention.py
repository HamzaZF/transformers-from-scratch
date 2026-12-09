"""Capstone part A: reference solution. Every line carries its tensor shape.

Symbols:  B batch size, T sequence length, C = d_model, h = n_head, d = C / h.
"""

import math

import torch
import torch.nn as nn


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_head: int, block_size: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_head == 0, "d_model must be divisible by n_head"
        self.n_head = n_head
        self.d_head = d_model // n_head
        self.w_q = nn.Linear(d_model, d_model)          # weight (C, C), bias (C,)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)
        # mask[i, j] = True when query i may attend to key j, i.e. j <= i  (lower triangle)
        mask = torch.tril(torch.ones(block_size, block_size, dtype=torch.bool))        # (T_max, T_max)
        self.register_buffer("mask", mask.view(1, 1, block_size, block_size), persistent=False)   # (1, 1, T_max, T_max)
        self.last_weights = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape                                                        # x: (B, T, C)
        h, d = self.n_head, self.d_head

        # 1) project, then split the last axis into heads and move the head axis next to the batch axis
        q = self.w_q(x).view(B, T, h, d).transpose(1, 2)                         # (B, T, C) -> (B, T, h, d) -> (B, h, T, d)
        k = self.w_k(x).view(B, T, h, d).transpose(1, 2)                         # (B, h, T, d)
        v = self.w_v(x).view(B, T, h, d).transpose(1, 2)                         # (B, h, T, d)

        # 2) one score per (query, key) pair per head, scaled by 1 / sqrt(d)
        scores = q @ k.transpose(-2, -1)                                         # (B, h, T, d) @ (B, h, d, T) -> (B, h, T, T)
        scores = scores / math.sqrt(d)                                           # (B, h, T, T)

        # 3) hide the future: -inf wherever key j > query i, BEFORE the softmax
        scores = scores.masked_fill(~self.mask[:, :, :T, :T], float("-inf"))     # mask (1, 1, T, T) broadcasts over B and h

        # 4) normalise over keys (the last axis): every row sums to 1
        weights = torch.softmax(scores, dim=-1)                                  # (B, h, T, T)
        self.last_weights = weights.detach()
        weights = self.attn_drop(weights)                                        # (B, h, T, T)

        # 5) weighted sum of values, then put the heads back side by side
        out = weights @ v                                                        # (B, h, T, T) @ (B, h, T, d) -> (B, h, T, d)
        out = out.transpose(1, 2).contiguous().view(B, T, C)                     # (B, T, h, d) -> (B, T, C)

        # 6) output projection
        return self.resid_drop(self.proj(out))                                   # (B, T, C)
