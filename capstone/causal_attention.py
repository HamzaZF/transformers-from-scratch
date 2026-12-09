"""Capstone part A: implement causal multi-head self-attention from this blank file.

Rules
  * Allowed: torch, torch.nn (Linear, Dropout, Module), math, and plain tensor
    operations (@, transpose, view, masked_fill, softmax, tril, ...).
  * Not allowed: nn.MultiheadAttention, F.scaled_dot_product_attention,
    nn.Transformer*, or importing from tfs.
  * Keep the parameter names below: the acceptance tests load reference weights
    into your module by name and compare outputs.

Check your work:
    python -m pytest capstone/test_causal_attention.py

When every test passes, write the shape of each intermediate tensor next to the
line that creates it, then compare with capstone/solutions/causal_attention.py.
"""

import math  # noqa: F401  (you will need it)

import torch  # noqa: F401
import torch.nn as nn


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention in which position t may attend only to positions <= t.

    Constructor arguments
        d_model     width of the residual stream
        n_head      number of heads; d_model must be divisible by it
        block_size  the longest sequence the module will ever see
        dropout     dropout probability for attention weights and for the output

    Required attributes (all nn.Linear(d_model, d_model) with bias):
        w_q, w_k, w_v   query, key and value projections
        proj            output projection

    forward(x)
        x: (B, T, d_model) with T <= block_size
        returns (B, T, d_model)

    Optional but useful: store the attention weights of the last call in
    self.last_weights with shape (B, n_head, T, T); one test uses it if present.
    """

    def __init__(self, d_model: int, n_head: int, block_size: int, dropout: float = 0.0):
        super().__init__()
        raise NotImplementedError("your turn: create w_q, w_k, w_v, proj, the dropouts and the causal mask")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("your turn")
