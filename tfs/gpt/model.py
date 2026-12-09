"""A decoder-only Transformer language model, written with basic PyTorch layers.

This file stands on its own: nn.Linear, nn.Embedding, nn.LayerNorm, nn.Dropout
and explicit tensor operations for attention. No nn.MultiheadAttention, no
nn.TransformerDecoder.

What changes relative to the 2017 translation model (tfs/paper/model.py):

  removed   the encoder, and with it the cross-attention sub-layer of every block
  kept      masked (causal) self-attention, the feed-forward network, residuals
  changed   sinusoidal positions  -> learned position embeddings   (GPT-1, GPT-2)
            post-norm             -> pre-norm + one final LayerNorm (GPT-2)
            ReLU                  -> GELU                           (GPT-1, GPT-2)
            two token streams     -> one stream; the label is the same text shifted by one
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from tfs.gpt.sampling import sample_next


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 64     # context length: the most tokens the model can see at once
    n_layer: int = 2
    n_head: int = 2
    d_model: int = 64
    dropout: float = 0.1
    bias: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


# region: causal_attention
class CausalSelfAttention(nn.Module):
    """Multi-head self-attention where position t may only read positions <= t."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.d_head = cfg.d_model // cfg.n_head
        self.w_q = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)
        self.w_k = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)
        self.w_v = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)
        # lower-triangular (T, T): mask[i, j] is True when query i may attend to key j
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool))
        self.register_buffer("mask", mask.view(1, 1, cfg.block_size, cfg.block_size), persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        B, T, C = x.shape                                                   # (batch, time, d_model)
        q = self.w_q(x).view(B, T, self.n_head, self.d_head).transpose(1, 2)   # (B, h, T, d_head)
        k = self.w_k(x).view(B, T, self.n_head, self.d_head).transpose(1, 2)   # (B, h, T, d_head)
        v = self.w_v(x).view(B, T, self.n_head, self.d_head).transpose(1, 2)   # (B, h, T, d_head)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)         # (B, h, T, T)
        scores = scores.masked_fill(~self.mask[:, :, :T, :T], float("-inf"))   # hide the future
        weights = torch.softmax(scores, dim=-1)                             # each row sums to 1 over keys
        weights = self.attn_drop(weights)

        out = weights @ v                                                   # (B, h, T, d_head)
        out = out.transpose(1, 2).contiguous().view(B, T, C)                # merge heads -> (B, T, d_model)
        return self.resid_drop(self.proj(out))
# endregion: causal_attention


# region: mlp
class MLP(nn.Module):
    """Position-wise feed-forward network: d_model -> 4 d_model -> d_model, with GELU."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.d_model, 4 * cfg.d_model, bias=cfg.bias)
        self.proj = nn.Linear(4 * cfg.d_model, cfg.d_model, bias=cfg.bias)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.drop(self.proj(F.gelu(self.fc(x))))
# endregion: mlp


# region: block
class Block(nn.Module):
    """Pre-norm block: the residual stream x is never normalised in place.
    Compare DecoderLayer in tfs/paper/model.py: post-norm, and one more sub-layer."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = MLP(cfg)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.ln1(x))     # sub-layer 1: causal self-attention
        x = x + self.mlp(self.ln2(x))      # sub-layer 2: feed-forward
        return x                           # (no cross-attention: there is no encoder)
# endregion: block


# region: gpt
class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)     # token id  -> vector
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model)     # position  -> vector (learned)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.d_model)                        # final norm, needed because blocks are pre-norm
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight                    # weight tying, as in the 2017 paper (section 3.4)
        self.apply(self._init_weights)
        for name, p in self.named_parameters():                      # GPT-2: scale residual-branch outputs by 1/sqrt(N)
            if name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, idx: Tensor, targets: Optional[Tensor] = None) -> tuple[Tensor, Optional[Tensor]]:
        """idx: (B, T) token ids. targets: (B, T) the same text shifted left by one.
        Returns logits (B, T, vocab_size) and, if targets are given, the mean cross-entropy."""
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"sequence length {T} exceeds block_size {self.cfg.block_size}"
        pos = torch.arange(T, device=idx.device)                     # (T,)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))         # (B, T, d_model)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))                          # (B, T, vocab_size): raw scores
        loss = None
        if targets is not None:
            # cross_entropy takes RAW logits and applies log-softmax itself
            loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
        return logits, loss
# endregion: gpt

    # region: generate
    @torch.no_grad()
    def generate(self, idx: Tensor, max_new_tokens: int, *, temperature: float = 1.0, top_k: Optional[int] = None,
                 top_p: Optional[float] = None, greedy: bool = False, generator: Optional[torch.Generator] = None) -> Tensor:
        """Append max_new_tokens tokens to idx (B, T), one at a time."""
        self.eval()
        for _ in range(max_new_tokens):
            context = idx[:, -self.cfg.block_size:]                  # the model cannot see further back than block_size
            logits, _ = self(context)
            next_id = sample_next(logits[:, -1, :], temperature=temperature, top_k=top_k, top_p=top_p,
                                  greedy=greedy, generator=generator)   # only the last position predicts a new token
            idx = torch.cat([idx, next_id], dim=1)
        return idx
    # endregion: generate

    def num_parameters(self) -> int:
        """Trainable parameters; the tied embedding / output matrix is counted once."""
        return sum(p.numel() for p in self.parameters())
