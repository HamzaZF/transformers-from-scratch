"""The Transformer of "Attention Is All You Need" (Vaswani et al., 2017).

Faithful to the paper where the paper is specific:
  * sinusoidal positional encodings                         (section 3.5)
  * embeddings multiplied by sqrt(d_model)                  (section 3.4)
  * one weight matrix shared by the source embedding, the target embedding
    and the pre-softmax linear layer                        (section 3.4)
  * post-norm sub-layers: LayerNorm(x + Sublayer(x))        (section 3.1)
  * ReLU feed-forward network                               (section 3.3)
  * dropout on every sub-layer output and on the sum of embedding and
    positional encoding                                     (section 5.4)

Where the paper is silent this file makes a choice and says so (initialisation).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from tfs.attention import MultiHeadAttention
from tfs.masks import decoder_self_attention_mask, padding_mask


@dataclass
class TransformerConfig:
    vocab_size: int          # one joint source+target vocabulary, as in the paper
    d_model: int = 512       # paper base model: 512
    n_heads: int = 8         # 8
    d_ff: int = 2048         # 2048
    n_layers: int = 6        # N = 6 encoder layers and 6 decoder layers
    dropout: float = 0.1     # P_drop = 0.1
    max_len: int = 512
    pad_id: int = 0
    use_positional_encoding: bool = True   # set False only for the ablation exercise

    def to_dict(self) -> dict:
        return asdict(self)


# region: positional_encoding
class PositionalEncoding(nn.Module):
    """PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))        (paper section 3.5)
    """

    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)   # (max_len, 1)
        two_i = torch.arange(0, d_model, 2, dtype=torch.float32)        # 0, 2, 4, ...  (d_model/2,)
        angle = pos / (10000.0 ** (two_i / d_model))                    # (max_len, d_model/2)
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(angle)                                  # even dimensions
        pe[:, 1::2] = torch.cos(angle)                                  # odd dimensions
        self.register_buffer("pe", pe, persistent=False)                # fixed, not a parameter

    def forward(self, x: Tensor) -> Tensor:
        """x: (B, T, d_model) -> (B, T, d_model). Adds PE[0..T-1] to every sequence."""
        return x + self.pe[: x.size(1)]
# endregion: positional_encoding


# region: ffn
class FeedForward(nn.Module):
    """FFN(x) = max(0, x W1 + b1) W2 + b2, applied to every position separately (section 3.3)."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model)

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(F.relu(self.w1(x)))           # (B, T, d_model) -> (B, T, d_ff) -> (B, T, d_model)
# endregion: ffn


# region: encoder_layer
class EncoderLayer(nn.Module):
    """Self-attention, then feed-forward. Each sub-layer is wrapped as
    LayerNorm(x + Dropout(Sublayer(x))): the paper's post-norm arrangement."""

    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads)
        self.ffn = FeedForward(cfg.d_model, cfg.d_ff)
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.attn: dict[str, Tensor] = {}            # last attention weights, kept for inspection

    def forward(self, x: Tensor, src_mask: Tensor) -> Tensor:
        a, w = self.self_attn(x, x, x, src_mask)     # queries, keys and values all come from x
        self.attn = {"self": w.detach()}
        x = self.norm1(x + self.drop(a))
        x = self.norm2(x + self.drop(self.ffn(x)))
        return x
# endregion: encoder_layer


# region: decoder_layer
class DecoderLayer(nn.Module):
    """Masked self-attention, encoder-decoder (cross) attention, feed-forward."""

    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads)
        self.cross_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads)
        self.ffn = FeedForward(cfg.d_model, cfg.d_ff)
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.norm3 = nn.LayerNorm(cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.attn: dict[str, Tensor] = {}

    def forward(self, y: Tensor, memory: Tensor, tgt_mask: Tensor, src_mask: Tensor) -> Tensor:
        # 1) masked self-attention: position t sees target positions <= t only
        a, w_self = self.self_attn(y, y, y, tgt_mask)
        y = self.norm1(y + self.drop(a))
        # 2) cross-attention: queries from the decoder, keys and values from the encoder output
        c, w_cross = self.cross_attn(y, memory, memory, src_mask)
        y = self.norm2(y + self.drop(c))
        # 3) position-wise feed-forward
        y = self.norm3(y + self.drop(self.ffn(y)))
        self.attn = {"self": w_self.detach(), "cross": w_cross.detach()}
        return y
# endregion: decoder_layer


# region: transformer
class Transformer(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        # ONE embedding matrix: source embedding, target embedding and output projection (section 3.4)
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        self.pos = PositionalEncoding(cfg.d_model, cfg.max_len)
        self.drop = nn.Dropout(cfg.dropout)
        self.encoder = nn.ModuleList(EncoderLayer(cfg) for _ in range(cfg.n_layers))
        self.decoder = nn.ModuleList(DecoderLayer(cfg) for _ in range(cfg.n_layers))
        self._init_parameters()

    def _init_parameters(self) -> None:
        """The paper does not specify initialisation. Choice made here: Xavier-uniform
        for weight matrices, and N(0, 1/d_model) for the shared embedding so that
        after the sqrt(d_model) scaling its entries have unit variance."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        nn.init.normal_(self.embed.weight, mean=0.0, std=self.cfg.d_model ** -0.5)
        with torch.no_grad():
            self.embed.weight[self.cfg.pad_id].zero_()

    # region: embed
    def embed_tokens(self, ids: Tensor) -> Tensor:
        """(B, T) token ids -> (B, T, d_model): embedding * sqrt(d_model) + positional encoding."""
        x = self.embed(ids) * math.sqrt(self.cfg.d_model)
        if self.cfg.use_positional_encoding:
            x = self.pos(x)
        return self.drop(x)
    # endregion: embed

    def encode(self, src: Tensor, src_mask: Tensor) -> Tensor:
        x = self.embed_tokens(src)                   # (B, S, d_model)
        for layer in self.encoder:
            x = layer(x, src_mask)
        return x                                     # "memory": (B, S, d_model)

    def decode(self, tgt_in: Tensor, memory: Tensor, tgt_mask: Tensor, src_mask: Tensor) -> Tensor:
        y = self.embed_tokens(tgt_in)                # (B, T, d_model)
        for layer in self.decoder:
            y = layer(y, memory, tgt_mask, src_mask)
        return y                                     # (B, T, d_model)

    # region: project
    def project(self, h: Tensor) -> Tensor:
        """Pre-softmax linear layer, sharing the embedding matrix: logits = h E^T."""
        return F.linear(h, self.embed.weight)        # (B, T, vocab_size)
    # endregion: project

    # region: forward
    def forward(self, src: Tensor, tgt_in: Tensor) -> Tensor:
        """src: (B, S) source ids. tgt_in: (B, T) target ids shifted right (starts with <bos>).
        Returns logits (B, T, vocab_size): row t is the prediction for target token t+1."""
        src_mask = padding_mask(src, self.cfg.pad_id)                     # (B, 1, 1, S)
        tgt_mask = decoder_self_attention_mask(tgt_in, self.cfg.pad_id)   # (B, 1, T, T)
        memory = self.encode(src, src_mask)
        return self.project(self.decode(tgt_in, memory, tgt_mask, src_mask))
    # endregion: forward
# endregion: transformer

    # region: greedy
    @torch.no_grad()
    def greedy_decode(self, src: Tensor, bos_id: int, eos_id: int, max_len: int = 32) -> Tensor:
        """Autoregressive decoding, always taking the most probable next token.
        (The paper uses beam search with beam size 4; greedy is a simplification.)
        src: (B, S). Returns (B, <=max_len) generated ids, starting with <bos>."""
        self.eval()
        src_mask = padding_mask(src, self.cfg.pad_id)
        memory = self.encode(src, src_mask)                        # the encoder runs ONCE
        out = torch.full((src.size(0), 1), bos_id, dtype=torch.long, device=src.device)
        done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
        for _ in range(max_len - 1):
            tgt_mask = decoder_self_attention_mask(out, self.cfg.pad_id)
            h = self.decode(out, memory, tgt_mask, src_mask)       # the decoder re-runs on the growing prefix
            next_id = self.project(h[:, -1]).argmax(dim=-1)        # only the last position is new
            next_id = next_id.masked_fill(done, self.cfg.pad_id)
            out = torch.cat([out, next_id.unsqueeze(1)], dim=1)
            done |= next_id == eos_id
            if done.all():
                break
        return out
    # endregion: greedy


# region: loss
def translation_loss(logits: Tensor, labels: Tensor, pad_id: int, label_smoothing: float = 0.1) -> Tensor:
    """Cross-entropy between the predicted next-token distribution and the true next
    token, averaged over non-padding positions, with label smoothing 0.1 (section 5.4).
    logits: (B, T, V) raw scores (NOT softmaxed). labels: (B, T) target ids shifted left."""
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), labels.reshape(-1),
        ignore_index=pad_id, label_smoothing=label_smoothing,
    )
# endregion: loss


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
