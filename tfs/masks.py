"""Attention masks. Convention: ``True`` = this query MAY attend to this key."""

from __future__ import annotations

import torch
from torch import Tensor


# region: masks
def causal_mask(T: int, device=None) -> Tensor:
    """(1, 1, T, T) lower-triangular mask: position i may attend to j <= i.

    Paper section 3.2.3: "We need to prevent leftward information flow in the
    decoder to preserve the auto-regressive property."
    """
    return torch.tril(torch.ones(T, T, dtype=torch.bool, device=device)).view(1, 1, T, T)


def padding_mask(ids: Tensor, pad_id: int) -> Tensor:
    """(B, 1, 1, T) mask over KEYS: True where the token is real, False at <pad>.

    The two singleton axes broadcast over heads and over query positions, so
    no query in any head can put weight on a padded key.
    """
    return (ids != pad_id).view(ids.size(0), 1, 1, ids.size(1))


def decoder_self_attention_mask(tgt_in: Tensor, pad_id: int) -> Tensor:
    """(B, 1, T, T): causal AND not-padding, combined with a logical and."""
    return causal_mask(tgt_in.size(1), tgt_in.device) & padding_mask(tgt_in, pad_id)
# endregion: masks
