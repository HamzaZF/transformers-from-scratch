"""Stage 1: scaled dot-product attention, multi-head attention, and the lab fixture."""

import json
import math

import torch
import torch.nn.functional as F

from tfs.attention import MultiHeadAttention, scaled_dot_product_attention
from tfs.lab import attention_fixture as fx
from tfs.masks import causal_mask, decoder_self_attention_mask, padding_mask


def test_weights_are_a_distribution_over_keys():
    torch.manual_seed(0)
    q, k, v = torch.randn(2, 5, 8), torch.randn(2, 7, 8), torch.randn(2, 7, 3)
    steps = scaled_dot_product_attention(q, k, v)
    assert steps.weights.shape == (2, 5, 7)          # (B, T_q, T_k)
    assert steps.output.shape == (2, 5, 3)           # (B, T_q, d_v)
    assert torch.allclose(steps.weights.sum(dim=-1), torch.ones(2, 5), atol=1e-6)   # rows sum to 1
    assert not torch.allclose(steps.weights.sum(dim=-2), torch.ones(2, 7), atol=1e-3)  # columns do not


def test_scale_is_one_over_sqrt_dk():
    q, k, v = torch.randn(4, 16), torch.randn(4, 16), torch.randn(4, 16)
    steps = scaled_dot_product_attention(q, k, v)
    assert torch.allclose(steps.scaled, (q @ k.T) / math.sqrt(16))


def test_matches_pytorch_reference():
    torch.manual_seed(1)
    q, k, v = torch.randn(3, 2, 6, 4), torch.randn(3, 2, 6, 4), torch.randn(3, 2, 6, 4)
    mask = causal_mask(6)
    ours = scaled_dot_product_attention(q, k, v, mask).output
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    assert torch.allclose(ours, ref, atol=1e-6)


def test_causal_mask_gives_zero_weight_to_the_future():
    torch.manual_seed(2)
    x = torch.randn(1, 6, 8)
    w = scaled_dot_product_attention(x, x, x, causal_mask(6).view(6, 6)).weights[0]
    assert torch.all(torch.triu(w, diagonal=1) == 0)
    assert w[0, 0] == 1.0                             # the first token can only see itself


def test_padding_mask_blocks_padded_keys():
    ids = torch.tensor([[5, 6, 7, 0, 0]])
    mask = padding_mask(ids, pad_id=0)                # (1, 1, 1, 5)
    x = torch.randn(1, 1, 5, 4)
    w = scaled_dot_product_attention(x, x, x, mask).weights
    assert torch.all(w[..., 3:] == 0)
    combined = decoder_self_attention_mask(ids, pad_id=0)
    assert combined.shape == (1, 1, 5, 5)
    assert combined[0, 0, 4].tolist() == [True, True, True, False, False]


def test_multi_head_equals_separate_heads():
    """The view/transpose trick must equal the paper's formula with one W_i per head."""
    torch.manual_seed(3)
    mha = MultiHeadAttention(d_model=8, n_heads=2).double()
    x = torch.randn(1, 4, 8, dtype=torch.float64)
    out, weights = mha(x, x, x)
    W_Q, W_K, W_V, W_O = (m.weight.T for m in (mha.w_q, mha.w_k, mha.w_v, mha.w_o))
    heads = []
    for i in range(2):
        cols = slice(4 * i, 4 * (i + 1))
        steps = scaled_dot_product_attention(x[0] @ W_Q[:, cols], x[0] @ W_K[:, cols], x[0] @ W_V[:, cols])
        assert torch.allclose(steps.weights, weights[0, i], atol=1e-12)
        heads.append(steps.output)
    assert torch.allclose(torch.cat(heads, dim=-1) @ W_O, out[0], atol=1e-12)


def test_attention_is_permutation_equivariant_without_positions():
    """Shuffling the input tokens shuffles the output rows and changes nothing else:
    the reason the model needs positional information."""
    torch.manual_seed(4)
    mha = MultiHeadAttention(8, 2)
    x = torch.randn(1, 5, 8)
    perm = torch.tensor([3, 0, 4, 1, 2])
    out, _ = mha(x, x, x)
    out_perm, _ = mha(x[:, perm], x[:, perm], x[:, perm])
    assert torch.allclose(out[:, perm], out_perm, atol=1e-6)


def test_lab_fixture_is_deterministic_and_cross_checked(tmp_path):
    a, b = fx.build_fixture(), fx.build_fixture()
    assert json.dumps(a) == json.dumps(b)
    assert len(a["cases"]) == 8 and a["d_model"] == 8 and a["n_heads"] == 2 and len(a["tokens"]) == 4
    checks = a["meta"]["pytorch_cross_checks_max_abs_diff"]
    assert checks["module"] < 1e-12 and checks["functional"] < 1e-12 and checks["nn_multihead"] < 1e-12
    assert checks["float32"] < 1e-5


def test_committed_fixture_matches_pytorch():
    """The JSON the website loads must be what PyTorch computes today."""
    if not fx.DEFAULT_OUT.exists():
        raise AssertionError("run: python -m tfs.lab.attention_fixture")
    on_disk = json.loads(fx.DEFAULT_OUT.read_text(encoding="utf-8"))
    fresh = fx.build_fixture()
    assert on_disk["weights"] == fresh["weights"]
    for disk_case, fresh_case in zip(on_disk["cases"], fresh["cases"]):
        for name in ("Q", "K", "V", "raw", "scaled", "weights", "head_out", "concat", "output"):
            d = (torch.tensor(disk_case[name]) - torch.tensor(fresh_case[name])).abs().max().item()
            assert d <= fx.TOLERANCE, (disk_case["name"], name, d)
        # masked scores: null marks -inf and must sit at exactly the same places
        for disk_head, fresh_head in zip(disk_case["masked"], fresh_case["masked"]):
            for disk_row, fresh_row in zip(disk_head, fresh_head):
                for d, f in zip(disk_row, fresh_row):
                    assert (d is None) == (f is None)
                    assert d is None or abs(d - f) <= fx.TOLERANCE
