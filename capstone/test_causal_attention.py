"""Acceptance tests for capstone part A.

    python -m pytest capstone/test_causal_attention.py        # tests YOUR capstone/causal_attention.py

To run the same tests against the reference solution, set CAPSTONE_SOLUTION=1:
    bash:        CAPSTONE_SOLUTION=1 python -m pytest capstone/test_causal_attention.py
    PowerShell:  $env:CAPSTONE_SOLUTION = "1"; python -m pytest capstone/test_causal_attention.py; Remove-Item Env:CAPSTONE_SOLUTION
"""

import inspect
import os

import pytest
import torch

if os.environ.get("CAPSTONE_SOLUTION"):
    from capstone.solutions import causal_attention as student
else:
    from capstone import causal_attention as student

from tfs.gpt.model import CausalSelfAttention as Reference
from tfs.gpt.model import GPTConfig

D_MODEL, N_HEAD, BLOCK = 32, 4, 12


def make(dropout: float = 0.0):
    torch.manual_seed(0)
    return student.CausalSelfAttention(D_MODEL, N_HEAD, BLOCK, dropout)


def test_1_parameters_have_the_required_names_and_shapes():
    names = {n: tuple(p.shape) for n, p in make().named_parameters()}
    for layer in ("w_q", "w_k", "w_v", "proj"):
        assert names.get(f"{layer}.weight") == (D_MODEL, D_MODEL), f"{layer}.weight missing or wrong shape"
        assert names.get(f"{layer}.bias") == (D_MODEL,), f"{layer}.bias missing or wrong shape"
    assert len(names) == 8, f"unexpected extra parameters: {sorted(names)}"


def test_2_output_shape_for_several_lengths():
    attn = make().eval()
    for B, T in [(1, 1), (2, 5), (3, BLOCK)]:
        assert attn(torch.randn(B, T, D_MODEL)).shape == (B, T, D_MODEL)


def test_3_changing_future_tokens_leaves_earlier_outputs_unchanged():
    attn = make().eval()
    a = torch.randn(2, BLOCK, D_MODEL)
    for t in (1, 4, BLOCK - 1):
        b = a.clone()
        b[:, t:] = torch.randn(2, BLOCK - t, D_MODEL)
        ya, yb = attn(a), attn(b)
        assert torch.allclose(ya[:, :t], yb[:, :t], atol=1e-6), f"positions before {t} changed: the future leaks"
        assert not torch.allclose(ya[:, t:], yb[:, t:], atol=1e-4), "later positions should depend on the changed tokens"


def test_4_matches_the_reference_implementation():
    """Load the course's reference weights into your module by name and compare outputs."""
    torch.manual_seed(1)
    ref = Reference(GPTConfig(vocab_size=10, block_size=BLOCK, n_layer=1, n_head=N_HEAD, d_model=D_MODEL, dropout=0.0)).eval()
    mine = make().eval()
    missing, unexpected = mine.load_state_dict(ref.state_dict(), strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    x = torch.randn(3, 9, D_MODEL)
    assert torch.allclose(mine(x), ref(x), atol=1e-5), "output differs from the reference: check scale, mask, softmax axis, head merge"


def test_5_first_position_ignores_everything_else():
    """Position 0 can only attend to itself, so its output is proj(w_v(x_0)) exactly."""
    attn = make().eval()
    x = torch.randn(1, 6, D_MODEL)
    expected = attn.proj(attn.w_v(x[:, 0]))
    assert torch.allclose(attn(x)[:, 0], expected, atol=1e-5)


def test_6_attention_weights_are_causal_distributions():
    attn = make().eval()
    attn(torch.randn(2, 7, D_MODEL))
    w = getattr(attn, "last_weights", None)
    if w is None:
        pytest.skip("optional: store the weights of the last call in self.last_weights")
    assert w.shape == (2, N_HEAD, 7, 7)
    assert torch.allclose(w.sum(dim=-1), torch.ones(2, N_HEAD, 7), atol=1e-5), "each row must sum to 1 (softmax over keys)"
    assert torch.all(torch.triu(w, diagonal=1) == 0), "weights above the diagonal must be exactly 0"


def test_7_no_gradient_reaches_the_future():
    attn = make().eval()
    x = torch.randn(1, 8, D_MODEL, requires_grad=True)
    attn(x)[0, 3].sum().backward()
    assert x.grad[0, :4].abs().sum() > 0
    assert torch.all(x.grad[0, 4:] == 0), "output 3 has a gradient with respect to inputs after position 3"


def test_8_dropout_is_active_only_in_training_mode():
    attn = make(dropout=0.5)
    x = torch.randn(2, 6, D_MODEL)
    attn.train()
    assert not torch.allclose(attn(x), attn(x)), "with dropout 0.5 two training-mode passes should differ"
    attn.eval()
    assert torch.equal(attn(x), attn(x))


def test_9_written_with_basic_operations_only():
    code = inspect.getsource(student.CausalSelfAttention)
    for banned in ("MultiheadAttention", "scaled_dot_product_attention", "nn.Transformer", "tfs."):
        assert banned not in code, f"the capstone asks for explicit tensor operations, found {banned!r}"
