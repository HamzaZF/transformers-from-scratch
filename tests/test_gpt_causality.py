"""Stage 3 acceptance test: in evaluation mode, changing future tokens leaves
earlier logits unchanged."""

import pytest
import torch

from tfs.gpt.model import GPT, GPTConfig


def make_model(dropout: float = 0.1) -> GPT:
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=50, block_size=16, n_layer=3, n_head=4, d_model=32, dropout=dropout))


@pytest.mark.parametrize("t", [1, 5, 9, 15])
def test_changing_future_tokens_leaves_earlier_logits_unchanged_in_eval_mode(t: int):
    model = make_model().eval()
    g = torch.Generator().manual_seed(t)
    a = torch.randint(0, 50, (4, 16), generator=g)
    b = a.clone()
    b[:, t:] = (a[:, t:] + torch.randint(1, 50, (4, 16 - t), generator=g)) % 50    # every token from t on is different
    assert (a[:, t:] != b[:, t:]).all()
    with torch.no_grad():
        logits_a, _ = model(a)
        logits_b, _ = model(b)
    # positions before t never saw the changed tokens: identical to floating-point precision
    assert torch.allclose(logits_a[:, :t], logits_b[:, :t], atol=1e-6, rtol=0), (logits_a[:, :t] - logits_b[:, :t]).abs().max()
    # position t itself reads the changed token, so its logits must move
    assert (logits_a[:, t] - logits_b[:, t]).abs().max() > 1e-3


def test_the_test_has_teeth_without_the_causal_mask():
    """Remove the mask and the same check fails: this is what a causality bug looks like."""
    model = make_model().eval()
    for block in model.blocks:
        block.attn.mask.fill_(True)                 # every position may attend everywhere
    a = torch.randint(0, 50, (4, 16), generator=torch.Generator().manual_seed(1))
    b = a.clone()
    b[:, 8:] = (a[:, 8:] + 1) % 50
    with torch.no_grad():
        diff = (model(a)[0][:, :8] - model(b)[0][:, :8]).abs().max()
    assert diff > 1e-3, "without a mask, earlier positions should be affected by later tokens"


def test_no_gradient_flows_from_a_logit_to_later_positions():
    """The same property seen through backpropagation: d logits[t] / d (position embedding s) = 0 for s > t."""
    model = make_model(dropout=0.0).eval()
    idx = torch.randint(0, 50, (2, 16), generator=torch.Generator().manual_seed(2))
    t = 6
    logits, _ = model(idx)
    logits[:, t].sum().backward()
    grad = model.pos_emb.weight.grad                # (block_size, d_model), one row per position
    assert grad[: t + 1].abs().sum() > 0
    assert torch.all(grad[t + 1:] == 0)


def test_why_the_guarantee_says_eval_mode():
    """In train mode dropout makes two passes over the SAME input differ, so the
    comparison above is only meaningful with dropout switched off."""
    model = make_model(dropout=0.5).train()
    idx = torch.randint(0, 50, (2, 16), generator=torch.Generator().manual_seed(3))
    torch.manual_seed(0)
    first = model(idx)[0]
    second = model(idx)[0]
    assert not torch.allclose(first, second, atol=1e-4)
    model.eval()
    assert torch.equal(model(idx)[0], model(idx)[0])


def test_context_longer_than_block_size_is_rejected():
    model = make_model()
    with pytest.raises(AssertionError):
        model(torch.zeros(1, 17, dtype=torch.long))
