"""Stage 3: loss, optimiser, schedule, and the 'overfit one batch' acceptance test."""

import math

import pytest
import torch
import torch.nn.functional as F

from tfs.gpt.model import GPT, GPTConfig
from tfs.gpt.train import configure_optimizer, lr_at

TRAIN = {"lr": 1e-3, "min_lr": 1e-4, "warmup_steps": 10, "max_steps": 110, "weight_decay": 0.1, "beta1": 0.9, "beta2": 0.99}


def test_initial_loss_is_close_to_ln_vocab():
    """An untrained model should be about as good as uniform guessing: loss = ln(V)."""
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=100, block_size=32, n_layer=2, n_head=2, d_model=64, dropout=0.0))
    x = torch.randint(0, 100, (16, 32))
    y = torch.randint(0, 100, (16, 32))
    _, loss = model(x, y)
    assert loss.item() == pytest.approx(math.log(100), abs=0.15)


def test_loss_is_cross_entropy_on_raw_logits_with_shifted_targets():
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=20, block_size=8, n_layer=1, n_head=2, d_model=16, dropout=0.0)).eval()
    x = torch.randint(0, 20, (3, 8))
    y = torch.randint(0, 20, (3, 8))
    logits, loss = model(x, y)
    manual = -logits.log_softmax(-1).gather(-1, y.unsqueeze(-1)).mean()     # mean of -log p(correct token)
    assert loss.item() == pytest.approx(manual.item(), abs=1e-6)
    # softmax-ing first and then calling cross_entropy is a different (wrong) number
    wrong = F.cross_entropy(logits.softmax(-1).view(-1, 20), y.view(-1))
    assert abs(wrong.item() - loss.item()) > 1e-3


@pytest.mark.slow
def test_a_tiny_model_can_overfit_one_batch():
    """If the model, the loss and the optimiser are wired correctly, a small model
    can drive the loss on ONE fixed batch to nearly zero by memorising it."""
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=50, block_size=16, n_layer=2, n_head=2, d_model=64, dropout=0.0))
    x = torch.randint(0, 50, (4, 16))
    y = torch.roll(x, shifts=-1, dims=1)             # next-token labels for a random sequence
    y[:, -1] = torch.randint(0, 50, (4,))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for _ in range(400):
        _, loss = model(x, y)
        first = first if first is not None else loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert first > 3.5                               # started near ln(50) = 3.91
    assert loss.item() < 0.05, f"could not memorise one batch: loss {loss.item():.4f}"
    with torch.no_grad():
        assert (model(x)[0].argmax(-1) == y).all()   # every next token predicted correctly


def test_lr_schedule_warmup_then_cosine():
    assert lr_at(0, TRAIN) == pytest.approx(1e-4)                 # (0 + 1) / 10 of the peak
    assert lr_at(9, TRAIN) == pytest.approx(1e-3)                 # end of warm-up: the peak
    assert lr_at(60, TRAIN) == pytest.approx((1e-3 + 1e-4) / 2)   # halfway through the cosine
    assert lr_at(110, TRAIN) == pytest.approx(1e-4)               # the floor
    rates = [lr_at(s, TRAIN) for s in range(110)]
    assert all(a <= b + 1e-12 for a, b in zip(rates[:9], rates[1:10]))      # rising
    assert all(a >= b - 1e-12 for a, b in zip(rates[10:], rates[11:]))      # then falling


def test_weight_decay_only_on_matrices():
    model = GPT(GPTConfig(vocab_size=30, block_size=8, n_layer=1, n_head=2, d_model=16))
    opt = configure_optimizer(model, TRAIN)
    decay, no_decay = opt.param_groups
    assert decay["weight_decay"] == 0.1 and no_decay["weight_decay"] == 0.0
    assert all(p.dim() >= 2 for p in decay["params"]) and all(p.dim() < 2 for p in no_decay["params"])
    assert sum(p.numel() for g in opt.param_groups for p in g["params"]) == model.num_parameters()


def test_gradient_clipping_caps_the_global_norm():
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=30, block_size=8, n_layer=1, n_head=2, d_model=16, dropout=0.0))
    _, loss = model(torch.randint(0, 30, (4, 8)), torch.randint(0, 30, (4, 8)))
    (loss * 100).backward()                          # an artificially huge gradient
    before = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
    after = math.sqrt(sum((p.grad ** 2).sum().item() for p in model.parameters()))
    assert before > 1.0 and after == pytest.approx(1.0, abs=1e-4)


def test_weight_tying_and_parameter_count():
    cfg = GPTConfig(vocab_size=49, block_size=64, n_layer=2, n_head=4, d_model=64)
    model = GPT(cfg)
    assert model.lm_head.weight is model.tok_emb.weight
    d, V, T, L = 64, 49, 64, 2
    per_block = 4 * (d * d + d) + (d * 4 * d + 4 * d) + (4 * d * d + d) + 2 * 2 * d
    assert model.num_parameters() == V * d + T * d + L * per_block + 2 * d
