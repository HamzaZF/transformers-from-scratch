"""Stage 2: the 2017 encoder-decoder Transformer."""

import math

import pytest
import torch

from tfs.paper.model import PositionalEncoding, Transformer, TransformerConfig, count_parameters, translation_loss
from tfs.paper.schedule import noam_lr
from tfs.paper.toy_translation import ORDER_SENSITIVE, collate, generate_pairs, make_dataset


def tiny(vocab_size=40, **kw) -> Transformer:
    torch.manual_seed(0)
    cfg = TransformerConfig(vocab_size=vocab_size, d_model=16, n_heads=2, d_ff=32, n_layers=2, dropout=0.1, max_len=32, **kw)
    return Transformer(cfg)


def test_positional_encoding_matches_the_formula():
    pe = PositionalEncoding(d_model=8, max_len=50).pe
    for pos in (0, 1, 7, 49):
        for i in range(4):
            angle = pos / 10000 ** (2 * i / 8)
            assert pe[pos, 2 * i].item() == pytest.approx(math.sin(angle), abs=1e-5)
            assert pe[pos, 2 * i + 1].item() == pytest.approx(math.cos(angle), abs=1e-5)


def test_shapes_and_weight_sharing():
    model = tiny()
    src = torch.randint(3, 40, (3, 7))
    tgt_in = torch.randint(3, 40, (3, 5))
    logits = model(src, tgt_in)
    assert logits.shape == (3, 5, 40)                  # (B, T, vocab)
    # one matrix serves as source embedding, target embedding and output projection
    names = [n for n, _ in model.named_parameters()]
    assert names.count("embed.weight") == 1 and not any("generator" in n or "proj" in n for n in names)


def test_base_model_parameter_count_matches_the_paper():
    """Paper Table 3: the base model has 65 x 10^6 parameters (37k shared BPE vocabulary)."""
    cfg = TransformerConfig(vocab_size=37000)          # all other fields default to the base model
    n = count_parameters(Transformer(cfg))
    assert 60e6 < n < 66e6, n


def test_decoder_is_causal_in_eval_mode():
    """Changing target tokens at positions >= t must not change logits before t."""
    model = tiny().eval()
    src = torch.randint(3, 40, (2, 6))
    a = torch.randint(3, 40, (2, 8))
    b = a.clone()
    b[:, 5:] = torch.randint(3, 40, (2, 3))
    la, lb = model(src, a), model(src, b)
    assert torch.allclose(la[:, :5], lb[:, :5], atol=1e-6)
    assert not torch.allclose(la[:, 5:], lb[:, 5:], atol=1e-4)


def test_source_padding_is_ignored():
    """Adding <pad> to the source must not change the output."""
    model = tiny().eval()
    src = torch.randint(3, 40, (1, 5))
    padded = torch.cat([src, torch.zeros(1, 3, dtype=torch.long)], dim=1)
    tgt_in = torch.randint(3, 40, (1, 4))
    assert torch.allclose(model(src, tgt_in), model(padded, tgt_in), atol=1e-5)


def test_encoder_sees_the_whole_source():
    """Encoder self-attention is NOT causal: an early position changes when a later token changes."""
    model = tiny().eval()
    a = torch.randint(3, 40, (1, 6))
    b = a.clone()
    b[0, 5] = (a[0, 5] - 3 + 1) % 37 + 3
    mask = torch.ones(1, 1, 1, 6, dtype=torch.bool)
    assert not torch.allclose(model.encode(a, mask)[:, 0], model.encode(b, mask)[:, 0], atol=1e-5)


def test_noam_schedule():
    peak = noam_lr(4000, 512, 4000)
    assert peak == pytest.approx((512 * 4000) ** -0.5)             # 6.99e-4
    assert noam_lr(2000, 512, 4000) == pytest.approx(peak / 2)    # linear warm-up
    assert noam_lr(16000, 512, 4000) == pytest.approx(peak / 2)   # inverse-square-root decay
    assert all(noam_lr(s, 512) <= peak for s in range(1, 20000, 97))


def test_label_smoothing_matches_manual_formula():
    torch.manual_seed(0)
    logits = torch.randn(1, 3, 6)
    labels = torch.tensor([[2, 4, 0]])                 # the last position is padding
    eps, V = 0.1, 6
    logp = logits.log_softmax(-1)[0, :2]
    target = torch.full((2, V), eps / V)
    target[0, 2] += 1 - eps
    target[1, 4] += 1 - eps
    manual = -(target * logp).sum(-1).mean()
    assert translation_loss(logits, labels, pad_id=0, label_smoothing=eps).item() == pytest.approx(manual.item(), abs=1e-6)


def test_toy_dataset_split_and_shift():
    vocab, train, heldout = make_dataset(seed=0)
    assert len(train) + len(heldout) == len(generate_pairs()) == 2700
    assert not set(train) & set(heldout)
    patterns = {p for _, _, p in generate_pairs()}
    assert set(ORDER_SENSITIVE) <= patterns and len(patterns) == 9
    batch = collate([("ich trinke tee", "i drink tea"), ("jetzt hat er suppe gegessen", "now he has eaten soup")], vocab)
    # decoder input is the target shifted right by one: <bos> y1 y2 ...   labels: y1 y2 ... <eos>
    assert batch.tgt_in[0, 0] == vocab.bos_id
    assert batch.tgt_in[0, 1:4].tolist() == batch.labels[0, 0:3].tolist() == vocab.encode("i drink tea")
    assert batch.labels[0, 3] == vocab.eos_id and batch.labels[0, 4] == vocab.pad_id
    assert batch.src[0].tolist() == vocab.encode("ich trinke tee") + [vocab.eos_id, vocab.pad_id, vocab.pad_id]


@pytest.mark.slow
def test_tiny_translator_learns_one_batch():
    """The whole stack trains: a tiny model memorises 16 sentence pairs."""
    vocab, train, _ = make_dataset(seed=0)
    torch.manual_seed(0)
    cfg = TransformerConfig(vocab_size=len(vocab), d_model=32, n_heads=2, d_ff=64, n_layers=1, dropout=0.0, max_len=16)
    model = Transformer(cfg)
    batch = collate(train[:16], vocab)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, betas=(0.9, 0.98), eps=1e-9)
    for _ in range(300):
        loss = translation_loss(model(batch.src, batch.tgt_in), batch.labels, vocab.pad_id, label_smoothing=0.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.05
    out = model.greedy_decode(batch.src, vocab.bos_id, vocab.eos_id, max_len=10)
    assert [vocab.decode(r.tolist()) for r in out] == [en for _, en in train[:16]]
