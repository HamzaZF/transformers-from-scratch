"""Tokenizers, the train/validation split, and shifted labels."""

import copy

import numpy as np
import pytest
import torch

from tfs.gpt.config import DEFAULTS, finalize
from tfs.gpt.data import get_batch, load_split, prepare, split_documents
from tfs.gpt.tokenizers import END_OF_TEXT, BPETokenizer, CharTokenizer, load_tokenizer, save_tokenizer

TRICKY = "The fox's den_2 costs $3.50!\n\n  Tabs\tand   spaces. Ünïcödé: naïve café 東京 🙂 don't we'll"


def test_char_tokenizer_roundtrip_and_unknowns():
    tok = CharTokenizer.train("hello world")
    assert tok.decode(tok.encode("hello world")) == "hello world"
    assert tok.vocab_size == len(set("hello world")) + 1
    assert tok.encode("xyz") == [tok.unk_id] * 3            # never seen in training


def test_bpe_roundtrip_is_lossless():
    tok = BPETokenizer.train("the fox and the hare and the crow " * 50, vocab_size=300)
    for text in (TRICKY, "", " ", "a", "the the the", "x" * 100):
        assert tok.decode(tok.encode(text)) == text


def test_bpe_first_merge_is_the_most_frequent_pair():
    # "ab" occurs 5 times, every other pair fewer: the first new token (id 256) must be "ab"
    tok = BPETokenizer.train("ab ab ab abc abd", vocab_size=258)
    assert tok.merges[0] == (ord("a"), ord("b")) and tok.vocab[256] == b"ab"


def test_bpe_learns_frequent_words_and_respects_vocab_size():
    text = "the quick fox jumps over the lazy dog. the fox is the quickest animal in the forest. " * 40
    tok = BPETokenizer.train(text, vocab_size=320)
    assert tok.vocab_size <= 320 and tok.eot_id == tok.vocab_size - 1
    assert b" the" in tok.vocab                               # a frequent word with its leading space becomes one token
    assert len(tok.encode(text)) < len(text.encode()) / 2    # real compression
    assert BPETokenizer.train(text, vocab_size=320).merges == tok.merges   # deterministic


def test_bpe_end_of_text_is_one_token():
    tok = BPETokenizer.train("one story here. another story there. " * 20, vocab_size=280)
    ids = tok.encode(f"first{END_OF_TEXT}second")
    assert ids.count(tok.eot_id) == 1
    assert tok.decode(ids) == f"first{END_OF_TEXT}second"


def test_tokenizer_save_and_load(tmp_path):
    for tok in (CharTokenizer.train("some text"), BPETokenizer.train("some text some text some more text " * 10, vocab_size=270)):
        save_tokenizer(tok, tmp_path / "t.json")
        loaded = load_tokenizer(tmp_path / "t.json")
        assert loaded.encode("some more text") == tok.encode("some more text") and loaded.vocab_size == tok.vocab_size


def test_split_is_by_document_and_deterministic():
    docs = [f"story number {i}" for i in range(100)]
    train, val = split_documents(docs, 0.1, seed=0)
    assert len(train) == 90 and len(val) == 10 and not set(train) & set(val)
    assert split_documents(docs, 0.1, seed=0) == (train, val)
    assert split_documents(docs, 0.1, seed=1)[1] != val


@pytest.mark.parametrize("kind", ["char", "bpe"])
def test_tokenizer_is_fitted_on_the_training_split_only(tmp_path, kind):
    """A character that occurs ONLY in validation documents must not get its own token."""
    train_file, val_file = tmp_path / "train.txt", tmp_path / "val.txt"
    train_file.write_text("\n\n".join(f"the fox met the crow by the river {i}" for i in range(200)), encoding="utf-8")
    val_file.write_text("\n\n".join(f"the crow met the fox ZZZZ {i} ZZZZ" for i in range(20)), encoding="utf-8")
    cfg = copy.deepcopy(DEFAULTS)
    cfg["name"] = f"split_{kind}"
    cfg["data"].update(source={"train": str(train_file), "val": str(val_file)}, tokenizer=kind, vocab_size=300, dir=str(tmp_path / kind))
    meta = prepare(finalize(cfg), verbose=False)
    tok = load_tokenizer(tmp_path / kind / "tokenizer.json")
    if kind == "char":
        assert "Z" not in tok.chars and meta["val_unknown_tokens"] == 20 * 8     # every Z became <unk>
    else:
        assert not any(b"ZZ" in piece for piece in tok.vocab)                    # no merge was learned from validation text
        assert tok.decode(tok.encode("ZZZZ")) == "ZZZZ"                           # yet bytes still encode losslessly
    assert meta["tokenizer_fitted_on"] == "train split only"


def test_labels_are_inputs_shifted_by_one(tmp_path):
    data = np.arange(1000, dtype=np.uint16)
    x, y = get_batch(data, block_size=8, batch_size=5, generator=torch.Generator().manual_seed(0))
    assert x.shape == y.shape == (5, 8)
    assert torch.equal(y, x + 1)                         # in a counting sequence the next token is always +1
    assert torch.equal(x[:, 1:], y[:, :-1])              # y is x moved one step to the left
    data.tofile(tmp_path / "train.bin")
    assert len(load_split(tmp_path, "train")) == 1000
