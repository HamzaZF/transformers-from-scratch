"""Two tokenizers, both written from scratch and both fitted on TRAINING text only.

CharTokenizer   one token per character. Tiny vocabulary, long sequences.
BPETokenizer    byte-level byte-pair encoding in the style of GPT-2: start from the
                256 byte values and repeatedly merge the most frequent adjacent pair.

Why "training text only": the tokenizer is part of the model. If its vocabulary
is chosen by looking at validation text, validation loss is no longer a clean
estimate of how the model handles text it has never seen.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

END_OF_TEXT = "<|endoftext|>"


# region: char_tokenizer
class CharTokenizer:
    """ids 0..n-1 are the distinct characters of the training text (sorted);
    id n is <unk>, used for any character that never appeared in training."""

    kind = "char"

    def __init__(self, chars: list[str]):
        self.chars = chars
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.unk_id = len(chars)
        self.vocab_size = len(chars) + 1

    @classmethod
    def train(cls, train_text: str) -> "CharTokenizer":
        return cls(sorted(set(train_text)))

    def encode(self, text: str) -> list[int]:
        return [self.stoi.get(ch, self.unk_id) for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.chars[i] if i < len(self.chars) else "�" for i in ids)

    def token_str(self, i: int) -> str:
        return self.chars[i] if i < len(self.chars) else "<unk>"
# endregion: char_tokenizer

    def to_json(self) -> dict:
        return {"kind": self.kind, "chars": self.chars}

    @classmethod
    def from_json(cls, d: dict) -> "CharTokenizer":
        return cls(d["chars"])


# GPT-2 style pre-tokenisation: a word keeps its leading space, so " fox" and "fox"
# are different pre-tokens. Merges never cross a pre-token boundary. The pattern
# covers every character, so encode -> decode is lossless.
PRETOKEN = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+")


class BPETokenizer:
    """Byte-level BPE. ids 0..255 are single bytes, ids 256.. are merges in the
    order they were learned, and the last id is the <|endoftext|> separator."""

    kind = "bpe"

    def __init__(self, merges: list[tuple[int, int]]):
        self.merges = merges
        self.rank = {pair: i for i, pair in enumerate(merges)}        # lower rank = learned earlier = applied first
        self.vocab: list[bytes] = [bytes([i]) for i in range(256)]
        for a, b in merges:
            self.vocab.append(self.vocab[a] + self.vocab[b])
        self.eot_id = len(self.vocab)
        self.vocab_size = len(self.vocab) + 1
        self._cache: dict[str, list[int]] = {}

    # region: bpe_train
    @classmethod
    def train(cls, train_text: str, vocab_size: int, verbose: bool = False) -> "BPETokenizer":
        """Learn (vocab_size - 257) merges from the training text."""
        assert vocab_size > 257, "need room for 256 bytes, <|endoftext|> and at least one merge"
        counts = Counter(tok for doc in train_text.split(END_OF_TEXT) for tok in PRETOKEN.findall(doc))
        words = [list(w.encode("utf-8")) for w in counts]     # each distinct pre-token as a list of byte ids
        freqs = list(counts.values())

        pair_count: dict[tuple[int, int], int] = defaultdict(int)
        pair_words: dict[tuple[int, int], set[int]] = defaultdict(set)   # which words contain each pair
        for wi, word in enumerate(words):
            for pair in zip(word, word[1:]):
                pair_count[pair] += freqs[wi]
                pair_words[pair].add(wi)

        merges: list[tuple[int, int]] = []
        for new_id in range(256, vocab_size - 1):
            if not pair_count:
                break
            # most frequent pair; ties broken by the pair itself so training is deterministic
            best = max(pair_count, key=lambda p: (pair_count[p], p))
            if pair_count[best] < 2:
                break
            merges.append(best)
            for wi in list(pair_words[best]):
                word, f = words[wi], freqs[wi]
                for pair in zip(word, word[1:]):              # remove this word's old pair counts
                    pair_count[pair] -= f
                    if pair_count[pair] <= 0:
                        del pair_count[pair]
                    pair_words[pair].discard(wi)
                merged, i = [], 0
                while i < len(word):                          # replace every occurrence of `best` by new_id
                    if i + 1 < len(word) and (word[i], word[i + 1]) == best:
                        merged.append(new_id)
                        i += 2
                    else:
                        merged.append(word[i])
                        i += 1
                words[wi] = merged
                for pair in zip(merged, merged[1:]):          # add the new pair counts
                    pair_count[pair] += f
                    pair_words[pair].add(wi)
            if verbose and (new_id - 255) % 200 == 0:
                print(f"  merge {new_id - 255:5d}: {cls(merges).vocab[new_id]!r}")
        return cls(merges)
    # endregion: bpe_train

    # region: bpe_encode
    def _encode_pretoken(self, token: str) -> list[int]:
        ids = list(token.encode("utf-8"))
        while len(ids) > 1:
            # among the adjacent pairs present, apply the merge that was learned first
            pair = min(zip(ids, ids[1:]), key=lambda p: self.rank.get(p, float("inf")))
            if pair not in self.rank:
                break
            new_id, out, i = 256 + self.rank[pair], [], 0
            while i < len(ids):
                if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        return ids

    def encode(self, text: str) -> list[int]:
        """Text -> ids. The literal string <|endoftext|> becomes the single separator id."""
        out: list[int] = []
        for i, doc in enumerate(text.split(END_OF_TEXT)):
            if i > 0:
                out.append(self.eot_id)
            for token in PRETOKEN.findall(doc):
                ids = self._cache.get(token)
                if ids is None:
                    ids = self._cache[token] = self._encode_pretoken(token)
                out.extend(ids)
        return out

    def decode(self, ids: list[int]) -> str:
        parts = [END_OF_TEXT.encode() if i == self.eot_id else self.vocab[i] for i in ids]
        return b"".join(parts).decode("utf-8", errors="replace")
    # endregion: bpe_encode

    def token_str(self, i: int) -> str:
        return END_OF_TEXT if i == self.eot_id else self.vocab[i].decode("utf-8", errors="replace")

    def to_json(self) -> dict:
        return {"kind": self.kind, "merges": [list(m) for m in self.merges]}

    @classmethod
    def from_json(cls, d: dict) -> "BPETokenizer":
        return cls([tuple(m) for m in d["merges"]])


Tokenizer = CharTokenizer | BPETokenizer


def save_tokenizer(tok: Tokenizer, path: Path) -> None:
    path.write_text(json.dumps(tok.to_json()), encoding="utf-8")


def load_tokenizer(path: Path) -> Tokenizer:
    d = json.loads(path.read_text(encoding="utf-8"))
    return CharTokenizer.from_json(d) if d["kind"] == "char" else BPETokenizer.from_json(d)
