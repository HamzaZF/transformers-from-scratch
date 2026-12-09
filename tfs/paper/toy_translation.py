"""A tiny synthetic German -> English translation task.

Every sentence pair is generated from a hand-written grammar with nine sentence
patterns. The patterns were chosen so that the task cannot be solved by copying
word for word: the English verb form depends on the subject ("he drinks" vs
"we drink"), and German puts participles and infinitives at the end of the
clause and inverts subject and verb after an adverb, so the alignment between
source and target positions is not monotonic. Three patterns with two names
("anna sieht ben" / "ben sieht anna") make the meaning depend on word order.

SIMPLIFICATIONS relative to the paper's WMT 2014 setup (all deliberate):
  * 2,700 synthetic sentence pairs instead of 4.5 million real ones
  * whole words as tokens (about 100 of them) instead of ~37,000 BPE subwords
  * the grammar covers a toy fragment of German; it is not a model of the language
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch
from torch import Tensor

PAD, BOS, EOS = "<pad>", "<bos>", "<eos>"

# (German, English, person index: 0 = ich, 1 = du, 2 = er/sie, 3 = wir)
SUBJECTS = [("ich", "i", 0), ("du", "you", 1), ("er", "he", 2), ("sie", "she", 2), ("wir", "we", 3)]

# German: present forms for [ich, du, er/sie, wir], participle, infinitive. English: base, 3rd person, participle.
VERBS = [
    (["trinke", "trinkst", "trinkt", "trinken"], "getrunken", "trinken", "drink", "drinks", "drunk"),
    (["esse", "isst", "isst", "essen"], "gegessen", "essen", "eat", "eats", "eaten"),
    (["sehe", "siehst", "sieht", "sehen"], "gesehen", "sehen", "see", "sees", "seen"),
    (["kaufe", "kaufst", "kauft", "kaufen"], "gekauft", "kaufen", "buy", "buys", "bought"),
    (["liebe", "liebst", "liebt", "lieben"], "geliebt", "lieben", "love", "loves", "loved"),
    (["hole", "holst", "holt", "holen"], "geholt", "holen", "fetch", "fetches", "fetched"),
]
OBJECTS = [("tee", "tea"), ("kaffee", "coffee"), ("brot", "bread"), ("wasser", "water"),
           ("kuchen", "cake"), ("reis", "rice"), ("suppe", "soup"), ("obst", "fruit")]
ADVERBS = [("heute", "today"), ("jetzt", "now"), ("hier", "here")]
HABEN = ["habe", "hast", "hat", "haben"]
WOLLEN = ["will", "willst", "will", "wollen"]
# Names are the same token in both languages (as with real shared subword vocabularies).
# "anna sieht ben" and "ben sieht anna" contain the same words in a different order, so
# these patterns can only be translated by a model that knows where each word stands.
NAMES = ["anna", "ben", "clara", "david", "emma"]
PERSON_VERBS = [2, 4, 5]   # indices into VERBS: see, love, fetch
ORDER_SENSITIVE = ("names", "names+perfect", "names+adverb")


def generate_pairs() -> list[tuple[str, str, str]]:
    """All (german, english, pattern) triples of the grammar: 2,700 sentence pairs."""
    pairs = []
    for a in NAMES:
        for b in NAMES:
            if a == b:
                continue
            for vi in PERSON_VERBS:
                present, participle, _, _, third_form, en_participle = VERBS[vi]
                pairs.append((f"{a} {present[2]} {b}", f"{a} {third_form} {b}", "names"))
                pairs.append((f"{a} hat {b} {participle}", f"{a} has {en_participle} {b}", "names+perfect"))
                for a_de, a_en in ADVERBS:
                    pairs.append((f"{a_de} {present[2]} {a} {b}", f"{a_en} {a} {third_form} {b}", "names+adverb"))
    for s_de, s_en, person in SUBJECTS:
        third = person == 2
        for present, participle, infinitive, base, third_form, en_participle in VERBS:
            v_de, v_en = present[person], (third_form if third else base)
            have_de, have_en = HABEN[person], ("has" if third else "have")
            for o_de, o_en in OBJECTS:
                pairs += [
                    (f"{s_de} {v_de} {o_de}", f"{s_en} {v_en} {o_en}", "present"),
                    (f"{s_de} {v_de} {o_de} nicht", f"{s_en} {'does' if third else 'do'} not {base} {o_en}", "negation"),
                    (f"{s_de} {have_de} {o_de} {participle}", f"{s_en} {have_en} {en_participle} {o_en}", "perfect"),
                    (f"{s_de} {WOLLEN[person]} {o_de} {infinitive}", f"{s_en} {'wants' if third else 'want'} to {base} {o_en}", "modal"),
                ]
                for a_de, a_en in ADVERBS:
                    pairs += [
                        (f"{a_de} {v_de} {s_de} {o_de}", f"{a_en} {s_en} {v_en} {o_en}", "adverb"),
                        (f"{a_de} {have_de} {s_de} {o_de} {participle}", f"{a_en} {s_en} {have_en} {en_participle} {o_en}", "adverb+perfect"),
                    ]
    return pairs


# These pairs are always held out, because the course's 3D trace uses them:
# the model has never seen them during training.
TRACE_EXAMPLE = ("jetzt hat er suppe gegessen", "now he has eaten soup")
SHORT_EXAMPLE = ("ich trinke tee", "i drink tea")


class Vocab:
    """One joint vocabulary for both languages, as in the paper (section 5.1)."""

    def __init__(self, pairs: list[tuple[str, str, str]]):
        words = sorted({w for de, en, _ in pairs for w in (de + " " + en).split()})
        self.itos = [PAD, BOS, EOS] + words
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.pad_id, self.bos_id, self.eos_id = 0, 1, 2

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        return [self.stoi[w] for w in text.split()]

    def decode(self, ids: list[int]) -> str:
        words = []
        for i in ids:
            if i == self.eos_id:
                break
            if i not in (self.pad_id, self.bos_id):
                words.append(self.itos[i])
        return " ".join(words)


@dataclass
class Batch:
    src: Tensor      # (B, S)  source ids + <eos>, padded
    tgt_in: Tensor   # (B, T)  <bos> + target ids: what the decoder reads
    labels: Tensor   # (B, T)  target ids + <eos>: what the decoder must predict


# region: collate
def collate(pairs: list[tuple[str, str]], vocab: Vocab) -> Batch:
    """Turn sentence pairs into padded id tensors with the target shifted right."""
    src = [vocab.encode(de) + [vocab.eos_id] for de, _ in pairs]
    tgt = [vocab.encode(en) for _, en in pairs]
    S = max(len(s) for s in src)
    T = max(len(t) for t in tgt) + 1
    pad = vocab.pad_id
    return Batch(
        src=torch.tensor([s + [pad] * (S - len(s)) for s in src]),
        tgt_in=torch.tensor([[vocab.bos_id] + t + [pad] * (T - 1 - len(t)) for t in tgt]),   # <bos> y1 y2 ...
        labels=torch.tensor([t + [vocab.eos_id] + [pad] * (T - 1 - len(t)) for t in tgt]),   # y1 y2 ... <eos>
    )
# endregion: collate


def make_dataset(seed: int = 0, heldout_fraction: float = 0.15):
    """Deterministic train / held-out split over sentence pairs (not over tokens)."""
    all_pairs = generate_pairs()
    vocab = Vocab(all_pairs)
    forced = {TRACE_EXAMPLE, SHORT_EXAMPLE}
    rest = [(de, en) for de, en, _ in all_pairs if (de, en) not in forced]
    random.Random(seed).shuffle(rest)
    n_held = int(len(all_pairs) * heldout_fraction) - len(forced)
    heldout = sorted(forced) + rest[:n_held]
    train = rest[n_held:]
    assert not set(train) & set(heldout)
    return vocab, train, heldout
