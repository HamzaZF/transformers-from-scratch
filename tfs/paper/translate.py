"""Translate toy-German sentences with the trained model.

    python -m tfs.paper.translate "heute trinkt sie kaffee" "wir wollen brot kaufen"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from tfs.paper.model import Transformer, TransformerConfig
from tfs.paper.toy_translation import Vocab, collate, generate_pairs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sentences", nargs="+", help="lower-case toy-German sentences")
    ap.add_argument("--run", type=Path, default=Path("runs/toy_translation"))
    args = ap.parse_args()

    ckpt = torch.load(args.run / "model.pt", map_location="cpu", weights_only=True)
    model = Transformer(TransformerConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["state_dict"])
    vocab = Vocab(generate_pairs())
    for sentence in args.sentences:
        unknown = [w for w in sentence.split() if w not in vocab.stoi]
        if unknown:
            print(f"{sentence!r}: words outside the toy vocabulary: {unknown}")
            continue
        out = model.greedy_decode(collate([(sentence, "")], vocab).src, vocab.bos_id, vocab.eos_id, max_len=12)
        print(f"{sentence}  ->  {vocab.decode(out[0].tolist())}")


if __name__ == "__main__":
    main()
