"""Prepare a text corpus for language-model training.

    python -m tfs.gpt.data --config configs/char_smoke.json

Steps, in this order (the order matters):
  1. split the documents into train and validation
  2. fit the tokenizer on the TRAINING split only
  3. encode both splits with that tokenizer
  4. write train.bin / val.bin (uint16 token ids), tokenizer.json and meta.json
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from tfs.gpt.config import load_config
from tfs.gpt.tokenizers import END_OF_TEXT, BPETokenizer, CharTokenizer, save_tokenizer


def read_documents(path: Path, separator: str) -> list[str]:
    if not path.exists():
        hint = "run: python scripts/make_tiny_corpus.py" if "tiny_fables" in path.name else \
               "run: python scripts/download_tinystories.py" if "tinystories" in str(path).lower() else "check data.source"
        raise FileNotFoundError(f"{path} not found ({hint})")
    text = path.read_text(encoding="utf-8")
    return [d.strip() for d in text.split(separator) if d.strip()]


# region: split
def split_documents(docs: list[str], val_fraction: float, seed: int) -> tuple[list[str], list[str]]:
    """Hold out whole documents, never fragments: a story is either entirely in
    train or entirely in validation, so validation text is genuinely unseen."""
    order = list(range(len(docs)))
    random.Random(seed).shuffle(order)
    n_val = max(1, round(len(docs) * val_fraction))
    val_idx = set(order[:n_val])
    train = [d for i, d in enumerate(docs) if i not in val_idx]
    val = [d for i, d in enumerate(docs) if i in val_idx]
    return train, val
# endregion: split


def join_documents(docs: list[str], tokenizer_kind: str) -> str:
    """Char models see a blank line between documents; BPE models see <|endoftext|>."""
    if tokenizer_kind == "bpe":
        return "".join(d + END_OF_TEXT for d in docs)
    return "\n\n".join(docs) + "\n\n"


def prepare(cfg: dict, verbose: bool = True) -> dict:
    d = cfg["data"]
    out = Path(d["dir"])
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # 1) split
    if isinstance(d["source"], dict):       # the corpus ships with its own split (TinyStories)
        train_docs = read_documents(Path(d["source"]["train"]), d["doc_separator"])
        val_docs = read_documents(Path(d["source"]["val"]), d["doc_separator"])
    else:
        train_docs, val_docs = split_documents(read_documents(Path(d["source"]), d["doc_separator"]), d["val_fraction"], d["split_seed"])
    train_text = join_documents(train_docs, d["tokenizer"])
    val_text = join_documents(val_docs, d["tokenizer"])

    # region: fit_tokenizer
    # 2) fit the tokenizer on the training split ONLY; val_text is not passed in
    if d["tokenizer"] == "char":
        tokenizer = CharTokenizer.train(train_text)
    else:
        tokenizer = BPETokenizer.train(train_text, d["vocab_size"], verbose=verbose)
    # endregion: fit_tokenizer
    assert tokenizer.vocab_size <= 65536, "token ids are stored as uint16"

    # 3) encode both splits
    train_ids = np.array(tokenizer.encode(train_text), dtype=np.uint16)
    val_ids = np.array(tokenizer.encode(val_text), dtype=np.uint16)
    unk = int((val_ids == getattr(tokenizer, "unk_id", -1)).sum())

    # 4) write
    train_ids.tofile(out / "train.bin")
    val_ids.tofile(out / "val.bin")
    save_tokenizer(tokenizer, out / "tokenizer.json")
    meta = {
        "tokenizer": d["tokenizer"], "vocab_size": tokenizer.vocab_size,
        "train_documents": len(train_docs), "val_documents": len(val_docs),
        "train_chars": len(train_text), "val_chars": len(val_text),
        "train_tokens": int(len(train_ids)), "val_tokens": int(len(val_ids)),
        "chars_per_token": len(train_text) / len(train_ids),
        "val_unknown_tokens": unk, "source": d["source"], "split_seed": d["split_seed"],
        "tokenizer_fitted_on": "train split only", "prepare_seconds": round(time.perf_counter() - t0, 2),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    if verbose:
        print(f"{out}: tokenizer={meta['tokenizer']} vocab={meta['vocab_size']} | train {meta['train_tokens']:,} tokens "
              f"({meta['train_documents']:,} docs) | val {meta['val_tokens']:,} tokens ({meta['val_documents']:,} docs) "
              f"| {meta['chars_per_token']:.2f} chars/token | {meta['prepare_seconds']}s")
    return meta


def load_split(data_dir: str | Path, split: str) -> np.ndarray:
    """Memory-map a token file: nothing is read until a batch asks for it."""
    path = Path(data_dir) / f"{split}.bin"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Prepare the data first: python -m tfs.gpt.data --config <config>")
    return np.memmap(path, dtype=np.uint16, mode="r")


# region: get_batch
def get_batch(data: np.ndarray, block_size: int, batch_size: int, generator: torch.Generator) -> tuple[Tensor, Tensor]:
    """Sample `batch_size` random windows. The label is the input shifted by ONE token:

        x = data[i     : i + block_size]         what the model reads
        y = data[i + 1 : i + block_size + 1]     what it must predict at each position
    """
    starts = torch.randint(len(data) - block_size - 1, (batch_size,), generator=generator).tolist()
    x = torch.stack([torch.from_numpy(data[i: i + block_size].astype(np.int64)) for i in starts])
    y = torch.stack([torch.from_numpy(data[i + 1: i + block_size + 1].astype(np.int64)) for i in starts])
    return x, y     # both (batch_size, block_size)
# endregion: get_batch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    prepare(load_config(args.config, args.set))


if __name__ == "__main__":
    main()
