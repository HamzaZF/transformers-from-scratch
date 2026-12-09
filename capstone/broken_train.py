"""Capstone part C: diagnose this training run.

    python capstone/broken_train.py          # needs data/char_smoke (python -m tfs.gpt.data --config configs/char_smoke.json)

This script trains a small character model on a slice of the tiny fables. It
runs without any error message, and it is wrong in FOUR separate ways. Each bug
is a single line (or a single missing line). They hide one another, so fix them
one at a time: run, read the numbers, form a hypothesis, test it, fix, run again.

Use the checks from lesson 14:
    1. Is the loss at step 0 about ln(vocabulary size)?
    2. Can the model overfit one batch?
    3. Does changing future tokens leave earlier logits unchanged (eval mode)?
    4. Do the gradient norms look sane?
    5. Do the samples match what the loss claims?
    6. Does validation loss behave like a loss on unseen text?

Do not diff against the reference solution until you have found all four.
Acceptance criteria are in capstone/README.md.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tfs.gpt.tokenizers import load_tokenizer  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data" / "char_smoke"
BLOCK, BATCH = 32, 32
D_MODEL, N_HEAD, N_LAYER = 64, 4, 2
STEPS, EVAL_EVERY, LR, CLIP = 1000, 100, 2e-3, 1.0
TRAIN_TOKENS = 5_000         # a deliberately tiny slice of the training split: about 19 fables


class Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.qkv = nn.Linear(D_MODEL, 3 * D_MODEL)
        self.proj = nn.Linear(D_MODEL, D_MODEL)
        self.register_buffer("mask", torch.triu(torch.ones(BLOCK, BLOCK, dtype=torch.bool)).view(1, 1, BLOCK, BLOCK))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = (t.view(B, T, N_HEAD, C // N_HEAD).transpose(1, 2) for t in self.qkv(x).split(C, dim=-1))
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(C // N_HEAD)
        scores = scores.masked_fill(~self.mask[:, :, :T, :T], float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        return self.proj((weights @ v).transpose(1, 2).contiguous().view(B, T, C))


class Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(D_MODEL), nn.LayerNorm(D_MODEL)
        self.attn = Attention()
        self.mlp = nn.Sequential(nn.Linear(D_MODEL, 4 * D_MODEL), nn.GELU(), nn.Linear(4 * D_MODEL, D_MODEL))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class TinyGPT(nn.Module):
    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.tok = nn.Embedding(vocab_size, D_MODEL)
        self.pos = nn.Embedding(BLOCK, D_MODEL)
        self.blocks = nn.ModuleList(Block() for _ in range(N_LAYER))
        self.ln_f = nn.LayerNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, vocab_size, bias=False)
        for p in self.parameters():
            if p.dim() >= 2:
                nn.init.normal_(p, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok(idx) + self.pos(torch.arange(idx.size(1)))
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))                       # (B, T, vocab) raw logits


def get_batch(data: np.ndarray, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    starts = torch.randint(len(data) - BLOCK - 1, (BATCH,), generator=g).tolist()
    x = torch.stack([torch.from_numpy(data[i: i + BLOCK].astype(np.int64)) for i in starts])
    y = torch.stack([torch.from_numpy(data[i + 1: i + BLOCK + 1].astype(np.int64)) for i in starts])
    return x, y


def loss_fn(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    probs = logits.softmax(dim=-1)
    return F.cross_entropy(probs.view(-1, probs.size(-1)), targets.view(-1))


@torch.no_grad()
def estimate(model: TinyGPT, data: np.ndarray, seed: int) -> float:
    model.eval()
    g = torch.Generator().manual_seed(seed)
    losses = [loss_fn(model(x), y).item() for x, y in (get_batch(data, g) for _ in range(10))]
    model.train()
    return sum(losses) / len(losses)


@torch.no_grad()
def sample(model: TinyGPT, tokenizer, prompt: str = "A clever fox", n: int = 60) -> str:
    model.eval()
    idx = torch.tensor([tokenizer.encode(prompt)])
    for _ in range(n):
        logits = model(idx[:, -BLOCK:])[:, -1]
        idx = torch.cat([idx, logits.argmax(-1, keepdim=True)], dim=1)       # greedy
    model.train()
    return tokenizer.decode(idx[0].tolist())


def main() -> None:
    torch.manual_seed(0)
    tokenizer = load_tokenizer(DATA / "tokenizer.json")
    train_data = np.memmap(DATA / "train.bin", dtype=np.uint16, mode="r")[:TRAIN_TOKENS]
    val_data = np.memmap(DATA / "val.bin", dtype=np.uint16, mode="r")
    model = TinyGPT(tokenizer.vocab_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
    g = torch.Generator().manual_seed(0)
    print(f"vocab {tokenizer.vocab_size} (ln V = {math.log(tokenizer.vocab_size):.3f}) | "
          f"training on {len(train_data):,} tokens | validation split has {len(val_data):,} tokens")

    grad_norm = float("nan")
    for step in range(STEPS + 1):
        if step % EVAL_EVERY == 0:
            train_loss = estimate(model, train_data, seed=1)
            val_loss = estimate(model, train_data, seed=2)
            print(f"step {step:4d} | train {train_loss:.4f} | val {val_loss:.4f} | grad norm {grad_norm:8.2f} | {sample(model, tokenizer)!r}")
        x, y = get_batch(train_data, g)
        loss = loss_fn(model(x), y)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP).item()
        optimizer.step()


if __name__ == "__main__":
    main()
