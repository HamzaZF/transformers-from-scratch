"""Evaluate a checkpoint on a whole split (not a random sample of it).

    python -m tfs.gpt.evaluate --run runs/char_smoke
    python -m tfs.gpt.evaluate --run runs/char_smoke --ckpt last --split train

Reports the mean cross-entropy in nats per token, the perplexity exp(loss),
bits per token, and bits per character (so char and subword models can be compared).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tfs.gpt.data import load_split
from tfs.gpt.model import GPT
from tfs.gpt.runs import load_run


# region: full_loss
@torch.no_grad()
def full_loss(model: GPT, data: np.ndarray, batch_size: int = 64, max_tokens: int | None = None) -> tuple[float, int]:
    """Mean next-token cross-entropy over consecutive, non-overlapping windows.
    Every token in the split is predicted exactly once. Returns (loss, tokens scored)."""
    model.eval()
    T = model.cfg.block_size
    n_windows = (len(data) - 1) // T
    if max_tokens:
        n_windows = min(n_windows, max(1, max_tokens // T))
    total, count = 0.0, 0
    for start in range(0, n_windows, batch_size):
        idx = range(start, min(n_windows, start + batch_size))
        x = torch.stack([torch.from_numpy(data[i * T: i * T + T].astype(np.int64)) for i in idx])
        y = torch.stack([torch.from_numpy(data[i * T + 1: i * T + T + 1].astype(np.int64)) for i in idx])
        logits, _ = model(x)
        total += F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction="sum").item()
        count += y.numel()
    return total / count, count
# endregion: full_loss


def evaluate(run: Path, which: str = "best", split: str = "val", max_tokens: int | None = None) -> dict:
    model, _, cfg, state = load_run(run, which)
    data = load_split(cfg["data"]["dir"], split)
    loss, n = full_loss(model, data, max_tokens=max_tokens)
    meta = json.loads((Path(cfg["data"]["dir"]) / "meta.json").read_text(encoding="utf-8"))
    bits = loss / math.log(2)
    return {"run": str(run), "checkpoint": which, "checkpoint_step": state["step"], "split": split, "tokens_scored": n,
            "loss_nats_per_token": loss, "perplexity": math.exp(loss), "bits_per_token": bits,
            "bits_per_char": bits / meta["chars_per_token"], "uniform_baseline_loss": math.log(meta["vocab_size"])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--ckpt", default="best", help='"best", "last", a snapshot step, or a path')
    ap.add_argument("--split", default="val", choices=["train", "val"])
    ap.add_argument("--max-tokens", type=int, default=None)
    args = ap.parse_args()
    r = evaluate(args.run, args.ckpt, args.split, args.max_tokens)
    print(f"{r['run']} [{r['checkpoint']} @ step {r['checkpoint_step']}] on {r['split']} ({r['tokens_scored']:,} tokens)")
    print(f"  loss        {r['loss_nats_per_token']:.4f} nats/token   (uniform guessing: {r['uniform_baseline_loss']:.4f})")
    print(f"  perplexity  {r['perplexity']:.3f}")
    print(f"  bits/token  {r['bits_per_token']:.4f}   bits/char {r['bits_per_char']:.4f}")
    (args.run / f"eval_{r['split']}_{r['checkpoint']}.json").write_text(json.dumps(r, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
