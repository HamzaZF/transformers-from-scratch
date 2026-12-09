"""Train the 2017 Transformer on the toy translation task.

    python -m tfs.paper.train                 # about a minute on a laptop CPU
    python -m tfs.paper.train --no-positional-encoding --out runs/toy_translation_nope

Uses the paper's optimiser settings (Adam, beta1 = 0.9, beta2 = 0.98, eps = 1e-9),
the paper's learning-rate schedule and label smoothing 0.1.

SIMPLIFICATIONS relative to the paper (section 5), all labelled in the lesson:
  * a model small enough to inspect by eye: N = 2, d_model = 16, h = 2, d_ff = 64
    (paper base model: N = 6, d_model = 512, h = 8, d_ff = 2048)
  * warmup_steps = 400 instead of 4000, because the whole run is 3000 steps
  * fixed batches of 64 sentence pairs instead of ~25,000 tokens per batch
  * greedy decoding instead of beam search; no checkpoint averaging; no BLEU,
    the metric is exact-match accuracy on held-out sentences
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

from tfs.hardware import hardware
from tfs.paper.model import Transformer, TransformerConfig, count_parameters, translation_loss
from tfs.paper.schedule import noam_lr
from tfs.paper.toy_translation import ORDER_SENSITIVE, collate, generate_pairs, make_dataset

PATTERN_OF = {(de, en): pattern for de, en, pattern in generate_pairs()}


@torch.no_grad()
def evaluate(model: Transformer, vocab, pairs) -> dict[str, float]:
    """Held-out cross-entropy (no label smoothing, so exp(loss) is a perplexity)
    and exact-match accuracy of greedy decoding."""
    model.eval()
    batch = collate(pairs, vocab)
    logits = model(batch.src, batch.tgt_in)
    loss = translation_loss(logits, batch.labels, vocab.pad_id, label_smoothing=0.0).item()
    out = model.greedy_decode(batch.src, vocab.bos_id, vocab.eos_id, max_len=batch.labels.size(1) + 2)
    hyps = [vocab.decode(row.tolist()) for row in out]
    correct = [h == en for h, (_, en) in zip(hyps, pairs)]
    # the patterns whose meaning depends on word order ("anna sieht ben" vs "ben sieht anna")
    order = [c for c, pair in zip(correct, pairs) if PATTERN_OF[pair] in ORDER_SENSITIVE]
    model.train()
    return {"heldout_loss": loss, "heldout_ppl": math.exp(loss), "exact_match": sum(correct) / len(correct),
            "exact_match_order_sensitive": sum(order) / max(1, len(order))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--d-model", type=int, default=16)
    ap.add_argument("--heads", type=int, default=2)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--d-ff", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=400)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-positional-encoding", action="store_true", help="ablation: remove the positional encoding")
    ap.add_argument("--out", type=Path, default=Path("runs/toy_translation"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    vocab, train_pairs, heldout_pairs = make_dataset(seed=args.seed)
    cfg = TransformerConfig(
        vocab_size=len(vocab), d_model=args.d_model, n_heads=args.heads, d_ff=args.d_ff, n_layers=args.layers,
        dropout=args.dropout, max_len=32, pad_id=vocab.pad_id, use_positional_encoding=not args.no_positional_encoding,
    )
    model = Transformer(cfg)
    # region: optimizer
    # lr=1.0 so that LambdaLR's multiplier IS the learning rate from the paper's formula
    optimizer = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: noam_lr(s + 1, cfg.d_model, args.warmup))
    # endregion: optimizer
    print(f"vocab {len(vocab)} | train pairs {len(train_pairs)} | held-out pairs {len(heldout_pairs)} | "
          f"parameters {count_parameters(model):,}")

    metrics, tokens, running, t0 = [], 0, None, time.perf_counter()
    model.train()
    for step in range(1, args.steps + 1):
        batch = collate(rng.sample(train_pairs, args.batch_size), vocab)
        # region: train_step
        logits = model(batch.src, batch.tgt_in)                  # teacher forcing: the decoder reads the true prefix
        loss = translation_loss(logits, batch.labels, vocab.pad_id, args.label_smoothing)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        # endregion: train_step
        tokens += int((batch.src != vocab.pad_id).sum() + (batch.labels != vocab.pad_id).sum())
        running = loss.item() if running is None else 0.95 * running + 0.05 * loss.item()
        if step % args.eval_every == 0 or step == 1 or step == args.steps:
            row = {"step": step, "train_loss": running, "lr": scheduler.get_last_lr()[0],
                   "elapsed_s": time.perf_counter() - t0, **evaluate(model, vocab, heldout_pairs)}
            metrics.append(row)
            print(f"step {step:5d} | train loss {row['train_loss']:.4f} | held-out loss {row['heldout_loss']:.4f} "
                  f"| exact match {row['exact_match'] * 100:5.1f}% (order-sensitive {row['exact_match_order_sensitive'] * 100:5.1f}%) "
                  f"| lr {row['lr']:.5f}")

    runtime = time.perf_counter() - t0
    summary = {
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "config": cfg.to_dict(), "parameters": count_parameters(model),
        "train_pairs": len(train_pairs), "heldout_pairs": len(heldout_pairs),
        "tokens_processed": tokens, "runtime_s": runtime, "tokens_per_s": tokens / runtime,
        "hardware": hardware(),
        "final": metrics[-1], "metrics": metrics,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict(), "vocab": vocab.itos, "seed": args.seed}, args.out / "model.pt")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"done in {runtime:.1f}s | {tokens:,} tokens | {tokens / runtime:,.0f} tokens/s | saved {args.out / 'model.pt'}")


if __name__ == "__main__":
    main()
