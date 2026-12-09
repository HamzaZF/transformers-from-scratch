"""Train a decoder-only language model from random initialisation.

    python -m tfs.gpt.train --config configs/char_smoke.json              # train
    python -m tfs.gpt.train --config configs/char_smoke.json --resume     # continue from runs/<name>/ckpt_last.pt
    python -m tfs.gpt.train --config configs/char_smoke.json --stop-at 600   # simulate an interruption

Writes to runs/<name>/:
    metrics.jsonl     one line per evaluation: step, tokens, train/val loss, lr, grad norm, time
    ckpt_last.pt      everything needed to resume exactly (model, optimizer, step, RNG states)
    ckpt_best.pt      the checkpoint with the lowest validation loss so far
    ckpt_step*.pt     snapshots kept for replaying samples in the training lab
    summary.json      hardware, tokens processed, runtime, final losses
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import torch

from tfs.gpt.config import load_config, run_dir
from tfs.gpt.data import get_batch, load_split
from tfs.gpt.model import GPT, GPTConfig
from tfs.hardware import hardware


# region: lr_schedule
def lr_at(step: int, t: dict) -> float:
    """Linear warm-up to t['lr'], then cosine decay to t['min_lr'] at max_steps."""
    if step < t["warmup_steps"]:
        return t["lr"] * (step + 1) / t["warmup_steps"]
    progress = (step - t["warmup_steps"]) / max(1, t["max_steps"] - t["warmup_steps"])
    return t["min_lr"] + 0.5 * (t["lr"] - t["min_lr"]) * (1.0 + math.cos(math.pi * min(1.0, progress)))
# endregion: lr_schedule


# region: optimizer
def configure_optimizer(model: GPT, t: dict) -> torch.optim.AdamW:
    """AdamW with weight decay on the weight matrices only. Biases, LayerNorm
    gains and biases (all 1-D) are not decayed: shrinking them has no regularising role."""
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": t["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=t["lr"], betas=(t["beta1"], t["beta2"]))
# endregion: optimizer


@torch.no_grad()
def estimate_loss(model: GPT, data, cfg: dict, seed: int = 1234) -> float:
    """Mean loss over eval_iters batches. The generator is re-seeded every call, so
    every evaluation sees the SAME batches and the curve is not blurred by sampling noise."""
    model.eval()
    g = torch.Generator().manual_seed(seed)
    m, t = cfg["model"], cfg["train"]
    losses = [model(*get_batch(data, m["block_size"], t["batch_size"], g))[1].item() for _ in range(t["eval_iters"])]
    model.train()
    return sum(losses) / len(losses)


def train(cfg: dict, out: Path, resume: bool = False, stop_at: int | None = None, quiet: bool = False) -> dict:
    t, m = cfg["train"], cfg["model"]
    out.mkdir(parents=True, exist_ok=True)
    if t["threads"]:
        torch.set_num_threads(t["threads"])
    say = (lambda *a: None) if quiet else print

    data_dir = Path(cfg["data"]["dir"])
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    train_data, val_data = load_split(data_dir, "train"), load_split(data_dir, "val")
    if t["train_fraction"] < 1.0:
        train_data = train_data[: max(m["block_size"] + 2, int(len(train_data) * t["train_fraction"]))]
    shutil.copyfile(data_dir / "tokenizer.json", out / "tokenizer.json")     # a run directory is self-contained

    torch.manual_seed(t["seed"])
    model = GPT(GPTConfig(vocab_size=meta["vocab_size"], **m))
    optimizer = configure_optimizer(model, t)
    batch_rng = torch.Generator().manual_seed(t["seed"])
    state = {"step": 0, "tokens": 0, "train_s": 0.0, "wall_s": 0.0, "best_val": float("inf")}
    metrics_path = out / "metrics.jsonl"

    if resume:
        # region: resume
        ckpt = torch.load(out / "ckpt_last.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])       # Adam's running averages m and v
        torch.set_rng_state(ckpt["torch_rng"])             # dropout continues the same random stream
        batch_rng.set_state(ckpt["batch_rng"])             # and so does batch sampling
        state = ckpt["state"]
        # endregion: resume
        rows = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        rows = [r for r in rows if r["step"] <= state["step"]]
        metrics_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        say(f"resumed from step {state['step']} ({state['tokens']:,} tokens seen)")
    else:
        metrics_path.write_text("", encoding="utf-8")
        for old in out.glob("ckpt_*.pt"):
            old.unlink()

    def save(path: Path) -> None:
        # region: checkpoint
        torch.save({
            "model": model.state_dict(),            # the weights
            "optimizer": optimizer.state_dict(),    # AdamW moment estimates: without them a resumed run stumbles
            "state": state,                         # step, tokens seen, best validation loss, timers
            "config": cfg,                          # enough to rebuild the model without the config file
            "torch_rng": torch.get_rng_state(),
            "batch_rng": batch_rng.get_state(),
        }, path)
        # endregion: checkpoint

    say(f"{cfg['name']}: {model.num_parameters():,} parameters | vocab {meta['vocab_size']} | block {m['block_size']} | "
        f"{t['max_steps']} steps x {t['batch_size'] * m['block_size']:,} tokens = {t['max_steps'] * t['batch_size'] * m['block_size']:,} training tokens")

    model.train()
    grad_norm, batch_loss = float("nan"), float("nan")
    just_resumed = resume
    wall0 = time.perf_counter() - state["wall_s"]
    while True:
        step = state["step"]
        if (step % t["eval_every"] == 0 or step == t["max_steps"]) and not just_resumed:
            state["wall_s"] = time.perf_counter() - wall0
            row = {"step": step, "tokens": state["tokens"], "train_loss": estimate_loss(model, train_data, cfg),
                   "val_loss": estimate_loss(model, val_data, cfg), "lr": lr_at(min(step, t["max_steps"] - 1), t),
                   "grad_norm": grad_norm, "batch_loss": batch_loss, "train_s": state["train_s"], "wall_s": state["wall_s"]}
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            improved = row["val_loss"] < state["best_val"]
            state["best_val"] = min(state["best_val"], row["val_loss"])
            save(out / "ckpt_last.pt")
            if improved:
                shutil.copyfile(out / "ckpt_last.pt", out / "ckpt_best.pt")
            if step in t["snapshot_steps"]:
                shutil.copyfile(out / "ckpt_last.pt", out / f"ckpt_step{step:06d}.pt")
            say(f"step {step:6d} | train {row['train_loss']:.4f} | val {row['val_loss']:.4f} | lr {row['lr']:.2e} | "
                f"grad norm {grad_norm:.2f} | {state['train_s']:.0f}s{' *' if improved else ''}")
        just_resumed = False
        if step >= t["max_steps"]:
            break
        if stop_at is not None and step >= stop_at:
            save(out / "ckpt_last.pt")
            say(f"stopped at step {step} (simulated interruption); continue with --resume")
            return {"stopped_at": step}

        # region: train_step
        tic = time.perf_counter()
        lr = lr_at(step, t)
        for group in optimizer.param_groups:
            group["lr"] = lr
        x, y = get_batch(train_data, m["block_size"], t["batch_size"], batch_rng)   # (B, T) each; y is x shifted by one
        _, loss = model(x, y)                       # forward: logits, then cross-entropy against the next tokens
        optimizer.zero_grad(set_to_none=True)
        loss.backward()                             # backpropagation: d loss / d every parameter
        # rescale the whole gradient if its global L2 norm exceeds grad_clip (returns the norm BEFORE clipping)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"] or float("inf")).item()
        optimizer.step()                            # AdamW update
        # endregion: train_step
        batch_loss = loss.item()
        state["step"] += 1
        state["tokens"] += x.numel()
        state["train_s"] += time.perf_counter() - tic

    rows = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    final = rows[-1]
    summary = {
        "name": cfg["name"], "parameters": model.num_parameters(), "config": cfg, "data": meta, "hardware": hardware(),
        "steps": state["step"], "tokens_processed": state["tokens"],
        "train_seconds": round(state["train_s"], 2), "wall_seconds": round(state["wall_s"], 2),
        "tokens_per_second": round(state["tokens"] / max(state["train_s"], 1e-9)),
        "final_train_loss": final["train_loss"], "final_val_loss": final["val_loss"], "final_val_perplexity": math.exp(final["val_loss"]),
        "best_val_loss": state["best_val"], "best_val_step": min(rows, key=lambda r: r["val_loss"])["step"],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    say(f"done: {state['tokens']:,} tokens in {state['train_s']:.1f}s of training ({summary['tokens_per_second']:,} tokens/s), "
        f"wall {state['wall_s']:.1f}s | final val loss {final['val_loss']:.4f} (perplexity {summary['final_val_perplexity']:.2f}) | {out}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values, e.g. train.lr=0.0005")
    ap.add_argument("--out", default=None, help="run directory (default runs/<name>)")
    ap.add_argument("--resume", action="store_true", help="continue from ckpt_last.pt in the run directory")
    ap.add_argument("--stop-at", type=int, default=None, help="stop after this many steps, to practise resuming")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    train(cfg, run_dir(cfg, args.out), resume=args.resume, stop_at=args.stop_at)


if __name__ == "__main__":
    main()
