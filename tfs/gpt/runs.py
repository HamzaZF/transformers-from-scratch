"""Loading a trained run: checkpoint -> (model, tokenizer, config)."""

from __future__ import annotations

from pathlib import Path

import torch

from tfs.gpt.model import GPT, GPTConfig
from tfs.gpt.tokenizers import Tokenizer, load_tokenizer


def checkpoint_path(run: Path, which: str = "best") -> Path:
    """`which` is "best", "last", a step number, or a path to a .pt file."""
    if which in ("best", "last"):
        return run / f"ckpt_{which}.pt"
    if str(which).isdigit():
        return run / f"ckpt_step{int(which):06d}.pt"
    return Path(which)


# region: load_run
def load_run(run: str | Path, which: str = "best") -> tuple[GPT, Tokenizer, dict, dict]:
    """Rebuild the model from a checkpoint alone: the config is stored inside it."""
    run = Path(run)
    ckpt = torch.load(checkpoint_path(run, which), map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    tokenizer = load_tokenizer(run / "tokenizer.json")
    model = GPT(GPTConfig(vocab_size=tokenizer.vocab_size, **cfg["model"]))
    model.load_state_dict(ckpt["model"])
    model.eval()                      # turn dropout off for evaluation and generation
    return model, tokenizer, cfg, ckpt["state"]
# endregion: load_run
