"""Experiment configuration: one JSON file per experiment, merged over defaults.

Every command takes --config and optional --set overrides, for example

    python -m tfs.gpt.train --config configs/char_smoke.json --set train.lr=0.0005 model.d_model=96
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

DEFAULTS: dict[str, Any] = {
    "name": "run",
    "data": {
        "source": "data/tiny_fables.txt",   # one file (split by document), or {"train": path, "val": path}
        "tokenizer": "char",                # "char" or "bpe"
        "vocab_size": 512,                  # bpe only
        "doc_separator": "\n\n",            # how documents are separated in the source file(s)
        "val_fraction": 0.1,                # single-file sources: fraction of DOCUMENTS held out
        "split_seed": 0,
        "dir": None,                        # where the encoded data lives; default data/<name>
    },
    "model": {"block_size": 64, "n_layer": 2, "n_head": 2, "d_model": 64, "dropout": 0.1, "bias": True},
    "train": {
        "batch_size": 32,
        "max_steps": 2000,
        "token_budget": None,               # if set, max_steps = ceil(token_budget / (batch_size * block_size))
        "lr": 1e-3,                         # peak learning rate
        "min_lr": 1e-4,                     # floor of the cosine decay
        "warmup_steps": 100,
        "weight_decay": 0.1,
        "beta1": 0.9,
        "beta2": 0.99,
        "grad_clip": 1.0,                   # max global gradient norm; 0 disables clipping
        "eval_every": 100,
        "eval_iters": 20,                   # batches used for each loss estimate
        "snapshot_steps": None,             # steps whose checkpoints are kept for sample replay; default: 8 spread out
        "train_fraction": 1.0,              # use only the first fraction of the training tokens (overfitting demo)
        "seed": 0,
        "threads": None,                    # torch.set_num_threads; None keeps PyTorch's default
    },
    "sample": {"prompt": "\n", "max_new_tokens": 200, "temperature": 0.8, "top_k": 40, "top_p": None},
}


def _merge(base: dict, update: dict) -> dict:
    for k, v in update.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: str | Path | None, overrides: list[str] | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path is not None:
        _merge(cfg, json.loads(Path(path).read_text(encoding="utf-8")))
    for item in overrides or []:
        key, _, raw = item.partition("=")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node[p]
        if leaf not in node:
            raise KeyError(f"unknown config key: {key}")
        node[leaf] = value
    return finalize(cfg)


def finalize(cfg: dict) -> dict:
    """Fill in the derived fields (data directory, step count, snapshot steps)."""
    cfg["data"]["dir"] = cfg["data"]["dir"] or f"data/{cfg['name']}"
    t, m = cfg["train"], cfg["model"]
    tokens_per_step = t["batch_size"] * m["block_size"]
    if t["token_budget"]:
        t["max_steps"] = math.ceil(t["token_budget"] / tokens_per_step)
    t["eval_every"] = max(1, min(t["eval_every"], t["max_steps"]))
    if t["snapshot_steps"] is None:
        e = t["eval_every"]
        fractions = [0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0]
        t["snapshot_steps"] = sorted({min(t["max_steps"], round(f * t["max_steps"] / e) * e) for f in fractions})
    return cfg


def run_dir(cfg: dict, out: str | Path | None = None) -> Path:
    return Path(out) if out else Path("runs") / cfg["name"]
