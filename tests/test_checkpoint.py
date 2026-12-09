"""Stage 3 acceptance test: a CPU run saves a checkpoint, reloads it and generates text.
Also: resuming from a checkpoint reproduces the uninterrupted run exactly."""

import copy
import json
import random
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from make_tiny_corpus import make_story  # noqa: E402

from tfs.gpt.config import DEFAULTS, finalize
from tfs.gpt.data import load_split, prepare
from tfs.gpt.evaluate import full_loss
from tfs.gpt.generate import generate_text
from tfs.gpt.runs import load_run
from tfs.gpt.train import estimate_loss, train


def make_config(tmp: Path, name: str, steps: int = 60) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    cfg["name"] = name
    cfg["data"].update(source=str(tmp / "corpus.txt"), tokenizer="char", dir=str(tmp / "data"))
    cfg["model"].update(block_size=32, n_layer=2, n_head=2, d_model=32, dropout=0.1)
    cfg["train"].update(batch_size=16, max_steps=steps, eval_every=20, eval_iters=4, warmup_steps=10, lr=3e-3, threads=1)
    cfg["sample"].update(prompt="A ", max_new_tokens=40)
    return finalize(cfg)


@pytest.fixture(scope="module")
def workspace(tmp_path_factory) -> Path:
    tmp = tmp_path_factory.mktemp("gpt_run")
    rng = random.Random(0)
    (tmp / "corpus.txt").write_text("\n\n".join(make_story(rng) for _ in range(120)), encoding="utf-8")
    prepare(make_config(tmp, "prep"), verbose=False)
    return tmp


@pytest.mark.slow
def test_cpu_run_saves_a_checkpoint_reloads_it_and_generates_text(workspace: Path):
    cfg = make_config(workspace, "smoke")
    run = workspace / "runs" / "smoke"
    summary = train(cfg, run, quiet=True)

    # 1) the run wrote checkpoints and real metrics
    assert (run / "ckpt_last.pt").exists() and (run / "ckpt_best.pt").exists() and (run / "tokenizer.json").exists()
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [0, 20, 40, 60]
    assert rows[-1]["val_loss"] < rows[0]["val_loss"] - 0.5, "the loss should fall during the smoke run"
    assert summary["tokens_processed"] == 60 * 16 * 32

    # 2) reloading reproduces the model: the reloaded weights give the logged validation loss
    model, tokenizer, loaded_cfg, state = load_run(run, "last")
    assert state["step"] == 60 and not model.training
    val = load_split(loaded_cfg["data"]["dir"], "val")
    assert estimate_loss(model, val, loaded_cfg) == pytest.approx(rows[-1]["val_loss"], abs=1e-6)
    loss, n = full_loss(model, val)
    assert n > 1000 and loss < rows[0]["val_loss"]

    # 3) it generates text, deterministically for a fixed seed
    text = generate_text(model, tokenizer, "A ", 40, seed=0, temperature=0.8, top_k=20)
    again = generate_text(model, tokenizer, "A ", 40, seed=0, temperature=0.8, top_k=20)
    other = generate_text(model, tokenizer, "A ", 40, seed=1, temperature=0.8, top_k=20)
    assert isinstance(text, str) and len(text) == 40 and text == again and text != other
    assert set(text) <= set(tokenizer.chars)
    greedy = generate_text(model, tokenizer, "A ", 40, greedy=True)
    assert greedy == generate_text(model, tokenizer, "A ", 40, seed=99, greedy=True)   # greedy ignores the seed


@pytest.mark.slow
def test_resuming_reproduces_the_uninterrupted_run_exactly(workspace: Path):
    straight = workspace / "runs" / "straight"
    resumed = workspace / "runs" / "resumed"
    train(make_config(workspace, "straight"), straight, quiet=True)
    stopped = train(make_config(workspace, "resumed"), resumed, stop_at=30, quiet=True)   # not an eval step
    assert stopped == {"stopped_at": 30}
    train(make_config(workspace, "resumed"), resumed, resume=True, quiet=True)

    a = torch.load(straight / "ckpt_last.pt", weights_only=True)
    b = torch.load(resumed / "ckpt_last.pt", weights_only=True)
    assert a["state"]["step"] == b["state"]["step"] == 60
    for name in a["model"]:
        assert torch.equal(a["model"][name], b["model"][name]), f"{name} differs after resume"
    rows_a = [json.loads(line) for line in (straight / "metrics.jsonl").read_text().splitlines()]
    rows_b = [json.loads(line) for line in (resumed / "metrics.jsonl").read_text().splitlines()]
    assert [(r["step"], r["val_loss"]) for r in rows_a] == [(r["step"], r["val_loss"]) for r in rows_b]
