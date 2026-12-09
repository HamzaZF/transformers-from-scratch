"""Export a finished run for the website's training lab.

    python -m tfs.gpt.export_run --run runs/char_smoke

Writes web/public/runs/<name>.json (the real metrics from metrics.jsonl, the
run summary, and text sampled from every saved snapshot checkpoint) and adds
the run to web/public/runs/index.json. Nothing in the lab is synthetic: if a
number is on the chart, it was measured during this run on this machine.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from tfs.gpt.generate import generate_text
from tfs.gpt.runs import load_run

ROOT = Path(__file__).resolve().parents[2]
WEB_RUNS = ROOT / "web" / "public" / "runs"

# The decoding settings replayed for every snapshot (same seed everywhere, so
# differences between snapshots come from the weights, not from luck).
PRESETS = [
    {"label": "greedy", "greedy": True},
    {"label": "temperature 0.8, top-k 40", "temperature": 0.8, "top_k": 40},
    {"label": "temperature 1.0", "temperature": 1.0},
    {"label": "temperature 0.8, top-p 0.9", "temperature": 0.8, "top_p": 0.9},
]


def clean(obj):
    """JSON has no NaN or Infinity (browsers reject them): replace them by null."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean(v) for v in obj]
    return obj


def export(run: Path, title: str | None, description: str | None, max_new_tokens: int | None, quiet: bool = False) -> Path:
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    cfg = summary["config"]
    metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    prompt = cfg["sample"]["prompt"]
    n_new = max_new_tokens or cfg["sample"]["max_new_tokens"]

    snapshots = []
    for step in cfg["train"]["snapshot_steps"]:
        path = run / f"ckpt_step{step:06d}.pt"
        if not path.exists():
            continue
        model, tokenizer, _, _ = load_run(run, str(step))
        row = next((m for m in metrics if m["step"] == step), None)
        samples = []
        for preset in PRESETS:
            kwargs = {k: v for k, v in preset.items() if k != "label"}
            samples.append({"label": preset["label"], "text": generate_text(model, tokenizer, prompt, n_new, seed=0, **kwargs)})
        snapshots.append({"step": step, "tokens": row["tokens"] if row else None,
                          "train_loss": row["train_loss"] if row else None, "val_loss": row["val_loss"] if row else None,
                          "samples": samples})
        if not quiet:
            print(f"  snapshot step {step:6d}: {samples[0]['text'][:70]!r}")

    # next-token distribution of the final model after the prompt (used by the sampling lesson)
    model, tokenizer, _, state = load_run(run, "last")
    ids = tokenizer.encode(prompt)
    with torch.no_grad():
        logits = model(torch.tensor([ids[-model.cfg.block_size:]]))[0][0, -1]
    # the full next-token logit vector: the sampling lesson reshapes it live with temperature, top-k and top-p
    next_token = {"prompt": prompt, "tokens": [tokenizer.token_str(i) for i in range(logits.numel())],
                  "logits": [round(v, 4) for v in logits.tolist()]}

    # the full-split evaluation written by `python -m tfs.gpt.evaluate`, if it has been run
    eval_path = run / "eval_val_best.json"
    evaluation = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else None

    name = cfg["name"]
    payload = {
        "name": name, "title": title or name, "description": description or "",
        "config": cfg, "summary": {k: v for k, v in summary.items() if k != "config"},
        "metrics": metrics, "snapshots": snapshots, "prompt": prompt, "next_token": next_token, "evaluation": evaluation,
    }
    WEB_RUNS.mkdir(parents=True, exist_ok=True)
    out = WEB_RUNS / f"{name}.json"
    out.write_text(json.dumps(clean(payload), allow_nan=False), encoding="utf-8")

    index_path = WEB_RUNS / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else []
    index = [e for e in index if e["name"] != name]
    index.append({"name": name, "title": payload["title"], "description": payload["description"], "file": f"{name}.json",
                  "tokenizer": cfg["data"]["tokenizer"], "parameters": summary["parameters"],
                  "tokens_processed": summary["tokens_processed"], "final_val_loss": summary["final_val_loss"]})
    index_path.write_text(json.dumps(clean(index), indent=1, allow_nan=False), encoding="utf-8")
    if not quiet:
        print(f"wrote {out} ({out.stat().st_size:,} bytes), {len(snapshots)} snapshots; index has {len(index)} runs")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--title", default=None)
    ap.add_argument("--description", default=None)
    ap.add_argument("--max-new-tokens", type=int, default=None)
    args = ap.parse_args()
    export(args.run, args.title, args.description, args.max_new_tokens)


if __name__ == "__main__":
    main()
