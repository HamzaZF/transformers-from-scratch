"""Re-run every experiment whose results appear on the course website.

    python scripts/reproduce.py                    # everything except TinyStories (about 40 minutes on a laptop CPU)
    python scripts/reproduce.py --only smoke       # one stage: fixtures | translation | smoke | resume | overfit | bpe | context | context_long | tinystories
    python scripts/reproduce.py --tinystories      # also download a TinyStories slice and train on it (about 30 more minutes)

Each stage prints the exact commands it runs; they are the same commands the
README lists, so you can also run them one at a time by hand.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

STAGES: dict[str, list[list[str]]] = {
    "fixtures": [
        [PY, "-m", "tfs.lab.attention_fixture"],
    ],
    "translation": [
        [PY, "-m", "tfs.paper.train"],
        [PY, "-m", "tfs.paper.train", "--no-positional-encoding", "--out", "runs/toy_translation_nope"],
        [PY, "-m", "tfs.paper.trace"],
    ],
    "smoke": [
        [PY, "scripts/make_tiny_corpus.py"],
        [PY, "-m", "tfs.gpt.data", "--config", "configs/char_smoke.json"],
        [PY, "-m", "tfs.gpt.train", "--config", "configs/char_smoke.json"],
        [PY, "-m", "tfs.gpt.evaluate", "--run", "runs/char_smoke"],
        [PY, "-m", "tfs.gpt.generate", "--run", "runs/char_smoke", "--prompt", "A clever fox", "--greedy"],
        [PY, "-m", "tfs.gpt.generate", "--run", "runs/char_smoke", "--prompt", "A clever fox", "--temperature", "0.8", "--top-k", "40"],
        [PY, "-m", "tfs.gpt.export_run", "--run", "runs/char_smoke", "--title", "Character model, tiny fables (CPU smoke test)",
         "--description", "2 layers, d_model 64, 107K parameters, character tokenizer, context 64."],
        [PY, "-m", "tfs.gpt.trace", "--run", "runs/char_smoke"],
    ],
    "resume": [
        [PY, "-m", "tfs.gpt.train", "--config", "configs/char_smoke.json", "--out", "runs/char_smoke_resumed", "--stop-at", "1000"],
        [PY, "-m", "tfs.gpt.train", "--config", "configs/char_smoke.json", "--out", "runs/char_smoke_resumed", "--resume"],
        [PY, "-m", "tfs.gpt.evaluate", "--run", "runs/char_smoke_resumed"],
    ],
    "overfit": [
        [PY, "-m", "tfs.gpt.train", "--config", "configs/char_overfit.json"],
        [PY, "-m", "tfs.gpt.export_run", "--run", "runs/char_overfit", "--title", "Overfitting demo: 1% of the training data",
         "--description", "Same model as the smoke test, trained on only the first 1% of the training tokens, no dropout, no weight decay."],
    ],
    "bpe": [
        [PY, "-m", "tfs.gpt.data", "--config", "configs/bpe_fables.json"],
        [PY, "-m", "tfs.gpt.train", "--config", "configs/bpe_fables.json"],
        [PY, "-m", "tfs.gpt.evaluate", "--run", "runs/bpe_fables"],
        [PY, "-m", "tfs.gpt.export_run", "--run", "runs/bpe_fables", "--title", "Subword (BPE-512) model, tiny fables",
         "--description", "Same architecture as the smoke test, but tokens are byte-pair-encoded subwords learned from the training split."],
    ],
    "context": [cmd for T in (16, 64, 256) for cmd in (
        [PY, "-m", "tfs.gpt.train", "--config", f"configs/exp_context_{T}.json"],
        [PY, "-m", "tfs.gpt.evaluate", "--run", f"runs/exp_context_{T}"],
        [PY, "-m", "tfs.gpt.export_run", "--run", f"runs/exp_context_{T}", "--title", f"Experiment: context length {T}",
         "--description", f"Controlled experiment. Context {T}, batch {2048 // T}: 2,048 tokens per step and 2,048,000 training tokens, as in the other two runs."],
    )],
    "context_long": [cmd for T in (64, 256) for cmd in (
        [PY, "-m", "tfs.gpt.train", "--config", f"configs/exp_context_{T}.json", "--set", f"name=exp_context_{T}_long", "train.token_budget=8192000"],
        [PY, "-m", "tfs.gpt.evaluate", "--run", f"runs/exp_context_{T}_long"],
        [PY, "-m", "tfs.gpt.export_run", "--run", f"runs/exp_context_{T}_long", "--title", f"Experiment: context length {T}, 4x budget",
         "--description", f"Follow-up to the controlled experiment: context {T}, batch {2048 // T}, 8,192,000 training tokens."],
    )],
    "tinystories": [
        [PY, "scripts/download_tinystories.py"],
        [PY, "-m", "tfs.gpt.data", "--config", "configs/tinystories_small.json"],
        [PY, "-m", "tfs.gpt.train", "--config", "configs/tinystories_small.json"],
        [PY, "-m", "tfs.gpt.evaluate", "--run", "runs/tinystories_small", "--max-tokens", "200000"],
        [PY, "-m", "tfs.gpt.generate", "--run", "runs/tinystories_small", "--prompt", "Once upon a time", "--temperature", "0.8", "--top-k", "40"],
        [PY, "-m", "tfs.gpt.export_run", "--run", "runs/tinystories_small", "--title", "TinyStories, BPE-2048, 4 layers",
         "--description", "4 layers, d_model 128, context 128, byte-pair tokenizer with 2,048 tokens trained on the training slice only."],
    ],
}
DEFAULT = ["fixtures", "translation", "smoke", "resume", "overfit", "bpe", "context", "context_long"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", choices=list(STAGES), help="run just these stages")
    ap.add_argument("--tinystories", action="store_true", help="also run the TinyStories experiment")
    args = ap.parse_args()
    stages = args.only or DEFAULT + (["tinystories"] if args.tinystories else [])
    t0 = time.perf_counter()
    for stage in stages:
        for cmd in STAGES[stage]:
            shown = " ".join(("python" if c == PY else f'"{c}"' if " " in c else c) for c in cmd)
            print(f"\n=== [{stage}] {shown}", flush=True)
            tic = time.perf_counter()
            subprocess.run(cmd, cwd=ROOT, check=True)
            print(f"=== [{stage}] finished in {time.perf_counter() - tic:.1f}s", flush=True)
    print(f"\nall stages done in {(time.perf_counter() - t0) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
