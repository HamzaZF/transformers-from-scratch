"""Generate text from a trained checkpoint.

    python -m tfs.gpt.generate --run runs/char_smoke --prompt "A clever fox" --greedy
    python -m tfs.gpt.generate --run runs/char_smoke --prompt "A clever fox" --temperature 0.8 --top-k 40
    python -m tfs.gpt.generate --run runs/tinystories_small --prompt "Once upon a time" --top-p 0.9 --seed 3
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from tfs.gpt.model import GPT
from tfs.gpt.runs import load_run
from tfs.gpt.tokenizers import END_OF_TEXT, Tokenizer


def generate_text(model: GPT, tokenizer: Tokenizer, prompt: str, max_new_tokens: int, seed: int = 0, **sampling) -> str:
    """Returns only the newly generated text (the prompt is not repeated)."""
    ids = tokenizer.encode(prompt)
    if not ids:                                   # an empty prompt still needs one token to condition on
        ids = tokenizer.encode(END_OF_TEXT if tokenizer.kind == "bpe" else "\n")
    generator = torch.Generator().manual_seed(seed)
    out = model.generate(torch.tensor([ids]), max_new_tokens, generator=generator, **sampling)
    return tokenizer.decode(out[0, len(ids):].tolist())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--ckpt", default="best", help='"best", "last", a snapshot step, or a path')
    ap.add_argument("--prompt", default="")
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--greedy", action="store_true", help="always take the most likely token")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--samples", type=int, default=1)
    args = ap.parse_args()

    model, tokenizer, _, state = load_run(args.run, args.ckpt)
    mode = "greedy" if args.greedy else f"temperature={args.temperature} top_k={args.top_k} top_p={args.top_p}"
    print(f"[{args.run} @ step {state['step']} | {mode}]")
    for s in range(args.samples):
        text = generate_text(model, tokenizer, args.prompt, args.max_new_tokens, seed=args.seed + s, greedy=args.greedy,
                             temperature=args.temperature, top_k=args.top_k, top_p=args.top_p)
        print(f"--- sample {s + 1} ---\n{args.prompt}{text}")


if __name__ == "__main__":
    main()
