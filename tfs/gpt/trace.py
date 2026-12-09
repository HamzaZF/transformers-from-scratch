"""Export the activations of one GPT block for the website's decoder-block scene.

    python -m tfs.gpt.trace --run runs/char_smoke --prompt "The fox "

Writes web/public/fixtures/gpt_block_trace.json. Like tfs/paper/trace.py, the
block is recomputed step by step and checked against the real forward pass.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from tfs.gpt.runs import load_run

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "web" / "public" / "fixtures" / "gpt_block_trace.json"


def J(t: torch.Tensor):
    return [[round(v, 5) for v in row] for row in t.tolist()]


@torch.no_grad()
def trace(run: Path, prompt: str, layer: int, which: str = "best") -> dict:
    model, tokenizer, cfg, state = load_run(run, which)
    ids = tokenizer.encode(prompt)
    idx = torch.tensor([ids])
    T = len(ids)
    tok = model.tok_emb(idx)
    pos = model.pos_emb(torch.arange(T)).unsqueeze(0)
    x = tok + pos
    for b in model.blocks[:layer]:
        x = b(x)
    block = model.blocks[layer]
    attn = block.attn

    n1 = block.ln1(x)
    B, _, C = n1.shape
    split = lambda t: t.view(B, T, attn.n_head, attn.d_head).transpose(1, 2)
    q, k, v = split(attn.w_q(n1)), split(attn.w_k(n1)), split(attn.w_v(n1))
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(attn.d_head)
    weights = scores.masked_fill(~attn.mask[:, :, :T, :T], float("-inf")).softmax(-1)
    a = attn.proj((weights @ v).transpose(1, 2).contiguous().view(B, T, C))
    r1 = x + a
    n2 = block.ln2(r1)
    hidden = F.gelu(block.mlp.fc(n2))
    m = block.mlp.proj(hidden)
    r2 = r1 + m
    assert torch.allclose(r2, block(x), atol=1e-5), "step-by-step trace disagrees with Block.forward()"

    logits, _ = model(idx)
    p = logits[0, -1].softmax(-1)
    top = torch.topk(p, 5)
    return {
        "meta": {"run": run.name, "checkpoint_step": state["step"], "torch_version": torch.__version__,
                 "note": "Activations of one pre-norm block, eval mode, rounded to 5 decimals."},
        "config": {"vocab_size": tokenizer.vocab_size, **{k: cfg["model"][k] for k in ("block_size", "n_layer", "n_head", "d_model")}},
        "prompt": prompt, "tokens": [tokenizer.token_str(i) for i in ids], "layer": layer,
        "tok_emb": J(tok[0]), "pos_emb": J(pos[0]),
        "x_in": J(x[0]), "ln1": J(n1[0]), "attn_w": [J(w) for w in weights[0]], "attn_out": J(a[0]), "resid1": J(r1[0]),
        "ln2": J(n2[0]), "mlp_hidden": J(hidden[0]), "mlp_out": J(m[0]), "resid2": J(r2[0]),
        "next_token_top": [{"token": tokenizer.token_str(i), "p": round(pv, 5)} for pv, i in zip(top.values.tolist(), top.indices.tolist())],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, default=ROOT / "runs" / "char_smoke")
    ap.add_argument("--prompt", default="The fox ")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    data = trace(args.run, args.prompt, args.layer)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data), encoding="utf-8")
    nxt = ", ".join(f"{t['token']!r} {t['p']:.2f}" for t in data["next_token_top"])
    print(f"wrote {args.out} ({args.out.stat().st_size:,} bytes) | prompt {args.prompt!r} | next token: {nxt}")


if __name__ == "__main__":
    main()
