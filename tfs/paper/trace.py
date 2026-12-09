"""Export a full activation trace of the trained toy translator for the website.

    python -m tfs.paper.trace        # needs runs/toy_translation/model.pt

Writes web/public/fixtures/translation_trace.json: every intermediate tensor of
one held-out translation (embeddings, each sub-layer output, each residual sum,
each LayerNorm output, all attention weights, logits). The 3D scenes and the
2D matrix views on the site read this file, so what you see there are the real
activations of a real trained model, not an illustration.

The trace recomputes each layer step by step and asserts that the result equals
model.forward(), so the file cannot drift from what the model actually does.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from tfs.attention import MultiHeadAttention, scaled_dot_product_attention
from tfs.masks import causal_mask, decoder_self_attention_mask, padding_mask
from tfs.paper.model import Transformer, TransformerConfig
from tfs.paper.toy_translation import SHORT_EXAMPLE, TRACE_EXAMPLE, Vocab, collate, generate_pairs, make_dataset

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "web" / "public" / "fixtures" / "translation_trace.json"


def J(t: torch.Tensor):
    """Tensor -> nested lists rounded to 5 decimals; -inf -> null."""
    def conv(x):
        if isinstance(x, list):
            return [conv(y) for y in x]
        return None if math.isinf(x) else round(x, 5)
    return conv(t.detach().tolist())


def attention_detail(mha: MultiHeadAttention, q_in, kv_in, mask) -> dict:
    """Q, K, V and the score tensors of one attention call (batch of 1)."""
    q, k, v = mha.split_heads(mha.w_q(q_in)), mha.split_heads(mha.w_k(kv_in)), mha.split_heads(mha.w_v(kv_in))
    steps = scaled_dot_product_attention(q, k, v, mask)
    return {"Q": J(mha.w_q(q_in)[0]), "K": J(mha.w_k(kv_in)[0]), "V": J(mha.w_v(kv_in)[0]),
            "raw": J(steps.raw[0]), "scaled": J(steps.scaled[0]), "masked": J(steps.masked[0])}


@torch.no_grad()
def trace_example(model: Transformer, vocab: Vocab, de: str, en: str) -> dict:
    cfg = model.cfg
    batch = collate([(de, en)], vocab)
    src, tgt_in, labels = batch.src, batch.tgt_in, batch.labels
    src_mask = padding_mask(src, cfg.pad_id)
    tgt_mask = decoder_self_attention_mask(tgt_in, cfg.pad_id)
    scale = math.sqrt(cfg.d_model)

    # ---- encoder ---------------------------------------------------------
    S = src.size(1)
    tok = model.embed(src) * scale
    pe = model.pos.pe[:S].unsqueeze(0)
    x = tok + pe if cfg.use_positional_encoding else tok
    enc = {"tok_emb": J(tok[0]), "pe": J(pe[0]), "x0": J(x[0]), "layers": []}
    for layer in model.encoder:
        detail = attention_detail(layer.self_attn, x, x, src_mask)
        a, w = layer.self_attn(x, x, x, src_mask)
        r1 = x + a
        n1 = layer.norm1(r1)
        hidden = F.relu(layer.ffn.w1(n1))
        f = layer.ffn.w2(hidden)
        r2 = n1 + f
        n2 = layer.norm2(r2)
        enc["layers"].append({"self_w": J(w[0]), "self_out": J(a[0]), "resid1": J(r1[0]), "norm1": J(n1[0]),
                              "ffn_hidden": J(hidden[0]), "ffn_out": J(f[0]), "resid2": J(r2[0]), "norm2": J(n2[0]),
                              "self_detail": detail})
        x = n2
    memory = x

    # ---- decoder (teacher forcing: it reads the true shifted target) -------
    T = tgt_in.size(1)
    tok = model.embed(tgt_in) * scale
    pe = model.pos.pe[:T].unsqueeze(0)
    y = tok + pe if cfg.use_positional_encoding else tok
    dec = {"tok_emb": J(tok[0]), "pe": J(pe[0]), "y0": J(y[0]), "layers": []}
    for layer in model.decoder:
        detail = attention_detail(layer.self_attn, y, y, tgt_mask)
        a, w_self = layer.self_attn(y, y, y, tgt_mask)
        r1 = y + a
        n1 = layer.norm1(r1)
        c, w_cross = layer.cross_attn(n1, memory, memory, src_mask)
        r2 = n1 + c
        n2 = layer.norm2(r2)
        hidden = F.relu(layer.ffn.w1(n2))
        f = layer.ffn.w2(hidden)
        r3 = n2 + f
        n3 = layer.norm3(r3)
        dec["layers"].append({
            "x_in": J(y[0]), "self_w": J(w_self[0]), "self_out": J(a[0]), "resid1": J(r1[0]), "norm1": J(n1[0]),
            "cross_w": J(w_cross[0]), "cross_out": J(c[0]), "resid2": J(r2[0]), "norm2": J(n2[0]),
            "ffn_hidden": J(hidden[0]), "ffn_out": J(f[0]), "resid3": J(r3[0]), "norm3": J(n3[0]),
            "self_detail": detail,
        })
        y = n3

    logits = model.project(y)
    reference = model(src, tgt_in)
    assert torch.allclose(logits, reference, atol=1e-5), "step-by-step trace disagrees with model.forward()"
    probs = logits.softmax(dim=-1)
    top = []
    for t in range(T):
        p, i = probs[0, t].topk(5)
        top.append([{"token": vocab.itos[j], "p": round(pv, 5)} for pv, j in zip(p.tolist(), i.tolist())])
    loss_per_pos = F.cross_entropy(logits[0], labels[0], reduction="none")

    # ---- greedy decoding, one token at a time ----------------------------
    out = [vocab.bos_id]
    greedy = []
    for _ in range(12):
        prefix = torch.tensor([out])
        step_logits = model(src, prefix)[0, -1]
        p = step_logits.softmax(-1)
        nxt = int(p.argmax())
        greedy.append({"prefix": [vocab.itos[i] for i in out], "next": vocab.itos[nxt], "p": round(p[nxt].item(), 5)})
        out.append(nxt)
        if nxt == vocab.eos_id:
            break

    names = lambda ids: [vocab.itos[i] for i in ids.tolist()]
    return {
        "src_text": de, "tgt_text": en,
        "src_tokens": names(src[0]), "tgt_in_tokens": names(tgt_in[0]), "label_tokens": names(labels[0]),
        "src_ids": src[0].tolist(), "tgt_in_ids": tgt_in[0].tolist(), "label_ids": labels[0].tolist(),
        "causal_mask": causal_mask(T).view(T, T).int().tolist(),
        "encoder": enc, "decoder": dec, "memory": J(memory[0]),
        "logits": J(logits[0]), "probs": J(probs[0]), "top": top,
        "pred_tokens": names(logits[0].argmax(-1)), "loss_per_position": J(loss_per_pos),
        "greedy": greedy, "greedy_output": vocab.decode(out),
    }


@torch.no_grad()
def batch_example(model: Transformer, vocab: Vocab) -> dict:
    """Two sentences of different length in one batch: shows padding and both masks."""
    batch = collate([TRACE_EXAMPLE, SHORT_EXAMPLE], vocab)
    pad = model.cfg.pad_id
    names = lambda rows: [[vocab.itos[i] for i in row] for row in rows.tolist()]
    return {
        "pairs": [list(TRACE_EXAMPLE), list(SHORT_EXAMPLE)],
        "src": names(batch.src), "tgt_in": names(batch.tgt_in), "labels": names(batch.labels),
        "src_ids": batch.src.tolist(), "tgt_in_ids": batch.tgt_in.tolist(), "label_ids": batch.labels.tolist(),
        "src_mask": padding_mask(batch.src, pad)[:, 0, 0].int().tolist(),                 # (B, S)
        "tgt_mask": decoder_self_attention_mask(batch.tgt_in, pad)[:, 0].int().tolist(),  # (B, T, T)
    }


@torch.no_grad()
def sample_translations(model: Transformer, vocab: Vocab, heldout) -> list[dict]:
    """One held-out sentence per grammar pattern, translated greedily."""
    pattern_of = {(de, en): pat for de, en, pat in generate_pairs()}
    chosen, seen = [], set()
    for pair in heldout:
        if pattern_of[pair] not in seen:
            seen.add(pattern_of[pair])
            chosen.append(pair)
    out = model.greedy_decode(collate(chosen, vocab).src, vocab.bos_id, vocab.eos_id, max_len=12)
    return [{"pattern": pattern_of[p], "source": p[0], "reference": p[1], "model": vocab.decode(row.tolist())}
            for p, row in zip(chosen, out)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, default=ROOT / "runs" / "toy_translation")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    ckpt = torch.load(args.run / "model.pt", map_location="cpu", weights_only=True)
    cfg = TransformerConfig(**ckpt["config"])
    model = Transformer(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    vocab, _, heldout = make_dataset(seed=ckpt["seed"])
    assert vocab.itos == ckpt["vocab"], "vocabulary changed since the model was trained"
    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))

    trace = {
        "meta": {
            "generated_by": "python -m tfs.paper.trace", "torch_version": torch.__version__,
            "note": "Values rounded to 5 decimals. null means -inf (a masked score).",
            "example_is_heldout": TRACE_EXAMPLE in heldout,
        },
        "config": ckpt["config"], "vocab": vocab.itos,
        "training": {k: summary[k] for k in ("parameters", "train_pairs", "heldout_pairs", "tokens_processed",
                                             "runtime_s", "tokens_per_s", "hardware", "final", "metrics", "args")},
        "example": trace_example(model, vocab, *TRACE_EXAMPLE),
        "batch": batch_example(model, vocab),
        "samples": sample_translations(model, vocab, heldout),
    }
    ablation = args.run.parent / (args.run.name + "_nope") / "summary.json"
    if ablation.exists():
        s = json.loads(ablation.read_text(encoding="utf-8"))
        trace["ablation_no_positional_encoding"] = {"final": s["final"], "metrics": s["metrics"]}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(trace), encoding="utf-8")
    ex = trace["example"]
    print(f"wrote {args.out} ({args.out.stat().st_size:,} bytes)")
    print(f"  source : {' '.join(ex['src_tokens'])}")
    print(f"  greedy : {ex['greedy_output']}")
    print(f"  held-out exact match: {summary['final']['exact_match'] * 100:.1f}%")


if __name__ == "__main__":
    main()
