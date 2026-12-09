"""Export the attention-lab fixture from PyTorch.

    python -m tfs.lab.attention_fixture

Writes web/public/fixtures/attention_fixture.json. The website's attention lab
recomputes every tensor in TypeScript and must agree with this file within
TOLERANCE (absolute error, per element).

The example is deterministic: four tokens, d_model = 8, two heads (d_k = 4).
Weights are drawn from a seeded generator and rounded to two decimals so the
numbers can be checked by hand. Everything is float64: JavaScript numbers are
IEEE-754 doubles, so the only expected differences are from the order of
floating-point operations (about 1e-15).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from tfs.attention import MultiHeadAttention, scaled_dot_product_attention
from tfs.masks import causal_mask

TOLERANCE = 1e-9          # documented browser-vs-PyTorch tolerance (absolute)
D_MODEL, N_HEADS, T = 8, 2, 4
TOKENS = ["The", "cat", "sat", "down"]
DEFAULT_OUT = Path(__file__).resolve().parents[2] / "web" / "public" / "fixtures" / "attention_fixture.json"


def lab_parameters() -> dict[str, torch.Tensor]:
    """The fixed inputs and weights of the lab, in the paper's row-vector
    convention: Q = X @ W_Q, so every W is (d_model, d_model)."""
    g = torch.Generator().manual_seed(2017)
    X = torch.round(torch.randn(T, D_MODEL, generator=g, dtype=torch.float64) * 10) / 10
    weights = {}
    for name in ("W_Q", "W_K", "W_V", "W_O"):
        w = torch.randn(D_MODEL, D_MODEL, generator=g, dtype=torch.float64) * 0.5
        weights[name] = torch.round(w * 100) / 100
    return {"X": X, **weights}


def build_module(params: dict[str, torch.Tensor], dtype=torch.float64) -> MultiHeadAttention:
    """Load the lab weights into the course's MultiHeadAttention module."""
    mha = MultiHeadAttention(D_MODEL, N_HEADS, bias=False).to(dtype)
    with torch.no_grad():
        # nn.Linear computes x @ weight.T, so weight = W.T
        mha.w_q.weight.copy_(params["W_Q"].T.to(dtype))
        mha.w_k.weight.copy_(params["W_K"].T.to(dtype))
        mha.w_v.weight.copy_(params["W_V"].T.to(dtype))
        mha.w_o.weight.copy_(params["W_O"].T.to(dtype))
    return mha.eval()


@torch.no_grad()
def compute_case(X: torch.Tensor, params: dict[str, torch.Tensor], causal: bool) -> dict[str, torch.Tensor]:
    """Every intermediate tensor of one multi-head attention call, computed the
    long way: one explicit matrix per head, exactly as the paper writes it."""
    d_k = D_MODEL // N_HEADS
    Q, K, V = X @ params["W_Q"], X @ params["W_K"], X @ params["W_V"]   # (T, d_model) each
    mask = causal_mask(T).view(T, T) if causal else None
    per_head = {k: [] for k in ("Qh", "Kh", "Vh", "raw", "scaled", "masked", "weights", "head_out")}
    for i in range(N_HEADS):
        cols = slice(i * d_k, (i + 1) * d_k)
        # head i uses W_i^Q = columns [i*d_k, (i+1)*d_k) of the big W_Q
        q_i, k_i, v_i = X @ params["W_Q"][:, cols], X @ params["W_K"][:, cols], X @ params["W_V"][:, cols]
        steps = scaled_dot_product_attention(q_i, k_i, v_i, mask)
        for name, t in zip(per_head, (q_i, k_i, v_i, steps.raw, steps.scaled, steps.masked, steps.weights, steps.output)):
            per_head[name].append(t)
    out = {name: torch.stack(ts) for name, ts in per_head.items()}       # (h, T, ...)
    concat = torch.cat(list(out["head_out"]), dim=-1)                    # (T, d_model)
    output = concat @ params["W_O"]                                      # (T, d_model)
    return {"X": X, "Q": Q, "K": K, "V": V, **out, "concat": concat, "output": output}


# region: cross_check
@torch.no_grad()
def cross_check(X: torch.Tensor, params: dict[str, torch.Tensor], causal: bool, case: dict[str, torch.Tensor]) -> dict[str, float]:
    """Check the long-way computation against three independent implementations.
    Returns the max absolute difference for each."""
    mask4 = causal_mask(T) if causal else None

    # 1) the course's batched MultiHeadAttention module (view/transpose trick)
    mha = build_module(params)
    out_mod, w_mod = mha(X[None], X[None], X[None], mask4)
    d_module = max((out_mod[0] - case["output"]).abs().max().item(),
                   (w_mod[0] - case["weights"]).abs().max().item())

    # 2) torch.nn.functional.scaled_dot_product_attention on the per-head tensors
    ref = F.scaled_dot_product_attention(
        case["Qh"], case["Kh"], case["Vh"], attn_mask=None if mask4 is None else mask4.view(T, T))
    d_functional = (ref - case["head_out"]).abs().max().item()

    # 3) nn.MultiheadAttention with the same weights (its mask means the opposite: True = blocked)
    ref_mha = torch.nn.MultiheadAttention(D_MODEL, N_HEADS, bias=False, batch_first=True, dtype=torch.float64)
    ref_mha.in_proj_weight.copy_(torch.cat([params["W_Q"].T, params["W_K"].T, params["W_V"].T]))
    ref_mha.out_proj.weight.copy_(params["W_O"].T)
    ref_out, ref_w = ref_mha.eval()(
        X[None], X[None], X[None], need_weights=True, average_attn_weights=False,
        attn_mask=None if mask4 is None else ~mask4.view(T, T))
    d_nn = max((ref_out[0] - case["output"]).abs().max().item(),
               (ref_w[0] - case["weights"]).abs().max().item())

    # 4) the same module in float32, the dtype models are actually trained in
    mha32 = build_module(params, torch.float32)
    out32, _ = mha32(X[None].float(), X[None].float(), X[None].float(), mask4)
    d_float32 = (out32[0].double() - case["output"]).abs().max().item()

    return {"module": d_module, "functional": d_functional, "nn_multihead": d_nn, "float32": d_float32}
# endregion: cross_check


def to_json(t: torch.Tensor):
    """Nested lists; -inf (masked scores) becomes null because JSON has no infinity."""
    def conv(x):
        if isinstance(x, list):
            return [conv(y) for y in x]
        return None if math.isinf(x) else x
    return conv(t.tolist())


def build_fixture() -> dict:
    params = lab_parameters()
    inputs = [("default", params["X"])]
    g = torch.Generator().manual_seed(7)
    for i in range(3):   # extra inputs prove the browser tracks edits, not one memorised answer
        inputs.append((f"random_{i}", torch.randn(T, D_MODEL, generator=g, dtype=torch.float64)))

    cases, worst = [], {"module": 0.0, "functional": 0.0, "nn_multihead": 0.0, "float32": 0.0}
    for name, X in inputs:
        for causal in (False, True):
            case = compute_case(X, params, causal)
            for key, d in cross_check(X, params, causal, case).items():
                worst[key] = max(worst[key], d)
            cases.append({"name": name + ("_causal" if causal else ""), "causal": causal,
                          **{k: to_json(v) for k, v in case.items()}})

    assert worst["module"] < 1e-12 and worst["functional"] < 1e-12 and worst["nn_multihead"] < 1e-12, worst
    assert worst["float32"] < 1e-5, worst
    return {
        "meta": {
            "description": "Four tokens, d_model=8, two heads. Row-vector convention: Q = X @ W_Q.",
            "generated_by": "python -m tfs.lab.attention_fixture",
            "torch_version": torch.__version__,
            "dtype": "float64",
            "tolerance_abs": TOLERANCE,
            "masked_score_encoding": "null means -inf",
            "pytorch_cross_checks_max_abs_diff": worst,
        },
        "d_model": D_MODEL, "n_heads": N_HEADS, "d_k": D_MODEL // N_HEADS, "tokens": TOKENS,
        "weights": {k: to_json(v) for k, v in params.items() if k != "X"},
        "cases": cases,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    fixture = build_fixture()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(fixture, indent=1), encoding="utf-8")
    checks = fixture["meta"]["pytorch_cross_checks_max_abs_diff"]
    print(f"wrote {args.out}  ({len(fixture['cases'])} cases, {args.out.stat().st_size} bytes)")
    for name, d in checks.items():
        print(f"  max |diff| vs {name:<13} {d:.3e}")


if __name__ == "__main__":
    main()
