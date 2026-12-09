# Capstone part B: explain every tensor shape

One forward pass of `tfs.gpt.model.GPT` with this configuration:

| Symbol | Value | Meaning |
|---|---|---|
| B | 4 | batch size |
| T | 16 | sequence length of this batch |
| block_size | 32 | context length of the model |
| V | 49 | vocabulary size |
| C (d_model) | 64 | width of the residual stream |
| h (n_head) | 4 | attention heads |
| d (d_head) | ? | per-head width |
| L (n_layer) | 2 | blocks |

Fill in the **Shape** column with numbers, and the **Why** column with a few words.

| # | Tensor (as named in `tfs/gpt/model.py`) | Shape | Why |
|---|---|---|---|
| 1 | `idx` | | |
| 2 | `self.tok_emb.weight` | | |
| 3 | `self.pos_emb.weight` | | |
| 4 | `pos = torch.arange(T)` | | |
| 5 | `self.tok_emb(idx)` | | |
| 6 | `self.pos_emb(pos)` | | |
| 7 | `x` (after the addition and dropout) | | |
| 8 | `self.w_q(x)` inside attention | | |
| 9 | `q` after `.view(B, T, n_head, d_head)` | | |
| 10 | `q` after `.transpose(1, 2)` | | |
| 11 | `k.transpose(-2, -1)` | | |
| 12 | `scores = q @ k.transpose(-2, -1)` | | |
| 13 | `self.mask[:, :, :T, :T]` | | |
| 14 | `weights @ v` | | |
| 15 | `out` after `.transpose(1, 2).contiguous().view(B, T, C)` | | |
| 16 | `F.gelu(self.fc(x))` inside the MLP | | |
| 17 | `logits` | | |
| 18 | `logits.view(B * T, -1)` and `targets.view(B * T)` | | |

## Questions

1. How many numbers does one training step compare against a label, and what is the shape of the loss?
2. Which tensor in the table is the only one whose size grows quadratically with T?
3. `self.mask` was registered with size `block_size`. Why is it sliced to `[:T, :T]`, and what would happen for T = 40?
4. Along which axis of `scores` does the softmax run, and what would each row sum to afterwards?
5. How many parameters do rows 2 and 3 hold together, and which of them is used twice in the forward pass?
