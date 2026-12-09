# Capstone part B: solution

B = 4, T = 16, block_size = 32, V = 49, C = 64, h = 4, d = C / h = 16, L = 2.

| # | Tensor | Shape | Why |
|---|---|---|---|
| 1 | `idx` | (4, 16) | B sequences of T token ids |
| 2 | `self.tok_emb.weight` | (49, 64) | one row of width C per vocabulary entry |
| 3 | `self.pos_emb.weight` | (32, 64) | one row per position the model supports (block_size, not T) |
| 4 | `pos = torch.arange(T)` | (16,) | positions 0..T-1 of this batch |
| 5 | `self.tok_emb(idx)` | (4, 16, 64) | a row of the table for every id |
| 6 | `self.pos_emb(pos)` | (16, 64) | no batch axis: the same for every sequence, added by broadcasting |
| 7 | `x` | (4, 16, 64) | the residual stream; this shape is preserved by every block |
| 8 | `self.w_q(x)` | (4, 16, 64) | all heads' queries side by side |
| 9 | `q` after `.view(B, T, n_head, d_head)` | (4, 16, 4, 16) | last axis cut into h chunks of d |
| 10 | `q` after `.transpose(1, 2)` | (4, 4, 16, 16) | (B, h, T, d): head axis next to batch |
| 11 | `k.transpose(-2, -1)` | (4, 4, 16, 16) | (B, h, d, T); here d = T = 16 by coincidence |
| 12 | `scores` | (4, 4, 16, 16) | (B, h, T, T): one score per (query, key) pair per head |
| 13 | `self.mask[:, :, :T, :T]` | (1, 1, 16, 16) | broadcasts over batch and heads |
| 14 | `weights @ v` | (4, 4, 16, 16) | (B, h, T, T) @ (B, h, T, d) = (B, h, T, d) |
| 15 | `out` after merge | (4, 16, 64) | heads concatenated back into width C |
| 16 | `F.gelu(self.fc(x))` | (4, 16, 256) | the MLP expands to 4C |
| 17 | `logits` | (4, 16, 49) | a score for every vocabulary entry at every position |
| 18 | flattened logits and targets | (64, 49) and (64,) | cross_entropy wants one row per prediction |

Rows 10, 11, 12 and 14 all read (4, 4, 16, 16) for different reasons, which is exactly why
this configuration is a good test: with d = T you cannot rely on a shape error to catch a
swapped axis. Row 12's last two axes are (T, T); row 14's are (T, d).

## Answers

1. B x T = 64 predictions per step, each compared with one label. The loss is a scalar, shape `()`, the mean over the 64.
2. `scores` (and `weights`): (B, h, T, T). Everything else is linear in T.
3. The buffer covers the longest sequence the model supports; a shorter batch uses the top-left T x T corner, which is the causal mask for T positions. T = 40 exceeds block_size = 32: `GPT.forward` asserts, and even without the assert `pos_emb` has no row for positions 32..39.
4. Along the last axis (keys), `dim=-1`. Each row (one query in one head) sums to 1.
5. 49 x 64 + 32 x 64 = 3,136 + 2,048 = 5,184. `tok_emb.weight` is used twice: as the input embedding and, transposed, as the output layer (`lm_head.weight` is the same tensor).
