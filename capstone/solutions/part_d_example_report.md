# Capstone part D: a worked example of the report

Part D has no single correct answer, so this is an example of the reasoning and reporting
the acceptance criteria ask for. It uses a run recorded for the course: `configs/bpe_fables.json`,
the smoke-test architecture with a byte-pair tokenizer instead of characters.

## Configuration and reasoning

| Setting | Baseline (`char_smoke`) | Mine (`bpe_fables`) | Why (written before training) |
|---|---|---|---|
| Tokenizer | characters, V = 49 | BPE, V = 512 | The corpus reuses a few hundred words. If frequent words are single tokens the model need not learn spelling, and 64 tokens of context cover about three times more text. |
| Context length | 64 characters | 64 tokens (about 194 characters) | Unchanged in tokens, so the attention cost per step is unchanged, while the text covered grows. |
| Steps / token budget | 2,000 steps, 4,096,000 tokens | 1,200 steps, 2,457,600 tokens | A token now carries about 3 characters, so fewer tokens still means more text (7.5 M characters against 4.1 M). I expect the loss per token to be higher and the bits per character lower. |
| Everything else | 2 layers, d_model 64, 4 heads, lr 0.002 | same | One family of changes at a time. |

## Results

| | Baseline | Mine |
|---|---|---|
| Parameters | 107,328 | 136,960 (the embedding table grew from 49 to 512 rows) |
| Tokenizer / vocabulary | char / 49 | BPE / 512, fitted on the training split only (`meta.json`) |
| Train / validation tokens | 480,886 / 53,604 | 165,061 / 18,589 (3.03 characters per token) |
| Tokens processed | 4,096,000 | 2,457,600 |
| Text processed | 4.1 M characters, 8.5 passes | 7.5 M characters, 14.9 passes |
| Training time, tokens per second | 186.9 s, 21,918 | 80.9 s, 30,368 |
| Hardware | Intel Core Ultra 7 155H, CPU only, 4 PyTorch threads, PyTorch 2.14.0, Windows 11 | same |
| Loss at step 0 (ln V) | 3.917 (3.892) | 6.249 (6.238) |
| Best validation loss, at step | 0.2845, 2000 | 0.3209, 1200 |
| Full-split validation loss, perplexity | 0.2831, 1.327 | 0.3186, 1.375 |
| Bits per character | 0.4085 | 0.1515 |
| Train loss minus validation loss at the end | -0.003 | +0.001 |

`python -m tfs.gpt.evaluate --run runs/bpe_fables` reproduces the 0.3186.

## Comparison

Per token the BPE model looks slightly worse (0.319 against 0.283 nats). That comparison is
meaningless: its tokens are three times longer. Per character it needs 0.15 bits against 0.41,
a factor of 2.7.

The comparison is **not** at an equal budget in either sense. In tokens the BPE run had 40%
fewer; in text it had 82% more, and nearly twice as many passes over the corpus. So the
supported conclusion is: on this corpus, with this architecture, a BPE-512 model reaches far
fewer bits per character in less than half the training time. Whether it would still win with
an equal amount of text is not shown; the rerun would be
`--set train.max_steps=660` (about 4.1 M characters).

A caveat specific to this corpus: it is generated from templates with a small word list, which
is the best possible case for a subword vocabulary. On natural text the gain would be smaller.

## Diagnosis

Neither model overfits: train and validation losses are within 0.003 of each other at the end,
and validation loss was still falling at the last evaluation in both runs. Both are limited
by training time (or capacity), not by data. The step-0 losses are within 0.03 of ln V, so
initialisation and labels are sound.

## Samples (prompt "A clever fox")

Greedy:

> A clever fox found a warm nest in the old forest. A quick tortoise came by and asked for a share. "There is enough for two," said the tortoise, and they sat down together. From that day the bee kept watch while the tortoise slept. Moral: What is shared is doubled.

Temperature 0.8, top-k 40:

> A clever fox found a warm nest in the meadow. A quick mouse came by and asked for a share. "There is enough for two," said the wolf, and they sat down together. From that day the owl kept watch while the goat slept. Moral: A gift given freely comes back as a friend.

Temperature 1.0, no truncation:

> A clever fox found a quickar pol under the fig tree. A quick wolf came by and asked for a share. "There is enough for two," said the lion, and they sat down together. From that day the goat kept watch while the ant slept. Moral: Kindnes is never wasted.

The sampled texts follow the template exactly but do not keep track of *who* is in the story:
the fox finds the nest, then a wolf speaks and an owl keeps watch. In the corpus the same two
animals recur through a fable. The model has learned sentence structure and not yet entity
consistency, which needs attention over a whole fable (about 90 tokens, more than the 64-token
context). Greedy decoding makes the same mistake more quietly. Pure sampling at temperature 1.0
also produces non-words ("quickar pol", "Kindnes"): draws from the tail of the distribution,
which top-k or top-p removes.

## What I would try next, and what I expect

1. Context 128 tokens at the same token budget, so a whole fable fits. I expect entity
   consistency to improve and validation loss to fall; lesson 18 warns that it may instead need
   more steps.
2. The equal-text rerun above, to make the tokenizer comparison fair.
3. A second seed for both runs: a difference of 0.26 bits per character is far outside any
   plausible seed noise, but the size of that noise should be measured rather than assumed.
