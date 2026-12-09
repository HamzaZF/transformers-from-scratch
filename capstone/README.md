# Capstone: build, explain, debug, train

Four parts. Do them in order, without looking at `capstone/solutions/` until a part
meets its acceptance criteria. The website's Capstone lesson has the same tasks with
revealable solutions.

Prerequisite (once):

```bash
python scripts/make_tiny_corpus.py
python -m tfs.gpt.data --config configs/char_smoke.json
```

## Part A: causal attention from a blank file

Open `capstone/causal_attention.py`. It contains a docstring and two
`NotImplementedError`s. Implement multi-head causal self-attention using only
`nn.Linear`, `nn.Dropout` and tensor operations.

```bash
python -m pytest capstone/test_causal_attention.py
```

**Acceptance criteria**

- [ ] All 9 tests pass (8 if you skip the optional `last_weights` attribute; that one is reported as skipped).
- [ ] You wrote the file without copying from `tfs/` (test 9 checks for banned imports and calls; the honour system covers the rest).
- [ ] Every line that creates a tensor has a comment giving its shape in terms of B, T, C, h, d.

## Part B: explain every tensor shape

Fill in `capstone/shapes_worksheet.md` for one forward pass of the GPT model. No code
needed; when you are done, verify three of your answers by printing `.shape` in a
Python session.

**Acceptance criteria**

- [ ] All 18 rows are filled in and agree with `capstone/solutions/shapes_solution.md`.
- [ ] For each of the five questions under the table you wrote one or two sentences of your own.

## Part C: diagnose a broken training run

`capstone/broken_train.py` trains without errors and is wrong in four separate ways.

```bash
python capstone/broken_train.py
```

Find and fix the four bugs, one at a time. For each, write down (1) the symptom you
observed, with numbers, (2) the check that exposed it, (3) the one-line fix.

**Acceptance criteria** (after all four fixes, same seed)

- [ ] Loss at step 0 is within 0.05 of ln 49 = 3.892.
- [ ] Training loss at step 1000 is below 0.4.
- [ ] Validation loss is **higher** than training loss from step 200 on, and ends between 0.85 and 1.2. (The script trains on only 5,000 tokens, so it must overfit; a validation loss that follows the training loss down is a bug, not a success.)
- [ ] The greedy sample at step 1000 consists of recognisable fable sentences.
- [ ] Your written notes name four distinct root causes.

## Part D: train and evaluate your own configuration

Design a model, train it from random initialisation, and report on it.

1. Copy `capstone/my_config.json`, give it a new `name`, and choose your own tokenizer,
   context length, depth, width, learning rate and token budget. Change at least three
   settings relative to `configs/char_smoke.json` and write one sentence of reasoning for each.
2. Prepare, train, evaluate, generate, export:

```bash
python -m tfs.gpt.data       --config capstone/my_config.json
python -m tfs.gpt.train      --config capstone/my_config.json
python -m tfs.gpt.evaluate   --run runs/<name>
python -m tfs.gpt.generate   --run runs/<name> --prompt "A clever fox" --temperature 0.8 --top-k 40 --samples 3
python -m tfs.gpt.generate   --run runs/<name> --prompt "A clever fox" --greedy
python -m tfs.gpt.export_run --run runs/<name> --title "My model"
```

3. Write a one-page report (`capstone/REPORT.md`) using the template at the end of this file.

**Acceptance criteria**

- [ ] `meta.json` in your data directory says `"tokenizer_fitted_on": "train split only"`.
- [ ] The loss at step 0 is within 0.15 of ln(vocabulary size).
- [ ] The run finished, `ckpt_best.pt` exists, and `python -m tfs.gpt.evaluate` reproduces the validation loss you report.
- [ ] The report states hardware, parameters, tokens processed, training time and tokens per second, copied from `runs/<name>/summary.json`.
- [ ] The report compares your run with the baseline (`char_smoke`: validation loss 0.283 nats per character after 4,096,000 tokens) in **bits per character**, and says whether the comparison is at an equal token budget.
- [ ] The report says whether the model is under-fitting, well-fitted or over-fitting, citing the train/validation gap at the best checkpoint and at the end.
- [ ] The report includes three samples with temperature 0.8 / top-k 40 and one greedy sample, and one sentence on how they differ.
- [ ] The run appears in the website's training lab.

### Report template

```markdown
# Capstone report: <name>

## Configuration and reasoning
| Setting | Baseline (char_smoke) | Mine | Why |
|---|---|---|---|

## Results
| | Baseline | Mine |
|---|---|---|
| Parameters | 107,328 | |
| Tokenizer / vocabulary | char / 49 | |
| Tokens processed | 4,096,000 | |
| Training time, tokens per second | | |
| Hardware | | |
| Loss at step 0 (ln V) | 3.917 (3.892) | |
| Best validation loss, at step | 0.2845, 2000 | |
| Full-split validation loss, perplexity | 0.2831, 1.327 | |
| Bits per character | 0.4085 | |
| Train/validation gap at the end | 0.003 | |

## Diagnosis
Under-fit, well-fit or over-fit, and the evidence.

## Samples
...

## What I would try next, and what I expect it to do
```
