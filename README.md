# Transformers from Scratch

**Read the course online: https://hamzazf.github.io/transformers-from-scratch/** (nothing to install)

A course website and its companion PyTorch project. The goal: understand the
original Transformer well enough to derive its main equations, implement its components,
debug training, and pretrain a small GPT-style language model from random initialisation.

- **Part 1** rebuilds the 2017 Transformer of *Attention Is All You Need*, lesson by lesson, ending in a working encoder-decoder that translates a toy language pair.
- **Part 2** turns its decoder into a decoder-only language model and trains it: data, tokenizers, loss, optimiser, checkpoints, sampling.
- **Capstone**: write causal attention from a blank file, explain every tensor shape, find four planted bugs in a training script, train your own configuration.

Every lesson gives the intuition, the equation with every symbol defined, tensor shapes, a
worked numeric example, the PyTorch implementation (read directly from the tested source
files), and an exercise with a revealable solution.

## Quick start

To read the course, use the link above. It is published with GitHub Pages: every push to
`main` rebuilds and redeploys it automatically (`.github/workflows/pages.yml`, about one minute).

To run it on your own machine instead (needed only if you want to change lessons or see your
own training runs in the labs): on Windows, double-click **`open-course-site.bat`** in this
folder. It starts the site and opens it in your browser; keep its window open while you study.
The local site only answers while that window (or `npm run dev`) is running.

```bash
# 1. the website (Node 18+)
cd web
npm install
npm run dev            # open http://localhost:5173

# 2. the Python project (Python 3.10+, CPU is enough)
pip install -r requirements.txt
python -m pytest       # 52 tests, about 25 s
```

The site ships with fixtures and training runs already exported (`web/public/fixtures`,
`web/public/runs`), so every lab works immediately. To regenerate all of them yourself:

```bash
python scripts/reproduce.py                 # about 40 minutes on a laptop CPU
python scripts/reproduce.py --tinystories   # also the TinyStories experiment (downloads 22 MB, about 45 more minutes)
```

A production build is `cd web && npm run build` (output in `web/dist`, serve it with `npm run preview`).

## Layout

```
tfs/attention.py            scaled dot-product and multi-head attention, every step explicit
tfs/masks.py                padding and causal masks
tfs/paper/                  the 2017 encoder-decoder: model, schedule, toy translation task, train, trace, translate
tfs/gpt/                    a separate decoder-only model: model, tokenizers (char + BPE), data, train, evaluate, generate, export_run, trace
tfs/lab/attention_fixture.py   exports the fixture the browser lab must reproduce
configs/                    one JSON file per experiment
scripts/                    make_tiny_corpus.py, download_tinystories.py, reproduce.py
tests/                      52 tests; the acceptance criteria below are among them
capstone/                   starter files, acceptance tests, the broken training script, solutions/
web/                        React + TypeScript + Three.js + KaTeX site (Vite)
  src/lib/attention.ts        the browser's attention engine (port of tfs/attention.py)
  src/three/                  the 3D engine, step controls, 2D fallback
  src/scenes/                 head split/recombine, encoder-decoder flow, decoder block
  src/labs/                   attention lab, training lab, sampling lab, BPE demo
  src/lessons/                19 lessons + references
```

## Commands by stage

### Stage 1: attention lab

```bash
python -m tfs.lab.attention_fixture     # PyTorch -> web/public/fixtures/attention_fixture.json
cd web && npm test                      # the TypeScript engine must reproduce every tensor of the fixture
```

Then open lesson 4 (Attention lab): four tokens, `d_model = 8`, two heads. Select a query
token and head, edit the inputs, toggle the causal mask. Q/K/V projections, raw scores,
scaled scores, masked scores, softmax weights and outputs are recomputed from the actual
calculation, and the page re-verifies itself against the fixture on load.

### Stage 2: the 2017 architecture and a toy translator

```bash
python -m tfs.paper.train                                   # trains runs/toy_translation (about 1 minute)
python -m tfs.paper.translate "heute trinkt sie kaffee" "wir wollen brot kaufen"
python -m tfs.paper.train --no-positional-encoding --out runs/toy_translation_nope    # ablation exercise
python -m tfs.paper.trace                                   # activations for the 3D scenes
```

### Stage 3: decoder-only language model

```bash
# prepare data
python scripts/make_tiny_corpus.py                          # data/tiny_fables.txt: 2,000 generated fables, no download
python -m tfs.gpt.data     --config configs/char_smoke.json # split by document, char tokenizer fitted on train only

# train, evaluate, generate (CPU smoke test)
python -m tfs.gpt.train    --config configs/char_smoke.json
python -m tfs.gpt.evaluate --run runs/char_smoke
python -m tfs.gpt.generate --run runs/char_smoke --prompt "A clever fox" --greedy
python -m tfs.gpt.generate --run runs/char_smoke --prompt "A clever fox" --temperature 0.8 --top-k 40
python -m tfs.gpt.generate --run runs/char_smoke --prompt "A clever fox" --temperature 1.0 --top-p 0.9 --samples 3

# resume from a checkpoint
python -m tfs.gpt.train    --config configs/char_smoke.json --out runs/char_smoke_resumed --stop-at 1000
python -m tfs.gpt.train    --config configs/char_smoke.json --out runs/char_smoke_resumed --resume

# publish a run to the website's training lab, and export a block trace for the 3D scene
python -m tfs.gpt.export_run --run runs/char_smoke
python -m tfs.gpt.trace      --run runs/char_smoke

# subword tokenizer (BPE trained only on the training split)
python -m tfs.gpt.data  --config configs/bpe_fables.json
python -m tfs.gpt.train --config configs/bpe_fables.json

# configurable TinyStories experiment
python scripts/download_tinystories.py --train-mb 20 --val-mb 2
python -m tfs.gpt.data     --config configs/tinystories_small.json
python -m tfs.gpt.train    --config configs/tinystories_small.json
python -m tfs.gpt.evaluate --run runs/tinystories_small --max-tokens 200000
python -m tfs.gpt.generate --run runs/tinystories_small --prompt "Once upon a time" --temperature 0.8 --top-k 40

# the controlled experiment of lesson 18 (run it yourself before revealing the recorded results)
python -m tfs.gpt.train --config configs/exp_context_16.json
python -m tfs.gpt.train --config configs/exp_context_64.json
python -m tfs.gpt.train --config configs/exp_context_256.json
```

Any config value can be overridden: `--set train.lr=0.001 model.n_layer=3 name=my_run`.

### Capstone

```bash
python -m pytest capstone/test_causal_attention.py     # part A: fails until you implement capstone/causal_attention.py
python capstone/broken_train.py                        # part C: runs without errors, wrong in four ways
```

See `capstone/README.md` for the four parts and their acceptance criteria, and
`capstone/solutions/` for the solutions (spoilers).

## Verification: commands and observed results

Everything below was run on one machine:

| | |
|---|---|
| CPU | Intel Core Ultra 7 155H (16 cores, 22 logical processors), **CPU only**, no GPU used |
| RAM | 31.4 GB |
| OS | Windows 11 Home (10.0.26200) |
| Software | Python 3.11.0, PyTorch 2.14.0+cpu, NumPy 2.4.6, Node 24.14.0, npm 10.9.0 |

### Readiness criteria

| Criterion | Command | Observed |
|---|---|---|
| The website builds | `cd web && npm run build` | `tsc --noEmit` clean, `vite build` succeeded ("built in 4.48s") |
| The attention fixture matches PyTorch | `python -m tfs.lab.attention_fixture` | 8 cases; max abs difference of the long-hand computation vs the course module 2.1e-15, vs `F.scaled_dot_product_attention` 8.9e-16, vs `nn.MultiheadAttention` 2.1e-15, vs a float32 run 1.2e-06 |
| The browser reproduces the fixture | `cd web && npm test` | 15 tests passed; worst \|browser - PyTorch\| over all 13 tensors and 8 cases = **1.066e-14** (documented tolerance 1e-9 absolute) |
| | open lesson 4 in a browser | badge "PASS · max error 1.1e-14" |
| Changing future tokens leaves earlier logits unchanged (eval mode) | `python -m pytest tests/test_gpt_causality.py` | 8 passed, including the same check with the mask removed (which must and does fail), and a gradient version |
| A tiny model can overfit one batch | `python -m pytest tests/test_gpt_training.py -k overfit` | passed: loss from about 3.9 to below 0.05 in 400 steps, every next token predicted correctly |
| A CPU run saves a checkpoint, reloads it, generates text | `python -m pytest tests/test_checkpoint.py` | 2 passed: reloaded weights reproduce the logged validation loss; generation is deterministic per seed; a run interrupted at step 30 and resumed is bit-for-bit identical to an uninterrupted one |
| All tests | `python -m pytest` | **52 passed** |

The same save/reload/generate path at full size (commands in stage 3):

```
> python -m tfs.gpt.train --config configs/char_smoke.json
char_smoke: 107,328 parameters | vocab 49 | block 64 | 2000 steps x 2,048 tokens = 4,096,000 training tokens
step      0 | train 3.9179 | val 3.9165        (ln 49 = 3.892)
step   2000 | train 0.2819 | val 0.2845
done: 4,096,000 tokens in 186.9s of training (21,918 tokens/s), wall 203.2s | final val loss 0.2845 (perplexity 1.33)

> python -m tfs.gpt.evaluate --run runs/char_smoke
runs\char_smoke [best @ step 2000] on val (53,568 tokens)
  loss        0.2831 nats/token   (uniform guessing: 3.8918)
  perplexity  1.327

> python -m tfs.gpt.generate --run runs/char_smoke --prompt "A clever fox" --greedy
A clever fox was caught in a net by the river. A quiet heron heard the cry and came to help. "You are tooo weak to save me," said the fox. The crow smiled and said nothing. ...

> python -m tfs.gpt.train ... --out runs/char_smoke_resumed --stop-at 1000    then    --resume
stopped at step 1000 (simulated interruption); continue with --resume
resumed from step 1000 (2,048,000 tokens seen)
done: ... final val loss 0.2845 (perplexity 1.33)          # identical to the uninterrupted run; evaluate also gives 0.2831
```

### Benchmarks that were actually run

All on the hardware above, CPU only. "Training time" excludes evaluation. Several runs
shared the CPU with other work (builds, tests, other runs), so tokens/s are conservative
and vary: a 200-step probe of the smoke configuration alone measured 40,000 to 52,000 tokens/s.

| Run | Model | Parameters | Tokens processed | Training time | Tokens/s | Result |
|---|---|---|---|---|---|---|
| `toy_translation` (2017 enc-dec) | N=2, d_model 16, 2 heads | 16,624 | 2,012,223 | 66.2 s incl. evaluation | 30,388 | held-out exact match 100% (405 unseen sentences), first reached at step 500; held-out loss 0.088 |
| `toy_translation_nope` (no positional encoding) | same | 16,624 | 2,012,223 | not timed in isolation | | exact match 93.1% overall, 36.4% on the order-sensitive patterns |
| `toy_translation_1layer` (`--layers 1`) | N=1, d_model 16 | 9,136 | 2,012,223 | 54.6 s incl. evaluation | 36,887 | exact match 100% |
| `toy_translation_d8` (`--d-model 8 --heads 1 --d-ff 16`) | N=2, d_model 8 | 3,640 | 2,012,223 | 56.1 s incl. evaluation | 35,872 | exact match 89.1% overall, 0% on the name patterns (it outputs "anna" for every name) |
| `char_smoke` | 2 layers, d_model 64, 4 heads, context 64, chars | 107,328 | 4,096,000 | 186.9 s | 21,918 | val loss 0.2831 nats/char, perplexity 1.327, 0.41 bits/char |
| `char_overfit` (1% of the data, no regularisation) | same | 107,328 | 3,072,000 | 38.9 s | 78,926 | best val 1.046 at step 550, then rising to 1.149 while train falls to 0.114 |
| `bpe_fables` | same, BPE-512 | 136,960 | 2,457,600 | 80.9 s | 30,368 | val loss 0.3186 nats/token, perplexity 1.375, 0.15 bits/char |
| `exp_context_16` | context 16, batch 128 | 104,256 | 2,048,000 | 104.1 s | 19,668 | val loss 0.622 |
| `exp_context_64` | context 64, batch 32 | 107,328 | 2,048,000 | 55.2 s | 37,133 | val loss 0.539 |
| `exp_context_256` | context 256, batch 8 | 119,616 | 2,048,000 | 162.2 s | 12,626 | val loss 1.116 |
| `exp_context_64_long` | as above, 4x budget | 107,328 | 8,192,000 | 404.9 s | 20,232 | val loss 0.218 |
| `exp_context_256_long` | as above, 4x budget | 119,616 | 8,192,000 | 681.9 s | 12,013 | val loss 0.213 |
| `tinystories_small` | 4 layers, d_model 128, 4 heads, context 128, BPE-2048 | 1,071,872 | 12,001,280 | 2,588.6 s (43 min) | 4,636 | val loss 2.512 nats/token (first 200,000 validation tokens), perplexity 12.33, 0.97 bits/char; loss at step 0: 7.652 (ln 2048 = 7.625) |

TinyStories sample after 12 M tokens (`--temperature 0.8 --top-k 40`):

> Once upon a time, there was a big, red ball. The ball was big and had a toy. The ball liked to play with the ball. As they were playing, the ball rolled fast as fast. The ball started to move! ...

Locally fluent, not coherent over a story: what a 1 M-parameter model shows after about two
passes over a 5.6 M-token slice. The loss was still falling when the budget ended.

## What is faithful to the paper, and what is not

Faithful: encoder-decoder with all three attention uses, scaled dot-product and multi-head
attention, sinusoidal positions, embeddings scaled by sqrt(d_model), one weight matrix shared
by both embeddings and the output layer, post-norm residual sub-layers, ReLU feed-forward,
dropout 0.1, Adam (0.9, 0.98, 1e-9), the paper's learning-rate formula, label smoothing 0.1.
The base configuration (N=6, d_model 512, 8 heads, d_ff 2048, V=37,000) builds and has
63,045,632 parameters (the paper reports 65 million; see lesson 6).

Simplified for the toy translation exercise (all labelled in lesson 9): 2,700 synthetic
sentence pairs from a hand-written grammar instead of WMT 2014; whole-word tokens; N=2,
d_model 16; 400 warm-up steps; fixed batches of 64 pairs; greedy decoding instead of beam
search; no checkpoint averaging; exact-match accuracy instead of BLEU. Initialisation is not
specified by the paper and is an explicit choice in `tfs/paper/model.py`.

The decoder-only model follows GPT-2's arrangement (pre-norm, final layer norm, learned
positions, GELU, scaled residual initialisation); lesson 10 lists every difference from Part 1.

## Data

- `data/tiny_fables.txt` is generated locally by `scripts/make_tiny_corpus.py` from a seeded template grammar (2,000 fables, 534,489 characters). It is not natural language; it exists so the CPU smoke test needs no download.
- TinyStories: `scripts/download_tinystories.py` fetches the first 20 MB of `TinyStoriesV2-GPT4-train.txt` (25,552 complete stories) and the first 2 MB of `TinyStoriesV2-GPT4-valid.txt` (2,581 stories) from https://huggingface.co/datasets/roneneldan/TinyStories (licence CDLA-Sharing-1.0), using the dataset's own train/validation split. The BPE tokenizer (2,048 tokens) is trained on the training slice only.
- Generated data and run directories (`data/`, `runs/`) are not needed to use the website; the exported JSON under `web/public/` is.

## Notes and limits

- **No genuine blockers were hit.** Ordinary issues fixed along the way: KaTeX macro arguments (a `#` in a colour code), JSON `NaN` rejected by browsers (exports are now strict JSON), the 2D fallback layout, and scene framing.
- Everything was run on Windows with CPU PyTorch. The code has no GPU-specific paths and no Windows-specific ones (except reading the CPU name for reports), but Linux/macOS and CUDA were not tested here.
- Timings are single measurements on a laptop under mixed load; treat them as orders of magnitude.
- The 3D scenes need WebGL; without it they fall back to the 2D rendering automatically (also available via the 2D button). Deep links: `#/translation-trace?step=10&view=2d&theme=light`.
- The BPE trainer is pure Python: fine for tens of megabytes (6.6 s for the 20 MB slice), not for the full 2 GB corpus.
- Not covered: beam search, BLEU, mixed precision, multi-GPU training, KV caching in generation, and actual instruction tuning (lesson 17 explains it and shows the loss; it is not run).

## References

1. Vaswani et al. (2017). *Attention Is All You Need.* https://arxiv.org/abs/1706.03762 (section links in the lessons point to https://arxiv.org/html/1706.03762v7)
2. Radford et al. (2019). *Language Models are Unsupervised Multitask Learners* (GPT-2 report). https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
3. Eldan & Li (2023). *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?* https://arxiv.org/abs/2305.07759
4. PyTorch documentation. https://pytorch.org/docs/stable/ (the specific pages are listed on the site's References page)
