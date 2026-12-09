# Capstone solutions (spoilers)

| Part | Solution |
|---|---|
| A | `causal_attention.py`: reference implementation with the shape of every tensor |
| B | `shapes_solution.md` |
| C | below, plus `verify_broken_train.py` (applies the fixes one by one and runs each stage) and `fixed_train.py` (the result) |
| D | `part_d_example_report.md`: a worked example of the report, with real numbers from a run on this repository's author machine |

Run the tests of part A against the reference:

```bash
CAPSTONE_SOLUTION=1 python -m pytest capstone/test_causal_attention.py           # bash
$env:CAPSTONE_SOLUTION = "1"; python -m pytest capstone/test_causal_attention.py   # PowerShell
```

## Part C: the four bugs

The numbers below were produced by `python capstone/solutions/verify_broken_train.py`
(CPU, seed 0). Yours should match to the first decimals. The bugs are listed in the order
in which their symptoms become visible; each one hides the next.

### Bug 1: the loss is computed on probabilities, not logits

```python
probs = logits.softmax(dim=-1)
return F.cross_entropy(probs.view(-1, probs.size(-1)), targets.view(-1))   # softmax is applied twice
```

**Symptom.** Step 0 looks healthy (3.891, ln 49 = 3.892), then the loss sticks:

```
step    0 | train 3.8911      step  500 | train 3.6931      step 1000 | train 3.7173
```

**How to find it.** The "overfit one batch" check fails: even one fixed batch cannot be
pushed below 2.93. Probabilities lie in [0, 1], so after a second softmax the largest
possible probability for the correct token is e / (e + 48) = 0.054, and the smallest possible
loss is -ln 0.054 = 2.92. A loss with a floor just below ln V is the signature of this bug.

**Fix.** `return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))`

### Bug 2: the causal mask is the wrong triangle

```python
torch.triu(torch.ones(BLOCK, BLOCK, dtype=torch.bool))    # upper triangle: position i sees j >= i
```

**Symptom.** With bug 1 fixed the loss collapses, on "validation" too, while the samples are
garbage:

```
step  200 | train 0.1986 | val 0.1999 | 'A clever foxxxxxxxxxxxxxxxxxxxxxeeeeeeeeeeeeeeeeee...'
step 1000 | train 0.0983 | val 0.1026 | 'A clever foxxxxxxxxxxxxxxxxxxxxx                 ...'
```

A per-character loss of 0.10 after 200 steps on 5,000 characters is too good to be true, and
text that bad cannot come from a model that good. The model is reading its labels: with the
upper triangle, position t attends to position t+1, which holds exactly the token it must
predict. During generation there is no future to read, so the output is noise.

**How to find it.** The causality check: change the tokens after position t and compare
the logits before t. They change. (Or print `model.blocks[0].attn.mask[0, 0, :4, :4]`.)

**Fix.** `torch.tril(...)`

### Bug 3: the gradients are never reset

```python
loss = loss_fn(model(x), y)
loss.backward()                 # no optimizer.zero_grad() before it
```

**Symptom.** Training now works, but far too slowly, and the greedy samples stay stuck on the
commonest words:

```
step  500 | train 2.1173 | 'A clever fox and and and and and the the the the the ...'
step 1000 | train 1.7991 | 'A clever fox t the ton the the the ton the ton the ...'
```

`backward()` *adds* to `.grad`. Without `zero_grad()` every step uses the sum of all
gradients so far (rescaled by the clipping), so the update direction is dominated by stale
gradients from parameters that have since moved. It behaves like momentum with almost no
decay.

**How to find it.** Compare the loop with the seven-line step of lesson 13: one line is
missing. Experimentally: call `loss.backward()` twice on the same batch without stepping and
look at any `.grad`; it doubles.

**Fix.** Add `optimizer.zero_grad(set_to_none=True)` before `loss.backward()`.

### Bug 4: "validation" is measured on training data

```python
val_loss = estimate(model, train_data, seed=2)     # should be val_data
```

**Symptom.** Everything looks excellent, which is the problem:

```
step  500 | train 0.4836 | val 0.4946
step 1000 | train 0.2731 | val 0.2806
```

The model was trained on 5,000 characters (about 19 fables). Lesson 14's overfitting demo,
with a similar amount of data, bottomed out near 1.05 on unseen text. A validation loss of
0.28 that tracks the training loss to two decimals is a loss on text the model has memorised.

**How to find it.** Ask what the validation number *should* be for this amount of data,
then read where `val_loss` comes from.

**Fix.** `estimate(model, val_data, seed=2)`. Now the run tells the truth:

```
step  200 | train 1.4762 | val 1.6917
step  500 | train 0.4836 | val 1.0347
step 1000 | train 0.2731 | val 0.9667 | 'A clever fox found a jar of honey home. Moral: The owrk is done.'
```

The training loss is unchanged (the bug was only in the measurement); the validation loss is
3.5 times higher and has stopped improving: the model is overfitting, as it must on 19 fables.

### What the exercise is for

None of the four bugs raises an exception, and three of the four produce a *falling* loss.
The habits that found them are the ones to keep: know what each number should be before
you look at it (ln V at step 0; a plausible validation loss for the data size), distrust
results that are too good, check that samples agree with the loss, and test invariants
(causality, overfitting one batch) instead of reading code and hoping.
