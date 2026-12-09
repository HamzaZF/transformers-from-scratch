import { Code } from '../components/Code';
import { M, r } from '../components/Tex';
import { Callout, H2, Solution, Table } from '../components/ui';
import { SRC } from '../lib/sources';

const SHAPES: [string, string, string][] = [
  ['idx', '(4, 16)', 'B sequences of T token ids'],
  ['self.tok_emb.weight', '(49, 64)', 'one row of width C per vocabulary entry'],
  ['self.pos_emb.weight', '(32, 64)', 'one row per supported position: block_size, not T'],
  ['pos = torch.arange(T)', '(16,)', 'positions 0..T-1 of this batch'],
  ['self.tok_emb(idx)', '(4, 16, 64)', 'a row of the table for every id'],
  ['self.pos_emb(pos)', '(16, 64)', 'no batch axis; added by broadcasting'],
  ['x', '(4, 16, 64)', 'the residual stream; preserved by every block'],
  ['self.w_q(x)', '(4, 16, 64)', "all heads' queries side by side"],
  ['q after .view(B, T, n_head, d_head)', '(4, 16, 4, 16)', 'last axis cut into h chunks of d'],
  ['q after .transpose(1, 2)', '(4, 4, 16, 16)', '(B, h, T, d)'],
  ['k.transpose(-2, -1)', '(4, 4, 16, 16)', '(B, h, d, T); d = T = 16 here by coincidence'],
  ['scores', '(4, 4, 16, 16)', '(B, h, T, T): one score per query-key pair per head'],
  ['self.mask[:, :, :T, :T]', '(1, 1, 16, 16)', 'broadcasts over batch and heads'],
  ['weights @ v', '(4, 4, 16, 16)', '(B, h, T, T) @ (B, h, T, d) = (B, h, T, d)'],
  ['out after the merge', '(4, 16, 64)', 'heads concatenated back to width C'],
  ['F.gelu(self.fc(x))', '(4, 16, 256)', 'the MLP expands to 4C'],
  ['logits', '(4, 16, 49)', 'a score per vocabulary entry per position'],
  ['logits.view(B*T, -1), targets.view(B*T)', '(64, 49), (64,)', 'one row per prediction'],
];

const BUGS = [
  {
    title: 'Bug 1: the loss is computed on probabilities',
    symptom: 'Step 0 looks right (3.891 against ln 49 = 3.892), then the loss sticks near 3.70 for all 1,000 steps.',
    check: 'Overfit one batch: it cannot be pushed below 2.93. After a second softmax the correct token can get at most e / (e + 48) = 0.054, so the loss has a floor just under ln V.',
    code: `# broken
probs = logits.softmax(dim=-1)
return F.cross_entropy(probs.view(-1, probs.size(-1)), targets.view(-1))
# fixed: cross_entropy takes RAW logits
return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))`,
  },
  {
    title: 'Bug 2: the causal mask is the upper triangle',
    symptom: "With bug 1 fixed the loss collapses to 0.20 by step 200 and 0.10 by step 1000, on “validation” too, while the greedy sample is 'A clever foxxxxxxxxxxxxxxxxxxxxx'. Too good to be true, and the text disagrees with the loss.",
    check: 'The causality check fails: changing tokens after position t changes the logits before t. With triu, position t attends to position t + 1, which holds its own label. At generation time there is no future to read, hence the noise.',
    code: `# broken: position i sees j >= i
torch.triu(torch.ones(BLOCK, BLOCK, dtype=torch.bool))
# fixed: position i sees j <= i
torch.tril(torch.ones(BLOCK, BLOCK, dtype=torch.bool))`,
  },
  {
    title: 'Bug 3: gradients are never reset',
    symptom: "Training now works but crawls: loss 2.12 at step 500 and 1.80 at step 1000, with greedy samples stuck on 'the the the'. (After the fix: 0.48 at step 500.)",
    check: 'Compare the loop with the seven-line step of lesson 13: zero_grad is missing. backward() adds to .grad, so every update uses the clipped sum of all gradients so far. Experimentally, call backward() twice on one batch and watch any .grad double.',
    code: `loss = loss_fn(model(x), y)
optimizer.zero_grad(set_to_none=True)   # the missing line
loss.backward()`,
  },
  {
    title: 'Bug 4: “validation” is measured on training data',
    symptom: 'Everything looks excellent: train 0.273, val 0.281 at step 1000. But the model was trained on 5,000 characters, about 19 fables; lesson 14 showed that this much data bottoms out near 1.05 on unseen text.',
    check: 'Ask what the validation loss should be for this amount of data, then read where val_loss comes from. After the fix the training loss is unchanged and validation ends at 0.97: three and a half times higher, and no longer improving. The run was overfitting all along; only the measurement hid it.',
    code: `# broken
val_loss = estimate(model, train_data, seed=2)
# fixed
val_loss = estimate(model, val_data, seed=2)`,
  },
];

export default function L19() {
  return (
    <>
      <Callout kind="note" title="How to take the capstone">
        <p>
          Four parts, in order, with the lessons closed where you can manage it. Every part has acceptance criteria you can check yourself and a
          solution you can reveal afterwards. The same material is in <code>capstone/README.md</code>; the solutions are in{' '}
          <code>capstone/solutions/</code>. One-time setup:
        </p>
        <Code lang="bash" code={`python scripts/make_tiny_corpus.py
python -m tfs.gpt.data --config configs/char_smoke.json`} />
      </Callout>

      <H2 n="A">Implement causal attention from a blank file</H2>
      <p>
        Open <code>capstone/causal_attention.py</code>. It contains a docstring with the required interface and two{' '}
        <code>NotImplementedError</code>s. Write multi-head causal self-attention using only <code>nn.Linear</code>, <code>nn.Dropout</code> and
        tensor operations: no <code>nn.MultiheadAttention</code>, no <code>F.scaled_dot_product_attention</code>, no imports from <code>tfs</code>.
      </p>
      <Code lang="bash" code={`python -m pytest capstone/test_causal_attention.py`} />
      <h3>Acceptance criteria</h3>
      <ul>
        <li>All 9 tests pass: parameter names and shapes, output shapes, causality under changed future tokens, exact agreement with the course's reference module after loading its weights, the first position depending only on itself, weights that are causal distributions, zero gradient to the future, dropout only in training mode, and no banned shortcuts.</li>
        <li>Every line that creates a tensor carries a comment with its shape in terms of B, T, C, h and d.</li>
        <li>You did not copy from <code>tfs/</code>. (The tests cannot see that; you can.)</li>
      </ul>
      <Solution label="Reveal the reference implementation">
        <Code code={SRC.capstoneSolution} title="capstone/solutions/causal_attention.py" />
        <p>
          If a test fails, the message names the usual cause. The two that catch most first attempts: test 3 (the mask is applied after the
          softmax, or is the wrong triangle) and test 4 (a missing <M>{r`1/\sqrt{d}`}</M>, a softmax over the wrong axis, or heads merged without the transpose).
        </p>
      </Solution>

      <H2 n="B">Explain every tensor shape</H2>
      <p>
        Fill in <code>capstone/shapes_worksheet.md</code> for one forward pass of <code>tfs.gpt.model.GPT</code> with{' '}
        <M>{r`B = 4`}</M>, <M>{r`T = 16`}</M>, <code>block_size</code> = 32, <M>{r`V = 49`}</M>, <M>{r`C = \dm = 64`}</M>, <M>{r`h = 4`}</M>, <M>{r`L = 2`}</M>. Eighteen
        tensors, numbers only, plus five short questions. Do it on paper first; then check three of your answers by printing <code>.shape</code>.
      </p>
      <h3>Acceptance criteria</h3>
      <ul>
        <li>All 18 shapes are correct, and for each you can say in a few words <em>why</em> each axis has that size.</li>
        <li>You can answer without running code: which tensor grows quadratically with <M>T</M>; why the mask is sliced to <M>{r`T \times T`}</M>; along which axis the softmax runs; which weight is used twice.</li>
      </ul>
      <Solution label="Reveal the shapes">
        <Table head={['#', 'Tensor', 'Shape', 'Why']} numeric={[0]} rows={SHAPES.map(([t, s, w], i) => [i + 1, <code>{t}</code>, <code>{s}</code>, w])} />
        <p>
          Four rows read <code>(4, 4, 16, 16)</code> for four different reasons. That is why this configuration was chosen: with <M>{r`d = T`}</M> a
          swapped axis does not raise a shape error, so you have to know which axis is which. The score tensor is the only one quadratic in{' '}
          <M>T</M>; the softmax runs over its last axis (keys); <code>tok_emb.weight</code> is used twice (input embedding and, transposed, output layer);
          and <M>{r`T = 40`}</M> would fail because neither the mask nor <code>pos_emb</code> extends past <code>block_size</code> = 32.
        </p>
      </Solution>

      <H2 n="C">Diagnose an intentionally broken training run</H2>
      <p>
        <code>capstone/broken_train.py</code> is a complete, short training script. It runs without a single error or warning, prints falling
        numbers, and is wrong in <strong>four</strong> separate ways. Each bug is one line, or one missing line. They hide one another, so the
        symptoms appear one at a time as you fix them.
      </p>
      <Code lang="bash" code={`python capstone/broken_train.py`} />
      <p>
        For each bug write down the symptom with numbers, the check that exposed it, and the fix. Use the table of checks from lesson 14:
        loss at step 0, overfitting one batch, the causality test, gradient behaviour, whether samples agree with the loss, and whether the
        validation loss behaves like a loss on unseen text.
      </p>
      <h3>Acceptance criteria (after all four fixes, same seed)</h3>
      <ul>
        <li>Loss at step 0 within 0.05 of <M>{r`\ln 49 = 3.892`}</M>.</li>
        <li>Training loss at step 1000 below 0.4.</li>
        <li>Validation loss above training loss from step 200 on, ending between 0.85 and 1.2. The script trains on 5,000 characters, so it <em>must</em> overfit.</li>
        <li>The greedy sample at step 1000 is made of recognisable fable sentences.</li>
        <li>Your notes name four distinct root causes.</li>
      </ul>
      <p className="small muted">Reveal the bugs one at a time. The numbers were recorded by running <code>python capstone/solutions/verify_broken_train.py</code>, which applies each fix in turn and reruns the script.</p>
      {BUGS.map((b, i) => (
        <Solution key={i} label={`Reveal bug ${i + 1}`}>
          <p><strong>{b.title}.</strong></p>
          <p><strong>Symptom.</strong> {b.symptom}</p>
          <p><strong>How to find it.</strong> {b.check}</p>
          <Code code={b.code} title="capstone/broken_train.py" />
        </Solution>
      ))}

      <H2 n="D">Train and evaluate your own configuration</H2>
      <p>
        Design a model, train it from random initialisation, and write a one-page report. Start from <code>capstone/my_config.json</code>; change
        at least three settings relative to the smoke test (tokenizer, context, depth, width, learning rate, budget, dropout …) and give one
        sentence of reasoning for each change <em>before</em> training.
      </p>
      <Code lang="bash" code={`python -m tfs.gpt.data       --config capstone/my_config.json
python -m tfs.gpt.train      --config capstone/my_config.json
python -m tfs.gpt.evaluate   --run runs/<name>
python -m tfs.gpt.generate   --run runs/<name> --prompt "A clever fox" --temperature 0.8 --top-k 40 --samples 3
python -m tfs.gpt.generate   --run runs/<name> --prompt "A clever fox" --greedy
python -m tfs.gpt.export_run --run runs/<name> --title "My model"`} />
      <h3>Acceptance criteria</h3>
      <ul>
        <li><code>meta.json</code> in your data directory says the tokenizer was fitted on the training split only.</li>
        <li>The loss at step 0 is within 0.15 of <M>{r`\ln V`}</M>.</li>
        <li>The run finished, <code>ckpt_best.pt</code> exists, and <code>evaluate</code> reproduces the validation loss you report.</li>
        <li>The report states hardware, parameters, tokens processed, training time and tokens per second (from <code>summary.json</code>).</li>
        <li>It compares your run with the baseline in <strong>bits per character</strong> and says whether the comparison is at an equal token budget and an equal amount of text.</li>
        <li>It says whether the model under-fits, fits well or over-fits, citing the train/validation gap at the best checkpoint and at the end.</li>
        <li>It includes three sampled continuations and one greedy one, and a sentence on how they differ.</li>
        <li>The run is visible in the training lab.</li>
      </ul>
      <Solution label="Reveal a worked example of the report">
        <p>
          There is no single right configuration, so the solution is an example of the reasoning and the reporting, using a run recorded for
          this course: the same architecture as the smoke test with a BPE-512 tokenizer. The full text is in{' '}
          <code>capstone/solutions/part_d_example_report.md</code>.
        </p>
        <Table
          numeric={[1, 2]}
          head={['', 'Baseline (char_smoke)', 'Example (bpe_fables)']}
          rows={[
            ['Tokenizer / vocabulary', 'characters / 49', 'BPE / 512'],
            ['Parameters', '107,328', '136,960'],
            ['Tokens processed', '4,096,000', '2,457,600'],
            ['Text processed (characters)', '4.1 million', '7.5 million'],
            ['Loss at step 0 (ln V)', '3.917 (3.892)', '6.249 (6.238)'],
            ['Full-split validation loss (nats/token)', '0.2831', '0.3186'],
            ['Perplexity per token', '1.327', '1.375'],
            ['Bits per character', '0.4085', '0.1515'],
            ['Train − validation gap at the end', '−0.003', '+0.001'],
          ]}
        />
        <p>
          What a good report notices here: the BPE model's loss per <em>token</em> is higher, yet it needs far fewer bits per <em>character</em>,
          because one of its tokens covers about three characters. The comparison is not at an equal amount of text (the BPE run read almost
          twice as many characters), so the fair conclusion is “BPE is at least competitive, and a matched-text rerun is needed to say more”,
          not “BPE is 2.7 times better”. Neither run shows a train/validation gap, so both are limited by training time or capacity, not by overfitting.
        </p>
      </Solution>

      <H2>When you are done</H2>
      <p>
        If you can do parts A to C without notes, you understand the model well enough to derive its equations, implement its components, and
        debug its training. Part D is the same loop real projects run at larger scale: choose a configuration, state what you expect, train,
        measure honestly, and explain the difference.
      </p>
    </>
  );
}
