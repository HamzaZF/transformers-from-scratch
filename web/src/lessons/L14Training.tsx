import { Code } from '../components/Code';
import { LineChart } from '../components/LineChart';
import { M, r } from '../components/Tex';
import { Callout, Exercise, H2, Prompt, Solution, Table } from '../components/ui';
import { compact, duration, fmt, fmtInt } from '../lib/format';
import { type RunFile, describeHardware, useRun, visible } from '../lib/runs';
import { SRC } from '../lib/sources';

function RunTiles({ run }: { run: RunFile }) {
  const s = run.summary;
  return (
    <>
      <div className="stat-tiles" style={{ margin: '10px 0 8px' }}>
        <div className="stat"><div className="stat-label">Final validation loss</div><div className="stat-value">{fmt(s.final_val_loss, 3)}</div><div className="stat-sub">perplexity {fmt(s.final_val_perplexity, 2)}</div></div>
        <div className="stat"><div className="stat-label">Loss at step 0</div><div className="stat-value">{fmt(run.metrics[0].val_loss, 3)}</div><div className="stat-sub">ln V = {fmt(Math.log(s.data.vocab_size), 3)}</div></div>
        <div className="stat"><div className="stat-label">Parameters</div><div className="stat-value">{fmtInt(s.parameters)}</div><div className="stat-sub">{run.config.model.n_layer} layers, d_model {run.config.model.d_model}</div></div>
        <div className="stat"><div className="stat-label">Tokens processed</div><div className="stat-value">{fmtInt(s.tokens_processed)}</div><div className="stat-sub">{fmtInt(s.steps)} steps</div></div>
        <div className="stat"><div className="stat-label">Training time</div><div className="stat-value">{duration(s.train_seconds)}</div><div className="stat-sub">{fmtInt(s.tokens_per_second)} tokens/s</div></div>
      </div>
      <p className="small muted">Hardware: {describeHardware(s.hardware)}. Wall-clock including evaluations: {duration(s.wall_seconds)}.</p>
    </>
  );
}

function Curves({ run, height = 260 }: { run: RunFile; height?: number }) {
  return (
    <LineChart
      ariaLabel={`Training and validation loss of ${run.title}`}
      series={[
        { id: 'val', label: 'validation', color: 'var(--q)', points: run.metrics.map((m) => ({ x: m.step, y: m.val_loss })) },
        { id: 'train', label: 'train', color: 'var(--q)', dashed: true, points: run.metrics.map((m) => ({ x: m.step, y: m.train_loss })) },
      ]}
      xLabel="optimiser step" yLabel="cross-entropy (nats per token)" height={height} xFormat={(x) => fmtInt(x)} yFormat={(y) => fmt(y, 3)}
    />
  );
}

export default function L14() {
  const smoke = useRun('char_smoke').data;
  const over = useRun('char_overfit').data;
  const ts = useRun('tinystories_small').data;
  const best = over ? over.metrics.reduce((a, b) => (b.val_loss < a.val_loss ? b : a)) : null;
  const last = over ? over.metrics[over.metrics.length - 1] : null;
  const lastSample = (run: RunFile, k = 1) => run.snapshots[run.snapshots.length - 1]?.samples[k]?.text ?? '';
  return (
    <>
      <H2 n="14.1">Intuition</H2>
      <p>
        A training run is a loop around the step of lesson 13, plus three habits that separate a run you can trust from one you cannot:
        <strong> measure</strong> on data the model is not trained on, <strong>save</strong> enough to continue after an interruption, and{' '}
        <strong> check</strong> a few numbers whose correct values you know in advance.
      </p>

      <H2 n="14.2">The commands</H2>
      <Code lang="bash" code={`# 1. prepare data: split, fit the tokenizer on the training split, encode
python scripts/make_tiny_corpus.py
python -m tfs.gpt.data     --config configs/char_smoke.json

# 2. train from random initialisation (about 2 to 4 minutes on a laptop CPU)
python -m tfs.gpt.train    --config configs/char_smoke.json

# 3. evaluate a checkpoint on the whole validation split
python -m tfs.gpt.evaluate --run runs/char_smoke

# 4. generate text
python -m tfs.gpt.generate --run runs/char_smoke --prompt "A clever fox" --temperature 0.8 --top-k 40

# 5. resume: stop a run halfway, then continue it from its checkpoint
python -m tfs.gpt.train    --config configs/char_smoke.json --out runs/resume_demo --stop-at 1000
python -m tfs.gpt.train    --config configs/char_smoke.json --out runs/resume_demo --resume

# 6. publish the run to this website's training lab
python -m tfs.gpt.export_run --run runs/char_smoke`} />
      <p>
        Every setting lives in the JSON config; any of them can be overridden on the command line, for example{' '}
        <code>--set train.lr=0.001 model.n_layer=3</code>.
      </p>

      <H2 n="14.3">The smoke test: observed results</H2>
      {smoke ? (
        <>
          <p>
            A {smoke.config.model.n_layer}-layer character model on the tiny fables corpus. “Smoke test” means: small enough to run anywhere, and
            sufficient to show that every part of the pipeline works.
          </p>
          <RunTiles run={smoke} />
          <Curves run={smoke} />
          <p>After {fmtInt(smoke.summary.steps)} steps, continuing the prompt “{smoke.prompt}” (temperature 0.8, top-k 40):</p>
          <pre className="sample"><span className="prompt">{visible(smoke.prompt)}</span>{visible(lastSample(smoke))}</pre>
          <p className="small muted" style={{ marginTop: 8 }}>
            The corpus is generated from templates, so it is very predictable; a perplexity near {fmt(smoke.summary.final_val_perplexity, 2)} per character is
            what “has learned the templates” looks like. Real text is far less predictable. The next lesson's lab replays the samples from every checkpoint.
          </p>
        </>
      ) : <Callout kind="warning"><p>No exported smoke run found. Run the commands above.</p></Callout>}

      <H2 n="14.4">Reading the two curves: overfitting</H2>
      <p>
        <strong>Training loss</strong> is measured on text the model is being optimised on; <strong>validation loss</strong> on text it never trains
        on. While both fall together the model is learning regularities that transfer. <strong>Overfitting</strong> is the point where they part:
        training loss keeps falling because the model is memorising its training text, and validation loss stops improving or rises.
      </p>
      {over && best && last ? (
        <>
          <p>
            To see it for real, the same model was trained on only the first {over.config.train.train_fraction * 100}% of the training tokens
            (about {compact(over.summary.data.train_tokens * over.config.train.train_fraction)} characters), with dropout and weight decay switched off:
          </p>
          <Curves run={over} />
          <Table
            numeric={[1, 2, 3]}
            head={['', 'Step', 'Train loss', 'Validation loss']}
            rows={[
              ['Best validation loss', fmtInt(best.step), fmt(best.train_loss, 3), fmt(best.val_loss, 3)],
              ['End of training', fmtInt(last.step), fmt(last.train_loss, 3), fmt(last.val_loss, 3)],
            ]}
          />
          <p>
            After step {fmtInt(best.step)} the two curves separate. By the end the model predicts its own training text with loss {fmt(last.train_loss, 2)}{' '}
            (perplexity {fmt(Math.exp(last.train_loss), 2)}) while unseen text has become <em>harder</em> for it: validation loss{' '}
            {fmt(last.val_loss, 2)} against {fmt(best.val_loss, 2)} at its best. The model with the full corpus reached {smoke ? fmt(smoke.summary.final_val_loss, 2) : '…'}.
          </p>
        </>
      ) : <p className="muted">Run <code>python -m tfs.gpt.train --config configs/char_overfit.json</code> and export it to see the overfitting demo here.</p>}
      <p>What to do about it, in rough order of effectiveness:</p>
      <ul>
        <li><strong>More data.</strong> The only cure that also improves the model. Compare the two runs above: same model, 100 times more data.</li>
        <li><strong>Keep the best checkpoint</strong> (early stopping). <code>ckpt_best.pt</code> is rewritten only when validation loss improves, so a run that overfits later still leaves you its best model.</li>
        <li><strong>Regularise</strong>: dropout randomly zeroes activations during training; weight decay shrinks weights. Both make memorising harder.</li>
        <li><strong>A smaller model</strong> has less capacity to memorise, at the cost of less capacity to learn.</li>
      </ul>

      <H2 n="14.5">Checkpoints and resuming</H2>
      <p>A checkpoint must contain everything that changes during training, or resuming will not continue the same run:</p>
      <Code code={SRC.gptTrain} region="checkpoint" title="tfs/gpt/train.py · what is saved" />
      <Code code={SRC.gptTrain} region="resume" title="tfs/gpt/train.py · what --resume restores" />
      <Callout kind="result">
        <p>
          Resuming is exact. The smoke run was repeated with an interruption at step 1000 and then resumed: it finished with the same validation
          loss to every printed digit as the uninterrupted run, and <code>tests/test_checkpoint.py::test_resuming_reproduces_the_uninterrupted_run_exactly</code>{' '}
          checks that the final weights are bit-for-bit identical. That only works because the random-number states are saved too: without them the
          resumed run would draw different batches and different dropout masks.
        </p>
      </Callout>
      <Code code={SRC.gptRuns} region="load_run" title="tfs/gpt/runs.py · reloading for evaluation or generation" />
      <p>
        Note <code>model.eval()</code>: it switches dropout off. Forgetting it makes evaluation noisy and generation worse, with no error message.
        See the official tutorial on{' '}
        <a href="https://pytorch.org/tutorials/beginner/saving_loading_models.html" target="_blank" rel="noreferrer">saving and loading models</a>.
      </p>

      <H2 n="14.6">Scaling up: the TinyStories experiment</H2>
      <p>
        TinyStories (Eldan &amp; Li, 2023) is a corpus of short stories written with the vocabulary of a small child. Its authors' question was how
        small a model can be and still produce coherent English, which makes it the natural next step after a template corpus. The experiment is
        fully configurable in <code>configs/tinystories_small.json</code>:
      </p>
      <Code lang="bash" code={`python scripts/download_tinystories.py --train-mb 20 --val-mb 2     # fetches a slice from the Hugging Face Hub
python -m tfs.gpt.data     --config configs/tinystories_small.json   # trains a BPE tokenizer (2,048 tokens) on the training slice only
python -m tfs.gpt.train    --config configs/tinystories_small.json
python -m tfs.gpt.evaluate --run runs/tinystories_small
python -m tfs.gpt.generate --run runs/tinystories_small --prompt "Once upon a time" --temperature 0.8 --top-k 40

# a longer run on more data: change the budget, not the code
python scripts/download_tinystories.py --train-mb 200
python -m tfs.gpt.train --config configs/tinystories_small.json --set train.token_budget=100000000 model.n_layer=6 model.d_model=192`} />
      {ts ? (
        <>
          <p>Observed for the default configuration on this machine:</p>
          <RunTiles run={ts} />
          <Curves run={ts} />
          <p>Continuing “{ts.prompt}” (temperature 0.8, top-k 40):</p>
          <pre className="sample"><span className="prompt">{visible(ts.prompt)}</span>{visible(lastSample(ts))}</pre>
          <p className="small muted" style={{ marginTop: 8 }}>
            This is a {compact(ts.summary.parameters)}-parameter model after {compact(ts.summary.tokens_processed)} tokens, roughly{' '}
            {fmt(ts.summary.tokens_processed / ts.summary.data.train_tokens, 1)} passes over a {compact(ts.summary.data.train_tokens)}-token slice. The TinyStories
            paper trains on the full corpus (hundreds of millions of tokens) for far longer; expect local fluency here, not story-level coherence.
            The loss was still falling when the budget ran out, so more tokens would help.
          </p>
        </>
      ) : (
        <Callout kind="note">
          <p>No TinyStories run has been exported on this machine yet. The commands above produce one in about half an hour on a laptop CPU.</p>
        </Callout>
      )}

      <H2 n="14.7">Checks that catch most bugs</H2>
      <Table
        head={['Check', 'Expected', 'If it fails, suspect']}
        rows={[
          ['Loss at step 0', <span>≈ <M>{r`\ln V`}</M></span>, 'initialisation scale, missing final layer norm (too high); the model can see its labels (too low)'],
          ['Overfit one batch', 'loss → ~0 within a few hundred steps', 'the model, loss or optimiser wiring; a learning rate of 0; frozen parameters'],
          ['Causality test', 'changing future tokens leaves earlier logits unchanged in eval mode', 'the mask (wrong triangle, wrong axis, applied after the softmax)'],
          ['Validation loss far below training loss', 'should not happen', 'the split leaks, or you are evaluating in train mode vs eval mode inconsistently'],
          ['Loss suddenly becomes NaN', 'never', 'learning rate too high, no clipping, or log of a probability instead of log-softmax of logits'],
          ['Samples at step 0', 'uniform noise', 'if they already look structured, the data pipeline is feeding the answer'],
        ]}
      />
      <p>
        The first three are automated in <code>tests/</code>; run <code>python -m pytest</code>. You will apply all of them by hand in the capstone,
        where a training script has been broken on purpose.
      </p>

      <Exercise title="Interrupt, resume, and fight overfitting">
        <Prompt>
          <ol>
            <li>Run the two commands of step 5 above. Compare the final validation loss with your uninterrupted run. Then delete the two <code>rng</code> entries from the checkpoint logic and repeat: what changes, and what does not?</li>
            <li>In the overfitting config, set <code>model.dropout=0.2</code> and <code>train.weight_decay=0.1</code> (use <code>--set</code> and a new <code>--out</code>). Predict the effect on the final training loss and on the best validation loss before you look.</li>
          </ol>
        </Prompt>
        <Solution>
          <ol>
            <li>
              With the RNG states the losses agree to the last digit. Without them the resumed run draws different batches and dropout masks from step
              1000 on, so the individual numbers differ slightly; the final loss should still land within normal run-to-run noise (a few thousandths
              here). Resuming is then <em>statistically</em> fine and no longer <em>reproducible</em>, a distinction that matters when you are hunting a bug.
            </li>
            <li>
              Regularisation makes the training text harder to memorise, so the final <em>training</em> loss should be higher than before, and the
              gap between the curves should open later and more slowly. The best <em>validation</em> loss should improve somewhat. It cannot approach
              the full-data result: 1% of the corpus simply does not contain the other stories' content. Regularisation limits the damage of too
              little data; it does not replace data.
            </li>
          </ol>
        </Solution>
      </Exercise>
    </>
  );
}
