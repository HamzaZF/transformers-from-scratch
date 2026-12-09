import { Code } from '../components/Code';
import { M, r } from '../components/Tex';
import { Callout, Exercise, H2, Prompt, Solution, Table } from '../components/ui';
import { duration, fmt, fmtInt } from '../lib/format';
import { type RunFile, describeHardware, useRun } from '../lib/runs';
import { TrainingLab } from '../labs/TrainingLab';

const RUNS = ['exp_context_16', 'exp_context_64', 'exp_context_256'] as const;
const LONG = ['exp_context_64_long', 'exp_context_256_long'] as const;

function ResultTable({ runs }: { runs: RunFile[] }) {
  return (
    <Table
      numeric={[1, 2, 3, 4, 5, 6, 7, 8]}
      head={['Run', 'Context T', 'Batch B', 'Parameters', 'Tokens processed', 'Final train loss', 'Final val loss (estimate)', 'Val loss, whole split', 'Training time (tokens/s)']}
      rows={runs.map((run) => [
        <code>{run.name}</code>, run.config.model.block_size, run.config.train.batch_size, fmtInt(run.summary.parameters), fmtInt(run.summary.tokens_processed),
        fmt(run.summary.final_train_loss, 4), <strong>{fmt(run.summary.final_val_loss, 4)}</strong>, run.evaluation ? fmt(run.evaluation.loss_nats_per_token, 4) : '—',
        `${duration(run.summary.train_seconds)} (${fmtInt(run.summary.tokens_per_second)})`,
      ])}
    />
  );
}

export default function L18() {
  const a = useRun(RUNS[0]).data;
  const b = useRun(RUNS[1]).data;
  const c = useRun(RUNS[2]).data;
  const l64 = useRun(LONG[0]).data;
  const l256 = useRun(LONG[1]).data;
  const base = [a, b, c].filter((x): x is RunFile => x !== null);
  const long = [l64, l256].filter((x): x is RunFile => x !== null);
  return (
    <>
      <H2 n="18.1">The question</H2>
      <p>
        Attention lets a model use everything in its context window. A longer window can only give it more information. So, at a{' '}
        <strong>fixed budget of training tokens</strong>, does a longer context give a lower validation loss?
      </p>
      <p>
        This lesson is an experiment for you to run. The point is not the answer; it is the discipline of changing one thing, holding the rest
        fixed, writing your prediction down first, and explaining the result afterwards.
      </p>

      <H2 n="18.2">Design</H2>
      <Table
        head={['', 'Run A', 'Run B', 'Run C']}
        rows={[
          [<strong>Varied: context length <M>T</M></strong>, '16', '64', '256'],
          [<strong>Adjusted to keep tokens per step equal: batch size <M>B</M></strong>, '128', '32', '8'],
          ['Tokens per step, B × T', '2,048', '2,048', '2,048'],
          ['Training-token budget', '2,048,000', '2,048,000', '2,048,000'],
          ['Optimiser steps', '1,000', '1,000', '1,000'],
          ['Data, tokenizer, split', 'tiny fables, characters, same split', 'same', 'same'],
          ['Layers, width, heads, dropout', '2, 64, 4, 0.1', 'same', 'same'],
          ['Learning-rate schedule, weight decay, clipping, seed', 'identical', 'identical', 'identical'],
        ]}
      />
      <p>Things the design cannot hold fixed. Decide before running whether you think they matter:</p>
      <ul>
        <li><strong>Parameters.</strong> The position-embedding table has <M>T</M> rows, so run C has slightly more parameters than run A.</li>
        <li><strong>Independent sequences per step.</strong> Each step sees 2,048 tokens, but they come from 128, 32 or 8 different places in the corpus. Tokens within one window are strongly related to each other.</li>
        <li><strong>What the average loss averages over.</strong> The loss is a mean over positions with 1, 2, …, <M>T</M> tokens of context. A <M>{r`T = 16`}</M> model never has more than 16 characters to go on; a <M>{r`T = 256`}</M> model usually has far more.</li>
        <li><strong>Cost.</strong> The token budget is equal; the compute is not. Attention is quadratic in <M>T</M>.</li>
      </ul>

      <H2 n="18.3">Predict</H2>
      <Callout kind="note" title="Write this down before you run anything">
        <ol>
          <li>Rank the three runs by final validation loss.</li>
          <li>Will any pair differ by more than 0.1 nats per character?</li>
          <li>Which run will take longest in wall-clock time, and by roughly what factor?</li>
          <li>One sentence of reasoning for each.</li>
        </ol>
      </Callout>

      <H2 n="18.4">Run</H2>
      <Code lang="bash" code={`# data from lesson 14 is reused (data/char_smoke)
python -m tfs.gpt.train --config configs/exp_context_16.json
python -m tfs.gpt.train --config configs/exp_context_64.json
python -m tfs.gpt.train --config configs/exp_context_256.json

# evaluate each best checkpoint on the whole validation split
python -m tfs.gpt.evaluate --run runs/exp_context_16
python -m tfs.gpt.evaluate --run runs/exp_context_64
python -m tfs.gpt.evaluate --run runs/exp_context_256

# publish to the training lab and overlay the three curves
python -m tfs.gpt.export_run --run runs/exp_context_16  --title "Experiment: context length 16"
python -m tfs.gpt.export_run --run runs/exp_context_64  --title "Experiment: context length 64"
python -m tfs.gpt.export_run --run runs/exp_context_256 --title "Experiment: context length 256"`} />
      <p>
        Record for each run: parameters, tokens processed, final train and validation loss, full-split validation loss from{' '}
        <code>evaluate</code>, training seconds and tokens per second, and your hardware (all of it is in <code>runs/&lt;name&gt;/summary.json</code>).
      </p>

      <H2 n="18.5">Compare with a recorded run</H2>
      <Exercise title="Results and interpretation">
        <Prompt>
          <p>
            Once you have your own numbers and have written an explanation, open the recorded results from the machine this course was built
            on. Do the rankings agree? If your explanation and the one below differ, design a follow-up run that could tell them apart.
          </p>
        </Prompt>
        <Solution label="Reveal the recorded results and discussion">
          {base.length === 3 ? (
            <>
              <ResultTable runs={base} />
              <p className="small muted">Hardware: {describeHardware(base[0].summary.hardware)}.</p>
              <TrainingLab initial={[...RUNS]} hide={[]} />
              <h3>What the numbers say</h3>
              <ul>
                <li>
                  <strong>Going from 16 to 64 characters of context helps</strong>: validation loss {fmt(base[0].summary.final_val_loss, 3)} → {fmt(base[1].summary.final_val_loss, 3)}. Sixteen characters are
                  about three words; the model cannot know which animal the sentence is about. Sixty-four characters cover most of a sentence.
                </li>
                <li>
                  <strong>Going from 64 to 256 makes it much worse at this budget</strong>: {fmt(base[1].summary.final_val_loss, 3)} → {fmt(base[2].summary.final_val_loss, 3)}. More information per prediction did not
                  help, because the model had not yet learned to use it. The curve of run C is still falling at the end: it is
                  under-trained, not saturated.
                </li>
                <li>
                  <strong>Cost.</strong> Run C processed the same number of tokens at {fmtInt(base[2].summary.tokens_per_second)} tokens/s against {fmtInt(base[1].summary.tokens_per_second)} for run B:
                  the quadratic attention cost of lesson 8, measured. (Run A is also slower per token than run B. A likely cause is per-window
                  overhead: its batch has 128 separate windows to slice and stack at every step.)
                </li>
              </ul>
              <h3>Why longer context can lose at a fixed budget</h3>
              <p>These are hypotheses consistent with the data, not conclusions; each suggests a test.</p>
              <ul>
                <li>
                  <strong>Fewer independent samples per step.</strong> Eight windows per step give a noisier gradient than 32, even though the token
                  count is equal, because the 256 tokens of one window are far from independent. <em>Test:</em> train run C with batch 32 (four
                  times the budget) and compare at equal <em>steps</em>.
                </li>
                <li>
                  <strong>A harder attention problem early on.</strong> At initialisation attention is nearly uniform over up to 256 keys, so the
                  useful signal from the few relevant positions is diluted, and 256 position embeddings each receive a quarter of the updates.{' '}
                  <em> Test:</em> plot loss by position within the window; early positions should learn at the same speed in all runs.
                </li>
                <li>
                  <strong>It simply needs more steps.</strong> <em>Test:</em> the follow-up below.
                </li>
              </ul>
              {long.length === 2 && (
                <>
                  <h3>Follow-up: four times the budget</h3>
                  <p>Runs B and C repeated with 8,192,000 training tokens (4,000 steps), everything else unchanged:</p>
                  <ResultTable runs={long} />
                  <p>
                    At the original budget the long context was behind by {fmt(base[2].summary.final_val_loss - base[1].summary.final_val_loss, 3)} nats. With four times the tokens the
                    difference is {fmt(long[1].summary.final_val_loss - long[0].summary.final_val_loss, 4)} on the fixed evaluation batches
                    {long[0].evaluation && long[1].evaluation && <> and {fmt(long[1].evaluation.loss_nats_per_token - long[0].evaluation.loss_nats_per_token, 4)} on the whole validation split</>}
                    {' '}(negative means the long context is ahead).{' '}
                    {Math.abs(long[1].summary.final_val_loss - long[0].summary.final_val_loss) < 0.01
                      ? <>The gap has closed: the earlier ranking was a statement about the budget, not about context length. It also shows the limit of this corpus: its sentences are short and templated, so 256 characters offer little that 64 do not, and the long-context model needed about {fmt(long[1].summary.train_seconds / long[0].summary.train_seconds, 1)} times the training time to end up level.</>
                      : long[1].summary.final_val_loss < long[0].summary.final_val_loss
                        ? <>With enough training the long-context model overtakes the short one: the earlier ranking was a statement about the budget, not about context length.</>
                        : <>The long-context model is still behind, by less than before. On this corpus, whose sentences are short and templated, there may be little that 256 characters offer over 64.</>}
                    {' '}A comparison of architectures is only meaningful together with the budget it was made at.
                  </p>
                </>
              )}
              <p>
                <strong>The general point.</strong> “Bigger is better” claims about context, width or depth always carry a hidden clause: <em>given
                enough data and steps to use it</em>. A controlled experiment makes the clause visible.
              </p>
            </>
          ) : (
            <p>No recorded experiment runs were found in <code>web/public/runs/</code>. Run the commands above; your exported runs will appear here.</p>
          )}
        </Solution>
      </Exercise>

      <H2 n="18.6">Variations worth running</H2>
      <Code lang="bash" code={`# width instead of context, same token budget
python -m tfs.gpt.train --config configs/exp_context_64.json --set name=exp_width_32  model.d_model=32
python -m tfs.gpt.train --config configs/exp_context_64.json --set name=exp_width_128 model.d_model=128

# the same question on subword tokens
python -m tfs.gpt.train --config configs/bpe_fables.json --set name=bpe_ctx_16 model.block_size=16 train.batch_size=128

# repeat any run with another seed to see how large run-to-run noise is
python -m tfs.gpt.train --config configs/exp_context_64.json --set name=exp_context_64_seed1 train.seed=1`} />
      <p>
        The last one matters most. A difference between two runs means something only if it is larger than the difference between two seeds
        of the same run.
      </p>
    </>
  );
}
