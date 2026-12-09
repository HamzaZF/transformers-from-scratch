import type { ReactNode } from 'react';
import { Code } from '../components/Code';
import { M, MB, r } from '../components/Tex';
import { Callout, Exercise, H2, Prompt, Shapes, Solution, Table, Where } from '../components/ui';
import { fmt, fmtInt } from '../lib/format';
import { type RunFile, useRun } from '../lib/runs';
import { SRC } from '../lib/sources';
import { BpeDemo, encodeBpe, trainBpe } from '../labs/BpeDemo';

const DEMO_TEXT = 'the fox and the ox and the box of the fox';
const EX_TEXT = 'low lower lowest slow slower';

function dataRow(run: RunFile | null, label: string): ReactNode[] | null {
  if (!run) return null;
  const d = run.summary.data;
  return [label, d.tokenizer, fmtInt(d.vocab_size), `${fmtInt(d.train_documents)} / ${fmtInt(d.val_documents)}`, fmtInt(d.train_tokens), fmtInt(d.val_tokens), fmt(d.chars_per_token, 2)];
}

export default function L11() {
  const smoke = useRun('char_smoke').data;
  const bpe = useRun('bpe_fables').data;
  const ts = useRun('tinystories_small').data;
  const rows = [dataRow(smoke, 'Tiny fables, characters'), dataRow(bpe, 'Tiny fables, BPE-512'), dataRow(ts, 'TinyStories slice, BPE-2048')].filter((x): x is ReactNode[] => x !== null);
  const window = 'A clever fox';
  const T = 8;
  const x = [...window].slice(0, T);
  const y = [...window].slice(1, T + 1);
  const ex = trainBpe(EX_TEXT, 3);
  const exIds = encodeBpe('lowest', ex.merges);
  const show = (s: string) => s.replace(/ /g, '␣');
  return (
    <>
      <H2 n="11.1">Intuition</H2>
      <p>
        A language model learns from one thing only: a long sequence of token ids. Everything in this lesson is about producing that
        sequence carefully, because mistakes here are silent. A leaky validation split or a tokenizer fitted on the wrong text does not raise
        an error; it gives you numbers that look better than they are.
      </p>
      <p>The pipeline has four steps, and their order matters:</p>
      <ol>
        <li><strong>Split</strong> the documents into training and validation sets.</li>
        <li><strong>Fit the tokenizer</strong> on the training set only.</li>
        <li><strong>Encode</strong> both sets with that tokenizer.</li>
        <li><strong>Sample windows</strong> of consecutive tokens; the label of each window is the same window shifted by one.</li>
      </ol>

      <H2 n="11.2">Splitting</H2>
      <p>
        The validation set exists to answer one question: how well does the model predict text it has never seen? That only works if the
        validation text really is unseen. Two rules follow.
      </p>
      <ul>
        <li>
          <strong>Split by document, not by character offset.</strong> If a story is cut in half and the halves land in different sets, the model
          has seen the story's characters, names and style during training, and validation loss is flattered.
        </li>
        <li>
          <strong>Split first, with a fixed seed.</strong> Everything learned from data, including the tokenizer's vocabulary, must come from the
          training side. A fixed seed makes the split reproducible, so two experiments are compared on the same validation text.
        </li>
      </ul>
      <Code code={SRC.gptData} region="split" title="tfs/gpt/data.py" />

      <H2 n="11.3">Tokenizer 1: characters</H2>
      <p>
        The simplest tokenizer: every distinct character of the training text is a token. The vocabulary is tiny (49 for the fables, including
        one <code>&lt;unk&gt;</code> id for characters that never appeared in training), sequences are long, and the model has to learn spelling
        before it can learn words. That makes it a good first model: fast, and easy to read the output of.
      </p>
      <Code code={SRC.gptTokenizers} region="char_tokenizer" title="tfs/gpt/tokenizers.py" />

      <H2 n="11.4">Tokenizer 2: byte-pair encoding</H2>
      <p>
        Subword tokenizers sit between characters and words. <strong>Byte-pair encoding</strong> (BPE) builds its vocabulary by a simple greedy
        procedure:
      </p>
      <ol>
        <li>Start with the 256 possible byte values as the vocabulary. Any text can already be encoded, just not compactly.</li>
        <li>Count every pair of adjacent tokens in the training text.</li>
        <li>Create a new token for the most frequent pair and replace every occurrence of that pair by it.</li>
        <li>Repeat from step 2 until the vocabulary has the size you asked for.</li>
      </ol>
      <p>
        Frequent words become single tokens, rare words are spelled out of pieces, and nothing is ever out of vocabulary. This is the tokenizer
        family the 2017 paper used (about 37,000 shared tokens), and GPT-2 uses a byte-level variant with 50,257 tokens. Try it:
      </p>
      <BpeDemo initialText={DEMO_TEXT} />
      <Code code={SRC.gptTokenizers} region="bpe_train" title="tfs/gpt/tokenizers.py · training" />
      <Code code={SRC.gptTokenizers} region="bpe_encode" title="tfs/gpt/tokenizers.py · encoding and decoding" />
      <Callout kind="warning" title="The tokenizer is fitted on the training split only">
        <p>
          <code>prepare()</code> passes only <code>train_text</code> to the tokenizer's <code>train</code> method. The merges are part of the model: if
          they were chosen by looking at validation text, the validation loss would no longer measure performance on unseen text.{' '}
          <code>tests/test_tokenizers.py::test_tokenizer_is_fitted_on_the_training_split_only</code> plants a string that occurs only in
          validation documents and checks that no token was learned from it.
        </p>
      </Callout>
      <Code code={SRC.gptData} region="fit_tokenizer" title="tfs/gpt/data.py · inside prepare()" />

      <H2 n="11.5">Shifted labels: next-token prediction</H2>
      <p>A language model factorises the probability of a text into a product of next-token predictions (the chain rule of probability):</p>
      <MB>{r`p(x_1, x_2, \dots, x_n) = \prod_{t=1}^{n} p(x_t \mid x_1, \dots, x_{t-1})`}</MB>
      <p>
        So the training signal is free: take any window of <M>{r`T + 1`}</M> consecutive tokens; the first <M>T</M> are the input and the last <M>T</M>{' '}
        are the labels.
      </p>
      <MB>{r`x = \text{data}[i : i + T], \qquad y = \text{data}[i + 1 : i + T + 1], \qquad y_t = x_{t+1}`}</MB>
      <Where>
        <li><M>{r`\text{data}`}</M>: the whole training split as one long array of token ids.</li>
        <li><M>i</M>: a random start offset; <M>T</M>: the context length (<code>block_size</code>).</li>
        <li><M>{r`x_t`}</M>: what the model reads at position <M>t</M>; <M>{r`y_t`}</M>: what it must output there, the token that comes next in the text.</li>
      </Where>
      <p><strong>Worked example</strong> with characters and <M>{r`T = ${T}`}</M>, on the text “{window}”:</p>
      <Table
        head={['position t', ...x.map((_, i) => String(i))]}
        rows={[
          [<strong>x (input)</strong>, ...x.map((c) => <code>{show(c)}</code>)],
          [<strong>y (label)</strong>, ...y.map((c) => <code>{show(c)}</code>)],
          [<span className="small">context the model may use</span>, ...x.map((_, i) => <span className="mono small">{show(x.slice(0, i + 1).join(''))}</span>)],
        ]}
      />
      <p>
        One window is <M>T</M> training examples at once, with contexts of length 1, 2, …, <M>T</M>. The causal mask is what makes this legitimate:
        at position <M>t</M> the model cannot see <M>{r`x_{t+1}`}</M>, which is its own label. Compare lesson 7: there the label stream was a second
        sentence, here it is the same text, one step ahead.
      </p>
      <Code code={SRC.gptData} region="get_batch" title="tfs/gpt/data.py" />
      <Shapes rows={[
        [<code>data</code>, '(N,)', 'uint16 token ids of the whole split, memory-mapped from train.bin'],
        [<code>x</code>, '(B, T)', 'B random windows'],
        [<code>y</code>, '(B, T)', 'the same windows, one token later'],
      ]} />
      <Callout kind="note" title="Windows, not epochs">
        <p>
          Batches are drawn from random offsets rather than by sweeping the data in order, so there are no epoch boundaries. Progress is
          measured in <strong>tokens processed</strong>: steps × batch size × context length. Dividing by the size of the training split tells you
          how many times, on average, each token has been seen.
        </p>
      </Callout>

      <H2 n="11.6">Run it</H2>
      <Code lang="bash" code={`python scripts/make_tiny_corpus.py                           # writes data/tiny_fables.txt (2,000 generated fables)
python -m tfs.gpt.data --config configs/char_smoke.json      # split, fit char tokenizer on train, encode
python -m tfs.gpt.data --config configs/bpe_fables.json      # the same corpus with a BPE-512 tokenizer

python scripts/download_tinystories.py                       # optional: 20 MB of TinyStories train, 2 MB of validation
python -m tfs.gpt.data --config configs/tinystories_small.json`} />
      <p>
        Each command writes <code>train.bin</code>, <code>val.bin</code>, <code>tokenizer.json</code> and a <code>meta.json</code> that records the vocabulary size,
        token counts and the line <code>"tokenizer_fitted_on": "train split only"</code>.
      </p>
      {rows.length > 0 && (
        <>
          <p>Measured on this machine for the datasets used in the course:</p>
          <Table numeric={[2, 3, 4, 5, 6]} head={['Dataset', 'Tokenizer', 'Vocabulary', 'Documents train / val', 'Train tokens', 'Val tokens', 'Chars per token']} rows={rows} />
          <p className="small muted">
            The tiny fables are generated by a template grammar (deterministic, no download). TinyStories comes with its own train/validation
            split, which the pipeline keeps; only a slice of it is downloaded.
          </p>
        </>
      )}

      <Exercise title="BPE by hand, and a leak to find">
        <Prompt>
          <ol>
            <li>
              Run three BPE merges by hand on the training text <code>{EX_TEXT}</code>. Words keep their leading space; ties go to the pair whose
              first token has the higher id (then the second). Then encode the new word <code>lowest</code>.
            </li>
            <li>A colleague builds the character vocabulary from <code>set(train_text + val_text)</code> “so there are no unknowns”. What exactly is wrong, and how large is the effect likely to be for characters versus BPE?</li>
            <li>With context <M>{r`T = 64`}</M> and batch 32, how many next-token predictions does one training step contain?</li>
          </ol>
        </Prompt>
        <Solution>
          <ol>
            <li>
              The merges (computed by the same code as the demo above):{' '}
              {ex.merges.map((m, i) => <span key={i}>{i > 0 && ', then '}“{show(ex.vocab.get(m.pair[0])!)}” + “{show(ex.vocab.get(m.pair[1])!)}” → “{show(ex.vocab.get(m.id)!)}” ({m.count}×)</span>)}.
              {' '}Encoding <code>lowest</code> then gives the pieces {exIds.map((id) => `“${show(ex.vocab.get(id)!)}”`).join(' + ')}: the frequent stem is one token,
              the rare ending is spelled out.
            </li>
            <li>
              Information flows from validation data into the model's vocabulary. For characters the effect is usually tiny (a handful of rare
              symbols get their own id instead of <code>&lt;unk&gt;</code>), but it is still a leak, and the habit is dangerous: with BPE the merges
              themselves would be tuned to validation text, making it look more compressible than genuinely new text. The honest setup reports
              how many validation tokens were unknown (see <code>val_unknown_tokens</code> in <code>meta.json</code>).
            </li>
            <li><M>{r`32 \times 64 = 2048`}</M>. Every position of every window is a prediction with its own label.</li>
          </ol>
        </Solution>
      </Exercise>
    </>
  );
}
