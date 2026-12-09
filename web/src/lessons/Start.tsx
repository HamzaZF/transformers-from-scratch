import { Code } from '../components/Code';
import { Callout, H2, Table } from '../components/ui';
import { LESSONS } from './index';

export default function Start() {
  const link = (id: string) => {
    const l = LESSONS.find((x) => x.id === id);
    return l ? <a href={`#/${id}`}>{l.n ? `${l.n}. ` : ''}{l.title}</a> : id;
  };
  return (
    <>
      <H2>What this course is</H2>
      <p>
        A path from “I know Python and some linear algebra” to “I can derive the Transformer's equations, implement its parts, debug its
        training, and pretrain a small GPT-style model from random initialisation”. It has two halves and a capstone:
      </p>
      <ul>
        <li><strong>Part 1</strong> rebuilds the 2017 Transformer of <em>Attention Is All You Need</em> faithfully, section by section, ending with a working encoder–decoder that translates.</li>
        <li><strong>Part 2</strong> turns its decoder into a language model, then prepares data, trains, evaluates, checkpoints and samples from it.</li>
        <li><strong>The capstone</strong> has you do the essential parts alone: write causal attention from a blank file, explain every shape, find four planted bugs in a training run, and train a configuration of your own.</li>
      </ul>
      <p>Every concept is taught the same way, so you always know where to look:</p>
      <Table
        head={['Section', 'What it gives you']}
        rows={[
          ['Intuition', 'what the thing is for, in plain language'],
          ['The equation', 'the formula, followed by a list defining every symbol in it'],
          ['Tensor shapes', 'a table of every tensor involved and what each axis means'],
          ['Worked example', 'the computation carried out on small numbers you can check by hand'],
          ['PyTorch', 'the implementation, shown directly from the tested source files in this repository'],
          ['Exercise', 'a problem with a solution you reveal when ready'],
        ]}
      />

      <H2>The interactive pieces</H2>
      <Table
        head={['Where', 'What', 'What is real about it']}
        rows={[
          [link('attention-lab'), 'four tokens, d_model = 8, two heads: pick a query and head, edit inputs, toggle the causal mask', 'every tensor is recomputed in your browser and checked against a fixture exported from PyTorch (tolerance 1e-9)'],
          [link('multi-head'), '3D: splitting attention heads and recombining them', 'the same live computation as the lab'],
          [link('layers'), '3D: activations traced through a decoder block', 'activations of the trained toy translator'],
          [link('translation-trace'), '3D: the full encoder–decoder data flow for one translation', 'every sheet is a tensor exported from the trained model'],
          [link('gpt-architecture'), '3D: the 2017 decoder layer against the GPT block', 'activations of both trained models'],
          [link('training-lab'), 'train and validation curves; samples replayed from saved checkpoints', 'metrics and checkpoints of runs executed on this machine'],
          [link('generation'), 'temperature, top-k and top-p on a next-token distribution', "the trained model's actual logits"],
        ]}
      />
      <Callout kind="note" title="Using the 3D scenes">
        <p>
          Drag to orbit, scroll to zoom, hover a bar to read its value. Click a scene (or tab to it), then: <kbd>Space</kbd> play or pause,{' '}
          <kbd>→</kbd> and <kbd>←</kbd> step, <kbd>R</kbd> reset, <kbd>Home</kbd> and <kbd>End</kbd> jump. Each scene has a panel that shows the current
          tensor as a matrix with exact values; hovering a matrix cell highlights its bar and vice versa. The <strong>2D</strong> button
          switches to a flat rendering of the same data, which is also what you get automatically if WebGL is unavailable.
        </p>
      </Callout>

      <H2>Running things</H2>
      <p>The website and the Python project live in one folder. From its root:</p>
      <Code lang="bash" code={`# the course website
cd web && npm install && npm run dev        # then open http://localhost:5173

# the Python project (PyTorch + NumPy; pytest for the tests)
pip install -r requirements.txt
python -m pytest                            # everything the lessons claim, as tests

# regenerate every fixture and training run the site displays
python scripts/reproduce.py                 # add --tinystories for the TinyStories experiment`} />
      <p>
        Lessons list the specific commands where they are needed. Code shown on these pages is read from the source files at build time
        (the file name is in each block's header), so what you read is what the tests run.
      </p>

      <H2>The path</H2>
      <Table
        head={['Lesson', 'You will be able to']}
        rows={[
          [link('tokens-embeddings'), 'turn text into the matrix a Transformer consumes, and explain weight sharing'],
          [link('positional-encoding'), 'compute the sinusoidal encoding and show why offsets are linear maps'],
          [link('attention'), 'derive scaled dot-product attention, including the 1/√d_k and the softmax axis'],
          [link('attention-lab'), 'predict and verify every intermediate tensor of a small example'],
          [link('multi-head'), 'explain the reshape that implements heads, with every shape'],
          [link('layers'), 'assemble encoder and decoder layers with residuals, post-norm and feed-forward networks'],
          [link('translation-trace'), 'build padding and causal masks and follow one translation through the model'],
          [link('training-2017'), "state the paper's objective, schedule and complexity argument"],
          [link('seq2seq-exercise'), 'train the encoder–decoder end to end and run an ablation'],
          [link('gpt-architecture'), 'list exactly what changes from the translation model to a GPT'],
          [link('data'), 'split data, fit a tokenizer on the training split only, and build shifted labels'],
          [link('loss'), 'compute cross-entropy from raw logits, its gradient, and perplexity'],
          [link('optimization'), 'write AdamW, a warm-up/cosine schedule and gradient clipping'],
          [link('training'), 'run, interrupt and resume training; recognise overfitting'],
          [link('training-lab'), 'read real training curves and relate loss to sample quality'],
          [link('generation'), 'decode with greedy, temperature, top-k and top-p'],
          [link('big-picture'), 'place base-model pretraining and instruction tuning in the larger pipeline'],
          [link('experiment'), 'design and interpret a controlled experiment at a fixed token budget'],
          [link('capstone'), 'do all of it without the lessons'],
        ]}
      />
    </>
  );
}
