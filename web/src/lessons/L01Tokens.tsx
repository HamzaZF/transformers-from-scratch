import { Code } from '../components/Code';
import { Matrix } from '../components/Matrix';
import { M, MB, r } from '../components/Tex';
import { Callout, Exercise, H2, PaperRef, Prompt, Shapes, Solution, Where } from '../components/ui';
import { fmt } from '../lib/format';
import { SRC } from '../lib/sources';
import { TRANSLATION_TRACE_URL, type TranslationTrace, useJson } from '../lib/trace';

// A hand-sized embedding table for the worked example: 5 tokens, d_model = 4.
const VOCAB = ['<pad>', '<bos>', '<eos>', 'ich', 'tee'];
const E = [
  [0.0, 0.0, 0.0, 0.0],
  [0.3, -0.1, 0.2, 0.4],
  [-0.2, 0.5, 0.1, -0.3],
  [0.5, 0.1, -0.4, 0.2],
  [-0.1, 0.6, 0.3, -0.2],
];
const IDS = [3, 4, 2];

export default function L01() {
  const { data } = useJson<TranslationTrace>(TRANSLATION_TRACE_URL);
  const d = 4;
  const scale = Math.sqrt(d);
  const X = IDS.map((id) => E[id].map((v) => v * scale));
  return (
    <>
      <H2 n="1.1">Intuition</H2>
      <p>
        A neural network multiplies and adds numbers; it cannot read letters. So text goes through two conversions before the
        first layer. <strong>Tokenisation</strong> cuts the text into pieces from a fixed list (the <em>vocabulary</em>) and replaces
        each piece by its index in that list. <strong>Embedding</strong> replaces each index by a vector of <M>{r`\dm`}</M> real numbers
        that the model is free to learn. After these two steps a sentence is a matrix: one row per token.
      </p>
      <p>
        The embedding is nothing more than a lookup table. If the vocabulary has <M>V</M> entries, the table is a matrix
        {' '}<M>{r`E \in \R^{V \times \dm}`}</M>, and “embedding token 17” means “copy row 17 of <M>E</M>”. Training nudges the rows so that
        tokens used in similar ways end up with similar vectors.
      </p>

      <H2 n="1.2">The equation</H2>
      <MB>{r`x_t \;=\; \sqrt{\dm}\;\, E[\,\text{id}_t\,], \qquad t = 0, \dots, T-1`}</MB>
      <Where>
        <li><M>T</M>: number of tokens in the sequence.</li>
        <li><M>{r`\text{id}_t \in \{0, \dots, V-1\}`}</M>: the vocabulary index of token <M>t</M>.</li>
        <li><M>{r`E \in \R^{V \times \dm}`}</M>: the embedding matrix, a learned parameter; <M>{r`E[i]`}</M> is its row <M>i</M>.</li>
        <li><M>{r`\dm`}</M>: the width of the model, 512 in the paper's base model.</li>
        <li><M>{r`x_t \in \R^{\dm}`}</M>: the vector that enters the network for token <M>t</M> (before the positional encoding of the next lesson).</li>
      </Where>
      <Callout kind="paper">
        <p>
          <PaperRef s="3.4" />: “we use learned embeddings to convert the input tokens and output tokens to vectors of dimension <M>{r`\dm`}</M>
          … we share the same weight matrix between the two embedding layers and the pre-softmax linear transformation … In the
          embedding layers, we multiply those weights by <M>{r`\sqrt{\dm}`}</M>.” The paper's vocabulary (<PaperRef s="5.1" short />) is about
          37,000 byte-pair-encoded subwords shared by English and German.
        </p>
      </Callout>
      <p>
        <strong>Why the factor <M>{r`\sqrt{\dm}`}</M>?</strong> The paper states it without a reason. The usual reading: the same matrix is also
        the output layer, where each logit is a dot product of two <M>{r`\dm`}</M>-dimensional vectors, so it is initialised with small entries
        (variance about <M>{r`1/\dm`}</M>). The positional encodings that are added next have entries between −1 and 1. Without the
        scaling, position would drown out token identity; multiplying by <M>{r`\sqrt{\dm}`}</M> brings the embedding entries to variance
        about 1, the same scale as the positions. This course's implementation initialises <M>E</M> with variance <M>{r`1/\dm`}</M> for exactly
        that reason, and labels it as a choice the paper does not specify.
      </p>

      <H2 n="1.3">Tensor shapes</H2>
      <Shapes rows={[
        [<code>ids</code>, '(B, T)', 'integer token ids; B sentences, padded to a common length T'],
        [<M>E</M>, '(V, d_model)', 'embedding matrix, shared by encoder input, decoder input and output layer'],
        [<code>embed(ids)</code>, '(B, T, d_model)', 'one row of E per token'],
        [<M>x</M>, '(B, T, d_model)', 'the same, multiplied by √d_model'],
      ]} />

      <H2 n="1.4">Worked example</H2>
      <p>
        A vocabulary of <M>{r`V = 5`}</M> tokens, <M>{r`\dm = 4`}</M>, so <M>{r`\sqrt{\dm} = 2`}</M>. The sentence “ich tee” followed by the end marker
        is the id sequence <code>[{IDS.join(', ')}]</code>.
      </p>
      <div className="stage-body" style={{ margin: '12px 0 16px' }}>
        <Matrix values={E} rowLabels={VOCAB.map((t, i) => `${i} ${t}`)} name="E" shape="(V, d_model) = (5, 4)" digits={1} />
        <Matrix values={X} rowLabels={IDS.map((i) => VOCAB[i])} name="x = 2 · E[ids]" shape="(T, d_model) = (3, 4)" digits={1} />
      </div>
      <p>
        Row 0 of <M>x</M> is row 3 of <M>E</M> times 2: <M>{r`2 \cdot [${E[3].map((v) => fmt(v, 1)).join(',\\ ')}] = [${X[0].map((v) => fmt(v, 1)).join(',\\ ')}]`}</M>.
        Nothing is computed from the characters of “ich”; the id is only an address.
      </p>
      {data && (
        <>
          <p>
            The same step in the trained toy translator you will meet in lesson 9 (<M>{r`\dm = ${data.config.d_model}`}</M>,
            {' '}<M>{r`V = ${data.config.vocab_size}`}</M>). These are its real embedding rows for a German sentence, already multiplied by
            {' '}<M>{r`\sqrt{${data.config.d_model}} = ${fmt(Math.sqrt(data.config.d_model), 0)}`}</M>:
          </p>
          <Matrix values={data.example.encoder.tok_emb} rowLabels={data.example.src_tokens} size="tiny" name="√d_model · E[src]" shape={`(S, d_model) = (${data.example.src_tokens.length}, ${data.config.d_model})`} />
        </>
      )}

      <H2 n="1.5">The same matrix at the output</H2>
      <p>
        At the other end of the model, the decoder produces one vector <M>{r`h_t \in \R^{\dm}`}</M> per position, and the model must score every
        vocabulary entry as a candidate next token. The paper reuses <M>E</M>:
      </p>
      <MB>{r`\text{logits}_t = h_t\, E^{\top} \in \R^{V}, \qquad \text{logits}_t[i] = h_t \cdot E[i]`}</MB>
      <p>
        The score of token <M>i</M> is the dot product of the hidden state with that token's embedding. One matrix therefore plays three roles:
        source embedding, target embedding, output projection. That is only possible because source and target share one vocabulary.
      </p>

      <H2 n="1.6">PyTorch</H2>
      <Code code={SRC.paperModel} region="embed" title="tfs/paper/model.py · Transformer.embed_tokens" />
      <Code code={SRC.paperModel} region="project" title="tfs/paper/model.py · Transformer.project" />
      <p>
        <code>self.embed</code> is a single <code>nn.Embedding(vocab_size, d_model)</code>;{' '}
        <code>F.linear(h, W)</code> computes <M>{r`h\,W^{\top}`}</M>, which is the tied output layer. See the official docs for{' '}
        <a href="https://pytorch.org/docs/stable/generated/torch.nn.Embedding.html" target="_blank" rel="noreferrer">nn.Embedding</a>.
      </p>

      <Exercise title="Count and trace">
        <Prompt>
          <ol>
            <li>The paper's base model has <M>{r`V \approx 37{,}000`}</M> and <M>{r`\dm = 512`}</M>. How many parameters are in <M>E</M>? How many does three-way sharing save compared with three separate matrices?</li>
            <li>A batch holds 32 sentences padded to 20 tokens. Give the shape of <code>ids</code>, of the embedded batch, and of the logits.</li>
            <li>Using the table <M>E</M> above, compute <M>x</M> for the sequence <code>[1, 4]</code> (“&lt;bos&gt; tee”).</li>
          </ol>
        </Prompt>
        <Solution>
          <ol>
            <li><M>{r`37{,}000 \times 512 = 18{,}944{,}000`}</M> parameters. Three separate matrices would need <M>{r`3 \times 18.9\text{M} = 56.8\text{M}`}</M>; sharing saves <M>{r`37.9\text{M}`}</M>, more than half of the base model's 65M.</li>
            <li><code>ids</code>: <code>(32, 20)</code>. Embedded: <code>(32, 20, 512)</code>. Logits: <code>(32, 20, 37000)</code>, one score per vocabulary entry at every position.</li>
            <li><M>{r`x_0 = 2 \cdot E[1] = [${E[1].map((v) => fmt(2 * v, 1)).join(',\\ ')}]`}</M> and <M>{r`x_1 = 2 \cdot E[4] = [${E[4].map((v) => fmt(2 * v, 1)).join(',\\ ')}]`}</M>.</li>
          </ol>
        </Solution>
      </Exercise>
    </>
  );
}
