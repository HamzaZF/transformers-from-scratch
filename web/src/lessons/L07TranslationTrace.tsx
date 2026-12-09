import { Code } from '../components/Code';
import { Matrix } from '../components/Matrix';
import { M, MB, r } from '../components/Tex';
import { Callout, Exercise, H2, PaperRef, Prompt, Shapes, Solution, Table, Where } from '../components/ui';
import { fmt } from '../lib/format';
import { SRC } from '../lib/sources';
import { TRANSLATION_TRACE_URL, type TranslationTrace, meanOverHeads, useJson } from '../lib/trace';
import { EncDecScene } from '../scenes/EncDecScene';

const tok = (t: string) => <code>{t}</code>;

export default function L07() {
  const { data: tr, error } = useJson<TranslationTrace>(TRANSLATION_TRACE_URL);
  if (error) {
    return (
      <Callout kind="warning" title="Trace not found">
        <p>Could not load the translation trace ({error}). Create it with <code>python -m tfs.paper.train</code> and then <code>python -m tfs.paper.trace</code>.</p>
      </Callout>
    );
  }
  if (!tr) return <p className="muted">Loading the trace…</p>;
  const ex = tr.example;
  const b = tr.batch;
  const S = b.src[0].length;
  const T = b.tgt_in[0].length;
  const lastCross = meanOverHeads(ex.decoder.layers[ex.decoder.layers.length - 1].cross_w);
  return (
    <>
      <H2 n="7.1">The running example</H2>
      <p>
        One sentence pair from the toy translation task of lesson 9 (the trained model has never seen it), batched with a shorter pair so that
        padding appears:
      </p>
      <Table
        head={['', 'Sentence 1', 'Sentence 2']}
        rows={[
          ['Source (German)', b.pairs[0][0], b.pairs[1][0]],
          ['Target (English)', b.pairs[0][1], b.pairs[1][1]],
        ]}
      />
      <p>
        German puts the participle at the end and swaps subject and verb after an adverb, so the word order differs:
        {' '}<em>jetzt hat er suppe gegessen</em> is literally “now has he soup eaten”. The model has to reorder, not just substitute.
      </p>

      <H2 n="7.2">Three token streams and the shift</H2>
      <p>From each pair the data pipeline builds three id sequences (shown here as tokens):</p>
      <Table
        head={['Tensor', 'Shape', 'Sentence 1', 'Sentence 2', 'Role']}
        rows={[
          [<code>src</code>, `(B, S) = (2, ${S})`, <span className="mono small">{b.src[0].join(' ')}</span>, <span className="mono small">{b.src[1].join(' ')}</span>, 'read by the encoder'],
          [<code>tgt_in</code>, `(B, T) = (2, ${T})`, <span className="mono small">{b.tgt_in[0].join(' ')}</span>, <span className="mono small">{b.tgt_in[1].join(' ')}</span>, 'read by the decoder'],
          [<code>labels</code>, `(B, T) = (2, ${T})`, <span className="mono small">{b.labels[0].join(' ')}</span>, <span className="mono small">{b.labels[1].join(' ')}</span>, 'what the decoder must output'],
        ]}
      />
      <p>
        <code>tgt_in</code> is the target <strong>shifted right</strong> by one position: it starts with {tok('<bos>')} and drops the final token.{' '}
        <code>labels</code> is the target followed by {tok('<eos>')}. Line them up and position <M>t</M> of the decoder reads{' '}
        <code>tgt_in[t]</code> and must predict <code>labels[t]</code>, which is the <em>next</em> target word. In sentence 1, reading{' '}
        {tok(ex.tgt_in_tokens[2])} at position 2, the correct output is {tok(ex.label_tokens[2])}.
      </p>
      <Callout kind="paper">
        <p>
          <PaperRef s="3.1" />: the output embeddings are “offset by one position”, which together with the mask “ensures that the predictions
          for position <M>i</M> can depend only on the known outputs at positions less than <M>i</M>.”
        </p>
      </Callout>
      <Code code={SRC.toy} region="collate" title="tfs/paper/toy_translation.py" />

      <H2 n="7.3">The three uses of attention</H2>
      <Table
        head={['', 'Queries from', 'Keys and values from', 'Mask', 'Weights shape']}
        rows={[
          [<strong>Encoder self-attention</strong>, 'source positions', 'the same source positions', 'padding only', '(B, h, S, S)'],
          [<strong>Decoder masked self-attention</strong>, 'target positions', 'the same target positions', 'causal and padding', '(B, h, T, T)'],
          [<strong>Encoder–decoder (cross) attention</strong>, 'target positions', 'encoder output (“memory”)', 'source padding', '(B, h, T, S)'],
        ]}
      />
      <p>
        All three are the same <code>MultiHeadAttention</code> module from lesson 5. Only the arguments change: which tensor supplies the
        queries, which supplies the keys and values, and which mask is passed (<PaperRef s="3.2.3" />).
      </p>

      <H2 n="7.4">The padding mask</H2>
      <p>
        Sentences in a batch are padded to a common length with {tok('<pad>')}. Padding is not text; no query should read from it.
      </p>
      <MB>{r`\text{pad\_mask}[b, j] = \big(\text{ids}[b, j] \neq \texttt{<pad>}\big)`}</MB>
      <p>
        It is stored with shape <code>(B, 1, 1, S)</code> so that it broadcasts over heads and over queries: it removes whole <em>key columns</em>.
        For the batch above:
      </p>
      <Matrix values={b.src_mask} digits={0} scale="weights" rowLabels={['sentence 1', 'sentence 2']} colLabels={b.src[0].map((_, j) => `key ${j}`)} name="source padding mask (1 = may be attended)" shape={`(B, S) = (2, ${S})`} />

      <H2 n="7.5">The causal mask</H2>
      <p>
        During training the decoder receives the <em>whole</em> shifted target at once. To stop position <M>t</M> from simply reading the answer at
        position <M>{r`t+1`}</M>, self-attention in the decoder may only look left:
      </p>
      <MB>{r`\text{causal}[i, j] = (j \le i), \qquad \text{decoder mask} = \text{causal} \;\wedge\; \text{pad\_mask}`}</MB>
      <Where>
        <li><M>i</M>: the query (row), <M>j</M>: the key (column). <M>{r`\wedge`}</M> is logical “and”.</li>
        <li>Masked scores are set to <M>{r`-\infty`}</M> before the softmax, so their weights are exactly 0.</li>
      </Where>
      <div className="stage-body" style={{ margin: '12px 0' }}>
        <Matrix values={ex.causal_mask} digits={0} scale="weights" rowLabels={ex.tgt_in_tokens} colLabels={ex.tgt_in_tokens} name="causal mask" shape={`(T, T) = (${T}, ${T})`} />
        <Matrix values={b.tgt_mask[1]} digits={0} scale="weights" rowLabels={b.tgt_in[1]} colLabels={b.tgt_in[1]} name="decoder mask, sentence 2 (causal ∧ padding)" shape={`(T, T) = (${T}, ${T})`} />
      </div>
      <p>
        In the second matrix the last two columns are zero everywhere: those keys are padding. (The rows of padded <em>queries</em> still attend
        somewhere; their outputs are ignored because the loss skips padded labels.)
      </p>
      <Code code={SRC.masks} region="masks" title="tfs/masks.py" />

      <H2 n="7.6">The whole data flow in 3D</H2>
      <p>
        Step through one forward pass on sentence 1. The left tower is the encoder, the right tower the decoder; time flows upward and each
        row of bars is one token's vector. Blue arcs are attention weights. Every number comes from the trained model
        ({tr.config.n_layers} layers, <M>{r`\dm = ${tr.config.d_model}`}</M>, {tr.config.n_heads} heads; the paper's base model has 6 layers but the flow is identical).
      </p>
      <EncDecScene trace={tr} />

      <H2 n="7.7">Reading the cross-attention</H2>
      <p>
        The cross-attention weights of the last decoder layer, averaged over heads. Row <M>t</M> is the decoder position that has read{' '}
        <code>tgt_in[t]</code> and is about to predict <code>labels[t]</code>; the columns are source tokens.
      </p>
      <Matrix values={lastCross} scale="weights" rowLabels={ex.tgt_in_tokens.map((t, i) => `${t} → ${ex.label_tokens[i]}`)} colLabels={ex.src_tokens}
        name={`cross-attention, decoder layer ${ex.decoder.layers.length}`} shape={`(T, S) = (${T}, ${ex.src_tokens.length})`} />
      <p style={{ marginTop: 12 }}>
        The model has learned a word alignment nobody gave it:{' '}
        {lastCross.slice(0, -1).map((row, t) => {
          const j = row.indexOf(Math.max(...row));
          return <span key={t}>{t > 0 && ', '}to produce {tok(ex.label_tokens[t])} it looks mostly at {tok(ex.src_tokens[j])} (source position {j}, {fmt(row[j] * 100, 0)}%)</span>;
        })}. The source positions do not come in increasing order, because the two languages order the words differently: the pattern is not a
        diagonal. Finding the right source word for each output word is the job cross-attention exists to do.
      </p>

      <H2 n="7.8">From decoder output to logits and loss</H2>
      <p>
        The final decoder vectors are multiplied by the shared embedding matrix (lesson 1) to give logits of shape{' '}
        <code>(B, T, V)</code>. A softmax over the last axis gives, at every position, a distribution over the next token:
      </p>
      <Table
        numeric={[3, 4]}
        head={['t', 'decoder has read', 'must predict', 'p(correct)', 'loss = −ln p']}
        rows={ex.label_tokens.map((lab, t) => [
          t, <span className="mono small">{ex.tgt_in_tokens.slice(0, t + 1).join(' ')}</span>, tok(lab),
          fmt(Math.exp(-ex.loss_per_position[t]), 3), fmt(ex.loss_per_position[t], 3),
        ])}
      />
      <p>
        All {T} predictions are computed in <strong>one</strong> forward pass, in parallel, because the causal mask guarantees that row <M>t</M> never
        saw anything after position <M>t</M>. Feeding the true previous words instead of the model's own guesses is called <em>teacher forcing</em>.
      </p>

      <H2 n="7.9">At inference there are no labels</H2>
      <p>
        To translate a new sentence, the encoder runs once, and the decoder is run repeatedly on its own growing output:
      </p>
      <Table
        numeric={[2]}
        head={['Decoder input so far', 'Chosen next token', 'Probability']}
        rows={ex.greedy.map((g) => [<span className="mono small">{g.prefix.join(' ')}</span>, tok(g.next), fmt(g.p, 3)])}
      />
      <Code code={SRC.paperModel} region="forward" title="tfs/paper/model.py · Transformer.forward (training)" />
      <Code code={SRC.paperModel} region="greedy" title="tfs/paper/model.py · Transformer.greedy_decode (inference)" />
      <Callout kind="note" title="Simplification">
        <p>
          Always taking the most probable token is <em>greedy decoding</em>. The paper uses beam search with beam size 4 and length penalty 0.6
          (<PaperRef s="6.1" short />), which keeps several partial translations alive. Greedy is enough for the toy task and is labelled as a
          simplification wherever it is used.
        </p>
      </Callout>

      <H2 n="7.10">Shapes at a glance</H2>
      <Shapes rows={[
        [<code>src</code>, '(B, S)', 'source ids'],
        [<code>src_mask</code>, '(B, 1, 1, S)', 'source padding mask, used by the encoder and by cross-attention'],
        [<code>memory = encode(src)</code>, '(B, S, d_model)', 'encoder output'],
        [<code>tgt_in</code>, '(B, T)', 'shifted target ids'],
        [<code>tgt_mask</code>, '(B, 1, T, T)', 'causal ∧ target padding'],
        [<code>decode(tgt_in, memory)</code>, '(B, T, d_model)', 'decoder output'],
        [<code>logits</code>, '(B, T, V)', 'one score per vocabulary entry per target position'],
        [<code>labels</code>, '(B, T)', 'the index of the correct next token'],
      ]} />

      <Exercise title="Masks and shapes">
        <Prompt>
          <ol>
            <li>A batch has target sentences of lengths 3 and 1 (in words). Write <code>tgt_in</code>, <code>labels</code> and the decoder mask of the second sentence. Use B, E and P for the three special tokens.</li>
            <li>Why does the encoder not need a causal mask, even during training?</li>
            <li>In greedy decoding the whole prefix is re-run through the decoder at every step. The outputs at earlier positions come out the same as last time. Which property guarantees this, and what does it suggest as an optimisation?</li>
          </ol>
        </Prompt>
        <Solution>
          <ol>
            <li>
              With <M>{r`T = 4`}</M>: sentence 1 <code>tgt_in = B y1 y2 y3</code>, <code>labels = y1 y2 y3 E</code>; sentence 2 <code>tgt_in = B y1 P P</code>,{' '}
              <code>labels = y1 E P P</code>. Its mask has rows <code>1000</code>, <code>1100</code>, <code>1100</code>, <code>1100</code>: lower-triangular, with
              the two padded key columns removed.
            </li>
            <li>The source sentence is fully known before translation starts; there is nothing to hide. Each source word should see the whole sentence, including words to its right.</li>
            <li>
              Causality: with the causal mask (and dropout off), the output at position <M>t</M> depends only on inputs <M>{r`\le t`}</M>, so appending a token
              cannot change earlier outputs. Therefore the keys and values of earlier positions can be cached and only the newest position needs
              computing. (This course's code recomputes for clarity.)
            </li>
          </ol>
        </Solution>
      </Exercise>
    </>
  );
}
