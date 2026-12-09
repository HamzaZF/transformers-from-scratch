import { useMemo, useState } from 'react';
import { Code } from '../components/Code';
import { Matrix } from '../components/Matrix';
import { M, MB, r } from '../components/Tex';
import { Callout, Exercise, H2, PaperRef, Prompt, Shapes, Solution, Where } from '../components/ui';
import { type AttentionFixture, computeAttention } from '../lib/attention';
import { fmt } from '../lib/format';
import { SRC } from '../lib/sources';
import { useJson } from '../lib/trace';
import { HeadSplitScene } from '../scenes/HeadSplitScene';

export default function L05() {
  const { data: fx } = useJson<AttentionFixture>('fixtures/attention_fixture.json');
  const [head, setHead] = useState(0);
  const [query, setQuery] = useState(1);
  const [causal, setCausal] = useState(false);
  const result = useMemo(() => (fx ? computeAttention(fx.cases[0].X, fx.weights, fx.n_heads, causal) : null), [fx, causal]);
  const best = (h: number) => {
    if (!fx || !result) return '';
    const row = result.heads[h].weights[query];
    const j = row.indexOf(Math.max(...row));
    return `“${fx.tokens[j]}” (${fmt(row[j] * 100, 0)}%)`;
  };
  return (
    <>
      <H2 n="5.1">Intuition</H2>
      <p>
        One attention operation gives each query <em>one</em> probability distribution over the keys. But a word often needs several things
        at once: a verb may want its subject for agreement and its object for meaning. With a single distribution those needs must share
        the same weights, and the weighted average blurs them together.
      </p>
      <p>
        Multi-head attention runs <M>h</M> attention operations in parallel, each in its own low-dimensional projection of the input, and
        concatenates the results. Each head can specialise. The price is zero extra parameters: the heads split the model width between
        them, <M>{r`\dk = \dm / h`}</M>.
      </p>

      <H2 n="5.2">The equations</H2>
      <MB>{r`\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)\, W^O`}</MB>
      <MB>{r`\text{head}_i = \Attn\big(Q W_i^Q,\; K W_i^K,\; V W_i^V\big)`}</MB>
      <Where>
        <li><M>{r`Q, K, V`}</M>: here the <em>inputs</em> to the layer, each of width <M>{r`\dm`}</M> (in self-attention all three are the same matrix <M>X</M>).</li>
        <li><M>{r`W_i^Q, W_i^K \in \R^{\dm \times \dk}`}</M> and <M>{r`W_i^V \in \R^{\dm \times d_v}`}</M>: the projections of head <M>i</M>.</li>
        <li><M>{r`W^O \in \R^{h d_v \times \dm}`}</M>: mixes the concatenated head outputs back into <M>{r`\dm`}</M> dimensions.</li>
        <li><M>h</M>: number of heads. The paper uses <M>{r`h = 8`}</M> and <M>{r`\dk = d_v = \dm / h = 64`}</M>.</li>
      </Where>
      <Callout kind="paper">
        <p>
          <PaperRef s="3.2.2" />: “Multi-head attention allows the model to jointly attend to information from different representation
          subspaces at different positions. With a single attention head, averaging inhibits this.” And: “Due to the reduced dimension of
          each head, the total computational cost is similar to that of single-head attention with full dimensionality.”
        </p>
      </Callout>

      <H2 n="5.3">How it is implemented: one big matrix, then a reshape</H2>
      <p>
        Nobody loops over heads. Place the <M>h</M> matrices <M>{r`W_i^Q`}</M> side by side as the columns of one square matrix:
      </p>
      <MB>{r`W^Q = \big[\, W_1^Q \;\big|\; W_2^Q \;\big|\; \cdots \;\big|\; W_h^Q \,\big] \in \R^{\dm \times \dm}`}</MB>
      <p>
        Then <M>{r`XW^Q`}</M> is a <M>{r`T \times \dm`}</M> matrix whose first <M>{r`\dk`}</M> columns are <M>{r`XW_1^Q`}</M> (head 1's queries), the next{' '}
        <M>{r`\dk`}</M> columns are head 2's, and so on. A single matrix product computes every head's queries; a reshape then cuts the columns into
        heads and moves the head axis in front of the time axis so that the batched matrix products of attention treat each head separately:
      </p>
      <Shapes rows={[
        [<code>x</code>, '(B, T, d_model)', 'input'],
        [<code>w_q(x)</code>, '(B, T, d_model)', 'all heads\' queries side by side'],
        [<code>.view(B, T, h, d_k)</code>, '(B, T, h, d_k)', 'cut the last axis into h chunks of d_k: no data moves'],
        [<code>.transpose(1, 2)</code>, '(B, h, T, d_k)', 'head axis next to batch, so each head is its own "batch item"'],
        [<code>q @ k.transpose(-2, -1)</code>, '(B, h, T, T)', 'one score matrix per head'],
        [<code>weights @ v</code>, '(B, h, T, d_k)', 'one output per head'],
        [<code>.transpose(1, 2).contiguous()</code>, '(B, T, h, d_k)', 'bring the heads back beside each other'],
        [<code>.view(B, T, d_model)</code>, '(B, T, d_model)', 'concatenate: Concat(head_1 .. head_h)'],
        [<code>w_o(...)</code>, '(B, T, d_model)', 'output projection'],
      ]} />
      <Callout kind="warning">
        <p>
          Writing <code>x.view(B, h, T, d_k)</code> directly, without the transpose, has the right shape and is wrong: <code>view</code> reads memory
          in order, so with two heads it would file the two halves of token 0's vector as two different <em>positions</em> of head 1, scrambling
          tokens and heads. Shapes agreeing is not evidence
          that a reshape is correct. <code>.contiguous()</code> is needed before the final <code>view</code> because <code>transpose</code> only
          changes how the memory is indexed, and <code>view</code> requires the memory itself to be in order.
        </p>
      </Callout>

      <H2 n="5.4">Watch the split and the recombination</H2>
      <p>
        The lab's example again (four tokens, <M>{r`\dm = 8`}</M>, <M>{r`h = 2`}</M>, <M>{r`\dk = 4`}</M>), computed live in your browser. Steps 2 and 3
        are the split, steps 4 to 8 happen in each head independently, steps 9 and 10 are the recombination.
      </p>
      {fx && result ? (
        <>
          <div className="lab-controls" style={{ marginBottom: 12 }}>
            <div>
              <div className="label">Query token</div>
              <div className="row" style={{ marginTop: 4 }}>
                {fx.tokens.map((t, k) => (
                  <button key={k} className="token-chip" aria-pressed={query === k} onClick={() => setQuery(k)}>{t} <small>{k}</small></button>
                ))}
              </div>
            </div>
            <div>
              <div className="label">Causal mask</div>
              <div className="seg" style={{ marginTop: 4 }}>
                <button aria-pressed={!causal} onClick={() => setCausal(false)}>Off</button>
                <button aria-pressed={causal} onClick={() => setCausal(true)}>On</button>
              </div>
            </div>
          </div>
          <HeadSplitScene result={result} tokens={fx.tokens} causal={causal} query={query} head={head} onHead={setHead} />

          <H2 n="5.5">Worked example: two heads, two opinions</H2>
          <p>
            The attention weights of the two heads for the same four tokens. Query “{fx.tokens[query]}” looks mostly at {best(0)} in head 1 and at{' '}
            {best(1)} in head 2. A single head would have to settle for one compromise distribution.
          </p>
          <div className="stage-body" style={{ margin: '12px 0' }}>
            {result.heads.map((h, i) => (
              <Matrix key={i} values={h.weights} scale="weights" rowLabels={fx.tokens} colLabels={fx.tokens} highlightRow={query} onRowClick={setQuery}
                name={`head ${i + 1} weights`} shape="(T, T) = (4, 4)" />
            ))}
          </div>
        </>
      ) : <p className="muted">Loading the fixture…</p>}

      <H2 n="5.6">PyTorch</H2>
      <Code code={SRC.attention} region="mha" title="tfs/attention.py" />
      <p>
        The projections have no bias, following the paper's equations, so the layer has exactly <M>{r`4\,\dm^2`}</M> parameters.{' '}
        <code>tests/test_attention.py::test_multi_head_equals_separate_heads</code> verifies that this reshape-based module equals the
        paper's formula evaluated with one explicit matrix per head. PyTorch's own{' '}
        <a href="https://pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html" target="_blank" rel="noreferrer"><code>nn.MultiheadAttention</code></a>{' '}
        implements the same computation (with the opposite mask convention: there <code>True</code> means “blocked”); the lab fixture is checked against it.
      </p>

      <Exercise title="Shapes without running code">
        <Prompt>
          <ol>
            <li>For <M>{r`B = 2`}</M>, <M>{r`T = 5`}</M>, <M>{r`\dm = 512`}</M>, <M>{r`h = 8`}</M>: give the shape of the per-head queries, of the scores, and of the returned weights.</li>
            <li>How many parameters does the layer have, and how does that change if you use 16 heads instead of 8?</li>
            <li>A mask of shape <code>(B, 1, 1, T)</code> is passed in. Which axes does it broadcast over, and what kind of mask is it?</li>
          </ol>
        </Prompt>
        <Solution>
          <ol>
            <li>Queries <code>(2, 8, 5, 64)</code>; scores <code>(2, 8, 5, 5)</code>; weights <code>(2, 8, 5, 5)</code>: one <M>{r`5 \times 5`}</M> distribution table per head per sentence.</li>
            <li><M>{r`4 \times 512^2 = 1{,}048{,}576`}</M>. It does not change with the number of heads: 16 heads means <M>{r`\dk = 32`}</M>, and the four matrices are still <M>{r`512 \times 512`}</M>.</li>
            <li>It broadcasts over the head axis and the query axis: every head and every query sees the same pattern over keys. That is a <em>padding</em> mask (it hides particular key positions from everyone). A causal mask needs a full <code>(T, T)</code> pattern because what is hidden depends on the query.</li>
          </ol>
        </Solution>
      </Exercise>
    </>
  );
}
