import { useMemo, useState } from 'react';
import { Code } from '../components/Code';
import { Matrix } from '../components/Matrix';
import { M, MB, r } from '../components/Tex';
import { Callout, Exercise, H2, PaperRef, Prompt, Shapes, Solution, Table, Where } from '../components/ui';
import { type Mat, matmul, softmaxRow, transpose } from '../lib/attention';
import { fmt } from '../lib/format';
import { SRC } from '../lib/sources';

// ---- the hand-sized worked example: 3 tokens, d_k = 2 -----------------------
const Q: Mat = [[1, 0], [0, 1], [1, 1]];
const K: Mat = [[1, 0], [0, 1], [1, 1]];
const V: Mat = [[1, 2], [3, 4], [5, 6]];
const TOK = ['a', 'b', 'c'];

function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Monte-Carlo check of the variance argument: random q and k with unit-variance components. */
function ScaleDemo() {
  const [seed, setSeed] = useState(1);
  const rows = useMemo(() => {
    const rnd = mulberry32(seed);
    const gauss = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());
    return [4, 16, 64, 256, 1024].map((dk) => {
      const trials = 300;
      const keys = 8;
      let sumSq = 0, maxRaw = 0, maxScaled = 0, n = 0;
      for (let t = 0; t < trials; t++) {
        const q = Array.from({ length: dk }, gauss);
        const scores = Array.from({ length: keys }, () => {
          let s = 0;
          for (let i = 0; i < dk; i++) s += q[i] * gauss();
          return s;
        });
        for (const s of scores) { sumSq += s * s; n++; }
        maxRaw += Math.max(...softmaxRow(scores));
        maxScaled += Math.max(...softmaxRow(scores.map((s) => s / Math.sqrt(dk))));
      }
      return [dk, Math.sqrt(sumSq / n), Math.sqrt(dk), maxRaw / trials, maxScaled / trials];
    });
  }, [seed]);
  return (
    <div className="lab-panel">
      <div className="row" style={{ justifyContent: 'space-between' }}>
        <strong>Experiment: 8 random keys, components drawn from N(0, 1), 300 trials per row</strong>
        <button className="btn small" onClick={() => setSeed((s) => s + 1)}>Resample (seed {seed})</button>
      </div>
      <Table
        numeric={[0, 1, 2, 3, 4]}
        head={[<M>{r`\dk`}</M>, 'measured std of q·k', <M>{r`\sqrt{\dk}`}</M>, 'largest weight, unscaled', 'largest weight, scaled']}
        rows={rows.map(([dk, std, root, raw, scaled]) => [dk, fmt(std, 2), fmt(root, 2), fmt(raw, 3), fmt(scaled, 3)])}
      />
      <p className="small muted" style={{ marginBottom: 0 }}>
        With 8 keys, a perfectly even softmax would give a largest weight of 0.125. Unscaled, the largest weight climbs toward 1 as
        {' '}<M>{r`\dk`}</M> grows: the softmax is saturated, one key takes everything, and the gradient through it is nearly zero. Scaled, the
        distribution stays the same whatever the dimension.
      </p>
    </div>
  );
}

export default function L03() {
  const dk = 2;
  const raw = matmul(Q, transpose(K));
  const scaled = raw.map((row) => row.map((s) => s / Math.sqrt(dk)));
  const weights = scaled.map(softmaxRow);
  const out = matmul(weights, V);
  const exps = scaled[2].map((s) => Math.exp(s));
  const expSum = exps.reduce((a, b) => a + b, 0);
  // exercise numbers
  const exScores = [2, 0, -2].map((s) => s / Math.sqrt(2));
  const exW = softmaxRow(exScores);
  const exOut = exW[0] * 10 + exW[1] * 20 + exW[2] * 30;
  const exW2 = softmaxRow(exScores.map((s) => 2 * s));
  const common = { rowLabels: TOK };
  return (
    <>
      <H2 n="3.1">Intuition</H2>
      <p>
        Think of a dictionary lookup that has been made soft. A Python dict takes a query, finds the one key equal to it, and returns
        that key's value. Attention takes a query vector, compares it with <em>every</em> key vector, and returns a weighted average of{' '}
        <em>all</em> the values, where the weight of each value says how well its key matched.
      </p>
      <p>
        Every token plays all three roles at once. It emits a <span className="q-ink"><strong>query</strong></span> (“what am I looking
        for?”), a <span className="k-ink"><strong>key</strong></span> (“what do I offer?”) and a <span className="v-ink"><strong>value</strong></span>{' '}
        (“what I hand over if you pick me”). Attention is the only place in the whole architecture where information moves from one
        position to another.
      </p>

      <H2 n="3.2">Deriving the formula, one step at a time</H2>
      <p>Fix one query <M>{r`\Qc{q_i}`}</M> and a list of keys <M>{r`\Kc{k_1}, \dots, \Kc{k_n}`}</M> with their values <M>{r`\Vc{v_1}, \dots, \Vc{v_n}`}</M>.</p>
      <ol>
        <li>
          <strong>Score every key.</strong> The dot product is large when two vectors point the same way, so use it as the match score:
          {' '}<M>{r`s_{ij} = \Qc{q_i} \cdot \Kc{k_j} = \sum_{c=1}^{\dk} q_{ic}\, k_{jc}`}</M>.
        </li>
        <li><strong>Scale.</strong> Divide by <M>{r`\sqrt{\dk}`}</M> (section 3.4 below explains why): <M>{r`\tilde s_{ij} = s_{ij} / \sqrt{\dk}`}</M>.</li>
        <li><strong>Mask</strong> (optional). Set <M>{r`\tilde s_{ij} = -\infty`}</M> for every key the query is not allowed to see.</li>
        <li>
          <strong>Normalise over the keys.</strong> Turn the scores of this one query into positive weights that sum to 1:
          {' '}<M>{r`w_{ij} = \dfrac{e^{\tilde s_{ij}}}{\sum_{j'} e^{\tilde s_{ij'}}}`}</M>.
        </li>
        <li><strong>Average the values.</strong> <M>{r`\text{out}_i = \sum_j w_{ij}\, \Vc{v_j}`}</M>.</li>
      </ol>
      <p>
        Stack the queries as rows of <M>{r`\Qc{Q}`}</M>, the keys as rows of <M>{r`\Kc{K}`}</M>, the values as rows of <M>{r`\Vc{V}`}</M>. Step 1 for all pairs at
        once is the matrix product <M>{r`QK^{\top}`}</M>, step 5 is another matrix product, and the five steps collapse into the paper's equation (1):
      </p>
      <MB>{r`\Attn(\Qc{Q}, \Kc{K}, \Vc{V}) = \softmax\!\left(\frac{\Qc{Q}\Kc{K}^{\top}}{\sqrt{\dk}}\right)\Vc{V}`}</MB>
      <Where>
        <li><M>{r`\Qc{Q} \in \R^{T_q \times \dk}`}</M>: one query per row; <M>{r`T_q`}</M> is the number of positions asking.</li>
        <li><M>{r`\Kc{K} \in \R^{T_k \times \dk}`}</M>: one key per row; <M>{r`T_k`}</M> is the number of positions that can be read.</li>
        <li><M>{r`\Vc{V} \in \R^{T_k \times d_v}`}</M>: one value per key.</li>
        <li><M>{r`\dk`}</M>: the dimension of queries and keys (they must match, because they are dotted together).</li>
        <li><M>{r`\softmax`}</M> is applied to each <em>row</em> of the <M>{r`T_q \times T_k`}</M> score matrix separately.</li>
      </Where>

      <H2 n="3.3">Where Q, K and V come from</H2>
      <p>
        They are not inputs you supply; they are <em>learned linear projections</em> of vectors the model already has. In self-attention all
        three are computed from the same matrix <M>X</M> (one row per token):
      </p>
      <MB>{r`\Qc{Q} = XW^Q, \qquad \Kc{K} = XW^K, \qquad \Vc{V} = XW^V`}</MB>
      <p>
        with three different weight matrices, so a token's query can differ from its own key. In the decoder's cross-attention
        (lesson 7), <M>{r`\Qc{Q}`}</M> is computed from the decoder's vectors while <M>{r`\Kc{K}`}</M> and <M>{r`\Vc{V}`}</M> are computed from the encoder's output.
        The attention function itself is the same in both cases and has no parameters at all.
      </p>

      <H2 n="3.4">Why divide by √d_k</H2>
      <p>
        Suppose the components of <M>q</M> and <M>k</M> are independent with mean 0 and variance 1 (roughly true at initialisation). Each
        product <M>{r`q_c k_c`}</M> then has mean 0 and variance <M>{r`\mathbb{E}[q_c^2]\,\mathbb{E}[k_c^2] = 1`}</M>, and the dot product is a sum of
        {' '}<M>{r`\dk`}</M> such independent terms:
      </p>
      <MB>{r`\operatorname{Var}(q \cdot k) = \sum_{c=1}^{\dk} \operatorname{Var}(q_c k_c) = \dk \quad\Longrightarrow\quad \operatorname{std}(q \cdot k) = \sqrt{\dk}`}</MB>
      <p>
        For <M>{r`\dk = 64`}</M> the scores are spread over roughly ±8, and <M>{r`e^{8} \approx 3000`}</M>: the softmax puts essentially all its weight on
        one key. In that regime its derivative, <M>{r`\partial w_j / \partial s_j = w_j (1 - w_j)`}</M>, is close to 0 for every key, so almost no
        gradient reaches <M>{r`W^Q`}</M> and <M>{r`W^K`}</M> and learning stalls. Dividing by <M>{r`\sqrt{\dk}`}</M> brings the variance back to 1 for any head size.
      </p>
      <Callout kind="paper">
        <p>
          <PaperRef s="3.2.1" />: “We suspect that for large values of <M>{r`\dk`}</M>, the dot products grow large in magnitude, pushing the
          softmax function into regions where it has extremely small gradients. To counteract this effect, we scale the dot products by
          {' '}<M>{r`1/\sqrt{\dk}`}</M>.” The footnote gives the variance argument above.
        </p>
      </Callout>
      <ScaleDemo />

      <H2 n="3.5">Which axis the softmax runs along</H2>
      <p>
        The score matrix has one <strong>row per query</strong> and one <strong>column per key</strong>. The softmax normalises along the key axis,
        the last one: <code>torch.softmax(scores, dim=-1)</code>. Afterwards every <em>row</em> sums to 1, because each query distributes one
        unit of attention over the keys. Columns do not sum to 1: a key may be read by every query or by none.
      </p>
      <p>
        Normalising along the wrong axis (<code>dim=-2</code>) still runs and still produces numbers between 0 and 1, which is why it is a
        classic silent bug. It would make each <em>key</em> split one unit among the queries; with a causal mask it also leaks information,
        because the normaliser of column <M>j</M> then depends on later queries.
      </p>

      <H2 n="3.6">Tensor shapes</H2>
      <Shapes rows={[
        [<span className="q-ink">q</span>, '(..., T_q, d_k)', 'queries; leading axes are batch and, later, heads'],
        [<span className="k-ink">k</span>, '(..., T_k, d_k)', 'keys'],
        [<span className="v-ink">v</span>, '(..., T_k, d_v)', 'values'],
        [<code>q @ k.transpose(-2, -1)</code>, '(..., T_q, T_k)', 'raw scores: entry [i, j] = q_i · k_j'],
        [<code>mask</code>, 'broadcastable to (..., T_q, T_k)', 'True where query i may attend to key j'],
        [<code>weights</code>, '(..., T_q, T_k)', 'softmax over the last axis; rows sum to 1'],
        [<code>weights @ v</code>, '(..., T_q, d_v)', 'one output vector per query'],
      ]} />

      <H2 n="3.7">Worked example</H2>
      <p>Three tokens, <M>{r`\dk = d_v = 2`}</M>. These numbers are recomputed by your browser as the page loads.</p>
      <div className="stage-body" style={{ margin: '12px 0' }}>
        <Matrix {...common} values={Q} digits={0} name={<span className="q-ink">Q</span>} shape="(3, 2)" />
        <Matrix {...common} values={K} digits={0} name={<span className="k-ink">K</span>} shape="(3, 2)" />
        <Matrix {...common} values={V} digits={0} name={<span className="v-ink">V</span>} shape="(3, 2)" />
      </div>
      <div className="stage-body" style={{ margin: '12px 0' }}>
        <Matrix {...common} colLabels={TOK} values={raw} digits={0} name="1 · Q Kᵀ" shape="(3, 3)" />
        <Matrix {...common} colLabels={TOK} values={scaled} digits={3} name="2 · ÷ √2" shape="(3, 3)" />
        <Matrix {...common} colLabels={TOK} values={weights} scale="weights" name="4 · softmax per row" shape="(3, 3)" />
        <Matrix {...common} values={out} digits={3} name="5 · weights · V" shape="(3, 2)" />
      </div>
      <p>Follow query <strong>c</strong> (last row) by hand:</p>
      <div className="arith">
        scores: c·a = 1·1 + 1·0 = 1, &nbsp; c·b = 1·0 + 1·1 = 1, &nbsp; c·c = 1·1 + 1·1 = 2<br />
        scaled: [1, 1, 2] / √2 = [{scaled[2].map((v) => fmt(v, 3)).join(', ')}]<br />
        exp: [{exps.map((v) => fmt(v, 3)).join(', ')}], sum = {fmt(expSum, 3)}<br />
        weights: [{weights[2].map((v) => fmt(v, 3)).join(', ')}] (sum {fmt(weights[2].reduce((a, b) => a + b, 0), 3)})<br />
        output: {weights[2].map((w, j) => `${fmt(w, 3)}·[${V[j].join(', ')}]`).join(' + ')} = <strong>[{out[2].map((v) => fmt(v, 3)).join(', ')}]</strong>
      </div>
      <p style={{ marginTop: 12 }}>
        The output is a weighted average of the value rows, so it always lies between them: here between <M>{r`[1, 2]`}</M> and <M>{r`[5, 6]`}</M>, pulled
        toward <M>{r`[5, 6]`}</M> because key <strong>c</strong> matched best. Attention can select and blend; it cannot produce a vector outside the span of its values.
      </p>

      <H2 n="3.8">PyTorch</H2>
      <Code code={SRC.attention} region="sdpa" title="tfs/attention.py" />
      <p>
        This function returns every intermediate tensor so that the next lesson's lab can display them. PyTorch ships the same computation
        as <a href="https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html" target="_blank" rel="noreferrer">
        <code>torch.nn.functional.scaled_dot_product_attention</code></a>; <code>tests/test_attention.py</code> checks that the two agree.
        Note the mask convention used throughout this course: <code>True</code> means “may attend”.
      </p>

      <Exercise title="By hand">
        <Prompt>
          <ol>
            <li>
              One query <M>{r`q = [2, 0]`}</M>, three keys <M>{r`k_1 = [1, 0]`}</M>, <M>{r`k_2 = [0, 1]`}</M>, <M>{r`k_3 = [-1, 0]`}</M> with scalar values
              {' '}<M>{r`v = 10, 20, 30`}</M>, and <M>{r`\dk = 2`}</M>. Compute the three weights and the output.
            </li>
            <li>Double the query to <M>{r`[4, 0]`}</M>. Without recomputing everything, say what happens to the weights, then check.</li>
            <li>A colleague's attention “works” but trains poorly. Give a two-line test that would catch a softmax over the wrong axis.</li>
          </ol>
        </Prompt>
        <Solution>
          <ol>
            <li>
              Scores <M>{r`[2, 0, -2]`}</M>; scaled by <M>{r`1/\sqrt 2`}</M>: <M>{r`[${exScores.map((v) => fmt(v, 3)).join(',\\ ')}]`}</M>; weights{' '}
              <M>{r`[${exW.map((v) => fmt(v, 3)).join(',\\ ')}]`}</M>; output <M>{r`${exW.map((w, j) => `${fmt(w, 3)} \\cdot ${(j + 1) * 10}`).join(' + ')} = ${fmt(exOut, 2)}`}</M>.
            </li>
            <li>
              Doubling <M>q</M> doubles every score, which is the same as halving a temperature: the distribution sharpens. New weights:{' '}
              <M>{r`[${exW2.map((v) => fmt(v, 3)).join(',\\ ')}]`}</M>. The <em>direction</em> of a query chooses what it looks for; its <em>length</em> sets how
              decisively.
            </li>
            <li>
              <code>w = scaled_dot_product_attention(q, k, v).weights</code> then <code>assert torch.allclose(w.sum(dim=-1), torch.ones(...))</code>.
              With the wrong axis, rows no longer sum to 1 (unless <M>{r`T_q = T_k`}</M> and you are unlucky enough to test a symmetric case, so
              use <M>{r`T_q \neq T_k`}</M>).
            </li>
          </ol>
        </Solution>
      </Exercise>
    </>
  );
}
