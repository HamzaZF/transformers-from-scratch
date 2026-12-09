import { useMemo, useState } from 'react';
import { Code } from '../components/Code';
import { Matrix } from '../components/Matrix';
import { M, MB, r } from '../components/Tex';
import { Callout, Exercise, H2, PaperRef, Prompt, Shapes, Solution, Where } from '../components/ui';
import { fmt } from '../lib/format';
import { SRC } from '../lib/sources';

function pe(pos: number, dModel: number): number[] {
  return Array.from({ length: dModel }, (_, j) => {
    const i = Math.floor(j / 2);
    const angle = pos / 10000 ** ((2 * i) / dModel);
    return j % 2 === 0 ? Math.sin(angle) : Math.cos(angle);
  });
}

function PEExplorer() {
  const [d, setD] = useState(16);
  const [n, setN] = useState(12);
  const [k, setK] = useState(3);
  const table = useMemo(() => Array.from({ length: n }, (_, pos) => pe(pos, d)), [d, n]);
  // dot product between positions p and p + k, for every p that fits
  const dots = Array.from({ length: Math.max(1, n - k) }, (_, p) => table[p].reduce((s, v, j) => s + v * table[p + k][j], 0));
  return (
    <div className="lab-panel">
      <div className="lab-controls" style={{ marginBottom: 12 }}>
        <div>
          <div className="label">d_model</div>
          <div className="seg" style={{ marginTop: 4 }}>
            {[4, 8, 16, 32].map((v) => <button key={v} aria-pressed={d === v} onClick={() => setD(v)}>{v}</button>)}
          </div>
        </div>
        <div>
          <div className="label">Positions shown</div>
          <div className="seg" style={{ marginTop: 4 }}>
            {[8, 12, 24].map((v) => <button key={v} aria-pressed={n === v} onClick={() => { setN(v); setK(Math.min(k, v - 1)); }}>{v}</button>)}
          </div>
        </div>
        <div>
          <div className="label">Offset k (for the dot products)</div>
          <div className="seg" style={{ marginTop: 4 }}>
            {[1, 2, 3, 5].map((v) => <button key={v} aria-pressed={k === v} onClick={() => setK(v)} disabled={v >= n}>{v}</button>)}
          </div>
        </div>
      </div>
      <Matrix values={table} size="tiny" maxAbs={1} rowLabels={table.map((_, p) => `pos ${p}`)} colLabels={Array.from({ length: d }, (_, j) => (j % 2 === 0 ? `sin ${j / 2}` : `cos ${(j - 1) / 2}`))}
        name="PE" shape={`(positions, d_model) = (${n}, ${d})`} />
      <p className="small" style={{ marginTop: 10, marginBottom: 0 }}>
        Left columns oscillate quickly (wavelength 2π ≈ 6.3 positions); right columns barely move (wavelength up to 10000 · 2π).
        Dot products <M>{r`PE_p \cdot PE_{p+${k}}`}</M> for <M>{r`p = 0, 1, 2, \dots`}</M>:{' '}
        <span className="mono">{dots.slice(0, 6).map((v) => fmt(v, 4)).join(', ')}</span>. They are all equal: the similarity of two positions
        depends only on how far apart they are.
      </p>
    </div>
  );
}

export default function L02() {
  const rows = [0, 1, 2].map((p) => pe(p, 4));
  const p3 = pe(3, 4);
  return (
    <>
      <H2 n="2.1">Intuition</H2>
      <p>
        Attention, the operation at the heart of the model, treats its input as a <em>set</em>. If you shuffle the input rows, the
        output rows are shuffled the same way and nothing else changes (you will prove this in the next lesson, and{' '}
        <code>tests/test_attention.py</code> checks it numerically). A model built only from attention could not tell
        “anna sees ben” from “ben sees anna”.
      </p>
      <p>
        The fix is to write the position into the vectors themselves. Each position <M>pos</M> gets a fixed vector <M>{r`PE_{pos}`}</M> of
        the same width as the embeddings, and the two are added. The paper builds <M>{r`PE`}</M> from sines and cosines at geometrically
        spaced frequencies, like the hands of many clocks turning at different speeds: together they identify the position uniquely,
        and nearby positions get similar vectors.
      </p>

      <H2 n="2.2">The equation</H2>
      <MB>{r`PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{\,2i/\dm}}\right), \qquad PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{\,2i/\dm}}\right)`}</MB>
      <Where>
        <li><M>pos</M>: position of the token in the sequence, starting at 0.</li>
        <li><M>{r`i \in \{0, \dots, \dm/2 - 1\}`}</M>: index of a sine/cosine pair; dimensions <M>2i</M> and <M>2i+1</M> share one frequency.</li>
        <li><M>{r`\omega_i = 1 / 10000^{2i/\dm}`}</M>: the angular frequency of pair <M>i</M>. Wavelengths run from <M>{r`2\pi`}</M> (pair 0) up to <M>{r`10000 \cdot 2\pi`}</M>.</li>
        <li>The model's input is <M>{r`x_{pos} = \sqrt{\dm}\, E[\text{id}_{pos}] + PE_{pos}`}</M> (then dropout).</li>
      </Where>
      <Callout kind="paper">
        <p>
          <PaperRef s="3.5" />: “we hypothesized it would allow the model to easily learn to attend by relative positions, since for any
          fixed offset <M>k</M>, <M>{r`PE_{pos+k}`}</M> can be represented as a linear function of <M>{r`PE_{pos}`}</M>.” The authors also tried
          learned positional embeddings and “found that the two versions produced nearly identical results”; they kept the sinusoids
          because they might extrapolate to sequences longer than any seen in training. GPT-style models (Part 2) use the learned version.
        </p>
      </Callout>

      <H2 n="2.3">Why “a linear function”</H2>
      <p>For one frequency <M>{r`\omega`}</M>, the angle-addition formulas give</p>
      <MB>{r`\begin{bmatrix} \sin\omega(pos+k) \\ \cos\omega(pos+k) \end{bmatrix} = \begin{bmatrix} \cos\omega k & \sin\omega k \\ -\sin\omega k & \cos\omega k \end{bmatrix} \begin{bmatrix} \sin\omega\,pos \\ \cos\omega\,pos \end{bmatrix}`}</MB>
      <p>
        The matrix is a rotation that depends on the offset <M>k</M> but <em>not</em> on <M>pos</M>. Stacking one such 2×2 block per frequency
        gives a single matrix <M>{r`M_k`}</M> with <M>{r`PE_{pos+k} = M_k\, PE_{pos}`}</M> for every <M>pos</M>. So “look <M>k</M> tokens back” is something
        a linear layer (such as <M>{r`W^Q`}</M> or <M>{r`W^K`}</M>) can express.
      </p>

      <H2 n="2.4">Tensor shapes</H2>
      <Shapes rows={[
        [<code>pe</code>, '(max_len, d_model)', 'precomputed table, a buffer and not a parameter'],
        [<M>x</M>, '(B, T, d_model)', 'scaled token embeddings'],
        [<code>pe[:T]</code>, '(T, d_model)', 'rows 0..T-1; broadcasts over the batch axis'],
        [<code>x + pe[:T]</code>, '(B, T, d_model)', 'what enters the first layer'],
      ]} />

      <H2 n="2.5">Worked example</H2>
      <p>
        Take <M>{r`\dm = 4`}</M>. There are two pairs: <M>{r`i = 0`}</M> with <M>{r`\omega_0 = 1/10000^{0} = 1`}</M>, and <M>{r`i = 1`}</M> with{' '}
        <M>{r`\omega_1 = 1/10000^{2/4} = 0.01`}</M>. So <M>{r`PE_{pos} = [\sin pos,\ \cos pos,\ \sin 0.01\,pos,\ \cos 0.01\,pos]`}</M>:
      </p>
      <Matrix values={rows} digits={4} maxAbs={1} rowLabels={['pos 0', 'pos 1', 'pos 2']} colLabels={['sin(pos)', 'cos(pos)', 'sin(0.01 pos)', 'cos(0.01 pos)']} name="PE for d_model = 4" shape="(3, 4)" />
      <p style={{ marginTop: 12 }}>
        Position 0 is always <M>{r`[0, 1, 0, 1, \dots]`}</M>. The first pair has already turned by a full radian at position 1; the second
        pair has barely moved. A wide model has many pairs in between.
      </p>

      <H2 n="2.6">Explore</H2>
      <PEExplorer />

      <H2 n="2.7">PyTorch</H2>
      <Code code={SRC.paperModel} region="positional_encoding" title="tfs/paper/model.py" />
      <p>
        <code>register_buffer</code> stores the table with the module (it moves with <code>.to(device)</code>) without making it a trainable
        parameter. The addition relies on broadcasting: <code>(B, T, d_model) + (T, d_model)</code>.
      </p>

      <Exercise title="Compute and prove">
        <Prompt>
          <ol>
            <li>Compute <M>{r`PE_3`}</M> for <M>{r`\dm = 4`}</M> to four decimals.</li>
            <li>Show that <M>{r`PE_{pos} \cdot PE_{pos+k} = \sum_i \cos(\omega_i k)`}</M>, so it depends only on the offset <M>k</M>. What is <M>{r`\lVert PE_{pos} \rVert^2`}</M>?</li>
            <li>The encoding is <em>added</em> to the embedding, not concatenated. Name one consequence for the width of every later layer.</li>
          </ol>
        </Prompt>
        <Solution>
          <ol>
            <li><M>{r`PE_3 = [\sin 3,\ \cos 3,\ \sin 0.03,\ \cos 0.03] = [${p3.map((v) => fmt(v, 4)).join(',\\ ')}]`}</M>.</li>
            <li>
              For each pair, <M>{r`\sin a \sin b + \cos a \cos b = \cos(a - b)`}</M> with <M>{r`a = \omega_i\,pos`}</M>, <M>{r`b = \omega_i (pos + k)`}</M>, which gives{' '}
              <M>{r`\cos(\omega_i k)`}</M>; summing over the <M>{r`\dm/2`}</M> pairs gives the result. With <M>{r`k = 0`}</M> every term is 1, so{' '}
              <M>{r`\lVert PE_{pos} \rVert^2 = \dm/2`}</M> for every position: all positions have the same length.
            </li>
            <li>
              Adding keeps the width at <M>{r`\dm`}</M>. Concatenating would widen every vector and with it every weight matrix. The price of adding is
              that token identity and position share the same coordinates; the model learns projections that pull them apart when it needs to.
            </li>
          </ol>
        </Solution>
      </Exercise>
    </>
  );
}
