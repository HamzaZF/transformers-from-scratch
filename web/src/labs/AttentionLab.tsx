// The attention lab: a deterministic four-token example (d_model = 8, two heads)
// where every displayed number is recomputed in the browser from the inputs,
// and the browser's arithmetic is verified against a fixture exported from PyTorch.
import { useEffect, useMemo, useState } from 'react';
import { Matrix, ValueLegend } from '../components/Matrix';
import { M, MB, r } from '../components/Tex';
import { Callout } from '../components/ui';
import {
  type AttentionFixture, type Mat, type ParityReport, TENSOR_NAMES, checkCase, checkFixture, computeAttention,
} from '../lib/attention';
import { exact, fmt } from '../lib/format';
import { HeadSplitScene } from '../scenes/HeadSplitScene';

function sameMatrix(a: Mat, b: Mat): boolean {
  return a.length === b.length && a.every((row, i) => row.every((v, j) => v === b[i][j]));
}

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

export function AttentionLab() {
  const [fx, setFx] = useState<AttentionFixture | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [X, setX] = useState<Mat | null>(null);
  const [causal, setCausal] = useState(false);
  const [query, setQuery] = useState(1);
  const [head, setHead] = useState(0);
  const [keyTok, setKeyTok] = useState(0);
  const [seed, setSeed] = useState(1);
  const [report, setReport] = useState<ParityReport | null>(null);

  useEffect(() => {
    fetch('fixtures/attention_fixture.json')
      .then((res) => (res.ok ? res.json() : Promise.reject(new Error(`HTTP ${res.status}`))))
      .then((data: AttentionFixture) => {
        setFx(data);
        setX(data.cases[0].X.map((row) => row.slice()));
        setReport(checkFixture(data));
      })
      .catch((e: Error) => setError(e.message));
  }, []);

  const result = useMemo(() => (fx && X ? computeAttention(X, fx.weights, fx.n_heads, causal) : null), [fx, X, causal]);

  // Which PyTorch fixture case (if any) has exactly the inputs currently on screen?
  const live = useMemo(() => {
    if (!fx || !X) return null;
    const c = fx.cases.find((k) => k.causal === causal && sameMatrix(k.X, X));
    if (!c) return null;
    const errs = checkCase(fx, c);
    return { name: c.name, worst: Math.max(...Object.values(errs)) };
  }, [fx, X, causal]);

  if (error) {
    return (
      <Callout kind="warning" title="Fixture not found">
        <p>Could not load <code>fixtures/attention_fixture.json</code> ({error}). Generate it with <code>python -m tfs.lab.attention_fixture</code> and reload.</p>
      </Callout>
    );
  }
  if (!fx || !X || !result) return <p className="muted">Loading the PyTorch fixture…</p>;

  const tokens = fx.tokens;
  const T = tokens.length;
  const dK = fx.d_k;
  const dM = fx.d_model;
  const hd = result.heads[head];
  const H = head + 1;
  const i = query;
  const j = keyTok;
  const sqrtDk = Math.sqrt(dK);
  const inputNames = [...new Set(fx.cases.map((c) => c.name.replace('_causal', '')))];
  const row = (m: Mat, k: number) => m[k];
  const visibleKeys = tokens.map((_, k) => !causal || k <= i);
  const expRow = hd.masked[i].map((s) => (s === -Infinity ? 0 : Math.exp(s)));
  const expSum = expRow.reduce((a, b) => a + b, 0);
  const headCols = (c: number) => Math.floor(c / dK) !== head;

  const edit = (rr: number, c: number, v: number) => setX((prev) => prev!.map((rw, a) => (a === rr ? rw.map((x, b) => (b === c ? v : x)) : rw)));
  const loadCase = (name: string) => setX(fx.cases.find((c) => c.name === name)!.X.map((rw) => rw.slice()));
  const randomize = () => {
    const rnd = mulberry32(seed);
    setX(Array.from({ length: T }, () => Array.from({ length: dM }, () => Math.round((rnd() * 4 - 2) * 10) / 10)));
    setSeed((s) => s + 1);
  };
  const common = { rowLabels: tokens, highlightRow: i, onRowClick: setQuery };

  return (
    <div>
      {/* ------------------------------------------------ controls ------ */}
      <div className="lab-panel">
        <div className="lab-controls">
          <div>
            <div className="label">Query token (row i)</div>
            <div className="row" style={{ marginTop: 4 }}>
              {tokens.map((t, k) => (
                <button key={k} className="token-chip" aria-pressed={query === k} onClick={() => setQuery(k)}>
                  {t} <small>i={k}</small>
                </button>
              ))}
            </div>
          </div>
          <div>
            <div className="label">Head</div>
            <div className="seg" style={{ marginTop: 4 }}>
              {result.heads.map((_, h) => (
                <button key={h} aria-pressed={head === h} onClick={() => setHead(h)}>Head {h + 1}</button>
              ))}
            </div>
          </div>
          <div>
            <div className="label">Causal mask</div>
            <div className="seg" style={{ marginTop: 4 }}>
              <button aria-pressed={!causal} onClick={() => setCausal(false)}>Off (encoder)</button>
              <button aria-pressed={causal} onClick={() => setCausal(true)}>On (decoder)</button>
            </div>
          </div>
          <div>
            <div className="label">PyTorch parity</div>
            <div style={{ marginTop: 4 }}>
              {report && (
                <span className={`status ${report.pass ? 'pass' : 'fail'}`} title={`tolerance ${report.tolerance}`}>
                  {report.pass ? '✓ PASS' : '✗ FAIL'} · max error {report.worst.toExponential(1)}
                </span>
              )}
            </div>
          </div>
        </div>

        <div className="stage-body" style={{ marginTop: 16 }}>
          <div>
            <Matrix {...common} values={X} editable onEdit={edit} name="X: edit any input" shape={`(T, d_model) = (${T}, ${dM})`} />
            <div className="row" style={{ marginTop: 8 }}>
              <span className="label">Load input</span>
              {inputNames.map((n) => (
                <button key={n} className="btn small" onClick={() => loadCase(n)}>{n === 'default' ? 'default' : n.replace('_', ' ')}</button>
              ))}
              <button className="btn small" onClick={randomize}>randomize (seed {seed})</button>
            </div>
          </div>
          <div style={{ maxWidth: 380 }}>
            <p className="small" style={{ marginBottom: 6 }}>
              {live ? (
                <>These inputs are PyTorch fixture case <code>{live.name}</code>. Largest difference between the browser and PyTorch over all 13 tensors: <strong className="mono">{live.worst.toExponential(2)}</strong>.</>
              ) : (
                <>Edited inputs: there is no stored PyTorch result for these exact numbers. The same code path is verified on {report?.cases} fixture cases (button row on the left loads them).</>
              )}
            </p>
            <details className="small">
              <summary style={{ cursor: 'pointer' }}>Parity report per tensor</summary>
              <table className="data" style={{ marginTop: 6 }}>
                <thead><tr><th>Tensor</th><th className="num">max |browser − PyTorch|</th></tr></thead>
                <tbody>
                  {report && TENSOR_NAMES.map((n) => (
                    <tr key={n}><td><code>{n}</code></td><td className="num mono">{report.perTensor[n].toExponential(2)}</td></tr>
                  ))}
                </tbody>
              </table>
              <p className="muted">
                Fixture: float64, PyTorch {fx.meta.torch_version}, {report?.cases} cases. Documented tolerance: {fx.meta.tolerance_abs} absolute.
                Regenerate with <code>{fx.meta.generated_by}</code>.
              </p>
            </details>
          </div>
        </div>
      </div>

      {/* ------------------------------------------------ 3D scene ------ */}
      <h2>The computation in 3D</h2>
      <p>
        Each tensor is a sheet of bars: one row per token, bar height and colour from the value. Step through to watch the
        columns of Q, K and V split into two heads, each head compute its own attention, and the results recombine.
        The panel on the right shows the same tensor with exact values; hover a bar or a cell and its partner lights up.
      </p>
      <HeadSplitScene result={result} tokens={tokens} causal={causal} query={query} head={head} onHead={setHead} />

      {/* -------------------------------------------- full pipeline ------ */}
      <h2>Every step for query “{tokens[i]}”, head {H}</h2>
      <div className="row" style={{ marginBottom: 12 }}>
        <ValueLegend />
        <ValueLegend weights />
        <span className="small muted">Outlined row = the selected query. Click a row label to change it.</span>
      </div>
      <div className="pipe">
        <section className="stage">
          <div className="stage-head">
            <span className="stage-n">1</span>
            <span className="stage-title">Project the inputs into queries, keys and values</span>
            <span className="stage-eq"><M>{r`Q = XW^Q,\quad K = XW^K,\quad V = XW^V`}</M></span>
          </div>
          <div className="stage-body">
            <Matrix {...common} size="compact" values={result.Q} dimCell={(_, c) => headCols(c)} name={<span className="q-ink">Q</span>} shape={`(${T}, ${dM})`} />
            <Matrix {...common} size="compact" values={result.K} dimCell={(_, c) => headCols(c)} name={<span className="k-ink">K</span>} shape={`(${T}, ${dM})`} />
            <Matrix {...common} size="compact" values={result.V} dimCell={(_, c) => headCols(c)} name={<span className="v-ink">V</span>} shape={`(${T}, ${dM})`} />
          </div>
          <p className="stage-note">
            Each <M>W</M> is a fixed <M>{r`${dM} \times ${dM}`}</M> matrix (learned in a real model). Columns {head * dK + 1} to {(head + 1) * dK} are
            head {H}'s share; the other head's columns are faded.
          </p>
          <details className="small" style={{ marginTop: 8 }}>
            <summary style={{ cursor: 'pointer' }}>Show the weight matrices W_Q, W_K, W_V, W_O</summary>
            <div className="stage-body" style={{ marginTop: 8 }}>
              {(['W_Q', 'W_K', 'W_V', 'W_O'] as const).map((n) => (
                <Matrix key={n} size="tiny" values={fx.weights[n]} name={n} shape={`(${dM}, ${dM})`} />
              ))}
            </div>
          </details>
        </section>

        <section className="stage">
          <div className="stage-head">
            <span className="stage-n">2</span>
            <span className="stage-title">Split into heads</span>
            <span className="stage-eq"><M>{r`Q_h = Q[:,\ ${head * dK}{:}${(head + 1) * dK}]`}</M> and likewise for K, V</span>
          </div>
          <div className="stage-body">
            <Matrix {...common} values={hd.Qh} name={<span className="q-ink">Q · head {H}</span>} shape={`(T, d_k) = (${T}, ${dK})`} />
            <Matrix {...common} values={hd.Kh} highlightRow={j} name={<span className="k-ink">K · head {H}</span>} shape={`(${T}, ${dK})`} />
            <Matrix {...common} values={hd.Vh} highlightRow={null} name={<span className="v-ink">V · head {H}</span>} shape={`(${T}, ${dK})`} />
          </div>
        </section>

        <section className="stage">
          <div className="stage-head">
            <span className="stage-n">3</span>
            <span className="stage-title">Raw scores: one dot product per (query, key) pair</span>
            <span className="stage-eq"><M>{r`S = Q_h K_h^{\top},\quad S_{ij} = q_i \cdot k_j`}</M></span>
          </div>
          <div className="stage-body">
            <Matrix {...common} values={hd.raw} colLabels={tokens} highlightCell={[i, j]} onCellClick={(a, b) => { setQuery(a); setKeyTok(b); }} name="Q Kᵀ" shape={`(T, T) = (${T}, ${T})`} />
            <div style={{ minWidth: 0, flex: 1 }}>
              <div className="small muted" style={{ marginBottom: 4 }}>Click any cell to expand its dot product. Selected: query “{tokens[i]}” · key “{tokens[j]}”.</div>
              <div className="arith">
                <span className="q-ink">q<sub>{i}</sub></span> = [{row(hd.Qh, i).map((v) => fmt(v, 3)).join(', ')}]<br />
                <span className="k-ink">k<sub>{j}</sub></span> = [{row(hd.Kh, j).map((v) => fmt(v, 3)).join(', ')}]<br />
                q<sub>{i}</sub> · k<sub>{j}</sub> = {row(hd.Qh, i).map((v, d) => `(${fmt(v, 3)})(${fmt(hd.Kh[j][d], 3)})`).join(' + ')}<br />
                &nbsp;&nbsp;= {row(hd.Qh, i).map((v, d) => fmt(v * hd.Kh[j][d], 3)).join(' + ')} = <strong>{fmt(hd.raw[i][j], 4)}</strong>
              </div>
            </div>
          </div>
        </section>

        <section className="stage">
          <div className="stage-head">
            <span className="stage-n">4</span>
            <span className="stage-title">Scale</span>
            <span className="stage-eq"><M>{r`S / \sqrt{\dk} = S / \sqrt{${dK}} = S / ${fmt(sqrtDk, 0)}`}</M></span>
          </div>
          <div className="stage-body">
            <Matrix {...common} values={hd.scaled} colLabels={tokens} highlightCell={[i, j]} name="Q Kᵀ / √d_k" shape={`(${T}, ${T})`} />
            <div className="arith">{fmt(hd.raw[i][j], 4)} / {fmt(sqrtDk, 0)} = <strong>{fmt(hd.scaled[i][j], 4)}</strong></div>
          </div>
        </section>

        <section className="stage">
          <div className="stage-head">
            <span className="stage-n">5</span>
            <span className="stage-title">Mask {causal ? '(causal: on)' : '(off)'}</span>
            <span className="stage-eq"><M>{r`\tilde S_{ij} = \begin{cases} S_{ij}/\sqrt{\dk} & j \le i \\ -\infty & j > i \end{cases}`}</M> when the mask is on</span>
          </div>
          <div className="stage-body">
            <Matrix {...common} values={hd.masked} colLabels={tokens} name="masked scores" shape={`(${T}, ${T})`} />
            <p className="stage-note" style={{ marginTop: 0 }}>
              {causal
                ? <>Query “{tokens[i]}” (position {i}) may only see positions 0 to {i}: {tokens.filter((_, k) => k <= i).map((t) => `“${t}”`).join(', ')}. The −∞ entries will get weight exactly 0.</>
                : <>With the mask off, nothing changes: this is encoder self-attention, where every token sees the whole sentence.</>}
            </p>
          </div>
        </section>

        <section className="stage">
          <div className="stage-head">
            <span className="stage-n">6</span>
            <span className="stage-title">Softmax along each row (over keys)</span>
            <span className="stage-eq"><M>{r`w_{ij} = \frac{e^{\tilde S_{ij}}}{\sum_{j'} e^{\tilde S_{ij'}}}`}</M></span>
          </div>
          <div className="stage-body">
            <Matrix {...common} values={hd.weights} colLabels={tokens} scale="weights" name="attention weights" shape={`(${T}, ${T})`} />
            <div style={{ minWidth: 280, flex: 1 }}>
              <div className="arith" style={{ marginBottom: 8 }}>
                row {i}: exp → [{expRow.map((e) => fmt(e, 3)).join(', ')}], sum = {fmt(expSum, 3)}<br />
                w<sub>{i}</sub> = [{hd.weights[i].map((w) => fmt(w, 4)).join(', ')}], sum = {fmt(hd.weights[i].reduce((a, b) => a + b, 0), 4)}
              </div>
              {tokens.map((t, k) => (
                <div className="bar-row" key={k} style={{ opacity: visibleKeys[k] ? 1 : 0.4 }}>
                  <span>{t}</span>
                  <div className="bar-track"><div className="bar-fill" style={{ width: `${hd.weights[i][k] * 100}%` }} /></div>
                  <span className="mono" style={{ textAlign: 'right' }}>{fmt(hd.weights[i][k] * 100, 1)}%</span>
                </div>
              ))}
            </div>
          </div>
          <p className="stage-note">Each row is a probability distribution over the keys. Columns do <em>not</em> sum to 1.</p>
        </section>

        <section className="stage">
          <div className="stage-head">
            <span className="stage-n">7</span>
            <span className="stage-title">Weighted sum of the values</span>
            <span className="stage-eq"><M>{r`\text{out}_i = \sum_j w_{ij}\, v_j`}</M></span>
          </div>
          <div className="stage-body">
            <div className="table-scroll">
              <table className="data mono" style={{ fontSize: 12.5, width: 'auto' }}>
                <thead>
                  <tr><th>key j</th><th className="num">w<sub>{i}j</sub></th><th>× v<sub>j</sub></th><th>= contribution</th></tr>
                </thead>
                <tbody>
                  {tokens.map((t, k) => (
                    <tr key={k} style={{ opacity: visibleKeys[k] ? 1 : 0.4 }}>
                      <td style={{ fontFamily: 'var(--sans)' }}>{t}</td>
                      <td className="num">{fmt(hd.weights[i][k], 4)}</td>
                      <td>[{hd.Vh[k].map((v) => fmt(v, 3)).join(', ')}]</td>
                      <td>[{hd.Vh[k].map((v) => fmt(v * hd.weights[i][k], 3)).join(', ')}]</td>
                    </tr>
                  ))}
                  <tr>
                    <td colSpan={3} style={{ fontFamily: 'var(--sans)', fontWeight: 650 }}>sum = head {H} output for “{tokens[i]}”</td>
                    <td><strong>[{hd.headOut[i].map((v) => fmt(v, 3)).join(', ')}]</strong></td>
                  </tr>
                </tbody>
              </table>
            </div>
            <Matrix {...common} values={hd.headOut} name={`head ${H} output`} shape={`(T, d_k) = (${T}, ${dK})`} />
          </div>
        </section>

        <section className="stage">
          <div className="stage-head">
            <span className="stage-n">8</span>
            <span className="stage-title">Concatenate the heads, then project</span>
            <span className="stage-eq"><M>{r`\text{MultiHead}(X) = \text{Concat}(\text{head}_1, \text{head}_2)\, W^O`}</M></span>
          </div>
          <div className="stage-body">
            <Matrix {...common} size="compact" values={result.concat} dimCell={(_, c) => headCols(c)} name="Concat" shape={`(${T}, ${dM})`} />
            <Matrix {...common} size="compact" values={result.output} name="output" shape={`(T, d_model) = (${T}, ${dM})`} />
          </div>
          <p className="stage-note">
            Output row for “{tokens[i]}”, full precision: <span className="mono">[{result.output[i].map((v) => exact(v)).join(', ')}]</span>
          </p>
        </section>
      </div>

      <MB>{r`\Attn(Q, K, V) = \softmax\!\left(\frac{QK^{\top}}{\sqrt{\dk}}\right)V`}</MB>
    </div>
  );
}
