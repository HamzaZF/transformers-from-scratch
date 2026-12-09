// 3D scene: activations traced through one decoder block.
// Two modes built from two PyTorch traces:
//   "2017": a decoder layer of the paper's translation model (post-norm, three sub-layers)
//   "gpt":  a block of the course's decoder-only language model (pre-norm, two sub-layers)
// The residual stream is the left column; sub-layer branches leave to the right and rejoin.
import { initialStep } from '../lib/url';
import { type ReactNode, useMemo, useState } from 'react';
import { Matrix } from '../components/Matrix';
import { M, r } from '../components/Tex';
import type { Mat } from '../lib/attention';
import { type GptBlockTrace, type TranslationTrace, meanOverHeads } from '../lib/trace';
import { StepScene, type StepInfo } from '../three/StepScene';
import type { LinkSpec, SceneSpec, SheetSpec } from '../three/spec';
import { SyncMatrix, useSync } from '../three/sync';

const CELL = 0.5;
const LEVEL = 3.7;
const X = { stream: 0, branch: 11 };
const WIDTH = 8; // every (T, d_model) sheet is drawn this wide

type Head = 'mean' | number;
type Col = keyof typeof X;
const pick = (w: Mat[], head: Head): Mat => (head === 'mean' ? meanOverHeads(w) : w[head]);

interface Node {
  id: string;
  col: Col;
  level: number;
  label: string;
  title: string;
  values: Mat;
  rows: string[];
  caption: ReactNode;
  /** Plain data-flow lines into this node. `skip` marks the residual connection. */
  flows?: { from: string; skip?: boolean }[];
  attn?: { from: string; w: Mat[]; keys: string[]; name: string };
  /** A node that appears together with this one (the encoder memory for cross-attention). */
  bring?: Node;
}

function nodes2017(tr: TranslationTrace, layer: number): Node[] {
  const ex = tr.example;
  const L = ex.decoder.layers[layer];
  const rows = ex.tgt_in_tokens;
  const memory: Node = {
    id: 'mem', col: 'branch', level: 4, label: 'encoder memory', title: '', values: ex.memory, rows: ex.src_tokens, caption: null,
  };
  return [
    { id: 'x', col: 'stream', level: 0, label: 'x: input to the layer', title: 'Input: the residual stream', values: L.x_in, rows,
      caption: <>One vector per target position. For layer 1 this is embedding + positional encoding; for later layers it is the previous layer's output. Shape <M>{r`(T, \dm)`}</M>.</> },
    { id: 'a', col: 'branch', level: 1, label: 'a = MaskedSelfAttn(x)', title: 'Sub-layer 1: masked self-attention', values: L.self_out, rows,
      attn: { from: 'x', w: L.self_w, keys: rows, name: 'masked self-attention weights' },
      caption: <>Queries, keys and values are all projections of <M>x</M>. The causal mask lets position <M>t</M> read positions <M>{r`\le t`}</M> only. The branch output <M>a</M> has the same shape as <M>x</M>.</> },
    { id: 'r1', col: 'stream', level: 2, label: 'x + a', title: 'Residual add', values: L.resid1, rows, flows: [{ from: 'x', skip: true }, { from: 'a' }],
      caption: <>The branch is <em>added</em> to the stream, it does not replace it: <M>{r`x + a`}</M>. The curved line on the left is the skip connection that carries <M>x</M> around the sub-layer.</> },
    { id: 'n1', col: 'stream', level: 3, label: 'LayerNorm(x + a)', title: 'Layer norm (post-norm)', values: L.norm1, rows, flows: [{ from: 'r1' }],
      caption: <>The paper normalises <em>after</em> the addition: <M>{r`y_1 = \LN(x + a)`}</M>. Each row is shifted and scaled to mean 0 and variance 1, then multiplied by a learned gain and shifted by a learned bias.</> },
    { id: 'c', col: 'branch', level: 5, label: 'c = CrossAttn(y₁, memory)', title: 'Sub-layer 2: encoder-decoder attention', values: L.cross_out, rows, bring: memory, flows: [{ from: 'n1' }],
      attn: { from: 'mem', w: L.cross_w, keys: ex.src_tokens, name: 'cross-attention weights' },
      caption: <>Queries come from the stream <M>y_1</M>; keys and values come from the encoder memory (the sheet just below, entering from outside the layer), which is the same for every decoder layer. Weights are <M>{r`(T, S)`}</M>.</> },
    { id: 'r2', col: 'stream', level: 6, label: 'y₁ + c', title: 'Residual add', values: L.resid2, rows, flows: [{ from: 'n1', skip: true }, { from: 'c' }],
      caption: <>Source information enters the target stream by addition: <M>{r`y_1 + c`}</M>.</> },
    { id: 'n2', col: 'stream', level: 7, label: 'LayerNorm(y₁ + c)', title: 'Layer norm', values: L.norm2, rows, flows: [{ from: 'r2' }],
      caption: <><M>{r`y_2 = \LN(y_1 + c)`}</M></> },
    { id: 'h', col: 'branch', level: 8, label: 'max(0, y₂W₁ + b₁)', title: 'Sub-layer 3: feed-forward, hidden layer', values: L.ffn_hidden, rows, flows: [{ from: 'n2' }],
      caption: <>Each position is expanded to <M>{r`\dff = ${L.ffn_hidden[0].length}`}</M> numbers and passed through ReLU, so every entry is <M>{r`\ge 0`}</M> (many are exactly 0).</> },
    { id: 'f', col: 'branch', level: 9, label: 'f = FFN(y₂)', title: 'Feed-forward output', values: L.ffn_out, rows, flows: [{ from: 'h' }],
      caption: <>A second linear layer projects back to <M>{r`\dm`}</M>: <M>{r`f = \max(0,\, y_2 W_1 + b_1)\, W_2 + b_2`}</M>.</> },
    { id: 'r3', col: 'stream', level: 10, label: 'y₂ + f', title: 'Residual add', values: L.resid3, rows, flows: [{ from: 'n2', skip: true }, { from: 'f' }],
      caption: <><M>{r`y_2 + f`}</M></> },
    { id: 'n3', col: 'stream', level: 11, label: 'LayerNorm(y₂ + f): layer output', title: 'Layer norm: the layer output', values: L.norm3, rows, flows: [{ from: 'r3' }],
      caption: <><M>{r`y_3 = \LN(y_2 + f)`}</M> is handed to the next decoder layer, or to the final linear layer.</> },
  ];
}

function nodesGpt(tr: GptBlockTrace): Node[] {
  const rows = tr.tokens.map((t) => (t === ' ' ? '␣' : t === '\n' ? '⏎' : t));
  return [
    { id: 'x', col: 'stream', level: 0, label: 'x: residual stream', title: 'Input: the residual stream', values: tr.x_in, rows,
      caption: <>Token embedding + learned position embedding (for the first block), one row per character of the prompt “{tr.prompt}”. Shape <M>{r`(T, \dm) = (${tr.x_in.length}, ${tr.x_in[0].length})`}</M>.</> },
    { id: 'n1', col: 'branch', level: 0, label: 'LayerNorm₁(x)', title: 'Pre-norm: normalise the branch input', values: tr.ln1, rows, flows: [{ from: 'x' }],
      caption: <>GPT-2 moved the layer norm to the <em>input</em> of each sub-layer. The stream itself is left untouched; only the copy that enters the branch is normalised.</> },
    { id: 'a', col: 'branch', level: 1, label: 'a = CausalSelfAttn(LN₁(x))', title: 'Sub-layer 1: causal self-attention', values: tr.attn_out, rows,
      attn: { from: 'n1', w: tr.attn_w, keys: rows, name: 'causal self-attention weights' },
      caption: <>Exactly the masked self-attention of the 2017 decoder. There is no encoder, so there is nothing to cross-attend to: this is the block's only attention.</> },
    { id: 'r1', col: 'stream', level: 2, label: 'x + a', title: 'Residual add', values: tr.resid1, rows, flows: [{ from: 'x', skip: true }, { from: 'a' }],
      caption: <><M>{r`x \leftarrow x + a`}</M>. No layer norm follows: the residual stream runs from the embedding to the final layer norm as a plain sum of branch outputs.</> },
    { id: 'n2', col: 'branch', level: 2, label: 'LayerNorm₂(x)', title: 'Pre-norm before the MLP', values: tr.ln2, rows, flows: [{ from: 'r1' }],
      caption: <>Again only the branch input is normalised.</> },
    { id: 'h', col: 'branch', level: 3, label: 'GELU(LN₂(x) W₁ + b₁)', title: 'Sub-layer 2: MLP hidden layer', values: tr.mlp_hidden, rows, flows: [{ from: 'n2' }],
      caption: <>Expansion to <M>{r`4\,\dm = ${tr.mlp_hidden[0].length}`}</M> with a GELU instead of the paper's ReLU: small negative values survive.</> },
    { id: 'm', col: 'branch', level: 4, label: 'm = MLP(LN₂(x))', title: 'MLP output', values: tr.mlp_out, rows, flows: [{ from: 'h' }],
      caption: <>Projection back to <M>{r`\dm`}</M>.</> },
    { id: 'r2', col: 'stream', level: 5, label: 'x + m: block output', title: 'Residual add: the block output', values: tr.resid2, rows, flows: [{ from: 'r1', skip: true }, { from: 'm' }],
      caption: <><M>{r`x \leftarrow x + m`}</M> goes to the next block. After the last block, one final layer norm and the output projection produce the logits.</> },
  ];
}

function buildSpec(nodes: Node[], head: Head): SceneSpec {
  const sheets: SheetSpec[] = [];
  const links: LinkSpec[] = [];
  const focus: string[][] = [];
  const rowFocus: string[][] = [];
  const zoom: number[] = [];
  const colOf = new Map<string, Col>();
  const add = (n: Node, step: number) => {
    const cols = n.values[0].length;
    colOf.set(n.id, n.col);
    sheets.push({
      id: n.id, label: n.label, shape: `(${n.values.length}, ${cols})`, layout: 'rowsZ', cell: CELL,
      colCell: Math.min(CELL, (cols > 2 * 64 ? 10 : WIDTH) / cols), labelSide: 'top', rowLabels: n.rows,
      showRowLabels: n.col === 'stream' ? 'left' : 'right',
      frames: [{ at: step, values: n.values }], keys: [{ at: step, pos: [X[n.col], n.level * LEVEL, 0] }],
    });
  };
  nodes.forEach((n, step) => {
    add(n, step);
    if (n.bring) add(n.bring, step);
    const f = [n.id];
    for (const fl of n.flows ?? []) {
      f.push(fl.from);
      const leftward = X[colOf.get(fl.from)!] > X[n.col];
      if (fl.skip) links.push({ from: fl.from, to: n.id, at: step, fromEdge: -1, toEdge: -1, bow: [-2.2, 0, 0] });
      else if (colOf.get(fl.from) === n.col) links.push({ from: fl.from, to: n.id, at: step, fromEdge: -1, toEdge: -1 });
      else links.push({ from: fl.from, to: n.id, at: step, fromEdge: leftward ? -1 : 1, toEdge: leftward ? 1 : -1 });
    }
    if (n.attn) {
      f.push(n.attn.from);
      const same = colOf.get(n.attn.from) === n.col;
      pick(n.attn.w, head).forEach((row, q) => row.forEach((weight, k) => {
        links.push({
          from: n.attn!.from, to: n.id, at: step, until: step, kind: 'attn', fromRow: k, toRow: q, weight,
          // inside the branch column the arcs hug its right edge; from the stream they cross the gap
          fromEdge: 1, toEdge: same ? 1 : -1, bow: same ? [1.8, 0, 0] : [0, 0.8, 0],
        });
      }));
    }
    focus.push(f);
    rowFocus.push([n.id]);
    zoom.push(n.bring ? 1.7 : n.flows?.some((x) => colOf.get(x.from) !== n.col) || n.attn ? 1.25 : 0.85);
  });
  return { sheets, links, focus, rowFocus, zoom, cameraOffset: [-4, 11.5, 15] };
}

interface Props {
  translation: TranslationTrace;
  gpt: GptBlockTrace | null;
  initialMode?: '2017' | 'gpt';
}

export function DecoderBlockScene({ translation, gpt, initialMode = '2017' }: Props) {
  const [mode, setMode] = useState<'2017' | 'gpt'>(gpt ? initialMode : '2017');
  const [layer, setLayer] = useState(0);
  const [head, setHead] = useState<Head>('mean');
  const [step, setStep] = useState(initialStep);
  const [query, setQuery] = useState<number | null>(null);
  const sync = useSync();

  const nodes = useMemo(() => (mode === 'gpt' && gpt ? nodesGpt(gpt) : nodes2017(translation, layer)), [mode, gpt, translation, layer]);
  const spec = useMemo(() => buildSpec(nodes, head), [nodes, head]);
  const nHeads = mode === 'gpt' && gpt ? gpt.attn_w.length : translation.config.n_heads;
  const rows = nodes[0].rows;
  const wide = nodes[0].values[0].length > 24;

  const steps: StepInfo[] = nodes.map((n) => ({
    title: n.title,
    caption: n.caption,
    panel: (
      <>
        {n.attn && (
          <Matrix
            values={pick(n.attn.w, head)} scale="weights" size={n.attn.keys.length > 8 ? 'tiny' : 'compact'} highlightRow={query}
            rowLabels={n.rows} colLabels={n.attn.keys} onRowClick={setQuery}
            name={`${n.attn.name} (${head === 'mean' ? 'mean of heads' : `head ${head + 1}`})`}
            shape={`(queries, keys) = (${n.attn.w[0].length}, ${n.attn.w[0][0].length})`}
          />
        )}
        {n.bring && <SyncMatrix sheet={n.bring.id} sync={sync} values={n.bring.values} size="tiny" rowLabels={n.bring.rows} name={n.bring.label} shape={`(${n.bring.values.length}, ${n.bring.values[0].length})`} />}
        <SyncMatrix sheet={n.id} sync={sync} values={n.values} size="tiny" rowLabels={n.rows} highlightRow={query} name={n.label} shape={`(${n.values.length}, ${n.values[0].length})`} />
        {wide && <p className="small muted">Scroll the matrix sideways to read all {n.values[0].length} columns.</p>}
      </>
    ),
  }));

  const switchMode = (m: '2017' | 'gpt') => {
    setMode(m);
    setStep(0);
    setQuery(null);
    setHead('mean');
  };

  return (
    <div>
      <div className="lab-controls" style={{ marginBottom: 12 }}>
        <div>
          <div className="label">Block</div>
          <div className="seg" style={{ marginTop: 4 }}>
            <button aria-pressed={mode === '2017'} onClick={() => switchMode('2017')}>2017 decoder layer (post-norm)</button>
            <button aria-pressed={mode === 'gpt'} disabled={!gpt} title={gpt ? '' : 'Run the char_smoke training and python -m tfs.gpt.trace to enable'} onClick={() => switchMode('gpt')}>GPT block (pre-norm)</button>
          </div>
        </div>
        {mode === '2017' && (
          <div>
            <div className="label">Decoder layer</div>
            <div className="seg" style={{ marginTop: 4 }}>
              {translation.example.decoder.layers.map((_, l) => (
                <button key={l} aria-pressed={layer === l} onClick={() => setLayer(l)}>{l + 1}</button>
              ))}
            </div>
          </div>
        )}
        <div>
          <div className="label">Attention head</div>
          <div className="seg" style={{ marginTop: 4 }}>
            <button aria-pressed={head === 'mean'} onClick={() => setHead('mean')}>Mean</button>
            {Array.from({ length: nHeads }, (_, h) => (
              <button key={h} aria-pressed={head === h} onClick={() => setHead(h)}>{h + 1}</button>
            ))}
          </div>
        </div>
        <div>
          <div className="label">Query position (arcs shown for)</div>
          <div className="row" style={{ marginTop: 4, gap: 6 }}>
            <button className="token-chip" aria-pressed={query === null} onClick={() => setQuery(null)}>all</button>
            {rows.map((t, i) => (
              <button key={i} className="token-chip" aria-pressed={query === i} onClick={() => setQuery(i)}>{t} <small>{i}</small></button>
            ))}
          </div>
        </div>
      </div>
      <StepScene
        key={mode}
        ariaLabel="3D view of activations flowing through a decoder block"
        spec={spec} steps={steps} step={Math.min(step, steps.length - 1)} onStep={setStep} height={520}
        selectedRow={query} highlight={sync.from2d} onHover={sync.onHover3d}
      />
    </div>
  );
}
