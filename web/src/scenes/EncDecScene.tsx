// 3D scene: the full encoder-decoder data flow for one translation.
// Every sheet holds the real activations of the trained toy translator
// (web/public/fixtures/translation_trace.json, exported by tfs/paper/trace.py).
import { initialStep } from '../lib/url';
import { type ReactNode, useMemo, useState } from 'react';
import { Matrix } from '../components/Matrix';
import { M, r } from '../components/Tex';
import type { Mat } from '../lib/attention';
import { fmt } from '../lib/format';
import { type TranslationTrace, meanOverHeads } from '../lib/trace';
import { StepScene, type StepInfo } from '../three/StepScene';
import type { LinkSpec, SceneSpec, SheetSpec } from '../three/spec';
import { SyncMatrix, useSync } from '../three/sync';

const CELL = 0.5;
const LEVEL = 3.7; // vertical distance between consecutive stages
const XE = -6.2; // encoder tower
const XD = 6.2; // decoder tower

type Head = 'mean' | number;
const pick = (w: Mat[], head: Head): Mat => (head === 'mean' ? meanOverHeads(w) : w[head]);

interface Stage {
  id: string;
  side: 'enc' | 'dec';
  title: string;
  label: string;
  values: Mat;
  level: number;
  /** Attention feeding this stage: weights[query][key], read from sheet `from`. */
  attn?: { from: string; w: Mat[]; kind: 'self' | 'masked' | 'cross' };
  wide?: boolean;
  scale?: 'weights';
  caption: ReactNode;
}

function stages(tr: TranslationTrace): Stage[] {
  const ex = tr.example;
  const d = tr.config.d_model;
  const out: Stage[] = [];
  out.push({
    id: 'E0', side: 'enc', level: 0, title: 'Source tokens → embeddings', label: 'source embedding × √d_model', values: ex.encoder.tok_emb,
    caption: <>Each source token id selects a row of the embedding matrix <M>E</M>; the row is multiplied by <M>{r`\sqrt{\dm} = ${fmt(Math.sqrt(d), 0)}`}</M>. Shape <M>{r`(S, \dm) = (${ex.src_tokens.length}, ${d})`}</M>.</>,
  });
  out.push({
    id: 'E1', side: 'enc', level: 1, title: 'Add positional encoding', label: '+ positional encoding', values: ex.encoder.x0,
    caption: <>The sinusoid <M>{r`PE_{pos}`}</M> is added to row <M>pos</M>. From here on, a vector says both <em>which</em> token it is and <em>where</em> it stands.</>,
  });
  let prev = 'E1';
  let level = 2;
  ex.encoder.layers.forEach((L, l) => {
    out.push({
      id: `Ea${l}`, side: 'enc', level: level++, title: `Encoder layer ${l + 1}: self-attention`, label: `enc ${l + 1} · self-attention + add & norm`, values: L.norm1,
      attn: { from: prev, w: L.self_w, kind: 'self' },
      caption: <>Every source token attends to <em>all</em> source tokens (only padding is masked). Output: <M>{r`\LN(x + \text{MultiHead}(x, x, x))`}</M>. The arcs show who reads from whom.</>,
    });
    out.push({
      id: `Ef${l}`, side: 'enc', level: level++, title: `Encoder layer ${l + 1}: feed-forward`, label: `enc ${l + 1} · feed-forward + add & norm`, values: L.norm2,
      caption: <>The same two-layer network is applied to each position on its own: <M>{r`\LN(z + \text{FFN}(z))`}</M>. No information moves between tokens here.{l === ex.encoder.layers.length - 1 && <> This is the encoder's final output, the <strong>memory</strong> that every decoder layer will read.</>}</>,
    });
    prev = `Ef${l}`;
  });
  const memory = prev;
  out.push({
    id: 'D0', side: 'dec', level: 0, title: 'Shifted target tokens → embeddings', label: 'target embedding × √d_model (shifted right)', values: ex.decoder.tok_emb,
    caption: <>The decoder reads the target shifted right by one: <code>{ex.tgt_in_tokens.join(' ')}</code>. At position <M>t</M> it has seen tokens <M>{r`\le t`}</M> and must predict token <M>t+1</M>. Same embedding matrix <M>E</M> as the encoder.</>,
  });
  out.push({
    id: 'D1', side: 'dec', level: 1, title: 'Add positional encoding', label: '+ positional encoding', values: ex.decoder.y0,
    caption: <>The same sinusoids, indexed by target position.</>,
  });
  prev = 'D1';
  level = 2;
  ex.decoder.layers.forEach((L, l) => {
    out.push({
      id: `Ds${l}`, side: 'dec', level: level++, title: `Decoder layer ${l + 1}: masked self-attention`, label: `dec ${l + 1} · masked self-attention + add & norm`, values: L.norm1,
      attn: { from: prev, w: L.self_w, kind: 'masked' },
      caption: <>Target positions attend to each other, but the causal mask removes every arc that would point to a later position. Position <M>t</M> reads positions <M>{r`0..t`}</M> only.</>,
    });
    out.push({
      id: `Dc${l}`, side: 'dec', level: level++, title: `Decoder layer ${l + 1}: cross-attention`, label: `dec ${l + 1} · cross-attention + add & norm`, values: L.norm2,
      attn: { from: memory, w: L.cross_w, kind: 'cross' },
      caption: <>Queries come from the decoder; keys and values come from the encoder <strong>memory</strong>. This is where the translation looks at the source sentence. Weights have shape <M>{r`(T, S)`}</M>.</>,
    });
    out.push({
      id: `Df${l}`, side: 'dec', level: level++, title: `Decoder layer ${l + 1}: feed-forward`, label: `dec ${l + 1} · feed-forward + add & norm`, values: L.norm3,
      caption: <>Position-wise feed-forward network, residual connection, layer norm.</>,
    });
    prev = `Df${l}`;
  });
  out.push({
    id: 'LOG', side: 'dec', level: level++, wide: true, title: 'Linear layer: logits', label: 'logits = h Eᵀ', values: ex.logits,
    caption: <>Each final decoder vector is compared with every row of the shared embedding matrix: <M>{r`\text{logits} = h\,E^{\top}`}</M>, shape <M>{r`(T, V) = (${ex.logits.length}, ${ex.logits[0].length})`}</M>. One raw score per vocabulary entry.</>,
  });
  out.push({
    id: 'PROB', side: 'dec', level: level++, wide: true, scale: 'weights', title: 'Softmax: next-token probabilities', label: 'softmax(logits)', values: ex.probs,
    caption: <>A softmax over the vocabulary axis turns row <M>t</M> into the distribution of token <M>t+1</M>. Training compares it with the label row; decoding picks from it.</>,
  });
  return out;
}

function buildSpec(tr: TranslationTrace, st: Stage[], head: Head): SceneSpec {
  const ex = tr.example;
  const sheets: SheetSpec[] = [];
  const links: LinkSpec[] = [];
  const focus: string[][] = [];
  const rowFocus: string[][] = [];
  const zoom: number[] = [];
  st.forEach((s, step) => {
    const enc = s.side === 'enc';
    const tokens = enc ? ex.src_tokens : ex.tgt_in_tokens;
    const cols = s.values[0].length;
    sheets.push({
      id: s.id, label: s.label, shape: `(${s.values.length}, ${cols})`, scale: s.scale, layout: 'rowsZ', cell: CELL,
      colCell: s.wide ? Math.min(CELL, 14 / cols) : CELL, labelSide: 'top', rowLabels: tokens, showRowLabels: enc ? 'left' : 'right',
      frames: [{ at: step, values: s.values }], keys: [{ at: step, pos: [enc ? XE : XD + (s.wide ? 3 : 0), s.level * LEVEL, 0] }],
    });
    const f = [s.id];
    if (s.attn) {
      f.push(s.attn.from);
      const w = pick(s.attn.w, head);
      const cross = s.attn.kind === 'cross';
      w.forEach((row, q) => row.forEach((weight, k) => {
        links.push({
          from: s.attn!.from, to: s.id, at: step, until: step, kind: 'attn', fromRow: k, toRow: q, weight,
          fromEdge: cross || enc ? 1 : -1, toEdge: cross || !enc ? -1 : 1, bow: cross ? [0, 1.2, 0] : [enc ? 1.5 : -1.5, 0, 0],
        });
      }));
    }
    focus.push(f);
    rowFocus.push([s.id]);
    zoom.push(s.attn?.kind === 'cross' ? 1.75 : s.wide ? 1.3 : s.attn ? 0.9 : 0.75);
  });
  return { sheets, links, focus, rowFocus, zoom, cameraOffset: [-4, 11.5, 15] };
}

export function EncDecScene({ trace }: { trace: TranslationTrace }) {
  const [step, setStep] = useState(initialStep);
  const [head, setHead] = useState<Head>('mean');
  const [srcQ, setSrcQ] = useState<number | null>(null);
  const [tgtQ, setTgtQ] = useState<number | null>(2);
  const sync = useSync();
  const ex = trace.example;
  const st = useMemo(() => stages(trace), [trace]);
  const spec = useMemo(() => buildSpec(trace, st, head), [trace, st, head]);
  const cur = st[Math.min(step, st.length - 1)];
  const enc = cur.side === 'enc';
  const query = enc ? srcQ : tgtQ;
  const tokens = enc ? ex.src_tokens : ex.tgt_in_tokens;

  const steps: StepInfo[] = st.map((s) => {
    const rows = s.side === 'enc' ? ex.src_tokens : ex.tgt_in_tokens;
    const q = s.side === 'enc' ? srcQ : tgtQ;
    let panel: ReactNode;
    if (s.id === 'PROB' || s.id === 'LOG') {
      panel = (
        <div className="table-scroll">
          <table className="data" style={{ fontSize: 13 }}>
            <thead><tr><th>t</th><th>decoder has read</th><th>top predictions for token t+1</th><th>label</th><th className="num">loss</th></tr></thead>
            <tbody>
              {ex.top.map((top, t) => (
                <tr key={t} style={{ fontWeight: q === t ? 650 : 400 }}>
                  <td className="mono">{t}</td>
                  <td className="mono">{ex.tgt_in_tokens.slice(0, t + 1).join(' ')}</td>
                  <td className="mono">{top.slice(0, 3).map((x) => `${x.token} ${fmt(x.p * 100, 1)}%`).join(' · ')}</td>
                  <td className="mono">{ex.label_tokens[t]}</td>
                  <td className="num mono">{fmt(ex.loss_per_position[t], 3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="small muted">
            The sheet in 3D is the full {s.id === 'LOG' ? 'logit' : 'probability'} matrix, {ex.logits.length} × {ex.logits[0].length}; hover a bar to read any entry.
            Loss per position is <M>{r`-\ln p(\text{label})`}</M>.
          </p>
        </div>
      );
    } else {
      panel = (
        <>
          {s.attn && (
            <Matrix
              values={pick(s.attn.w, head)} scale="weights" size="compact" highlightRow={q}
              rowLabels={rows} colLabels={s.attn.kind === 'cross' ? ex.src_tokens : rows}
              name={`${s.attn.kind === 'cross' ? 'cross-attention' : s.attn.kind === 'masked' ? 'masked self-attention' : 'self-attention'} weights (${head === 'mean' ? 'mean of heads' : `head ${head + 1}`})`}
              shape={`(queries, keys) = (${s.attn.w[0].length}, ${s.attn.w[0][0].length})`}
              onRowClick={(i) => (s.side === 'enc' ? setSrcQ(i) : setTgtQ(i))}
            />
          )}
          <SyncMatrix sheet={s.id} sync={sync} values={s.values} size="tiny" rowLabels={rows} highlightRow={q} name={s.label} shape={`(${s.values.length}, ${s.values[0].length})`} />
        </>
      );
    }
    return { title: s.title, caption: s.caption, panel };
  });

  return (
    <div>
      <div className="lab-controls" style={{ marginBottom: 12 }}>
        <div>
          <div className="label">{enc ? 'Source' : 'Target'} query token (arcs shown for)</div>
          <div className="row" style={{ marginTop: 4 }}>
            <button className="token-chip" aria-pressed={query === null} onClick={() => (enc ? setSrcQ(null) : setTgtQ(null))}>all</button>
            {tokens.map((t, i) => (
              <button key={i} className="token-chip" aria-pressed={query === i} onClick={() => (enc ? setSrcQ(i) : setTgtQ(i))}>
                {t} <small>{i}</small>
              </button>
            ))}
          </div>
        </div>
        <div>
          <div className="label">Attention head</div>
          <div className="seg" style={{ marginTop: 4 }}>
            <button aria-pressed={head === 'mean'} onClick={() => setHead('mean')}>Mean</button>
            {ex.encoder.layers[0].self_w.map((_, h) => (
              <button key={h} aria-pressed={head === h} onClick={() => setHead(h)}>Head {h + 1}</button>
            ))}
          </div>
        </div>
      </div>
      <StepScene
        ariaLabel="3D view of the encoder-decoder data flow"
        spec={spec} steps={steps} step={step} onStep={setStep} height={520}
        selectedRow={query} highlight={sync.from2d} onHover={sync.onHover3d}
      />
    </div>
  );
}
