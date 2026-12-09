// 3D scene: splitting Q, K, V into heads, attending per head, recombining.
// Every bar is a number from computeAttention(); nothing is drawn by hand.
import { initialStep } from '../lib/url';
import { useMemo, useState } from 'react';
import { M, r } from '../components/Tex';
import type { AttentionResult } from '../lib/attention';
import { fmt } from '../lib/format';
import { StepScene, type StepInfo } from '../three/StepScene';
import type { LinkSpec, SceneSpec, SheetSpec, Vec3 } from '../three/spec';
import { SyncMatrix, useSync } from '../three/sync';

// Layout: the pipeline runs left to right along x; each head lives on its own
// floor (y). Nothing is stacked in depth, so no sheet hides another.
const FLOOR = 3.6; // vertical gap between the two heads
const LANE: Record<'Q' | 'K' | 'V', number> = { Q: 6.5, K: 11.5, V: 16.5 };
const X_SCORES = 22.5;
const X_OUT = 27.5;
const X_CONCAT = 33;
const X_FINAL = 39;

function buildSpec(res: AttentionResult, tokens: string[], causal: boolean): SceneSpec {
  const sheets: SheetSpec[] = [];
  const links: LinkSpec[] = [];
  const nH = res.heads.length;
  const base = { layout: 'rowsZ' as const, labelSide: 'top' as const, rowLabels: tokens };
  const T = tokens.length;
  const dK = res.dK;
  const half = dK * 0.25; // half the width of one head's block (cell = 0.5)
  const over: Vec3 = [0, 2.2, 0]; // long links arc over the sheets in between

  sheets.push({ ...base, id: 'X', label: 'X', shape: `(${T}, ${dK * nH})`, frames: [{ at: 0, values: res.X }], keys: [{ at: 0, pos: [0, 0, 0] }] });

  for (let h = 0; h < nH; h++) {
    const y = h * FLOOR;
    const dx = (2 * h - (nH - 1)) * half; // -1 for head 1, +1 for head 2
    for (const name of ['Q', 'K', 'V'] as const) {
      const values = name === 'Q' ? res.heads[h].Qh : name === 'K' ? res.heads[h].Kh : res.heads[h].Vh;
      // step 1: the halves sit side by side as one (T, d_model) matrix; step 2: head h lifts to its own floor
      sheets.push({
        ...base, id: `${name}${h}`, label: `${name} · head ${h + 1}`, shape: `(${T}, ${dK})`, accent: name.toLowerCase() as 'q' | 'k' | 'v',
        frames: [{ at: 1, values, label: h === 0 ? `${name} = X W_${name}` : ' ', shape: h === 0 ? `(${T}, ${dK * nH})` : '' }, { at: 2, values, label: `${name} · head ${h + 1}`, shape: `(${T}, ${dK})` }],
        keys: [{ at: 1, pos: [LANE[name] + dx, 0, 0] }, { at: 2, pos: [LANE[name] + dx, y, 0] }],
      });
      if (h === 0) links.push({ from: 'X', to: `${name}0`, at: 1, until: 1, bow: name === 'Q' ? [0, 0, 0] : over });
    }
    const hd = res.heads[h];
    sheets.push({
      ...base, id: `S${h}`, label: `scores · head ${h + 1}`, shape: `(${T}, ${T})`,
      frames: [
        { at: 3, values: hd.raw, label: `Q Kᵀ · head ${h + 1}` },
        { at: 4, values: hd.scaled, label: `Q Kᵀ / √d_k · head ${h + 1}` },
        { at: 5, values: hd.masked, label: `${causal ? 'masked' : 'unmasked'} scores · head ${h + 1}` },
        { at: 6, values: hd.weights, label: `weights · head ${h + 1}`, scale: 'weights' },
      ],
      keys: [{ at: 3, pos: [X_SCORES + dx, y, 0] }],
    });
    links.push({ from: `Q${h}`, to: `S${h}`, at: 3, until: 6, bow: over }, { from: `K${h}`, to: `S${h}`, at: 3, until: 6, bow: over });
    sheets.push({
      ...base, id: `O${h}`, label: `head ${h + 1} output`, shape: `(${T}, ${dK})`,
      frames: [{ at: 7, values: hd.headOut }, { at: 8, values: hd.headOut, label: h === 0 ? 'Concat(head 1, head 2)' : ' ', shape: h === 0 ? `(${T}, ${dK * nH})` : '' }],
      keys: [{ at: 7, pos: [X_OUT + dx, y, 0] }, { at: 8, pos: [X_CONCAT + dx, 0, 0] }],
    });
    links.push({ from: `S${h}`, to: `O${h}`, at: 7, until: 7 }, { from: `V${h}`, to: `O${h}`, at: 7, until: 7, bow: over });
  }
  links.push({ from: 'O0', to: 'Y', at: 9 });
  sheets.push({ ...base, id: 'Y', label: 'output = Concat · W_O', shape: `(${T}, ${dK * nH})`, frames: [{ at: 9, values: res.output }], keys: [{ at: 9, pos: [X_FINAL, 0, 0] }] });

  const hs = [...Array(nH).keys()];
  const ids = (p: string) => hs.map((h) => `${p}${h}`);
  const qkv = [...ids('Q'), ...ids('K'), ...ids('V')];
  return {
    sheets, links,
    focus: [
      ['X'], qkv, qkv, [...ids('Q'), ...ids('K'), ...ids('S')], ids('S'), ids('S'), ids('S'),
      [...ids('S'), ...ids('V'), ...ids('O')], ids('O'), [...ids('O'), 'Y'],
    ],
    zoom: [0.5, 1, 1.05, 1.45, 0.8, 0.8, 0.8, 1.0, 0.55, 0.7],
    cameraOffset: [-4, 6.5, 17],
  };
}

interface Props {
  result: AttentionResult;
  tokens: string[];
  causal: boolean;
  query: number;
  head: number;
  onHead: (h: number) => void;
}

export function HeadSplitScene({ result, tokens, causal, query, head, onHead }: Props) {
  const [step, setStep] = useState(initialStep);
  const sync = useSync();
  const spec = useMemo(() => buildSpec(result, tokens, causal), [result, tokens, causal]);
  const hd = result.heads[head];
  const T = tokens.length;
  const dK = result.dK;
  const dM = dK * result.heads.length;
  const H = head + 1;
  const split = (name: 'Q' | 'K' | 'V' | 'O') => ({
    to: (rr: number, c: number) => ({ sheet: `${name}${Math.floor(c / dK)}`, r: rr, c: c % dK }),
    from: (ref: { sheet: string; r: number; c: number }) =>
      ref.sheet[0] === name && ref.sheet.length === 2 ? ([ref.r, ref.c + Number(ref.sheet[1]) * dK] as [number, number]) : null,
  });
  const common = { rowLabels: tokens, highlightRow: query, size: 'compact' as const, sync };

  const steps: StepInfo[] = [
    {
      title: 'Input vectors X',
      caption: <>One row per token, <M>{r`\dm = ${dM}`}</M> numbers each. In a real model row <M>i</M> is the embedding of token <M>i</M> plus its positional encoding.</>,
      panel: <SyncMatrix {...common} sheet="X" name="X" shape={`(T, d_model) = (${T}, ${dM})`} values={result.X} />,
    },
    {
      title: 'Project: Q = X W_Q, K = X W_K, V = X W_V',
      caption: <>Three learned matrices turn every token into a <span className="q-ink">query</span> (what am I looking for?), a <span className="k-ink">key</span> (what do I contain?) and a <span className="v-ink">value</span> (what do I hand over if selected?).</>,
      panel: <>
        <SyncMatrix {...common} sheet={split('Q')} name={<span className="q-ink">Q = X W_Q</span>} shape={`(${T}, ${dM})`} values={result.Q} />
        <SyncMatrix {...common} sheet={split('K')} name={<span className="k-ink">K = X W_K</span>} shape={`(${T}, ${dM})`} values={result.K} />
        <SyncMatrix {...common} sheet={split('V')} name={<span className="v-ink">V = X W_V</span>} shape={`(${T}, ${dM})`} values={result.V} />
      </>,
    },
    {
      title: 'Split into heads',
      caption: <>Columns 1 to {dK} belong to head 1, columns {dK + 1} to {dM} to head 2. In PyTorch this is <code>view(T, h, d_k).transpose(0, 1)</code>: no arithmetic, the numbers are only regrouped. Each head now has its own <M>{r`${T} \times ${dK}`}</M> Q, K and V.</>,
      panel: <>
        <SyncMatrix {...common} sheet={`Q${head}`} name={<span className="q-ink">Q · head {H}</span>} shape={`(T, d_k) = (${T}, ${dK})`} values={hd.Qh} />
        <SyncMatrix {...common} sheet={`K${head}`} name={<span className="k-ink">K · head {H}</span>} shape={`(${T}, ${dK})`} values={hd.Kh} />
        <SyncMatrix {...common} sheet={`V${head}`} name={<span className="v-ink">V · head {H}</span>} shape={`(${T}, ${dK})`} values={hd.Vh} />
      </>,
    },
    {
      title: 'Raw scores: Q Kᵀ',
      caption: <>Entry <M>{r`[i, j]`}</M> is the dot product of query <M>i</M> with key <M>j</M>: how well token <M>j</M> matches what token <M>i</M> is looking for. Rows are queries, columns are keys.</>,
      panel: <SyncMatrix {...common} sheet={`S${head}`} colLabels={tokens} name={`Q Kᵀ · head ${H}`} shape={`(T, T) = (${T}, ${T})`} values={hd.raw} />,
    },
    {
      title: 'Scale by 1 / √d_k',
      caption: <>Every score is divided by <M>{r`\sqrt{\dk} = \sqrt{${dK}} = ${fmt(Math.sqrt(dK), 0)}`}</M>, which keeps the scores' variance near 1 whatever the head size, so the softmax does not saturate.</>,
      panel: <SyncMatrix {...common} sheet={`S${head}`} colLabels={tokens} name={`Q Kᵀ / √d_k · head ${H}`} shape={`(${T}, ${T})`} values={hd.scaled} />,
    },
    {
      title: causal ? 'Causal mask: future keys → −∞' : 'Mask (off): scores unchanged',
      caption: causal
        ? <>Entries with <M>{r`j > i`}</M> are replaced by <M>{r`-\infty`}</M>. After the softmax they become exactly 0, so no token can read from a later one.</>
        : <>No mask is applied, as in the encoder: every token may attend to every token. Turn on the causal mask in the controls to see the decoder's behaviour.</>,
      panel: <SyncMatrix {...common} sheet={`S${head}`} colLabels={tokens} name={`${causal ? 'masked' : 'unmasked'} scores · head ${H}`} shape={`(${T}, ${T})`} values={hd.masked} />,
    },
    {
      title: 'Softmax over keys → attention weights',
      caption: <>The softmax runs along each <em>row</em> (<code>dim=-1</code>): every query's weights are positive and sum to 1. Query “{tokens[query]}” puts {fmt(Math.max(...hd.weights[query]) * 100, 1)}% of its attention on “{tokens[hd.weights[query].indexOf(Math.max(...hd.weights[query]))]}”.</>,
      panel: <SyncMatrix {...common} sheet={`S${head}`} colLabels={tokens} scale="weights" name={`weights · head ${H}`} shape={`(${T}, ${T})`} values={hd.weights} />,
    },
    {
      title: 'Weighted sum of values',
      caption: <>Each output row is a mixture of the value rows: <M>{r`\text{out}_i = \sum_j w_{ij}\, v_j`}</M>. This is the only place information moves between tokens.</>,
      panel: <>
        <SyncMatrix {...common} sheet={`V${head}`} name={<span className="v-ink">V · head {H}</span>} shape={`(${T}, ${dK})`} values={hd.Vh} />
        <SyncMatrix {...common} sheet={`O${head}`} name={`head ${H} output = weights · V`} shape={`(${T}, ${dK})`} values={hd.headOut} />
      </>,
    },
    {
      title: 'Recombine: concatenate the heads',
      caption: <>The head outputs are laid side by side again (<code>transpose(0, 1).contiguous().view(T, d_model)</code>), giving one <M>{r`${T} \times ${dM}`}</M> matrix.</>,
      panel: <SyncMatrix {...common} sheet={split('O')} name="Concat(head 1, head 2)" shape={`(T, d_model) = (${T}, ${dM})`} values={result.concat} />,
    },
    {
      title: 'Output projection W_O',
      caption: <>A final learned matrix mixes the heads: <M>{r`\text{MultiHead}(X) = \text{Concat}(\text{head}_1, \text{head}_2)\, W^O`}</M>. The result has the input's shape, so it can be added back to X through the residual connection.</>,
      panel: <SyncMatrix {...common} sheet="Y" name="output" shape={`(${T}, ${dM})`} values={result.output} />,
    },
  ];

  return (
    <StepScene
      ariaLabel="3D view of splitting and recombining attention heads"
      spec={spec} steps={steps} step={step} onStep={setStep}
      selectedRow={query} highlight={sync.from2d} onHover={sync.onHover3d}
      toolbar={
        <div className="seg" role="group" aria-label="Head shown in the 2D panel">
          {result.heads.map((_, h) => (
            <button key={h} aria-pressed={head === h} onClick={() => onHead(h)}>Head {h + 1}</button>
          ))}
        </div>
      }
    />
  );
}
