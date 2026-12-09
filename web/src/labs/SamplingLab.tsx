// Interactive decoding: reshape a REAL next-token distribution (the trained
// model's logits after a prompt) with temperature, top-k and top-p, exactly as
// tfs/gpt/sampling.py does, and draw samples from the result.
import { useMemo, useState } from 'react';
import { fmt } from '../lib/format';
import type { RunFile } from '../lib/runs';

function softmax(z: number[]): number[] {
  const m = Math.max(...z);
  const e = z.map((v) => (v === -Infinity ? 0 : Math.exp(v - m)));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

/** temperature -> top-k -> top-p -> softmax, mirroring sample_next(). */
export function reshape(logits: number[], temperature: number, topK: number | null, topP: number | null): number[] {
  let z = logits.map((v) => v / temperature);
  if (topK !== null && topK < z.length) {
    const kth = [...z].sort((a, b) => b - a)[topK - 1];
    z = z.map((v) => (v < kth ? -Infinity : v));
  }
  if (topP !== null) {
    const order = z.map((_, i) => i).sort((a, b) => z[b] - z[a]);
    const probs = softmax(order.map((i) => z[i]));
    let before = 0;
    order.forEach((idx, rank) => {
      if (before >= topP) z[idx] = -Infinity; // the nucleus was already full before this token
      before += probs[rank];
    });
  }
  return softmax(z);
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

const label = (t: string) => (t === ' ' ? '␣ (space)' : t === '\n' ? '⏎ (newline)' : t.replace(/ /g, '␣').replace(/\n/g, '⏎'));

export function SamplingLab({ run }: { run: RunFile }) {
  const { tokens, logits, prompt } = run.next_token;
  const [temperature, setTemperature] = useState(1.0);
  const [topK, setTopK] = useState<number | null>(null);
  const [topP, setTopP] = useState<number | null>(null);
  const [greedy, setGreedy] = useState(false);
  const [seed, setSeed] = useState(1);

  const base = useMemo(() => softmax(logits), [logits]);
  const order = useMemo(() => base.map((_, i) => i).sort((a, b) => base[b] - base[a]), [base]);
  const shown = order.slice(0, 10);
  const p = useMemo(() => {
    if (greedy) return base.map((_, i) => (i === order[0] ? 1 : 0));
    return reshape(logits, temperature, topK, topP);
  }, [base, logits, order, greedy, temperature, topK, topP]);
  const kept = p.filter((v) => v > 0).length;
  const entropy = -p.reduce((s, v) => s + (v > 0 ? v * Math.log(v) : 0), 0);
  const restBase = 1 - shown.reduce((s, i) => s + base[i], 0);
  const restNow = 1 - shown.reduce((s, i) => s + p[i], 0);
  const draws = useMemo(() => {
    const rnd = mulberry32(seed);
    return Array.from({ length: 24 }, () => {
      let u = rnd();
      for (let i = 0; i < p.length; i++) {
        u -= p[i];
        if (u <= 0) return i;
      }
      return order[0];
    });
  }, [p, seed, order]);
  const max = Math.max(...shown.map((i) => Math.max(base[i], p[i])), 0.01);

  return (
    <div className="lab-panel">
      <p className="small" style={{ marginBottom: 10 }}>
        Real logits from the run <code>{run.name}</code>: the model's scores for the token that follows the prompt{' '}
        <code>{label(prompt)}</code>, over its whole vocabulary of {tokens.length}. The ten most likely tokens are shown.
      </p>
      <div className="lab-controls" style={{ marginBottom: 14 }}>
        <div>
          <div className="label">Mode</div>
          <div className="seg" style={{ marginTop: 4 }}>
            <button aria-pressed={!greedy} onClick={() => setGreedy(false)}>Sample</button>
            <button aria-pressed={greedy} onClick={() => setGreedy(true)}>Greedy</button>
          </div>
        </div>
        <div style={{ opacity: greedy ? 0.4 : 1 }}>
          <div className="label">Temperature <span className="mono">{fmt(temperature, 2)}</span></div>
          <input type="range" min={0.1} max={2.5} step={0.05} value={temperature} disabled={greedy} onChange={(e) => setTemperature(Number(e.target.value))} aria-label="Temperature" />
        </div>
        <div style={{ opacity: greedy ? 0.4 : 1 }}>
          <div className="label">Top-k <span className="mono">{topK ?? 'off'}</span></div>
          <input type="range" min={1} max={11} step={1} value={topK ?? 11} disabled={greedy} onChange={(e) => setTopK(Number(e.target.value) > 10 ? null : Number(e.target.value))} aria-label="Top-k" />
        </div>
        <div style={{ opacity: greedy ? 0.4 : 1 }}>
          <div className="label">Top-p <span className="mono">{topP === null ? 'off' : fmt(topP, 2)}</span></div>
          <input type="range" min={0.05} max={1} step={0.05} value={topP ?? 1} disabled={greedy} onChange={(e) => setTopP(Number(e.target.value) >= 1 ? null : Number(e.target.value))} aria-label="Top-p" />
        </div>
        <button className="btn small" onClick={() => { setTemperature(1); setTopK(null); setTopP(null); setGreedy(false); }}>Reset</button>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: 'minmax(90px, auto) 1fr 70px 70px', gap: '5px 10px', alignItems: 'center', fontSize: 13 }}>
        <span className="label">token</span>
        <span className="label">probability (thin grey line: the model's unmodified distribution)</span>
        <span className="label" style={{ textAlign: 'right' }}>model</span>
        <span className="label" style={{ textAlign: 'right' }}>now</span>
        {shown.map((i) => (
          <div key={i} style={{ display: 'contents' }}>
            <span className="mono" style={{ opacity: p[i] > 0 ? 1 : 0.45 }}>{label(tokens[i])}</span>
            <div style={{ position: 'relative', height: 16 }}>
              <div style={{ position: 'absolute', left: 0, top: 2, height: 12, width: `${(p[i] / max) * 100}%`, background: 'rgb(var(--seq))', borderRadius: '0 4px 4px 0' }} />
              <div style={{ position: 'absolute', left: 0, top: 7, height: 2, width: `${(base[i] / max) * 100}%`, background: 'var(--ink-3)' }} />
            </div>
            <span className="mono" style={{ textAlign: 'right', color: 'var(--ink-3)' }}>{fmt(base[i] * 100, 1)}%</span>
            <span className="mono" style={{ textAlign: 'right', fontWeight: 650 }}>{p[i] > 0 ? `${fmt(p[i] * 100, 1)}%` : 'removed'}</span>
          </div>
        ))}
        <span className="muted">all {tokens.length - shown.length} others</span>
        <span />
        <span className="mono" style={{ textAlign: 'right', color: 'var(--ink-3)' }}>{fmt(Math.max(0, restBase) * 100, 1)}%</span>
        <span className="mono" style={{ textAlign: 'right', fontWeight: 650 }}>{fmt(Math.max(0, restNow) * 100, 1)}%</span>
      </div>

      <p className="small" style={{ margin: '12px 0 6px' }}>
        Tokens that can still be drawn: <strong>{kept}</strong> of {tokens.length} · entropy <strong>{fmt(entropy, 3)}</strong> nats (model: {fmt(-base.reduce((s, v) => s + (v > 0 ? v * Math.log(v) : 0), 0), 3)})
      </p>
      <div className="row" style={{ gap: 4 }}>
        <span className="label">24 draws</span>
        {draws.map((i, k) => (
          <span key={k} className="mono" style={{ fontSize: 12.5, padding: '1px 5px', borderRadius: 5, border: '1px solid var(--border)', background: i === order[0] ? 'var(--accent-wash)' : 'var(--surface-2)' }}>{label(tokens[i]).split(' ')[0]}</span>
        ))}
        <button className="btn small" onClick={() => setSeed((s) => s + 1)}>Draw again</button>
      </div>
    </div>
  );
}
