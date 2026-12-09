// Byte-pair encoding in the browser, mirroring BPETokenizer.train in
// tfs/gpt/tokenizers.py (same pre-tokenisation idea, same tie-breaking rule).
// For ASCII text the merges are identical to the Python implementation.
import { useMemo, useState } from 'react';
import { Table } from '../components/ui';

const PRETOKEN = / ?[A-Za-z]+| ?\d+| ?[^\sA-Za-z\d]+|\s+(?!\S)|\s+/g;

interface Merge {
  pair: [number, number];
  id: number;
  count: number;
}

export function trainBpe(text: string, nMerges: number): { merges: Merge[]; vocab: Map<number, string> } {
  const counts = new Map<string, number>();
  for (const tok of text.match(PRETOKEN) ?? []) counts.set(tok, (counts.get(tok) ?? 0) + 1);
  let words = [...counts.keys()].map((w) => [...w].map((ch) => ch.charCodeAt(0)));
  const freqs = [...counts.values()];
  const vocab = new Map<number, string>();
  for (const w of counts.keys()) for (const ch of w) vocab.set(ch.charCodeAt(0), ch);
  const merges: Merge[] = [];
  for (let id = 256; id < 256 + nMerges; id++) {
    const pairCount = new Map<string, number>();
    words.forEach((w, wi) => {
      for (let i = 0; i + 1 < w.length; i++) {
        const key = `${w[i]},${w[i + 1]}`;
        pairCount.set(key, (pairCount.get(key) ?? 0) + freqs[wi]);
      }
    });
    let best: [number, number] | null = null;
    let bestCount = 0;
    for (const [key, c] of pairCount) {
      const [a, b] = key.split(',').map(Number);
      // most frequent pair; ties go to the larger pair, exactly as in the Python code
      if (c > bestCount || (c === bestCount && best && (a > best[0] || (a === best[0] && b > best[1])))) {
        best = [a, b];
        bestCount = c;
      }
    }
    if (!best || bestCount < 2) break;
    const [a, b] = best;
    vocab.set(id, vocab.get(a)! + vocab.get(b)!);
    merges.push({ pair: best, id, count: bestCount });
    words = words.map((w) => {
      const out: number[] = [];
      for (let i = 0; i < w.length; i++) {
        if (i + 1 < w.length && w[i] === a && w[i + 1] === b) {
          out.push(id);
          i++;
        } else out.push(w[i]);
      }
      return out;
    });
  }
  return { merges, vocab };
}

export function encodeBpe(text: string, merges: Merge[]): number[] {
  const out: number[] = [];
  for (const tok of text.match(PRETOKEN) ?? []) {
    let ids = [...tok].map((ch) => ch.charCodeAt(0));
    for (const m of merges) {
      const next: number[] = [];
      for (let i = 0; i < ids.length; i++) {
        if (i + 1 < ids.length && ids[i] === m.pair[0] && ids[i + 1] === m.pair[1]) {
          next.push(m.id);
          i++;
        } else next.push(ids[i]);
      }
      ids = next;
    }
    out.push(...ids);
  }
  return out;
}

const show = (s: string) => s.replace(/ /g, '␣').replace(/\n/g, '⏎');

export function BpeDemo({ initialText, initialMerges = 6 }: { initialText: string; initialMerges?: number }) {
  const [text, setText] = useState(initialText);
  const [n, setN] = useState(initialMerges);
  const { merges, vocab } = useMemo(() => trainBpe(text, 40), [text]);
  const used = merges.slice(0, n);
  const ids = useMemo(() => encodeBpe(text, used), [text, used]);
  const chars = [...text].length;
  return (
    <div className="lab-panel">
      <div className="label">Training text (edit it)</div>
      <textarea value={text} onChange={(e) => setText(e.target.value)} rows={2} spellCheck={false}
        style={{ width: '100%', margin: '6px 0 10px', font: '13px var(--mono)', padding: 8, borderRadius: 8, border: '1px solid var(--border)', background: 'var(--surface-2)', color: 'var(--ink)', resize: 'vertical' }} />
      <div className="row" style={{ marginBottom: 10 }}>
        <span className="label">Merges applied</span>
        <input type="range" min={0} max={merges.length} value={Math.min(n, merges.length)} onChange={(e) => setN(Number(e.target.value))} aria-label="Number of merges" />
        <strong className="mono">{Math.min(n, merges.length)}</strong>
        <span className="small muted">of {merges.length} available · {chars} characters → {ids.length} tokens ({(chars / Math.max(1, ids.length)).toFixed(2)} chars/token)</span>
      </div>
      <div className="row" style={{ gap: 4, marginBottom: 12 }}>
        {ids.map((id, i) => (
          <span key={i} className="mono" title={`id ${id}`}
            style={{ fontSize: 13, padding: '2px 5px', borderRadius: 5, border: '1px solid var(--border)', background: id >= 256 ? 'var(--accent-wash)' : 'var(--surface-2)' }}>
            {show(vocab.get(id) ?? '?')}
          </span>
        ))}
      </div>
      <Table
        numeric={[0, 3, 4]}
        head={['#', 'Most frequent adjacent pair', 'becomes new token', 'new id', 'occurrences']}
        rows={used.map((m, i) => [
          i + 1,
          <span className="mono">“{show(vocab.get(m.pair[0])!)}” + “{show(vocab.get(m.pair[1])!)}”</span>,
          <span className="mono">“{show(vocab.get(m.id)!)}”</span>, m.id, m.count,
        ])}
      />
      <p className="small muted" style={{ marginBottom: 0 }}>
        ␣ marks a space. A word keeps its leading space, so “␣the” and “the” are different pieces, and merges never cross a word boundary.
        Shaded tokens are merges; unshaded ones are still single characters.
      </p>
    </div>
  );
}
