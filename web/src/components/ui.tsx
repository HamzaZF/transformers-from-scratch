import type { ReactNode } from 'react';

const PAPER = 'https://arxiv.org/html/1706.03762v7';

/** Sections of "Attention Is All You Need" and their anchors in the arXiv HTML edition. */
export const PAPER_SECTIONS: Record<string, { title: string; anchor: string }> = {
  '3': { title: 'Model Architecture', anchor: 'S3' },
  '3.1': { title: 'Encoder and Decoder Stacks', anchor: 'S3.SS1' },
  '3.2': { title: 'Attention', anchor: 'S3.SS2' },
  '3.2.1': { title: 'Scaled Dot-Product Attention', anchor: 'S3.SS2.SSS1' },
  '3.2.2': { title: 'Multi-Head Attention', anchor: 'S3.SS2.SSS2' },
  '3.2.3': { title: 'Applications of Attention in our Model', anchor: 'S3.SS2.SSS3' },
  '3.3': { title: 'Position-wise Feed-Forward Networks', anchor: 'S3.SS3' },
  '3.4': { title: 'Embeddings and Softmax', anchor: 'S3.SS4' },
  '3.5': { title: 'Positional Encoding', anchor: 'S3.SS5' },
  '4': { title: 'Why Self-Attention', anchor: 'S4' },
  '5': { title: 'Training', anchor: 'S5' },
  '5.1': { title: 'Training Data and Batching', anchor: 'S5.SS1' },
  '5.2': { title: 'Hardware and Schedule', anchor: 'S5.SS2' },
  '5.3': { title: 'Optimizer', anchor: 'S5.SS3' },
  '5.4': { title: 'Regularization', anchor: 'S5.SS4' },
  '6': { title: 'Results', anchor: 'S6' },
  '6.1': { title: 'Machine Translation', anchor: 'S6.SS1' },
  '6.2': { title: 'Model Variations', anchor: 'S6.SS2' },
};

export function paperUrl(section: string): string {
  const s = PAPER_SECTIONS[section];
  return s ? `${PAPER}#${s.anchor}` : PAPER;
}

/** Inline link to a section of the 2017 paper. */
export function PaperRef({ s, short = false }: { s: string; short?: boolean }) {
  const sec = PAPER_SECTIONS[s];
  return (
    <a href={paperUrl(s)} target="_blank" rel="noreferrer" title={`Attention Is All You Need, section ${s}`}>
      §{s}
      {!short && sec ? ` ${sec.title}` : ''}
    </a>
  );
}

export function PaperChips({ sections }: { sections: string[] }) {
  return (
    <div className="chips">
      {sections.map((s) => (
        <a key={s} className="chip" href={paperUrl(s)} target="_blank" rel="noreferrer">
          Paper §{s} · {PAPER_SECTIONS[s]?.title}
        </a>
      ))}
    </div>
  );
}

type CalloutKind = 'intuition' | 'note' | 'warning' | 'paper' | 'result';
const CALLOUT_TITLES: Record<CalloutKind, string> = {
  intuition: 'Intuition',
  note: 'Note',
  warning: 'Watch out',
  paper: 'In the paper',
  result: 'Observed result',
};

export function Callout({ kind = 'note', title, children }: { kind?: CalloutKind; title?: string; children: ReactNode }) {
  return (
    <div className={`callout ${kind}`}>
      <div className="callout-title">{title ?? CALLOUT_TITLES[kind]}</div>
      {children}
    </div>
  );
}

export function Exercise({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="exercise">
      <div className="exercise-head">
        <span className="exercise-tag">Exercise</span>
        <span className="exercise-title">{title}</span>
      </div>
      {children}
    </section>
  );
}

export function Prompt({ children }: { children: ReactNode }) {
  return <div className="exercise-body">{children}</div>;
}

export function Solution({ children, label = 'Reveal solution' }: { children: ReactNode; label?: string }) {
  return (
    <details className="solution">
      <summary>{label}</summary>
      <div className="solution-body">{children}</div>
    </details>
  );
}

/** Tensor-shape table: [name, shape, meaning]. */
export function Shapes({ rows, caption }: { rows: [ReactNode, string, ReactNode][]; caption?: string }) {
  return (
    <div className="table-scroll">
      <table className="data">
        {caption && <caption className="small muted" style={{ textAlign: 'left', captionSide: 'bottom', paddingTop: 4 }}>{caption}</caption>}
        <thead>
          <tr>
            <th>Tensor</th>
            <th>Shape</th>
            <th>What it holds</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([name, shape, what], i) => (
            <tr key={i}>
              <td>{name}</td>
              <td>
                <code>{shape}</code>
              </td>
              <td>{what}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function Table({ head, rows, numeric = [] }: { head: ReactNode[]; rows: ReactNode[][]; numeric?: number[] }) {
  return (
    <div className="table-scroll">
      <table className="data">
        <thead>
          <tr>
            {head.map((h, i) => (
              <th key={i} className={numeric.includes(i) ? 'num' : undefined}>
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i}>
              {row.map((c, j) => (
                <td key={j} className={numeric.includes(j) ? 'num' : undefined}>
                  {c}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Symbol glossary under an equation: "where ..." */
export function Where({ children }: { children: ReactNode }) {
  return <ul className="where">{children}</ul>;
}

export function H2({ n, children, id }: { n?: string; children: ReactNode; id?: string }) {
  return (
    <h2 id={id}>
      {n && <span className="hnum">{n}</span>}
      {children}
    </h2>
  );
}
