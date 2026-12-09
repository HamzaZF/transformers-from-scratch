// 2D fallback for the 3D scenes: the same SceneSpec drawn as flat heatmaps in
// SVG. Used when WebGL is unavailable or when the reader switches to "2D".
//
// Sheets keep their relative arrangement (left/right, above/below) from the 3D
// layout, but empty space is squeezed out so the tensors in focus are large
// enough to read. Rows are tokens (top to bottom), columns are features.
import { memo, useMemo } from 'react';
import { exact } from '../lib/format';
import { type SceneSpec, type SheetSpec, footprint, frameAt, linkVisible, posAt, sheetMaxAbs } from './spec';

const GAP_TOUCH = 3;
const GAP_X = 64;
const GAP_Y = 46;
const MAX_W = 300; // widest a single sheet is drawn

function fill(v: number, scale: 'diverging' | 'weights', mx: number): string {
  if (!Number.isFinite(v)) return 'var(--surface-3)';
  if (scale === 'weights') return `rgba(var(--seq), ${(0.04 + 0.8 * Math.min(1, Math.max(0, v))).toFixed(3)})`;
  const t = Math.min(1, Math.abs(v) / mx);
  return `rgba(var(${v < 0 ? '--neg' : '--pos'}), ${(0.78 * t).toFixed(3)})`;
}

interface Drawn {
  spec: SheetSpec;
  cx: number; // 3D centre, used only for ordering
  cy: number;
  halfW: number;
  values: number[][];
  label: string;
  shape?: string;
  scale: 'diverging' | 'weights';
  focused: boolean;
  cell: number;
  w: number;
  h: number;
  x: number; // top-left in SVG pixels
  y: number;
}

/** Group nearly equal coordinates into ordered bands. */
function bands(values: number[]): number[] {
  const out: number[] = [];
  for (const v of [...values].sort((a, b) => a - b)) if (!out.length || v - out[out.length - 1] > 0.05) out.push(v);
  return out;
}

function layout(spec: SceneSpec, step: number): { drawn: Drawn[]; width: number; height: number } {
  const focus = spec.focus[Math.min(step, spec.focus.length - 1)] ?? [];
  const relevant = new Set(focus);
  for (const l of spec.links) if (linkVisible(l, step) && focus.includes(l.to)) relevant.add(l.from);
  const drawn: Drawn[] = [];
  for (const s of spec.sheets) {
    const f = frameAt(s, step);
    if (!f || !relevant.has(s.id)) continue;
    const rows = f.values.length;
    const cols = f.values[0].length;
    const pos = posAt(s, step);
    const cell = Math.max(3, Math.min(30, MAX_W / cols));
    drawn.push({
      spec: s, cx: pos[0], cy: -pos[1] + pos[2] * 0.02, halfW: footprint(s, rows, cols)[0] / 2, values: f.values,
      label: f.label ?? s.label, shape: f.shape ?? s.shape, scale: f.scale ?? s.scale ?? 'diverging',
      focused: focus.includes(s.id), cell, w: cols * cell, h: rows * cell, x: 0, y: 0,
    });
  }
  const xs = bands(drawn.map((d) => d.cx));
  const ys = bands(drawn.map((d) => d.cy));
  const col = (d: Drawn) => xs.findIndex((v) => Math.abs(v - d.cx) <= 0.05);
  const rowOf = (d: Drawn) => ys.findIndex((v) => Math.abs(v - d.cy) <= 0.05);
  const colW = xs.map((_, i) => Math.max(...drawn.filter((d) => col(d) === i).map((d) => d.w)));
  const rowH = ys.map((_, i) => Math.max(...drawn.filter((d) => rowOf(d) === i).map((d) => d.h)));
  // columns whose sheets touch in 3D stay touching here (so two halves read as one matrix)
  const touching = (i: number) => {
    const a = drawn.filter((d) => col(d) === i - 1);
    const b = drawn.filter((d) => col(d) === i);
    return a.some((p) => b.some((q) => Math.abs(p.cy - q.cy) < 0.05 && q.cx - p.cx <= p.halfW + q.halfW + 0.05));
  };
  const colX: number[] = [];
  let x = 0;
  xs.forEach((_, i) => {
    if (i > 0) x += colW[i - 1] + (touching(i) ? GAP_TOUCH : GAP_X);
    colX.push(x);
  });
  const rowY: number[] = [];
  let y = 0;
  ys.forEach((_, i) => {
    if (i > 0) y += rowH[i - 1] + GAP_Y;
    rowY.push(y);
  });
  for (const d of drawn) {
    const c = col(d);
    const rr = rowOf(d);
    d.x = colX[c] + (colW[c] - d.w) / 2;
    d.y = rowY[rr] + (rowH[rr] - d.h) / 2;
  }
  return { drawn, width: x + (colW[colW.length - 1] ?? 0), height: y + (rowH[rowH.length - 1] ?? 0) };
}

export const SheetFallback = memo(function SheetFallback({
  spec, step, selectedRow,
}: { spec: SceneSpec; step: number; selectedRow?: number | null }) {
  const { drawn, width, height } = useMemo(() => layout(spec, step), [spec, step]);
  const byId = useMemo(() => new Map(drawn.map((d) => [d.spec.id, d])), [drawn]);
  const padX = 60;
  const padTop = 34;
  const view = `${-padX} ${-padTop} ${Math.max(width, 240) + 2 * padX} ${Math.max(height, 120) + padTop + 40}`;

  return (
    <svg className="fallback-svg" viewBox={view} preserveAspectRatio="xMidYMid meet" role="img" aria-label="2D view of the current step">
      {spec.links.filter((l) => linkVisible(l, step)).map((l, i) => {
        const a = byId.get(l.from);
        const b = byId.get(l.to);
        if (!a || !b) return null;
        if (l.kind === 'attn') {
          const w = l.weight ?? 0;
          if (w < 0.02 || (selectedRow != null && l.toRow !== selectedRow)) return null;
          const x0 = a.x - 3;
          const y0 = a.y + ((l.fromRow ?? 0) + 0.5) * a.cell;
          const x1 = b.x - 3;
          const y1 = b.y + ((l.toRow ?? 0) + 0.5) * b.cell;
          const bow = Math.min(x0, x1) - 26 - Math.abs(y1 - y0) * 0.12;
          return (
            <path key={i} d={`M${x0},${y0} C${bow},${y0} ${bow},${y1} ${x1},${y1}`} fill="none"
              style={{ stroke: 'rgb(var(--seq))', strokeWidth: 1 + 3 * w, opacity: 0.15 + 0.8 * w }} />
          );
        }
        return (
          <line key={i} x1={a.x + a.w / 2} y1={a.y + a.h / 2} x2={b.x + b.w / 2} y2={b.y + b.h / 2}
            style={{ stroke: 'var(--axis)', strokeWidth: 1.5 }} />
        );
      })}
      {drawn.map((d) => {
        const mx = sheetMaxAbs(d.values);
        const accent = d.spec.accent && d.spec.accent !== 'none' ? `var(--${d.spec.accent})` : 'var(--axis)';
        const gap = d.cell > 6 ? 1 : 0;
        return (
          <g key={d.spec.id} opacity={d.focused ? 1 : 0.5} transform={`translate(${d.x.toFixed(1)}, ${d.y.toFixed(1)})`}>
            <rect x={-2} y={-2} width={d.w + 4} height={d.h + 4} rx={3} style={{ fill: 'var(--mid)', stroke: accent, strokeWidth: accent === 'var(--axis)' ? 1 : 2 }} />
            {d.values.map((row, rr) => row.map((v, c) => (
              <rect key={`${rr}-${c}`} x={c * d.cell} y={rr * d.cell} width={d.cell - gap} height={d.cell - gap} style={{ fill: fill(v, d.scale, mx) }}>
                <title>{`${d.label} [${d.spec.rowLabels?.[rr] ?? rr}, ${c}] = ${exact(v)}`}</title>
              </rect>
            )))}
            {selectedRow != null && d.focused && d.spec.rowLabels && selectedRow < d.values.length && (!spec.rowFocus?.[step] || spec.rowFocus[step].includes(d.spec.id)) && (
              <rect x={-1} y={selectedRow * d.cell - 1} width={d.w + 1} height={d.cell + 1} fill="none" style={{ stroke: 'var(--ink)', strokeWidth: 1.5 }} />
            )}
            {d.label.trim() && (
              <text x={0} y={-9} style={{ fill: 'var(--ink)', fontSize: 12.5, fontFamily: 'var(--sans)' }}>
                {d.label}
                {d.shape && <tspan style={{ fill: 'var(--ink-3)', fontSize: 10.5, fontFamily: 'var(--mono)' }}>{`  ${d.shape}`}</tspan>}
              </text>
            )}
          </g>
        );
      })}
    </svg>
  );
});
