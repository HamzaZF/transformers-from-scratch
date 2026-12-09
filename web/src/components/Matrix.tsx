import { type CSSProperties, type ReactNode, memo } from 'react';
import { exact, fmt, maxAbs as computeMaxAbs } from '../lib/format';

export type Scale = 'diverging' | 'weights' | 'none';

export interface MatrixProps {
  values: number[][];
  name?: ReactNode;
  /** Shape annotation such as "(T, d_k) = (4, 4)". */
  shape?: string;
  rowLabels?: string[];
  colLabels?: string[];
  /** diverging: blue negative, red positive. weights: 0..1 on a single blue ramp. */
  scale?: Scale;
  /** Value mapped to full colour for the diverging scale (default: the matrix's own max |value|). */
  maxAbs?: number;
  digits?: number;
  size?: 'normal' | 'compact' | 'tiny';
  highlightRow?: number | null;
  highlightCol?: number | null;
  highlightCell?: [number, number] | null;
  /** Rows/cols to fade (for example keys hidden by the causal mask). */
  dimCell?: (r: number, c: number) => boolean;
  onCellClick?: (r: number, c: number) => void;
  onCellHover?: (cell: [number, number] | null) => void;
  onRowClick?: (r: number) => void;
  editable?: boolean;
  onEdit?: (r: number, c: number, value: number) => void;
  step?: number;
}

export function cellBackground(v: number, scale: Scale, mx: number): CSSProperties | undefined {
  if (!Number.isFinite(v) || scale === 'none') return undefined;
  if (scale === 'weights') {
    const a = 0.04 + 0.78 * Math.min(1, Math.max(0, v));
    return { backgroundImage: `linear-gradient(rgba(var(--seq), ${a.toFixed(3)}), rgba(var(--seq), ${a.toFixed(3)}))` };
  }
  const t = Math.min(1, Math.abs(v) / mx);
  const a = (0.72 * t).toFixed(3);
  const hue = v < 0 ? '--neg' : '--pos';
  return { backgroundImage: `linear-gradient(rgba(var(${hue}), ${a}), rgba(var(${hue}), ${a}))` };
}

/** The synchronized 2D view: a matrix whose cells show exact values. */
export const Matrix = memo(function Matrix(p: MatrixProps) {
  const { values, scale = 'diverging', size = 'normal' } = p;
  const rows = values.length;
  const cols = values[0]?.length ?? 0;
  const digits = p.digits ?? (scale === 'weights' ? 3 : 2);
  const mx = p.maxAbs ?? computeMaxAbs(values);
  const hasRowLabels = !!p.rowLabels;
  const template = `${hasRowLabels ? 'auto ' : ''}repeat(${cols}, auto)`;

  return (
    <div className={`mx ${size === 'normal' ? '' : size}`}>
      {(p.name || p.shape) && (
        <div className="mx-title">
          {p.name && <span className="mx-name">{p.name}</span>}
          {p.shape && <span className="mx-shape">{p.shape}</span>}
        </div>
      )}
      <div className="mx-scroll">
        <div className="mx-grid" style={{ gridTemplateColumns: template }} onMouseLeave={() => p.onCellHover?.(null)}>
          {p.colLabels && (
            <>
              {hasRowLabels && <div />}
              {p.colLabels.map((c, j) => (
                <div key={j} className="mx-collab">
                  {c}
                </div>
              ))}
            </>
          )}
          {values.map((row, i) => (
            <RowCells key={i} i={i} row={row} p={p} digits={digits} mx={mx} scale={scale} rows={rows} />
          ))}
        </div>
      </div>
    </div>
  );
});

function RowCells({
  i, row, p, digits, mx, scale,
}: { i: number; row: number[]; p: MatrixProps; digits: number; mx: number; scale: Scale; rows: number }) {
  const rowSel = p.highlightRow === i;
  return (
    <>
      {p.rowLabels && (
        <div
          className={`mx-lab ${rowSel ? 'sel' : ''}`}
          onClick={p.onRowClick ? () => p.onRowClick!(i) : undefined}
          style={p.onRowClick ? { cursor: 'pointer' } : undefined}
        >
          {p.rowLabels[i]}
        </div>
      )}
      {row.map((v, j) => {
        const isCell = p.highlightCell?.[0] === i && p.highlightCell?.[1] === j;
        const cls = [
          'mx-cell',
          v === -Infinity ? 'inf' : '',
          isCell ? 'hl' : '',
          rowSel && !isCell ? 'rowhl' : '',
          p.highlightCol === j && !isCell ? 'colhl' : '',
          p.dimCell?.(i, j) ? 'dim' : '',
          p.onCellClick ? 'clickable' : '',
        ].join(' ');
        const label = `${p.rowLabels?.[i] ?? `row ${i}`}, ${p.colLabels?.[j] ?? `col ${j}`}: ${exact(v)}`;
        return (
          <div
            key={j}
            className={cls}
            style={cellBackground(v, scale, mx)}
            title={label}
            onClick={p.onCellClick ? () => p.onCellClick!(i, j) : undefined}
            onMouseEnter={p.onCellHover ? () => p.onCellHover!([i, j]) : undefined}
          >
            {p.editable ? (
              <input
                type="number"
                step={p.step ?? 0.1}
                value={Number.isFinite(v) ? v : 0}
                aria-label={label}
                onChange={(e) => {
                  const x = parseFloat(e.target.value);
                  if (Number.isFinite(x)) p.onEdit?.(i, j, x);
                }}
              />
            ) : (
              fmt(v, digits)
            )}
          </div>
        );
      })}
    </>
  );
}

export function ValueLegend({ weights = false }: { weights?: boolean }) {
  return (
    <div className="legend">
      {weights ? (
        <span>
          0<span className="ramp seq" />1 attention weight
        </span>
      ) : (
        <span>
          negative<span className="ramp div" />positive
        </span>
      )}
    </div>
  );
}
