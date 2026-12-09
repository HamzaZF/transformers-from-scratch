// A small SVG line chart: one y-axis, 2px lines, hairline grid, a legend when
// there are two or more series, and a crosshair with exact values on hover.
import { type ReactNode, useMemo, useRef, useState } from 'react';

export interface Series {
  id: string;
  label: string;
  /** CSS colour, usually a custom property such as var(--q). */
  color: string;
  dashed?: boolean;
  points: { x: number; y: number }[];
}

export interface Marker {
  x: number;
  label: string;
  active?: boolean;
}

interface Props {
  series: Series[];
  xLabel: string;
  yLabel: string;
  height?: number;
  yDomain?: [number, number];
  xDomain?: [number, number];
  xFormat?: (x: number) => string;
  yFormat?: (y: number) => string;
  /** Axis tick labels; defaults to a compact format (the tooltip uses yFormat). */
  yTickFormat?: (y: number) => string;
  /** Vertical markers on the x-axis (for example saved checkpoints). */
  markers?: Marker[];
  onMarkerClick?: (index: number) => void;
  /** Extra line in the tooltip header. */
  tipNote?: (x: number) => ReactNode;
  ariaLabel: string;
}

const W = 760;
const M = { top: 14, right: 18, bottom: 40, left: 54 };

function niceTicks(lo: number, hi: number, count = 5): number[] {
  if (hi <= lo) return [lo];
  const raw = (hi - lo) / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? raw;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-6; v += step) out.push(Number(v.toPrecision(12)));
  return out;
}

const defaultFmt = (v: number) => (Math.abs(v) >= 1000 ? v.toLocaleString('en-US') : Number(v.toPrecision(3)).toString());

export function LineChart(p: Props) {
  const H = p.height ?? 300;
  const ref = useRef<SVGSVGElement>(null);
  const [hoverX, setHoverX] = useState<number | null>(null);
  const xf = p.xFormat ?? defaultFmt;
  const yf = p.yFormat ?? defaultFmt;
  const ytf = p.yTickFormat ?? defaultFmt;

  const { x0, x1, y0, y1, xs } = useMemo(() => {
    const all = p.series.flatMap((s) => s.points);
    const xsAll = [...new Set(all.map((pt) => pt.x))].sort((a, b) => a - b);
    const ys = all.map((pt) => pt.y);
    const yLo = p.yDomain?.[0] ?? Math.min(...ys);
    const yHi = p.yDomain?.[1] ?? Math.max(...ys);
    const pad = (yHi - yLo) * 0.06 || 1;
    return {
      x0: p.xDomain?.[0] ?? xsAll[0] ?? 0, x1: p.xDomain?.[1] ?? xsAll[xsAll.length - 1] ?? 1,
      y0: p.yDomain ? yLo : Math.max(0, yLo - pad), y1: p.yDomain ? yHi : yHi + pad, xs: xsAll,
    };
  }, [p.series, p.xDomain, p.yDomain]);

  const sx = (x: number) => M.left + ((x - x0) / (x1 - x0 || 1)) * (W - M.left - M.right);
  const sy = (y: number) => H - M.bottom - ((y - y0) / (y1 - y0 || 1)) * (H - M.top - M.bottom);
  const xTicks = niceTicks(x0, x1, 6);
  const yTicks = niceTicks(y0, y1, 5);

  const onMove = (e: React.MouseEvent<SVGRectElement>) => {
    const rect = ref.current!.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / rect.width) * W;
    const x = x0 + ((px - M.left) / (W - M.left - M.right)) * (x1 - x0);
    let best = xs[0];
    for (const v of xs) if (Math.abs(v - x) < Math.abs(best - x)) best = v;
    setHoverX(best);
  };

  const valueAt = (s: Series, x: number) => s.points.find((pt) => pt.x === x)?.y;
  const tipLeft = hoverX === null ? 0 : (sx(hoverX) / W) * 100;

  return (
    <div className="chart">
      {p.series.length > 1 && (
        <div className="row" style={{ gap: 16, marginBottom: 6 }}>
          {p.series.map((s) => (
            <span className="legend-key" key={s.id}>
              <svg viewBox="0 0 26 8" aria-hidden>
                <line x1="1" y1="4" x2="25" y2="4" stroke={s.color} strokeWidth="2" strokeLinecap="round" strokeDasharray={s.dashed ? '5 4' : undefined} />
              </svg>
              {s.label}
            </span>
          ))}
        </div>
      )}
      <svg ref={ref} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={p.ariaLabel}>
        {yTicks.map((t) => (
          <g key={`y${t}`}>
            <line className="grid" x1={M.left} x2={W - M.right} y1={sy(t)} y2={sy(t)} />
            <text x={M.left - 8} y={sy(t) + 4} textAnchor="end">{ytf(t)}</text>
          </g>
        ))}
        {xTicks.map((t) => (
          <text key={`x${t}`} x={sx(t)} y={H - M.bottom + 16} textAnchor="middle">{xf(t)}</text>
        ))}
        <line className="axis" x1={M.left} x2={W - M.right} y1={H - M.bottom} y2={H - M.bottom} />
        <text x={(M.left + W - M.right) / 2} y={H - 6} textAnchor="middle">{p.xLabel}</text>
        <text transform={`translate(13, ${(M.top + H - M.bottom) / 2}) rotate(-90)`} textAnchor="middle">{p.yLabel}</text>

        {(p.markers ?? []).map((mk, i) => (
          <g key={`m${i}`} style={{ cursor: p.onMarkerClick ? 'pointer' : undefined }} onClick={() => p.onMarkerClick?.(i)}>
            {mk.active && <line x1={sx(mk.x)} x2={sx(mk.x)} y1={M.top} y2={H - M.bottom} style={{ stroke: 'var(--ink-2)', strokeWidth: 1 }} />}
            <rect x={sx(mk.x) - 10} y={M.top - 10} width={20} height={20} fill="transparent" />
            <circle cx={sx(mk.x)} cy={M.top} r={mk.active ? 5 : 4} style={{ fill: mk.active ? 'var(--ink)' : 'var(--surface)', stroke: mk.active ? 'var(--ink)' : 'var(--ink-3)', strokeWidth: 1.5 }}>
              <title>{mk.label}</title>
            </circle>
          </g>
        ))}

        {p.series.map((s) => (
          <polyline key={s.id} fill="none" stroke={s.color} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round"
            strokeDasharray={s.dashed ? '6 5' : undefined} points={s.points.map((pt) => `${sx(pt.x).toFixed(1)},${sy(pt.y).toFixed(1)}`).join(' ')} />
        ))}

        {hoverX !== null && (
          <g pointerEvents="none">
            <line x1={sx(hoverX)} x2={sx(hoverX)} y1={M.top} y2={H - M.bottom} style={{ stroke: 'var(--ink-3)', strokeWidth: 1 }} />
            {p.series.map((s) => {
              const v = valueAt(s, hoverX);
              return v === undefined ? null : <circle key={s.id} cx={sx(hoverX)} cy={sy(v)} r={4.5} fill={s.color} style={{ stroke: 'var(--surface)', strokeWidth: 2 }} />;
            })}
          </g>
        )}
        <rect x={M.left} y={M.top} width={W - M.left - M.right} height={H - M.top - M.bottom} fill="transparent"
          onMouseMove={onMove} onMouseLeave={() => setHoverX(null)} />
      </svg>
      {hoverX !== null && (
        <div className="chart-tip" style={{ left: `${tipLeft}%`, top: 8, transform: tipLeft > 60 ? 'translateX(calc(-100% - 12px))' : 'translateX(12px)' }}>
          <div className="tip-head">{p.xLabel}: {xf(hoverX)}</div>
          {p.tipNote?.(hoverX)}
          {p.series.map((s) => {
            const v = valueAt(s, hoverX);
            return v === undefined ? null : (
              <div className="tip-row" key={s.id}>
                <span><span className="swatch" style={{ background: s.color }} />{s.label}</span>
                <strong>{yf(v)}</strong>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
