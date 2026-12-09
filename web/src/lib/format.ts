/** Fixed-decimal formatting with a real minus sign and -∞ for masked scores. */
export function fmt(x: number, digits = 2): string {
  if (x === -Infinity) return '−∞';
  if (x === Infinity) return '∞';
  if (Number.isNaN(x)) return 'NaN';
  const s = x.toFixed(digits);
  // avoid "-0.00"
  if (Number(s) === 0) return (0).toFixed(digits);
  return s.replace('-', '−');
}

/** Full-precision readout used in tooltips. */
export function exact(x: number): string {
  if (!Number.isFinite(x)) return fmt(x);
  return Number(x.toPrecision(10)).toString().replace('-', '−');
}

export function fmtInt(n: number): string {
  return Math.round(n).toLocaleString('en-US');
}

/** 1284 -> "1,284", 12900 -> "12.9K", 4200000 -> "4.2M" */
export function compact(n: number): string {
  const a = Math.abs(n);
  if (a >= 1e9) return (n / 1e9).toFixed(a >= 1e10 ? 0 : 1).replace(/\.0$/, '') + 'B';
  if (a >= 1e6) return (n / 1e6).toFixed(a >= 1e7 ? 0 : 1).replace(/\.0$/, '') + 'M';
  if (a >= 1e4) return (n / 1e3).toFixed(a >= 1e5 ? 0 : 1).replace(/\.0$/, '') + 'K';
  return fmtInt(n);
}

export function duration(seconds: number): string {
  if (seconds < 60) return `${seconds.toFixed(1)} s`;
  const m = Math.floor(seconds / 60);
  const s = Math.round(seconds - m * 60);
  return `${m} min ${s} s`;
}

export function maxAbs(values: number[][]): number {
  let m = 0;
  for (const row of values) for (const v of row) if (Number.isFinite(v)) m = Math.max(m, Math.abs(v));
  return m || 1;
}
