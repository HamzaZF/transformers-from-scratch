// Declarative description of a 3D scene. A scene is a set of "sheets" (tensors
// drawn as grids of bars), links between them, and a step counter. Both the
// Three.js engine and the SVG fallback render from this one description, so the
// 3D view, the fallback and the 2D matrix panel can never disagree.

export type Vec3 = [number, number, number];
export type SheetScale = 'diverging' | 'weights';

/** The values a sheet shows from step `at` onward (bars morph between frames). */
export interface SheetFrame {
  at: number;
  values: number[][];
  label?: string;
  shape?: string;
  scale?: SheetScale;
}

/** Where a sheet sits from step `at` onward (it glides between keys). */
export interface SheetKey {
  at: number;
  pos: Vec3;
}

export interface SheetSpec {
  id: string;
  label: string;
  shape?: string;
  scale?: SheetScale;
  frames: SheetFrame[]; // frames[0].at is the step where the sheet appears
  keys: SheetKey[];
  hideAfter?: number;
  /** Colour identity of the base plate. */
  accent?: 'q' | 'k' | 'v' | 'none';
  /** rowsX: tokens run left-to-right (x), features into the screen (z). rowsZ: the reverse. */
  layout?: 'rowsX' | 'rowsZ';
  /** Pitch of one row (token). */
  cell?: number;
  /** Pitch of one column (feature); defaults to `cell`. Wide tensors use a smaller value. */
  colCell?: number;
  labelSide?: 'left' | 'top' | 'right';
  rowLabels?: string[];
  /** Draw the row (token) labels beside the sheet while it is in focus. */
  showRowLabels?: 'left' | 'right';
}

export interface LinkSpec {
  from: string;
  to: string;
  at: number;
  until?: number;
  kind?: 'flow' | 'attn';
  /** For attention arcs: key row on `from`, query row on `to`, weight in [0, 1]. */
  fromRow?: number;
  toRow?: number;
  weight?: number;
  bow?: Vec3;
  /** Attach the end to the sheet's left (-1) or right (+1) edge instead of its centre. */
  fromEdge?: -1 | 1;
  toEdge?: -1 | 1;
}

export interface NoteSpec {
  text: string;
  pos: Vec3;
  at: number;
  until?: number;
}

export interface SceneSpec {
  sheets: SheetSpec[];
  links: LinkSpec[];
  notes?: NoteSpec[];
  /** For each step, the sheet ids drawn at full strength (the rest are dimmed). */
  focus: string[][];
  /** Camera position relative to the point it looks at. */
  cameraOffset: Vec3;
  /** Optional, per step: the sheets whose rows are the selectable tokens (queries). Default: every sheet in focus. */
  rowFocus?: string[][];
  /** Optional per-step multiplier of the camera distance (smaller = closer). */
  zoom?: number[];
}

export interface CellRef {
  sheet: string;
  r: number;
  c: number;
}

export interface HoverInfo extends CellRef {
  value: number;
  label: string;
}

export const DEFAULT_CELL = 0.5;
export const BAR_MAX = 1.25;

export function frameAt(s: SheetSpec, step: number): SheetFrame | null {
  let cur: SheetFrame | null = null;
  for (const f of s.frames) if (f.at <= step) cur = f;
  if (cur && s.hideAfter !== undefined && step > s.hideAfter) return null;
  return cur;
}

export function posAt(s: SheetSpec, step: number): Vec3 {
  let cur = s.keys[0].pos;
  for (const k of s.keys) if (k.at <= step) cur = k.pos;
  return cur;
}

export function linkVisible(l: LinkSpec, step: number): boolean {
  return l.at <= step && (l.until === undefined || step <= l.until);
}

/** Footprint of a sheet on the ground plane: [width along x, depth along z]. */
export function footprint(s: SheetSpec, rows: number, cols: number): [number, number] {
  const cell = s.cell ?? DEFAULT_CELL;
  const colCell = s.colCell ?? cell;
  return s.layout === 'rowsZ' ? [cols * colCell, rows * cell] : [rows * cell, cols * colCell];
}

/** Local (x, z) of cell (r, c) relative to the sheet centre. */
export function cellXZ(s: SheetSpec, rows: number, cols: number, r: number, c: number): [number, number] {
  const cell = s.cell ?? DEFAULT_CELL;
  const a = (r - (rows - 1) / 2) * cell;
  const b = (c - (cols - 1) / 2) * (s.colCell ?? cell);
  return s.layout === 'rowsZ' ? [b, a] : [a, b];
}

/** Bar footprint (size along x, size along z) of one cell. */
export function barSize(s: SheetSpec): [number, number] {
  const cell = (s.cell ?? DEFAULT_CELL) * 0.84;
  const colCell = (s.colCell ?? s.cell ?? DEFAULT_CELL) * 0.84;
  return s.layout === 'rowsZ' ? [colCell, cell] : [cell, colCell];
}

export function sheetMaxAbs(values: number[][]): number {
  let m = 0;
  for (const row of values) for (const v of row) if (Number.isFinite(v)) m = Math.max(m, Math.abs(v));
  return m || 1;
}
