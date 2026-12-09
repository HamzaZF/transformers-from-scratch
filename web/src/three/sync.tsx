// Two-way hover sync between the 3D bars and the 2D matrix cells.
import { useCallback, useMemo, useState } from 'react';
import { Matrix, type MatrixProps } from '../components/Matrix';
import type { CellRef, HoverInfo } from './spec';

export interface Sync {
  /** Cell currently hovered in the 3D view. */
  from3d: CellRef | null;
  /** Cell currently hovered in a 2D matrix (drawn highlighted in 3D). */
  from2d: CellRef | null;
  setFrom2d: (c: CellRef | null) => void;
  onHover3d: (h: HoverInfo | null) => void;
}

export function useSync(): Sync {
  const [from3d, setFrom3d] = useState<CellRef | null>(null);
  const [from2d, setFrom2d] = useState<CellRef | null>(null);
  const onHover3d = useCallback((h: HoverInfo | null) => setFrom3d(h ? { sheet: h.sheet, r: h.r, c: h.c } : null), []);
  return useMemo(() => ({ from3d, from2d, setFrom2d, onHover3d }), [from3d, from2d, onHover3d]);
}

interface Mapping {
  to: (r: number, c: number) => CellRef;
  from: (ref: CellRef) => [number, number] | null;
}

interface SyncMatrixProps extends MatrixProps {
  /** Sheet id this matrix mirrors, or a custom mapping when one matrix spans several sheets. */
  sheet: string | Mapping;
  sync: Sync;
}

/** A Matrix whose cells are linked to the bars of a sheet in the 3D scene. */
export function SyncMatrix({ sheet, sync, ...rest }: SyncMatrixProps) {
  const map: Mapping = typeof sheet === 'string'
    ? { to: (r, c) => ({ sheet, r, c }), from: (ref) => (ref.sheet === sheet ? [ref.r, ref.c] : null) }
    : sheet;
  const hl = sync.from3d ? map.from(sync.from3d) : null;
  return (
    <Matrix
      {...rest}
      highlightCell={hl ?? rest.highlightCell}
      onCellHover={(cell) => sync.setFrom2d(cell ? map.to(cell[0], cell[1]) : null)}
    />
  );
}
