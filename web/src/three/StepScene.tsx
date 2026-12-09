// A stepped 3D scene with its synchronized 2D panel.
// Controls: play / pause, step, reset, a 2D fallback toggle, and keyboard
// shortcuts (Space, arrow keys, R, Home, End) while the scene has focus.
import { type KeyboardEvent, type ReactNode, useCallback, useEffect, useRef, useState } from 'react';
import { hashParam } from '../lib/url';
import { SheetEngine } from './engine';
import { SheetFallback } from './SheetFallback';
import type { CellRef, HoverInfo, SceneSpec } from './spec';

export interface StepInfo {
  title: string;
  caption?: ReactNode;
  /** The 2D matrix view for this step. */
  panel?: ReactNode;
}

interface Props {
  ariaLabel: string;
  spec: SceneSpec;
  steps: StepInfo[];
  step: number;
  onStep: (step: number) => void;
  selectedRow?: number | null;
  highlight?: CellRef | null;
  onHover?: (h: HoverInfo | null) => void;
  /** Extra controls shown in the toolbar (for example a head selector). */
  toolbar?: ReactNode;
  height?: number;
  stacked?: boolean;
  intervalMs?: number;
}

function webglAvailable(): boolean {
  try {
    const c = document.createElement('canvas');
    return !!(c.getContext('webgl2') || c.getContext('webgl'));
  } catch {
    return false;
  }
}

export function StepScene(p: Props) {
  const { spec, steps, step, onStep } = p;
  const last = steps.length - 1;
  const [playing, setPlaying] = useState(false);
  const [canWebgl] = useState(webglAvailable);
  const [mode, setMode] = useState<'3d' | '2d'>(canWebgl && hashParam('view') !== '2d' ? '3d' : '2d');
  const [failed, setFailed] = useState(false);
  const wrapRef = useRef<HTMLDivElement>(null);
  const hostRef = useRef<HTMLDivElement>(null);
  const engineRef = useRef<SheetEngine | null>(null);
  const stepRef = useRef(step);
  stepRef.current = step;
  const hoverRef = useRef(p.onHover);
  hoverRef.current = p.onHover;

  // Create / destroy the engine when the 3D view is shown.
  useEffect(() => {
    if (mode !== '3d' || !hostRef.current) return;
    let engine: SheetEngine;
    try {
      engine = new SheetEngine(hostRef.current, (h) => hoverRef.current?.(h));
    } catch (err) {
      console.warn('WebGL unavailable, using the 2D fallback', err);
      setFailed(true);
      setMode('2d');
      return;
    }
    engineRef.current = engine;
    engine.setSpec(spec, stepRef.current);
    const onTheme = () => engine.refreshTheme();
    window.addEventListener('themechange', onTheme);
    return () => {
      window.removeEventListener('themechange', onTheme);
      engine.dispose();
      engineRef.current = null;
    };
    // the spec is pushed by the effect below; this one only owns the engine's lifetime
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode]);

  useEffect(() => {
    engineRef.current?.setSpec(spec, stepRef.current);
  }, [spec]);
  useEffect(() => {
    engineRef.current?.setStep(step);
  }, [step]);
  useEffect(() => {
    engineRef.current?.setHighlight(p.highlight ?? null);
  }, [p.highlight]);
  useEffect(() => {
    engineRef.current?.setSelectedRow(p.selectedRow ?? null);
  }, [p.selectedRow, mode]);

  // Deep link: #/lesson?focus=scene scrolls the scene into view once the page has settled.
  useEffect(() => {
    if (hashParam('focus') !== 'scene') return;
    const id = window.setTimeout(() => wrapRef.current?.scrollIntoView({ block: 'start', behavior: 'auto' }), 700);
    return () => window.clearTimeout(id);
  }, []);

  // Playback: advance one step per interval, stop at the end.
  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(() => {
      if (stepRef.current >= last) setPlaying(false);
      else onStep(stepRef.current + 1);
    }, p.intervalMs ?? 2200);
    return () => window.clearInterval(id);
  }, [playing, last, onStep, p.intervalMs]);

  const go = useCallback((s: number) => {
    const next = Math.max(0, Math.min(last, s));
    stepRef.current = next; // so rapid key repeats build on each other before React re-renders
    onStep(next);
  }, [last, onStep]);
  const togglePlay = useCallback(() => {
    if (!playing && stepRef.current >= last) onStep(0);
    setPlaying((v) => !v);
  }, [playing, last, onStep]);
  const reset = useCallback(() => {
    setPlaying(false);
    onStep(0);
    engineRef.current?.resetCamera();
  }, [onStep]);

  const onKey = (e: KeyboardEvent<HTMLDivElement>) => {
    const tag = (e.target as HTMLElement).tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || e.metaKey || e.ctrlKey || e.altKey) return;
    let handled = true;
    if (e.key === ' ' || e.key === 'k') togglePlay();
    else if (e.key === 'ArrowRight' || e.key === 'l') { setPlaying(false); go(stepRef.current + 1); }
    else if (e.key === 'ArrowLeft' || e.key === 'j') { setPlaying(false); go(stepRef.current - 1); }
    else if (e.key === 'Home') { setPlaying(false); go(0); }
    else if (e.key === 'End') { setPlaying(false); go(last); }
    else if (e.key === 'r' || e.key === 'R') reset();
    else handled = false;
    if (handled) e.preventDefault();
  };

  const info = steps[Math.min(step, last)];
  return (
    <div className="scene-wrap" ref={wrapRef} tabIndex={0} onKeyDown={onKey} aria-label={p.ariaLabel} role="group"
      onPointerDown={(e) => { if (!(e.target as HTMLElement).closest('input,button,select,a,summary')) wrapRef.current?.focus({ preventScroll: true }); }}>
      <div className="scene-top">
        <div className="row">
          <button className="btn small" onClick={reset} title="Reset (R)" aria-label="Reset">⏮ Reset</button>
          <button className="btn small" onClick={() => { setPlaying(false); go(step - 1); }} disabled={step === 0} title="Previous step (←)" aria-label="Previous step">◀ Step</button>
          <button className="btn small primary" onClick={togglePlay} title="Play / pause (Space)" style={{ minWidth: 74 }}>
            {playing ? '⏸ Pause' : '▶ Play'}
          </button>
          <button className="btn small" onClick={() => { setPlaying(false); go(step + 1); }} disabled={step === last} title="Next step (→)" aria-label="Next step">Step ▶</button>
          <span className="step-count">{step + 1} / {steps.length}</span>
        </div>
        <div className="row">
          {p.toolbar}
          <div className="seg" role="group" aria-label="Rendering mode">
            <button aria-pressed={mode === '3d'} disabled={!canWebgl || failed} onClick={() => setMode('3d')} title={canWebgl && !failed ? '3D view' : 'WebGL is not available in this browser'}>3D</button>
            <button aria-pressed={mode === '2d'} onClick={() => setMode('2d')} title="2D fallback view">2D</button>
          </div>
        </div>
      </div>
      <div className={`scene-body ${p.stacked ? 'stacked' : ''}`}>
        <div className="scene-canvas" style={{ minHeight: p.height ?? 470 }}>
          {mode === '3d' ? (
            <div ref={hostRef} style={{ position: 'absolute', inset: 0 }} />
          ) : (
            <SheetFallback spec={spec} step={step} selectedRow={p.selectedRow} />
          )}
          <div className="scene-hint">
            {mode === '3d' ? 'Drag to orbit · scroll to zoom · hover a bar for its value · ' : (failed || !canWebgl ? 'WebGL unavailable: 2D fallback · ' : '2D fallback · hover a cell for its value · ')}
            <kbd>Space</kbd> play <kbd>←</kbd><kbd>→</kbd> step <kbd>R</kbd> reset
          </div>
        </div>
        <div className="scene-side" aria-live="polite">
          <div className="step-list" role="group" aria-label="Steps">
            {steps.map((s, i) => (
              <button key={i} className={`step-dot ${i === step ? 'cur' : i < step ? 'done' : ''}`} title={`${i + 1}. ${s.title}`} aria-label={`Go to step ${i + 1}: ${s.title}`}
                onClick={() => { setPlaying(false); go(i); }} />
            ))}
          </div>
          <div className="step-title">{info.title}</div>
          {info.caption && <div className="step-caption">{info.caption}</div>}
          {info.panel}
        </div>
      </div>
    </div>
  );
}
