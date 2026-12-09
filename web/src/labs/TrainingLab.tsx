// The training lab: real train/validation curves from saved runs, and samples
// replayed from the checkpoints saved along the way.
import { useEffect, useMemo, useState } from 'react';
import { LineChart, type Series } from '../components/LineChart';
import { Callout, Table } from '../components/ui';
import { compact, duration, fmt, fmtInt } from '../lib/format';
import { type RunFile, type RunIndexEntry, describeHardware, runUrl, useRunIndex, visible } from '../lib/runs';
import { loadJson } from '../lib/trace';

// Colour follows the run (fixed order, never recycled); line style follows the split.
const RUN_COLORS = ['var(--q)', 'var(--k)', 'var(--v)'];
const MAX_RUNS = RUN_COLORS.length;

type Metric = 'loss' | 'perplexity';
type XAxis = 'tokens' | 'step';

function RunSummary({ run }: { run: RunFile }) {
  const s = run.summary;
  const m = run.config.model;
  const t = run.config.train;
  return (
    <div className="card">
      <h3>{run.title}</h3>
      <p className="small muted" style={{ marginBottom: 10 }}>{run.description}</p>
      <div className="stat-tiles">
        <div className="stat"><div className="stat-label">Best validation loss</div><div className="stat-value">{fmt(s.best_val_loss, 3)}</div><div className="stat-sub">perplexity {fmt(Math.exp(s.best_val_loss), 2)} at step {fmtInt(s.best_val_step)}</div></div>
        <div className="stat"><div className="stat-label">Parameters</div><div className="stat-value">{compact(s.parameters)}</div><div className="stat-sub">{m.n_layer} layers · d_model {m.d_model} · {m.n_head} heads</div></div>
        <div className="stat"><div className="stat-label">Tokens processed</div><div className="stat-value">{compact(s.tokens_processed)}</div><div className="stat-sub">{fmtInt(s.steps)} steps × {fmtInt(t.batch_size * m.block_size)}</div></div>
        <div className="stat"><div className="stat-label">Training time</div><div className="stat-value">{duration(s.train_seconds)}</div><div className="stat-sub">{fmtInt(s.tokens_per_second)} tokens/s</div></div>
        <div className="stat"><div className="stat-label">Data</div><div className="stat-value">{compact(s.data.train_tokens)}</div><div className="stat-sub">train tokens · {s.data.tokenizer} vocab {fmtInt(s.data.vocab_size)}</div></div>
      </div>
      <p className="small muted" style={{ margin: '10px 0 0' }}>
        Hardware: {describeHardware(s.hardware)}. Wall-clock including evaluation: {duration(s.wall_seconds)}. Context {m.block_size}, batch {t.batch_size},
        peak learning rate {t.lr}, dropout {m.dropout}, weight decay {t.weight_decay}{t.train_fraction < 1 ? `, training on ${t.train_fraction * 100}% of the training tokens` : ''}.
      </p>
    </div>
  );
}

function Replay({ run, i, setI }: { run: RunFile; i: number; setI: (update: number | ((cur: number) => number)) => void }) {
  const [preset, setPreset] = useState(1);
  const [playing, setPlaying] = useState(false);
  useEffect(() => {
    setPlaying(false);
  }, [run]);
  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(() => {
      setI((cur) => {
        if (cur >= run.snapshots.length - 1) {
          setPlaying(false);
          return cur;
        }
        return cur + 1;
      });
    }, 1800);
    return () => window.clearInterval(id);
  }, [playing, run.snapshots.length]);
  const snap = run.snapshots[Math.min(i, run.snapshots.length - 1)];
  if (!snap) return <p className="muted">This run has no saved snapshots.</p>;
  const sample = snap.samples[Math.min(preset, snap.samples.length - 1)];
  const start = () => {
    if (i >= run.snapshots.length - 1) setI(0);
    setPlaying(true);
  };
  return (
    <div className="lab-panel">
      <div className="lab-controls" style={{ marginBottom: 10 }}>
        <div>
          <div className="label">Checkpoint (training step)</div>
          <div className="row" style={{ marginTop: 4, gap: 6 }}>
            <button className="btn small primary" onClick={() => (playing ? setPlaying(false) : start())} style={{ minWidth: 78 }}>{playing ? '⏸ Pause' : '▶ Replay'}</button>
            <div className="seg">
              {run.snapshots.map((s, k) => (
                <button key={s.step} aria-pressed={k === i} onClick={() => { setPlaying(false); setI(k); }}>{fmtInt(s.step)}</button>
              ))}
            </div>
          </div>
        </div>
        <div>
          <div className="label">Decoding</div>
          <div className="seg" style={{ marginTop: 4 }}>
            {snap.samples.map((s, k) => <button key={s.label} aria-pressed={k === preset} onClick={() => setPreset(k)}>{s.label}</button>)}
          </div>
        </div>
      </div>
      <p className="small" style={{ marginBottom: 8 }}>
        Step <strong>{fmtInt(snap.step)}</strong>
        {snap.tokens !== null && <> · {compact(snap.tokens)} tokens seen</>}
        {snap.val_loss !== null && <> · validation loss <strong>{fmt(snap.val_loss, 3)}</strong> (perplexity {fmt(Math.exp(snap.val_loss), 2)})</>}
        {' '}· same prompt and same random seed at every checkpoint
      </p>
      <pre className="sample" aria-live="polite"><span className="prompt">{visible(run.prompt)}</span>{visible(sample.text)}</pre>
    </div>
  );
}

export function TrainingLab({ initial = ['char_smoke'], hide = [] }: { initial?: string[]; hide?: string[] }) {
  const { data: index, error } = useRunIndex();
  const [selected, setSelected] = useState<string[]>(initial);
  const [runs, setRuns] = useState<Record<string, RunFile>>({});
  const [metric, setMetric] = useState<Metric>('loss');
  const [xAxis, setXAxis] = useState<XAxis>('tokens');
  const [focus, setFocus] = useState<string>(initial[0]);
  const [snap, setSnap] = useState(Number.MAX_SAFE_INTEGER); // index of the checkpoint shown in the replay (clamped below)
  // each selected run keeps its colour slot for as long as it stays selected
  const [slots, setSlots] = useState<Record<string, number>>(() => Object.fromEntries(initial.map((n, i) => [n, i % MAX_RUNS])));

  useEffect(() => {
    for (const name of selected) {
      if (!runs[name]) loadJson<RunFile>(runUrl(name)).then((r) => setRuns((prev) => ({ ...prev, [name]: r })), () => undefined);
    }
  }, [selected, runs]);

  const available = useMemo(() => (index ?? []).filter((e) => !hide.includes(e.name)), [index, hide]);
  const active = selected.filter((n) => runs[n] && available.some((e) => e.name === n));
  const focusRun = runs[active.includes(focus) ? focus : active[0]];
  const f = (v: number) => (metric === 'loss' ? v : Math.exp(v));

  // colour follows the run, not its rank: toggling one run never repaints the others
  const colorOf = (name: string) => RUN_COLORS[slots[name] ?? 0];
  const series: Series[] = active.flatMap((name) => {
    const run = runs[name];
    const x = (m: RunFile['metrics'][number]) => (xAxis === 'tokens' ? m.tokens : m.step);
    const tag = active.length > 1 ? `${run.name} · ` : '';
    return [
      { id: `${name}-val`, label: `${tag}validation`, color: colorOf(name), points: run.metrics.map((m) => ({ x: x(m), y: f(m.val_loss) })) },
      { id: `${name}-train`, label: `${tag}train`, color: colorOf(name), dashed: true, points: run.metrics.map((m) => ({ x: x(m), y: f(m.train_loss) })) },
    ];
  });

  if (error) {
    return (
      <Callout kind="warning" title="No runs exported yet">
        <p>
          Could not load <code>runs/index.json</code> ({error}). Train a model and export it:{' '}
          <code>python -m tfs.gpt.train --config configs/char_smoke.json</code> then <code>python -m tfs.gpt.export_run --run runs/char_smoke</code>.
        </p>
      </Callout>
    );
  }
  if (!index) return <p className="muted">Loading runs…</p>;

  const toggle = (entry: RunIndexEntry) => {
    let next: string[];
    if (selected.includes(entry.name)) next = selected.length > 1 ? selected.filter((n) => n !== entry.name) : selected;
    else next = selected.length >= MAX_RUNS ? [...selected.slice(1), entry.name] : [...selected, entry.name];
    const kept = Object.fromEntries(next.filter((n) => n in slots).map((n) => [n, slots[n]]));
    for (const n of next) {
      if (!(n in kept)) kept[n] = [0, 1, 2].find((slot) => !Object.values(kept).includes(slot)) ?? 0;
    }
    setSlots(kept);
    setSelected(next);
    setFocus(entry.name);
  };
  const markers = focusRun && active.length === 1
    ? focusRun.snapshots.map((s, k) => ({
      x: xAxis === 'tokens' ? s.tokens ?? 0 : s.step, label: `checkpoint at step ${s.step}: click to read its samples`,
      active: k === Math.min(snap, focusRun.snapshots.length - 1),
    }))
    : undefined;
  const yMaxCap = metric === 'perplexity' ? Math.min(...series.map((s) => Math.max(...s.points.map((p) => p.y)))) : undefined;

  return (
    <div>
      <div className="lab-panel">
        <div className="label">Runs (select up to {MAX_RUNS} to overlay)</div>
        <div className="row" style={{ margin: '6px 0 12px' }}>
          {available.map((e) => (
            <button key={e.name} className="token-chip" aria-pressed={selected.includes(e.name)} onClick={() => toggle(e)} title={e.description}>
              {selected.includes(e.name) && <span className="swatch" style={{ background: colorOf(e.name) }} />}
              {e.title}
            </button>
          ))}
        </div>
        <div className="lab-controls" style={{ marginBottom: 6 }}>
          <div>
            <div className="label">Y axis</div>
            <div className="seg" style={{ marginTop: 4 }}>
              <button aria-pressed={metric === 'loss'} onClick={() => setMetric('loss')}>Loss (nats/token)</button>
              <button aria-pressed={metric === 'perplexity'} onClick={() => setMetric('perplexity')}>Perplexity</button>
            </div>
          </div>
          <div>
            <div className="label">X axis</div>
            <div className="seg" style={{ marginTop: 4 }}>
              <button aria-pressed={xAxis === 'tokens'} onClick={() => setXAxis('tokens')}>Tokens processed</button>
              <button aria-pressed={xAxis === 'step'} onClick={() => setXAxis('step')}>Optimiser steps</button>
            </div>
          </div>
        </div>
        {series.length > 0 && (
          <LineChart
            ariaLabel="Training and validation loss of the selected runs"
            series={series} markers={markers} onMarkerClick={setSnap} height={330}
            xLabel={xAxis === 'tokens' ? 'training tokens processed' : 'optimiser step'}
            yLabel={metric === 'loss' ? 'cross-entropy (nats per token)' : 'perplexity = exp(loss)'}
            xFormat={(x) => compact(x)} yFormat={(y) => fmt(y, metric === 'loss' ? 3 : 2)}
            yDomain={metric === 'perplexity' && yMaxCap ? [1, Math.min(yMaxCap, 60)] : undefined}
          />
        )}
        <p className="small muted" style={{ margin: '6px 0 0' }}>
          Solid: validation loss. Dashed: training loss. Both are estimated on the same fixed batches at every evaluation, so the curves are
          not blurred by sampling noise. {markers && 'Circles on the top edge are saved checkpoints: click one to read what the model wrote at that point.'} Hover for exact values.
        </p>
      </div>

      {active.length > 1 && (
        <div className="lab-panel">
          <Table
            numeric={[1, 2, 3, 4, 5, 6]}
            head={['Run', 'Parameters', 'Context', 'Tokens processed', 'Final train loss', 'Final val loss', 'Val perplexity']}
            rows={active.map((n) => {
              const s = runs[n].summary;
              return [
                <span><span className="swatch" style={{ background: colorOf(n) }} />{runs[n].title}</span>, fmtInt(s.parameters), runs[n].config.model.block_size,
                fmtInt(s.tokens_processed), fmt(s.final_train_loss, 4), fmt(s.final_val_loss, 4), fmt(s.final_val_perplexity, 3),
              ];
            })}
          />
          <div className="row">
            <span className="label">Details and samples for</span>
            <div className="seg">
              {active.map((n) => <button key={n} aria-pressed={focusRun?.name === n} onClick={() => setFocus(n)}>{runs[n].name}</button>)}
            </div>
          </div>
        </div>
      )}

      {focusRun && (
        <>
          <div style={{ marginTop: 16 }}><RunSummary run={focusRun} /></div>
          <h2>Replay: what the model wrote at each checkpoint</h2>
          <p>
            Each saved checkpoint was reloaded and asked to continue the same prompt. Step 0 is the untrained model. Press Replay to watch
            the text organise itself as the loss falls.
          </p>
          <Replay run={focusRun} i={Math.min(snap, focusRun.snapshots.length - 1)} setI={(u) => setSnap((cur) => (typeof u === 'function' ? u(Math.min(cur, focusRun.snapshots.length - 1)) : u))} />
          <details className="small" style={{ marginTop: 14 }}>
            <summary style={{ cursor: 'pointer' }}>Table view of the metrics</summary>
            <Table
              numeric={[0, 1, 2, 3, 4, 5, 6]}
              head={['Step', 'Tokens', 'Train loss', 'Val loss', 'Val perplexity', 'Learning rate', 'Grad norm']}
              rows={focusRun.metrics.map((m) => [
                fmtInt(m.step), fmtInt(m.tokens), fmt(m.train_loss, 4), fmt(m.val_loss, 4), fmt(Math.exp(m.val_loss), 3), m.lr.toExponential(2),
                m.grad_norm === null || Number.isNaN(m.grad_norm) ? '—' : fmt(m.grad_norm, 2),
              ])}
            />
          </details>
        </>
      )}
    </div>
  );
}
