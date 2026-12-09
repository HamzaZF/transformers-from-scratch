// Parity test: the browser engine must reproduce every intermediate tensor of
// the PyTorch fixture (python -m tfs.lab.attention_fixture) within tolerance.
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import {
  type AttentionFixture, TENSOR_NAMES, TOLERANCE, checkCase, checkFixture, computeAttention, softmaxRow,
} from './attention';

const path = fileURLToPath(new URL('../../public/fixtures/attention_fixture.json', import.meta.url));
const fx = JSON.parse(readFileSync(path, 'utf-8')) as AttentionFixture;

describe('attention engine vs PyTorch fixture', () => {
  it('documents the same tolerance as the fixture', () => {
    expect(fx.meta.tolerance_abs).toBe(TOLERANCE);
    expect(fx.meta.dtype).toBe('float64');
  });

  it('has the lab configuration: 4 tokens, d_model 8, 2 heads', () => {
    expect(fx.tokens).toHaveLength(4);
    expect(fx.d_model).toBe(8);
    expect(fx.n_heads).toBe(2);
    expect(fx.cases.length).toBeGreaterThanOrEqual(8);
  });

  for (const c of fx.cases) {
    it(`reproduces every tensor of case "${c.name}"`, () => {
      const errs = checkCase(fx, c);
      for (const name of TENSOR_NAMES) expect(errs[name], name).toBeLessThanOrEqual(TOLERANCE);
    });
  }

  it('reports the overall worst error', () => {
    const report = checkFixture(fx);
    console.log(
      `parity: ${report.cases} cases, worst |browser - pytorch| = ${report.worst.toExponential(3)} (tolerance ${report.tolerance})`,
    );
    expect(report.pass).toBe(true);
  });

  it('is a real check: a perturbed input is detected', () => {
    const c = fx.cases[0];
    const X = c.X.map((r) => r.slice());
    X[2][3] += 1e-6;
    const r = computeAttention(X, fx.weights, fx.n_heads, c.causal);
    const diff = Math.abs(r.output[2][0] - c.output[2][0]);
    expect(diff).toBeGreaterThan(TOLERANCE);
  });
});

describe('softmax and masking', () => {
  it('rows of the attention weights sum to 1', () => {
    for (const c of fx.cases) {
      const r = computeAttention(c.X, fx.weights, fx.n_heads, c.causal);
      for (const h of r.heads) for (const row of h.weights) expect(row.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    }
  });

  it('the causal mask gives exactly zero weight to future tokens', () => {
    const c = fx.cases.find((x) => x.causal)!;
    const r = computeAttention(c.X, fx.weights, fx.n_heads, true);
    for (const h of r.heads) for (let i = 0; i < 4; i++) for (let j = i + 1; j < 4; j++) expect(h.weights[i][j]).toBe(0);
  });

  it('softmax handles -Infinity and large values', () => {
    expect(softmaxRow([0, -Infinity])).toEqual([1, 0]);
    const p = softmaxRow([1000, 1000]);
    expect(p[0]).toBeCloseTo(0.5, 12);
  });
});
