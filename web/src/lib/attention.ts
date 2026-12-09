// The attention lab's engine: multi-head scaled dot-product attention in plain
// TypeScript, mirroring tfs/attention.py step for step. Every tensor the lab
// displays comes out of computeAttention(); nothing is hard-coded.
//
// JavaScript numbers are float64, the same dtype as the PyTorch fixture, so the
// two agree to roughly 1e-15. The documented tolerance is 1e-9 (absolute).

export type Mat = number[][];

export const TOLERANCE = 1e-9;

export interface AttentionWeights {
  W_Q: Mat;
  W_K: Mat;
  W_V: Mat;
  W_O: Mat;
}

export interface HeadSteps {
  Qh: Mat; // (T, d_k)  queries of this head
  Kh: Mat; // (T, d_k)  keys of this head
  Vh: Mat; // (T, d_k)  values of this head
  raw: Mat; // (T, T)   Qh Kh^T
  scaled: Mat; // (T, T) raw / sqrt(d_k)
  masked: Mat; // (T, T) scaled with -Infinity above the diagonal when causal
  weights: Mat; // (T, T) softmax over keys (each row sums to 1)
  headOut: Mat; // (T, d_k) weights @ Vh
}

export interface AttentionResult {
  X: Mat; // (T, d_model)
  Q: Mat; // (T, d_model) = X W_Q
  K: Mat;
  V: Mat;
  heads: HeadSteps[]; // length h
  concat: Mat; // (T, d_model) heads side by side
  output: Mat; // (T, d_model) = concat W_O
  dK: number;
}

export function matmul(a: Mat, b: Mat): Mat {
  const n = a.length;
  const m = b[0].length;
  const inner = b.length;
  const out: Mat = [];
  for (let i = 0; i < n; i++) {
    const row = new Array<number>(m).fill(0);
    for (let j = 0; j < m; j++) {
      let s = 0;
      for (let k = 0; k < inner; k++) s += a[i][k] * b[k][j];
      row[j] = s;
    }
    out.push(row);
  }
  return out;
}

export function transpose(a: Mat): Mat {
  return a[0].map((_, j) => a.map((row) => row[j]));
}

export function sliceCols(a: Mat, start: number, end: number): Mat {
  return a.map((row) => row.slice(start, end));
}

/** Softmax over one row. -Infinity entries get weight exactly 0. */
export function softmaxRow(row: number[]): number[] {
  const max = Math.max(...row);
  const exps = row.map((x) => Math.exp(x - max)); // subtract the max for numerical stability
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

export function computeAttention(X: Mat, W: AttentionWeights, nHeads: number, causal: boolean): AttentionResult {
  const T = X.length;
  const dModel = X[0].length;
  const dK = dModel / nHeads;
  const Q = matmul(X, W.W_Q);
  const K = matmul(X, W.W_K);
  const V = matmul(X, W.W_V);
  const heads: HeadSteps[] = [];
  for (let h = 0; h < nHeads; h++) {
    // split: head h owns columns [h*dK, (h+1)*dK) of Q, K and V
    const Qh = sliceCols(Q, h * dK, (h + 1) * dK);
    const Kh = sliceCols(K, h * dK, (h + 1) * dK);
    const Vh = sliceCols(V, h * dK, (h + 1) * dK);
    const raw = matmul(Qh, transpose(Kh));
    const scaled = raw.map((row) => row.map((s) => s / Math.sqrt(dK)));
    const masked = scaled.map((row, i) => row.map((s, j) => (causal && j > i ? -Infinity : s)));
    const weights = masked.map(softmaxRow);
    const headOut = matmul(weights, Vh);
    heads.push({ Qh, Kh, Vh, raw, scaled, masked, weights, headOut });
  }
  // recombine: concatenate the head outputs along the feature axis
  const concat: Mat = Array.from({ length: T }, (_, i) => heads.flatMap((hd) => hd.headOut[i]));
  const output = matmul(concat, W.W_O);
  return { X, Q, K, V, heads, concat, output, dK };
}

// ---------------------------------------------------------------- fixture ---

type Nullable = (number | null)[][];

export interface FixtureCase {
  name: string;
  causal: boolean;
  X: Mat;
  Q: Mat;
  K: Mat;
  V: Mat;
  Qh: Mat[];
  Kh: Mat[];
  Vh: Mat[];
  raw: Mat[];
  scaled: Mat[];
  masked: Nullable[]; // null encodes -inf
  weights: Mat[];
  head_out: Mat[];
  concat: Mat;
  output: Mat;
}

export interface AttentionFixture {
  meta: {
    torch_version: string;
    dtype: string;
    tolerance_abs: number;
    generated_by: string;
    pytorch_cross_checks_max_abs_diff: Record<string, number>;
  };
  d_model: number;
  n_heads: number;
  d_k: number;
  tokens: string[];
  weights: AttentionWeights;
  cases: FixtureCase[];
}

/** Max absolute difference between two matrices; null in `expected` means -Infinity. */
export function maxAbsDiff(actual: Mat, expected: Nullable): number {
  let worst = 0;
  for (let i = 0; i < expected.length; i++) {
    for (let j = 0; j < expected[i].length; j++) {
      const e = expected[i][j];
      const a = actual[i]?.[j];
      if (e === null) {
        if (a !== -Infinity) return Infinity;
      } else if (a === undefined || !Number.isFinite(a)) {
        return Infinity;
      } else {
        worst = Math.max(worst, Math.abs(a - e));
      }
    }
  }
  return worst;
}

export const TENSOR_NAMES = [
  'Q', 'K', 'V', 'Qh', 'Kh', 'Vh', 'raw', 'scaled', 'masked', 'weights', 'head_out', 'concat', 'output',
] as const;
export type TensorName = (typeof TENSOR_NAMES)[number];

/** Recompute one fixture case in the browser and report the error per tensor. */
export function checkCase(fx: AttentionFixture, c: FixtureCase): Record<TensorName, number> {
  const r = computeAttention(c.X, fx.weights, fx.n_heads, c.causal);
  const perHead = (get: (h: HeadSteps) => Mat, exp: Nullable[]) =>
    Math.max(...r.heads.map((h, i) => maxAbsDiff(get(h), exp[i])));
  return {
    Q: maxAbsDiff(r.Q, c.Q),
    K: maxAbsDiff(r.K, c.K),
    V: maxAbsDiff(r.V, c.V),
    Qh: perHead((h) => h.Qh, c.Qh),
    Kh: perHead((h) => h.Kh, c.Kh),
    Vh: perHead((h) => h.Vh, c.Vh),
    raw: perHead((h) => h.raw, c.raw),
    scaled: perHead((h) => h.scaled, c.scaled),
    masked: perHead((h) => h.masked, c.masked),
    weights: perHead((h) => h.weights, c.weights),
    head_out: perHead((h) => h.headOut, c.head_out),
    concat: maxAbsDiff(r.concat, c.concat),
    output: maxAbsDiff(r.output, c.output),
  };
}

export interface ParityReport {
  perTensor: Record<TensorName, number>; // worst error over all cases
  worst: number;
  cases: number;
  pass: boolean;
  tolerance: number;
}

export function checkFixture(fx: AttentionFixture): ParityReport {
  const perTensor = Object.fromEntries(TENSOR_NAMES.map((n) => [n, 0])) as Record<TensorName, number>;
  for (const c of fx.cases) {
    const errs = checkCase(fx, c);
    for (const n of TENSOR_NAMES) perTensor[n] = Math.max(perTensor[n], errs[n]);
  }
  const worst = Math.max(...Object.values(perTensor));
  const tolerance = fx.meta.tolerance_abs;
  return { perTensor, worst, cases: fx.cases.length, pass: worst <= tolerance, tolerance };
}
