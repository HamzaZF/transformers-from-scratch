// Fixtures exported from PyTorch (see tfs/paper/trace.py and tfs/gpt/trace.py)
// and a tiny hook for loading them.
import { useEffect, useState } from 'react';
import type { Mat } from './attention';

type NMat = (number | null)[][]; // null encodes -inf

/** Convert a fixture matrix (null = -inf) to numbers. */
export function withInf(m: NMat): Mat {
  return m.map((row) => row.map((v) => (v === null ? -Infinity : v)));
}

export interface AttnDetail {
  Q: Mat;
  K: Mat;
  V: Mat;
  raw: Mat[];
  scaled: Mat[];
  masked: NMat[];
}

export interface EncLayerTrace {
  self_w: Mat[];
  self_out: Mat;
  resid1: Mat;
  norm1: Mat;
  ffn_hidden: Mat;
  ffn_out: Mat;
  resid2: Mat;
  norm2: Mat;
  self_detail: AttnDetail;
}

export interface DecLayerTrace {
  x_in: Mat;
  self_w: Mat[];
  self_out: Mat;
  resid1: Mat;
  norm1: Mat;
  cross_w: Mat[];
  cross_out: Mat;
  resid2: Mat;
  norm2: Mat;
  ffn_hidden: Mat;
  ffn_out: Mat;
  resid3: Mat;
  norm3: Mat;
  self_detail: AttnDetail;
}

export interface SeqMetric {
  step: number;
  train_loss: number;
  heldout_loss: number;
  heldout_ppl: number;
  exact_match: number;
  exact_match_order_sensitive: number;
  lr: number;
  elapsed_s: number;
}

export interface Hardware {
  cpu: string;
  torch_threads: number;
  device: string;
  torch: string;
  python: string;
  os: string;
  cpu_count?: number;
}

export interface TranslationTrace {
  meta: { torch_version: string; note: string; example_is_heldout: boolean };
  config: { vocab_size: number; d_model: number; n_heads: number; d_ff: number; n_layers: number; dropout: number };
  vocab: string[];
  training: {
    parameters: number;
    train_pairs: number;
    heldout_pairs: number;
    tokens_processed: number;
    runtime_s: number;
    tokens_per_s: number;
    hardware: Hardware;
    final: SeqMetric;
    metrics: SeqMetric[];
    args: Record<string, unknown>;
  };
  example: {
    src_text: string;
    tgt_text: string;
    src_tokens: string[];
    tgt_in_tokens: string[];
    label_tokens: string[];
    src_ids: number[];
    tgt_in_ids: number[];
    label_ids: number[];
    causal_mask: Mat;
    encoder: { tok_emb: Mat; pe: Mat; x0: Mat; layers: EncLayerTrace[] };
    decoder: { tok_emb: Mat; pe: Mat; y0: Mat; layers: DecLayerTrace[] };
    memory: Mat;
    logits: Mat;
    probs: Mat;
    top: { token: string; p: number }[][];
    pred_tokens: string[];
    loss_per_position: number[];
    greedy: { prefix: string[]; next: string; p: number }[];
    greedy_output: string;
  };
  batch: {
    pairs: string[][];
    src: string[][];
    tgt_in: string[][];
    labels: string[][];
    src_ids: number[][];
    tgt_in_ids: number[][];
    label_ids: number[][];
    src_mask: Mat;
    tgt_mask: Mat[];
  };
  samples: { pattern: string; source: string; reference: string; model: string }[];
  ablation_no_positional_encoding?: { final: SeqMetric; metrics: SeqMetric[] };
}

/** One pre-norm GPT block traced on a short prompt (tfs/gpt/trace.py). */
export interface GptBlockTrace {
  meta: { run: string; checkpoint_step: number; torch_version: string; note: string };
  config: { vocab_size: number; block_size: number; n_layer: number; n_head: number; d_model: number };
  prompt: string;
  tokens: string[];
  layer: number;
  x_in: Mat;
  ln1: Mat;
  attn_w: Mat[];
  attn_out: Mat;
  resid1: Mat;
  ln2: Mat;
  mlp_hidden: Mat;
  mlp_out: Mat;
  resid2: Mat;
  tok_emb: Mat;
  pos_emb: Mat;
  next_token_top: { token: string; p: number }[];
}

const cache = new Map<string, Promise<unknown>>();

export function loadJson<T>(url: string): Promise<T> {
  if (!cache.has(url)) {
    cache.set(url, fetch(url).then((res) => {
      if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
      return res.json();
    }));
  }
  return cache.get(url) as Promise<T>;
}

export function useJson<T>(url: string): { data: T | null; error: string | null } {
  const [state, setState] = useState<{ data: T | null; error: string | null }>({ data: null, error: null });
  useEffect(() => {
    let alive = true;
    loadJson<T>(url).then(
      (data) => alive && setState({ data, error: null }),
      (e: Error) => {
        cache.delete(url);
        if (alive) setState({ data: null, error: e.message });
      },
    );
    return () => {
      alive = false;
    };
  }, [url]);
  return state;
}

export const TRANSLATION_TRACE_URL = 'fixtures/translation_trace.json';
export const GPT_TRACE_URL = 'fixtures/gpt_block_trace.json';

export function meanOverHeads(w: Mat[]): Mat {
  return w[0].map((row, i) => row.map((_, j) => w.reduce((s, h) => s + h[i][j], 0) / w.length));
}
