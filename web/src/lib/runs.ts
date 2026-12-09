// Training runs exported by `python -m tfs.gpt.export_run` (web/public/runs/*.json).
import type { Hardware } from './trace';
import { useJson } from './trace';

export interface RunMetric {
  step: number;
  tokens: number;
  train_loss: number;
  val_loss: number;
  lr: number;
  grad_norm: number | null;
  batch_loss: number | null;
  train_s: number;
  wall_s: number;
}

export interface RunSnapshot {
  step: number;
  tokens: number | null;
  train_loss: number | null;
  val_loss: number | null;
  samples: { label: string; text: string }[];
}

export interface RunConfig {
  name: string;
  data: { tokenizer: 'char' | 'bpe'; vocab_size: number; dir: string };
  model: { block_size: number; n_layer: number; n_head: number; d_model: number; dropout: number };
  train: {
    batch_size: number; max_steps: number; lr: number; min_lr: number; warmup_steps: number; weight_decay: number;
    grad_clip: number; eval_every: number; train_fraction: number; seed: number; token_budget: number | null;
  };
}

export interface RunFile {
  name: string;
  title: string;
  description: string;
  config: RunConfig;
  summary: {
    parameters: number;
    data: {
      tokenizer: string; vocab_size: number; train_tokens: number; val_tokens: number; train_documents: number; val_documents: number;
      chars_per_token: number; tokenizer_fitted_on: string;
    };
    hardware: Hardware & { ram_gb?: number };
    steps: number;
    tokens_processed: number;
    train_seconds: number;
    wall_seconds: number;
    tokens_per_second: number;
    final_train_loss: number;
    final_val_loss: number;
    final_val_perplexity: number;
    best_val_loss: number;
    best_val_step: number;
  };
  metrics: RunMetric[];
  snapshots: RunSnapshot[];
  prompt: string;
  /** Result of `python -m tfs.gpt.evaluate` on the whole validation split, when it was run before exporting. */
  evaluation: { loss_nats_per_token: number; perplexity: number; bits_per_char: number; tokens_scored: number; checkpoint_step: number } | null;
  /** Logits of the final model for the token after the prompt, over the whole vocabulary. */
  next_token: { prompt: string; tokens: string[]; logits: number[] };
}

export interface RunIndexEntry {
  name: string;
  title: string;
  description: string;
  file: string;
  tokenizer: string;
  parameters: number;
  tokens_processed: number;
  final_val_loss: number;
}

export const RUN_INDEX_URL = 'runs/index.json';
export const runUrl = (name: string) => `runs/${name}.json`;

export function useRun(name: string) {
  return useJson<RunFile>(runUrl(name));
}

export function useRunIndex() {
  return useJson<RunIndexEntry[]>(RUN_INDEX_URL);
}

/** Show whitespace so that character-level samples are readable. */
export function visible(text: string): string {
  return text.replace(/�/g, '?');
}

export function describeHardware(h: Hardware & { ram_gb?: number }): string {
  const cores = h.cpu_count ? `${h.cpu_count} logical cores, ` : '';
  const ram = h.ram_gb ? `${h.ram_gb} GB RAM, ` : '';
  return `${h.cpu}, ${cores}${ram}CPU only, ${h.torch_threads} PyTorch threads, PyTorch ${h.torch}, Python ${h.python}, ${h.os}`;
}
